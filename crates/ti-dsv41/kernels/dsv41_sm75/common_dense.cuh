#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

extern "C" {

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(((uint32_t)v) << 16);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ void get_scale_min_k4_u32(
    int j, uint32_t s0, uint32_t s1, uint32_t s2, uint8_t* sc, uint8_t* m
) {
    if (j < 4) {
        *sc = (uint8_t)((s0 >> (8 * j)) & 63u);
        *m  = (uint8_t)((s1 >> (8 * j)) & 63u);
    } else {
        const int k = j - 4;
        const uint32_t b8 = (s2 >> (8 * k)) & 0xffu;
        *sc = (uint8_t)((b8 & 0x0fu) | (((s0 >> (8 * k)) & 0xc0u) >> 2));
        *m  = (uint8_t)((b8 >> 4)    | (((s1 >> (8 * k)) & 0xc0u) >> 2));
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__global__ void k_gemv_q5_k_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row = W + (size_t)n * row_bytes;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const half d_h = *reinterpret_cast<const half*>(blk);
        const half dm_h = *reinterpret_cast<const half*>(blk + 2);
        const float d = __half2float(d_h);
        const float dmin = __half2float(dm_h);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;

        const float* xb = x_row + b * 256;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j,     scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0;
            const float dm1 = dmin * (float)m0;
            const float d2 = d * (float)sc1;
            const float dm2 = dmin * (float)m1;

            const uint8_t u1 = (uint8_t)(1u << (2 * j));
            const uint8_t u2 = (uint8_t)(2u << (2 * j));
            const uint8_t qval = qs[j * 32 + lane];
            const uint8_t hval = qh[lane];

            const float q_lo = (float)((qval & 0x0f) + ((hval & u1) ? 16 : 0));
            const float q_hi = (float)((qval >> 4)   + ((hval & u2) ? 16 : 0));

            const float x_lo = xb[j * 64 + lane];
            const float x_hi = xb[j * 64 + 32 + lane];
            acc += (d1 * q_lo - dm1) * x_lo + (d2 * q_hi - dm2) * x_hi;
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_grouped_gemv_q5_k_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx = blockIdx.x * 4 + warp;
    const int total_out = n_groups * out_per_group;
    const int m = blockIdx.y;
    if (out_idx >= total_out || m >= M) return;

    const int g = out_idx / out_per_group;
    const int row_in_g = out_idx - g * out_per_group;
    const int nb = in_per_group >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const size_t group_w_bytes = (size_t)out_per_group * row_bytes;

    const uint8_t* w_row = W + (size_t)g * group_w_bytes + (size_t)row_in_g * row_bytes;
    const float* x_row = X + ((size_t)m * n_groups + g) * in_per_group;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const float d = __half2float(*reinterpret_cast<const half*>(blk));
        const float dmin = __half2float(*reinterpret_cast<const half*>(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        const float* xb = x_row + b * 256;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j,     scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0;
            const float dm1 = dmin * (float)m0;
            const float d2 = d * (float)sc1;
            const float dm2 = dmin * (float)m1;

            const uint8_t u1 = (uint8_t)(1u << (2 * j));
            const uint8_t u2 = (uint8_t)(2u << (2 * j));
            const uint8_t qval = qs[j * 32 + lane];
            const uint8_t hval = qh[lane];

            const float q_lo = (float)((qval & 0x0f) + ((hval & u1) ? 16 : 0));
            const float q_hi = (float)((qval >> 4)   + ((hval & u2) ? 16 : 0));
            acc += (d1 * q_lo - dm1) * xb[j * 64 + lane]
                 + (d2 * q_hi - dm2) * xb[j * 64 + 32 + lane];
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * total_out + out_idx] = acc;
    }
}

__global__ void k_dequant_q5_k_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    const int total_blocks = N * nb;
    if (blk_idx >= total_blocks) return;

    const int n = blk_idx / nb;
    const int b = blk_idx - n * nb;
    const uint8_t* blk = W + ((size_t)blk_idx) * 176;
    const __half2 dm_h2 = __ldg(reinterpret_cast<const __half2*>(blk));
    const float2 dm_f2 = __half22float2(dm_h2);
    const float d = dm_f2.x;
    const float dmin = dm_f2.y;

    const uint32_t s0 = __ldg(reinterpret_cast<const uint32_t*>(blk + 4));
    const uint32_t s1 = __ldg(reinterpret_cast<const uint32_t*>(blk + 8));
    const uint32_t s2 = __ldg(reinterpret_cast<const uint32_t*>(blk + 12));
    const uint8_t hval = __ldg(blk + 16 + lane);
    const uint8_t* qs = blk + 48;
    __half* out = dst + ((size_t)n * K + b * 256);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_u32(2 * j,     s0, s1, s2, &sc0, &m0);
        get_scale_min_k4_u32(2 * j + 1, s0, s1, s2, &sc1, &m1);
        const float d1 = d * (float)sc0;
        const float dm1 = dmin * (float)m0;
        const float d2 = d * (float)sc1;
        const float dm2 = dmin * (float)m1;

        const uint8_t u1 = (uint8_t)(1u << (2 * j));
        const uint8_t u2 = (uint8_t)(2u << (2 * j));
        const uint8_t qval = __ldg(qs + j * 32 + lane);

        const float q_lo = (float)((qval & 0x0f) + ((hval & u1) ? 16 : 0));
        const float q_hi = (float)((qval >> 4)   + ((hval & u2) ? 16 : 0));
        out[j * 64 + lane]      = __float2half(d1 * q_lo - dm1);
        out[j * 64 + 32 + lane] = __float2half(d2 * q_hi - dm2);
    }
}

__global__ void k_gemv_q8_0_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d = __half2float(*reinterpret_cast<const half*>(blk));
        const int8_t q = *reinterpret_cast<const int8_t*>(blk + 2 + lane);
        acc += (d * (float)q) * x_row[b * 32 + lane];
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_dequant_q8_0_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 5;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 34;
    const float d = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
    const int8_t q = __ldg(reinterpret_cast<const int8_t*>(blk + 2 + lane));
    dst[(size_t)blk_idx * 32 + lane] = __float2half(d * (float)q);
}

__global__ void k_gemv_bf16_f32(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const uint16_t* w_row = W + (size_t)n * K;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += bf16_to_f32(w_row[k]) * x_row[k];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_gemv_bf16_f32_vec(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[2][8][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 2;
    const int w_in_row = warp & 3;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    if (n < N) {
        const int k8 = K >> 3;
        const int k4 = K >> 2;
        const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
        for (int idx = w_in_row * 32 + lane; idx < k8; idx += 128) {
            const uint4 wv = __ldg(w8 + idx);
            const float w0 = __uint_as_float(wv.x << 16);
            const float w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16);
            const float w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4 = __uint_as_float(wv.z << 16);
            const float w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16);
            const float w7 = __uint_as_float(wv.w & 0xffff0000u);

            const int x_idx = idx << 1;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)m * K);
                    const float4 xa = __ldg(x4 + x_idx);
                    const float4 xb = __ldg(x4 + x_idx + 1);
                    acc[m] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w
                            + w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w;
                }
            }
        }
        (void)k4;
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            const float s = warp_reduce_sum(acc[m]);
            if (lane == 0) smem[row_in_blk][m][w_in_row] = s;
        }
    }
    __syncthreads();

    if (w_in_row == 0 && n < N) {
        for (int m = 0; m < M; ++m) {
            float v = (lane < 4) ? smem[row_in_blk][m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

__global__ void k_gemv_bf16_f32_m1_vec(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 2;
    const int w_in_row = warp & 3;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc = 0.0f;
    if (n < N) {
        const int k8 = K >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
        const float4* x4 = reinterpret_cast<const float4*>(X);
        for (int idx = w_in_row * 32 + lane; idx < k8; idx += 128) {
            const uint4 wv = __ldg(w8 + idx);
            const float4 xa = __ldg(x4 + (idx << 1));
            const float4 xb = __ldg(x4 + (idx << 1) + 1);
            acc += __uint_as_float(wv.x << 16)         * xa.x
                 + __uint_as_float(wv.x & 0xffff0000u) * xa.y
                 + __uint_as_float(wv.y << 16)         * xa.z
                 + __uint_as_float(wv.y & 0xffff0000u) * xa.w
                 + __uint_as_float(wv.z << 16)         * xb.x
                 + __uint_as_float(wv.z & 0xffff0000u) * xb.y
                 + __uint_as_float(wv.w << 16)         * xb.z
                 + __uint_as_float(wv.w & 0xffff0000u) * xb.w;
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) smem[row_in_blk][w_in_row] = acc;
    __syncthreads();
    if (w_in_row == 0 && n < N) {
        float v = (lane < 4) ? smem[row_in_blk][lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) Y[n] = v;
    }
}

__global__ void k_gemv_bf16_f32_m1_add(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int add_to_y
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int k8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    const float4* x4 = reinterpret_cast<const float4*>(X);
    float acc = 0.0f;
    for (int idx = lane; idx < k8; idx += 32) {
        const uint4 wv = __ldg(w8 + idx);
        const float4 xa = __ldg(x4 + (idx << 1));
        const float4 xb = __ldg(x4 + (idx << 1) + 1);
        acc += __uint_as_float(wv.x << 16)         * xa.x
             + __uint_as_float(wv.x & 0xffff0000u) * xa.y
             + __uint_as_float(wv.y << 16)         * xa.z
             + __uint_as_float(wv.y & 0xffff0000u) * xa.w
             + __uint_as_float(wv.z << 16)         * xb.x
             + __uint_as_float(wv.z & 0xffff0000u) * xb.y
             + __uint_as_float(wv.w << 16)         * xb.z
             + __uint_as_float(wv.w & 0xffff0000u) * xb.w;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (add_to_y) {
            Y[n] += acc;
        } else {
            Y[n] = acc;
        }
    }
}

__global__ void k_dequant_bf16_f16(
    const uint16_t* __restrict__ W,
    __half* __restrict__ dst,
    int total_elems
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = i4 << 2;
    if (base + 3 < total_elems) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(W) + i4);
        const float f0 = bf16_to_f32((uint16_t)(v.x & 0xffffu));
        const float f1 = bf16_to_f32((uint16_t)(v.x >> 16));
        const float f2 = bf16_to_f32((uint16_t)(v.y & 0xffffu));
        const float f3 = bf16_to_f32((uint16_t)(v.y >> 16));
        const __half2 h01 = __floats2half2_rn(f0, f1);
        const __half2 h23 = __floats2half2_rn(f2, f3);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h01);
        out.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(dst)[i4] = out;
    } else {
        for (int k = base; k < total_elems && k < base + 4; ++k) {
            dst[k] = __float2half(bf16_to_f32(W[k]));
        }
    }
}

__global__ void k_gemv_f32_f32_splitk4_rmsnorm(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ partials,
    int N, int K
) {
    __shared__ float smem[8];
    __shared__ float smem_ss[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    const int s = blockIdx.y;
    const int splits = gridDim.y;
    if (n >= N) return;

    const int k4 = K >> 2;
    const int chunk = (k4 + splits - 1) / splits;
    const int i0 = s * chunk;
    const int i1 = min(k4, i0 + chunk);

    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)n * K);
    const float4* x4 = reinterpret_cast<const float4*>(X);
    float acc = 0.0f;
    if (n == 0) {
        float ss = 0.0f;
        for (int idx = i0 + threadIdx.x; idx < i1; idx += blockDim.x) {
            const float4 wv = __ldg(w4 + idx);
            const float4 xv = __ldg(x4 + idx);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            ss  += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        acc = warp_reduce_sum(acc);
        ss  = warp_reduce_sum(ss);
        if (lane == 0) {
            smem[warp] = acc;
            smem_ss[warp] = ss;
        }
        __syncthreads();
        if (warp == 0) {
            float v  = (lane < 8) ? smem[lane] : 0.0f;
            float vs = (lane < 8) ? smem_ss[lane] : 0.0f;
            v  += __shfl_xor_sync(0xffffffffu, v, 4);
            vs += __shfl_xor_sync(0xffffffffu, vs, 4);
            v  += __shfl_xor_sync(0xffffffffu, v, 2);
            vs += __shfl_xor_sync(0xffffffffu, vs, 2);
            v  += __shfl_xor_sync(0xffffffffu, v, 1);
            vs += __shfl_xor_sync(0xffffffffu, vs, 1);
            if (lane == 0) {
                partials[s] = v;
                partials[N * splits + s] = vs;
            }
        }
    } else {
        for (int idx = i0 + threadIdx.x; idx < i1; idx += blockDim.x) {
            const float4 wv = __ldg(w4 + idx);
            const float4 xv = __ldg(x4 + idx);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) smem[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) partials[n * splits + s] = v;
        }
    }
}

__global__ void k_reduce_splitk_rmsnorm_f32(
    const float* __restrict__ partials,
    float* __restrict__ Y,
    int N, int K, int splits, float eps
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float ss = 0.0f;
    for (int i = 0; i < splits; ++i) {
        ss += partials[N * splits + i];
    }
    const float scale = rsqrtf(ss / (float)K + eps);
    float s = 0.0f;
    for (int i = 0; i < splits; ++i) {
        s += partials[n * splits + i];
    }
    Y[n] = s * scale;
}

__global__ void k_reduce_splitk_rmsnorm_hc_mix_m1(
    const float* __restrict__ partials,
    const float* __restrict__ scale_w,
    const float* __restrict__ base_w,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int K, int splits, float rms_eps, int sinkhorn_iters, float hc_eps
) {
    const int lane = threadIdx.x;
    float ss = 0.0f;
    for (int i = 0; i < splits; ++i) {
        ss += partials[24 * splits + i];
    }
    const float rms_scale = rsqrtf(ss / (float)K + rms_eps);

    float mx_val = 0.0f;
    if (lane < 24) {
        float s = 0.0f;
        for (int i = 0; i < splits; ++i) {
            s += partials[lane * splits + i];
        }
        mx_val = s * rms_scale;
    }

    const float s_pre = scale_w[0];
    const float s_post = scale_w[1];
    const float s_comb = scale_w[2];

    if (lane < 4) {
        const float ap = mx_val * s_pre + base_w[lane];
        pre_out[lane] = (1.0f / (1.0f + expf(-ap))) + hc_eps;
    } else if (lane < 8) {
        const float ao = mx_val * s_post + base_w[lane];
        post_out[lane - 4] = 2.0f / (1.0f + expf(-ao));
    }

    const float comb_in = __shfl_sync(0xffffffffu, mx_val, (lane < 16) ? (lane + 8) : 0);
    const float b_comb = (lane < 16) ? base_w[8 + lane] : 0.0f;
    float cv = comb_in * s_comb + b_comb;

    float rmax = fmaxf(cv, __shfl_xor_sync(0xffffffffu, cv, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    cv = expf(cv - rmax);
    float rsum = cv + __shfl_xor_sync(0xffffffffu, cv, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    cv = cv / rsum + hc_eps;

    float csum = cv + __shfl_xor_sync(0xffffffffu, cv, 4);
    csum += __shfl_xor_sync(0xffffffffu, csum, 8);
    cv /= (csum + hc_eps);

    for (int it = 1; it < sinkhorn_iters; ++it) {
        float rs = cv + __shfl_xor_sync(0xffffffffu, cv, 1);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2);
        cv /= (rs + hc_eps);

        float cs = cv + __shfl_xor_sync(0xffffffffu, cv, 4);
        cs += __shfl_xor_sync(0xffffffffu, cs, 8);
        cv /= (cs + hc_eps);
    }

    if (lane < 16) {
        comb_out[lane] = cv;
    }
}

__global__ void k_gemv_f32_f32_splitk_rmsnorm_mt(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ partials,
    int M, int N, int K
) {
    __shared__ float smem[8][8];
    __shared__ float smem_ss[8][8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    const int s = blockIdx.y;
    const int splits = gridDim.y;
    if (n >= N) return;

    const int k4 = K >> 2;
    const int chunk = (k4 + splits - 1) / splits;
    const int i0 = s * chunk;
    const int i1 = min(k4, i0 + chunk);
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)n * K);
    const int stride_m = (N + 1) * splits;

    float acc[8];
    float ss[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
        ss[m] = 0.0f;
    }

    if (n == 0) {
        for (int idx = i0 + threadIdx.x; idx < i1; idx += blockDim.x) {
            const float4 wv = __ldg(w4 + idx);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * K) + idx);
                    acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                    ss[m]  += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const float a = warp_reduce_sum(acc[m]);
                const float b = warp_reduce_sum(ss[m]);
                if (lane == 0) {
                    smem[m][warp] = a;
                    smem_ss[m][warp] = b;
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            for (int m = 0; m < M; ++m) {
                float v  = (lane < 8) ? smem[m][lane] : 0.0f;
                float vs = (lane < 8) ? smem_ss[m][lane] : 0.0f;
                v  += __shfl_xor_sync(0xffffffffu, v, 4);
                vs += __shfl_xor_sync(0xffffffffu, vs, 4);
                v  += __shfl_xor_sync(0xffffffffu, v, 2);
                vs += __shfl_xor_sync(0xffffffffu, vs, 2);
                v  += __shfl_xor_sync(0xffffffffu, v, 1);
                vs += __shfl_xor_sync(0xffffffffu, vs, 1);
                if (lane == 0) {
                    partials[m * stride_m + s] = v;
                    partials[m * stride_m + N * splits + s] = vs;
                }
            }
        }
    } else {
        for (int idx = i0 + threadIdx.x; idx < i1; idx += blockDim.x) {
            const float4 wv = __ldg(w4 + idx);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * K) + idx);
                    acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const float a = warp_reduce_sum(acc[m]);
                if (lane == 0) smem[m][warp] = a;
            }
        }
        __syncthreads();
        if (warp == 0) {
            for (int m = 0; m < M; ++m) {
                float v = (lane < 8) ? smem[m][lane] : 0.0f;
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) partials[m * stride_m + n * splits + s] = v;
            }
        }
    }
}

__global__ void k_reduce_splitk_rmsnorm_hc_mix_mt(
    const float* __restrict__ partials,
    const float* __restrict__ scale_w,
    const float* __restrict__ base_w,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int M, int K, int splits, float rms_eps, int sinkhorn_iters, float hc_eps
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    if (m >= M) return;

    const float* pm = partials + (size_t)m * (25 * splits);
    float ss = 0.0f;
    for (int i = 0; i < splits; ++i) ss += pm[24 * splits + i];
    const float rms_scale = rsqrtf(ss / (float)K + rms_eps);

    float mx_val = 0.0f;
    if (lane < 24) {
        float s = 0.0f;
        for (int i = 0; i < splits; ++i) s += pm[lane * splits + i];
        mx_val = s * rms_scale;
    }

    const float s_pre = scale_w[0];
    const float s_post = scale_w[1];
    const float s_comb = scale_w[2];

    if (lane < 4) {
        const float ap = mx_val * s_pre + base_w[lane];
        pre_out[m * 4 + lane] = (1.0f / (1.0f + expf(-ap))) + hc_eps;
    } else if (lane < 8) {
        const float ao = mx_val * s_post + base_w[lane];
        post_out[m * 4 + (lane - 4)] = 2.0f / (1.0f + expf(-ao));
    }

    const float comb_in = __shfl_sync(0xffffffffu, mx_val, (lane < 16) ? (lane + 8) : 0);
    const float b_comb = (lane < 16) ? base_w[8 + lane] : 0.0f;
    float cv = comb_in * s_comb + b_comb;

    float rmax = fmaxf(cv, __shfl_xor_sync(0xffffffffu, cv, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    cv = expf(cv - rmax);
    float rsum = cv + __shfl_xor_sync(0xffffffffu, cv, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    cv = cv / rsum + hc_eps;

    float csum = cv + __shfl_xor_sync(0xffffffffu, cv, 4);
    csum += __shfl_xor_sync(0xffffffffu, csum, 8);
    cv /= (csum + hc_eps);

    for (int it = 1; it < sinkhorn_iters; ++it) {
        float rs = cv + __shfl_xor_sync(0xffffffffu, cv, 1);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2);
        cv /= (rs + hc_eps);

        float cs = cv + __shfl_xor_sync(0xffffffffu, cv, 4);
        cs += __shfl_xor_sync(0xffffffffu, cs, 8);
        cv /= (cs + hc_eps);
    }

    if (lane < 16) {
        comb_out[m * 16 + lane] = cv;
    }
}

}

