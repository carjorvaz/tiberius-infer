#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float infire_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float infire_round_f16_f32(float v) {
    return __half2float(__float2half(v));
}

__device__ __forceinline__ double infire_rope_freq_f64(int pair_idx, float theta) {
    return exp(-((double)(2 * pair_idx) * (1.0 / 64.0)) * log((double)theta));
}

__device__ __forceinline__ void infire_rope_sincos_f64(
    int pos,
    int pair_idx,
    float theta,
    float& sn,
    float& cs
) {
    const double ang_raw = (double)pos * infire_rope_freq_f64(pair_idx, theta);
    const double k = rint(ang_raw * 0.159154943091895335768883763372514362);
    const double ang = fma(k, -6.283185307179586231995926937088370323, ang_raw);
    sincosf((float)ang, &sn, &cs);
}

__device__ __forceinline__ float infire_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (ov > v) v = ov;
    }
    return v;
}

__device__ __forceinline__ int infire_warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float infire_warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float infire_finish_block_sum_8(const float* sh, int lane) {
    float r = (lane < 8) ? sh[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        r += __shfl_xor_sync(0xFFFFFFFFu, r, off);
    }
    return __shfl_sync(0xFFFFFFFFu, r, 0);
}

__device__ __forceinline__ void infire_quantize_q8_1_warp_p(
    float v0,
    float v1,
    int4* q12_row,
    float4* ds4_ptr,
    int lane,
    int hi
) {
    float amax = infire_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    float d = __fdiv_rn(amax, 127.0f);
    float inv = (d > 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int qsum = infire_warp_sum_i32(q0 + q1);

    int pair1_lo = (q0 & 0xFF) | ((q1 & 0xFF) << 8);
    int pair1_hi = __shfl_down_sync(0xFFFFFFFFu, pair1_lo, 1);
    int w1_0 = pair1_lo | (pair1_hi << 16);
    int w1_1 = __shfl_down_sync(0xFFFFFFFFu, w1_0, 2);

    float s1 = d * (float)qsum;
    int w2_0 = 0;
    int w2_1 = 0;
    float dr = 0.0f;
    float s_tot = s1;

    if (hi) {
        float r0 = v0 - d * (float)q0;
        float r1 = v1 - d * (float)q1;
        float rmax = infire_warp_max(fmaxf(fabsf(r0), fabsf(r1)));
        dr = __fdiv_rn(rmax, 127.0f);
        float invr = (dr > 0.0f) ? __fdiv_rn(1.0f, dr) : 0.0f;
        int rq0 = max(-127, min(127, __float2int_rn(r0 * invr)));
        int rq1 = max(-127, min(127, __float2int_rn(r1 * invr)));
        int rsum = infire_warp_sum_i32(rq0 + rq1);
        int pair2_lo = (rq0 & 0xFF) | ((rq1 & 0xFF) << 8);
        int pair2_hi = __shfl_down_sync(0xFFFFFFFFu, pair2_lo, 1);
        w2_0 = pair2_lo | (pair2_hi << 16);
        w2_1 = __shfl_down_sync(0xFFFFFFFFu, w2_0, 2);
        s_tot = s1 + dr * (float)rsum;
    }

    if ((lane & 3) == 0) {
        q12_row[lane >> 2] = make_int4(w1_0, w1_1, w2_0, w2_1);
    }
    if (lane == 0) {
        *ds4_ptr = make_float4(d, dr, s_tot, 0.0f);
    }
}

template <int EPL>
__device__ __forceinline__ void hy4_router_topk_warp_impl(
    const float* __restrict__ lg,
    const float* __restrict__ bias,
    int32_t* __restrict__ idx_row,
    float* __restrict__ w_row,
    int E,
    int K,
    float scale,
    int lane
) {
    float lp[EPL];
    float ls[EPL];
#pragma unroll
    for (int r = 0; r < EPL; ++r) {
        int idx = r * 32 + lane;
        if (idx < E) {
            float p = infire_sigmoidf(__ldg(lg + idx));
            lp[r] = p;
            ls[r] = p + __ldg(bias + idx);
        } else {
            lp[r] = 0.0f;
            ls[r] = -3.0e38f;
        }
    }

    float p0_fallback = __shfl_sync(0xFFFFFFFFu, lp[0], 0);
    int my_i = 0;
    float my_p = 0.0f;
    float sum = 0.0f;

    for (int k = 0; k < K; ++k) {
        float bv = ls[0];
        int bi = lane;
        float bp = lp[0];
#pragma unroll
        for (int r = 1; r < EPL; ++r) {
            int cand = r * 32 + lane;
            if (ls[r] > bv) {
                bv = ls[r];
                bi = cand;
                bp = lp[r];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            float op = __shfl_down_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
        bp = __shfl_sync(0xFFFFFFFFu, bp, 0);
        if ((unsigned)bi >= (unsigned)E) {
            bi = 0;
            bp = p0_fallback;
        }
        int owner = bi & 31;
        int slot = bi >> 5;
        if (lane == owner) {
#pragma unroll
            for (int r = 0; r < EPL; ++r) {
                if (r == slot) {
                    ls[r] = -3.0e38f;
                }
            }
        }
        sum += bp;
        if (lane == k) {
            my_i = bi;
            my_p = bp;
        }
    }

    if (lane < K) {
        float inv = scale / (sum + 1e-20f);
        idx_row[lane] = my_i;
        w_row[lane] = my_p * inv;
    }
}

extern "C" __global__ __launch_bounds__(128) void k_hy4_router_topk_warp(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ idx_out,
    float* __restrict__ w_out,
    int E,
    int K,
    float scale,
    int M
) {
    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int warps_per_block = (int)blockDim.x >> 5;
    int m = (int)blockIdx.x * warps_per_block + warp_id;
    if (m >= M || E <= 0 || K <= 0 || K > 32) return;

    const float* lg = logits + (size_t)m * E;
    int32_t* idx_row = idx_out + (size_t)m * K;
    float* w_row = w_out + (size_t)m * K;

    if (E <= 256) {
        hy4_router_topk_warp_impl<8>(lg, bias, idx_row, w_row, E, K, scale, lane);
    } else if (E <= 512) {
        hy4_router_topk_warp_impl<16>(lg, bias, idx_row, w_row, E, K, scale, lane);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_hy4_mla_latent_frontend(
    const float* __restrict__ q_a,
    const float* __restrict__ q_a_norm_w,
    float* __restrict__ out_qr_f32_opt,
    int4* __restrict__ q12_out_opt,
    float4* __restrict__ ds4_out_opt,
    const float* __restrict__ kv_a,
    const float* __restrict__ kv_a_norm_w,
    uint8_t* __restrict__ kv_cache_out,
    const int32_t* __restrict__ phys_slots,
    const int32_t* __restrict__ pos_arr,
    int q_dim,
    int M,
    float theta,
    float eps,
    int fp16_round,
    int hi,
    int kv_q8
) {
    __shared__ float sh_q[8];
    __shared__ float sh_kv[8];

    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* q_row = q_a + (size_t)m * q_dim;
    const float* kv_row = kv_a + (size_t)m * 576;

    const bool do_q8 = (q12_out_opt != nullptr) && (ds4_out_opt != nullptr) && ((q_dim & 63) == 0);
    float q_ss = 0.0f;
    if (do_q8) {
        const int nb = q_dim >> 6;
        const float2* x2 = reinterpret_cast<const float2*>(q_row);
        for (int b = warp; b < nb; b += 8) {
            const float2 v = __ldg(x2 + b * 32 + lane);
            q_ss += v.x * v.x + v.y * v.y;
        }
    } else if ((q_dim & 3) == 0) {
        const int q4 = q_dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(q_row);
        for (int d = tid; d < q4; d += 256) {
            const float4 v = __ldg(x4 + d);
            q_ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int d = tid; d < q_dim; d += 256) {
            const float v = __ldg(q_row + d);
            q_ss += v * v;
        }
    }
    q_ss = infire_warp_sum_f32(q_ss);

    const float kv0 = __ldg(kv_row + 2 * tid);
    const float kv1 = __ldg(kv_row + 2 * tid + 1);
    float kv_ss = infire_warp_sum_f32(kv0 * kv0 + kv1 * kv1);

    if (lane == 0) {
        sh_q[warp] = q_ss;
        sh_kv[warp] = kv_ss;
    }
    __syncthreads();

    const float q_inv = rsqrtf(infire_finish_block_sum_8(sh_q, lane) / (float)q_dim + eps);
    const float kv_inv = rsqrtf(infire_finish_block_sum_8(sh_kv, lane) / 512.0f + eps);

    {
        const float x0 = kv0 * kv_inv * __ldg(kv_a_norm_w + 2 * tid);
        const float x1 = kv1 * kv_inv * __ldg(kv_a_norm_w + 2 * tid + 1);
        const int slot = phys_slots[m];

        if (kv_q8) {
            const float amax = infire_warp_max(fmaxf(fabsf(x0), fabsf(x1)));
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(x0 * inv_sc)));
            const int q1 = max(-127, min(127, __float2int_rn(x1 * inv_sc)));

            uint8_t* dst = kv_cache_out + (size_t)slot * 656;
            reinterpret_cast<int8_t*>(dst)[2 * tid] = (int8_t)q0;
            reinterpret_cast<int8_t*>(dst)[2 * tid + 1] = (int8_t)q1;
            if (lane == 0) {
                reinterpret_cast<uint16_t*>(dst + 512)[warp] = __half_as_ushort(__float2half(sc));
            }
            if (tid < 32) {
                float sn, cs;
                infire_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
                const float k0 = __ldg(kv_row + 512 + 2 * tid);
                const float k1 = __ldg(kv_row + 512 + 2 * tid + 1);
                uint16_t* kpe = reinterpret_cast<uint16_t*>(dst + 528);
                kpe[2 * tid] = __half_as_ushort(__float2half(k0 * cs - k1 * sn));
                kpe[2 * tid + 1] = __half_as_ushort(__float2half(k0 * sn + k1 * cs));
            }
        } else {
            uint16_t* dst = reinterpret_cast<uint16_t*>(kv_cache_out) + (size_t)slot * 576;
            dst[2 * tid] = __half_as_ushort(__float2half(x0));
            dst[2 * tid + 1] = __half_as_ushort(__float2half(x1));
            if (tid < 32) {
                float sn, cs;
                infire_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
                const float k0 = __ldg(kv_row + 512 + 2 * tid);
                const float k1 = __ldg(kv_row + 512 + 2 * tid + 1);
                dst[512 + 2 * tid] = __half_as_ushort(__float2half(k0 * cs - k1 * sn));
                dst[512 + 2 * tid + 1] = __half_as_ushort(__float2half(k0 * sn + k1 * cs));
            }
        }
    }

    if (do_q8) {
        const int nb = q_dim >> 6;
        const int k8 = q_dim >> 3;
        const float2* x2 = reinterpret_cast<const float2*>(q_row);
        const float2* w2 = q_a_norm_w ? reinterpret_cast<const float2*>(q_a_norm_w) : nullptr;
        float2* y2 = out_qr_f32_opt
            ? reinterpret_cast<float2*>(out_qr_f32_opt + (size_t)m * q_dim)
            : nullptr;

        for (int b = warp; b < nb; b += 8) {
            const int idx = b * 32 + lane;
            float2 v = __ldg(x2 + idx);
            if (w2) {
                const float2 w = __ldg(w2 + idx);
                v.x = v.x * q_inv * w.x;
                v.y = v.y * q_inv * w.y;
            } else {
                v.x *= q_inv;
                v.y *= q_inv;
            }
            if (fp16_round) {
                v.x = infire_round_f16_f32(v.x);
                v.y = infire_round_f16_f32(v.y);
            }
            if (y2) y2[idx] = v;
            infire_quantize_q8_1_warp_p(
                v.x, v.y,
                q12_out_opt + (size_t)m * k8 + (size_t)b * 8,
                ds4_out_opt + (size_t)m * nb + b,
                lane, hi
            );
        }
    } else if (out_qr_f32_opt != nullptr) {
        float* y_row = out_qr_f32_opt + (size_t)m * q_dim;
        if ((q_dim & 3) == 0) {
            const int q4 = q_dim >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(q_row);
            const float4* w4 = q_a_norm_w ? reinterpret_cast<const float4*>(q_a_norm_w) : nullptr;
            float4* y4 = reinterpret_cast<float4*>(y_row);
            for (int d = tid; d < q4; d += 256) {
                float4 v = __ldg(x4 + d);
                if (w4) {
                    const float4 w = __ldg(w4 + d);
                    v.x = v.x * q_inv * w.x;
                    v.y = v.y * q_inv * w.y;
                    v.z = v.z * q_inv * w.z;
                    v.w = v.w * q_inv * w.w;
                } else {
                    v.x *= q_inv;
                    v.y *= q_inv;
                    v.z *= q_inv;
                    v.w *= q_inv;
                }
                if (fp16_round) {
                    v.x = infire_round_f16_f32(v.x);
                    v.y = infire_round_f16_f32(v.y);
                    v.z = infire_round_f16_f32(v.z);
                    v.w = infire_round_f16_f32(v.w);
                }
                y4[d] = v;
            }
        } else {
            for (int d = tid; d < q_dim; d += 256) {
                float v = __ldg(q_row + d) * q_inv * (q_a_norm_w ? __ldg(q_a_norm_w + d) : 1.0f);
                y_row[d] = fp16_round ? infire_round_f16_f32(v) : v;
            }
        }
    }
}
