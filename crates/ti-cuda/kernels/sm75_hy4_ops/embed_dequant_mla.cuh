#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float round_f16_f32(float v) {
    return __half2float(__float2half(v));
}

__device__ __forceinline__ double ops_rope_freq_f64(int pair_idx, float theta) {
    return exp(-((double)(2 * pair_idx) * (1.0 / 64.0)) * log((double)theta));
}

__device__ __forceinline__ void ops_rope_sincos_from_freq_f64(
    int pos,
    double freq,
    float& sn,
    float& cs
) {
    const double ang_raw = (double)pos * freq;
    const double k = rint(ang_raw * 0.159154943091895335768883763372514362);
    const double ang = fma(k, -6.283185307179586231995926937088370323, ang_raw);
    sincosf((float)ang, &sn, &cs);
}

__device__ __forceinline__ void ops_rope_sincos_f64(
    int pos,
    int pair_idx,
    float theta,
    float& sn,
    float& cs
) {
    ops_rope_sincos_from_freq_f64(pos, ops_rope_freq_f64(pair_idx, theta), sn, cs);
}

__device__ __forceinline__ float expf_poly_cpu(float x) {
    float t = fminf(88.0f, fmaxf(-88.0f, x));
    float k = rintf(t * 1.4426950408889634f);
    float f = fmaf(-k, 1.4286068203094172e-6f, fmaf(-k, 0.693145751953125f, t));
    float p = fmaf(1.9875691500e-4f, f, 1.3981999507e-3f);
    p = fmaf(p, f, 8.3334519073e-3f);
    p = fmaf(p, f, 4.1665795894e-2f);
    p = fmaf(p, f, 1.6666665459e-1f);
    p = fmaf(p, f, 0.5f);
    p = fmaf(p, f * f, 1.0f + f);
    int ki = __float2int_rn(k);
    float sc2 = (ki <= -127) ? 0.0f : __int_as_float((ki + 127) << 23);
    return p * sc2;
}

__device__ __forceinline__ float block_sum_256(float v, float* sh) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    int w = threadIdx.x >> 5;
    int l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = (l < 8) ? sh[l] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        r += __shfl_xor_sync(0xFFFFFFFFu, r, off);
    }
    return __shfl_sync(0xFFFFFFFFu, r, 0);
}

extern "C" __global__ __launch_bounds__(256) void k_embed_s8k_hc_f32(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ ids,
    float* __restrict__ x,
    int M,
    int HID
) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tok = ids[m];
    int n_sb = HID >> 8;
    const uint8_t* row = W + (size_t)tok * n_sb * 262;
    for (int d = (int)threadIdx.x; d < HID; d += 256) {
        int sb = d >> 8;
        int i = d & 255;
        int g = i >> 6;
        const uint8_t* blk = row + sb * 262;
        uint16_t hb = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float eff = fp16_bits_to_f32(hb) * ((float)blk[2 + g] / 255.0f);
        float v = (float)(int8_t)blk[6 + i] * eff;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            x[((size_t)m * 4 + h) * HID + d] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w_opt,
    float* __restrict__ out,
    int D,
    int M,
    float eps,
    int fp16_round
) {
    __shared__ float sh[8];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x;
    const float* xr = x + (size_t)m * D;
    float* yr = out + (size_t)m * D;
    if ((D & 3) == 0) {
        int D4 = D >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float4* y4 = reinterpret_cast<float4*>(yr);
        const float4* w4 = w_opt ? reinterpret_cast<const float4*>(w_opt) : nullptr;
        float ss = 0.0f;
        for (int d = tid; d < D4; d += 256) {
            float4 v = __ldg(x4 + d);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = block_sum_256(ss, sh);
        float inv = rsqrtf(ss / (float)D + eps);
        for (int d = tid; d < D4; d += 256) {
            float4 v = __ldg(x4 + d);
            if (w4) {
                float4 w = __ldg(w4 + d);
                v.x = v.x * inv * w.x;
                v.y = v.y * inv * w.y;
                v.z = v.z * inv * w.z;
                v.w = v.w * inv * w.w;
            } else {
                v.x *= inv;
                v.y *= inv;
                v.z *= inv;
                v.w *= inv;
            }
            if (fp16_round) {
                v.x = round_f16_f32(v.x);
                v.y = round_f16_f32(v.y);
                v.z = round_f16_f32(v.z);
                v.w = round_f16_f32(v.w);
            }
            y4[d] = v;
        }
    } else {
        float ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float v = xr[d];
            ss += v * v;
        }
        ss = block_sum_256(ss, sh);
        float inv = rsqrtf(ss / (float)D + eps);
        for (int d = tid; d < D; d += 256) {
            float v = xr[d] * inv * (w_opt ? w_opt[d] : 1.0f);
            yr[d] = fp16_round ? round_f16_f32(v) : v;
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void k_rope64_interleaved_f32(
    float* __restrict__ x,
    const int32_t* __restrict__ pos_arr,
    int row_stride,
    int offset_in_row,
    int head_stride,
    int n_heads,
    float theta,
    int M
) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int i = (int)threadIdx.x;
    if (h >= n_heads || m >= M || i >= 32) return;

    int pos = pos_arr[m];
    float sn, cs;
    ops_rope_sincos_f64(pos, i, theta, sn, cs);

    float* p = x + (size_t)m * row_stride + (size_t)h * head_stride + offset_in_row;
    float x0 = p[2 * i];
    float x1 = p[2 * i + 1];
    p[2 * i] = x0 * cs - x1 * sn;
    p[2 * i + 1] = x0 * sn + x1 * cs;
}

extern "C" __global__ __launch_bounds__(512) void k_engram_rows_f32(
    const uint8_t* __restrict__ raw_100,
    const float* __restrict__ lnw_16x96,
    const uint8_t* __restrict__ valid,
    float* __restrict__ er_out,
    int M
) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int c = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    const uint8_t* row = raw_100 + ((size_t)m * 16 + c) * 100;
    float scale;
    memcpy(&scale, row, 4);

    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        v[j] = (float)(int8_t)row[4 + lane + 32 * j] * scale;
        ss += v[j] * v[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    float inv = rsqrtf(ss / 96.0f + 1.1920929e-7f);
    float vm = valid[(size_t)m * 16 + c] ? 1.0f : 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int col = lane + 32 * j;
        er_out[(size_t)m * 1536 + c * 96 + col] = v[j] * inv * lnw_16x96[c * 96 + col] * vm;
    }
}

extern "C" __global__ __launch_bounds__(256) void k_engram_apply_f32(
    float* __restrict__ x,
    const float* __restrict__ kv,
    const float* __restrict__ kvb,
    const float* __restrict__ egate,
    const float* __restrict__ pre_gamma,
    const float* __restrict__ hcs,
    const uint8_t* __restrict__ valid,
    int M,
    int HID
) {
    __shared__ float sh4[4][8];
    __shared__ float s_res[4];
    int m = (int)blockIdx.x;
    int j = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (m >= M || j >= 4) return;
    const float EPS = 1.1920929e-7f;

    int anyv = 0;
    for (int c = 0; c < 16; ++c) {
        anyv |= valid[(size_t)m * 16 + c] ? 1 : 0;
    }
    if (!anyv) return;

    float* xs = x + ((size_t)m * 4 + j) * HID;
    const float* key = kv + ((size_t)j * M + m) * HID;
    const float* val = kv + ((size_t)4 * M + m) * HID;

    if (HID == 3072) {
        float4* xs4 = reinterpret_cast<float4*>(xs);
        const float4* key4 = reinterpret_cast<const float4*>(key);
        const float4* val4 = reinterpret_cast<const float4*>(val);
        const float4* kb4 = reinterpret_cast<const float4*>(kvb + j * 3072);
        const float4* vb4 = reinterpret_cast<const float4*>(kvb + 4 * 3072);
        const float4* eg4 = reinterpret_cast<const float4*>(egate + j * 3072);
        const float4* pg4 = reinterpret_cast<const float4*>(pre_gamma);
        const float4* hc4 = reinterpret_cast<const float4*>(hcs + j * 3072);

        float4 va[3];
        float4 vv[3];
        float sx = 0.0f, sk = 0.0f, sv = 0.0f, rdot = 0.0f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            float4 a = __ldg(xs4 + idx);
            float4 k0 = __ldg(key4 + idx);
            float4 kb = __ldg(kb4 + idx);
            float4 k = make_float4(k0.x + kb.x, k0.y + kb.y, k0.z + kb.z, k0.w + kb.w);
            float4 v0 = __ldg(val4 + idx);
            float4 vb = __ldg(vb4 + idx);
            float4 v = make_float4(v0.x + vb.x, v0.y + vb.y, v0.z + vb.z, v0.w + vb.w);
            float4 eg = __ldg(eg4 + idx);
            va[i] = a;
            vv[i] = v;
            sx += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            sk += k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w;
            sv += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            rdot += a.x * k.x * eg.x + a.y * k.y * eg.y + a.z * k.z * eg.z + a.w * k.w * eg.w;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sx += __shfl_xor_sync(0xFFFFFFFFu, sx, off);
            sk += __shfl_xor_sync(0xFFFFFFFFu, sk, off);
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, off);
            rdot += __shfl_xor_sync(0xFFFFFFFFu, rdot, off);
        }
        int warp = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) {
            sh4[0][warp] = sx;
            sh4[1][warp] = sk;
            sh4[2][warp] = sv;
            sh4[3][warp] = rdot;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh4[tid][w];
            s_res[tid] = sum;
        }
        __syncthreads();
        float xi = rsqrtf(s_res[0] * (1.0f / 3072.0f) + EPS);
        float ki = rsqrtf(s_res[1] * (1.0f / 3072.0f) + EPS);
        float vi = rsqrtf(s_res[2] * (1.0f / 3072.0f) + EPS);
        float dot = (s_res[3] * xi * ki) * rsqrtf(3072.0f);
        float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        float gate = sigmoidf_(dot < 0.0f ? -mag : mag);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            float4 pg = __ldg(pg4 + idx);
            float4 hc = __ldg(hc4 + idx);
            float4 a = va[i];
            float4 v = vv[i];
            a.x += (v.x * vi * pg.x) * (gate + hc.x);
            a.y += (v.y * vi * pg.y) * (gate + hc.y);
            a.z += (v.z * vi * pg.z) * (gate + hc.z);
            a.w += (v.w * vi * pg.w) * (gate + hc.w);
            xs4[idx] = a;
        }
        return;
    }

    float sx = 0.0f, sk = 0.0f, sv = 0.0f;
    for (int d = tid; d < HID; d += 256) {
        float a = xs[d];
        float k = key[d] + kvb[j * HID + d];
        float v = val[d] + kvb[4 * HID + d];
        sx += a * a;
        sk += k * k;
        sv += v * v;
    }
    sx = block_sum_256(sx, sh4[0]);
    sk = block_sum_256(sk, sh4[0]);
    sv = block_sum_256(sv, sh4[0]);
    float xi = rsqrtf(sx / (float)HID + EPS);
    float ki = rsqrtf(sk / (float)HID + EPS);
    float vi = rsqrtf(sv / (float)HID + EPS);

    float dot = 0.0f;
    for (int d = tid; d < HID; d += 256) {
        float a = xs[d];
        float k = key[d] + kvb[j * HID + d];
        dot += (a * xi) * (k * ki) * egate[j * HID + d];
    }
    dot = block_sum_256(dot, sh4[0]) / sqrtf((float)HID);
    float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    float gate = sigmoidf_(dot < 0.0f ? -mag : mag);

    for (int d = tid; d < HID; d += 256) {
        float v = val[d] + kvb[4 * HID + d];
        xs[d] += (v * vi * pre_gamma[d]) * (gate + hcs[j * HID + d]);
    }
}

extern "C" __global__ __launch_bounds__(256) void k_kv_write_paged_f16(
    const float* __restrict__ kv_a,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ cache_f16,
    const int32_t* __restrict__ phys_slots,
    const int32_t* __restrict__ pos_arr,
    int M,
    float theta,
    float eps
) {
    __shared__ float sh[8];
    int m = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (m >= M) return;

    const float* row = kv_a + (size_t)m * 576;
    float v0 = row[2 * tid], v1 = row[2 * tid + 1];
    float ss = block_sum_256(v0 * v0 + v1 * v1, sh);
    float inv = rsqrtf(ss / 512.0f + eps);

    int slot = phys_slots[m];
    uint16_t* dst = cache_f16 + (size_t)slot * 576;
    dst[2 * tid] = __half_as_ushort(__float2half(v0 * inv * norm_w[2 * tid]));
    dst[2 * tid + 1] = __half_as_ushort(__float2half(v1 * inv * norm_w[2 * tid + 1]));

    if (tid < 32) {
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
        float k0 = row[512 + 2 * tid], k1 = row[512 + 2 * tid + 1];
        dst[512 + 2 * tid] = __half_as_ushort(__float2half(k0 * cs - k1 * sn));
        dst[512 + 2 * tid + 1] = __half_as_ushort(__float2half(k0 * sn + k1 * cs));
    }
}

extern "C" __global__ __launch_bounds__(256) void k_kv_write_paged_q8(
    const float* __restrict__ kv_a,
    const float* __restrict__ norm_w,
    uint8_t* __restrict__ cache_q8,
    const int32_t* __restrict__ phys_slots,
    const int32_t* __restrict__ pos_arr,
    int M,
    float theta,
    float eps
) {
    __shared__ float sh[8];
    int m = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (m >= M) return;

    const float* row = kv_a + (size_t)m * 576;
    float v0 = row[2 * tid], v1 = row[2 * tid + 1];
    float ss = block_sum_256(v0 * v0 + v1 * v1, sh);
    float inv = rsqrtf(ss / 512.0f + eps);

    float x0 = v0 * inv * norm_w[2 * tid];
    float x1 = v1 * inv * norm_w[2 * tid + 1];
    float amax = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(x0 * inv_sc)));
    int q1 = max(-127, min(127, __float2int_rn(x1 * inv_sc)));

    int slot = phys_slots[m];
    uint8_t* dst = cache_q8 + (size_t)slot * 656;
    ((int8_t*)dst)[2 * tid] = (int8_t)q0;
    ((int8_t*)dst)[2 * tid + 1] = (int8_t)q1;
    if ((tid & 31) == 0) {
        reinterpret_cast<uint16_t*>(dst + 512)[tid >> 5] = __half_as_ushort(__float2half(sc));
    }

    if (tid < 32) {
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
        float k0 = row[512 + 2 * tid], k1 = row[512 + 2 * tid + 1];
        uint16_t* kpe = reinterpret_cast<uint16_t*>(dst + 528);
        kpe[2 * tid] = __half_as_ushort(__float2half(k0 * cs - k1 * sn));
        kpe[2 * tid + 1] = __half_as_ushort(__float2half(k0 * sn + k1 * cs));
    }
}

__device__ __forceinline__ int sk_sb_bytes(int code_id) {
    return (code_id == 3) ? 102
         : (code_id == 4) ? 134
         : (code_id == 5) ? 166
         : (code_id == 6) ? 198
         : 262;
}

__device__ __forceinline__ float sk_half_bias(int code_id) {
    return (code_id == 3) ? 3.5f
         : (code_id == 4) ? 7.5f
         : (code_id == 5) ? 15.5f
         : (code_id == 6) ? 31.5f
         : 0.0f;
}

__device__ __forceinline__ float sk_decode_elem(
    const uint8_t* blk,
    int code_id,
    float half_bias,
    int i,
    float eff
) {
    const uint8_t* pl = blk + 6;
    if (code_id == 8) {
        return (float)(int8_t)pl[i] * eff;
    } else if (code_id == 3) {
        int q2 = (pl[i >> 2] >> ((i & 3) * 2)) & 3;
        int hb = (pl[64 + (i >> 3)] >> (i & 7)) & 1;
        return ((float)(q2 | (hb << 2)) - half_bias) * eff;
    } else {
        uint8_t nb = pl[i >> 1];
        int q = (i & 1) ? ((nb >> 4) & 0x0F) : (nb & 0x0F);
        if (code_id == 5) {
            q |= ((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4;
        } else if (code_id == 6) {
            q |= ((pl[128 + (i >> 2)] >> ((i & 3) * 2)) & 3) << 4;
        }
        return ((float)q - half_bias) * eff;
    }
}

extern "C" __global__ __launch_bounds__(256) void k_dequant_sk_matrix_f32(
    const uint8_t* __restrict__ W,
    float* __restrict__ out,
    int N,
    int K,
    int code_id
) {
    int r = (int)blockIdx.x;
    int i = (int)threadIdx.x;
    if (r >= N) return;
    int n_sb = K >> 8;
    int sb_bytes = sk_sb_bytes(code_id);
    float half_bias = sk_half_bias(code_id);

    const uint8_t* row = W + (size_t)r * n_sb * sb_bytes;
    int g = i >> 6;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row + s * sb_bytes;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float eff = fp16_bits_to_f32(dh) * ((float)blk[2 + g] / 255.0f);
        out[(size_t)r * K + s * 256 + i] = sk_decode_elem(blk, code_id, half_bias, i, eff);
    }
}

__device__ __forceinline__ uint32_t ops_load_u32_a2_ldg(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(p16) | ((uint32_t)__ldg(p16 + 1) << 16);
}

__device__ __forceinline__ uint4 ops_pack_8_f32_to_h2_u4(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    const __half2 h0 = __floats2half2_rn(v0, v1);
    const __half2 h1 = __floats2half2_rn(v2, v3);
    const __half2 h2 = __floats2half2_rn(v4, v5);
    const __half2 h3 = __floats2half2_rn(v6, v7);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3)
    );
}

template <int CODE>
__device__ __forceinline__ uint4 ops_decode_sk_sb_lane_f16(
    const uint8_t* __restrict__ blk,
    int lane,
    float eff,
    float neg_bias_eff
) {
    const uint8_t* pl = blk + 6;
    if (CODE == 8) {
        const uint32_t w0 = ops_load_u32_a2_ldg(pl + lane * 8);
        const uint32_t w1 = ops_load_u32_a2_ldg(pl + lane * 8 + 4);
        return ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(w0 & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w0 >> 24) * eff,
            (float)(int8_t)(w1 & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w1 >> 24) * eff
        );
    }
    uint32_t w_lo, w_hi;
    if (CODE == 3) {
        const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl) + lane);
        const uint32_t hm = (uint32_t)__ldg(pl + 64 + lane);
        const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
        const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
        w_lo = __byte_perm(a, b, 0x6420u)
             | ((hm << 2) & 0x00000004u)
             | ((hm << 9) & 0x00000400u)
             | ((hm << 16) & 0x00040000u)
             | ((hm << 23) & 0x04000000u);
        w_hi = __byte_perm(a, b, 0x7531u)
             | ((hm >> 2) & 0x00000004u)
             | ((hm << 5) & 0x00000400u)
             | ((hm << 12) & 0x00040000u)
             | ((hm << 19) & 0x04000000u);
    } else {
        const uint32_t nib4 = ops_load_u32_a2_ldg(pl + lane * 4);
        const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
        const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
        w_lo = __byte_perm(lo_nib, hi_nib, 0x5140u);
        w_hi = __byte_perm(lo_nib, hi_nib, 0x7362u);
        if (CODE == 5) {
            const uint32_t hm = (uint32_t)__ldg(pl + 128 + lane);
            w_lo |= ((hm << 4) & 0x00000010u)
                  | ((hm << 11) & 0x00001000u)
                  | ((hm << 18) & 0x00100000u)
                  | ((hm << 25) & 0x10000000u);
            w_hi |= (hm & 0x00000010u)
                  | ((hm << 7) & 0x00001000u)
                  | ((hm << 14) & 0x00100000u)
                  | ((hm << 21) & 0x10000000u);
        } else if (CODE == 6) {
            const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl + 128) + lane);
            const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
            const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
            w_lo |= __byte_perm(ha, hb, 0x6420u);
            w_hi |= __byte_perm(ha, hb, 0x7531u);
        }
    }
    return ops_pack_8_f32_to_h2_u4(
        fmaf((float)(w_lo & 0xFFu), eff, neg_bias_eff),
        fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_bias_eff),
        fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_bias_eff),
        fmaf((float)(w_lo >> 24), eff, neg_bias_eff),
        fmaf((float)(w_hi & 0xFFu), eff, neg_bias_eff),
        fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_bias_eff),
        fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_bias_eff),
        fmaf((float)(w_hi >> 24), eff, neg_bias_eff)
    );
}

__device__ __forceinline__ uint4 ops_decode_sk_sb_lane_f16_dyn(
    const uint8_t* __restrict__ blk,
    int code_id,
    int lane,
    float eff,
    float half_bias
) {
    const float neg_b = -half_bias * eff;
    if (code_id == 4) return ops_decode_sk_sb_lane_f16<4>(blk, lane, eff, neg_b);
    if (code_id == 5) return ops_decode_sk_sb_lane_f16<5>(blk, lane, eff, neg_b);
    if (code_id == 6) return ops_decode_sk_sb_lane_f16<6>(blk, lane, eff, neg_b);
    if (code_id == 3) return ops_decode_sk_sb_lane_f16<3>(blk, lane, eff, neg_b);
    return ops_decode_sk_sb_lane_f16<8>(blk, lane, eff, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_sk_matrix_f16(
    const uint8_t* __restrict__ W,
    uint16_t* __restrict__ out_f16,
    int N,
    int K,
    int code_id
) {
    const int r = (int)blockIdx.x;
    if (r >= N) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int n_sb = K >> 8;
    const int sb_bytes = sk_sb_bytes(code_id);
    const float half_bias = sk_half_bias(code_id);
    const uint8_t* row = W + (size_t)r * (size_t)n_sb * (size_t)sb_bytes;
    uint4* dst4 = reinterpret_cast<uint4*>(out_f16 + (size_t)r * (size_t)K);

    for (int s = warp; s < n_sb; s += 8) {
        const uint8_t* blk = row + (size_t)s * (size_t)sb_bytes;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        dst4[(size_t)s * 32 + lane] = ops_decode_sk_sb_lane_f16_dyn(blk, code_id, lane, eff, half_bias);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_sk_matrix_f16_v4(
    const uint8_t* __restrict__ W,
    uint16_t* __restrict__ out_f16,
    int N,
    int K,
    int code_id
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const size_t blk_idx = (size_t)blockIdx.x * 8 + (size_t)warp;
    if (blk_idx >= (size_t)N * (size_t)n_sb) return;
    const int g = lane >> 3;
    const int sb_bytes = sk_sb_bytes(code_id);
    const float half_bias = sk_half_bias(code_id);
    const uint8_t* blk = W + blk_idx * (size_t)sb_bytes;
    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
    const float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
    reinterpret_cast<uint4*>(out_f16)[blk_idx * 32 + lane] =
        ops_decode_sk_sb_lane_f16_dyn(blk, code_id, lane, eff, half_bias);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_sk_soa8_f16(
    const uint8_t* __restrict__ W_soa8,
    uint16_t* __restrict__ out_f16,
    int N,
    int K,
    int code_id
) {
    const int n_sb = K >> 8;
    const int blk_t = (int)blockIdx.x;
    const int tile = blk_t / n_sb;
    const int s = blk_t - tile * n_sb;
    if (tile >= (N >> 3)) return;
    const int r = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int q = r >> 2;
    const int sub = r & 3;
    const int g = lane >> 3;
    const int sb8_bytes = sk_sb_bytes(code_id) * 8;
    const float half_bias = sk_half_bias(code_id);
    const uint8_t* sb = W_soa8 + ((size_t)tile * (size_t)n_sb + (size_t)s) * (size_t)sb8_bytes;

    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(sb) + r);
    const uint8_t sc = __ldg(sb + 16 + q * 16 + g * 4 + sub);
    const float eff = fp16_bits_to_f32(dh) * ((float)sc * (1.0f / 255.0f));
    const float neg_b = -half_bias * eff;

    uint4 out_u4;
    if (code_id == 8) {
        const int sp = sub >> 1;
        const int hp = sub & 1;
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2 + sp) * 512) + lane);
        const uint32_t w0 = (hp == 0) ? u.x : u.z;
        const uint32_t w1 = (hp == 0) ? u.y : u.w;
        out_u4 = ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(w0 & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w0 >> 24) * eff,
            (float)(int8_t)(w1 & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w1 >> 24) * eff
        );
    } else {
        uint32_t w_lo, w_hi;
        if (code_id == 3) {
            const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sb + 48 + q * 256) + lane * 4 + sub);
            const uint32_t hm = (uint32_t)__ldg(sb + 560 + q * 128 + lane * 4 + sub);
            const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
            const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
            w_lo = __byte_perm(a, b, 0x6420u)
                 | ((hm << 2) & 0x00000004u)
                 | ((hm << 9) & 0x00000400u)
                 | ((hm << 16) & 0x00040000u)
                 | ((hm << 23) & 0x04000000u);
            w_hi = __byte_perm(a, b, 0x7531u)
                 | ((hm >> 2) & 0x00000004u)
                 | ((hm << 5) & 0x00000400u)
                 | ((hm << 12) & 0x00040000u)
                 | ((hm << 19) & 0x04000000u);
        } else {
            const uint32_t nib4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 48 + q * 512) + lane * 4 + sub);
            const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
            const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
            w_lo = __byte_perm(lo_nib, hi_nib, 0x5140u);
            w_hi = __byte_perm(lo_nib, hi_nib, 0x7362u);
            if (code_id == 5) {
                const uint32_t hm = (uint32_t)__ldg(sb + 1072 + q * 128 + lane * 4 + sub);
                w_lo |= ((hm << 4) & 0x00000010u)
                      | ((hm << 11) & 0x00001000u)
                      | ((hm << 18) & 0x00100000u)
                      | ((hm << 25) & 0x10000000u);
                w_hi |= (hm & 0x00000010u)
                      | ((hm << 7) & 0x00001000u)
                      | ((hm << 14) & 0x00100000u)
                      | ((hm << 21) & 0x10000000u);
            } else if (code_id == 6) {
                const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sb + 1072 + q * 256) + lane * 4 + sub);
                const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
                const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
                w_lo |= __byte_perm(ha, hb, 0x6420u);
                w_hi |= __byte_perm(ha, hb, 0x7531u);
            }
        }
        out_u4 = ops_pack_8_f32_to_h2_u4(
            fmaf((float)(w_lo & 0xFFu), eff, neg_b),
            fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_b),
            fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_b),
            fmaf((float)(w_lo >> 24), eff, neg_b),
            fmaf((float)(w_hi & 0xFFu), eff, neg_b),
            fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_b),
            fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_b),
            fmaf((float)(w_hi >> 24), eff, neg_b)
        );
    }
    const size_t dst_row = (size_t)(tile * 8 + r) * (size_t)K + (size_t)s * 256 + (size_t)lane * 8;
    *reinterpret_cast<uint4*>(out_f16 + dst_row) = out_u4;
}

extern "C" __global__ __launch_bounds__(256) void k_dequant_q8row_f16(
    const uint8_t* __restrict__ W,
    uint16_t* __restrict__ out_f16,
    int N,
    int K
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)N * K;
    if (idx >= total) return;
    int r = (int)(idx / (size_t)K);
    const float* scales = reinterpret_cast<const float*>(W);
    const int8_t* qs = reinterpret_cast<const int8_t*>(W + (size_t)N * 4);
    out_f16[idx] = __half_as_ushort(__float2half((float)qs[idx] * scales[r]));
}

extern "C" __global__ __launch_bounds__(256) void k_f32_to_f16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n
) {
    int idx = (int)(blockIdx.x * 256 + threadIdx.x);
    if (idx >= n) return;
    dst[idx] = __half_as_ushort(__float2half(src[idx]));
}

extern "C" __global__ __launch_bounds__(256) void k_f32_to_f16_v4(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n4
) {
    int idx = (int)(blockIdx.x * 256 + threadIdx.x);
    if (idx >= n4) return;
    float4 v = __ldg(reinterpret_cast<const float4*>(src) + idx);
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

extern "C" __global__ __launch_bounds__(256) void k_mla_prep_q_f32(
    const float* __restrict__ q_b,
    const float* __restrict__ kv_b_f32,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ qa,
    int M,
    int NH,
    float theta,
    int fp16_round
) {
    __shared__ float qs[192];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
    if (tid < 192) {
        qs[tid] = qb_h[tid];
    }
    __syncthreads();

    const float* wk = kv_b_f32 + (size_t)h * 448 * 512;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = 0; i < 192; ++i) {
        float qv = qs[i];
        acc0 += qv * wk[(size_t)i * 512 + 2 * tid];
        acc1 += qv * wk[(size_t)i * 512 + 2 * tid + 1];
    }
    float* qa_h = qa + ((size_t)m * NH + h) * 576;
    qa_h[2 * tid] = fp16_round ? round_f16_f32(acc0) : acc0;
    qa_h[2 * tid + 1] = fp16_round ? round_f16_f32(acc1) : acc1;

    if (tid < 32) {
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
        float q0 = qb_h[192 + 2 * tid];
        float q1 = qb_h[192 + 2 * tid + 1];
        float r0 = q0 * cs - q1 * sn;
        float r1 = q0 * sn + q1 * cs;
        qa_h[512 + 2 * tid] = fp16_round ? round_f16_f32(r0) : r0;
        qa_h[512 + 2 * tid + 1] = fp16_round ? round_f16_f32(r1) : r1;
    }
}

template <int CODE_ID>
__device__ __forceinline__ float4 sk_load_4_f32(const uint8_t* blk, int d) {
    const uint8_t* pl = blk + 6;
    if (CODE_ID == 8) {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(pl + d);
        uint16_t w0 = __ldg(p16);
        uint16_t w1 = __ldg(p16 + 1);
        return make_float4(
            (float)(int8_t)(w0 & 0xFFu),
            (float)(int8_t)(w0 >> 8),
            (float)(int8_t)(w1 & 0xFFu),
            (float)(int8_t)(w1 >> 8)
        );
    } else if (CODE_ID == 4) {
        uint16_t p = __ldg(reinterpret_cast<const uint16_t*>(pl + (d >> 1)));
        return make_float4(
            (float)(int)(p & 0x0Fu) - 7.5f,
            (float)(int)((p >> 4) & 0x0Fu) - 7.5f,
            (float)(int)((p >> 8) & 0x0Fu) - 7.5f,
            (float)(int)(p >> 12) - 7.5f
        );
    } else if (CODE_ID == 5) {
        uint16_t p = __ldg(reinterpret_cast<const uint16_t*>(pl + (d >> 1)));
        uint8_t hb = (__ldg(pl + 128 + (d >> 3)) >> (d & 7)) & 0x0Fu;
        return make_float4(
            (float)((int)(p & 0x0Fu) | (((int)(hb & 1u)) << 4)) - 15.5f,
            (float)((int)((p >> 4) & 0x0Fu) | (((int)((hb >> 1) & 1u)) << 4)) - 15.5f,
            (float)((int)((p >> 8) & 0x0Fu) | (((int)((hb >> 2) & 1u)) << 4)) - 15.5f,
            (float)((int)(p >> 12) | (((int)((hb >> 3) & 1u)) << 4)) - 15.5f
        );
    } else if (CODE_ID == 6) {
        uint16_t p = __ldg(reinterpret_cast<const uint16_t*>(pl + (d >> 1)));
        uint8_t hb = __ldg(pl + 128 + (d >> 2));
        return make_float4(
            (float)((int)(p & 0x0Fu) | (((int)(hb & 3u)) << 4)) - 31.5f,
            (float)((int)((p >> 4) & 0x0Fu) | (((int)((hb >> 2) & 3u)) << 4)) - 31.5f,
            (float)((int)((p >> 8) & 0x0Fu) | (((int)((hb >> 4) & 3u)) << 4)) - 31.5f,
            (float)((int)(p >> 12) | (((int)(hb >> 6)) << 4)) - 31.5f
        );
    } else {
        uint8_t lb = __ldg(pl + (d >> 2));
        uint8_t hb = (__ldg(pl + 64 + (d >> 3)) >> (d & 7)) & 0x0Fu;
        return make_float4(
            (float)((int)(lb & 3u) | (((int)(hb & 1u)) << 2)) - 3.5f,
            (float)((int)((lb >> 2) & 3u) | (((int)((hb >> 1) & 1u)) << 2)) - 3.5f,
            (float)((int)((lb >> 4) & 3u) | (((int)((hb >> 2) & 1u)) << 2)) - 3.5f,
            (float)((int)(lb >> 6) | (((int)((hb >> 3) & 1u)) << 2)) - 3.5f
        );
    }
}

__device__ __forceinline__ float dot4_i8_f32(
    int32_t packed,
    float q0,
    float q1,
    float q2,
    float q3
) {
    float f0 = (float)(int8_t)(packed & 0xFF);
    float f1 = (float)(int8_t)((packed >> 8) & 0xFF);
    float f2 = (float)(int8_t)((packed >> 16) & 0xFF);
    float f3 = (float)(int8_t)(packed >> 24);
    return f0 * q0 + f1 * q1 + f2 * q2 + f3 * q3;
}

__device__ __forceinline__ void acc4_i8_f32(
    int32_t packed,
    float corr,
    float ws,
    float& a0,
    float& a1,
    float& a2,
    float& a3
) {
    a0 = a0 * corr + ws * (float)(int8_t)(packed & 0xFF);
    a1 = a1 * corr + ws * (float)(int8_t)((packed >> 8) & 0xFF);
    a2 = a2 * corr + ws * (float)(int8_t)((packed >> 16) & 0xFF);
    a3 = a3 * corr + ws * (float)(int8_t)(packed >> 24);
}

__device__ __forceinline__ float dot2_h2_f32(uint32_t h2_bits, float q0, float q1) {
    float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    return v.x * q0 + v.y * q1;
}

__device__ __forceinline__ void acc2_h2_f32(
    uint32_t h2_bits,
    float corr,
    float w,
    float& a0,
    float& a1
) {
    float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    a0 = a0 * corr + w * v.x;
    a1 = a1 * corr + w * v.y;
}

template <int CODE_ID, int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_prep_q_accum(
    const float qs[8][192],
    const uint8_t* __restrict__ kv_b_raw,
    float acc0[M_CAP],
    float acc1[M_CAP],
    int h,
    int s,
    int g,
    int M
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = s * 256 + g * 64;

    if (CODE_ID == 0) {
        const float* wk = reinterpret_cast<const float*>(kv_b_raw) + (size_t)h * 448 * 512 + col_base;
        for (int i = warp; i < 192; i += 8) {
            float2 wf = __ldg(reinterpret_cast<const float2*>(wk + (size_t)i * 512) + lane);
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    float qv = qs[m][i];
                    acc0[m] += qv * wf.x;
                    acc1[m] += qv * wf.y;
                }
            }
        }
    } else {
        const int sb_bytes = (CODE_ID == 3) ? 102
                           : (CODE_ID == 4) ? 134
                           : (CODE_ID == 5) ? 166
                           : (CODE_ID == 6) ? 198
                           : 262;
        const size_t row_bytes = (size_t)2 * sb_bytes;
        const uint8_t* wk = kv_b_raw + (size_t)h * 448 * row_bytes + (size_t)s * sb_bytes;
        for (int i = warp; i < 192; i += 8) {
            const uint8_t* blk = wk + (size_t)i * row_bytes;
            float eff = 0.0f;
            if (lane == 0) {
                uint16_t dh = *reinterpret_cast<const uint16_t*>(blk);
                eff = fp16_bits_to_f32(dh) * ((float)blk[2 + g] * (1.0f / 255.0f));
            }
            eff = __shfl_sync(0xFFFFFFFFu, eff, 0);
            float w0, w1;
            if (CODE_ID == 8) {
                uint16_t w2 = __ldg(reinterpret_cast<const uint16_t*>(blk + 6 + g * 64) + lane);
                w0 = (float)(int8_t)(w2 & 0xFFu) * eff;
                w1 = (float)(int8_t)(w2 >> 8) * eff;
            } else if (CODE_ID == 4) {
                uint8_t nb = __ldg(blk + 6 + g * 32 + lane);
                w0 = ((float)(int)(nb & 0x0Fu) - 7.5f) * eff;
                w1 = ((float)(int)(nb >> 4) - 7.5f) * eff;
            } else if (CODE_ID == 5) {
                uint8_t nb = __ldg(blk + 6 + g * 32 + lane);
                uint8_t hb = __ldg(blk + 6 + 128 + g * 8 + (lane >> 2));
                int hsh = (lane & 3) * 2;
                w0 = ((float)((int)(nb & 0x0Fu) | (((int)(hb >> hsh) & 1) << 4)) - 15.5f) * eff;
                w1 = ((float)((int)(nb >> 4) | (((int)(hb >> (hsh + 1)) & 1) << 4)) - 15.5f) * eff;
            } else if (CODE_ID == 6) {
                uint8_t nb = __ldg(blk + 6 + g * 32 + lane);
                uint8_t hb = __ldg(blk + 6 + 128 + g * 16 + (lane >> 1));
                int hsh = (lane & 1) * 4;
                w0 = ((float)((int)(nb & 0x0Fu) | (((int)(hb >> hsh) & 3) << 4)) - 31.5f) * eff;
                w1 = ((float)((int)(nb >> 4) | (((int)(hb >> (hsh + 2)) & 3) << 4)) - 31.5f) * eff;
            } else {
                uint8_t lb = __ldg(blk + 6 + g * 16 + (lane >> 1));
                uint8_t hb = __ldg(blk + 6 + 64 + g * 8 + (lane >> 2));
                int lsh = (lane & 1) * 4;
                int hsh = (lane & 3) * 2;
                w0 = ((float)(((int)(lb >> lsh) & 3) | (((int)(hb >> hsh) & 1) << 2)) - 3.5f) * eff;
                w1 = ((float)(((int)(lb >> (lsh + 2)) & 3) | (((int)(hb >> (hsh + 1)) & 1) << 2)) - 3.5f) * eff;
            }
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    float qv = qs[m][i];
                    acc0[m] += qv * w0;
                    acc1[m] += qv * w1;
                }
            }
        }
    }
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_prep_q_dispatch_code(
    const float qs[8][192],
    float red[8][64],
    const uint8_t* __restrict__ kv_b_raw,
    float* __restrict__ qa,
    int h,
    int s,
    int g,
    int M,
    int NH,
    int fp16_round,
    int code_id
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = s * 256 + g * 64;
    float acc0[M_CAP];
    float acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }
    if (code_id == 8) {
        mla_prep_q_accum<8, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else if (code_id == 6) {
        mla_prep_q_accum<6, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else if (code_id == 4) {
        mla_prep_q_accum<4, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else if (code_id == 5) {
        mla_prep_q_accum<5, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else if (code_id == 3) {
        mla_prep_q_accum<3, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else {
        mla_prep_q_accum<0, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            if (m > 0) __syncthreads();
            red[warp][2 * lane] = acc0[m];
            red[warp][2 * lane + 1] = acc1[m];
            __syncthreads();
            if (tid < 64) {
                float sum = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid]
                          + red[4][tid] + red[5][tid] + red[6][tid] + red[7][tid];
                float* qa_h = qa + ((size_t)m * NH + h) * 576;
                qa_h[col_base + tid] = fp16_round ? round_f16_f32(sum) : sum;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_mla_prep_q_sk(
    const float* __restrict__ q_b,
    const uint8_t* __restrict__ kv_b_raw,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ qa,
    int M,
    int NH,
    float theta,
    int fp16_round,
    int code_id
) {
    __shared__ float qs[8][192];
    __shared__ float red[8][64];
    int h = (int)blockIdx.x;
    int sg = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || sg >= 8 || M <= 0 || M > 8) return;

    if (tid < 192) {
        for (int m = 0; m < M; ++m) {
            qs[m][tid] = __ldg(q_b + ((size_t)m * NH + h) * 256 + tid);
        }
    }
    __syncthreads();

    int s = sg >> 2;
    int g = sg & 3;
    if (M == 1) {
        mla_prep_q_dispatch_code<1, 1>(qs, red, kv_b_raw, qa, h, s, g, 1, NH, fp16_round, code_id);
    } else if (M == 4) {
        mla_prep_q_dispatch_code<4, 4>(qs, red, kv_b_raw, qa, h, s, g, 4, NH, fp16_round, code_id);
    } else if (M == 8) {
        mla_prep_q_dispatch_code<8, 8>(qs, red, kv_b_raw, qa, h, s, g, 8, NH, fp16_round, code_id);
    } else if (M == 5) {
        mla_prep_q_dispatch_code<5, 5>(qs, red, kv_b_raw, qa, h, s, g, 5, NH, fp16_round, code_id);
    } else if (M == 2) {
        mla_prep_q_dispatch_code<2, 2>(qs, red, kv_b_raw, qa, h, s, g, 2, NH, fp16_round, code_id);
    } else if (M == 3) {
        mla_prep_q_dispatch_code<3, 3>(qs, red, kv_b_raw, qa, h, s, g, 3, NH, fp16_round, code_id);
    } else {
        mla_prep_q_dispatch_code<0, 8>(qs, red, kv_b_raw, qa, h, s, g, M, NH, fp16_round, code_id);
    }

    if (sg == 0 && tid < 32) {
        const double freq = ops_rope_freq_f64(tid, theta);
        for (int m = 0; m < M; ++m) {
            const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
            float sn, cs;
            ops_rope_sincos_from_freq_f64(pos_arr[m], freq, sn, cs);
            float q0 = qb_h[192 + 2 * tid];
            float q1 = qb_h[192 + 2 * tid + 1];
            float r0 = q0 * cs - q1 * sn;
            float r1 = q0 * sn + q1 * cs;
            float* qa_h = qa + ((size_t)m * NH + h) * 576;
            qa_h[512 + 2 * tid] = fp16_round ? round_f16_f32(r0) : r0;
            qa_h[512 + 2 * tid + 1] = fp16_round ? round_f16_f32(r1) : r1;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_mla_paged_attn_f32(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ cache,
    const float* __restrict__ sinks,
    float* __restrict__ ctx,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    int max_blocks,
    int block_size,
    int is_swa,
    int window,
    int kv_q8,
    int fp16_round,
    int NH,
    int M
) {
    __shared__ float wm[8];
    __shared__ float wl[8];
    __shared__ float we[8];
    __shared__ float wacc[8][256];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    int warp = tid >> 5;
    int lane = tid & 31;
    const float* qrow = qa + ((size_t)m * NH + h) * 576;
    const float4* q4 = reinterpret_cast<const float4*>(qrow + lane * 16);
    float4 qv0 = __ldg(q4);
    float4 qv1 = __ldg(q4 + 1);
    float4 qv2 = __ldg(q4 + 2);
    float4 qv3 = __ldg(q4 + 3);
    float2 qp = __ldg(reinterpret_cast<const float2*>(qrow + 512) + lane);

    int slen = seq_lens[m];
    int pos = slen - 1;
    int lo = is_swa ? max(0, pos + 1 - window) : 0;

    float max_s = (warp == 0) ? sinks[h] : -3.0e38f;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

    const float scale = 0.0625f;
    int swa_ring = (is_swa && block_tables) ? block_tables[(size_t)m * max_blocks] : 0;
    const int32_t* bt_row = (!is_swa && block_tables) ? (block_tables + (size_t)m * max_blocks) : nullptr;
    const int sc_idx = lane >> 2;
    const int wmask = window - 1;
    const bool wpow2 = (window > 0) && ((window & wmask) == 0);
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int swa_base = swa_ring * window;

    if (kv_q8) {
        for (int kp = lo + warp; kp <= pos; kp += 8) {
            int slot = is_swa
                ? (swa_base + (wpow2 ? (kp & wmask) : (kp % window)))
                : (bpow2
                    ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size)));
            const uint8_t* row = cache + (size_t)slot * 656;
            int4 raw = __ldg(reinterpret_cast<const int4*>(row) + lane);
            float sc = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row + 512) + sc_idx));
            float2 kp2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(row + 528) + lane));

            float pd_q = dot4_i8_f32(raw.x, qv0.x, qv0.y, qv0.z, qv0.w)
                       + dot4_i8_f32(raw.y, qv1.x, qv1.y, qv1.z, qv1.w)
                       + dot4_i8_f32(raw.z, qv2.x, qv2.y, qv2.z, qv2.w)
                       + dot4_i8_f32(raw.w, qv3.x, qv3.y, qv3.z, qv3.w);
            float pd = pd_q * sc + qp.x * kp2.x + qp.y * kp2.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, o);
            }

            float s = pd * scale;
            float nm = fmaxf(max_s, s);
            float corr = (l > 0.0f) ? expf(max_s - nm) : 0.0f;
            float w = expf(s - nm);
            l = l * corr + w;
            max_s = nm;
            float ws = w * sc;
            acc4_i8_f32(raw.x, corr, ws, acc[0], acc[1], acc[2], acc[3]);
            acc4_i8_f32(raw.y, corr, ws, acc[4], acc[5], acc[6], acc[7]);
            acc4_i8_f32(raw.z, corr, ws, acc[8], acc[9], acc[10], acc[11]);
            acc4_i8_f32(raw.w, corr, ws, acc[12], acc[13], acc[14], acc[15]);
        }
    } else {
        for (int kp = lo + warp; kp <= pos; kp += 8) {
            int slot = is_swa
                ? (swa_base + (wpow2 ? (kp & wmask) : (kp % window)))
                : (bpow2
                    ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size)));
            const uint8_t* row = cache + (size_t)slot * 1152;
            const uint4* r4 = reinterpret_cast<const uint4*>(row);
            uint4 h0 = __ldg(r4 + lane * 2);
            uint4 h1 = __ldg(r4 + lane * 2 + 1);
            float2 kp2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(row + 1024) + lane));

            float pd = qp.x * kp2.x + qp.y * kp2.y
                     + dot2_h2_f32(h0.x, qv0.x, qv0.y) + dot2_h2_f32(h0.y, qv0.z, qv0.w)
                     + dot2_h2_f32(h0.z, qv1.x, qv1.y) + dot2_h2_f32(h0.w, qv1.z, qv1.w)
                     + dot2_h2_f32(h1.x, qv2.x, qv2.y) + dot2_h2_f32(h1.y, qv2.z, qv2.w)
                     + dot2_h2_f32(h1.z, qv3.x, qv3.y) + dot2_h2_f32(h1.w, qv3.z, qv3.w);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, o);
            }

            float s = pd * scale;
            float nm = fmaxf(max_s, s);
            float corr = (l > 0.0f) ? expf(max_s - nm) : 0.0f;
            float w = expf(s - nm);
            l = l * corr + w;
            max_s = nm;
            acc2_h2_f32(h0.x, corr, w, acc[0], acc[1]);
            acc2_h2_f32(h0.y, corr, w, acc[2], acc[3]);
            acc2_h2_f32(h0.z, corr, w, acc[4], acc[5]);
            acc2_h2_f32(h0.w, corr, w, acc[6], acc[7]);
            acc2_h2_f32(h1.x, corr, w, acc[8], acc[9]);
            acc2_h2_f32(h1.y, corr, w, acc[10], acc[11]);
            acc2_h2_f32(h1.z, corr, w, acc[12], acc[13]);
            acc2_h2_f32(h1.w, corr, w, acc[14], acc[15]);
        }
    }

    if (lane == 0) {
        wm[warp] = max_s;
        wl[warp] = l;
    }
    if (lane < 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            wacc[warp][lane * 16 + r] = acc[r];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float gm = wm[0];
        for (int w = 1; w < 8; ++w) {
            if (wl[w] > 0.0f) gm = fmaxf(gm, wm[w]);
        }
        float gl = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float e = (wl[w] > 0.0f) ? expf(wm[w] - gm) : 0.0f;
            we[w] = e;
            gl += wl[w] * e;
        }
        float inv_gl = 1.0f / gl;
        for (int w = 0; w < 8; ++w) {
            we[w] *= inv_gl;
        }
    }
    __syncthreads();

    float sum0 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        sum0 += wacc[w][tid] * we[w];
    }
    float* dst = ctx + ((size_t)m * NH + h) * 512;
    dst[tid] = fp16_round ? round_f16_f32(sum0) : sum0;
    __syncthreads();

    if (lane >= 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            wacc[warp][(lane - 16) * 16 + r] = acc[r];
        }
    }
    __syncthreads();

    float sum1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        sum1 += wacc[w][tid] * we[w];
    }
    dst[256 + tid] = fp16_round ? round_f16_f32(sum1) : sum1;
}

extern "C" __global__ __launch_bounds__(256) void k_mla_vup_gate_f32(
    const float* __restrict__ ctx,
    const float* __restrict__ kv_b_f32,
    const float* __restrict__ gate,
    float* __restrict__ o_out,
    int NH,
    int M,
    int fp16_round
) {
    __shared__ float sctx[512];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int j = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* ch = ctx + ((size_t)m * NH + h) * 512;
    sctx[j] = ch[j];
    sctx[256 + j] = ch[256 + j];
    __syncthreads();

    const float* wv = kv_b_f32 + ((size_t)h * 448 + 192 + j) * 512;
    float acc = 0.0f;
    for (int d = 0; d < 512; ++d) {
        acc += wv[d] * sctx[d];
    }
    size_t gi = ((size_t)m * NH + h) * 256 + j;
    float val = acc * sigmoidf_(gate[gi]);
    o_out[gi] = fp16_round ? round_f16_f32(val) : val;
}

template <int CODE_ID, int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_vup_accum_2r(
    const float* sctx,
    const uint8_t* __restrict__ kv_b_raw,
    float acc0[M_CAP],
    float acc1[M_CAP],
    int h,
    int j0,
    int M
) {
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int sub = lane & 7;
    const int d0 = g * 64 + sub * 4;
    const int d1 = d0 + 32;

    if (CODE_ID == 0) {
        const float* wv0 = reinterpret_cast<const float*>(kv_b_raw) + ((size_t)h * 448 + 192 + j0) * 512;
        const float* wv1 = wv0 + 512;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int s_off = s * 256;
            float4 w0_0 = __ldg(reinterpret_cast<const float4*>(wv0 + s_off + d0));
            float4 w0_1 = __ldg(reinterpret_cast<const float4*>(wv0 + s_off + d1));
            float4 w1_0 = __ldg(reinterpret_cast<const float4*>(wv1 + s_off + d0));
            float4 w1_1 = __ldg(reinterpret_cast<const float4*>(wv1 + s_off + d1));
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    const float* sm = sctx + m * 512 + s_off;
                    float4 a0 = *reinterpret_cast<const float4*>(sm + d0);
                    float4 a1 = *reinterpret_cast<const float4*>(sm + d1);
                    acc0[m] += w0_0.x * a0.x + w0_0.y * a0.y + w0_0.z * a0.z + w0_0.w * a0.w
                             + w0_1.x * a1.x + w0_1.y * a1.y + w0_1.z * a1.z + w0_1.w * a1.w;
                    acc1[m] += w1_0.x * a0.x + w1_0.y * a0.y + w1_0.z * a0.z + w1_0.w * a0.w
                             + w1_1.x * a1.x + w1_1.y * a1.y + w1_1.z * a1.z + w1_1.w * a1.w;
                }
            }
        }
    } else {
        const int sb_bytes = (CODE_ID == 3) ? 102
                           : (CODE_ID == 4) ? 134
                           : (CODE_ID == 5) ? 166
                           : (CODE_ID == 6) ? 198
                           : 262;
        const size_t row_bytes = (size_t)2 * sb_bytes;
        const uint8_t* wrow0 = kv_b_raw + ((size_t)h * 448 + 192 + j0) * row_bytes;
        const uint8_t* wrow1 = wrow0 + row_bytes;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const uint8_t* blk0 = wrow0 + (size_t)s * sb_bytes;
            const uint8_t* blk1 = wrow1 + (size_t)s * sb_bytes;
            float base_d0 = 0.0f;
            uint32_t sc4_0 = 0u;
            float base_d1 = 0.0f;
            uint32_t sc4_1 = 0u;
            if (lane == 0) {
                base_d0 = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk0)) * (1.0f / 255.0f);
                sc4_0 = (uint32_t)blk0[2]
                      | ((uint32_t)blk0[3] << 8)
                      | ((uint32_t)blk0[4] << 16)
                      | ((uint32_t)blk0[5] << 24);
                base_d1 = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk1)) * (1.0f / 255.0f);
                sc4_1 = (uint32_t)blk1[2]
                      | ((uint32_t)blk1[3] << 8)
                      | ((uint32_t)blk1[4] << 16)
                      | ((uint32_t)blk1[5] << 24);
            }
            base_d0 = __shfl_sync(0xFFFFFFFFu, base_d0, 0);
            sc4_0 = __shfl_sync(0xFFFFFFFFu, sc4_0, 0);
            base_d1 = __shfl_sync(0xFFFFFFFFu, base_d1, 0);
            sc4_1 = __shfl_sync(0xFFFFFFFFu, sc4_1, 0);
            float eff0 = base_d0 * (float)((sc4_0 >> (g * 8)) & 0xFFu);
            float eff1 = base_d1 * (float)((sc4_1 >> (g * 8)) & 0xFFu);

            float4 w0_0 = sk_load_4_f32<CODE_ID>(blk0, d0);
            float4 w0_1 = sk_load_4_f32<CODE_ID>(blk0, d1);
            float4 w1_0 = sk_load_4_f32<CODE_ID>(blk1, d0);
            float4 w1_1 = sk_load_4_f32<CODE_ID>(blk1, d1);
            const int s_off = s * 256;
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    const float* sm = sctx + m * 512 + s_off;
                    float4 a0 = *reinterpret_cast<const float4*>(sm + d0);
                    float4 a1 = *reinterpret_cast<const float4*>(sm + d1);
                    float dot0 = w0_0.x * a0.x + w0_0.y * a0.y + w0_0.z * a0.z + w0_0.w * a0.w
                               + w0_1.x * a1.x + w0_1.y * a1.y + w0_1.z * a1.z + w0_1.w * a1.w;
                    float dot1 = w1_0.x * a0.x + w1_0.y * a0.y + w1_0.z * a0.z + w1_0.w * a0.w
                               + w1_1.x * a1.x + w1_1.y * a1.y + w1_1.z * a1.z + w1_1.w * a1.w;
                    acc0[m] += dot0 * eff0;
                    acc1[m] += dot1 * eff1;
                }
            }
        }
    }
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_vup_dispatch_code(
    const float* sctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out,
    int h,
    int j_base,
    int NH,
    int M,
    int fp16_round,
    int code_id
) {
    const int lane = (int)threadIdx.x & 31;
    for (int rp = 0; rp < 2; ++rp) {
        const int j0 = j_base + rp * 2;
        float acc0[M_CAP];
        float acc1[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        if (code_id == 8) {
            mla_vup_accum_2r<8, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else if (code_id == 6) {
            mla_vup_accum_2r<6, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else if (code_id == 4) {
            mla_vup_accum_2r<4, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else if (code_id == 5) {
            mla_vup_accum_2r<5, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else if (code_id == 3) {
            mla_vup_accum_2r<3, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else {
            mla_vup_accum_2r<0, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        }

#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                float v0 = acc0[m];
                float v1 = acc1[m];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, o);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, o);
                }
                if (lane == 0) {
                    size_t gi0 = ((size_t)m * NH + h) * 256 + j0;
                    float val0 = v0 * sigmoidf_(gate[gi0]);
                    float val1 = v1 * sigmoidf_(gate[gi0 + 1]);
                    o_out[gi0] = fp16_round ? round_f16_f32(val0) : val0;
                    o_out[gi0 + 1] = fp16_round ? round_f16_f32(val1) : val1;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_mla_vup_gate_sk(
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out,
    int NH,
    int M,
    int fp16_round,
    int code_id
) {
    extern __shared__ float sctx[];
    int h = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int j_base = (int)blockIdx.x * 16 + warp_id * 4;
    if (h >= NH || M <= 0 || M > 8) return;

    for (int m = 0; m < M; ++m) {
        const float4* ch4 = reinterpret_cast<const float4*>(ctx + ((size_t)m * NH + h) * 512);
        reinterpret_cast<float4*>(sctx + m * 512)[tid] = __ldg(ch4 + tid);
    }
    __syncthreads();
    if (j_base >= 256) return;

    if (M == 1) {
        mla_vup_dispatch_code<1, 1>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 1, fp16_round, code_id);
    } else if (M == 4) {
        mla_vup_dispatch_code<4, 4>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 4, fp16_round, code_id);
    } else if (M == 8) {
        mla_vup_dispatch_code<8, 8>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 8, fp16_round, code_id);
    } else if (M == 5) {
        mla_vup_dispatch_code<5, 5>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 5, fp16_round, code_id);
    } else if (M == 2) {
        mla_vup_dispatch_code<2, 2>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 2, fp16_round, code_id);
    } else if (M == 3) {
        mla_vup_dispatch_code<3, 3>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 3, fp16_round, code_id);
    } else {
        mla_vup_dispatch_code<0, 8>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, M, fp16_round, code_id);
    }
}

