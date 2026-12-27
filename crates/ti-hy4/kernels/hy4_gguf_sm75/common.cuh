#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#ifndef TI_SM75_UNIFORM_HELPERS_DEFINED
#define TI_SM75_UNIFORM_HELPERS_DEFINED
__device__ __forceinline__ int ti_u32_uniform(int v) {
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ uint64_t ti_u64_uniform(uint64_t v) {
    const uint32_t lo = __shfl_sync(0xffffffffu, (uint32_t)v, 0);
    const uint32_t hi = __shfl_sync(0xffffffffu, (uint32_t)(v >> 32), 0);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}
#endif

struct __align__(8) hy4g_block_q8_1 {
    float2 ds;
    int8_t qs[32];
};

struct __align__(8) Hy4gMoeGroupDesc {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t down_ptr;
    int32_t m_cnt;
    int32_t mid_base;
    int32_t tok_ids[8];
    float weights[8];
};

struct __align__(16) Hy4gCompactTopK64WireDevice {
    float max_logit;
    int32_t count;
    double sum_exp_all;
    int32_t ids[64];
    float vals[64];
};

struct __align__(16) Hy4gHist1024WireDevice {
    double sum_exp_all;
    double log_z;
    float max_logit;
    uint32_t count;
    uint32_t overflow;
    uint32_t pad0;
    int32_t ids[2048];
    float vals[2048];
};

__constant__ int8_t c_hy4g_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float hy4g_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float hy4g_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int hy4g_warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float hy4g_warp_sum4_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 4);
    return v;
}

__device__ __forceinline__ float hy4g_block_sum_256(float v, float* sh) {
    v = hy4g_warp_sum_f32(v);
    const int w = (int)threadIdx.x >> 5;
    const int l = (int)threadIdx.x & 31;
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = (l < 8) ? sh[l] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        r += __shfl_xor_sync(0xffffffffu, r, off);
    }
    const float out = __shfl_sync(0xffffffffu, r, 0);
    __syncthreads();
    return out;
}

__device__ __forceinline__ float hy4g_block_sum_128(float v, float* sh) {
    v = hy4g_warp_sum_f32(v);
    const int w = (int)threadIdx.x >> 5;
    const int l = (int)threadIdx.x & 31;
    if (l == 0) sh[w] = v;
    __syncthreads();
    const float out = (sh[0] + sh[1]) + (sh[2] + sh[3]);
    __syncthreads();
    return out;
}

__device__ __forceinline__ float hy4g_bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float hy4g_load_f16_as_f32_ldg(const uint16_t* p) {
    return __half2float(__ushort_as_half(__ldg(p)));
}

__device__ __forceinline__ uint32_t hy4g_load_u32_a2_ldg(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return ((uint32_t)__ldg(p16)) | (((uint32_t)__ldg(p16 + 1)) << 16);
}

__device__ __forceinline__ float hy4g_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hy4g_siluf(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float hy4g_swiglu_clamp10(float g, float u) {
    const float si = fminf(g / (1.0f + expf(-g)), 10.0f);
    const float uc = fminf(fmaxf(u, -10.0f), 10.0f);
    return si * uc;
}

__device__ __forceinline__ void hy4g_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = __ldg(q + j) & 63u;
        m = __ldg(q + j + 4) & 63u;
    } else {
        d = (__ldg(q + j + 4) & 0x0fu) | ((__ldg(q + j - 4) >> 6) << 4);
        m = (__ldg(q + j + 4) >> 4) | ((__ldg(q + j) >> 6) << 4);
    }
}

__device__ __forceinline__ void hy4g_get_scale_min_k4_u32(
    int j, uint32_t s0, uint32_t s1, uint32_t s2, uint8_t& d, uint8_t& m
) {
    if (j < 4) {
        const int sh = j * 8;
        d = (uint8_t)((s0 >> sh) & 63u);
        m = (uint8_t)((s1 >> sh) & 63u);
    } else {
        const int sh = (j - 4) * 8;
        const uint32_t b = (s2 >> sh) & 0xffu;
        d = (uint8_t)((b & 0x0fu) | (((s0 >> (sh + 6)) & 3u) << 4));
        m = (uint8_t)((b >> 4) | (((s1 >> (sh + 6)) & 3u) << 4));
    }
}

__device__ __forceinline__ int hy4g_pack_iq4nl_4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    const uint32_t w0 = (uint8_t)c_hy4g_kvalues_iq4nl[b0];
    const uint32_t w1 = (uint8_t)c_hy4g_kvalues_iq4nl[b1];
    const uint32_t w2 = (uint8_t)c_hy4g_kvalues_iq4nl[b2];
    const uint32_t w3 = (uint8_t)c_hy4g_kvalues_iq4nl[b3];
    return (int)(w0 | (w1 << 8) | (w2 << 16) | (w3 << 24));
}

__device__ __forceinline__ void hy4g_rope_sincos_f64(
    int pos, int pair_idx, float theta, float& sn, float& cs
) {
    const double freq = exp(-((double)(2 * pair_idx) * (1.0 / 64.0)) * log((double)theta));
    const double ang_raw = (double)pos * freq;
    const double k = rint(ang_raw * 0.159154943091895335768883763372514362);
    const double ang = fma(k, -6.283185307179586231995926937088370323, ang_raw);
    sincosf((float)ang, &sn, &cs);
}

__device__ __forceinline__ void hy4g_quantize_q8_1_warp32(
    float v, hy4g_block_q8_1* dst, int lane
) {
    const float amax = hy4g_warp_max_f32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    const int qsum = hy4g_warp_sum_i32(q);
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = make_float2(d, d * (float)qsum);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_quantize_q8_1_f32(
    const float* __restrict__ x,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 5);
    const int total = ti_u32_uniform(M * nb);
    const int blk = (int)blockIdx.x * 8 + warp;
    if (blk >= total) return;
    const float v = __ldg(x + (size_t)blk * 32u + lane);
    hy4g_block_q8_1* dst = reinterpret_cast<hy4g_block_q8_1*>(out_q8_1) + blk;
    hy4g_quantize_q8_1_warp32(v, dst, lane);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_rmsnorm_q8_1_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32_opt,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int D,
    float eps
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_u = ti_u32_uniform(D);
    const int nb = d_u >> 5;
    const float* xr = x + (size_t)m * (size_t)d_u;
    float* yr = out_f32_opt ? (out_f32_opt + (size_t)m * (size_t)d_u) : nullptr;
    hy4g_block_q8_1* qb = reinterpret_cast<hy4g_block_q8_1*>(out_q8_1) + (size_t)m * (size_t)nb;

    float ss = 0.0f;
    for (int i = tid; i < d_u; i += 256) {
        const float v = __ldg(xr + i);
        ss += v * v;
    }
    const float inv = rsqrtf(hy4g_block_sum_256(ss, sh) / (float)d_u + eps);
    for (int b = warp; b < nb; b += 8) {
        const int col = b * 32 + lane;
        const float v = __ldg(xr + col) * inv * (w ? __ldg(w + col) : 1.0f);
        if (yr) yr[col] = v;
        hy4g_quantize_q8_1_warp32(v, qb + b, lane);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_replicate_hc_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int M,
    int HID,
    int n_streams
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int hid_u = ti_u32_uniform(HID);
    const int ns_u = ti_u32_uniform(n_streams);
    const float* sr = src + (size_t)m * (size_t)hid_u;
    for (int d = tid; d < hid_u; d += 256) {
        const float v = __ldg(sr + d);
        for (int s = 0; s < ns_u; ++s) {
            dst[((size_t)m * (size_t)ns_u + (size_t)s) * (size_t)hid_u + d] = v;
        }
    }
}
