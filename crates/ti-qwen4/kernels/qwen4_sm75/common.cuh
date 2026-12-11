#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

struct __align__(8) block_q8_1_qw {
    float2 ds;
    int8_t qs[32];
};

struct __align__(8) MoeTopKDesc {
    uint64_t g_ptrs[16];
    uint64_t u_ptrs[16];
    uint64_t d_ptrs[16];
    float weights[16];
    int n_hits;
    int pad0;
};

struct __align__(8) MoeGroupDesc {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t down_ptr;
    int m_cnt;
    int mid_base;
    int tok_ids[4];
    float weights[4];
};

__constant__ int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum8(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 4, 8);
    v += __shfl_down_sync(0xffffffffu, v, 2, 8);
    v += __shfl_down_sync(0xffffffffu, v, 1, 8);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_fast(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float4 ld_volatile_f32x4(const volatile float* ptr) {
    uint64_t gaddr;
    float4 v;
    asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(gaddr) : "l"((uint64_t)(uintptr_t)ptr));
    asm volatile(
        "ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(gaddr)
        : "memory"
    );
    return v;
}

__device__ __forceinline__ float softplusf_exact(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ uint32_t load_u32_ldg_aligned2(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ int apply_sign4_i8(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 255u;
    return (int)((g ^ mask) + ones);
}

__device__ __forceinline__ uint32_t parity_sign8(uint32_t s7) {
    const uint32_t p = (0x34cb0u >> ((s7 ^ (s7 >> 4)) & 15u)) & 8u;
    return s7 | (p << 4);
}

__device__ __forceinline__ int dp8_iq2_s7(uint2 gv, uint32_t s7, int2 q8, int acc) {
    const uint32_t s_lo = s7 & 0x0fu;
    const uint32_t s_hi = (s7 >> 4) | ((0x34cb0u >> ((s7 ^ (s7 >> 4)) & 15u)) & 8u);
    return __dp4a(apply_sign4_i8(gv.x, s_lo), q8.x,
           __dp4a(apply_sign4_i8(gv.y, s_hi), q8.y, acc));
}

__device__ __forceinline__ int dp8_iq2_s8(uint2 gv, uint32_t s8, int2 q8, int acc) {
    return __dp4a(apply_sign4_i8(gv.x, s8 & 0x0fu), q8.x,
           __dp4a(apply_sign4_i8(gv.y, (s8 >> 4) & 0x0fu), q8.y, acc));
}

__device__ __forceinline__ void qwen4_rope_cs(int pos, int pair, int n_rot, float theta, float& c, float& s) {
    const double exp_arg = -2.0 * (double)pair / (double)n_rot;
    const double freq = pow((double)theta, exp_arg);
    const double two_pi = 6.283185307179586476925286766559;
    const double inv_two_pi = 0.15915494309189533576888376337251;
    const double angle_d = (double)pos * freq;
    const double turns = rint(angle_d * inv_two_pi);
    const float angle = (float)(angle_d - turns * two_pi);
    __sincosf(angle, &s, &c);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int pack_iq4nl_4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    const uint32_t w0 = (uint8_t)c_kvalues_iq4nl[b0];
    const uint32_t w1 = (uint8_t)c_kvalues_iq4nl[b1];
    const uint32_t w2 = (uint8_t)c_kvalues_iq4nl[b2];
    const uint32_t w3 = (uint8_t)c_kvalues_iq4nl[b3];
    return (int)(w0 | (w1 << 8) | (w2 << 16) | (w3 << 24));
}

__device__ __forceinline__ void store_dequant8_f16_s8(
    __half* dst, uint2 gv, uint32_t s8, float db
) {
    const uint32_t w0 = (uint32_t)apply_sign4_i8(gv.x, s8 & 0x0fu);
    const uint32_t w1 = (uint32_t)apply_sign4_i8(gv.y, (s8 >> 4) & 0x0fu);
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(db * (float)(int8_t)(w0 & 0xffu), db * (float)(int8_t)((w0 >> 8) & 0xffu));
    p[1] = __floats2half2_rn(db * (float)(int8_t)((w0 >> 16) & 0xffu), db * (float)(int8_t)((w0 >> 24) & 0xffu));
    p[2] = __floats2half2_rn(db * (float)(int8_t)(w1 & 0xffu), db * (float)(int8_t)((w1 >> 8) & 0xffu));
    p[3] = __floats2half2_rn(db * (float)(int8_t)((w1 >> 16) & 0xffu), db * (float)(int8_t)((w1 >> 24) & 0xffu));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void store_dequant8_f16_s7(
    __half* dst, uint2 gv, uint32_t s7, float db
) {
    store_dequant8_f16_s8(dst, gv, parity_sign8(s7), db);
}

