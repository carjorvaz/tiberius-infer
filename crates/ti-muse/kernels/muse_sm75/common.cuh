#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

struct __align__(8) muse_block_q8_1 {
    float2 ds;
    int8_t qs[32];
};

struct __align__(16) MuseStepParams {
    int32_t tok_ids[16];
    int32_t pos0;
    int32_t n_tokens;
    int32_t kv_len;
    int32_t pad0;
};

struct __align__(16) MuseDflash2StepParams {
    int32_t tok_ids[16];
    int32_t start_pos;
    int32_t c_lo;
    int32_t c_len;
    int32_t anchor_tok;
    int32_t rslot;
    int32_t causal;
    int32_t pad0;
    int32_t pad1;
};

__device__ __forceinline__ float muse_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float muse_warp_reduce_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float muse_warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float muse_bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float muse_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float muse_siluf(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float muse_clamp_f16_range(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint32_t muse_f32_to_sortable_u32(float v) {
    if (isnan(v)) {
        return 0u;
    }
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ uint32_t muse_load_u32_ldcs_aligned2(const uint8_t* p) {
    const uint16_t lo = __ldcs(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldcs(reinterpret_cast<const uint16_t*>(p + 2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint32_t muse_load_u32_ldg_aligned2(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void muse_get_scale_min_k4_u32(
    int ib,
    uint32_t sc0,
    uint32_t sc1,
    uint32_t sc2,
    uint8_t& sc,
    uint8_t& mn
) {
    if (ib < 4) {
        const int sh = ib * 8;
        sc = (uint8_t)((sc0 >> sh) & 63u);
        mn = (uint8_t)((sc1 >> sh) & 63u);
    } else {
        const int sh = (ib - 4) * 8;
        const uint32_t q8 = (sc2 >> sh) & 0xffu;
        const uint32_t q0 = (sc0 >> sh) & 0xffu;
        const uint32_t q4 = (sc1 >> sh) & 0xffu;
        sc = (uint8_t)((q8 & 0x0fu) | ((q0 >> 6) << 4));
        mn = (uint8_t)((q8 >> 4) | ((q4 >> 6) << 4));
    }
}

__device__ __forceinline__ void muse_get_scale_min_k4_ptr(
    int j,
    const uint8_t* q,
    uint8_t& d,
    uint8_t& m
) {
    if (j < 4) {
        d = __ldg(q + j) & 63u;
        m = __ldg(q + j + 4) & 63u;
    } else {
        const uint8_t qj4 = __ldg(q + j + 4);
        d = (qj4 & 0x0fu) | ((__ldg(q + j - 4) >> 6) << 4);
        m = (qj4 >> 4) | ((__ldg(q + j) >> 6) << 4);
    }
}

__device__ __forceinline__ uint32_t muse_nibbles4_to_s8_minus8(uint32_t u4) {
    return (u4 + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ void muse_rope_cs(
    int pos,
    int pair,
    int n_rot,
    float theta,
    float& c,
    float& s
) {
    const double exp_arg = -2.0 * (double)pair / (double)n_rot;
    const double freq = pow((double)theta, exp_arg);
    const double two_pi = 6.283185307179586476925286766559;
    const double inv_two_pi = 0.15915494309189533576888376337251;
    const double angle_d = (double)pos * freq;
    const double turns = rint(angle_d * inv_two_pi);
    const float angle = (float)(angle_d - turns * two_pi);
    __sincosf(angle, &s, &c);
}

__device__ __forceinline__ void muse_mma8816_s32_s8_sm75(
    int& d0,
    int& d1,
    uint32_t a0,
    uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0)
    );
}

__device__ __forceinline__ void muse_mma1688_f32_f16_sm75(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

__device__ __forceinline__ uint32_t muse_pack_f32x2_to_h2_u32(float a, float b) {
    const __half2 h = __floats2half2_rn(muse_clamp_f16_range(a), muse_clamp_f16_range(b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void muse_split_f32x2_to_h2_u32(
    float a,
    float b,
    uint32_t& hi_out,
    uint32_t& lo_out
) {
    const __half2 h = __floats2half2_rn(muse_clamp_f16_range(a), muse_clamp_f16_range(b));
    const float2 hf = __half22float2(h);
    const __half2 l = __floats2half2_rn(
        muse_clamp_f16_range((a - hf.x) * 2048.0f),
        muse_clamp_f16_range((b - hf.y) * 2048.0f)
    );
    hi_out = *reinterpret_cast<const uint32_t*>(&h);
    lo_out = *reinterpret_cast<const uint32_t*>(&l);
}

__device__ __forceinline__ uint32_t muse_pack_h16x2_to_u32(__half a, __half b) {
    const uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    const uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return (uint32_t)ua | ((uint32_t)ub << 16);
}
