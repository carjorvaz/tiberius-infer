#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

struct __align__(8) nc_block_q8_1 {
    float2 ds;
    int8_t qs[32];
};

struct __align__(8) NcMoeTopKDesc {
    uint64_t up_ptrs[16];
    uint64_t down_ptrs[16];
    float weights[16];
    int32_t n_hits;
    int32_t pad0;
};

struct __align__(8) NcMoeGroupDesc {
    uint64_t up_ptr;
    uint64_t down_ptr;
    int32_t m_cnt;
    int32_t mid_base;
    int32_t tok_ids[4];
    float weights[4];
};

struct __align__(8) NcMoeGroup8Desc {
    uint64_t up_ptr;
    uint64_t down_ptr;
    int32_t m_cnt;
    int32_t mid_base;
    int32_t tok_ids[8];
    int32_t slot_ids[8];
    float weights[8];
};

__device__ __forceinline__ float nc_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float nc_warp_reduce_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float nc_warp_reduce_sum8(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 4, 8);
    v += __shfl_down_sync(0xffffffffu, v, 2, 8);
    v += __shfl_down_sync(0xffffffffu, v, 1, 8);
    return v;
}

__device__ __forceinline__ float nc_warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ double nc_warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float nc_bf16_to_f32(uint16_t h) {
    const uint32_t bits = ((uint32_t)h) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float nc_clamp_f16_range(float v) {
    return fmaxf(-65504.0f, fminf(65504.0f, v));
}

__device__ __forceinline__ float nc_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float nc_relu2_tanh16(float u, float clamp) {
    if (u <= 0.0f) {
        return 0.0f;
    }
    const float c = (clamp > 0.0f) ? clamp : 16.0f;
    const float t = c * tanhf(u / c);
    return t * t;
}

__device__ __forceinline__ float nc_e8m0_to_fp32_half(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t)(e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int nc_mxfp4_nibbles4_to_i8x4(uint32_t u4) {
    const uint32_t m = u4 & 0x07070707u;
    const uint32_t t = m | (m >> 4);
    const uint32_t sel = __byte_perm(t, 0u, 0x0020u);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const uint32_t neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    const uint32_t mask = ((u4 & 0x08080808u) >> 3) * 0xffu;
    return (int)((pos & ~mask) | (neg & mask));
}

__device__ __forceinline__ int nc_mxfp4_word_dp4a(
    uint32_t q4, int q8_lo, int q8_hi, int acc
) {
    const int w_lo = nc_mxfp4_nibbles4_to_i8x4(q4 & 0x0f0f0f0fu);
    const int w_hi = nc_mxfp4_nibbles4_to_i8x4((q4 >> 4) & 0x0f0f0f0fu);
    return __dp4a(w_lo, q8_lo, __dp4a(w_hi, q8_hi, acc));
}

__device__ __forceinline__ uint32_t nc_load_u32_aligned2_ldg(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint32_t nc_load_u32_unaligned_ldg(const uint8_t* p) {
    return (uint32_t)__ldg(p)
        | ((uint32_t)__ldg(p + 1) << 8)
        | ((uint32_t)__ldg(p + 2) << 16)
        | ((uint32_t)__ldg(p + 3) << 24);
}

__device__ __forceinline__ void nc_store_dequant4_f16_i8x4(
    __half* dst, int w_i8x4, float dw
) {
    const uint32_t u = (uint32_t)w_i8x4;
    const float v0 = dw * (float)(int8_t)(u & 0xffu);
    const float v1 = dw * (float)(int8_t)((u >> 8) & 0xffu);
    const float v2 = dw * (float)(int8_t)((u >> 16) & 0xffu);
    const float v3 = dw * (float)(int8_t)((u >> 24) & 0xffu);
    __align__(8) __half2 p[2];
    p[0] = __floats2half2_rn(v0, v1);
    p[1] = __floats2half2_rn(v2, v3);
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(p);
}

__device__ __forceinline__ uint32_t nc_f32_to_sortable_u32(float f) {
    if (isnan(f)) {
        f = -INFINITY;
    }
    if (f == 0.0f) {
        f = 0.0f;
    }
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float nc_ld_volatile_f32(const volatile float* ptr) {
    uint64_t gaddr;
    float v;
    asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(gaddr) : "l"((uint64_t)(uintptr_t)ptr));
    asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(gaddr) : "memory");
    return v;
}

__device__ __forceinline__ float4 nc_ld_volatile_f32x4(const volatile float* ptr) {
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

__device__ __forceinline__ uint32_t nc_ld_volatile_u32(const volatile uint32_t* ptr) {
    uint64_t gaddr;
    uint32_t v;
    asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(gaddr) : "l"((uint64_t)(uintptr_t)ptr));
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(gaddr) : "memory");
    return v;
}

__device__ __forceinline__ int32_t nc_ld_volatile_i32(const volatile int32_t* ptr) {
    uint64_t gaddr;
    int32_t v;
    asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(gaddr) : "l"((uint64_t)(uintptr_t)ptr));
    asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(gaddr) : "memory");
    return v;
}

__device__ __forceinline__ void nc_st_volatile_i32(volatile int32_t* ptr, int32_t v) {
    uint64_t gaddr;
    asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(gaddr) : "l"((uint64_t)(uintptr_t)ptr));
    asm volatile("st.volatile.global.s32 [%0], %1;" :: "l"(gaddr), "r"(v) : "memory");
}

__device__ __forceinline__ void nc_st_volatile_u64(volatile uint64_t* ptr, uint64_t v) {
    uint64_t gaddr;
    asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(gaddr) : "l"((uint64_t)(uintptr_t)ptr));
    asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(gaddr), "l"(v) : "memory");
}
