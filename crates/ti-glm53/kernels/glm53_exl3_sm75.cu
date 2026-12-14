#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t exl3_dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float exl3_f16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t exl3_f32_to_f16_bits_rne(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ uint16_t exl3_e4m3_to_f16_bits(uint8_t b) {
    uint16_t sign = (uint16_t)(b & 0x80u) << 8;
    int exp = (int)((b >> 3) & 0x0Fu);
    uint16_t man = (uint16_t)(b & 0x07u);
    if (exp == 15 && man == 7u) {
        return (uint16_t)(sign | 0x7E00u);
    }
    if (exp == 0) {
        if (man == 0u) {
            return sign;
        }
        int e = -9;
        uint16_t m = man;
        while ((m & 0x08u) == 0u) {
            m = (uint16_t)(m << 1);
            e -= 1;
        }
        uint16_t f16_exp = (uint16_t)((e + 18) << 10);
        uint16_t f16_man = (uint16_t)((m & 0x07u) << 7);
        return (uint16_t)(sign | f16_exp | f16_man);
    }
    uint16_t f16_exp = (uint16_t)((exp + 8) << 10);
    uint16_t f16_man = (uint16_t)(man << 7);
    return (uint16_t)(sign | f16_exp | f16_man);
}

__device__ __forceinline__ uint8_t exl3_f32_to_e4m3_rne_sat(float v) {
    uint32_t bits = __float_as_uint(v);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    int exp = (int)((bits >> 23) & 0xFFu);
    uint32_t man = bits & 0x007FFFFFu;
    if (exp == 255) {
        return (uint8_t)(sign | ((man != 0u) ? 0x7Fu : 0x7Eu));
    }
    int exp32 = exp - 127;
    if (exp32 < -10) {
        return sign;
    }
    if (exp32 == -10) {
        return (uint8_t)(sign | ((man != 0u) ? 1u : 0u));
    }
    if (exp32 <= -7) {
        uint32_t shift = (uint32_t)(-6 - exp32);
        uint32_t full_m = (1u << 23) | man;
        uint32_t rshift = 20u + shift;
        uint32_t q = full_m >> rshift;
        uint32_t rem = full_m & ((1u << rshift) - 1u);
        uint32_t half = 1u << (rshift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            q += 1u;
        }
        if (q >= 8u) {
            return (uint8_t)(sign | (1u << 3));
        }
        return (uint8_t)(sign | q);
    }
    int exp8 = exp32 + 7;
    if (exp8 > 15) {
        return (uint8_t)(sign | 0x7Eu);
    }
    uint32_t q = man >> 20;
    uint32_t rem = man & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (q & 1u) != 0u)) {
        q += 1u;
        if (q >= 8u) {
            q = 0u;
            exp8 += 1;
        }
    }
    if (exp8 > 15 || (exp8 == 15 && q >= 7u)) {
        return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | ((uint32_t)exp8 << 3) | q);
}

__device__ __forceinline__ float exl3_e8m0_to_f32(uint8_t e) {
    if (e == 0u) {
        return __uint_as_float(0x00400000u);
    }
    if (e == 255u) {
        return __uint_as_float(0x7FC00000u);
    }
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ void exl3_setup_single_4w(
    int bits,
    int lane,
    int& w0,
    int& w1,
    int& w2,
    int& w3,
    int& off0
) {
    int total_bits = bits << 8;
    int n_u32 = bits << 3;
    int end0 = bits * ((lane << 3) + 1);
    int start0 = end0 - 16;
    if (start0 < 0) {
        start0 += total_bits;
    }
    w0 = start0 >> 5;
    off0 = start0 & 31;
    w1 = (w0 + 1 < n_u32) ? (w0 + 1) : 0;
    w2 = (w1 + 1 < n_u32) ? (w1 + 1) : 0;
    w3 = (w2 + 1 < n_u32) ? (w2 + 1) : 0;
}

__device__ __forceinline__ void exl3_setup_pair_4w(
    int bits,
    int lane,
    int& w0,
    int& w1,
    int& w2,
    int& w3,
    int& off0
) {
    int total_bits = bits << 8;
    int n_u32 = bits << 3;
    int half_bits = bits << 1;
    int end0 = half_bits * ((lane << 2) + 1);
    int start0 = end0 - 20;
    if (start0 < 0) {
        start0 += total_bits;
    }
    w0 = start0 >> 5;
    off0 = start0 & 31;
    w1 = (w0 + 1 < n_u32) ? (w0 + 1) : 0;
    w2 = (w1 + 1 < n_u32) ? (w1 + 1) : 0;
    w3 = (w2 + 1 < n_u32) ? (w2 + 1) : 0;
}

__device__ __forceinline__ void exl3_load_tile_4w(
    const uint32_t* __restrict__ tile_u32,
    int bits,
    int lane,
    int tw0,
    int tw1,
    int tw2,
    int tw3,
    uint32_t& rw0,
    uint32_t& rw1,
    uint32_t& rw2,
    uint32_t& rw3
) {
    const int n_u32 = bits << 3;
    if (bits <= 4) {
        const uint32_t v = (lane < n_u32) ? __ldg(tile_u32 + lane) : 0u;
        rw0 = __shfl_sync(0xFFFFFFFFu, v, tw0);
        rw1 = __shfl_sync(0xFFFFFFFFu, v, tw1);
        rw2 = __shfl_sync(0xFFFFFFFFu, v, tw2);
        rw3 = 0u;
    } else {
        const uint32_t va = __ldg(tile_u32 + lane);
        const uint32_t vb = (lane + 32 < n_u32) ? __ldg(tile_u32 + 32 + lane) : 0u;
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, va, tw0 & 31);
        const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, vb, tw0 & 31);
        rw0 = (tw0 < 32) ? a0 : b0;
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, va, tw1 & 31);
        const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, vb, tw1 & 31);
        rw1 = (tw1 < 32) ? a1 : b1;
        const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, va, tw2 & 31);
        const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, vb, tw2 & 31);
        rw2 = (tw2 < 32) ? a2 : b2;
        const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, va, tw3 & 31);
        const uint32_t b3 = __shfl_sync(0xFFFFFFFFu, vb, tw3 & 31);
        rw3 = (tw3 < 32) ? a3 : b3;
    }
}

__device__ __forceinline__ uint16_t exl3_extract_u16_from_4w(
    uint32_t r0,
    uint32_t r1,
    uint32_t r2,
    uint32_t r3,
    int rel
) {
    int wi = rel >> 5;
    int off = rel & 31;
    uint32_t hi = (wi == 0) ? r0 : ((wi == 1) ? r1 : r2);
    uint32_t lo = (wi == 0) ? r1 : ((wi == 1) ? r2 : r3);
    return (uint16_t)(__funnelshift_l(lo, hi, off) >> 16);
}

__device__ __forceinline__ uint32_t exl3_extract_u20_from_4w(
    uint32_t r0,
    uint32_t r1,
    uint32_t r2,
    uint32_t r3,
    int rel
) {
    int wi = rel >> 5;
    int off = rel & 31;
    uint32_t hi = (wi == 0) ? r0 : ((wi == 1) ? r1 : r2);
    uint32_t lo = (wi == 0) ? r1 : ((wi == 1) ? r2 : r3);
    return __funnelshift_l(lo, hi, off) >> 12;
}

__device__ __forceinline__ float exl3_decode_mul1f16_exact_f32(uint16_t q) {
    uint32_t h = (uint32_t)q * 0x83DCD12Du;
    uint32_t t = exl3_dp4a_u32(h, 0x01010101u, 0u);
    return ((float)((int)t - 510)) * 0.00676727294921875f;
}

__device__ __forceinline__ float exl3_decode_mul1_f32(
    uint16_t q,
    const float* s_mul1_f32
) {
    uint32_t h = (uint32_t)q * 0x83DCD12Du;
    uint32_t t = exl3_dp4a_u32(h, 0x01010101u, 0u);
    return s_mul1_f32[t];
}

__device__ __forceinline__ float exl3_decode_f32(
    uint16_t q,
    int codebook_id,
    const float* s_mul1_f32
) {
    if (codebook_id <= 1) {
        return exl3_decode_mul1_f32(q, s_mul1_f32);
    }
    if (codebook_id == 5) {
        uint32_t h = (uint32_t)q * 0x83DCD12Du;
        uint32_t t = exl3_dp4a_u32(h, 0x01010101u, 0u);
        return ((float)((int)t - 510)) * exl3_f16_bits_to_f32(0x1EEEu);
    }
    uint32_t x = (codebook_id == 3)
        ? ((uint32_t)q * 89226354u + 64248484u)
        : ((uint32_t)q * 0xCBAC1FEDu);
    uint32_t b = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    float sum = exl3_f16_bits_to_f32((uint16_t)(b & 0xFFFFu))
        + exl3_f16_bits_to_f32((uint16_t)(b >> 16));
    uint16_t h16 = exl3_f32_to_f16_bits_rne(sum);
    if (codebook_id == 4) {
        uint8_t e8 = exl3_f32_to_e4m3_rne_sat(exl3_f16_bits_to_f32(h16));
        h16 = exl3_e4m3_to_f16_bits(e8);
    }
    return exl3_f16_bits_to_f32(h16);
}

__device__ __forceinline__ uint16_t exl3_decode_f16_bits(
    uint16_t q,
    int codebook_id,
    const uint16_t* s_mul1_f16
) {
    if (codebook_id <= 1) {
        uint32_t h = (uint32_t)q * 0x83DCD12Du;
        uint32_t t = exl3_dp4a_u32(h, 0x01010101u, 0u);
        return s_mul1_f16[t];
    }
    if (codebook_id == 5) {
        uint32_t h = (uint32_t)q * 0x83DCD12Du;
        uint32_t t = exl3_dp4a_u32(h, 0x01010101u, 0u);
        return exl3_f32_to_f16_bits_rne(((float)((int)t - 510)) * exl3_f16_bits_to_f32(0x1EEEu));
    }
    uint32_t x = (codebook_id == 3)
        ? ((uint32_t)q * 89226354u + 64248484u)
        : ((uint32_t)q * 0xCBAC1FEDu);
    uint32_t b = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    float sum = exl3_f16_bits_to_f32((uint16_t)(b & 0xFFFFu))
        + exl3_f16_bits_to_f32((uint16_t)(b >> 16));
    uint16_t h16 = exl3_f32_to_f16_bits_rne(sum);
    if (codebook_id == 4) {
        uint8_t e8 = exl3_f32_to_e4m3_rne_sat(exl3_f16_bits_to_f32(h16));
        return exl3_e4m3_to_f16_bits(e8);
    }
    return h16;
}

__device__ __forceinline__ void exl3_decode_pmul1x_f32(
    uint32_t w,
    const float* s_mul1_f32,
    float& out0,
    float& out1
) {
    uint32_t m = w & 0x000FFFFFu;
    uint32_t x1 = m * 0x13755EC1u;
    uint32_t x2 = m * 0xF8D9B559u;
    uint32_t mix0 = (x1 & 0x0000FFFFu) | (x2 & 0xFFFF0000u);
    uint32_t mix1 = (x2 & 0x0000FFFFu) | (x1 & 0xFFFF0000u);
    uint32_t s0 = exl3_dp4a_u32(mix0, 0x01010101u, 0u);
    uint32_t s1 = exl3_dp4a_u32(mix1, 0x01010101u, 0u);
    out0 = s_mul1_f32[s0];
    out1 = s_mul1_f32[s1];
}

__device__ __forceinline__ void exl3_decode_pair_f32(
    uint32_t w,
    int codebook_id,
    const float* s_mul1_f32,
    float& out0,
    float& out1
) {
    uint32_t m = w & 0x000FFFFFu;
    if (codebook_id == 6 || codebook_id == 7) {
        uint32_t x1 = m * 0x13755EC1u;
        uint32_t x2 = m * 0xF8D9B559u;
        uint32_t mix0 = (x1 & 0x0000FFFFu) | (x2 & 0xFFFF0000u);
        uint32_t mix1 = (x2 & 0x0000FFFFu) | (x1 & 0xFFFF0000u);
        uint32_t s0 = exl3_dp4a_u32(mix0, 0x01010101u, 0u);
        uint32_t s1 = exl3_dp4a_u32(mix1, 0x01010101u, 0u);
        if (codebook_id == 6) {
            out0 = s_mul1_f32[s0];
            out1 = s_mul1_f32[s1];
        } else {
            float c = exl3_f16_bits_to_f32(0x1EEEu);
            out0 = ((float)((int)s0 - 510)) * c;
            out1 = ((float)((int)s1 - 510)) * c;
        }
        return;
    }
    uint32_t x1 = ((m * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t x2 = ((m * 0xBCA14C51u) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint16_t h0 = exl3_f32_to_f16_bits_rne(
        exl3_f16_bits_to_f32((uint16_t)(x1 & 0xFFFFu))
        + exl3_f16_bits_to_f32((uint16_t)(x2 >> 16))
    );
    uint16_t h1 = exl3_f32_to_f16_bits_rne(
        exl3_f16_bits_to_f32((uint16_t)(x1 >> 16))
        + exl3_f16_bits_to_f32((uint16_t)(x2 & 0xFFFFu))
    );
    if (codebook_id == 8) {
        h0 = exl3_e4m3_to_f16_bits(exl3_f32_to_e4m3_rne_sat(exl3_f16_bits_to_f32(h0)));
        h1 = exl3_e4m3_to_f16_bits(exl3_f32_to_e4m3_rne_sat(exl3_f16_bits_to_f32(h1)));
    }
    out0 = exl3_f16_bits_to_f32(h0);
    out1 = exl3_f16_bits_to_f32(h1);
}

__device__ __forceinline__ void exl3_decode_pair_f16_bits(
    uint32_t w,
    int codebook_id,
    const uint16_t* s_mul1_f16,
    uint16_t& out0,
    uint16_t& out1
) {
    uint32_t m = w & 0x000FFFFFu;
    if (codebook_id == 6 || codebook_id == 7) {
        uint32_t x1 = m * 0x13755EC1u;
        uint32_t x2 = m * 0xF8D9B559u;
        uint32_t mix0 = (x1 & 0x0000FFFFu) | (x2 & 0xFFFF0000u);
        uint32_t mix1 = (x2 & 0x0000FFFFu) | (x1 & 0xFFFF0000u);
        uint32_t s0 = exl3_dp4a_u32(mix0, 0x01010101u, 0u);
        uint32_t s1 = exl3_dp4a_u32(mix1, 0x01010101u, 0u);
        if (codebook_id == 6) {
            out0 = s_mul1_f16[s0];
            out1 = s_mul1_f16[s1];
        } else {
            float c = exl3_f16_bits_to_f32(0x1EEEu);
            out0 = exl3_f32_to_f16_bits_rne(((float)((int)s0 - 510)) * c);
            out1 = exl3_f32_to_f16_bits_rne(((float)((int)s1 - 510)) * c);
        }
        return;
    }
    uint32_t x1 = ((m * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t x2 = ((m * 0xBCA14C51u) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint16_t h0 = exl3_f32_to_f16_bits_rne(
        exl3_f16_bits_to_f32((uint16_t)(x1 & 0xFFFFu))
        + exl3_f16_bits_to_f32((uint16_t)(x2 >> 16))
    );
    uint16_t h1 = exl3_f32_to_f16_bits_rne(
        exl3_f16_bits_to_f32((uint16_t)(x1 >> 16))
        + exl3_f16_bits_to_f32((uint16_t)(x2 & 0xFFFFu))
    );
    if (codebook_id == 8) {
        h0 = exl3_e4m3_to_f16_bits(exl3_f32_to_e4m3_rne_sat(exl3_f16_bits_to_f32(h0)));
        h1 = exl3_e4m3_to_f16_bits(exl3_f32_to_e4m3_rne_sat(exl3_f16_bits_to_f32(h1)));
    }
    out0 = h0;
    out1 = h1;
}

__device__ __forceinline__ float exl3_warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void exl3_gemv_m1_core(
    const uint32_t* __restrict__ trellis_u32,
    int n_tiles_row,
    int nt_local,
    const float* __restrict__ x_rot,
    const float* __restrict__ s_mul1_f32,
    int k_tiles,
    int bits,
    int codebook_id,
    int wid,
    int lane,
    float& acc0,
    float& acc1
) {
    const int tile_u32_stride = bits << 3;
    const int half_bits = bits << 1;
    const int r0 = (lane & 3) * 2;
    const int r2 = r0 + 8;

    acc0 = 0.0f;
    acc1 = 0.0f;

    if (codebook_id <= 1 && bits == 4) {
        const int prev_lane = (lane - 1) & 31;
        const int next_lane = (lane + 1) & 31;
        for (int kt = wid; kt < k_tiles; kt += 8) {
            const uint32_t* tile_u32 =
                trellis_u32 + ((size_t)(kt * n_tiles_row + nt_local) * 32u);
            const uint32_t rw1 = __ldg(tile_u32 + lane);
            const uint32_t rw0 = __shfl_sync(0xFFFFFFFFu, rw1, prev_lane);
            const uint32_t rw2 = __shfl_sync(0xFFFFFFFFu, rw1, next_lane);
            const int k_off = kt << 4;
            const float2 xa = __ldg((const float2*)(x_rot + k_off + r0));
            const float2 xb = __ldg((const float2*)(x_rot + k_off + r2));
            acc0 = fmaf(exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw1, rw0, 20) >> 16), s_mul1_f32), xa.x, acc0);
            acc0 = fmaf(exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw1, rw0, 24) >> 16), s_mul1_f32), xa.y, acc0);
            acc0 = fmaf(exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw1, rw0, 28) >> 16), s_mul1_f32), xb.x, acc0);
            acc0 = fmaf(exl3_decode_mul1_f32((uint16_t)(rw1 >> 16), s_mul1_f32), xb.y, acc0);
            acc1 = fmaf(exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw2, rw1, 4) >> 16), s_mul1_f32), xa.x, acc1);
            acc1 = fmaf(exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw2, rw1, 8) >> 16), s_mul1_f32), xa.y, acc1);
            acc1 = fmaf(exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw2, rw1, 12) >> 16), s_mul1_f32), xb.x, acc1);
            acc1 = fmaf(exl3_decode_mul1_f32((uint16_t)(rw1 & 0xFFFFu), s_mul1_f32), xb.y, acc1);
        }
        return;
    }

    int tw0, tw1, tw2, tw3, toff0;
    if (codebook_id >= 6) {
        exl3_setup_pair_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    } else {
        exl3_setup_single_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    }

    if (codebook_id <= 1) {
        for (int kt = wid; kt < k_tiles; kt += 8) {
            const uint32_t* tile_u32 =
                trellis_u32 + ((size_t)(kt * n_tiles_row + nt_local) * (size_t)tile_u32_stride);
            uint32_t rw0, rw1, rw2, rw3;
            exl3_load_tile_4w(tile_u32, bits, lane, tw0, tw1, tw2, tw3, rw0, rw1, rw2, rw3);
            const int k_off = kt << 4;
            const float2 xa = __ldg((const float2*)(x_rot + k_off + r0));
            const float2 xb = __ldg((const float2*)(x_rot + k_off + r2));
            acc0 = fmaf(exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0), s_mul1_f32), xa.x, acc0);
            acc0 = fmaf(exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + bits), s_mul1_f32), xa.y, acc0);
            acc0 = fmaf(exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * bits), s_mul1_f32), xb.x, acc0);
            acc0 = fmaf(exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * bits), s_mul1_f32), xb.y, acc0);
            acc1 = fmaf(exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 4 * bits), s_mul1_f32), xa.x, acc1);
            acc1 = fmaf(exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 5 * bits), s_mul1_f32), xa.y, acc1);
            acc1 = fmaf(exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 6 * bits), s_mul1_f32), xb.x, acc1);
            acc1 = fmaf(exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 7 * bits), s_mul1_f32), xb.y, acc1);
        }
    } else if (codebook_id == 6) {
        for (int kt = wid; kt < k_tiles; kt += 8) {
            const uint32_t* tile_u32 =
                trellis_u32 + ((size_t)(kt * n_tiles_row + nt_local) * (size_t)tile_u32_stride);
            uint32_t rw0, rw1, rw2, rw3;
            exl3_load_tile_4w(tile_u32, bits, lane, tw0, tw1, tw2, tw3, rw0, rw1, rw2, rw3);
            const int k_off = kt << 4;
            const float2 xa = __ldg((const float2*)(x_rot + k_off + r0));
            const float2 xb = __ldg((const float2*)(x_rot + k_off + r2));
            float w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_decode_pmul1x_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0), s_mul1_f32, w0, w1);
            exl3_decode_pmul1x_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + half_bits), s_mul1_f32, w2, w3);
            exl3_decode_pmul1x_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * half_bits), s_mul1_f32, w4, w5);
            exl3_decode_pmul1x_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * half_bits), s_mul1_f32, w6, w7);
            acc0 = fmaf(w0, xa.x, acc0);
            acc0 = fmaf(w1, xa.y, acc0);
            acc0 = fmaf(w2, xb.x, acc0);
            acc0 = fmaf(w3, xb.y, acc0);
            acc1 = fmaf(w4, xa.x, acc1);
            acc1 = fmaf(w5, xa.y, acc1);
            acc1 = fmaf(w6, xb.x, acc1);
            acc1 = fmaf(w7, xb.y, acc1);
        }
    } else if (codebook_id >= 6) {
        for (int kt = wid; kt < k_tiles; kt += 8) {
            const uint32_t* tile_u32 =
                trellis_u32 + ((size_t)(kt * n_tiles_row + nt_local) * (size_t)tile_u32_stride);
            uint32_t rw0, rw1, rw2, rw3;
            exl3_load_tile_4w(tile_u32, bits, lane, tw0, tw1, tw2, tw3, rw0, rw1, rw2, rw3);
            const int k_off = kt << 4;
            const float2 xa = __ldg((const float2*)(x_rot + k_off + r0));
            const float2 xb = __ldg((const float2*)(x_rot + k_off + r2));
            float w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_decode_pair_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f32, w0, w1);
            exl3_decode_pair_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + half_bits), codebook_id, s_mul1_f32, w2, w3);
            exl3_decode_pair_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * half_bits), codebook_id, s_mul1_f32, w4, w5);
            exl3_decode_pair_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * half_bits), codebook_id, s_mul1_f32, w6, w7);
            acc0 = fmaf(w0, xa.x, acc0);
            acc0 = fmaf(w1, xa.y, acc0);
            acc0 = fmaf(w2, xb.x, acc0);
            acc0 = fmaf(w3, xb.y, acc0);
            acc1 = fmaf(w4, xa.x, acc1);
            acc1 = fmaf(w5, xa.y, acc1);
            acc1 = fmaf(w6, xb.x, acc1);
            acc1 = fmaf(w7, xb.y, acc1);
        }
    } else {
        for (int kt = wid; kt < k_tiles; kt += 8) {
            const uint32_t* tile_u32 =
                trellis_u32 + ((size_t)(kt * n_tiles_row + nt_local) * (size_t)tile_u32_stride);
            uint32_t rw0, rw1, rw2, rw3;
            exl3_load_tile_4w(tile_u32, bits, lane, tw0, tw1, tw2, tw3, rw0, rw1, rw2, rw3);
            const int k_off = kt << 4;
            const float2 xa = __ldg((const float2*)(x_rot + k_off + r0));
            const float2 xb = __ldg((const float2*)(x_rot + k_off + r2));
            acc0 = fmaf(exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f32), xa.x, acc0);
            acc0 = fmaf(exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + bits), codebook_id, s_mul1_f32), xa.y, acc0);
            acc0 = fmaf(exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * bits), codebook_id, s_mul1_f32), xb.x, acc0);
            acc0 = fmaf(exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * bits), codebook_id, s_mul1_f32), xb.y, acc0);
            acc1 = fmaf(exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 4 * bits), codebook_id, s_mul1_f32), xa.x, acc1);
            acc1 = fmaf(exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 5 * bits), codebook_id, s_mul1_f32), xa.y, acc1);
            acc1 = fmaf(exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 6 * bits), codebook_id, s_mul1_f32), xb.x, acc1);
            acc1 = fmaf(exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 7 * bits), codebook_id, s_mul1_f32), xb.y, acc1);
        }
    }
}

__device__ __forceinline__ void exl3_gemv_batch_core(
    const uint32_t* __restrict__ trellis_u32,
    int n_tiles_row,
    int nt_local,
    const float* __restrict__ x_rot_batch,
    const float* __restrict__ s_mul1_f32,
    int m_batch,
    int k,
    int k_tiles,
    int bits,
    int codebook_id,
    int wid,
    int lane,
    float acc0[8],
    float acc1[8]
) {
    const int tile_u32_stride = bits << 3;
    const int half_bits = bits << 1;
    const int r0 = (lane & 3) * 2;
    const int r2 = r0 + 8;

    #pragma unroll
    for (int m = 0; m < 8; m++) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if (codebook_id <= 1 && bits == 4) {
        const int prev_lane = (lane - 1) & 31;
        const int next_lane = (lane + 1) & 31;
        for (int kt = wid; kt < k_tiles; kt += 8) {
            const uint32_t* tile_u32 =
                trellis_u32 + ((size_t)(kt * n_tiles_row + nt_local) * 32u);
            const uint32_t rw1 = __ldg(tile_u32 + lane);
            const uint32_t rw0 = __shfl_sync(0xFFFFFFFFu, rw1, prev_lane);
            const uint32_t rw2 = __shfl_sync(0xFFFFFFFFu, rw1, next_lane);
            const float w0 = exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw1, rw0, 20) >> 16), s_mul1_f32);
            const float w1 = exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw1, rw0, 24) >> 16), s_mul1_f32);
            const float w2 = exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw1, rw0, 28) >> 16), s_mul1_f32);
            const float w3 = exl3_decode_mul1_f32((uint16_t)(rw1 >> 16), s_mul1_f32);
            const float w4 = exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw2, rw1, 4) >> 16), s_mul1_f32);
            const float w5 = exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw2, rw1, 8) >> 16), s_mul1_f32);
            const float w6 = exl3_decode_mul1_f32((uint16_t)(__funnelshift_l(rw2, rw1, 12) >> 16), s_mul1_f32);
            const float w7 = exl3_decode_mul1_f32((uint16_t)(rw1 & 0xFFFFu), s_mul1_f32);
            const int k_off = kt << 4;
            for (int m = 0; m < m_batch; m++) {
                const float* xm = x_rot_batch + ((size_t)m * (size_t)k) + k_off;
                const float2 xa = __ldg((const float2*)(xm + r0));
                const float2 xb = __ldg((const float2*)(xm + r2));
                acc0[m] = fmaf(w0, xa.x, acc0[m]);
                acc0[m] = fmaf(w1, xa.y, acc0[m]);
                acc0[m] = fmaf(w2, xb.x, acc0[m]);
                acc0[m] = fmaf(w3, xb.y, acc0[m]);
                acc1[m] = fmaf(w4, xa.x, acc1[m]);
                acc1[m] = fmaf(w5, xa.y, acc1[m]);
                acc1[m] = fmaf(w6, xb.x, acc1[m]);
                acc1[m] = fmaf(w7, xb.y, acc1[m]);
            }
        }
        return;
    }

    int tw0, tw1, tw2, tw3, toff0;
    if (codebook_id >= 6) {
        exl3_setup_pair_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    } else {
        exl3_setup_single_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    }

    for (int kt = wid; kt < k_tiles; kt += 8) {
        const uint32_t* tile_u32 =
            trellis_u32 + ((size_t)(kt * n_tiles_row + nt_local) * (size_t)tile_u32_stride);
        uint32_t rw0, rw1, rw2, rw3;
        exl3_load_tile_4w(tile_u32, bits, lane, tw0, tw1, tw2, tw3, rw0, rw1, rw2, rw3);
        const int k_off = kt << 4;

        float w0, w1, w2, w3, w4, w5, w6, w7;
        if (codebook_id <= 1) {
            w0 = exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0), s_mul1_f32);
            w1 = exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + bits), s_mul1_f32);
            w2 = exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * bits), s_mul1_f32);
            w3 = exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * bits), s_mul1_f32);
            w4 = exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 4 * bits), s_mul1_f32);
            w5 = exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 5 * bits), s_mul1_f32);
            w6 = exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 6 * bits), s_mul1_f32);
            w7 = exl3_decode_mul1_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 7 * bits), s_mul1_f32);
        } else if (codebook_id == 6) {
            exl3_decode_pmul1x_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0), s_mul1_f32, w0, w1);
            exl3_decode_pmul1x_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + half_bits), s_mul1_f32, w2, w3);
            exl3_decode_pmul1x_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * half_bits), s_mul1_f32, w4, w5);
            exl3_decode_pmul1x_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * half_bits), s_mul1_f32, w6, w7);
        } else if (codebook_id >= 6) {
            exl3_decode_pair_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f32, w0, w1);
            exl3_decode_pair_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + half_bits), codebook_id, s_mul1_f32, w2, w3);
            exl3_decode_pair_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * half_bits), codebook_id, s_mul1_f32, w4, w5);
            exl3_decode_pair_f32(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * half_bits), codebook_id, s_mul1_f32, w6, w7);
        } else {
            w0 = exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f32);
            w1 = exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + bits), codebook_id, s_mul1_f32);
            w2 = exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * bits), codebook_id, s_mul1_f32);
            w3 = exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * bits), codebook_id, s_mul1_f32);
            w4 = exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 4 * bits), codebook_id, s_mul1_f32);
            w5 = exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 5 * bits), codebook_id, s_mul1_f32);
            w6 = exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 6 * bits), codebook_id, s_mul1_f32);
            w7 = exl3_decode_f32(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 7 * bits), codebook_id, s_mul1_f32);
        }

        for (int m = 0; m < m_batch; m++) {
            const float* xm = x_rot_batch + ((size_t)m * (size_t)k) + k_off;
            const float2 xa = __ldg((const float2*)(xm + r0));
            const float2 xb = __ldg((const float2*)(xm + r2));
            acc0[m] = fmaf(w0, xa.x, acc0[m]);
            acc0[m] = fmaf(w1, xa.y, acc0[m]);
            acc0[m] = fmaf(w2, xb.x, acc0[m]);
            acc0[m] = fmaf(w3, xb.y, acc0[m]);
            acc1[m] = fmaf(w4, xa.x, acc1[m]);
            acc1[m] = fmaf(w5, xa.y, acc1[m]);
            acc1[m] = fmaf(w6, xb.x, acc1[m]);
            acc1[m] = fmaf(w7, xb.y, acc1[m]);
        }
    }
}

extern "C" {

__global__ void k_exl3_mul1_gemv_m1(
    const uint8_t* __restrict__ trellis,
    const float* __restrict__ x_rot,
    float* __restrict__ out_z,
    const float* __restrict__ lut_f32,
    int k,
    int n,
    int bits,
    int codebook_id
) {
    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int nt = (int)blockIdx.x;
    if (nt >= n_tiles || k_tiles <= 0 || bits <= 0) {
        return;
    }

    __shared__ __align__(16) float s_mul1_f32[1024];
    __shared__ float s_reduce[8][16];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1 || codebook_id == 6) {
        if (tid < 256) {
            const float4* src = (const float4*)(lut_f32 + ((codebook_id == 1) ? 1024 : 0));
            ((float4*)s_mul1_f32)[tid] = __ldg(src + tid);
        }
    }
    __syncthreads();

    float acc0, acc1;
    exl3_gemv_m1_core(
        (const uint32_t*)trellis,
        n_tiles,
        nt,
        x_rot,
        s_mul1_f32,
        k_tiles,
        bits,
        codebook_id,
        wid,
        lane,
        acc0,
        acc1
    );

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    if ((lane & 3) == 0) {
        s_reduce[wid][c0] = acc0;
        s_reduce[wid][c1] = acc1;
    }
    __syncthreads();

    if (tid < 16) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            tot += s_reduce[w][tid];
        }
        out_z[(nt << 4) + tid] = tot;
    }
}

__global__ void k_exl3_mul1_gemv_batch(
    const uint8_t* __restrict__ trellis,
    const float* __restrict__ x_rot_batch,
    float* __restrict__ out_z_batch,
    const float* __restrict__ lut_f32,
    int m_batch,
    int k,
    int n,
    int bits,
    int codebook_id
) {
    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int nt = (int)blockIdx.x;
    if (nt >= n_tiles || k_tiles <= 0 || bits <= 0 || m_batch <= 0 || m_batch > 8) {
        return;
    }

    __shared__ __align__(16) float s_mul1_f32[1024];
    __shared__ float s_reduce[8][8][16];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1 || codebook_id == 6) {
        if (tid < 256) {
            const float4* src = (const float4*)(lut_f32 + ((codebook_id == 1) ? 1024 : 0));
            ((float4*)s_mul1_f32)[tid] = __ldg(src + tid);
        }
    }
    __syncthreads();

    float acc0[8];
    float acc1[8];
    exl3_gemv_batch_core(
        (const uint32_t*)trellis,
        n_tiles,
        nt,
        x_rot_batch,
        s_mul1_f32,
        m_batch,
        k,
        k_tiles,
        bits,
        codebook_id,
        wid,
        lane,
        acc0,
        acc1
    );

    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    for (int m = 0; m < m_batch; m++) {
        float v0 = acc0[m];
        float v1 = acc1[m];
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
        if ((lane & 3) == 0) {
            s_reduce[m][wid][c0] = v0;
            s_reduce[m][wid][c1] = v1;
        }
    }
    __syncthreads();

    if (tid < m_batch * 16) {
        const int m = tid >> 4;
        const int col = tid & 15;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            tot += s_reduce[m][w][col];
        }
        out_z_batch[(size_t)m * (size_t)n + (size_t)((nt << 4) + col)] = tot;
    }
}

__global__ void k_exl3_unit128_mixed_gemv_m1(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ unit_desc,
    const float* __restrict__ x_rot_multi,
    float* __restrict__ out_z,
    const float* __restrict__ lut_f32,
    int k,
    int n_units
) {
    const int k_tiles = k >> 4;
    const int nt_global = (int)blockIdx.x;
    const int u = nt_global >> 3;
    const int nt_local = nt_global & 7;
    if (u >= n_units || k_tiles <= 0) {
        return;
    }

    const uint32_t trellis_off = __ldg(unit_desc + (u << 1));
    const uint32_t meta = __ldg(unit_desc + (u << 1) + 1);
    const int bits = (int)(meta & 0xFFu);
    const int codebook_id = (int)((meta >> 8) & 0xFFu);
    const int suh_idx = (int)((meta >> 16) & 0xFFu);
    if (bits <= 0) {
        return;
    }

    __shared__ __align__(16) float s_mul1_f32[1024];
    __shared__ float s_reduce[8][16];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1 || codebook_id == 6) {
        if (tid < 256) {
            const float4* src = (const float4*)(lut_f32 + ((codebook_id == 1) ? 1024 : 0));
            ((float4*)s_mul1_f32)[tid] = __ldg(src + tid);
        }
    }
    __syncthreads();

    float acc0, acc1;
    exl3_gemv_m1_core(
        trellis_u32 + (size_t)trellis_off,
        8,
        nt_local,
        x_rot_multi + ((size_t)suh_idx * (size_t)k),
        s_mul1_f32,
        k_tiles,
        bits,
        codebook_id,
        wid,
        lane,
        acc0,
        acc1
    );

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    if ((lane & 3) == 0) {
        s_reduce[wid][c0] = acc0;
        s_reduce[wid][c1] = acc1;
    }
    __syncthreads();

    if (tid < 16) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            tot += s_reduce[w][tid];
        }
        out_z[(nt_global << 4) + tid] = tot;
    }
}

__global__ void k_exl3_unit128_mixed_gemv_batch(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ unit_desc,
    const float* __restrict__ x_rot_multi,
    float* __restrict__ out_z_batch,
    const float* __restrict__ lut_f32,
    int m_batch,
    int k,
    int n_units
) {
    const int k_tiles = k >> 4;
    const int nt_global = (int)blockIdx.x;
    const int u = nt_global >> 3;
    const int nt_local = nt_global & 7;
    if (u >= n_units || k_tiles <= 0 || m_batch <= 0 || m_batch > 8) {
        return;
    }

    const uint32_t trellis_off = __ldg(unit_desc + (u << 1));
    const uint32_t meta = __ldg(unit_desc + (u << 1) + 1);
    const int bits = (int)(meta & 0xFFu);
    const int codebook_id = (int)((meta >> 8) & 0xFFu);
    const int suh_idx = (int)((meta >> 16) & 0xFFu);
    if (bits <= 0) {
        return;
    }

    __shared__ __align__(16) float s_mul1_f32[1024];
    __shared__ float s_reduce[8][8][16];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1 || codebook_id == 6) {
        if (tid < 256) {
            const float4* src = (const float4*)(lut_f32 + ((codebook_id == 1) ? 1024 : 0));
            ((float4*)s_mul1_f32)[tid] = __ldg(src + tid);
        }
    }
    __syncthreads();

    float acc0[8];
    float acc1[8];
    exl3_gemv_batch_core(
        trellis_u32 + (size_t)trellis_off,
        8,
        nt_local,
        x_rot_multi + ((size_t)suh_idx * (size_t)m_batch * (size_t)k),
        s_mul1_f32,
        m_batch,
        k,
        k_tiles,
        bits,
        codebook_id,
        wid,
        lane,
        acc0,
        acc1
    );

    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    for (int m = 0; m < m_batch; m++) {
        float v0 = acc0[m];
        float v1 = acc1[m];
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
        if ((lane & 3) == 0) {
            s_reduce[m][wid][c0] = v0;
            s_reduce[m][wid][c1] = v1;
        }
    }
    __syncthreads();

    const int n = n_units << 7;
    if (tid < m_batch * 16) {
        const int m = tid >> 4;
        const int col = tid & 15;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            tot += s_reduce[m][w][col];
        }
        out_z_batch[(size_t)m * (size_t)n + (size_t)((nt_global << 4) + col)] = tot;
    }
}

__global__ void k_exl3_unit128_mixed_reconstruct_f16_nk_grouped(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ unit_desc,
    uint16_t* __restrict__ out_f16_nk,
    const uint16_t* __restrict__ lut_u16,
    int k,
    int n_units
) {
    const int k_tiles = k >> 4;
    const int kt = (int)blockIdx.x;
    const int u = (int)blockIdx.y;
    if (kt >= k_tiles || u >= n_units) {
        return;
    }

    const uint32_t trellis_off = __ldg(unit_desc + (u << 1));
    const uint32_t meta = __ldg(unit_desc + (u << 1) + 1);
    const int bits = (int)(meta & 0xFFu);
    const int codebook_id = (int)((meta >> 8) & 0xFFu);
    const int grp_pos = (int)((meta >> 24) & 0xFFu);
    if (bits <= 0) {
        return;
    }

    __shared__ __align__(16) uint16_t s_mul1_f16[1024];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1 || codebook_id == 6) {
        if (tid < 128) {
            const uint4* src = (const uint4*)(lut_u16 + ((codebook_id == 1) ? 1024 : 0));
            ((uint4*)s_mul1_f16)[tid] = __ldg(src + tid);
        }
    }
    __syncthreads();

    const int nt_local = wid;
    const int tile_u32_stride = bits << 3;
    const int half_bits = bits << 1;
    const uint32_t* tile_u32 =
        trellis_u32 + (size_t)trellis_off + ((size_t)((kt << 3) + nt_local) * (size_t)tile_u32_stride);

    const int r0 = (lane & 3) * 2;
    const int r1 = r0 + 1;
    const int r2 = r0 + 8;
    const int r3 = r0 + 9;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int k_base = kt << 4;
    const int n_base = (grp_pos << 7) + (nt_local << 4);

    int tw0, tw1, tw2, tw3, toff0;
    if (codebook_id >= 6) {
        exl3_setup_pair_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    } else {
        exl3_setup_single_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    }
    uint32_t rw0, rw1, rw2, rw3;
    exl3_load_tile_4w(tile_u32, bits, lane, tw0, tw1, tw2, tw3, rw0, rw1, rw2, rw3);

    uint16_t h0, h1, h2, h3, h4, h5, h6, h7;
    if (codebook_id >= 6) {
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f16, h0, h1);
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + half_bits), codebook_id, s_mul1_f16, h2, h3);
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * half_bits), codebook_id, s_mul1_f16, h4, h5);
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * half_bits), codebook_id, s_mul1_f16, h6, h7);
    } else {
        h0 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f16);
        h1 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + bits), codebook_id, s_mul1_f16);
        h2 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * bits), codebook_id, s_mul1_f16);
        h3 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * bits), codebook_id, s_mul1_f16);
        h4 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 4 * bits), codebook_id, s_mul1_f16);
        h5 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 5 * bits), codebook_id, s_mul1_f16);
        h6 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 6 * bits), codebook_id, s_mul1_f16);
        h7 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 7 * bits), codebook_id, s_mul1_f16);
    }

    out_f16_nk[(size_t)(n_base + c0) * (size_t)k + (size_t)(k_base + r0)] = h0;
    out_f16_nk[(size_t)(n_base + c0) * (size_t)k + (size_t)(k_base + r1)] = h1;
    out_f16_nk[(size_t)(n_base + c0) * (size_t)k + (size_t)(k_base + r2)] = h2;
    out_f16_nk[(size_t)(n_base + c0) * (size_t)k + (size_t)(k_base + r3)] = h3;
    out_f16_nk[(size_t)(n_base + c1) * (size_t)k + (size_t)(k_base + r0)] = h4;
    out_f16_nk[(size_t)(n_base + c1) * (size_t)k + (size_t)(k_base + r1)] = h5;
    out_f16_nk[(size_t)(n_base + c1) * (size_t)k + (size_t)(k_base + r2)] = h6;
    out_f16_nk[(size_t)(n_base + c1) * (size_t)k + (size_t)(k_base + r3)] = h7;
}

__global__ void k_exl3_reconstruct_f16(
    const uint8_t* __restrict__ trellis,
    uint16_t* __restrict__ out_f16_kn,
    const uint16_t* __restrict__ lut_u16,
    int k,
    int n,
    int bits,
    int codebook_id
) {
    __shared__ __align__(16) uint16_t s_mul1_f16[1024];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1 || codebook_id == 6) {
        if (tid < 128) {
            const uint4* src = (const uint4*)(lut_u16 + ((codebook_id == 1) ? 1024 : 0));
            ((uint4*)s_mul1_f16)[tid] = __ldg(src + tid);
        }
    }
    __syncthreads();

    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int total_tiles = k_tiles * n_tiles;
    const int tile_id = ((int)blockIdx.x << 3) + wid;
    if (tile_id >= total_tiles || n_tiles <= 0 || bits <= 0) {
        return;
    }

    const int kt = tile_id / n_tiles;
    const int nt = tile_id - kt * n_tiles;
    const int tile_u32_stride = bits << 3;
    const int half_bits = bits << 1;
    const uint32_t* tile_u32 =
        ((const uint32_t*)trellis) + ((size_t)tile_id * (size_t)tile_u32_stride);

    const int r0 = (lane & 3) * 2;
    const int r1 = r0 + 1;
    const int r2 = r0 + 8;
    const int r3 = r0 + 9;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int k_base = kt << 4;
    const int n_base = nt << 4;

    int tw0, tw1, tw2, tw3, toff0;
    if (codebook_id >= 6) {
        exl3_setup_pair_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    } else {
        exl3_setup_single_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    }
    uint32_t rw0, rw1, rw2, rw3;
    exl3_load_tile_4w(tile_u32, bits, lane, tw0, tw1, tw2, tw3, rw0, rw1, rw2, rw3);

    uint16_t h0, h1, h2, h3, h4, h5, h6, h7;
    if (codebook_id >= 6) {
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f16, h0, h1);
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + half_bits), codebook_id, s_mul1_f16, h2, h3);
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * half_bits), codebook_id, s_mul1_f16, h4, h5);
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * half_bits), codebook_id, s_mul1_f16, h6, h7);
    } else {
        h0 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f16);
        h1 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + bits), codebook_id, s_mul1_f16);
        h2 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * bits), codebook_id, s_mul1_f16);
        h3 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * bits), codebook_id, s_mul1_f16);
        h4 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 4 * bits), codebook_id, s_mul1_f16);
        h5 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 5 * bits), codebook_id, s_mul1_f16);
        h6 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 6 * bits), codebook_id, s_mul1_f16);
        h7 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 7 * bits), codebook_id, s_mul1_f16);
    }

    out_f16_kn[(size_t)(k_base + r0) * (size_t)n + (size_t)(n_base + c0)] = h0;
    out_f16_kn[(size_t)(k_base + r1) * (size_t)n + (size_t)(n_base + c0)] = h1;
    out_f16_kn[(size_t)(k_base + r2) * (size_t)n + (size_t)(n_base + c0)] = h2;
    out_f16_kn[(size_t)(k_base + r3) * (size_t)n + (size_t)(n_base + c0)] = h3;
    out_f16_kn[(size_t)(k_base + r0) * (size_t)n + (size_t)(n_base + c1)] = h4;
    out_f16_kn[(size_t)(k_base + r1) * (size_t)n + (size_t)(n_base + c1)] = h5;
    out_f16_kn[(size_t)(k_base + r2) * (size_t)n + (size_t)(n_base + c1)] = h6;
    out_f16_kn[(size_t)(k_base + r3) * (size_t)n + (size_t)(n_base + c1)] = h7;
}

__global__ void k_fwht128_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale_pre,
    const float* __restrict__ scale_post,
    float* __restrict__ out,
    int total_elems,
    int vec_dim
) {
    const int n_blocks = total_elems >> 7;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = ((int)blockIdx.x << 3) + wid;
    if (blk >= n_blocks) {
        return;
    }

    const int base = blk << 7;
    const int i0 = base + lane;
    const int i1 = i0 + 32;
    const int i2 = i0 + 64;
    const int i3 = i0 + 96;

    const int vec_blocks = (vec_dim >= 128) ? (vec_dim >> 7) : n_blocks;
    const int s_blk = (blk < vec_blocks) ? blk : (blk - (blk / vec_blocks) * vec_blocks);
    const int s_base = s_blk << 7;
    const int s0 = s_base + lane;
    const int s1 = s0 + 32;
    const int s2 = s0 + 64;
    const int s3 = s0 + 96;

    float v0 = x[i0];
    float v1 = x[i1];
    float v2 = x[i2];
    float v3 = x[i3];

    if (scale_pre != nullptr) {
        v0 *= scale_pre[s0];
        v1 *= scale_pre[s1];
        v2 *= scale_pre[s2];
        v3 *= scale_pre[s3];
    }

    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool is_lo = (lane & s) == 0;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, s);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, s);
        v0 = is_lo ? (v0 + p0) : (p0 - v0);
        v1 = is_lo ? (v1 + p1) : (p1 - v1);
        v2 = is_lo ? (v2 + p2) : (p2 - v2);
        v3 = is_lo ? (v3 + p3) : (p3 - v3);
    }

    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;

    const float inv_sqrt_128 = 0.0883883476f;
    float r0 = (a0 + a2) * inv_sqrt_128;
    float r1 = (a1 + a3) * inv_sqrt_128;
    float r2 = (a0 - a2) * inv_sqrt_128;
    float r3 = (a1 - a3) * inv_sqrt_128;

    if (scale_post != nullptr) {
        r0 *= scale_post[s0];
        r1 *= scale_post[s1];
        r2 *= scale_post[s2];
        r3 *= scale_post[s3];
    }

    out[i0] = r0;
    out[i1] = r1;
    out[i2] = r2;
    out[i3] = r3;
}

__global__ void k_fwht128_multi_suh_f32(
    const float* __restrict__ x,
    const float* __restrict__ suh_table,
    float* __restrict__ out,
    int m_batch,
    int n_suh,
    int k
) {
    const int k_blocks = k >> 7;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = ((int)blockIdx.x << 3) + wid;
    const int s = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (blk >= k_blocks || s >= n_suh || m >= m_batch) {
        return;
    }

    const int blk_off = (blk << 7) + lane;
    const float* xm = x + ((size_t)m * (size_t)k) + blk_off;
    const float* ss = suh_table + ((size_t)s * (size_t)k) + blk_off;
    float* dst = out + ((size_t)(s * m_batch + m) * (size_t)k) + blk_off;

    float v0 = __ldg(xm) * __ldg(ss);
    float v1 = __ldg(xm + 32) * __ldg(ss + 32);
    float v2 = __ldg(xm + 64) * __ldg(ss + 64);
    float v3 = __ldg(xm + 96) * __ldg(ss + 96);

    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        const bool is_lo = (lane & step) == 0;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, step);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, step);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, step);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, step);
        v0 = is_lo ? (v0 + p0) : (p0 - v0);
        v1 = is_lo ? (v1 + p1) : (p1 - v1);
        v2 = is_lo ? (v2 + p2) : (p2 - v2);
        v3 = is_lo ? (v3 + p3) : (p3 - v3);
    }

    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;

    const float inv_sqrt_128 = 0.0883883476f;
    dst[0] = (a0 + a2) * inv_sqrt_128;
    dst[32] = (a1 + a3) * inv_sqrt_128;
    dst[64] = (a0 - a2) * inv_sqrt_128;
    dst[96] = (a1 - a3) * inv_sqrt_128;
}

__global__ void k_fwht128_scatter_units_f32(
    const float* __restrict__ z_grp,
    const float* __restrict__ svh,
    const uint32_t* __restrict__ unit_order,
    float* __restrict__ out,
    int m_batch,
    int grp_unit_start,
    int grp_unit_count,
    int n_total
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int lu = ((int)blockIdx.x << 3) + wid;
    const int m = (int)blockIdx.y;
    if (lu >= grp_unit_count || m >= m_batch) {
        return;
    }

    const int n_grp = grp_unit_count << 7;
    const float* src = z_grp + ((size_t)m * (size_t)n_grp) + ((size_t)lu << 7) + lane;
    const int orig_u = (int)__ldg(unit_order + grp_unit_start + lu);
    const float* sv = svh + ((size_t)orig_u << 7) + lane;
    float* dst = out + ((size_t)m * (size_t)n_total) + ((size_t)orig_u << 7) + lane;

    float v0 = src[0];
    float v1 = src[32];
    float v2 = src[64];
    float v3 = src[96];

    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        const bool is_lo = (lane & step) == 0;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, step);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, step);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, step);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, step);
        v0 = is_lo ? (v0 + p0) : (p0 - v0);
        v1 = is_lo ? (v1 + p1) : (p1 - v1);
        v2 = is_lo ? (v2 + p2) : (p2 - v2);
        v3 = is_lo ? (v3 + p3) : (p3 - v3);
    }

    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;

    const float inv_sqrt_128 = 0.0883883476f;
    dst[0] = (a0 + a2) * inv_sqrt_128 * __ldg(sv);
    dst[32] = (a1 + a3) * inv_sqrt_128 * __ldg(sv + 32);
    dst[64] = (a0 - a2) * inv_sqrt_128 * __ldg(sv + 64);
    dst[96] = (a1 - a3) * inv_sqrt_128 * __ldg(sv + 96);
}

__global__ void k_fp8_e4m3_b128_gemv(
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scale_inv,
    const float* __restrict__ x,
    float* __restrict__ out,
    const float* __restrict__ lut_f32,
    int rows,
    int cols
) {
    __shared__ __align__(16) float s_e4m3_f32[256];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < 64) {
        const float4* src = (const float4*)(lut_f32 + 2048);
        ((float4*)s_e4m3_f32)[tid] = __ldg(src + tid);
    }
    __syncthreads();

    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows) {
        return;
    }

    const int scale_cols = (cols + 127) >> 7;
    const int br = row >> 7;
    const float* s_row = scale_inv + ((size_t)br * (size_t)scale_cols);
    const uint8_t* w_row = qweight + ((size_t)row * (size_t)cols);

    float row_acc = 0.0f;
    for (int bc = 0; bc < scale_cols; bc++) {
        const float s = __ldg(s_row + bc);
        const int c0 = bc << 7;
        const int c1 = (c0 + 128 < cols) ? (c0 + 128) : cols;
        float blk_acc = 0.0f;
        for (int c = c0 + lane; c < c1; c += 32) {
            float w = s_e4m3_f32[__ldg(w_row + c)];
            blk_acc = fmaf(w, __ldg(x + c), blk_acc);
        }
        row_acc = fmaf(blk_acc, s, row_acc);
    }

    row_acc = exl3_warp_reduce_sum_f32(row_acc);
    if (lane == 0) {
        out[row] = row_acc;
    }
}

__global__ void k_int8_g64_gemv(
    const int8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales_f16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows) {
        return;
    }

    const int n_groups = cols >> 6;
    const int8_t* w_row = qweight + ((size_t)row * (size_t)cols);
    const uint16_t* s_row = scales_f16 + ((size_t)row * (size_t)n_groups);
    const int g_off = lane >> 4;
    const int e_off = (lane & 15) << 2;

    float row_acc = 0.0f;
    for (int g0 = 0; g0 < n_groups; g0 += 2) {
        const int g = g0 + g_off;
        if (g < n_groups) {
            const float s = exl3_f16_bits_to_f32(__ldg(s_row + g));
            const int c = (g << 6) + e_off;
            const uint32_t w4 = __ldg((const uint32_t*)(w_row + c));
            const float4 xv = __ldg((const float4*)(x + c));
            const float d4 = fmaf(
                (float)(int8_t)(w4 & 0xFFu),
                xv.x,
                fmaf(
                    (float)(int8_t)((w4 >> 8) & 0xFFu),
                    xv.y,
                    fmaf(
                        (float)(int8_t)((w4 >> 16) & 0xFFu),
                        xv.z,
                        (float)(int8_t)(w4 >> 24) * xv.w
                    )
                )
            );
            row_acc = fmaf(d4, s, row_acc);
        }
    }

    row_acc = exl3_warp_reduce_sum_f32(row_acc);
    if (lane == 0) {
        out[row] = row_acc;
    }
}

__global__ void k_int8_g64_gemv_small_n(
    const int8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales_f16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    __shared__ float s_warp[8];
    const int row = (int)blockIdx.x;
    if (row >= rows) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = cols >> 6;
    const int8_t* w_row = qweight + ((size_t)row * (size_t)cols);
    const uint16_t* s_row = scales_f16 + ((size_t)row * (size_t)n_groups);
    const int g_off = lane >> 4;
    const int e_off = (lane & 15) << 2;

    float acc = 0.0f;
    for (int g0 = wid << 1; g0 < n_groups; g0 += 16) {
        const int g = g0 + g_off;
        if (g < n_groups) {
            const float s = exl3_f16_bits_to_f32(__ldg(s_row + g));
            const int c = (g << 6) + e_off;
            const uint32_t w4 = __ldg((const uint32_t*)(w_row + c));
            const float4 xv = __ldg((const float4*)(x + c));
            const float d4 = fmaf(
                (float)(int8_t)(w4 & 0xFFu),
                xv.x,
                fmaf(
                    (float)(int8_t)((w4 >> 8) & 0xFFu),
                    xv.y,
                    fmaf(
                        (float)(int8_t)((w4 >> 16) & 0xFFu),
                        xv.z,
                        (float)(int8_t)(w4 >> 24) * xv.w
                    )
                )
            );
            acc = fmaf(d4, s, acc);
        }
    }
    acc = exl3_warp_reduce_sum_f32(acc);
    if (lane == 0) {
        s_warp[wid] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_warp[w];
        }
        out[row] = tot;
    }
}

__global__ void k_mxfp8_g32_gemv(
    const uint8_t* __restrict__ qweight,
    const uint8_t* __restrict__ e8m0,
    const float* __restrict__ x,
    float* __restrict__ out,
    const float* __restrict__ lut_f32,
    int rows,
    int cols
) {
    __shared__ __align__(16) float s_e4m3_f32[256];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < 64) {
        const float4* src = (const float4*)(lut_f32 + 2048);
        ((float4*)s_e4m3_f32)[tid] = __ldg(src + tid);
    }
    __syncthreads();

    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows) {
        return;
    }

    const int n_groups = cols >> 5;
    const uint8_t* w_row = qweight + ((size_t)row * (size_t)cols);
    const uint8_t* s_row = e8m0 + ((size_t)row * (size_t)n_groups);
    const int g_off = lane >> 3;
    const int e_off = (lane & 7) << 2;

    float row_acc = 0.0f;
    for (int g0 = 0; g0 < n_groups; g0 += 4) {
        const int g = g0 + g_off;
        if (g < n_groups) {
            const float s = exl3_e8m0_to_f32(__ldg(s_row + g));
            const int c = (g << 5) + e_off;
            const uint32_t w4 = __ldg((const uint32_t*)(w_row + c));
            const float4 xv = __ldg((const float4*)(x + c));
            const float d4 = fmaf(
                s_e4m3_f32[w4 & 0xFFu],
                xv.x,
                fmaf(
                    s_e4m3_f32[(w4 >> 8) & 0xFFu],
                    xv.y,
                    fmaf(
                        s_e4m3_f32[(w4 >> 16) & 0xFFu],
                        xv.z,
                        s_e4m3_f32[w4 >> 24] * xv.w
                    )
                )
            );
            row_acc = fmaf(d4, s, row_acc);
        }
    }

    row_acc = exl3_warp_reduce_sum_f32(row_acc);
    if (lane == 0) {
        out[row] = row_acc;
    }
}

__global__ void k_mxfp8_g32_gemv_small_n(
    const uint8_t* __restrict__ qweight,
    const uint8_t* __restrict__ e8m0,
    const float* __restrict__ x,
    float* __restrict__ out,
    const float* __restrict__ lut_f32,
    int rows,
    int cols
) {
    __shared__ __align__(16) float s_e4m3_f32[256];
    __shared__ float s_warp[8];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < 64) {
        const float4* src = (const float4*)(lut_f32 + 2048);
        ((float4*)s_e4m3_f32)[tid] = __ldg(src + tid);
    }
    __syncthreads();

    const int row = (int)blockIdx.x;
    if (row >= rows) {
        return;
    }

    const int n_groups = cols >> 5;
    const uint8_t* w_row = qweight + ((size_t)row * (size_t)cols);
    const uint8_t* s_row = e8m0 + ((size_t)row * (size_t)n_groups);
    const int g_off = lane >> 3;
    const int e_off = (lane & 7) << 2;

    float acc = 0.0f;
    for (int g0 = wid << 2; g0 < n_groups; g0 += 32) {
        const int g = g0 + g_off;
        if (g < n_groups) {
            const float s = exl3_e8m0_to_f32(__ldg(s_row + g));
            const int c = (g << 5) + e_off;
            const uint32_t w4 = __ldg((const uint32_t*)(w_row + c));
            const float4 xv = __ldg((const float4*)(x + c));
            const float d4 = fmaf(
                s_e4m3_f32[w4 & 0xFFu],
                xv.x,
                fmaf(
                    s_e4m3_f32[(w4 >> 8) & 0xFFu],
                    xv.y,
                    fmaf(
                        s_e4m3_f32[(w4 >> 16) & 0xFFu],
                        xv.z,
                        s_e4m3_f32[w4 >> 24] * xv.w
                    )
                )
            );
            acc = fmaf(d4, s, acc);
        }
    }
    acc = exl3_warp_reduce_sum_f32(acc);
    if (lane == 0) {
        s_warp[wid] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_warp[w];
        }
        out[row] = tot;
    }
}

__global__ void k_exl3_reconstruct_f16_nk(
    const uint8_t* __restrict__ trellis,
    uint16_t* __restrict__ out_f16_nk,
    const uint16_t* __restrict__ lut_u16,
    int k,
    int n,
    int bits,
    int codebook_id
) {
    __shared__ __align__(16) uint16_t s_mul1_f16[1024];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1 || codebook_id == 6) {
        if (tid < 128) {
            const uint4* src = (const uint4*)(lut_u16 + ((codebook_id == 1) ? 1024 : 0));
            ((uint4*)s_mul1_f16)[tid] = __ldg(src + tid);
        }
    }
    __syncthreads();

    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int total_tiles = k_tiles * n_tiles;
    const int tile_id = ((int)blockIdx.x << 3) + wid;
    if (tile_id >= total_tiles || n_tiles <= 0 || bits <= 0) {
        return;
    }

    const int kt = tile_id / n_tiles;
    const int nt = tile_id - kt * n_tiles;
    const int tile_u32_stride = bits << 3;
    const int half_bits = bits << 1;
    const uint32_t* tile_u32 =
        ((const uint32_t*)trellis) + ((size_t)tile_id * (size_t)tile_u32_stride);

    const int r0 = (lane & 3) * 2;
    const int r1 = r0 + 1;
    const int r2 = r0 + 8;
    const int r3 = r0 + 9;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int k_base = kt << 4;
    const int n_base = nt << 4;

    int tw0, tw1, tw2, tw3, toff0;
    if (codebook_id >= 6) {
        exl3_setup_pair_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    } else {
        exl3_setup_single_4w(bits, lane, tw0, tw1, tw2, tw3, toff0);
    }
    uint32_t rw0, rw1, rw2, rw3;
    exl3_load_tile_4w(tile_u32, bits, lane, tw0, tw1, tw2, tw3, rw0, rw1, rw2, rw3);

    uint16_t h0, h1, h2, h3, h4, h5, h6, h7;
    if (codebook_id >= 6) {
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f16, h0, h1);
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + half_bits), codebook_id, s_mul1_f16, h2, h3);
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * half_bits), codebook_id, s_mul1_f16, h4, h5);
        exl3_decode_pair_f16_bits(exl3_extract_u20_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * half_bits), codebook_id, s_mul1_f16, h6, h7);
    } else {
        h0 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0), codebook_id, s_mul1_f16);
        h1 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + bits), codebook_id, s_mul1_f16);
        h2 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 2 * bits), codebook_id, s_mul1_f16);
        h3 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 3 * bits), codebook_id, s_mul1_f16);
        h4 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 4 * bits), codebook_id, s_mul1_f16);
        h5 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 5 * bits), codebook_id, s_mul1_f16);
        h6 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 6 * bits), codebook_id, s_mul1_f16);
        h7 = exl3_decode_f16_bits(exl3_extract_u16_from_4w(rw0, rw1, rw2, rw3, toff0 + 7 * bits), codebook_id, s_mul1_f16);
    }

    out_f16_nk[(size_t)(n_base + c0) * (size_t)k + (size_t)(k_base + r0)] = h0;
    out_f16_nk[(size_t)(n_base + c0) * (size_t)k + (size_t)(k_base + r1)] = h1;
    out_f16_nk[(size_t)(n_base + c0) * (size_t)k + (size_t)(k_base + r2)] = h2;
    out_f16_nk[(size_t)(n_base + c0) * (size_t)k + (size_t)(k_base + r3)] = h3;
    out_f16_nk[(size_t)(n_base + c1) * (size_t)k + (size_t)(k_base + r0)] = h4;
    out_f16_nk[(size_t)(n_base + c1) * (size_t)k + (size_t)(k_base + r1)] = h5;
    out_f16_nk[(size_t)(n_base + c1) * (size_t)k + (size_t)(k_base + r2)] = h6;
    out_f16_nk[(size_t)(n_base + c1) * (size_t)k + (size_t)(k_base + r3)] = h7;
}

__global__ void k_bf16_gemv_m1(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows) {
        return;
    }
    const uint16_t* w_row = w_bf16 + ((size_t)row * (size_t)cols);
    float acc = 0.0f;
    if ((cols & 7) == 0) {
        const int n_vec = cols >> 3;
        const uint4* wv_ptr = (const uint4*)w_row;
        for (int vi = lane; vi < n_vec; vi += 32) {
            const uint4 w8 = __ldg(wv_ptr + vi);
            const int c = vi << 3;
            const float4 xa = __ldg((const float4*)(x + c));
            const float4 xb = __ldg((const float4*)(x + c + 4));
            acc = fmaf(__uint_as_float((w8.x & 0xFFFFu) << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), xa.y, acc);
            acc = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), xa.w, acc);
            acc = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), xb.y, acc);
            acc = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), xb.w, acc);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float w = __uint_as_float(((uint32_t)__ldg(w_row + c)) << 16);
            acc = fmaf(w, __ldg(x + c), acc);
        }
    }
    acc = exl3_warp_reduce_sum_f32(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

__global__ void k_bf16_gemv_m1_small_n(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    __shared__ float s_warp[8];
    const int row = (int)blockIdx.x;
    if (row >= rows) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* w_row = w_bf16 + ((size_t)row * (size_t)cols);
    float acc = 0.0f;
    if ((cols & 7) == 0) {
        const int n_vec = cols >> 3;
        const uint4* wv_ptr = (const uint4*)w_row;
        for (int vi = tid; vi < n_vec; vi += 256) {
            const uint4 w8 = __ldg(wv_ptr + vi);
            const int c = vi << 3;
            const float4 xa = __ldg((const float4*)(x + c));
            const float4 xb = __ldg((const float4*)(x + c + 4));
            acc = fmaf(__uint_as_float((w8.x & 0xFFFFu) << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), xa.y, acc);
            acc = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), xa.w, acc);
            acc = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), xb.y, acc);
            acc = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), xb.w, acc);
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            float w = __uint_as_float(((uint32_t)__ldg(w_row + c)) << 16);
            acc = fmaf(w, __ldg(x + c), acc);
        }
    }
    acc = exl3_warp_reduce_sum_f32(acc);
    if (lane == 0) {
        s_warp[wid] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_warp[w];
        }
        out[row] = tot;
    }
}

__global__ void k_bf16_gemv_batch(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_batch,
    float* __restrict__ out_batch,
    int m_batch,
    int rows,
    int cols
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows || m_batch <= 0 || m_batch > 8) {
        return;
    }
    const uint16_t* w_row = w_bf16 + ((size_t)row * (size_t)cols);
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        acc[m] = 0.0f;
    }
    if ((cols & 7) == 0) {
        const int n_vec = cols >> 3;
        const uint4* wv_ptr = (const uint4*)w_row;
        for (int vi = lane; vi < n_vec; vi += 32) {
            const uint4 w8 = __ldg(wv_ptr + vi);
            const float f0 = __uint_as_float((w8.x & 0xFFFFu) << 16);
            const float f1 = __uint_as_float(w8.x & 0xFFFF0000u);
            const float f2 = __uint_as_float((w8.y & 0xFFFFu) << 16);
            const float f3 = __uint_as_float(w8.y & 0xFFFF0000u);
            const float f4 = __uint_as_float((w8.z & 0xFFFFu) << 16);
            const float f5 = __uint_as_float(w8.z & 0xFFFF0000u);
            const float f6 = __uint_as_float((w8.w & 0xFFFFu) << 16);
            const float f7 = __uint_as_float(w8.w & 0xFFFF0000u);
            const int c = vi << 3;
            for (int m = 0; m < m_batch; m++) {
                const float* xm = x_batch + ((size_t)m * (size_t)cols) + c;
                const float4 xa = __ldg((const float4*)xm);
                const float4 xb = __ldg((const float4*)(xm + 4));
                float am = acc[m];
                am = fmaf(f0, xa.x, am);
                am = fmaf(f1, xa.y, am);
                am = fmaf(f2, xa.z, am);
                am = fmaf(f3, xa.w, am);
                am = fmaf(f4, xb.x, am);
                am = fmaf(f5, xb.y, am);
                am = fmaf(f6, xb.z, am);
                am = fmaf(f7, xb.w, am);
                acc[m] = am;
            }
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float w = __uint_as_float(((uint32_t)__ldg(w_row + c)) << 16);
            for (int m = 0; m < m_batch; m++) {
                acc[m] = fmaf(w, __ldg(x_batch + (size_t)m * (size_t)cols + (size_t)c), acc[m]);
            }
        }
    }
    for (int m = 0; m < m_batch; m++) {
        float tot = exl3_warp_reduce_sum_f32(acc[m]);
        if (lane == 0) {
            out_batch[(size_t)m * (size_t)rows + (size_t)row] = tot;
        }
    }
}

__global__ void k_f32_gemv_m1(
    const float* __restrict__ w_f32,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows) {
        return;
    }
    const float* w_row = w_f32 + ((size_t)row * (size_t)cols);
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc = fmaf(__ldg(w_row + c), __ldg(x + c), acc);
    }
    acc = exl3_warp_reduce_sum_f32(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

__global__ void k_f16_gemv_m1(
    const uint16_t* __restrict__ w_f16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows) {
        return;
    }
    const uint16_t* w_row = w_f16 + ((size_t)row * (size_t)cols);
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        float w = exl3_f16_bits_to_f32(__ldg(w_row + c));
        acc = fmaf(w, __ldg(x + c), acc);
    }
    acc = exl3_warp_reduce_sum_f32(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

__global__ void k_fp8_e4m3_b128_reconstruct_f16(
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scale_inv,
    uint16_t* __restrict__ out_f16,
    const float* __restrict__ lut_f32,
    int rows,
    int cols
) {
    __shared__ __align__(16) float s_e4m3_f32[256];
    const int tid = (int)threadIdx.x;
    if (tid < 64) {
        const float4* src = (const float4*)(lut_f32 + 2048);
        ((float4*)s_e4m3_f32)[tid] = __ldg(src + tid);
    }
    __syncthreads();

    const size_t total = (size_t)rows * (size_t)cols;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
    if (idx >= total) {
        return;
    }
    const int r = (int)(idx / (size_t)cols);
    const int c = (int)(idx - (size_t)r * (size_t)cols);
    const int scale_cols = (cols + 127) >> 7;
    const float s = __ldg(scale_inv + (size_t)(r >> 7) * (size_t)scale_cols + (size_t)(c >> 7));
    const float w = s_e4m3_f32[__ldg(qweight + idx)] * s;
    out_f16[idx] = exl3_f32_to_f16_bits_rne(w);
}

__global__ void k_int8_g64_reconstruct_f16(
    const int8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales_f16,
    uint16_t* __restrict__ out_f16,
    int rows,
    int cols
) {
    const size_t total = (size_t)rows * (size_t)cols;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int r = (int)(idx / (size_t)cols);
    const int c = (int)(idx - (size_t)r * (size_t)cols);
    const int n_groups = cols >> 6;
    const float s = exl3_f16_bits_to_f32(__ldg(scales_f16 + (size_t)r * (size_t)n_groups + (size_t)(c >> 6)));
    out_f16[idx] = exl3_f32_to_f16_bits_rne((float)__ldg(qweight + idx) * s);
}

__global__ void k_mxfp8_g32_reconstruct_f16(
    const uint8_t* __restrict__ qweight,
    const uint8_t* __restrict__ e8m0,
    uint16_t* __restrict__ out_f16,
    const float* __restrict__ lut_f32,
    int rows,
    int cols
) {
    __shared__ __align__(16) float s_e4m3_f32[256];
    const int tid = (int)threadIdx.x;
    if (tid < 64) {
        const float4* src = (const float4*)(lut_f32 + 2048);
        ((float4*)s_e4m3_f32)[tid] = __ldg(src + tid);
    }
    __syncthreads();

    const size_t total = (size_t)rows * (size_t)cols;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
    if (idx >= total) {
        return;
    }
    const int r = (int)(idx / (size_t)cols);
    const int c = (int)(idx - (size_t)r * (size_t)cols);
    const int n_groups = cols >> 5;
    const float s = exl3_e8m0_to_f32(__ldg(e8m0 + (size_t)r * (size_t)n_groups + (size_t)(c >> 5)));
    const float w = s_e4m3_f32[__ldg(qweight + idx)] * s;
    out_f16[idx] = exl3_f32_to_f16_bits_rne(w);
}

__global__ void k_bf16_to_f16_reconstruct(
    const uint16_t* __restrict__ src_bf16,
    uint16_t* __restrict__ dst_f16,
    int n
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= n) {
        return;
    }
    float v = __uint_as_float(((uint32_t)__ldg(src_bf16 + idx)) << 16);
    dst_f16[idx] = exl3_f32_to_f16_bits_rne(v);
}

__global__ void k_f32_to_f16_convert(
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_f16,
    int n
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= n) {
        return;
    }
    dst_f16[idx] = exl3_f32_to_f16_bits_rne(__ldg(src_f32 + idx));
}

__global__ void k_fp8_e4m3_b128_gemv_batch(
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scale_inv,
    const float* __restrict__ x_batch,
    float* __restrict__ out_batch,
    const float* __restrict__ lut_f32,
    int m_batch,
    int rows,
    int cols
) {
    __shared__ __align__(16) float s_e4m3_f32[256];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < 64) {
        const float4* src = (const float4*)(lut_f32 + 2048);
        ((float4*)s_e4m3_f32)[tid] = __ldg(src + tid);
    }
    __syncthreads();

    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows || m_batch <= 0 || m_batch > 8) {
        return;
    }

    const int scale_cols = (cols + 127) >> 7;
    const int br = row >> 7;
    const float* s_row = scale_inv + ((size_t)br * (size_t)scale_cols);
    const uint8_t* w_row = qweight + ((size_t)row * (size_t)cols);

    float row_acc[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        row_acc[m] = 0.0f;
    }
    for (int bc = 0; bc < scale_cols; bc++) {
        const float s = __ldg(s_row + bc);
        const int c0 = bc << 7;
        const int c1 = (c0 + 128 < cols) ? (c0 + 128) : cols;
        float blk_acc[8];
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            blk_acc[m] = 0.0f;
        }
        for (int c = c0 + lane; c < c1; c += 32) {
            const float w = s_e4m3_f32[__ldg(w_row + c)];
            for (int m = 0; m < m_batch; m++) {
                blk_acc[m] = fmaf(w, __ldg(x_batch + (size_t)m * (size_t)cols + (size_t)c), blk_acc[m]);
            }
        }
        for (int m = 0; m < m_batch; m++) {
            row_acc[m] = fmaf(blk_acc[m], s, row_acc[m]);
        }
    }

    for (int m = 0; m < m_batch; m++) {
        float tot = exl3_warp_reduce_sum_f32(row_acc[m]);
        if (lane == 0) {
            out_batch[(size_t)m * (size_t)rows + (size_t)row] = tot;
        }
    }
}

__global__ void k_int8_g64_gemv_batch(
    const int8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales_f16,
    const float* __restrict__ x_batch,
    float* __restrict__ out_batch,
    int m_batch,
    int rows,
    int cols
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows || m_batch <= 0 || m_batch > 8) {
        return;
    }

    const int n_groups = cols >> 6;
    const int8_t* w_row = qweight + ((size_t)row * (size_t)cols);
    const uint16_t* s_row = scales_f16 + ((size_t)row * (size_t)n_groups);

    float row_acc[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        row_acc[m] = 0.0f;
    }
    for (int g = 0; g < n_groups; g++) {
        const float s = exl3_f16_bits_to_f32(__ldg(s_row + g));
        const int c0 = (g << 6) + lane;
        const int c1 = c0 + 32;
        const float w0 = (float)__ldg(w_row + c0);
        const float w1 = (float)__ldg(w_row + c1);
        for (int m = 0; m < m_batch; m++) {
            const float* xm = x_batch + ((size_t)m * (size_t)cols);
            float g_acc = fmaf(w0, __ldg(xm + c0), w1 * __ldg(xm + c1));
            row_acc[m] = fmaf(g_acc, s, row_acc[m]);
        }
    }

    for (int m = 0; m < m_batch; m++) {
        float tot = exl3_warp_reduce_sum_f32(row_acc[m]);
        if (lane == 0) {
            out_batch[(size_t)m * (size_t)rows + (size_t)row] = tot;
        }
    }
}

__global__ void k_mxfp8_g32_gemv_batch(
    const uint8_t* __restrict__ qweight,
    const uint8_t* __restrict__ e8m0,
    const float* __restrict__ x_batch,
    float* __restrict__ out_batch,
    const float* __restrict__ lut_f32,
    int m_batch,
    int rows,
    int cols
) {
    __shared__ __align__(16) float s_e4m3_f32[256];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < 64) {
        const float4* src = (const float4*)(lut_f32 + 2048);
        ((float4*)s_e4m3_f32)[tid] = __ldg(src + tid);
    }
    __syncthreads();

    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows || m_batch <= 0 || m_batch > 8) {
        return;
    }

    const int n_groups = cols >> 5;
    const uint8_t* w_row = qweight + ((size_t)row * (size_t)cols);
    const uint8_t* s_row = e8m0 + ((size_t)row * (size_t)n_groups);

    float row_acc[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        row_acc[m] = 0.0f;
    }
    for (int g = 0; g < n_groups; g++) {
        const float s = exl3_e8m0_to_f32(__ldg(s_row + g));
        const int c = (g << 5) + lane;
        const float ws = s_e4m3_f32[__ldg(w_row + c)] * s;
        for (int m = 0; m < m_batch; m++) {
            row_acc[m] = fmaf(ws, __ldg(x_batch + (size_t)m * (size_t)cols + (size_t)c), row_acc[m]);
        }
    }

    for (int m = 0; m < m_batch; m++) {
        float tot = exl3_warp_reduce_sum_f32(row_acc[m]);
        if (lane == 0) {
            out_batch[(size_t)m * (size_t)rows + (size_t)row] = tot;
        }
    }
}

__global__ void k_f16_gemv_batch(
    const uint16_t* __restrict__ w_f16,
    const float* __restrict__ x_batch,
    float* __restrict__ out_batch,
    int m_batch,
    int rows,
    int cols
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows || m_batch <= 0 || m_batch > 8) {
        return;
    }
    const uint16_t* w_row = w_f16 + ((size_t)row * (size_t)cols);
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        acc[m] = 0.0f;
    }
    for (int c = lane; c < cols; c += 32) {
        const float w = exl3_f16_bits_to_f32(__ldg(w_row + c));
        for (int m = 0; m < m_batch; m++) {
            acc[m] = fmaf(w, __ldg(x_batch + (size_t)m * (size_t)cols + (size_t)c), acc[m]);
        }
    }
    for (int m = 0; m < m_batch; m++) {
        float tot = exl3_warp_reduce_sum_f32(acc[m]);
        if (lane == 0) {
            out_batch[(size_t)m * (size_t)rows + (size_t)row] = tot;
        }
    }
}

__device__ __forceinline__ void exl3_mul1f16_k6_decode_accum(
    uint32_t va,
    uint32_t vb,
    int tw0,
    int tw1,
    int tw2,
    int tw0_l,
    int tw1_l,
    int tw2_l,
    int is_odd,
    float2 xa,
    float2 xb,
    float& acc0,
    float& acc1
) {
    const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, va, tw0_l);
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, vb, tw0_l);
    const uint32_t rw0 = (tw0 < 32) ? a0 : b0;
    const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, va, tw1_l);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, vb, tw1_l);
    const uint32_t rw1 = (tw1 < 32) ? a1 : b1;
    const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, va, tw2_l);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, vb, tw2_l);
    const uint32_t rw2 = (tw2 < 32) ? a2 : b2;

    uint16_t s0, s1, s2, s3, s4, s5, s6, s7;
    if (is_odd == 0) {
        s0 = (uint16_t)(__funnelshift_l(rw1, rw0, 22) >> 16);
        s1 = (uint16_t)(__funnelshift_l(rw1, rw0, 28) >> 16);
        s2 = (uint16_t)((rw1 >> 14) & 0xFFFFu);
        s3 = (uint16_t)((rw1 >> 8) & 0xFFFFu);
        s4 = (uint16_t)((rw1 >> 2) & 0xFFFFu);
        s5 = (uint16_t)(__funnelshift_l(rw2, rw1, 20) >> 16);
        s6 = (uint16_t)(__funnelshift_l(rw2, rw1, 26) >> 16);
        s7 = (uint16_t)(rw2 >> 16);
    } else {
        s0 = (uint16_t)((rw0 >> 10) & 0xFFFFu);
        s1 = (uint16_t)((rw0 >> 4) & 0xFFFFu);
        s2 = (uint16_t)(__funnelshift_l(rw1, rw0, 18) >> 16);
        s3 = (uint16_t)(__funnelshift_l(rw1, rw0, 24) >> 16);
        s4 = (uint16_t)(__funnelshift_l(rw1, rw0, 30) >> 16);
        s5 = (uint16_t)((rw1 >> 12) & 0xFFFFu);
        s6 = (uint16_t)((rw1 >> 6) & 0xFFFFu);
        s7 = (uint16_t)(rw1 & 0xFFFFu);
    }

    acc0 = fmaf(exl3_decode_mul1f16_exact_f32(s0), xa.x, acc0);
    acc0 = fmaf(exl3_decode_mul1f16_exact_f32(s1), xa.y, acc0);
    acc0 = fmaf(exl3_decode_mul1f16_exact_f32(s2), xb.x, acc0);
    acc0 = fmaf(exl3_decode_mul1f16_exact_f32(s3), xb.y, acc0);
    acc1 = fmaf(exl3_decode_mul1f16_exact_f32(s4), xa.x, acc1);
    acc1 = fmaf(exl3_decode_mul1f16_exact_f32(s5), xa.y, acc1);
    acc1 = fmaf(exl3_decode_mul1f16_exact_f32(s6), xb.x, acc1);
    acc1 = fmaf(exl3_decode_mul1f16_exact_f32(s7), xb.y, acc1);
}

__global__ void k_exl3_mul1f16_k6_gemv_m1(
    const uint8_t* __restrict__ trellis,
    const float* __restrict__ x_rot,
    float* __restrict__ out_z,
    int k,
    int n
) {
    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int nt = (int)blockIdx.x;
    if (nt >= n_tiles || k_tiles <= 0) {
        return;
    }

    __shared__ float s_reduce[8][16];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 1;
    const int is_odd = lane & 1;
    const int tw0 = is_odd ? (3 * q + 1) : ((q == 0) ? 47 : (3 * q - 1));
    const int tw1 = is_odd ? (3 * q + 2) : (3 * q);
    const int tw2 = is_odd ? 0 : (3 * q + 1);
    const int tw0_l = tw0 & 31;
    const int tw1_l = tw1 & 31;
    const int tw2_l = tw2 & 31;
    const int r0 = (lane & 3) * 2;
    const int r2 = r0 + 8;

    const uint32_t* trellis_u32 = (const uint32_t*)trellis;
    const size_t tile_step_u32 = (size_t)n_tiles * 384u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (wid < k_tiles) {
        const uint32_t* tile_ptr =
            trellis_u32 + ((size_t)(wid * n_tiles + nt) * 48u);
        uint32_t va_cur = __ldg(tile_ptr + lane);
        uint32_t vb_cur = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
        float2 xa_cur = __ldg((const float2*)(x_rot + (wid << 4) + r0));
        float2 xb_cur = __ldg((const float2*)(x_rot + (wid << 4) + r2));

        #pragma unroll 1
        for (int kt = wid; kt < k_tiles; kt += 8) {
            const int kt_nxt = kt + 8;
            uint32_t va_nxt = 0u;
            uint32_t vb_nxt = 0u;
            float2 xa_nxt = make_float2(0.0f, 0.0f);
            float2 xb_nxt = make_float2(0.0f, 0.0f);
            if (kt_nxt < k_tiles) {
                tile_ptr += tile_step_u32;
                va_nxt = __ldg(tile_ptr + lane);
                vb_nxt = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
                xa_nxt = __ldg((const float2*)(x_rot + (kt_nxt << 4) + r0));
                xb_nxt = __ldg((const float2*)(x_rot + (kt_nxt << 4) + r2));
            }
            exl3_mul1f16_k6_decode_accum(
                va_cur, vb_cur, tw0, tw1, tw2, tw0_l, tw1_l, tw2_l, is_odd,
                xa_cur, xb_cur, acc0, acc1
            );
            va_cur = va_nxt;
            vb_cur = vb_nxt;
            xa_cur = xa_nxt;
            xb_cur = xb_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    if ((lane & 3) == 0) {
        s_reduce[wid][c0] = acc0;
        s_reduce[wid][c1] = acc1;
    }
    __syncthreads();

    if (tid < 16) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            tot += s_reduce[w][tid];
        }
        out_z[(nt << 4) + tid] = tot;
    }
}

__global__ void k_exl3_mul1f16_k6_gemv_m1_splitk(
    const uint8_t* __restrict__ trellis,
    const float* __restrict__ x_rot,
    float* __restrict__ out_z,
    int k,
    int n
) {
    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int nt = (int)blockIdx.x;
    if (nt >= n_tiles || k_tiles <= 0) {
        return;
    }

    __shared__ float s_reduce[16][16];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 1;
    const int is_odd = lane & 1;
    const int tw0 = is_odd ? (3 * q + 1) : ((q == 0) ? 47 : (3 * q - 1));
    const int tw1 = is_odd ? (3 * q + 2) : (3 * q);
    const int tw2 = is_odd ? 0 : (3 * q + 1);
    const int tw0_l = tw0 & 31;
    const int tw1_l = tw1 & 31;
    const int tw2_l = tw2 & 31;
    const int r0 = (lane & 3) * 2;
    const int r2 = r0 + 8;

    const uint32_t* trellis_u32 = (const uint32_t*)trellis;
    const size_t tile_step_u32 = (size_t)n_tiles * 768u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (wid < k_tiles) {
        const uint32_t* tile_ptr =
            trellis_u32 + ((size_t)(wid * n_tiles + nt) * 48u);
        uint32_t va_cur = __ldg(tile_ptr + lane);
        uint32_t vb_cur = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
        float2 xa_cur = __ldg((const float2*)(x_rot + (wid << 4) + r0));
        float2 xb_cur = __ldg((const float2*)(x_rot + (wid << 4) + r2));

        #pragma unroll 1
        for (int kt = wid; kt < k_tiles; kt += 16) {
            const int kt_nxt = kt + 16;
            uint32_t va_nxt = 0u;
            uint32_t vb_nxt = 0u;
            float2 xa_nxt = make_float2(0.0f, 0.0f);
            float2 xb_nxt = make_float2(0.0f, 0.0f);
            if (kt_nxt < k_tiles) {
                tile_ptr += tile_step_u32;
                va_nxt = __ldg(tile_ptr + lane);
                vb_nxt = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
                xa_nxt = __ldg((const float2*)(x_rot + (kt_nxt << 4) + r0));
                xb_nxt = __ldg((const float2*)(x_rot + (kt_nxt << 4) + r2));
            }
            exl3_mul1f16_k6_decode_accum(
                va_cur, vb_cur, tw0, tw1, tw2, tw0_l, tw1_l, tw2_l, is_odd,
                xa_cur, xb_cur, acc0, acc1
            );
            va_cur = va_nxt;
            vb_cur = vb_nxt;
            xa_cur = xa_nxt;
            xb_cur = xb_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    if ((lane & 3) == 0) {
        s_reduce[wid][c0] = acc0;
        s_reduce[wid][c1] = acc1;
    }
    __syncthreads();

    if (tid < 16) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; w++) {
            tot += s_reduce[w][tid];
        }
        out_z[(nt << 4) + tid] = tot;
    }
}

__global__ void k_exl3_mul1f16_k6_gemv_batch(
    const uint8_t* __restrict__ trellis,
    const float* __restrict__ x_rot_batch,
    float* __restrict__ out_z_batch,
    int m_batch,
    int k,
    int n
) {
    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int nt = (int)blockIdx.x;
    if (nt >= n_tiles || k_tiles <= 0 || m_batch <= 0 || m_batch > 8) {
        return;
    }

    __shared__ float s_reduce[8][8][16];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 1;
    const int is_odd = lane & 1;
    const int tw0 = is_odd ? (3 * q + 1) : ((q == 0) ? 47 : (3 * q - 1));
    const int tw1 = is_odd ? (3 * q + 2) : (3 * q);
    const int tw2 = is_odd ? 0 : (3 * q + 1);
    const int tw0_l = tw0 & 31;
    const int tw1_l = tw1 & 31;
    const int tw2_l = tw2 & 31;
    const int r0 = (lane & 3) * 2;
    const int r2 = r0 + 8;

    const uint32_t* trellis_u32 = (const uint32_t*)trellis;
    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int kt = wid; kt < k_tiles; kt += 8) {
        const uint32_t* tile_u32 =
            trellis_u32 + ((size_t)(kt * n_tiles + nt) * 48u);
        const uint32_t va = __ldg(tile_u32 + lane);
        const uint32_t vb = (lane < 16) ? __ldg(tile_u32 + 32 + lane) : 0u;
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, va, tw0_l);
        const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, vb, tw0_l);
        const uint32_t rw0 = (tw0 < 32) ? a0 : b0;
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, va, tw1_l);
        const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, vb, tw1_l);
        const uint32_t rw1 = (tw1 < 32) ? a1 : b1;
        const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, va, tw2_l);
        const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, vb, tw2_l);
        const uint32_t rw2 = (tw2 < 32) ? a2 : b2;

        uint16_t s0, s1, s2, s3, s4, s5, s6, s7;
        if (is_odd == 0) {
            s0 = (uint16_t)(__funnelshift_l(rw1, rw0, 22) >> 16);
            s1 = (uint16_t)(__funnelshift_l(rw1, rw0, 28) >> 16);
            s2 = (uint16_t)((rw1 >> 14) & 0xFFFFu);
            s3 = (uint16_t)((rw1 >> 8) & 0xFFFFu);
            s4 = (uint16_t)((rw1 >> 2) & 0xFFFFu);
            s5 = (uint16_t)(__funnelshift_l(rw2, rw1, 20) >> 16);
            s6 = (uint16_t)(__funnelshift_l(rw2, rw1, 26) >> 16);
            s7 = (uint16_t)(rw2 >> 16);
        } else {
            s0 = (uint16_t)((rw0 >> 10) & 0xFFFFu);
            s1 = (uint16_t)((rw0 >> 4) & 0xFFFFu);
            s2 = (uint16_t)(__funnelshift_l(rw1, rw0, 18) >> 16);
            s3 = (uint16_t)(__funnelshift_l(rw1, rw0, 24) >> 16);
            s4 = (uint16_t)(__funnelshift_l(rw1, rw0, 30) >> 16);
            s5 = (uint16_t)((rw1 >> 12) & 0xFFFFu);
            s6 = (uint16_t)((rw1 >> 6) & 0xFFFFu);
            s7 = (uint16_t)(rw1 & 0xFFFFu);
        }

        const float w0 = exl3_decode_mul1f16_exact_f32(s0);
        const float w1 = exl3_decode_mul1f16_exact_f32(s1);
        const float w2 = exl3_decode_mul1f16_exact_f32(s2);
        const float w3 = exl3_decode_mul1f16_exact_f32(s3);
        const float w4 = exl3_decode_mul1f16_exact_f32(s4);
        const float w5 = exl3_decode_mul1f16_exact_f32(s5);
        const float w6 = exl3_decode_mul1f16_exact_f32(s6);
        const float w7 = exl3_decode_mul1f16_exact_f32(s7);

        const int k_off = kt << 4;
        for (int m = 0; m < m_batch; m++) {
            const float* xm = x_rot_batch + ((size_t)m * (size_t)k) + k_off;
            const float2 xa = __ldg((const float2*)(xm + r0));
            const float2 xb = __ldg((const float2*)(xm + r2));
            acc0[m] = fmaf(w0, xa.x, acc0[m]);
            acc0[m] = fmaf(w1, xa.y, acc0[m]);
            acc0[m] = fmaf(w2, xb.x, acc0[m]);
            acc0[m] = fmaf(w3, xb.y, acc0[m]);
            acc1[m] = fmaf(w4, xa.x, acc1[m]);
            acc1[m] = fmaf(w5, xa.y, acc1[m]);
            acc1[m] = fmaf(w6, xb.x, acc1[m]);
            acc1[m] = fmaf(w7, xb.y, acc1[m]);
        }
    }

    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    for (int m = 0; m < m_batch; m++) {
        float v0 = acc0[m];
        float v1 = acc1[m];
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
        if ((lane & 3) == 0) {
            s_reduce[m][wid][c0] = v0;
            s_reduce[m][wid][c1] = v1;
        }
    }
    __syncthreads();

    if (tid < m_batch * 16) {
        const int m = tid >> 4;
        const int col = tid & 15;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            tot += s_reduce[m][w][col];
        }
        out_z_batch[(size_t)m * (size_t)n + (size_t)((nt << 4) + col)] = tot;
    }
}

__global__ void k_fwht128_add_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale_post,
    float* __restrict__ out_accum,
    int total_elems,
    int vec_dim
) {
    const int n_blocks = total_elems >> 7;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = ((int)blockIdx.x << 3) + wid;
    if (blk >= n_blocks) {
        return;
    }

    const int base = blk << 7;
    const int i0 = base + lane;
    const int i1 = i0 + 32;
    const int i2 = i0 + 64;
    const int i3 = i0 + 96;

    const int vec_blocks = (vec_dim >= 128) ? (vec_dim >> 7) : n_blocks;
    const int s_blk = (blk < vec_blocks) ? blk : (blk - (blk / vec_blocks) * vec_blocks);
    const int s_base = s_blk << 7;
    const int s0 = s_base + lane;
    const int s1 = s0 + 32;
    const int s2 = s0 + 64;
    const int s3 = s0 + 96;

    float v0 = x[i0];
    float v1 = x[i1];
    float v2 = x[i2];
    float v3 = x[i3];

    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool is_lo = (lane & s) == 0;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, s);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, s);
        v0 = is_lo ? (v0 + p0) : (p0 - v0);
        v1 = is_lo ? (v1 + p1) : (p1 - v1);
        v2 = is_lo ? (v2 + p2) : (p2 - v2);
        v3 = is_lo ? (v3 + p3) : (p3 - v3);
    }

    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;

    const float inv_sqrt_128 = 0.0883883476f;
    float r0 = (a0 + a2) * inv_sqrt_128;
    float r1 = (a1 + a3) * inv_sqrt_128;
    float r2 = (a0 - a2) * inv_sqrt_128;
    float r3 = (a1 - a3) * inv_sqrt_128;

    if (scale_post != nullptr) {
        r0 *= __ldg(scale_post + s0);
        r1 *= __ldg(scale_post + s1);
        r2 *= __ldg(scale_post + s2);
        r3 *= __ldg(scale_post + s3);
    }

    out_accum[i0] += r0;
    out_accum[i1] += r1;
    out_accum[i2] += r2;
    out_accum[i3] += r3;
}

__global__ void k_exl3_mul1f16_k6_reconstruct_f16_nk(
    const uint8_t* __restrict__ trellis,
    uint16_t* __restrict__ out_f16_nk,
    int k,
    int n
) {
    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int total_tiles = k_tiles * n_tiles;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int tile_id = ((int)blockIdx.x << 3) + wid;
    if (tile_id >= total_tiles || n_tiles <= 0) {
        return;
    }

    const int kt = tile_id / n_tiles;
    const int nt = tile_id - kt * n_tiles;
    const uint32_t* tile_u32 = ((const uint32_t*)trellis) + ((size_t)tile_id * 48u);

    const int q = lane >> 1;
    const int is_odd = lane & 1;
    const int tw0 = is_odd ? (3 * q + 1) : ((q == 0) ? 47 : (3 * q - 1));
    const int tw1 = is_odd ? (3 * q + 2) : (3 * q);
    const int tw2 = is_odd ? 0 : (3 * q + 1);
    const uint32_t va = __ldg(tile_u32 + lane);
    const uint32_t vb = (lane < 16) ? __ldg(tile_u32 + 32 + lane) : 0u;
    const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, va, tw0 & 31);
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, vb, tw0 & 31);
    const uint32_t rw0 = (tw0 < 32) ? a0 : b0;
    const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, va, tw1 & 31);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, vb, tw1 & 31);
    const uint32_t rw1 = (tw1 < 32) ? a1 : b1;
    const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, va, tw2 & 31);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, vb, tw2 & 31);
    const uint32_t rw2 = (tw2 < 32) ? a2 : b2;

    uint16_t s0, s1, s2, s3, s4, s5, s6, s7;
    if (is_odd == 0) {
        s0 = (uint16_t)(__funnelshift_l(rw1, rw0, 22) >> 16);
        s1 = (uint16_t)(__funnelshift_l(rw1, rw0, 28) >> 16);
        s2 = (uint16_t)((rw1 >> 14) & 0xFFFFu);
        s3 = (uint16_t)((rw1 >> 8) & 0xFFFFu);
        s4 = (uint16_t)((rw1 >> 2) & 0xFFFFu);
        s5 = (uint16_t)(__funnelshift_l(rw2, rw1, 20) >> 16);
        s6 = (uint16_t)(__funnelshift_l(rw2, rw1, 26) >> 16);
        s7 = (uint16_t)(rw2 >> 16);
    } else {
        s0 = (uint16_t)((rw0 >> 10) & 0xFFFFu);
        s1 = (uint16_t)((rw0 >> 4) & 0xFFFFu);
        s2 = (uint16_t)(__funnelshift_l(rw1, rw0, 18) >> 16);
        s3 = (uint16_t)(__funnelshift_l(rw1, rw0, 24) >> 16);
        s4 = (uint16_t)(__funnelshift_l(rw1, rw0, 30) >> 16);
        s5 = (uint16_t)((rw1 >> 12) & 0xFFFFu);
        s6 = (uint16_t)((rw1 >> 6) & 0xFFFFu);
        s7 = (uint16_t)(rw1 & 0xFFFFu);
    }

    const uint32_t h0 = (uint32_t)exl3_f32_to_f16_bits_rne(exl3_decode_mul1f16_exact_f32(s0));
    const uint32_t h1 = (uint32_t)exl3_f32_to_f16_bits_rne(exl3_decode_mul1f16_exact_f32(s1));
    const uint32_t h2 = (uint32_t)exl3_f32_to_f16_bits_rne(exl3_decode_mul1f16_exact_f32(s2));
    const uint32_t h3 = (uint32_t)exl3_f32_to_f16_bits_rne(exl3_decode_mul1f16_exact_f32(s3));
    const uint32_t h4 = (uint32_t)exl3_f32_to_f16_bits_rne(exl3_decode_mul1f16_exact_f32(s4));
    const uint32_t h5 = (uint32_t)exl3_f32_to_f16_bits_rne(exl3_decode_mul1f16_exact_f32(s5));
    const uint32_t h6 = (uint32_t)exl3_f32_to_f16_bits_rne(exl3_decode_mul1f16_exact_f32(s6));
    const uint32_t h7 = (uint32_t)exl3_f32_to_f16_bits_rne(exl3_decode_mul1f16_exact_f32(s7));

    const int r0 = (lane & 3) * 2;
    const int r2 = r0 + 8;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int k_base = kt << 4;
    const int n_base = nt << 4;
    uint32_t* out_u32 = (uint32_t*)out_f16_nk;
    const size_t k_half = (size_t)(k >> 1);
    const size_t row0 = (size_t)(n_base + c0) * k_half;
    const size_t row1 = (size_t)(n_base + c1) * k_half;
    out_u32[row0 + (size_t)((k_base + r0) >> 1)] = h0 | (h1 << 16);
    out_u32[row0 + (size_t)((k_base + r2) >> 1)] = h2 | (h3 << 16);
    out_u32[row1 + (size_t)((k_base + r0) >> 1)] = h4 | (h5 << 16);
    out_u32[row1 + (size_t)((k_base + r2) >> 1)] = h6 | (h7 << 16);
}

}
