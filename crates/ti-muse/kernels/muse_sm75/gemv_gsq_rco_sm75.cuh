__constant__ int8_t c_muse_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int muse_apply_sign4_i8(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 255u;
    return (int)((g ^ mask) + ones);
}

__device__ __forceinline__ uint32_t muse_parity_sign8(uint32_t s7) {
    const uint32_t p = (0x34cb0u >> ((s7 ^ (s7 >> 4)) & 15u)) & 8u;
    return s7 | (p << 4);
}

__device__ __forceinline__ int muse_pack_iq4nl_u32(uint32_t u) {
    const uint32_t s = (u & 7u)
        | ((u >> 4) & 0x0070u)
        | ((u >> 8) & 0x0700u)
        | ((u >> 12) & 0x7000u);
    const uint32_t lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, s);
    const uint32_t hi = __byte_perm(0x26190d01u, 0x71594535u, s);
    const uint32_t m = ((u & 0x08080808u) >> 3) * 0xffu;
    return (int)((lo & ~m) | (hi & m));
}

__device__ __forceinline__ uint32_t muse_load_u32_d2(
    const uint8_t* blk,
    int n_words,
    int lane,
    uint16_t& dh_out
) {
    uint32_t v = 0u;
    if (((uintptr_t)blk & 2u) == 0u) {
        if (lane < n_words) {
            v = __ldg(reinterpret_cast<const uint32_t*>(blk) + lane);
        } else if (lane == n_words) {
            v = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(blk + n_words * 4));
        }
        dh_out = (uint16_t)(__shfl_sync(0xffffffffu, v, 0) & 0xffffu);
        const uint32_t v_next = __shfl_down_sync(0xffffffffu, v, 1);
        v = __funnelshift_r(v, v_next, 16);
    } else {
        if (lane < n_words) {
            v = __ldg(reinterpret_cast<const uint32_t*>(blk + 2) + lane);
        } else if (lane == n_words) {
            v = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(blk));
        }
        dh_out = (uint16_t)(__shfl_sync(0xffffffffu, v, n_words) & 0xffffu);
    }
    return v;
}

__device__ __forceinline__ uint32_t muse_load_u32_dend(
    const uint8_t* blk,
    int n_words,
    int lane,
    uint16_t& dh_out
) {
    uint32_t v = 0u;
    if (((uintptr_t)blk & 2u) == 0u) {
        if (lane < n_words) {
            v = __ldg(reinterpret_cast<const uint32_t*>(blk) + lane);
        } else if (lane == n_words) {
            v = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(blk + n_words * 4));
        }
        dh_out = (uint16_t)(__shfl_sync(0xffffffffu, v, n_words) & 0xffffu);
    } else {
        uint32_t raw = 0u;
        if (lane == 0) {
            raw = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(blk)) << 16;
        } else if (lane <= n_words) {
            raw = __ldg(reinterpret_cast<const uint32_t*>(blk + 2) + (lane - 1));
        }
        const uint32_t raw_next = __shfl_down_sync(0xffffffffu, raw, 1);
        v = __funnelshift_r(raw, raw_next, 16);
        dh_out = (uint16_t)(__shfl_sync(0xffffffffu, raw, n_words) >> 16);
    }
    return v;
}

__device__ __forceinline__ int muse_q3k_unpack4_aos(
    uint32_t q_raw,
    uint32_t h_raw,
    int shift,
    int ib32
) {
    const uint32_t q4 = (q_raw >> shift) & 0x03030303u;
    const uint32_t m_inv = (~(h_raw >> ib32)) & 0x01010101u;
    return (int)(q4 | (m_inv * 0xfcu));
}

__device__ __forceinline__ int muse_q3k_aos_scale(
    const uint8_t* __restrict__ blk,
    int ib32,
    int l
) {
    const int half_l = l >> 1;
    const int lo_off = 96 + ((ib32 & 3) << 1) + half_l;
    const int hi_off = 104 + ((ib32 & 1) << 1) + half_l;
    const uint32_t lo = ((uint32_t)__ldg(blk + lo_off) >> (ib32 & 4)) & 0x0fu;
    const uint32_t hi = ((uint32_t)__ldg(blk + hi_off) >> ((ib32 >> 1) << 1)) & 0x03u;
    return (int)(lo | (hi << 4)) - 32;
}

__device__ __forceinline__ int muse_unpack4_q2_0(uint8_t qb) {
    const uint32_t u0 = (qb & 3u);
    const uint32_t u1 = ((qb >> 2) & 3u);
    const uint32_t u2 = ((qb >> 4) & 3u);
    const uint32_t u3 = ((qb >> 6) & 3u);
    return (int)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
}

__device__ __forceinline__ void muse_store_dequant8_f16_s8(
    __half* dst,
    uint2 gv,
    uint32_t s8,
    float db
) {
    const uint32_t w0 = (uint32_t)muse_apply_sign4_i8(gv.x, s8 & 0x0fu);
    const uint32_t w1 = (uint32_t)muse_apply_sign4_i8(gv.y, (s8 >> 4) & 0x0fu);
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(
        muse_clamp_f16_range(db * (float)(int8_t)(w0 & 0xffu)),
        muse_clamp_f16_range(db * (float)(int8_t)((w0 >> 8) & 0xffu))
    );
    p[1] = __floats2half2_rn(
        muse_clamp_f16_range(db * (float)(int8_t)((w0 >> 16) & 0xffu)),
        muse_clamp_f16_range(db * (float)(int8_t)((w0 >> 24) & 0xffu))
    );
    p[2] = __floats2half2_rn(
        muse_clamp_f16_range(db * (float)(int8_t)(w1 & 0xffu)),
        muse_clamp_f16_range(db * (float)(int8_t)((w1 >> 8) & 0xffu))
    );
    p[3] = __floats2half2_rn(
        muse_clamp_f16_range(db * (float)(int8_t)((w1 >> 16) & 0xffu)),
        muse_clamp_f16_range(db * (float)(int8_t)((w1 >> 24) & 0xffu))
    );
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void muse_store_dequant8_f16_s7(
    __half* dst,
    uint2 gv,
    uint32_t s7,
    float db
) {
    muse_store_dequant8_f16_s8(dst, gv, muse_parity_sign8(s7), db);
}

extern "C" {

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq3_s_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3s_grid,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    if (n >= N || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 110u;
    const muse_block_q8_1* yb = reinterpret_cast<const muse_block_q8_1*>(X_q8) + ib;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 27, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t qpair = __shfl_sync(0xffffffffu, v, lane >> 1);
        const uint32_t q01 = (lane & 1) ? (qpair >> 16) : (qpair & 0xffffu);
        const uint32_t qh = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
        const uint32_t sg = (__shfl_sync(0xffffffffu, v, 18 + ib) >> (l * 8)) & 0xffu;
        const uint32_t sc = (__shfl_sync(0xffffffffu, v, 26) >> (ib * 4)) & 0x0fu;
        const uint32_t i0 = (q01 & 0xffu) | (((qh >> (2 * l)) & 1u) << 8);
        const uint32_t i1 = (q01 >> 8) | (((qh >> (2 * l + 1)) & 1u) << 8);
        const int w_lo = muse_apply_sign4_i8(__ldg(iq3s_grid + i0), sg & 0x0fu);
        const int w_hi = muse_apply_sign4_i8(__ldg(iq3s_grid + i1), (sg >> 4) & 0x0fu);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        const float dl = dw * (float)(2u * sc + 1u);
        acc = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc);
        blk += 110u;
        yb += 8;
    }
    const float res = muse_warp_reduce_sum(acc);
    if (lane == 0) {
        Y[n] = res;
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq3_xxs_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3xxs_grid,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    if (n >= N || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 98u;
    const muse_block_q8_1* yb = reinterpret_cast<const muse_block_q8_1*>(X_q8) + ib;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 24, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t qpair = __shfl_sync(0xffffffffu, v, lane >> 1);
        const uint32_t g01 = (lane & 1) ? (qpair >> 16) : (qpair & 0xffffu);
        const uint32_t aux = __shfl_sync(0xffffffffu, v, 16 + ib);
        const uint32_t sg = muse_parity_sign8((aux >> (7 * l)) & 127u);
        const float dl = dw * (float)(2u * (aux >> 28) + 1u);
        const int w_lo = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 & 0xffu)), sg & 0x0fu);
        const int w_hi = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 >> 8)), (sg >> 4) & 0x0fu);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        acc = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc);
        blk += 98u;
        yb += 8;
    }
    const float res = muse_warp_reduce_sum(acc) * 0.25f;
    if (lane == 0) {
        Y[n] = res;
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_q3_k_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    if (n >= N || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = (ib32 & 3) << 1;
    const int q_idx = 8 + ((ib32 >> 2) << 3) + l * 2;
    const int h_idx = l * 2;
    const int half_l = l >> 1;
    const int lo_byte = ((ib32 & 3) << 1) + half_l;
    const int hi_byte = ((ib32 & 1) << 1) + half_l;
    const int nb = K >> 8;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 110u;
    const muse_block_q8_1* yb = reinterpret_cast<const muse_block_q8_1*>(X_q8) + ib32;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_dend(blk, 27, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t h0 = __shfl_sync(0xffffffffu, v, h_idx);
        const uint32_t h1 = __shfl_sync(0xffffffffu, v, h_idx + 1);
        const uint32_t q0 = __shfl_sync(0xffffffffu, v, q_idx);
        const uint32_t q1 = __shfl_sync(0xffffffffu, v, q_idx + 1);
        const uint32_t lo = (((__shfl_sync(0xffffffffu, v, 24 + (lo_byte >> 2)) >> ((lo_byte & 3) * 8)) & 0xffu) >> (ib32 & 4)) & 0x0fu;
        const uint32_t hi = (((__shfl_sync(0xffffffffu, v, 26) >> (hi_byte * 8)) & 0xffu) >> ((ib32 >> 1) << 1)) & 0x03u;
        const float dw_sc = dw * (float)((int)(lo | (hi << 4)) - 32);
        const int w_lo = muse_q3k_unpack4_aos(q0, h0, shift, ib32);
        const int w_hi = muse_q3k_unpack4_aos(q1, h1, shift, ib32);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        acc = fmaf(dw_sc * __ldg(&yb->ds.x), (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc);
        blk += 110u;
        yb += 8;
    }
    const float res = muse_warp_reduce_sum(acc);
    if (lane == 0) {
        Y[n] = res;
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq4_xs_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    if (n >= N || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int nb = K >> 8;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 136u;
    const muse_block_q8_1* yb = reinterpret_cast<const muse_block_q8_1*>(X_q8) + ib;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint2 hdr = make_uint2(0u, 0u);
        if (lane == 0) {
            hdr = __ldg(reinterpret_cast<const uint2*>(blk));
        }
        const uint32_t h0 = __shfl_sync(0xffffffffu, hdr.x, 0);
        const uint32_t h1 = __shfl_sync(0xffffffffu, hdr.y, 0);
        const uint16_t dh = (uint16_t)(h0 & 0xffffu);
        const uint32_t sh = h0 >> 16;
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const int ls = (int)(((h1 >> (ib * 4)) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk + 8) + lane);
        const int w_lo = muse_pack_iq4nl_u32(qw & 0x0f0f0f0fu);
        const int w_hi = muse_pack_iq4nl_u32((qw >> 4) & 0x0f0f0f0fu);
        const int* q8 = reinterpret_cast<const int*>(yb->qs);
        const int dp = __dp4a(w_lo, __ldg(q8 + sub), __dp4a(w_hi, __ldg(q8 + 4 + sub), 0));
        acc = fmaf(dw * (float)ls * __ldg(&yb->ds.x), (float)dp, acc);
        blk += 136u;
        yb += 8;
    }
    const float res = muse_warp_reduce_sum(acc);
    if (lane == 0) {
        Y[n] = res;
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_q2_k_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    if (n >= N || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_128 = ib >> 2;
    const int shift = (ib & 3) * 2;
    const int is = ib * 2 + (sub >> 1);
    const int q_idx = 4 + half_128 * 8 + sub * 2;
    const int nb = K >> 8;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 84u;
    const muse_block_q8_1* yb = reinterpret_cast<const muse_block_q8_1*>(X_q8) + ib;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint32_t v = (lane < 21) ? __ldg(reinterpret_cast<const uint32_t*>(blk) + lane) : 0u;
        const uint32_t dm = __shfl_sync(0xffffffffu, v, 20);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
        const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, is >> 2) >> ((is & 3) * 8)) & 0xffu;
        const float dl = dd.x * (float)(sc_b & 0x0fu);
        const float ml = dd.y * (float)(sc_b >> 4);
        const uint32_t q_raw0 = __shfl_sync(0xffffffffu, v, q_idx);
        const uint32_t q_raw1 = __shfl_sync(0xffffffffu, v, q_idx + 1);
        const int w_lo = (int)((q_raw0 >> shift) & 0x03030303u);
        const int w_hi = (int)((q_raw1 >> shift) & 0x03030303u);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
        const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
        acc = fmaf(__ldg(&yb->ds.x), fmaf(dl, (float)dp, -ml * (float)sq), acc);
        blk += 84u;
        yb += 8;
    }
    const float res = muse_warp_reduce_sum(acc);
    if (lane == 0) {
        Y[n] = res;
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq2_s_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2s_grid,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    if (n >= N || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 82u;
    const muse_block_q8_1* yb = reinterpret_cast<const muse_block_q8_1*>(X_q8) + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq2s_grid);
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 20, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t ql = (__shfl_sync(0xffffffffu, v, ib) >> (l * 8)) & 0xffu;
        const uint32_t sg = (__shfl_sync(0xffffffffu, v, 8 + ib) >> (l * 8)) & 0xffu;
        const uint32_t qh = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
        const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, 18 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
        const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        const uint2 gv = __ldg(grid2 + idx);
        const int w_lo = muse_apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = muse_apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        acc = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc);
        blk += 82u;
        yb += 8;
    }
    const float res = muse_warp_reduce_sum(acc) * 0.125f;
    if (lane == 0) {
        Y[n] = res;
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq3_s_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3s_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    const int m0 = (int)blockIdx.y * 8;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const bool has1 = (n0 + 1 < N);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t rb = (size_t)nb * 110u;
    const uint8_t* blk0 = W + (size_t)n0 * rb;
    const uint8_t* blk1 = has1 ? (blk0 + rb) : blk0;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    float a0[8];
    float a1[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        int w0_lo, w0_hi, w1_lo = 0, w1_hi = 0;
        float dl0, dl1 = 0.0f;
        {
            uint16_t dh;
            const uint32_t v = muse_load_u32_d2(blk0, 27, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t qp = __shfl_sync(0xffffffffu, v, lane >> 1);
            const uint32_t q01 = (lane & 1) ? (qp >> 16) : (qp & 0xffffu);
            const uint32_t qh = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
            const uint32_t sg = (__shfl_sync(0xffffffffu, v, 18 + ib) >> (l * 8)) & 0xffu;
            const uint32_t sc = (__shfl_sync(0xffffffffu, v, 26) >> (ib * 4)) & 0x0fu;
            dl0 = dw * (float)(2u * sc + 1u);
            w0_lo = muse_apply_sign4_i8(__ldg(iq3s_grid + ((q01 & 0xffu) | (((qh >> (2 * l)) & 1u) << 8))), sg & 0x0fu);
            w0_hi = muse_apply_sign4_i8(__ldg(iq3s_grid + ((q01 >> 8) | (((qh >> (2 * l + 1)) & 1u) << 8))), (sg >> 4) & 0x0fu);
        }
        if (has1) {
            uint16_t dh;
            const uint32_t v = muse_load_u32_d2(blk1, 27, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t qp = __shfl_sync(0xffffffffu, v, lane >> 1);
            const uint32_t q01 = (lane & 1) ? (qp >> 16) : (qp & 0xffffu);
            const uint32_t qh = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
            const uint32_t sg = (__shfl_sync(0xffffffffu, v, 18 + ib) >> (l * 8)) & 0xffu;
            const uint32_t sc = (__shfl_sync(0xffffffffu, v, 26) >> (ib * 4)) & 0x0fu;
            dl1 = dw * (float)(2u * sc + 1u);
            w1_lo = muse_apply_sign4_i8(__ldg(iq3s_grid + ((q01 & 0xffu) | (((qh >> (2 * l)) & 1u) << 8))), sg & 0x0fu);
            w1_hi = muse_apply_sign4_i8(__ldg(iq3s_grid + ((q01 >> 8) | (((qh >> (2 * l + 1)) & 1u) << 8))), (sg >> 4) & 0x0fu);
        }
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                a0[m] = fmaf(dl0 * dx, (float)__dp4a(w0_lo, q8.x, __dp4a(w0_hi, q8.y, 0)), a0[m]);
                if (has1) {
                    a1[m] = fmaf(dl1 * dx, (float)__dp4a(w1_lo, q8.x, __dp4a(w1_hi, q8.y, 0)), a1[m]);
                }
            }
            ym += nb32;
        }
        blk0 += 110u;
        blk1 += 110u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float r0 = muse_warp_reduce_sum(a0[m]);
            const float r1 = muse_warp_reduce_sum(a1[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n0] = r0;
                if (has1) {
                    Y[(size_t)(m0 + m) * (size_t)N + n0 + 1] = r1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq3_s_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3s_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 16;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 110u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 27, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t qp = __shfl_sync(0xffffffffu, v, lane >> 1);
        const uint32_t q01 = (lane & 1) ? (qp >> 16) : (qp & 0xffffu);
        const uint32_t qh = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
        const uint32_t sg = (__shfl_sync(0xffffffffu, v, 18 + ib) >> (l * 8)) & 0xffu;
        const uint32_t sc = (__shfl_sync(0xffffffffu, v, 26) >> (ib * 4)) & 0x0fu;
        const float dl = dw * (float)(2u * sc + 1u);
        const int w_lo = muse_apply_sign4_i8(__ldg(iq3s_grid + ((q01 & 0xffu) | (((qh >> (2 * l)) & 1u) << 8))), sg & 0x0fu);
        const int w_hi = muse_apply_sign4_i8(__ldg(iq3s_grid + ((q01 >> 8) | (((qh >> (2 * l + 1)) & 1u) << 8))), (sg >> 4) & 0x0fu);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                acc[m] = fmaf(dl * dx, (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc[m]);
            }
            ym += nb32;
        }
        blk += 110u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq3_xxs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3xxs_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    const int m0 = (int)blockIdx.y * 8;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const bool has1 = (n0 + 1 < N);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t rb = (size_t)nb * 98u;
    const uint8_t* blk0 = W + (size_t)n0 * rb;
    const uint8_t* blk1 = has1 ? (blk0 + rb) : blk0;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    float a0[8];
    float a1[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        int w0_lo, w0_hi, w1_lo = 0, w1_hi = 0;
        float dl0, dl1 = 0.0f;
        {
            uint16_t dh;
            const uint32_t v = muse_load_u32_d2(blk0, 24, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t qp = __shfl_sync(0xffffffffu, v, lane >> 1);
            const uint32_t g01 = (lane & 1) ? (qp >> 16) : (qp & 0xffffu);
            const uint32_t aux = __shfl_sync(0xffffffffu, v, 16 + ib);
            const uint32_t sg = muse_parity_sign8((aux >> (7 * l)) & 127u);
            dl0 = dw * (float)(2u * (aux >> 28) + 1u);
            w0_lo = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 & 0xffu)), sg & 0x0fu);
            w0_hi = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 >> 8)), (sg >> 4) & 0x0fu);
        }
        if (has1) {
            uint16_t dh;
            const uint32_t v = muse_load_u32_d2(blk1, 24, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t qp = __shfl_sync(0xffffffffu, v, lane >> 1);
            const uint32_t g01 = (lane & 1) ? (qp >> 16) : (qp & 0xffffu);
            const uint32_t aux = __shfl_sync(0xffffffffu, v, 16 + ib);
            const uint32_t sg = muse_parity_sign8((aux >> (7 * l)) & 127u);
            dl1 = dw * (float)(2u * (aux >> 28) + 1u);
            w1_lo = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 & 0xffu)), sg & 0x0fu);
            w1_hi = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 >> 8)), (sg >> 4) & 0x0fu);
        }
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                a0[m] = fmaf(dl0 * dx, (float)__dp4a(w0_lo, q8.x, __dp4a(w0_hi, q8.y, 0)), a0[m]);
                if (has1) {
                    a1[m] = fmaf(dl1 * dx, (float)__dp4a(w1_lo, q8.x, __dp4a(w1_hi, q8.y, 0)), a1[m]);
                }
            }
            ym += nb32;
        }
        blk0 += 98u;
        blk1 += 98u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float r0 = muse_warp_reduce_sum(a0[m]) * 0.25f;
            const float r1 = muse_warp_reduce_sum(a1[m]) * 0.25f;
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n0] = r0;
                if (has1) {
                    Y[(size_t)(m0 + m) * (size_t)N + n0 + 1] = r1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq3_xxs_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3xxs_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    const int m0 = (int)blockIdx.y * 16;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const bool has1 = (n0 + 1 < N);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t rb = (size_t)nb * 98u;
    const uint8_t* blk0 = W + (size_t)n0 * rb;
    const uint8_t* blk1 = has1 ? (blk0 + rb) : blk0;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    float a0[16];
    float a1[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        int w0_lo, w0_hi, w1_lo = 0, w1_hi = 0;
        float dl0, dl1 = 0.0f;
        {
            uint16_t dh;
            const uint32_t v = muse_load_u32_d2(blk0, 24, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t qp = __shfl_sync(0xffffffffu, v, lane >> 1);
            const uint32_t g01 = (lane & 1) ? (qp >> 16) : (qp & 0xffffu);
            const uint32_t aux = __shfl_sync(0xffffffffu, v, 16 + ib);
            const uint32_t sg = muse_parity_sign8((aux >> (7 * l)) & 127u);
            dl0 = dw * (float)(2u * (aux >> 28) + 1u);
            w0_lo = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 & 0xffu)), sg & 0x0fu);
            w0_hi = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 >> 8)), (sg >> 4) & 0x0fu);
        }
        if (has1) {
            uint16_t dh;
            const uint32_t v = muse_load_u32_d2(blk1, 24, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t qp = __shfl_sync(0xffffffffu, v, lane >> 1);
            const uint32_t g01 = (lane & 1) ? (qp >> 16) : (qp & 0xffffu);
            const uint32_t aux = __shfl_sync(0xffffffffu, v, 16 + ib);
            const uint32_t sg = muse_parity_sign8((aux >> (7 * l)) & 127u);
            dl1 = dw * (float)(2u * (aux >> 28) + 1u);
            w1_lo = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 & 0xffu)), sg & 0x0fu);
            w1_hi = muse_apply_sign4_i8(__ldg(iq3xxs_grid + (g01 >> 8)), (sg >> 4) & 0x0fu);
        }
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                a0[m] = fmaf(dl0 * dx, (float)__dp4a(w0_lo, q8.x, __dp4a(w0_hi, q8.y, 0)), a0[m]);
                if (has1) {
                    a1[m] = fmaf(dl1 * dx, (float)__dp4a(w1_lo, q8.x, __dp4a(w1_hi, q8.y, 0)), a1[m]);
                }
            }
            ym += nb32;
        }
        blk0 += 98u;
        blk1 += 98u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float r0 = muse_warp_reduce_sum(a0[m]) * 0.25f;
            const float r1 = muse_warp_reduce_sum(a1[m]) * 0.25f;
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n0] = r0;
                if (has1) {
                    Y[(size_t)(m0 + m) * (size_t)N + n0 + 1] = r1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_q3_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    const int m0 = (int)blockIdx.y * 8;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const bool has1 = (n0 + 1 < N);
    const int lane = (int)threadIdx.x & 31;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = (ib32 & 3) << 1;
    const int q_idx = 8 + ((ib32 >> 2) << 3) + l * 2;
    const int h_idx = l * 2;
    const int half_l = l >> 1;
    const int lo_byte = ((ib32 & 3) << 1) + half_l;
    const int hi_byte = ((ib32 & 1) << 1) + half_l;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t rb = (size_t)nb * 110u;
    const uint8_t* blk0 = W + (size_t)n0 * rb;
    const uint8_t* blk1 = has1 ? (blk0 + rb) : blk0;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib32;
    float a0[8];
    float a1[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        int w0_lo, w0_hi, w1_lo = 0, w1_hi = 0;
        float dl0, dl1 = 0.0f;
        {
            uint16_t dh;
            const uint32_t v = muse_load_u32_dend(blk0, 27, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t h0 = __shfl_sync(0xffffffffu, v, h_idx);
            const uint32_t h1 = __shfl_sync(0xffffffffu, v, h_idx + 1);
            const uint32_t q0 = __shfl_sync(0xffffffffu, v, q_idx);
            const uint32_t q1 = __shfl_sync(0xffffffffu, v, q_idx + 1);
            const uint32_t lo = (((__shfl_sync(0xffffffffu, v, 24 + (lo_byte >> 2)) >> ((lo_byte & 3) * 8)) & 0xffu) >> (ib32 & 4)) & 0x0fu;
            const uint32_t hi = (((__shfl_sync(0xffffffffu, v, 26) >> (hi_byte * 8)) & 0xffu) >> ((ib32 >> 1) << 1)) & 0x03u;
            dl0 = dw * (float)((int)(lo | (hi << 4)) - 32);
            w0_lo = muse_q3k_unpack4_aos(q0, h0, shift, ib32);
            w0_hi = muse_q3k_unpack4_aos(q1, h1, shift, ib32);
        }
        if (has1) {
            uint16_t dh;
            const uint32_t v = muse_load_u32_dend(blk1, 27, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t h0 = __shfl_sync(0xffffffffu, v, h_idx);
            const uint32_t h1 = __shfl_sync(0xffffffffu, v, h_idx + 1);
            const uint32_t q0 = __shfl_sync(0xffffffffu, v, q_idx);
            const uint32_t q1 = __shfl_sync(0xffffffffu, v, q_idx + 1);
            const uint32_t lo = (((__shfl_sync(0xffffffffu, v, 24 + (lo_byte >> 2)) >> ((lo_byte & 3) * 8)) & 0xffu) >> (ib32 & 4)) & 0x0fu;
            const uint32_t hi = (((__shfl_sync(0xffffffffu, v, 26) >> (hi_byte * 8)) & 0xffu) >> ((ib32 >> 1) << 1)) & 0x03u;
            dl1 = dw * (float)((int)(lo | (hi << 4)) - 32);
            w1_lo = muse_q3k_unpack4_aos(q0, h0, shift, ib32);
            w1_hi = muse_q3k_unpack4_aos(q1, h1, shift, ib32);
        }
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                a0[m] = fmaf(dl0 * dx, (float)__dp4a(w0_lo, q8.x, __dp4a(w0_hi, q8.y, 0)), a0[m]);
                if (has1) {
                    a1[m] = fmaf(dl1 * dx, (float)__dp4a(w1_lo, q8.x, __dp4a(w1_hi, q8.y, 0)), a1[m]);
                }
            }
            ym += nb32;
        }
        blk0 += 110u;
        blk1 += 110u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float r0 = muse_warp_reduce_sum(a0[m]);
            const float r1 = muse_warp_reduce_sum(a1[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n0] = r0;
                if (has1) {
                    Y[(size_t)(m0 + m) * (size_t)N + n0 + 1] = r1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_q3_k_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 16;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = (ib32 & 3) << 1;
    const int q_idx = 8 + ((ib32 >> 2) << 3) + l * 2;
    const int h_idx = l * 2;
    const int half_l = l >> 1;
    const int lo_byte = ((ib32 & 3) << 1) + half_l;
    const int hi_byte = ((ib32 & 1) << 1) + half_l;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 110u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib32;
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_dend(blk, 27, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t h0 = __shfl_sync(0xffffffffu, v, h_idx);
        const uint32_t h1 = __shfl_sync(0xffffffffu, v, h_idx + 1);
        const uint32_t q0 = __shfl_sync(0xffffffffu, v, q_idx);
        const uint32_t q1 = __shfl_sync(0xffffffffu, v, q_idx + 1);
        const uint32_t lo = (((__shfl_sync(0xffffffffu, v, 24 + (lo_byte >> 2)) >> ((lo_byte & 3) * 8)) & 0xffu) >> (ib32 & 4)) & 0x0fu;
        const uint32_t hi = (((__shfl_sync(0xffffffffu, v, 26) >> (hi_byte * 8)) & 0xffu) >> ((ib32 >> 1) << 1)) & 0x03u;
        const float dw_sc = dw * (float)((int)(lo | (hi << 4)) - 32);
        const int w_lo = muse_q3k_unpack4_aos(q0, h0, shift, ib32);
        const int w_hi = muse_q3k_unpack4_aos(q1, h1, shift, ib32);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                acc[m] = fmaf(dw_sc * dx, (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc[m]);
            }
            ym += nb32;
        }
        blk += 110u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq4_xs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    const int m0 = (int)blockIdx.y * 8;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const bool has1 = (n0 + 1 < N);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t rb = (size_t)nb * 136u;
    const uint8_t* blk0 = W + (size_t)n0 * rb;
    const uint8_t* blk1 = has1 ? (blk0 + rb) : blk0;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    float a0[8];
    float a1[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        int w0_lo, w0_hi, w1_lo = 0, w1_hi = 0;
        float dl0, dl1 = 0.0f;
        {
            uint2 hdr = make_uint2(0u, 0u);
            if (lane == 0) {
                hdr = __ldg(reinterpret_cast<const uint2*>(blk0));
            }
            const uint32_t h0 = __shfl_sync(0xffffffffu, hdr.x, 0);
            const uint32_t h1 = __shfl_sync(0xffffffffu, hdr.y, 0);
            const uint16_t dh = (uint16_t)(h0 & 0xffffu);
            const uint32_t sh = h0 >> 16;
            const int ls = (int)(((h1 >> (ib * 4)) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            dl0 = __half2float(*reinterpret_cast<const __half*>(&dh)) * (float)ls;
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 8) + lane);
            w0_lo = muse_pack_iq4nl_u32(qw & 0x0f0f0f0fu);
            w0_hi = muse_pack_iq4nl_u32((qw >> 4) & 0x0f0f0f0fu);
        }
        if (has1) {
            uint2 hdr = make_uint2(0u, 0u);
            if (lane == 0) {
                hdr = __ldg(reinterpret_cast<const uint2*>(blk1));
            }
            const uint32_t h0 = __shfl_sync(0xffffffffu, hdr.x, 0);
            const uint32_t h1 = __shfl_sync(0xffffffffu, hdr.y, 0);
            const uint16_t dh = (uint16_t)(h0 & 0xffffu);
            const uint32_t sh = h0 >> 16;
            const int ls = (int)(((h1 >> (ib * 4)) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            dl1 = __half2float(*reinterpret_cast<const __half*>(&dh)) * (float)ls;
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 8) + lane);
            w1_lo = muse_pack_iq4nl_u32(qw & 0x0f0f0f0fu);
            w1_hi = muse_pack_iq4nl_u32((qw >> 4) & 0x0f0f0f0fu);
        }
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int* q8 = reinterpret_cast<const int*>(ym->qs);
                const int qa = __ldg(q8 + sub);
                const int qb = __ldg(q8 + 4 + sub);
                const float dx = __ldg(&ym->ds.x);
                a0[m] = fmaf(dl0 * dx, (float)__dp4a(w0_lo, qa, __dp4a(w0_hi, qb, 0)), a0[m]);
                if (has1) {
                    a1[m] = fmaf(dl1 * dx, (float)__dp4a(w1_lo, qa, __dp4a(w1_hi, qb, 0)), a1[m]);
                }
            }
            ym += nb32;
        }
        blk0 += 136u;
        blk1 += 136u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float r0 = muse_warp_reduce_sum(a0[m]);
            const float r1 = muse_warp_reduce_sum(a1[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n0] = r0;
                if (has1) {
                    Y[(size_t)(m0 + m) * (size_t)N + n0 + 1] = r1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq4_xs_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    const int m0 = (int)blockIdx.y * 16;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const bool has1 = (n0 + 1 < N);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t rb = (size_t)nb * 136u;
    const uint8_t* blk0 = W + (size_t)n0 * rb;
    const uint8_t* blk1 = has1 ? (blk0 + rb) : blk0;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    float a0[16];
    float a1[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        int w0_lo, w0_hi, w1_lo = 0, w1_hi = 0;
        float dl0, dl1 = 0.0f;
        {
            uint2 hdr = make_uint2(0u, 0u);
            if (lane == 0) {
                hdr = __ldg(reinterpret_cast<const uint2*>(blk0));
            }
            const uint32_t h0 = __shfl_sync(0xffffffffu, hdr.x, 0);
            const uint32_t h1 = __shfl_sync(0xffffffffu, hdr.y, 0);
            const uint16_t dh = (uint16_t)(h0 & 0xffffu);
            const uint32_t sh = h0 >> 16;
            const int ls = (int)(((h1 >> (ib * 4)) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            dl0 = __half2float(*reinterpret_cast<const __half*>(&dh)) * (float)ls;
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 8) + lane);
            w0_lo = muse_pack_iq4nl_u32(qw & 0x0f0f0f0fu);
            w0_hi = muse_pack_iq4nl_u32((qw >> 4) & 0x0f0f0f0fu);
        }
        if (has1) {
            uint2 hdr = make_uint2(0u, 0u);
            if (lane == 0) {
                hdr = __ldg(reinterpret_cast<const uint2*>(blk1));
            }
            const uint32_t h0 = __shfl_sync(0xffffffffu, hdr.x, 0);
            const uint32_t h1 = __shfl_sync(0xffffffffu, hdr.y, 0);
            const uint16_t dh = (uint16_t)(h0 & 0xffffu);
            const uint32_t sh = h0 >> 16;
            const int ls = (int)(((h1 >> (ib * 4)) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            dl1 = __half2float(*reinterpret_cast<const __half*>(&dh)) * (float)ls;
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 8) + lane);
            w1_lo = muse_pack_iq4nl_u32(qw & 0x0f0f0f0fu);
            w1_hi = muse_pack_iq4nl_u32((qw >> 4) & 0x0f0f0f0fu);
        }
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int* q8 = reinterpret_cast<const int*>(ym->qs);
                const int qa = __ldg(q8 + sub);
                const int qb = __ldg(q8 + 4 + sub);
                const float dx = __ldg(&ym->ds.x);
                a0[m] = fmaf(dl0 * dx, (float)__dp4a(w0_lo, qa, __dp4a(w0_hi, qb, 0)), a0[m]);
                if (has1) {
                    a1[m] = fmaf(dl1 * dx, (float)__dp4a(w1_lo, qa, __dp4a(w1_hi, qb, 0)), a1[m]);
                }
            }
            ym += nb32;
        }
        blk0 += 136u;
        blk1 += 136u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float r0 = muse_warp_reduce_sum(a0[m]);
            const float r1 = muse_warp_reduce_sum(a1[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n0] = r0;
                if (has1) {
                    Y[(size_t)(m0 + m) * (size_t)N + n0 + 1] = r1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_q2_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    const int m0 = (int)blockIdx.y * 8;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const bool has1 = (n0 + 1 < N);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_128 = ib >> 2;
    const int shift = (ib & 3) * 2;
    const int is = ib * 2 + (sub >> 1);
    const int q_idx = 4 + half_128 * 8 + sub * 2;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t rb = (size_t)nb * 84u;
    const uint8_t* blk0 = W + (size_t)n0 * rb;
    const uint8_t* blk1 = has1 ? (blk0 + rb) : blk0;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    float a0[8];
    float a1[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        int w0_lo, w0_hi, w1_lo = 0, w1_hi = 0;
        float dl0, ml0, dl1 = 0.0f, ml1 = 0.0f;
        {
            const uint32_t v = (lane < 21) ? __ldg(reinterpret_cast<const uint32_t*>(blk0) + lane) : 0u;
            const uint32_t dm = __shfl_sync(0xffffffffu, v, 20);
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
            const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, is >> 2) >> ((is & 3) * 8)) & 0xffu;
            dl0 = dd.x * (float)(sc_b & 0x0fu);
            ml0 = dd.y * (float)(sc_b >> 4);
            w0_lo = (int)((__shfl_sync(0xffffffffu, v, q_idx) >> shift) & 0x03030303u);
            w0_hi = (int)((__shfl_sync(0xffffffffu, v, q_idx + 1) >> shift) & 0x03030303u);
        }
        if (has1) {
            const uint32_t v = (lane < 21) ? __ldg(reinterpret_cast<const uint32_t*>(blk1) + lane) : 0u;
            const uint32_t dm = __shfl_sync(0xffffffffu, v, 20);
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
            const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, is >> 2) >> ((is & 3) * 8)) & 0xffu;
            dl1 = dd.x * (float)(sc_b & 0x0fu);
            ml1 = dd.y * (float)(sc_b >> 4);
            w1_lo = (int)((__shfl_sync(0xffffffffu, v, q_idx) >> shift) & 0x03030303u);
            w1_hi = (int)((__shfl_sync(0xffffffffu, v, q_idx + 1) >> shift) & 0x03030303u);
        }
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + sub);
                const float dx = __ldg(&ym->ds.x);
                const float fsq = (float)__dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
                const int dp0 = __dp4a(w0_lo, q8.x, __dp4a(w0_hi, q8.y, 0));
                a0[m] = fmaf(dx, fmaf(dl0, (float)dp0, -ml0 * fsq), a0[m]);
                if (has1) {
                    const int dp1 = __dp4a(w1_lo, q8.x, __dp4a(w1_hi, q8.y, 0));
                    a1[m] = fmaf(dx, fmaf(dl1, (float)dp1, -ml1 * fsq), a1[m]);
                }
            }
            ym += nb32;
        }
        blk0 += 84u;
        blk1 += 84u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float r0 = muse_warp_reduce_sum(a0[m]);
            const float r1 = muse_warp_reduce_sum(a1[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n0] = r0;
                if (has1) {
                    Y[(size_t)(m0 + m) * (size_t)N + n0 + 1] = r1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_q2_k_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 16;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_128 = ib >> 2;
    const int shift = (ib & 3) * 2;
    const int is = ib * 2 + (sub >> 1);
    const int q_idx = 4 + half_128 * 8 + sub * 2;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 84u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint32_t v = (lane < 21) ? __ldg(reinterpret_cast<const uint32_t*>(blk) + lane) : 0u;
        const uint32_t dm = __shfl_sync(0xffffffffu, v, 20);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
        const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, is >> 2) >> ((is & 3) * 8)) & 0xffu;
        const float dl = dd.x * (float)(sc_b & 0x0fu);
        const float ml = dd.y * (float)(sc_b >> 4);
        const int w_lo = (int)((__shfl_sync(0xffffffffu, v, q_idx) >> shift) & 0x03030303u);
        const int w_hi = (int)((__shfl_sync(0xffffffffu, v, q_idx + 1) >> shift) & 0x03030303u);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + sub);
                const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
                const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
                acc[m] = fmaf(__ldg(&ym->ds.x), fmaf(dl, (float)dp, -ml * (float)sq), acc[m]);
            }
            ym += nb32;
        }
        blk += 84u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq2_s_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2s_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    const int m0 = (int)blockIdx.y * 8;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const bool has1 = (n0 + 1 < N);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t rb = (size_t)nb * 82u;
    const uint8_t* blk0 = W + (size_t)n0 * rb;
    const uint8_t* blk1 = has1 ? (blk0 + rb) : blk0;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq2s_grid);
    float a0[8];
    float a1[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        int w0_lo, w0_hi, w1_lo = 0, w1_hi = 0;
        float dl0, dl1 = 0.0f;
        {
            uint16_t dh;
            const uint32_t v = muse_load_u32_d2(blk0, 20, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t ql = (__shfl_sync(0xffffffffu, v, ib) >> (l * 8)) & 0xffu;
            const uint32_t sg = (__shfl_sync(0xffffffffu, v, 8 + ib) >> (l * 8)) & 0xffu;
            const uint32_t qh = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
            const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, 18 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
            const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
            dl0 = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
            const uint2 gv = __ldg(grid2 + idx);
            w0_lo = muse_apply_sign4_i8(gv.x, sg & 0x0fu);
            w0_hi = muse_apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        }
        if (has1) {
            uint16_t dh;
            const uint32_t v = muse_load_u32_d2(blk1, 20, lane, dh);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t ql = (__shfl_sync(0xffffffffu, v, ib) >> (l * 8)) & 0xffu;
            const uint32_t sg = (__shfl_sync(0xffffffffu, v, 8 + ib) >> (l * 8)) & 0xffu;
            const uint32_t qh = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
            const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, 18 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
            const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
            dl1 = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
            const uint2 gv = __ldg(grid2 + idx);
            w1_lo = muse_apply_sign4_i8(gv.x, sg & 0x0fu);
            w1_hi = muse_apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        }
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                a0[m] = fmaf(dl0 * dx, (float)__dp4a(w0_lo, q8.x, __dp4a(w0_hi, q8.y, 0)), a0[m]);
                if (has1) {
                    a1[m] = fmaf(dl1 * dx, (float)__dp4a(w1_lo, q8.x, __dp4a(w1_hi, q8.y, 0)), a1[m]);
                }
            }
            ym += nb32;
        }
        blk0 += 82u;
        blk1 += 82u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float r0 = muse_warp_reduce_sum(a0[m]) * 0.125f;
            const float r1 = muse_warp_reduce_sum(a1[m]) * 0.125f;
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n0] = r0;
                if (has1) {
                    Y[(size_t)(m0 + m) * (size_t)N + n0 + 1] = r1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq2_s_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2s_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 16;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 82u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq2s_grid);
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 20, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t ql = (__shfl_sync(0xffffffffu, v, ib) >> (l * 8)) & 0xffu;
        const uint32_t sg = (__shfl_sync(0xffffffffu, v, 8 + ib) >> (l * 8)) & 0xffu;
        const uint32_t qh = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
        const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, 18 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
        const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        const uint2 gv = __ldg(grid2 + idx);
        const int w_lo = muse_apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = muse_apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                acc[m] = fmaf(dl * __ldg(&ym->ds.x), (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc[m]);
            }
            ym += nb32;
        }
        blk += 82u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float r = muse_warp_reduce_sum(acc[m]) * 0.125f;
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = r;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq2_xs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xs_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 8;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 74u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq2xs_grid);
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 18, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t qp = __shfl_sync(0xffffffffu, v, lane >> 1);
        const uint32_t qs = (lane & 1) ? (qp >> 16) : (qp & 0xffffu);
        const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        const uint2 gv = __ldg(grid2 + (qs & 511u));
        const uint32_t sg = muse_parity_sign8(qs >> 9);
        const int w_lo = muse_apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = muse_apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                acc[m] = fmaf(dl * dx, (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc[m]);
            }
            ym += nb32;
        }
        blk += 74u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]) * 0.125f;
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq2_xs_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xs_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 16;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 74u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq2xs_grid);
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 18, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t qp = __shfl_sync(0xffffffffu, v, lane >> 1);
        const uint32_t qs = (lane & 1) ? (qp >> 16) : (qp & 0xffffu);
        const uint32_t sc_b = (__shfl_sync(0xffffffffu, v, 16 + (ib >> 2)) >> ((ib & 3) * 8)) & 0xffu;
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        const uint2 gv = __ldg(grid2 + (qs & 511u));
        const uint32_t sg = muse_parity_sign8(qs >> 9);
        const int w_lo = muse_apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = muse_apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                acc[m] = fmaf(dl * dx, (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc[m]);
            }
            ym += nb32;
        }
        blk += 74u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]) * 0.125f;
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq2_xxs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xxs_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 8;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 66u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq2xxs_grid);
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 16, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t gidx = (__shfl_sync(0xffffffffu, v, ib * 2) >> (l * 8)) & 0xffu;
        const uint32_t aux1 = __shfl_sync(0xffffffffu, v, ib * 2 + 1);
        const uint32_t sg = muse_parity_sign8((aux1 >> (7 * l)) & 127u);
        const float dl = dw * (float)(2u * (aux1 >> 28) + 1u);
        const uint2 gv = __ldg(grid2 + gidx);
        const int w_lo = muse_apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = muse_apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                acc[m] = fmaf(dl * dx, (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc[m]);
            }
            ym += nb32;
        }
        blk += 66u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]) * 0.125f;
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq2_xxs_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xxs_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 16;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 66u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq2xxs_grid);
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 16, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t gidx = (__shfl_sync(0xffffffffu, v, ib * 2) >> (l * 8)) & 0xffu;
        const uint32_t aux1 = __shfl_sync(0xffffffffu, v, ib * 2 + 1);
        const uint32_t sg = muse_parity_sign8((aux1 >> (7 * l)) & 127u);
        const float dl = dw * (float)(2u * (aux1 >> 28) + 1u);
        const uint2 gv = __ldg(grid2 + gidx);
        const int w_lo = muse_apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = muse_apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const float dx = __ldg(&ym->ds.x);
                acc[m] = fmaf(dl * dx, (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0)), acc[m]);
            }
            ym += nb32;
        }
        blk += 66u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]) * 0.125f;
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq1_m_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 8;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int sc_pos = (ib >> 1) * 2;
    const int half_b = ib & 1;
    const int sc_shift = half_b * 6 + ((l >= 2) ? 3 : 0);
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 56u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq1s_grid);
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint32_t v = (lane < 14) ? __ldg(reinterpret_cast<const uint32_t*>(blk) + lane) : 0u;
        const uint32_t w12 = __shfl_sync(0xffffffffu, v, 12);
        const uint32_t w13 = __shfl_sync(0xffffffffu, v, 13);
        const uint16_t s0 = (uint16_t)(w12 & 0xffffu);
        const uint16_t s1 = (uint16_t)(w12 >> 16);
        const uint16_t s2 = (uint16_t)(w13 & 0xffffu);
        const uint16_t s3 = (uint16_t)(w13 >> 16);
        const uint16_t d_bits = ((s0 >> 12) & 0x000fu)
            | (((s1 >> 12) & 0x000fu) << 4)
            | (((s2 >> 12) & 0x000fu) << 8)
            | (((s3 >> 12) & 0x000fu) << 12);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint16_t sc_word = (sc_pos == 0) ? s0 : (sc_pos == 2) ? s1 : (sc_pos == 4) ? s2 : s3;
        const float dl = dw * (float)(2u * ((sc_word >> sc_shift) & 7u) + 1u);
        const uint32_t ql = (__shfl_sync(0xffffffffu, v, ib) >> (l * 8)) & 0xffu;
        const uint32_t qh_b = (__shfl_sync(0xffffffffu, v, 8 + (lane >> 3)) >> (((lane >> 1) & 3) * 8)) & 0xffu;
        const uint32_t qh = (lane & 1) ? (qh_b >> 4) : (qh_b & 0x0fu);
        const uint32_t gidx = ql | ((qh & 7u) << 8);
        const float delta = (qh & 8u) ? -0.125f : 0.125f;
        const uint2 gv = __ldg(grid2 + gidx);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const int dp = __dp4a((int)gv.x, q8.x, __dp4a((int)gv.y, q8.y, 0));
                const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
                acc[m] = fmaf(dl * __ldg(&ym->ds.x), (float)dp + delta * (float)sq, acc[m]);
            }
            ym += nb32;
        }
        blk += 56u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq1_m_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 16;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int sc_pos = (ib >> 1) * 2;
    const int half_b = ib & 1;
    const int sc_shift = half_b * 6 + ((l >= 2) ? 3 : 0);
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 56u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq1s_grid);
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint32_t v = (lane < 14) ? __ldg(reinterpret_cast<const uint32_t*>(blk) + lane) : 0u;
        const uint32_t w12 = __shfl_sync(0xffffffffu, v, 12);
        const uint32_t w13 = __shfl_sync(0xffffffffu, v, 13);
        const uint16_t s0 = (uint16_t)(w12 & 0xffffu);
        const uint16_t s1 = (uint16_t)(w12 >> 16);
        const uint16_t s2 = (uint16_t)(w13 & 0xffffu);
        const uint16_t s3 = (uint16_t)(w13 >> 16);
        const uint16_t d_bits = ((s0 >> 12) & 0x000fu)
            | (((s1 >> 12) & 0x000fu) << 4)
            | (((s2 >> 12) & 0x000fu) << 8)
            | (((s3 >> 12) & 0x000fu) << 12);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint16_t sc_word = (sc_pos == 0) ? s0 : (sc_pos == 2) ? s1 : (sc_pos == 4) ? s2 : s3;
        const float dl = dw * (float)(2u * ((sc_word >> sc_shift) & 7u) + 1u);
        const uint32_t ql = (__shfl_sync(0xffffffffu, v, ib) >> (l * 8)) & 0xffu;
        const uint32_t qh_b = (__shfl_sync(0xffffffffu, v, 8 + (lane >> 3)) >> (((lane >> 1) & 3) * 8)) & 0xffu;
        const uint32_t qh = (lane & 1) ? (qh_b >> 4) : (qh_b & 0x0fu);
        const uint32_t gidx = ql | ((qh & 7u) << 8);
        const float delta = (qh & 8u) ? -0.125f : 0.125f;
        const uint2 gv = __ldg(grid2 + gidx);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const int dp = __dp4a((int)gv.x, q8.x, __dp4a((int)gv.y, q8.y, 0));
                const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
                acc[m] = fmaf(dl * __ldg(&ym->ds.x), (float)dp + delta * (float)sq, acc[m]);
            }
            ym += nb32;
        }
        blk += 56u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq1_s_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 8;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 50u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq1s_grid);
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 12, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t ql = (__shfl_sync(0xffffffffu, v, ib) >> (l * 8)) & 0xffu;
        const uint32_t qh_w = __shfl_sync(0xffffffffu, v, 8 + (ib >> 1));
        const uint32_t qh_ib = (ib & 1) ? (qh_w >> 16) : (qh_w & 0xffffu);
        const float dl = dw * (float)(2u * ((qh_ib >> 12) & 7u) + 1u);
        const float delta = (qh_ib & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t gidx = ql | (((qh_ib >> (3 * l)) & 7u) << 8);
        const uint2 gv = __ldg(grid2 + gidx);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const int dp = __dp4a((int)gv.x, q8.x, __dp4a((int)gv.y, q8.y, 0));
                const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
                acc[m] = fmaf(dl * __ldg(&ym->ds.x), (float)dp + delta * (float)sq, acc[m]);
            }
            ym += nb32;
        }
        blk += 50u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_iq1_s_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 16;
    if (n >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 50u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32 + ib;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq1s_grid);
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        const uint32_t v = muse_load_u32_d2(blk, 12, lane, dh);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t ql = (__shfl_sync(0xffffffffu, v, ib) >> (l * 8)) & 0xffu;
        const uint32_t qh_w = __shfl_sync(0xffffffffu, v, 8 + (ib >> 1));
        const uint32_t qh_ib = (ib & 1) ? (qh_w >> 16) : (qh_w & 0xffffu);
        const float dl = dw * (float)(2u * ((qh_ib >> 12) & 7u) + 1u);
        const float delta = (qh_ib & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t gidx = ql | (((qh_ib >> (3 * l)) & 7u) << 8);
        const uint2 gv = __ldg(grid2 + gidx);
        const muse_block_q8_1* ym = yb0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + l);
                const int dp = __dp4a((int)gv.x, q8.x, __dp4a((int)gv.y, q8.y, 0));
                const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
                acc[m] = fmaf(dl * __ldg(&ym->ds.x), (float)dp + delta * (float)sq, acc[m]);
            }
            ym += nb32;
        }
        blk += 50u;
        yb0 += 8;
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_q2_0_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 8;
    if (n >= N || m0 >= M || K <= 0 || (K & 63) != 0) {
        return;
    }
    const int mc = min(8, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb64 * 18u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32;
    const int grp = lane >> 1;
    const int half = lane & 1;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = grp; b < nb64; b += 16) {
        const uint8_t* blk = wr + (size_t)b * 18u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t qa = muse_load_u32_ldg_aligned2(blk + 2 + half * 8);
        const uint32_t qb = muse_load_u32_ldg_aligned2(blk + 6 + half * 8);
        const int w0 = muse_unpack4_q2_0((uint8_t)(qa & 0xffu));
        const int w1 = muse_unpack4_q2_0((uint8_t)((qa >> 8) & 0xffu));
        const int w2 = muse_unpack4_q2_0((uint8_t)((qa >> 16) & 0xffu));
        const int w3 = muse_unpack4_q2_0((uint8_t)((qa >> 24) & 0xffu));
        const int w4 = muse_unpack4_q2_0((uint8_t)(qb & 0xffu));
        const int w5 = muse_unpack4_q2_0((uint8_t)((qb >> 8) & 0xffu));
        const int w6 = muse_unpack4_q2_0((uint8_t)((qb >> 16) & 0xffu));
        const int w7 = muse_unpack4_q2_0((uint8_t)((qb >> 24) & 0xffu));
        const muse_block_q8_1* ym = xb + (size_t)b * 2u + half;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const float2 ds = __ldg(&ym->ds);
                const int2* qp = reinterpret_cast<const int2*>(ym->qs);
                const int2 x0 = __ldg(qp + 0);
                const int2 x1 = __ldg(qp + 1);
                const int2 x2 = __ldg(qp + 2);
                const int2 x3 = __ldg(qp + 3);
                int dp = __dp4a(w0, x0.x, 0);
                dp = __dp4a(w1, x0.y, dp);
                dp = __dp4a(w2, x1.x, dp);
                dp = __dp4a(w3, x1.y, dp);
                dp = __dp4a(w4, x2.x, dp);
                dp = __dp4a(w5, x2.y, dp);
                dp = __dp4a(w6, x3.x, dp);
                dp = __dp4a(w7, x3.y, dp);
                acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -ds.y), acc[m]);
            }
            ym += nb32;
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_gemv_q2_0_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 4 + wid;
    const int m0 = (int)blockIdx.y * 16;
    if (n >= N || m0 >= M || K <= 0 || (K & 63) != 0) {
        return;
    }
    const int mc = min(16, M - m0);
    const int lane = (int)threadIdx.x & 31;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb64 * 18u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)m0 * (size_t)nb32;
    const int grp = lane >> 1;
    const int half = lane & 1;
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }
    #pragma unroll 1
    for (int b = grp; b < nb64; b += 16) {
        const uint8_t* blk = wr + (size_t)b * 18u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t qa = muse_load_u32_ldg_aligned2(blk + 2 + half * 8);
        const uint32_t qb = muse_load_u32_ldg_aligned2(blk + 6 + half * 8);
        const int w0 = muse_unpack4_q2_0((uint8_t)(qa & 0xffu));
        const int w1 = muse_unpack4_q2_0((uint8_t)((qa >> 8) & 0xffu));
        const int w2 = muse_unpack4_q2_0((uint8_t)((qa >> 16) & 0xffu));
        const int w3 = muse_unpack4_q2_0((uint8_t)((qa >> 24) & 0xffu));
        const int w4 = muse_unpack4_q2_0((uint8_t)(qb & 0xffu));
        const int w5 = muse_unpack4_q2_0((uint8_t)((qb >> 8) & 0xffu));
        const int w6 = muse_unpack4_q2_0((uint8_t)((qb >> 16) & 0xffu));
        const int w7 = muse_unpack4_q2_0((uint8_t)((qb >> 24) & 0xffu));
        const muse_block_q8_1* ym = xb + (size_t)b * 2u + half;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const float2 ds = __ldg(&ym->ds);
                const int2* qp = reinterpret_cast<const int2*>(ym->qs);
                const int2 x0 = __ldg(qp + 0);
                const int2 x1 = __ldg(qp + 1);
                const int2 x2 = __ldg(qp + 2);
                const int2 x3 = __ldg(qp + 3);
                int dp = __dp4a(w0, x0.x, 0);
                dp = __dp4a(w1, x0.y, dp);
                dp = __dp4a(w2, x1.x, dp);
                dp = __dp4a(w3, x1.y, dp);
                dp = __dp4a(w4, x2.x, dp);
                dp = __dp4a(w5, x2.y, dp);
                dp = __dp4a(w6, x3.x, dp);
                dp = __dp4a(w7, x3.y, dp);
                acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -ds.y), acc[m]);
            }
            ym += nb32;
        }
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < mc) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)(m0 + m) * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_iq3_s_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint32_t* __restrict__ iq3s_grid,
    int N,
    int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 110u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint16_t q01 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + ib * 8 + l * 2));
        const uint8_t qh = __ldg(blk + 66 + ib);
        const uint32_t i0 = (uint32_t)(q01 & 0xffu) | ((((uint32_t)qh >> (2 * l)) & 1u) << 8);
        const uint32_t i1 = (uint32_t)(q01 >> 8) | ((((uint32_t)qh >> (2 * l + 1)) & 1u) << 8);
        const uint32_t sg = __ldg(blk + 74 + ib * 4 + l);
        const uint8_t sc_b = __ldg(blk + 106 + (ib >> 1));
        const float dl = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
        muse_store_dequant8_f16_s8(
            dst + (size_t)blk_idx * 256u + lane * 8,
            make_uint2(s_grid[i0], s_grid[i1]),
            sg,
            dl
        );
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_iq3_xxs_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint32_t* __restrict__ iq3xxs_grid,
    int N,
    int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 98u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh)) * 0.25f;
        const uint16_t g01 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + ib * 8 + l * 2));
        const uint32_t aux = muse_load_u32_ldg_aligned2(blk + 66 + ib * 4);
        const float dl = dw * (float)(2u * (aux >> 28) + 1u);
        muse_store_dequant8_f16_s7(
            dst + (size_t)blk_idx * 256u + lane * 8,
            make_uint2(s_grid[g01 & 0xffu], s_grid[g01 >> 8]),
            (aux >> (7 * l)) & 127u,
            dl
        );
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_q3_k_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = (ib32 & 3) << 1;
    const int q_off = 32 + ((ib32 >> 2) << 5) + l * 8;
    const int h_off = l * 8;
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 110u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk + 108));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const float dl = dw * (float)muse_q3k_aos_scale(blk, ib32, l);
        const uint32_t q_raw0 = muse_load_u32_ldg_aligned2(blk + q_off);
        const uint32_t h_raw0 = muse_load_u32_ldg_aligned2(blk + h_off);
        const uint32_t q_raw1 = muse_load_u32_ldg_aligned2(blk + q_off + 4);
        const uint32_t h_raw1 = muse_load_u32_ldg_aligned2(blk + h_off + 4);
        const uint32_t w0 = (uint32_t)muse_q3k_unpack4_aos(q_raw0, h_raw0, shift, ib32);
        const uint32_t w1 = (uint32_t)muse_q3k_unpack4_aos(q_raw1, h_raw1, shift, ib32);
        __align__(16) __half2 p[4];
        p[0] = __floats2half2_rn(
            muse_clamp_f16_range(dl * (float)(int8_t)(w0 & 0xffu)),
            muse_clamp_f16_range(dl * (float)(int8_t)((w0 >> 8) & 0xffu))
        );
        p[1] = __floats2half2_rn(
            muse_clamp_f16_range(dl * (float)(int8_t)((w0 >> 16) & 0xffu)),
            muse_clamp_f16_range(dl * (float)(int8_t)((w0 >> 24) & 0xffu))
        );
        p[2] = __floats2half2_rn(
            muse_clamp_f16_range(dl * (float)(int8_t)(w1 & 0xffu)),
            muse_clamp_f16_range(dl * (float)(int8_t)((w1 >> 8) & 0xffu))
        );
        p[3] = __floats2half2_rn(
            muse_clamp_f16_range(dl * (float)(int8_t)((w1 >> 16) & 0xffu)),
            muse_clamp_f16_range(dl * (float)(int8_t)((w1 >> 24) & 0xffu))
        );
        *reinterpret_cast<uint4*>(dst + (size_t)blk_idx * 256u + lane * 8) =
            *reinterpret_cast<const uint4*>(p);
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_iq4_xs_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 136u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t sl_b = __ldg(blk + 4 + (ib >> 1));
        const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = dw * (float)ls;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk + 8 + ib * 16 + sub * 4));
        __half* out = dst + (size_t)blk_idx * 256u + ib * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = (qw >> (8 * j)) & 0xffu;
            out[sub * 4 + j] = __float2half_rn(muse_clamp_f16_range(dl * (float)c_muse_kvalues_iq4nl[qb & 0x0fu]));
            out[16 + sub * 4 + j] = __float2half_rn(muse_clamp_f16_range(dl * (float)c_muse_kvalues_iq4nl[qb >> 4]));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_q2_k_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_128 = ib >> 2;
    const int shift = (ib & 3) * 2;
    const int is = ib * 2 + (sub >> 1);
    const int q_off = 16 + half_128 * 32 + sub * 8;
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 84u;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(blk + 80));
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
        const uint8_t sc_b = __ldg(blk + is);
        const float dl = dd.x * (float)(sc_b & 0x0fu);
        const float ml = dd.y * (float)(sc_b >> 4);
        const uint32_t q_raw0 = __ldg(reinterpret_cast<const uint32_t*>(blk + q_off));
        const uint32_t q_raw1 = __ldg(reinterpret_cast<const uint32_t*>(blk + q_off + 4));
        const uint32_t w0 = (q_raw0 >> shift) & 0x03030303u;
        const uint32_t w1 = (q_raw1 >> shift) & 0x03030303u;
        __align__(16) __half2 p[4];
        p[0] = __floats2half2_rn(
            muse_clamp_f16_range(fmaf(dl, (float)(w0 & 0xffu), -ml)),
            muse_clamp_f16_range(fmaf(dl, (float)((w0 >> 8) & 0xffu), -ml))
        );
        p[1] = __floats2half2_rn(
            muse_clamp_f16_range(fmaf(dl, (float)((w0 >> 16) & 0xffu), -ml)),
            muse_clamp_f16_range(fmaf(dl, (float)((w0 >> 24) & 0xffu), -ml))
        );
        p[2] = __floats2half2_rn(
            muse_clamp_f16_range(fmaf(dl, (float)(w1 & 0xffu), -ml)),
            muse_clamp_f16_range(fmaf(dl, (float)((w1 >> 8) & 0xffu), -ml))
        );
        p[3] = __floats2half2_rn(
            muse_clamp_f16_range(fmaf(dl, (float)((w1 >> 16) & 0xffu), -ml)),
            muse_clamp_f16_range(fmaf(dl, (float)((w1 >> 24) & 0xffu), -ml))
        );
        *reinterpret_cast<uint4*>(dst + (size_t)blk_idx * 256u + lane * 8) =
            *reinterpret_cast<const uint4*>(p);
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_iq2_s_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2s_grid,
    int N,
    int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = (int)threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 82u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh)) * 0.125f;
        const uint32_t ql = __ldg(blk + 2 + lane);
        const uint32_t sg = __ldg(blk + 34 + lane);
        const uint32_t qh = __ldg(blk + 66 + ib);
        const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
        const uint8_t sc_b = __ldg(blk + 74 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        muse_store_dequant8_f16_s8(dst + (size_t)blk_idx * 256u + lane * 8, s_grid[idx], sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_iq2_xs_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xs_grid,
    int N,
    int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = (int)threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 74u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh)) * 0.125f;
        const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + lane * 2));
        const uint8_t sc_b = __ldg(blk + 66 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        muse_store_dequant8_f16_s7(
            dst + (size_t)blk_idx * 256u + lane * 8,
            s_grid[qs & 511u],
            qs >> 9,
            dl
        );
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_iq2_xxs_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xxs_grid,
    int N,
    int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 66u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh)) * 0.125f;
        const uint8_t gidx = __ldg(blk + 2 + ib * 8 + l);
        const uint32_t aux1 = muse_load_u32_ldg_aligned2(blk + 2 + ib * 8 + 4);
        const float dl = dw * (float)(2u * (aux1 >> 28) + 1u);
        muse_store_dequant8_f16_s7(
            dst + (size_t)blk_idx * 256u + lane * 8,
            s_grid[gidx],
            (aux1 >> (7 * l)) & 127u,
            dl
        );
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_iq1_m_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq1s_grid,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int sc_pos = (ib >> 1) * 2;
    const int half_b = ib & 1;
    const int sc_shift = half_b * 6 + ((l >= 2) ? 3 : 0);
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq1s_grid);
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 56u;
        const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t*>(blk + 48));
        const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t*>(blk + 50));
        const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(blk + 52));
        const uint16_t s3 = __ldg(reinterpret_cast<const uint16_t*>(blk + 54));
        const uint16_t d_bits = ((s0 >> 12) & 0x000fu)
            | (((s1 >> 12) & 0x000fu) << 4)
            | (((s2 >> 12) & 0x000fu) << 8)
            | (((s3 >> 12) & 0x000fu) << 12);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint16_t sc_word = (sc_pos == 0) ? s0 : (sc_pos == 2) ? s1 : (sc_pos == 4) ? s2 : s3;
        const float dl = dw * (float)(2u * ((sc_word >> sc_shift) & 7u) + 1u);
        const uint8_t ql = __ldg(blk + lane);
        const uint8_t qh_b = __ldg(blk + 32 + (lane >> 1));
        const uint8_t qh = (lane & 1) ? (qh_b >> 4) : (qh_b & 0x0fu);
        const uint2 gv = __ldg(grid2 + ((uint32_t)ql | ((uint32_t)(qh & 7u) << 8)));
        const float delta = (qh & 8u) ? -0.125f : 0.125f;
        __align__(16) __half2 p[4];
        p[0] = __floats2half2_rn(
            muse_clamp_f16_range(dl * ((float)(int8_t)(gv.x & 0xffu) + delta)),
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.x >> 8) & 0xffu) + delta))
        );
        p[1] = __floats2half2_rn(
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.x >> 16) & 0xffu) + delta)),
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.x >> 24) & 0xffu) + delta))
        );
        p[2] = __floats2half2_rn(
            muse_clamp_f16_range(dl * ((float)(int8_t)(gv.y & 0xffu) + delta)),
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.y >> 8) & 0xffu) + delta))
        );
        p[3] = __floats2half2_rn(
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.y >> 16) & 0xffu) + delta)),
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.y >> 24) & 0xffu) + delta))
        );
        *reinterpret_cast<uint4*>(dst + (size_t)blk_idx * 256u + lane * 8) =
            *reinterpret_cast<const uint4*>(p);
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_iq1_s_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq1s_grid,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const uint2* grid2 = reinterpret_cast<const uint2*>(iq1s_grid);
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 50u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint16_t qh_ib = __ldg(reinterpret_cast<const uint16_t*>(blk + 34 + ib * 2));
        const float dl = dw * (float)(2u * ((qh_ib >> 12) & 7u) + 1u);
        const float delta = (qh_ib & 0x8000u) ? -0.125f : 0.125f;
        const uint8_t ql = __ldg(blk + 2 + lane);
        const uint32_t gidx = (uint32_t)ql | ((((uint32_t)qh_ib >> (3 * l)) & 7u) << 8);
        const uint2 gv = __ldg(grid2 + gidx);
        __align__(16) __half2 p[4];
        p[0] = __floats2half2_rn(
            muse_clamp_f16_range(dl * ((float)(int8_t)(gv.x & 0xffu) + delta)),
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.x >> 8) & 0xffu) + delta))
        );
        p[1] = __floats2half2_rn(
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.x >> 16) & 0xffu) + delta)),
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.x >> 24) & 0xffu) + delta))
        );
        p[2] = __floats2half2_rn(
            muse_clamp_f16_range(dl * ((float)(int8_t)(gv.y & 0xffu) + delta)),
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.y >> 8) & 0xffu) + delta))
        );
        p[3] = __floats2half2_rn(
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.y >> 16) & 0xffu) + delta)),
            muse_clamp_f16_range(dl * ((float)(int8_t)((gv.y >> 24) & 0xffu) + delta))
        );
        *reinterpret_cast<uint4*>(dst + (size_t)blk_idx * 256u + lane * 8) =
            *reinterpret_cast<const uint4*>(p);
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_q2_0_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 6;
    const int total = N * nb;
    const int idx0 = lane * 2;
    const int sh = (idx0 & 3) << 1;
    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 18u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint8_t qb = __ldg(blk + 2 + (idx0 >> 2));
        const int q0 = (int)((qb >> sh) & 3u) - 1;
        const int q1 = (int)((qb >> (sh + 2)) & 3u) - 1;
        __half2 h2 = __floats2half2_rn(
            muse_clamp_f16_range(d * (float)q0),
            muse_clamp_f16_range(d * (float)q1)
        );
        *reinterpret_cast<__half2*>(dst + (size_t)blk_idx * 64u + idx0) = h2;
    }
}

}
