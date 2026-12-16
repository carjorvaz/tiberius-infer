
template <int MT>
__device__ __forceinline__ void gemv_iq1_m_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_lo,
    const uint32_t* s_hi,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 56;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 56;
        const uint2 sc = __ldg(reinterpret_cast<const uint2*>(blk + 48));
        const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) | ((sc.y >> 4) & 0x0f00u) | ((sc.y >> 16) & 0xf000u));
        const float d_w = __half2float(__ushort_as_half(su16));

        const uint8_t qs_v = __ldg(blk + lane);
        const uint8_t qh_v = __ldg(blk + qh_off);
        const uint32_t g_idx = (uint32_t)qs_v | (((uint32_t)qh_v << qh_shift) & 0x700u);
        const bool neg_delta = (qh_v & delta_mask) != 0;
        const int w_lo = iq1m_g8_apply_delta(s_lo[g_idx], neg_delta);
        const int w_hi = iq1m_g8_apply_delta(s_hi[g_idx], neg_delta);
        const uint32_t sc_word = sc_hi ? sc.y : sc.x;
        const int ls = (int)(2u * ((sc_word >> shift_sc) & 7u) + 1u);
        const float d_w_ls = d_w * (float)ls;

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp8 = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(d_w_ls * d_y, (float)dp8, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(512, 2) k_gemv_iq1_m_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid,
    int M, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 16 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq1_m_q8_1_impl<1>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 2: gemv_iq1_m_q8_1_impl<2>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 3: gemv_iq1_m_q8_1_impl<3>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 4: gemv_iq1_m_q8_1_impl<4>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 5: gemv_iq1_m_q8_1_impl<5>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 6: gemv_iq1_m_q8_1_impl<6>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 7: gemv_iq1_m_q8_1_impl<7>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 8: gemv_iq1_m_q8_1_impl<8>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        default: break;
    }
}

#define PICK6(h, p0, p1, p2, p3, p4, p5) \
    ((h) == 0 ? (p0) : (h) == 1 ? (p1) : (h) == 2 ? (p2) : (h) == 3 ? (p3) : (h) == 4 ? (p4) : (p5))

__device__ __forceinline__ uint32_t load_u32_ldg_aligned2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return ((uint32_t)__ldg(p16)) | (((uint32_t)__ldg(p16 + 1)) << 16);
}

__device__ __forceinline__ uint32_t parity_sign8(uint32_t idx7) {
    return idx7 | ((__popc(idx7) & 1u) << 7);
}

__device__ __forceinline__ float iq2xxs_dp_term(
    float dw, uint32_t lo, uint32_t hi, uint32_t a1, int sign_shift, int2 q8, float dy
) {
    const uint32_t signs = parity_sign8((a1 >> sign_shift) & 127u);
    const int ls = (int)(2u * (a1 >> 28) + 1u);
    const int w_lo = apply_sign4_i8(lo, signs & 0x0fu);
    const int w_hi = apply_sign4_i8(hi, (signs >> 4) & 0x0fu);
    const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
    return (dw * dy) * (float)(ls * dp);
}

__device__ __forceinline__ float iq2xs_dp_term(
    float dw, uint32_t lo, uint32_t hi, uint16_t q, uint8_t sc_b, int l, int2 q8, float dy
) {
    const uint32_t signs = parity_sign8(q >> 9);
    const int ls = (int)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
    const int w_lo = apply_sign4_i8(lo, signs & 0x0fu);
    const int w_hi = apply_sign4_i8(hi, (signs >> 4) & 0x0fu);
    const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
    return (dw * dy) * (float)(ls * dp);
}

__device__ __forceinline__ float iq1m_dp_term(
    uint2 sc, uint8_t qh, uint32_t g_lo, uint32_t g_hi, bool sc_hi, int shift_sc, uint32_t delta_mask,
    int2 q8, int sum_q8, float dy
) {
    const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) |
                                     ((sc.y >> 4) & 0x0f00u)  | ((sc.y >> 16) & 0xf000u));
    const int ls = (int)(2u * (((sc_hi ? sc.y : sc.x) >> shift_sc) & 7u) + 1u);
    const int dp = __dp4a((int)g_lo, q8.x, __dp4a((int)g_hi, q8.y, 0));
    const int dterm = (qh & delta_mask) ? -sum_q8 : sum_q8;
    return (__half2float(__ushort_as_half(su16)) * dy) * (float)(ls * (8 * dp + dterm));
}

__device__ __forceinline__ float iq1m_dp8_term(
    uint2 sc, uint8_t qh, uint32_t g8_lo, uint32_t g8_hi, bool sc_hi, int shift_sc, uint32_t delta_mask,
    int2 q8, int sum_q8, float dy
) {
    const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) |
                                     ((sc.y >> 4) & 0x0f00u)  | ((sc.y >> 16) & 0xf000u));
    const int ls = (int)(2u * (((sc_hi ? sc.y : sc.x) >> shift_sc) & 7u) + 1u);
    const int dterm = (qh & delta_mask) ? -sum_q8 : sum_q8;
    const int dp8 = __dp4a((int)g8_lo, q8.x, __dp4a((int)g8_hi, q8.y, dterm));
    return (__half2float(__ushort_as_half(su16)) * dy) * (float)(ls * dp8);
}

__global__ void k_moe6_iq2_xxs_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 66;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;
    float acc_g = 0.0f, acc_u = 0.0f;

    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t* bg0 = wg_row + (size_t)b * 66;
        const uint8_t* bu0 = wu_row + (size_t)b * 66;
        const uint8_t* bg1 = bg0 + 66;
        const uint8_t* bu1 = bu0 + 66;

        const float dwg0 = __half2float(__ldg(reinterpret_cast<const half*>(bg0)));
        const uint8_t gg0 = __ldg(bg0 + g_off);
        const uint32_t ag0 = load_u32_ldg_aligned2(bg0 + a1_off);
        const float dwu0 = __half2float(__ldg(reinterpret_cast<const half*>(bu0)));
        const uint8_t gu0 = __ldg(bu0 + g_off);
        const uint32_t au0 = load_u32_ldg_aligned2(bu0 + a1_off);

        const float dwg1 = __half2float(__ldg(reinterpret_cast<const half*>(bg1)));
        const uint8_t gg1 = __ldg(bg1 + g_off);
        const uint32_t ag1 = load_u32_ldg_aligned2(bg1 + a1_off);
        const float dwu1 = __half2float(__ldg(reinterpret_cast<const half*>(bu1)));
        const uint8_t gu1 = __ldg(bu1 + g_off);
        const uint32_t au1 = load_u32_ldg_aligned2(bu1 + a1_off);

        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);

        acc_g += iq2xxs_dp_term(dwg0, s_lo[gg0], s_hi[gg0], ag0, sign_shift, q8_0, dy0);
        acc_u += iq2xxs_dp_term(dwu0, s_lo[gu0], s_hi[gu0], au0, sign_shift, q8_0, dy0);
        acc_g += iq2xxs_dp_term(dwg1, s_lo[gg1], s_hi[gg1], ag1, sign_shift, q8_1, dy1);
        acc_u += iq2xxs_dp_term(dwu1, s_lo[gu1], s_hi[gu1], au1, sign_shift, q8_1, dy1);
    }
    if (b < nb) {
        const uint8_t* bg0 = wg_row + (size_t)b * 66;
        const uint8_t* bu0 = wu_row + (size_t)b * 66;
        const float dwg0 = __half2float(__ldg(reinterpret_cast<const half*>(bg0)));
        const uint8_t gg0 = __ldg(bg0 + g_off);
        const uint32_t ag0 = load_u32_ldg_aligned2(bg0 + a1_off);
        const float dwu0 = __half2float(__ldg(reinterpret_cast<const half*>(bu0)));
        const uint8_t gu0 = __ldg(bu0 + g_off);
        const uint32_t au0 = load_u32_ldg_aligned2(bu0 + a1_off);
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        acc_g += iq2xxs_dp_term(dwg0, s_lo[gg0], s_hi[gg0], ag0, sign_shift, q8_0, dy0);
        acc_u += iq2xxs_dp_term(dwu0, s_lo[gu0], s_hi[gu0], au0, sign_shift, q8_0, dy0);
    }

    const float g = warp_reduce_sum(acc_g) * 0.125f;
    const float u = warp_reduce_sum(acc_u) * 0.125f;
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_iq2_xxs_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 66;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;
    float a0 = 0.0f, a1 = 0.0f;

    int b = 0;
    for (; b + 2 < nb; b += 3) {
        const uint8_t* p0 = wd0 + (size_t)b * 66;
        const uint8_t* p1 = wd1 + (size_t)b * 66;
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const float dy2 = __ldg(&yb0[16].ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);
        const int2 q8_2 = __ldg(reinterpret_cast<const int2*>(yb0[16].qs) + l);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float dy = (k == 0) ? dy0 : (k == 1) ? dy1 : dy2;
            const int2 q8 = (k == 0) ? q8_0 : (k == 1) ? q8_1 : q8_2;
            const uint8_t* q0 = p0 + k * 66;
            const uint8_t* q1 = p1 + k * 66;
            const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(q0)));
            const uint8_t g0_ = __ldg(q0 + g_off);
            const uint32_t ax0 = load_u32_ldg_aligned2(q0 + a1_off);
            const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(q1)));
            const uint8_t g1_ = __ldg(q1 + g_off);
            const uint32_t ax1 = load_u32_ldg_aligned2(q1 + a1_off);
            a0 += iq2xxs_dp_term(dw0, s_lo[g0_], s_hi[g0_], ax0, sign_shift, q8, dy);
            a1 += iq2xxs_dp_term(dw1, s_lo[g1_], s_hi[g1_], ax1, sign_shift, q8, dy);
        }
    }
    for (; b < nb; ++b) {
        const uint8_t* q0 = wd0 + (size_t)b * 66;
        const uint8_t* q1 = wd1 + (size_t)b * 66;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(q0)));
        const uint8_t g0_ = __ldg(q0 + g_off);
        const uint32_t ax0 = load_u32_ldg_aligned2(q0 + a1_off);
        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(q1)));
        const uint8_t g1_ = __ldg(q1 + g_off);
        const uint32_t ax1 = load_u32_ldg_aligned2(q1 + a1_off);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        a0 += iq2xxs_dp_term(dw0, s_lo[g0_], s_hi[g0_], ax0, sign_shift, q8, dy);
        a1 += iq2xxs_dp_term(dw1, s_lo[g1_], s_hi[g1_], ax1, sign_shift, q8, dy);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void k_moe6_iq2_xs_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 74;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    float acc_g = 0.0f, acc_u = 0.0f;

    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t* bg0 = wg_row + (size_t)b * 74;
        const uint8_t* bu0 = wu_row + (size_t)b * 74;
        const uint8_t* bg1 = bg0 + 74;
        const uint8_t* bu1 = bu0 + 74;

        const float dwg0 = __half2float(__ldg(reinterpret_cast<const half*>(bg0)));
        const uint16_t qg0 = __ldg(reinterpret_cast<const uint16_t*>(bg0 + 2) + lane);
        const uint8_t scg0 = __ldg(bg0 + 66 + ib32);
        const float dwu0 = __half2float(__ldg(reinterpret_cast<const half*>(bu0)));
        const uint16_t qu0 = __ldg(reinterpret_cast<const uint16_t*>(bu0 + 2) + lane);
        const uint8_t scu0 = __ldg(bu0 + 66 + ib32);

        const float dwg1 = __half2float(__ldg(reinterpret_cast<const half*>(bg1)));
        const uint16_t qg1 = __ldg(reinterpret_cast<const uint16_t*>(bg1 + 2) + lane);
        const uint8_t scg1 = __ldg(bg1 + 66 + ib32);
        const float dwu1 = __half2float(__ldg(reinterpret_cast<const half*>(bu1)));
        const uint16_t qu1 = __ldg(reinterpret_cast<const uint16_t*>(bu1 + 2) + lane);
        const uint8_t scu1 = __ldg(bu1 + 66 + ib32);

        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);

        const uint32_t ig0 = qg0 & 511u, iu0 = qu0 & 511u;
        const uint32_t ig1 = qg1 & 511u, iu1 = qu1 & 511u;
        acc_g += iq2xs_dp_term(dwg0, s_lo[ig0], s_hi[ig0], qg0, scg0, l, q8_0, dy0);
        acc_u += iq2xs_dp_term(dwu0, s_lo[iu0], s_hi[iu0], qu0, scu0, l, q8_0, dy0);
        acc_g += iq2xs_dp_term(dwg1, s_lo[ig1], s_hi[ig1], qg1, scg1, l, q8_1, dy1);
        acc_u += iq2xs_dp_term(dwu1, s_lo[iu1], s_hi[iu1], qu1, scu1, l, q8_1, dy1);
    }
    if (b < nb) {
        const uint8_t* bg0 = wg_row + (size_t)b * 74;
        const uint8_t* bu0 = wu_row + (size_t)b * 74;
        const float dwg0 = __half2float(__ldg(reinterpret_cast<const half*>(bg0)));
        const uint16_t qg0 = __ldg(reinterpret_cast<const uint16_t*>(bg0 + 2) + lane);
        const uint8_t scg0 = __ldg(bg0 + 66 + ib32);
        const float dwu0 = __half2float(__ldg(reinterpret_cast<const half*>(bu0)));
        const uint16_t qu0 = __ldg(reinterpret_cast<const uint16_t*>(bu0 + 2) + lane);
        const uint8_t scu0 = __ldg(bu0 + 66 + ib32);
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const uint32_t ig0 = qg0 & 511u, iu0 = qu0 & 511u;
        acc_g += iq2xs_dp_term(dwg0, s_lo[ig0], s_hi[ig0], qg0, scg0, l, q8_0, dy0);
        acc_u += iq2xs_dp_term(dwu0, s_lo[iu0], s_hi[iu0], qu0, scu0, l, q8_0, dy0);
    }

    const float g = warp_reduce_sum(acc_g) * 0.125f;
    const float u = warp_reduce_sum(acc_u) * 0.125f;
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_iq2_xs_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 74;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    float a0 = 0.0f, a1 = 0.0f;

    int b = 0;
    for (; b + 2 < nb; b += 3) {
        const uint8_t* p0 = wd0 + (size_t)b * 74;
        const uint8_t* p1 = wd1 + (size_t)b * 74;
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const float dy2 = __ldg(&yb0[16].ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);
        const int2 q8_2 = __ldg(reinterpret_cast<const int2*>(yb0[16].qs) + l);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float dy = (k == 0) ? dy0 : (k == 1) ? dy1 : dy2;
            const int2 q8 = (k == 0) ? q8_0 : (k == 1) ? q8_1 : q8_2;
            const uint8_t* b0 = p0 + k * 74;
            const uint8_t* b1 = p1 + k * 74;
            const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(b0)));
            const uint16_t q0_ = __ldg(reinterpret_cast<const uint16_t*>(b0 + 2) + lane);
            const uint8_t sc0 = __ldg(b0 + 66 + ib32);
            const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(b1)));
            const uint16_t q1_ = __ldg(reinterpret_cast<const uint16_t*>(b1 + 2) + lane);
            const uint8_t sc1 = __ldg(b1 + 66 + ib32);
            const uint32_t i0 = q0_ & 511u, i1 = q1_ & 511u;
            a0 += iq2xs_dp_term(dw0, s_lo[i0], s_hi[i0], q0_, sc0, l, q8, dy);
            a1 += iq2xs_dp_term(dw1, s_lo[i1], s_hi[i1], q1_, sc1, l, q8, dy);
        }
    }
    for (; b < nb; ++b) {
        const uint8_t* b0 = wd0 + (size_t)b * 74;
        const uint8_t* b1 = wd1 + (size_t)b * 74;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(b0)));
        const uint16_t q0_ = __ldg(reinterpret_cast<const uint16_t*>(b0 + 2) + lane);
        const uint8_t sc0 = __ldg(b0 + 66 + ib32);
        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(b1)));
        const uint16_t q1_ = __ldg(reinterpret_cast<const uint16_t*>(b1 + 2) + lane);
        const uint8_t sc1 = __ldg(b1 + 66 + ib32);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        const uint32_t i0 = q0_ & 511u, i1 = q1_ & 511u;
        a0 += iq2xs_dp_term(dw0, s_lo[i0], s_hi[i0], q0_, sc0, l, q8, dy);
        a1 += iq2xs_dp_term(dw1, s_lo[i1], s_hi[i1], q1_, sc1, l, q8, dy);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 16 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= ff_exp) return;
    const bool has1 = (n0 + 1) < ff_exp;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 56;
    const uint8_t* wg0 = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n0 * row_bytes;
    const uint8_t* wu0 = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n0 * row_bytes;
    const uint8_t* wg1 = has1 ? (wg0 + row_bytes) : wg0;
    const uint8_t* wu1 = has1 ? (wu0 + row_bytes) : wu0;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 56;
        const uint8_t* bg0 = wg0 + boff;
        const uint8_t* bu0 = wu0 + boff;
        const uint8_t* bg1 = wg1 + boff;
        const uint8_t* bu1 = wu1 + boff;

        const uint2 scg0 = __ldg(reinterpret_cast<const uint2*>(bg0 + 48));
        const uint8_t qsg0 = __ldg(bg0 + lane), qhg0 = __ldg(bg0 + qh_off);
        const uint2 scu0 = __ldg(reinterpret_cast<const uint2*>(bu0 + 48));
        const uint8_t qsu0 = __ldg(bu0 + lane), qhu0 = __ldg(bu0 + qh_off);
        const uint2 scg1 = __ldg(reinterpret_cast<const uint2*>(bg1 + 48));
        const uint8_t qsg1 = __ldg(bg1 + lane), qhg1 = __ldg(bg1 + qh_off);
        const uint2 scu1 = __ldg(reinterpret_cast<const uint2*>(bu1 + 48));
        const uint8_t qsu1 = __ldg(bu1 + lane), qhu1 = __ldg(bu1 + qh_off);

        const block_q8_1_dsv* yb = y_row + b * 8 + ib;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));

        const uint32_t ig0 = (uint32_t)qsg0 | (((uint32_t)qhg0 << qh_shift) & 0x700u);
        const uint32_t iu0 = (uint32_t)qsu0 | (((uint32_t)qhu0 << qh_shift) & 0x700u);
        const uint32_t ig1 = (uint32_t)qsg1 | (((uint32_t)qhg1 << qh_shift) & 0x700u);
        const uint32_t iu1 = (uint32_t)qsu1 | (((uint32_t)qhu1 << qh_shift) & 0x700u);

        ag0 += iq1m_dp_term(scg0, qhg0, s_lo[ig0], s_hi[ig0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
        au0 += iq1m_dp_term(scu0, qhu0, s_lo[iu0], s_hi[iu0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
        ag1 += iq1m_dp_term(scg1, qhg1, s_lo[ig1], s_hi[ig1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
        au1 += iq1m_dp_term(scu1, qhu1, s_lo[iu1], s_hi[iu1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
    }

    const float g0v = warp_reduce_sum(ag0) * 0.125f;
    const float u0v = warp_reduce_sum(au0) * 0.125f;
    const float g1v = warp_reduce_sum(ag1) * 0.125f;
    const float u1v = warp_reduce_sum(au1) * 0.125f;
    if (lane == 0) {
        const float silu0 = fminf(g0v / (1.0f + expf(-g0v)), clamp);
        const float uc0 = fminf(fmaxf(u0v, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n0] = silu0 * uc0;
        if (has1) {
            const float silu1 = fminf(g1v / (1.0f + expf(-g1v)), clamp);
            const float uc1 = fminf(fmaxf(u1v, -clamp), clamp);
            mid_f32[(size_t)h * ff_exp + n0 + 1] = silu1 * uc1;
        }
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 16 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;
    float a0 = 0.0f, a1 = 0.0f;

    int b = 0;
    for (; b + 2 < nb; b += 3) {
        const uint8_t* p0 = wd0 + (size_t)b * 56;
        const uint8_t* p1 = wd1 + (size_t)b * 56;
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib;
        const float dy0 = __ldg(&yb0->ds.x);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const float dy2 = __ldg(&yb0[16].ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);
        const int2 q8_2 = __ldg(reinterpret_cast<const int2*>(yb0[16].qs) + l);
        const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));
        const int sq1 = __dp4a(0x01010101, q8_1.x, __dp4a(0x01010101, q8_1.y, 0));
        const int sq2 = __dp4a(0x01010101, q8_2.x, __dp4a(0x01010101, q8_2.y, 0));
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float dy = (k == 0) ? dy0 : (k == 1) ? dy1 : dy2;
            const int2 q8 = (k == 0) ? q8_0 : (k == 1) ? q8_1 : q8_2;
            const int sq = (k == 0) ? sq0 : (k == 1) ? sq1 : sq2;
            const uint8_t* q0 = p0 + k * 56;
            const uint8_t* q1 = p1 + k * 56;
            const uint2 sc0 = __ldg(reinterpret_cast<const uint2*>(q0 + 48));
            const uint8_t qs0 = __ldg(q0 + lane), qh0 = __ldg(q0 + qh_off);
            const uint2 sc1 = __ldg(reinterpret_cast<const uint2*>(q1 + 48));
            const uint8_t qs1 = __ldg(q1 + lane), qh1 = __ldg(q1 + qh_off);
            const uint32_t i0 = (uint32_t)qs0 | (((uint32_t)qh0 << qh_shift) & 0x700u);
            const uint32_t i1 = (uint32_t)qs1 | (((uint32_t)qh1 << qh_shift) & 0x700u);
            a0 += iq1m_dp_term(sc0, qh0, s_lo[i0], s_hi[i0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
            a1 += iq1m_dp_term(sc1, qh1, s_lo[i1], s_hi[i1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
        }
    }
    for (; b < nb; ++b) {
        const uint8_t* q0 = wd0 + (size_t)b * 56;
        const uint8_t* q1 = wd1 + (size_t)b * 56;
        const uint2 sc0 = __ldg(reinterpret_cast<const uint2*>(q0 + 48));
        const uint8_t qs0 = __ldg(q0 + lane), qh0 = __ldg(q0 + qh_off);
        const uint2 sc1 = __ldg(reinterpret_cast<const uint2*>(q1 + 48));
        const uint8_t qs1 = __ldg(q1 + lane), qh1 = __ldg(q1 + qh_off);
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));
        const uint32_t i0 = (uint32_t)qs0 | (((uint32_t)qh0 << qh_shift) & 0x700u);
        const uint32_t i1 = (uint32_t)qs1 | (((uint32_t)qh1 << qh_shift) & 0x700u);
        a0 += iq1m_dp_term(sc0, qh0, s_lo[i0], s_hi[i0], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
        a1 += iq1m_dp_term(sc1, qh1, s_lo[i1], s_hi[i1], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t saved_lo = (warp == 0) ? s_lo[lane] : 0u;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk32 = tile - h * n_tiles_h;
        const int n0 = blk32 * 32 + warp * 2;
        const bool has0 = n0 < ff_exp;
        const bool has1 = (n0 + 1) < ff_exp;

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        if (has0) {
            const uint8_t* wg0 = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n0 * row_bytes;
            const uint8_t* wu0 = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n0 * row_bytes;
            const uint8_t* wg1 = has1 ? (wg0 + row_bytes) : wg0;
            const uint8_t* wu1 = has1 ? (wu0 + row_bytes) : wu0;

            for (int b = 0; b < nb; ++b) {
                const size_t boff = (size_t)b * 56;
                const uint8_t* bg0 = wg0 + boff;
                const uint8_t* bu0 = wu0 + boff;
                const uint8_t* bg1 = wg1 + boff;
                const uint8_t* bu1 = wu1 + boff;

                const uint2 scg0 = __ldg(reinterpret_cast<const uint2*>(bg0 + 48));
                const uint8_t qsg0 = __ldg(bg0 + lane), qhg0 = __ldg(bg0 + qh_off);
                const uint2 scu0 = __ldg(reinterpret_cast<const uint2*>(bu0 + 48));
                const uint8_t qsu0 = __ldg(bu0 + lane), qhu0 = __ldg(bu0 + qh_off);
                const uint2 scg1 = __ldg(reinterpret_cast<const uint2*>(bg1 + 48));
                const uint8_t qsg1 = __ldg(bg1 + lane), qhg1 = __ldg(bg1 + qh_off);
                const uint2 scu1 = __ldg(reinterpret_cast<const uint2*>(bu1 + 48));
                const uint8_t qsu1 = __ldg(bu1 + lane), qhu1 = __ldg(bu1 + qh_off);

                const block_q8_1_dsv* yb = y_row + b * 8 + ib;
                const float dy = __ldg(&yb->ds.x);
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));

                const uint32_t ig0 = (uint32_t)qsg0 | (((uint32_t)qhg0 << qh_shift) & 0x700u);
                const uint32_t iu0 = (uint32_t)qsu0 | (((uint32_t)qhu0 << qh_shift) & 0x700u);
                const uint32_t ig1 = (uint32_t)qsg1 | (((uint32_t)qhg1 << qh_shift) & 0x700u);
                const uint32_t iu1 = (uint32_t)qsu1 | (((uint32_t)qhu1 << qh_shift) & 0x700u);

                ag0 += iq1m_dp8_term(scg0, qhg0, s_lo[ig0], s_hi[ig0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
                au0 += iq1m_dp8_term(scu0, qhu0, s_lo[iu0], s_hi[iu0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
                ag1 += iq1m_dp8_term(scg1, qhg1, s_lo[ig1], s_hi[ig1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
                au1 += iq1m_dp8_term(scu1, qhu1, s_lo[iu1], s_hi[iu1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
            }
        }

        const float g0v = warp_reduce_sum(ag0) * 0.125f;
        const float u0v = warp_reduce_sum(au0) * 0.125f;
        const float g1v = warp_reduce_sum(ag1) * 0.125f;
        const float u1v = warp_reduce_sum(au1) * 0.125f;

        __syncthreads();
        if (lane == 0) {
            const float silu0 = fminf(g0v / (1.0f + expf(-g0v)), clamp);
            const float uc0 = fminf(fmaxf(u0v, -clamp), clamp);
            s_lo[warp * 2] = __float_as_uint(has0 ? (silu0 * uc0) : 0.0f);
            const float silu1 = fminf(g1v / (1.0f + expf(-g1v)), clamp);
            const float uc1 = fminf(fmaxf(u1v, -clamp), clamp);
            s_lo[warp * 2 + 1] = __float_as_uint(has1 ? (silu1 * uc1) : 0.0f);
        }
        __syncthreads();
        if (warp == 0) {
            const float v = __uint_as_float(s_lo[lane]);
            s_lo[lane] = saved_lo;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1) + (size_t)h * n_tiles_h + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_down_add_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_n = (N + 63) >> 6;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int blk_n = tile - h * n_tiles_n;
        const int n0 = (blk_n * 16 + warp) * 4;
        if (n0 >= N) continue;
        const bool has1 = (n0 + 1) < N;
        const bool has2 = (n0 + 2) < N;
        const bool has3 = (n0 + 3) < N;

        const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
        const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
        const uint8_t* wd2 = has2 ? (wd0 + 2 * row_bytes) : wd0;
        const uint8_t* wd3 = has3 ? (wd0 + 3 * row_bytes) : wd0;
        const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 56;
            const block_q8_1_dsv* yb0 = y_row + b * 8 + ib;
            const float dy0 = __ldg(&yb0->ds.x);
            const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
            const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));

            {
                const uint8_t* q0 = wd0 + boff;
                const uint8_t* q1 = wd1 + boff;
                const uint2 sc0 = __ldg(reinterpret_cast<const uint2*>(q0 + 48));
                const uint8_t qs0 = __ldg(q0 + lane), qh0 = __ldg(q0 + qh_off);
                const uint2 sc1 = __ldg(reinterpret_cast<const uint2*>(q1 + 48));
                const uint8_t qs1 = __ldg(q1 + lane), qh1 = __ldg(q1 + qh_off);
                const uint32_t i0 = (uint32_t)qs0 | (((uint32_t)qh0 << qh_shift) & 0x700u);
                const uint32_t i1 = (uint32_t)qs1 | (((uint32_t)qh1 << qh_shift) & 0x700u);
                a0 += iq1m_dp8_term(sc0, qh0, s_lo[i0], s_hi[i0], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
                a1 += iq1m_dp8_term(sc1, qh1, s_lo[i1], s_hi[i1], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
            }
            {
                const uint8_t* q2 = wd2 + boff;
                const uint8_t* q3 = wd3 + boff;
                const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(q2 + 48));
                const uint8_t qs2 = __ldg(q2 + lane), qh2 = __ldg(q2 + qh_off);
                const uint2 sc3 = __ldg(reinterpret_cast<const uint2*>(q3 + 48));
                const uint8_t qs3 = __ldg(q3 + lane), qh3 = __ldg(q3 + qh_off);
                const uint32_t i2 = (uint32_t)qs2 | (((uint32_t)qh2 << qh_shift) & 0x700u);
                const uint32_t i3 = (uint32_t)qs3 | (((uint32_t)qh3 << qh_shift) & 0x700u);
                a2 += iq1m_dp8_term(sc2, qh2, s_lo[i2], s_hi[i2], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
                a3 += iq1m_dp8_term(sc3, qh3, s_lo[i3], s_hi[i3], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
            }
        }

        const float t0 = warp_reduce_sum(a0) * wt;
        const float t1 = warp_reduce_sum(a1) * wt;
        const float t2 = warp_reduce_sum(a2) * wt;
        const float t3 = warp_reduce_sum(a3) * wt;
        if (lane == 0) {
            float* out_h = tmp_down + (size_t)h * N;
            if (has3 && ((N & 3) == 0)) {
                *reinterpret_cast<float4*>(out_h + n0) = make_float4(t0, t1, t2, t3);
            } else {
                out_h[n0] = t0;
                if (has1) out_h[n0 + 1] = t1;
                if (has2) out_h[n0 + 2] = t2;
                if (has3) out_h[n0 + 3] = t3;
            }
        }
    }
}

__global__ void k_moe6_reduce_add(
    float* __restrict__ dst_cur,
    const float* __restrict__ tmp_down,
    int n_hits, int N
) {
    const int n4 = N >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    float4* d4 = reinterpret_cast<float4*>(dst_cur);
    const float4* t4 = reinterpret_cast<const float4*>(tmp_down);
    float4 acc = d4[idx];
    for (int h = 0; h < n_hits; ++h) {
        const float4 v = __ldg(t4 + (size_t)h * n4 + idx);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    d4[idx] = acc;
}

struct __align__(16) MoeGroupDesc {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t down_ptr;
    int32_t  m_cnt;
    int32_t  mid_base;
    int32_t  tok_ids[4];
    float    weights[4];
};

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq1_m_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    __shared__ float s_mid[4][32];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 1024) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_e;
        const int blk32 = tile - di * n_tiles_e;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int n = blk32 * 32 + warp;

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (n < ff_exp) {
            const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->gate_ptr)) + (size_t)n * row_bytes;
            const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr)) + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bg = wg_row + (size_t)b * 56;
                const uint8_t* bu = wu_row + (size_t)b * 56;

                const uint2 scg = __ldg(reinterpret_cast<const uint2*>(bg + 48));
                const uint16_t sug = (uint16_t)(((scg.x >> 12) & 0x000fu) | ((scg.x >> 24) & 0x00f0u) | ((scg.y >> 4) & 0x0f00u) | ((scg.y >> 16) & 0xf000u));
                const float dwg_ls = __half2float(__ushort_as_half(sug)) * (float)(2u * (((sc_hi ? scg.y : scg.x) >> shift_sc) & 7u) + 1u);
                const uint8_t qsg = __ldg(bg + lane), qhg = __ldg(bg + qh_off);
                const uint32_t ig = (uint32_t)qsg | (((uint32_t)qhg << qh_shift) & 0x700u);
                const bool negg = (qhg & delta_mask) != 0;
                const int wg_lo = iq1m_g8_apply_delta(s_lo[ig], negg);
                const int wg_hi = iq1m_g8_apply_delta(s_hi[ig], negg);

                const uint2 scu = __ldg(reinterpret_cast<const uint2*>(bu + 48));
                const uint16_t suu = (uint16_t)(((scu.x >> 12) & 0x000fu) | ((scu.x >> 24) & 0x00f0u) | ((scu.y >> 4) & 0x0f00u) | ((scu.y >> 16) & 0xf000u));
                const float dwu_ls = __half2float(__ushort_as_half(suu)) * (float)(2u * (((sc_hi ? scu.y : scu.x) >> shift_sc) & 7u) + 1u);
                const uint8_t qsu = __ldg(bu + lane), qhu = __ldg(bu + qh_off);
                const uint32_t iu = (uint32_t)qsu | (((uint32_t)qhu << qh_shift) & 0x700u);
                const bool negu = (qhu & delta_mask) != 0;
                const int wu_lo = iq1m_g8_apply_delta(s_lo[iu], negu);
                const int wu_hi = iq1m_g8_apply_delta(s_hi[iu], negu);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib;
                        const float dy = __ldg(&yb->ds.x);
                        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                        ag[m] += (dwg_ls * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
                        au[m] += (dwu_ls * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]) * 0.125f;
                const float u = warp_reduce_sum(au[m]) * 0.125f;
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp] = (n < ff_exp) ? (silu * uc) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (warp < m_cnt) {
            const float v = s_mid[warp][lane];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(mid_base + warp) * n_tiles_e + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 2) k_moe_grouped_iq1_m_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq1s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_n = (N + 15) >> 4;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 16 + warp;
        if (n >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd + (size_t)b * 56;
            const uint2 sc = __ldg(reinterpret_cast<const uint2*>(blk + 48));
            const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) | ((sc.y >> 4) & 0x0f00u) | ((sc.y >> 16) & 0xf000u));
            const float dw_ls = __half2float(__ushort_as_half(su16)) * (float)(2u * (((sc_hi ? sc.y : sc.x) >> shift_sc) & 7u) + 1u);
            const uint8_t qsv = __ldg(blk + lane), qhv = __ldg(blk + qh_off);
            const uint32_t idx = (uint32_t)qsv | (((uint32_t)qhv << qh_shift) & 0x700u);
            const bool neg = (qhv & delta_mask) != 0;
            const int w_lo = iq1m_g8_apply_delta(s_lo[idx], neg);
            const int w_hi = iq1m_g8_apply_delta(s_hi[idx], neg);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib;
                    const float dy = __ldg(&yb->ds.x);
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                    acc[m] += (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = warp_reduce_sum(acc[m]) * (0.125f * __ldg(&dp->weights[m]));
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq2_xxs_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    __shared__ float s_mid[4][32];
    if (threadIdx.x < 256) {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_lo[threadIdx.x] = (uint32_t)ge;
        s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 66;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_e;
        const int blk32 = tile - di * n_tiles_e;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int n = blk32 * 32 + warp;

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (n < ff_exp) {
            const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->gate_ptr)) + (size_t)n * row_bytes;
            const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr)) + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bg = wg_row + (size_t)b * 66;
                const uint8_t* bu = wu_row + (size_t)b * 66;

                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
                const uint8_t gg = __ldg(bg + g_off);
                const uint32_t a1g = load_u32_ldg_aligned2(bg + a1_off);
                const uint32_t sg = parity_sign8((a1g >> sign_shift) & 127u);
                const float dwg_ls = dwg * (float)(2u * (a1g >> 28) + 1u);
                const int wg_lo = apply_sign4_i8(s_lo[gg], sg & 0x0fu);
                const int wg_hi = apply_sign4_i8(s_hi[gg], (sg >> 4) & 0x0fu);

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
                const uint8_t gu = __ldg(bu + g_off);
                const uint32_t a1u = load_u32_ldg_aligned2(bu + a1_off);
                const uint32_t su = parity_sign8((a1u >> sign_shift) & 127u);
                const float dwu_ls = dwu * (float)(2u * (a1u >> 28) + 1u);
                const int wu_lo = apply_sign4_i8(s_lo[gu], su & 0x0fu);
                const int wu_hi = apply_sign4_i8(s_hi[gu], (su >> 4) & 0x0fu);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib32;
                        const float dy = __ldg(&yb->ds.x);
                        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                        ag[m] += (dwg_ls * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
                        au[m] += (dwu_ls * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]) * 0.125f;
                const float u = warp_reduce_sum(au[m]) * 0.125f;
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp] = (n < ff_exp) ? (silu * uc) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (warp < m_cnt) {
            const float v = s_mid[warp][lane];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(mid_base + warp) * n_tiles_e + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void k_moe_grouped_iq2_xxs_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 66;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + warp;
        if (n >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd + (size_t)b * 66;
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
            const uint8_t gidx = __ldg(blk + g_off);
            const uint32_t a1 = load_u32_ldg_aligned2(blk + a1_off);
            const uint32_t s = parity_sign8((a1 >> sign_shift) & 127u);
            const float dw_ls = dw * (float)(2u * (a1 >> 28) + 1u);
            const int w_lo = apply_sign4_i8(s_lo[gidx], s & 0x0fu);
            const int w_hi = apply_sign4_i8(s_hi[gidx], (s >> 4) & 0x0fu);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib32;
                    const float dy = __ldg(&yb->ds.x);
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                    acc[m] += (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = warp_reduce_sum(acc[m]) * (0.125f * __ldg(&dp->weights[m]));
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq2_xs_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    __shared__ float s_mid[4][32];
    if (threadIdx.x < 512) {
        const uint64_t ge = __ldg(iq2xs_grid + threadIdx.x);
        s_lo[threadIdx.x] = (uint32_t)ge;
        s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 74;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_e;
        const int blk32 = tile - di * n_tiles_e;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int n = blk32 * 32 + warp;

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (n < ff_exp) {
            const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->gate_ptr)) + (size_t)n * row_bytes;
            const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr)) + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bg = wg_row + (size_t)b * 74;
                const uint8_t* bu = wu_row + (size_t)b * 74;

                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
                const uint16_t qg = __ldg(reinterpret_cast<const uint16_t*>(bg + 2) + lane);
                const uint8_t scg = __ldg(bg + 66 + ib32);
                const uint32_t ig = qg & 511u;
                const uint32_t sg = parity_sign8(qg >> 9);
                const float dwg_ls = dwg * (float)(2u * ((l < 2) ? (scg & 0x0fu) : (scg >> 4)) + 1u);
                const int wg_lo = apply_sign4_i8(s_lo[ig], sg & 0x0fu);
                const int wg_hi = apply_sign4_i8(s_hi[ig], (sg >> 4) & 0x0fu);

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
                const uint16_t qu = __ldg(reinterpret_cast<const uint16_t*>(bu + 2) + lane);
                const uint8_t scu = __ldg(bu + 66 + ib32);
                const uint32_t iu = qu & 511u;
                const uint32_t su = parity_sign8(qu >> 9);
                const float dwu_ls = dwu * (float)(2u * ((l < 2) ? (scu & 0x0fu) : (scu >> 4)) + 1u);
                const int wu_lo = apply_sign4_i8(s_lo[iu], su & 0x0fu);
                const int wu_hi = apply_sign4_i8(s_hi[iu], (su >> 4) & 0x0fu);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib32;
                        const float dy = __ldg(&yb->ds.x);
                        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                        ag[m] += (dwg_ls * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
                        au[m] += (dwu_ls * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]) * 0.125f;
                const float u = warp_reduce_sum(au[m]) * 0.125f;
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp] = (n < ff_exp) ? (silu * uc) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (warp < m_cnt) {
            const float v = s_mid[warp][lane];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(mid_base + warp) * n_tiles_e + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void k_moe_grouped_iq2_xs_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 74;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + warp;
        if (n >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd + (size_t)b * 74;
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
            const uint16_t q = __ldg(reinterpret_cast<const uint16_t*>(blk + 2) + lane);
            const uint8_t sc = __ldg(blk + 66 + ib32);
            const uint32_t idx = q & 511u;
            const uint32_t s = parity_sign8(q >> 9);
            const float dw_ls = dw * (float)(2u * ((l < 2) ? (sc & 0x0fu) : (sc >> 4)) + 1u);
            const int w_lo = apply_sign4_i8(s_lo[idx], s & 0x0fu);
            const int w_hi = apply_sign4_i8(s_hi[idx], (s >> 4) & 0x0fu);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib32;
                    const float dy = __ldg(&yb->ds.x);
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                    acc[m] += (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = warp_reduce_sum(acc[m]) * (0.125f * __ldg(&dp->weights[m]));
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

#undef PICK6

__global__ void k_dequant_iq2_xxs_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xxs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    __shared__ uint8_t s_ksigns[128];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 66;
    const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk))) * 0.25f;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t gidx = __ldg(blk + 2 + ib32 * 8 + l);
    const uint32_t aux1 = load_u32_ldg_aligned2(blk + 6 + ib32 * 8);
    const uint32_t g_lo = s_lo[gidx];
    const uint32_t g_hi = s_hi[gidx];
    const uint8_t signs = s_ksigns[(aux1 >> (7 * l)) & 127u];
    const float db = d_w * (0.5f + (float)(aux1 >> 28));

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn((float)(g_lo & 0xffu) * ((signs & 1u) ? -db : db), (float)((g_lo >> 8) & 0xffu) * ((signs & 2u) ? -db : db));
    p[1] = __floats2half2_rn((float)((g_lo >> 16) & 0xffu) * ((signs & 4u) ? -db : db), (float)((g_lo >> 24) & 0xffu) * ((signs & 8u) ? -db : db));
    p[2] = __floats2half2_rn((float)(g_hi & 0xffu) * ((signs & 16u) ? -db : db), (float)((g_hi >> 8) & 0xffu) * ((signs & 32u) ? -db : db));
    p[3] = __floats2half2_rn((float)((g_hi >> 16) & 0xffu) * ((signs & 64u) ? -db : db), (float)((g_hi >> 24) & 0xffu) * ((signs & 128u) ? -db : db));
    __half* out = dst + (size_t)blk_idx * 256 + ib32 * 32 + l * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void k_dequant_iq2_xs_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    __shared__ uint8_t s_ksigns[128];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 74;
    const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk))) * 0.25f;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint16_t q = __ldg(reinterpret_cast<const uint16_t*>(blk + 2) + lane);
    const uint32_t gidx = q & 511u;
    const uint32_t g_lo = s_lo[gidx];
    const uint32_t g_hi = s_hi[gidx];
    const uint8_t signs = s_ksigns[q >> 9];
    const uint8_t sc_b = __ldg(blk + 66 + ib32);
    const float db = d_w * (0.5f + (float)((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)));

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn((float)(g_lo & 0xffu) * ((signs & 1u) ? -db : db), (float)((g_lo >> 8) & 0xffu) * ((signs & 2u) ? -db : db));
    p[1] = __floats2half2_rn((float)((g_lo >> 16) & 0xffu) * ((signs & 4u) ? -db : db), (float)((g_lo >> 24) & 0xffu) * ((signs & 8u) ? -db : db));
    p[2] = __floats2half2_rn((float)(g_hi & 0xffu) * ((signs & 16u) ? -db : db), (float)((g_hi >> 8) & 0xffu) * ((signs & 32u) ? -db : db));
    p[3] = __floats2half2_rn((float)((g_hi >> 16) & 0xffu) * ((signs & 64u) ? -db : db), (float)((g_hi >> 24) & 0xffu) * ((signs & 128u) ? -db : db));
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void __launch_bounds__(512, 2) k_dequant_iq1_m_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq1s_grid,
    int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 16 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 56;
    const uint2 sc = __ldg(reinterpret_cast<const uint2*>(blk + 48));
    const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) | ((sc.y >> 4) & 0x0f00u) | ((sc.y >> 16) & 0xf000u));
    const float d_w = __half2float(__ushort_as_half(su16));

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const uint8_t qs_v = __ldg(blk + lane);
    const uint8_t qh_v = __ldg(blk + qh_off);
    const uint32_t g_idx = (l & 1) == 0
        ? ((uint32_t)qs_v | (((uint32_t)qh_v << 8) & 0x700u))
        : ((uint32_t)qs_v | (((uint32_t)qh_v << 4) & 0x700u));
    const uint32_t g_lo = s_lo[g_idx];
    const uint32_t g_hi = s_hi[g_idx];
    const float delta = ((l & 1) == 0 ? ((qh_v & 0x08u) != 0) : ((qh_v & 0x80u) != 0)) ? -0.125f : 0.125f;
    const uint32_t sc_word = (ib & 4) ? sc.y : sc.x;
    const float dl = d_w * (float)(2u * ((sc_word >> shift_sc) & 7u) + 1u);

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(dl * ((float)(int8_t)(g_lo & 0xffu) + delta), dl * ((float)(int8_t)((g_lo >> 8) & 0xffu) + delta));
    p[1] = __floats2half2_rn(dl * ((float)(int8_t)((g_lo >> 16) & 0xffu) + delta), dl * ((float)(int8_t)((g_lo >> 24) & 0xffu) + delta));
    p[2] = __floats2half2_rn(dl * ((float)(int8_t)(g_hi & 0xffu) + delta), dl * ((float)(int8_t)((g_hi >> 8) & 0xffu) + delta));
    p[3] = __floats2half2_rn(dl * ((float)(int8_t)((g_hi >> 16) & 0xffu) + delta), dl * ((float)(int8_t)((g_hi >> 24) & 0xffu) + delta));
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void k_gather_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ row_idxs,
    int m, int dim
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)m * dim4;
    if (idx >= total) return;
    const int row = (int)(idx / dim4);
    const int col4 = (int)(idx - (size_t)row * dim4);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    d4[idx] = __ldg(s4 + (size_t)row_idxs[row] * dim4 + col4);
}

__global__ void k_gather_rows_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    const int32_t* __restrict__ row_idxs,
    int m, int dim
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)m * dim4;
    if (idx >= total) return;
    const int row = (int)(idx / dim4);
    const int col4 = (int)(idx - (size_t)row * dim4);
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + (size_t)row_idxs[row] * dim4 + col4);
    const __half2 h01 = __floats2half2_rn(v.x, v.y);
    const __half2 h23 = __floats2half2_rn(v.z, v.w);
    uint2 pack;
    pack.x = *reinterpret_cast<const uint32_t*>(&h01);
    pack.y = *reinterpret_cast<const uint32_t*>(&h23);
    reinterpret_cast<uint2*>(dst)[idx] = pack;
}

__global__ void k_weighted_add_rows(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const int32_t* __restrict__ tok_idxs,
    const float* __restrict__ weights,
    int m, int dim
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)m * dim4;
    if (idx >= total) return;
    const int row = (int)(idx / dim4);
    const int col4 = (int)(idx - (size_t)row * dim4);
    const float w = weights[row];
    const float4 s = reinterpret_cast<const float4*>(src)[idx];
    float4* d4 = reinterpret_cast<float4*>(dst) + (size_t)tok_idxs[row] * dim4 + col4;
    float4 cur = *d4;
    cur.x += w * s.x;
    cur.y += w * s.y;
    cur.z += w * s.z;
    cur.w += w * s.w;
    *d4 = cur;
}

__device__ __forceinline__ uint32_t pack_f32x2_to_h2_u32(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    const uint16_t lo = __half_as_ushort(__low2half(h2));
    const uint16_t hi = __half_as_ushort(__high2half(h2));
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}

__device__ __forceinline__ uint32_t pack_h16x2_to_u32(__half a, __half b) {
    const uint16_t lo = __half_as_ushort(a);
    const uint16_t hi = __half_as_ushort(b);
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}

__global__ void k_dequant_q8_0_soa_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int row_off, int N_total, int n_sub, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 5;
    if ((size_t)blk_idx >= (size_t)n_sub * (size_t)nb) return;

    const size_t total_blks = (size_t)N_total * (size_t)nb;
    const size_t src_blk = (size_t)row_off * (size_t)nb + (size_t)blk_idx;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(W);
    const __half* d_base = reinterpret_cast<const __half*>(W + total_blks * 32);
    const float d = __half2float(__ldg(d_base + src_blk));
    const int8_t q = __ldg(qs_base + src_blk * 32 + lane);
    dst[(size_t)blk_idx * 32 + lane] = __float2half(d * (float)q);
}

__global__ void k_gemv_q8_0_soa_f32(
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
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int8_t* qs_row = reinterpret_cast<const int8_t*>(W) + (size_t)n * (size_t)nb * 32;
    const __half* d_row = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n * nb;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = __half2float(__ldg(d_row + b));
        const int8_t q = __ldg(qs_row + (size_t)b * 32 + lane);
        acc += (d * (float)q) * __ldg(x_row + b * 32 + lane);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_gemv_q8_0_soa_q8_1_m1_sk2(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 1;
    const int w_in_row = warp & 1;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc = 0.0f;
    if (n < N) {
        const int nb = K >> 5;
        const size_t total_blks = (size_t)N * (size_t)nb;
        const int4* qs_row4 = reinterpret_cast<const int4*>(W + (size_t)n * (size_t)nb * 32);
        const __half* d_row = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n * nb;
        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

        const int b_off = lane >> 1;
        const int half_b = lane & 1;
        for (int b = w_in_row * 16 + b_off; b < nb; b += 32) {
            const int4 w16 = __ldg(qs_row4 + b * 2 + half_b);
            const float dw = __half2float(__ldg(d_row + b));
            const block_q8_1_dsv* yb = y_base + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp = __dp4a(w16.x, y_lo.x, __dp4a(w16.y, y_lo.y, __dp4a(w16.z, y_hi.x, __dp4a(w16.w, y_hi.y, 0))));
            acc += (dw * dy) * (float)dp;
        }
        acc = warp_reduce_sum(acc);
    }
    if (lane == 0) smem[row_in_blk][w_in_row] = acc;
    __syncthreads();
    if (w_in_row == 0 && lane == 0 && n < N) {
        Y[n] = smem[row_in_blk][0] + smem[row_in_blk][1];
    }
}

__global__ void k_gemv_q8_0_soa_q8_1_m1_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int4* qs0 = reinterpret_cast<const int4*>(W + (size_t)n0 * (size_t)nb * 32);
    const int4* qs1 = has1 ? (qs0 + (size_t)nb * 2) : qs0;
    const __half* d0 = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n0 * nb;
    const __half* d1 = has1 ? (d0 + nb) : d0;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = b_off; b < nb; b += 16) {
        const block_q8_1_dsv* yb = y_base + b;
        const float dy = __ldg(&yb->ds.x);
        const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
        const int2 y_lo = __ldg(y2);
        const int2 y_hi = __ldg(y2 + 1);

        const int4 w0 = __ldg(qs0 + b * 2 + half_b);
        const int4 w1 = __ldg(qs1 + b * 2 + half_b);
        const float2 dw01 = __half22float2(__halves2half2(__ldg(d0 + b), __ldg(d1 + b)));
        const int dp0 = __dp4a(w0.x, y_lo.x, __dp4a(w0.y, y_lo.y, __dp4a(w0.z, y_hi.x, __dp4a(w0.w, y_hi.y, 0))));
        const int dp1 = __dp4a(w1.x, y_lo.x, __dp4a(w1.y, y_lo.y, __dp4a(w1.z, y_hi.x, __dp4a(w1.w, y_hi.y, 0))));
        acc0 += (dw01.x * dy) * (float)dp0;
        acc1 += (dw01.y * dy) * (float)dp1;
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = acc0;
        if (has1) Y[n0 + 1] = acc1;
    }
}

__global__ void k_gemv_q8_0_soa_pair_m1(
    const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ W2,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y1,
    float* __restrict__ Y2,
    int N1, int N2, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N1 + N2) return;

    const bool is_w1 = (row < N1);
    const int n = is_w1 ? row : (row - N1);
    const int N_sel = is_w1 ? N1 : N2;
    const uint8_t* W = is_w1 ? W1 : W2;
    float* Y = is_w1 ? Y1 : Y2;

    const int nb = K >> 5;
    const size_t total_blks = (size_t)N_sel * (size_t)nb;
    const int4* qs_row4 = reinterpret_cast<const int4*>(W + (size_t)n * (size_t)nb * 32);
    const __half* d_row = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n * nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;
    float acc = 0.0f;
    for (int b = b_off; b < nb; b += 16) {
        const int4 w16 = __ldg(qs_row4 + b * 2 + half_b);
        const float dw = __half2float(__ldg(d_row + b));
        const block_q8_1_dsv* yb = y_base + b;
        const float dy = __ldg(&yb->ds.x);
        const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
        const int2 y_lo = __ldg(y2);
        const int2 y_hi = __ldg(y2 + 1);
        const int dp = __dp4a(w16.x, y_lo.x, __dp4a(w16.y, y_lo.y, __dp4a(w16.z, y_hi.x, __dp4a(w16.w, y_hi.y, 0))));
        acc += (dw * dy) * (float)dp;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[n] = acc;
}

__global__ void k_q8_0_soa_gate_up_swiglu_q8_m1(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int N, int K, float clamp
) {
    __shared__ float s_mid[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk32 = blockIdx.x;
    const int n0 = blk32 * 32 + warp * 2;
    const bool has0 = n0 < N;
    const bool has1 = (n0 + 1) < N;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if (has0) {
        const int nb = K >> 5;
        const size_t total_blks = (size_t)N * (size_t)nb;
        const size_t row_i4 = (size_t)nb * 2;
        const int4* qsg0 = reinterpret_cast<const int4*>(Wg) + (size_t)n0 * row_i4;
        const int4* qsg1 = has1 ? (qsg0 + row_i4) : qsg0;
        const __half* dg0 = reinterpret_cast<const __half*>(Wg + total_blks * 32) + (size_t)n0 * nb;
        const __half* dg1 = has1 ? (dg0 + nb) : dg0;

        const int4* qsu0 = reinterpret_cast<const int4*>(Wu) + (size_t)n0 * row_i4;
        const int4* qsu1 = has1 ? (qsu0 + row_i4) : qsu0;
        const __half* du0 = reinterpret_cast<const __half*>(Wu + total_blks * 32) + (size_t)n0 * nb;
        const __half* du1 = has1 ? (du0 + nb) : du0;

        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
        const int b_off = lane >> 1;
        const int half_b = lane & 1;

        for (int b = b_off; b < nb; b += 16) {
            const block_q8_1_dsv* yb = y_base + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);

            const int4 wg0 = __ldg(qsg0 + b * 2 + half_b);
            const int4 wu0 = __ldg(qsu0 + b * 2 + half_b);
            const int4 wg1 = __ldg(qsg1 + b * 2 + half_b);
            const int4 wu1 = __ldg(qsu1 + b * 2 + half_b);

            const float2 dgu0 = __half22float2(__halves2half2(__ldg(dg0 + b), __ldg(du0 + b)));
            const float2 dgu1 = __half22float2(__halves2half2(__ldg(dg1 + b), __ldg(du1 + b)));

            const int dpg0 = __dp4a(wg0.x, y_lo.x, __dp4a(wg0.y, y_lo.y, __dp4a(wg0.z, y_hi.x, __dp4a(wg0.w, y_hi.y, 0))));
            const int dpu0 = __dp4a(wu0.x, y_lo.x, __dp4a(wu0.y, y_lo.y, __dp4a(wu0.z, y_hi.x, __dp4a(wu0.w, y_hi.y, 0))));
            const int dpg1 = __dp4a(wg1.x, y_lo.x, __dp4a(wg1.y, y_lo.y, __dp4a(wg1.z, y_hi.x, __dp4a(wg1.w, y_hi.y, 0))));
            const int dpu1 = __dp4a(wu1.x, y_lo.x, __dp4a(wu1.y, y_lo.y, __dp4a(wu1.z, y_hi.x, __dp4a(wu1.w, y_hi.y, 0))));

            ag0 += (dgu0.x * dy) * (float)dpg0;
            au0 += (dgu0.y * dy) * (float)dpu0;
            ag1 += (dgu1.x * dy) * (float)dpg1;
            au1 += (dgu1.y * dy) * (float)dpu1;
        }
        ag0 = warp_reduce_sum(ag0);
        au0 = warp_reduce_sum(au0);
        ag1 = warp_reduce_sum(ag1);
        au1 = warp_reduce_sum(au1);
    }

    if (lane == 0) {
        const float silu0 = fminf(ag0 / (1.0f + expf(-ag0)), clamp);
        const float uc0 = fminf(fmaxf(au0, -clamp), clamp);
        s_mid[warp * 2] = has0 ? (silu0 * uc0) : 0.0f;
        const float silu1 = fminf(ag1 / (1.0f + expf(-ag1)), clamp);
        const float uc1 = fminf(fmaxf(au1, -clamp), clamp);
        s_mid[warp * 2 + 1] = has1 ? (silu1 * uc1) : 0.0f;
    }
    __syncthreads();

    if (warp == 0) {
        const float v = s_mid[lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1) + blk32;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
    }
}

__global__ void k_q8_0_soa_gate_up_swiglu_q8_mt(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int M, int N, int K, float clamp
) {
    __shared__ float s_mid[4][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk32 = blockIdx.x;
    const int m0 = blockIdx.y * 4;
    const int m_cnt = min(4, M - m0);
    if (m_cnt <= 0) return;

    const int n0 = blk32 * 32 + warp * 2;
    const int nb = K >> 5;
    const int nb32_out = N >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const size_t row_i4 = (size_t)nb * 2;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1) + (size_t)m0 * nb;
    const int b_off = lane >> 1;
    const int half_b = lane & 1;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int n = n0 + r;
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (n < N) {
            const int4* qsg = reinterpret_cast<const int4*>(Wg) + (size_t)n * row_i4;
            const __half* dg = reinterpret_cast<const __half*>(Wg + total_blks * 32) + (size_t)n * nb;
            const int4* qsu = reinterpret_cast<const int4*>(Wu) + (size_t)n * row_i4;
            const __half* du = reinterpret_cast<const __half*>(Wu + total_blks * 32) + (size_t)n * nb;

            for (int b = b_off; b < nb; b += 16) {
                const int4 wg = __ldg(qsg + b * 2 + half_b);
                const int4 wu = __ldg(qsu + b * 2 + half_b);
                const float2 dgu = __half22float2(__halves2half2(__ldg(dg + b), __ldg(du + b)));

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
                        const float dy = __ldg(&yb->ds.x);
                        const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
                        const int2 y_lo = __ldg(y2);
                        const int2 y_hi = __ldg(y2 + 1);
                        const int dpg = __dp4a(wg.x, y_lo.x, __dp4a(wg.y, y_lo.y, __dp4a(wg.z, y_hi.x, __dp4a(wg.w, y_hi.y, 0))));
                        const int dpu = __dp4a(wu.x, y_lo.x, __dp4a(wu.y, y_lo.y, __dp4a(wu.z, y_hi.x, __dp4a(wu.w, y_hi.y, 0))));
                        ag[m] += (dgu.x * dy) * (float)dpg;
                        au[m] += (dgu.y * dy) * (float)dpu;
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]);
                const float u = warp_reduce_sum(au[m]);
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp * 2 + r] = (n < N) ? (silu * uc) : 0.0f;
                }
            }
        }
    }
    __syncthreads();

    if (warp < m_cnt) {
        const float v = s_mid[warp][lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
            + (size_t)(m0 + warp) * nb32_out + blk32;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
    }
}

}
