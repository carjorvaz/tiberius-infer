
__device__ __forceinline__ void iq2s_soa16_dp32_row(
    int R, const uint4 ql4, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    const uint32_t qh_r = (qh4 >> sh) & 0xffu;
    const uint32_t i0 = ((ql4.x >> sh) & 0xffu) | ((qh_r & 3u) << 8);
    const uint32_t i1 = ((ql4.y >> sh) & 0xffu) | (((qh_r >> 2) & 3u) << 8);
    const uint32_t i2 = ((ql4.z >> sh) & 0xffu) | (((qh_r >> 4) & 3u) << 8);
    const uint32_t i3 = ((ql4.w >> sh) & 0xffu) | (((qh_r >> 6) & 3u) << 8);
    int dp_lo = dp8_iq2_s8(s_grid[i0], (sgn4.x >> sh) & 0xffu, q8_0, 0);
    dp_lo = dp8_iq2_s8(s_grid[i1], (sgn4.y >> sh) & 0xffu, q8_1, dp_lo);
    int dp_hi = dp8_iq2_s8(s_grid[i2], (sgn4.z >> sh) & 0xffu, q8_2, 0);
    dp_hi = dp8_iq2_s8(s_grid[i3], (sgn4.w >> sh) & 0xffu, q8_3, dp_hi);
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);
    const float dwy = dw * dy;
    acc = fmaf(dwy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq2s_soa16_grouped_row(
    int R, const uint4 ql4, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4, float dw,
    const uint2* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const uint32_t qh_r = (qh4 >> sh) & 0xffu;
            const uint32_t i0 = ((ql4.x >> sh) & 0xffu) | ((qh_r & 3u) << 8);
            const uint32_t i1 = ((ql4.y >> sh) & 0xffu) | (((qh_r >> 2) & 3u) << 8);
            const uint32_t i2 = ((ql4.z >> sh) & 0xffu) | (((qh_r >> 4) & 3u) << 8);
            const uint32_t i3 = ((ql4.w >> sh) & 0xffu) | (((qh_r >> 6) & 3u) << 8);
            int dp_lo = dp8_iq2_s8(s_grid[i0], (sgn4.x >> sh) & 0xffu, __ldg(qp + 0), 0);
            dp_lo = dp8_iq2_s8(s_grid[i1], (sgn4.y >> sh) & 0xffu, __ldg(qp + 1), dp_lo);
            int dp_hi = dp8_iq2_s8(s_grid[i2], (sgn4.z >> sh) & 0xffu, __ldg(qp + 2), 0);
            dp_hi = dp8_iq2_s8(s_grid[i3], (sgn4.w >> sh) & 0xffu, __ldg(qp + 3), dp_hi);
            acc[m] = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq3xxs_soa16_dp32_row(
    int R, const uint4 ql_lo, const uint4 ql_hi, const uint32_t a1,
    const uint32_t* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    int dp = dp8_iq2_s7(make_uint2(s_grid[(ql_lo.x >> sh) & 0xffu], s_grid[(ql_lo.y >> sh) & 0xffu]), a1 & 127u, q8_0, 0);
    dp = dp8_iq2_s7(make_uint2(s_grid[(ql_lo.z >> sh) & 0xffu], s_grid[(ql_lo.w >> sh) & 0xffu]), (a1 >> 7) & 127u, q8_1, dp);
    dp = dp8_iq2_s7(make_uint2(s_grid[(ql_hi.x >> sh) & 0xffu], s_grid[(ql_hi.y >> sh) & 0xffu]), (a1 >> 14) & 127u, q8_2, dp);
    dp = dp8_iq2_s7(make_uint2(s_grid[(ql_hi.z >> sh) & 0xffu], s_grid[(ql_hi.w >> sh) & 0xffu]), (a1 >> 21) & 127u, q8_3, dp);
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq3xxs_soa16_grouped_row(
    int R, const uint4 ql_lo, const uint4 ql_hi, const uint32_t a1, float dw,
    const uint32_t* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            int dp = dp8_iq2_s7(make_uint2(s_grid[(ql_lo.x >> sh) & 0xffu], s_grid[(ql_lo.y >> sh) & 0xffu]), a1 & 127u, __ldg(qp + 0), 0);
            dp = dp8_iq2_s7(make_uint2(s_grid[(ql_lo.z >> sh) & 0xffu], s_grid[(ql_lo.w >> sh) & 0xffu]), (a1 >> 7) & 127u, __ldg(qp + 1), dp);
            dp = dp8_iq2_s7(make_uint2(s_grid[(ql_hi.x >> sh) & 0xffu], s_grid[(ql_hi.y >> sh) & 0xffu]), (a1 >> 14) & 127u, __ldg(qp + 2), dp);
            dp = dp8_iq2_s7(make_uint2(s_grid[(ql_hi.z >> sh) & 0xffu], s_grid[(ql_hi.w >> sh) & 0xffu]), (a1 >> 21) & 127u, __ldg(qp + 3), dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq2xs_soa16_dp32_row(
    int R, const uint4 qs_lo, const uint4 qs_hi, const uint32_t sc4,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int q_sh = (R & 1) * 16;
    const uint32_t q0 = (((R < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
    const uint32_t q1 = (((R < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
    const uint32_t q2 = (((R < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
    const uint32_t q3 = (((R < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
    int dp_lo = dp8_iq2_s7(s_grid[q0 & 511u], q0 >> 9, q8_0, 0);
    dp_lo = dp8_iq2_s7(s_grid[q1 & 511u], q1 >> 9, q8_1, dp_lo);
    int dp_hi = dp8_iq2_s7(s_grid[q2 & 511u], q2 >> 9, q8_2, 0);
    dp_hi = dp8_iq2_s7(s_grid[q3 & 511u], q3 >> 9, q8_3, dp_hi);
    const uint32_t sc_b = (sc4 >> (R * 8)) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);
    acc = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq2xs_soa16_grouped_row(
    int R, const uint4 qs_lo, const uint4 qs_hi, const uint32_t sc4, float dw,
    const uint2* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int q_sh = (R & 1) * 16;
    const uint32_t sc_b = (sc4 >> (R * 8)) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const uint32_t q0 = (((R < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
            const uint32_t q1 = (((R < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
            const uint32_t q2 = (((R < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
            const uint32_t q3 = (((R < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
            int dp_lo = dp8_iq2_s7(s_grid[q0 & 511u], q0 >> 9, __ldg(qp + 0), 0);
            dp_lo = dp8_iq2_s7(s_grid[q1 & 511u], q1 >> 9, __ldg(qp + 1), dp_lo);
            int dp_hi = dp8_iq2_s7(s_grid[q2 & 511u], q2 >> 9, __ldg(qp + 2), 0);
            dp_hi = dp8_iq2_s7(s_grid[q3 & 511u], q3 >> 9, __ldg(qp + 3), dp_hi);
            acc[m] = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq2xxs_soa16_dp32_row(
    int R, const uint4 aux0, const uint32_t a1,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    int dp = dp8_iq2_s7(s_grid[(aux0.x >> sh) & 0xffu], a1 & 127u, q8_0, 0);
    dp = dp8_iq2_s7(s_grid[(aux0.y >> sh) & 0xffu], (a1 >> 7) & 127u, q8_1, dp);
    dp = dp8_iq2_s7(s_grid[(aux0.z >> sh) & 0xffu], (a1 >> 14) & 127u, q8_2, dp);
    dp = dp8_iq2_s7(s_grid[(aux0.w >> sh) & 0xffu], (a1 >> 21) & 127u, q8_3, dp);
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq2xxs_soa16_grouped_row(
    int R, const uint4 aux0, const uint32_t a1, float dw,
    const uint2* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            int dp = dp8_iq2_s7(s_grid[(aux0.x >> sh) & 0xffu], a1 & 127u, __ldg(qp + 0), 0);
            dp = dp8_iq2_s7(s_grid[(aux0.y >> sh) & 0xffu], (a1 >> 7) & 127u, __ldg(qp + 1), dp);
            dp = dp8_iq2_s7(s_grid[(aux0.z >> sh) & 0xffu], (a1 >> 14) & 127u, __ldg(qp + 2), dp);
            dp = dp8_iq2_s7(s_grid[(aux0.w >> sh) & 0xffu], (a1 >> 21) & 127u, __ldg(qp + 3), dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq1m_soa16_load_scales(
    const uint8_t* __restrict__ bp, int g, int ib,
    uint32_t& sc24, float2& dw01, float2& dw23
) {
    const uint2* sp = reinterpret_cast<const uint2*>(bp + 768) + g * 4;
    const uint2 s0 = __ldg(sp + 0), s1 = __ldg(sp + 1), s2 = __ldg(sp + 2), s3 = __ldg(sp + 3);
    auto extract_d = [](uint2 s) -> uint32_t {
        const uint32_t w0 = s.x & 0xffffu, w1 = s.x >> 16;
        const uint32_t w2 = s.y & 0xffffu, w3 = s.y >> 16;
        return (w0 >> 12) | ((w1 >> 12) << 4) | ((w2 >> 12) << 8) | ((w3 >> 12) << 12);
    };
    const uint32_t d01 = extract_d(s0) | (extract_d(s1) << 16);
    const uint32_t d23 = extract_d(s2) | (extract_d(s3) << 16);
    dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d01));
    dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d23));
    const int si = ib >> 1;
    const int sh = (ib & 1) * 6;
    auto extract_sc6 = [&](uint2 s) -> uint32_t {
        const uint32_t w = (si < 2) ? ((si == 0) ? (s.x & 0xffffu) : (s.x >> 16))
                                    : ((si == 2) ? (s.y & 0xffffu) : (s.y >> 16));
        return (w >> sh) & 63u;
    };
    sc24 = extract_sc6(s0) | (extract_sc6(s1) << 6) | (extract_sc6(s2) << 12) | (extract_sc6(s3) << 18);
}

__device__ __forceinline__ void iq1m_soa16_dp32_row(
    int R, const uint4 qs4, const uint2 qh4, const uint32_t sc24,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const int sq0, const int sq1, const int sq2, const int sq3,
    const float dw, const float dy, float& acc
) {
    const int qs_sh = R * 8;
    const int qh_sh0 = R * 4;
    const int qh_sh1 = 16 + R * 4;
    const uint32_t sgn0 = 8u << qh_sh0;
    const uint32_t sgn1 = 8u << qh_sh1;
    int dp_lo = ((qh4.x & sgn0) ? -sq0 : sq0) + ((qh4.x & sgn1) ? -sq1 : sq1);
    const uint2 g0 = s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)];
    const uint2 g1 = s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)];
    dp_lo += 8 * __dp4a((int)g0.x, q8_0.x, __dp4a((int)g0.y, q8_0.y, __dp4a((int)g1.x, q8_1.x, __dp4a((int)g1.y, q8_1.y, 0))));
    int dp_hi = ((qh4.y & sgn0) ? -sq2 : sq2) + ((qh4.y & sgn1) ? -sq3 : sq3);
    const uint2 g2 = s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)];
    const uint2 g3 = s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)];
    dp_hi += 8 * __dp4a((int)g2.x, q8_2.x, __dp4a((int)g2.y, q8_2.y, __dp4a((int)g3.x, q8_3.x, __dp4a((int)g3.y, q8_3.y, 0))));
    const uint32_t sc6 = (sc24 >> (R * 6)) & 63u;
    const int ls_lo = (int)(((sc6 & 7u) << 1) | 1u);
    const int ls_hi = (int)(((sc6 >> 3) << 1) | 1u);
    acc = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq1m_soa16_grouped_row(
    int R, const uint4 qs4, const uint2 qh4, const uint32_t sc24, float dw,
    const uint2* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int qs_sh = R * 8;
    const int qh_sh0 = R * 4;
    const int qh_sh1 = 16 + R * 4;
    const uint32_t sgn0 = 8u << qh_sh0;
    const uint32_t sgn1 = 8u << qh_sh1;
    const uint32_t sc6 = (sc24 >> (R * 6)) & 63u;
    const int ls_lo = (int)(((sc6 & 7u) << 1) | 1u);
    const int ls_hi = (int)(((sc6 >> 3) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
            const int sq0 = __dp4a(0x01010101, x0.x, __dp4a(0x01010101, x0.y, 0));
            const int sq1 = __dp4a(0x01010101, x1.x, __dp4a(0x01010101, x1.y, 0));
            const int sq2 = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
            const int sq3 = __dp4a(0x01010101, x3.x, __dp4a(0x01010101, x3.y, 0));
            int dp_lo = ((qh4.x & sgn0) ? -sq0 : sq0) + ((qh4.x & sgn1) ? -sq1 : sq1);
            const uint2 g0 = s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)];
            const uint2 g1 = s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)];
            dp_lo += 8 * __dp4a((int)g0.x, x0.x, __dp4a((int)g0.y, x0.y, __dp4a((int)g1.x, x1.x, __dp4a((int)g1.y, x1.y, 0))));
            int dp_hi = ((qh4.y & sgn0) ? -sq2 : sq2) + ((qh4.y & sgn1) ? -sq3 : sq3);
            const uint2 g2 = s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)];
            const uint2 g3 = s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)];
            dp_hi += 8 * __dp4a((int)g2.x, x2.x, __dp4a((int)g2.y, x2.y, __dp4a((int)g3.x, x3.x, __dp4a((int)g3.y, x3.y, 0))));
            acc[m] = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc[m]);
        }
    }
}

extern "C" {

__global__ void k_repack_iq2_s_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 82;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1312;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 82;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 82;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 82;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 82;
        uint32_t ql[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int oq = 2 + ib * 4 + l, os = 34 + ib * 4 + l;
            ql[l] = (uint32_t)r0[oq] | ((uint32_t)r1[oq] << 8) | ((uint32_t)r2[oq] << 16) | ((uint32_t)r3[oq] << 24);
            sg[l] = (uint32_t)r0[os] | ((uint32_t)r1[os] << 8) | ((uint32_t)r2[os] << 16) | ((uint32_t)r3[os] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);
        reinterpret_cast<uint32_t*>(bp + 1024)[lane] = (uint32_t)r0[66 + ib] | ((uint32_t)r1[66 + ib] << 8) | ((uint32_t)r2[66 + ib] << 16) | ((uint32_t)r3[66 + ib] << 24);
        reinterpret_cast<uint32_t*>(bp + 1152)[lane] = (uint32_t)r0[74 + ib] | ((uint32_t)r1[74 + ib] << 8) | ((uint32_t)r2[74 + ib] << 16) | ((uint32_t)r3[74 + ib] << 24);
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1280)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq3_xxs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 98;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1568;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 98;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 98;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 98;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 98;
        uint32_t qlo[4], qhi[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = 2 + ib * 8 + l, o1 = 2 + ib * 8 + 4 + l;
            qlo[l] = (uint32_t)r0[o0] | ((uint32_t)r1[o0] << 8) | ((uint32_t)r2[o0] << 16) | ((uint32_t)r3[o0] << 24);
            qhi[l] = (uint32_t)r0[o1] | ((uint32_t)r1[o1] << 8) | ((uint32_t)r2[o1] << 16) | ((uint32_t)r3[o1] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        const int a_off = 66 + ib * 4;
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(r0 + a_off);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(r1 + a_off);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(r2 + a_off);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(r3 + a_off);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(
            (uint32_t)p0[0] | ((uint32_t)p0[1] << 16), (uint32_t)p1[0] | ((uint32_t)p1[1] << 16),
            (uint32_t)p2[0] | ((uint32_t)p2[1] << 16), (uint32_t)p3[0] | ((uint32_t)p3[1] << 16));
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1536)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq2_xs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 74;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1184;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 74;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 74;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 74;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 74;
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(r0 + 2 + ib * 8);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(r1 + 2 + ib * 8);
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(r2 + 2 + ib * 8);
        const uint16_t* q3 = reinterpret_cast<const uint16_t*>(r3 + 2 + ib * 8);
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(
            (uint32_t)q0[0] | ((uint32_t)q1[0] << 16), (uint32_t)q2[0] | ((uint32_t)q3[0] << 16),
            (uint32_t)q0[1] | ((uint32_t)q1[1] << 16), (uint32_t)q2[1] | ((uint32_t)q3[1] << 16));
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(
            (uint32_t)q0[2] | ((uint32_t)q1[2] << 16), (uint32_t)q2[2] | ((uint32_t)q3[2] << 16),
            (uint32_t)q0[3] | ((uint32_t)q1[3] << 16), (uint32_t)q2[3] | ((uint32_t)q3[3] << 16));
        reinterpret_cast<uint32_t*>(bp + 1024)[lane] = (uint32_t)r0[66 + ib] | ((uint32_t)r1[66 + ib] << 8) | ((uint32_t)r2[66 + ib] << 16) | ((uint32_t)r3[66 + ib] << 24);
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1152)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq2_xxs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 66;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1056;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 66;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 66;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 66;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 66;
        const int off = 2 + ib * 8;
        uint32_t a0[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            a0[l] = (uint32_t)r0[off + l] | ((uint32_t)r1[off + l] << 8) | ((uint32_t)r2[off + l] << 16) | ((uint32_t)r3[off + l] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(a0[0], a0[1], a0[2], a0[3]);
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(r0 + off + 4);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(r1 + off + 4);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(r2 + off + 4);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(r3 + off + 4);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(
            (uint32_t)p0[0] | ((uint32_t)p0[1] << 16), (uint32_t)p1[0] | ((uint32_t)p1[1] << 16),
            (uint32_t)p2[0] | ((uint32_t)p2[1] << 16), (uint32_t)p3[0] | ((uint32_t)p3[1] << 16));
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1024)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq1_m_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 56;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 896;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 56;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 56;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 56;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 56;
        uint32_t qs[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 4 + l;
            qs[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8) | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qs[0], qs[1], qs[2], qs[3]);
        const int ho = 32 + ib * 2;
        const uint32_t h0 = ((uint32_t)(r0[ho] & 0xfu) << 0) | ((uint32_t)(r1[ho] & 0xfu) << 4) | ((uint32_t)(r2[ho] & 0xfu) << 8) | ((uint32_t)(r3[ho] & 0xfu) << 12)
                          | ((uint32_t)(r0[ho] >> 4) << 16) | ((uint32_t)(r1[ho] >> 4) << 20) | ((uint32_t)(r2[ho] >> 4) << 24) | ((uint32_t)(r3[ho] >> 4) << 28);
        const uint32_t h1 = ((uint32_t)(r0[ho+1] & 0xfu) << 0) | ((uint32_t)(r1[ho+1] & 0xfu) << 4) | ((uint32_t)(r2[ho+1] & 0xfu) << 8) | ((uint32_t)(r3[ho+1] & 0xfu) << 12)
                          | ((uint32_t)(r0[ho+1] >> 4) << 16) | ((uint32_t)(r1[ho+1] >> 4) << 20) | ((uint32_t)(r2[ho+1] >> 4) << 24) | ((uint32_t)(r3[ho+1] >> 4) << 28);
        reinterpret_cast<uint2*>(bp + 512)[lane] = make_uint2(h0, h1);
        if (ib == 0) {
            uint2* dst_sc = reinterpret_cast<uint2*>(bp + 768) + g * 4;
            dst_sc[0] = make_uint2(*reinterpret_cast<const uint32_t*>(r0 + 48), *reinterpret_cast<const uint32_t*>(r0 + 52));
            dst_sc[1] = make_uint2(*reinterpret_cast<const uint32_t*>(r1 + 48), *reinterpret_cast<const uint32_t*>(r1 + 52));
            dst_sc[2] = make_uint2(*reinterpret_cast<const uint32_t*>(r2 + 48), *reinterpret_cast<const uint32_t*>(r2 + 52));
            dst_sc[3] = make_uint2(*reinterpret_cast<const uint32_t*>(r3 + 48), *reinterpret_cast<const uint32_t*>(r3 + 52));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_s_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2s_grid, int ff_exp, int K
) {
    __shared__ uint2 s_grid[1024];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 1312;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2s_soa16_dp32_row(0, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2s_soa16_dp32_row(1, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2s_soa16_dp32_row(2, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2s_soa16_dp32_row(3, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.125f, v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f, v3 = warp_reduce_sum8(a3) * 0.125f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_s_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint64_t* __restrict__ iq2s_grid, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1312;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.125f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2s_soa16_dp32_row(0, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2s_soa16_dp32_row(1, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2s_soa16_dp32_row(2, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2s_soa16_dp32_row(3, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_s_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2s_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint2 s_grid[1024];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 1312;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2s_soa16_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2s_soa16_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2s_soa16_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2s_soa16_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f, v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f, v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq2_s_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint64_t* __restrict__ iq2s_grid, int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1312;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2s_soa16_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2s_soa16_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2s_soa16_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2s_soa16_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(dst_cur + (size_t)(mb + m) * N + r0) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_s_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2s_grid, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1312 + (size_t)b * 1312;
    const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc_b = (sc4 >> sh) & 0xffu;
        const float db_lo = dw * (0.125f * (float)(((sc_b & 0x0fu) << 1) | 1u));
        const float db_hi = dw * (0.125f * (float)(((sc_b >> 4) << 1) | 1u));
        const uint32_t qh_r = (qh4 >> sh) & 0xffu;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_s8(out +  0, s_grid[((ql4.x >> sh) & 0xffu) | ((qh_r & 3u) << 8)], (sgn4.x >> sh) & 0xffu, db_lo);
        store_dequant8_f16_s8(out +  8, s_grid[((ql4.y >> sh) & 0xffu) | (((qh_r >> 2) & 3u) << 8)], (sgn4.y >> sh) & 0xffu, db_lo);
        store_dequant8_f16_s8(out + 16, s_grid[((ql4.z >> sh) & 0xffu) | (((qh_r >> 4) & 3u) << 8)], (sgn4.z >> sh) & 0xffu, db_hi);
        store_dequant8_f16_s8(out + 24, s_grid[((ql4.w >> sh) & 0xffu) | (((qh_r >> 6) & 3u) << 8)], (sgn4.w >> sh) & 0xffu, db_hi);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq3_xxs_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint32_t* __restrict__ iq3xxs_grid, int ff_exp, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 1568;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq3xxs_soa16_dp32_row(0, ql_lo, ql_hi, aux4.x, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq3xxs_soa16_dp32_row(1, ql_lo, ql_hi, aux4.y, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq3xxs_soa16_dp32_row(2, ql_lo, ql_hi, aux4.z, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq3xxs_soa16_dp32_row(3, ql_lo, ql_hi, aux4.w, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.25f, v1 = warp_reduce_sum8(a1) * 0.25f;
        const float v2 = warp_reduce_sum8(a2) * 0.25f, v3 = warp_reduce_sum8(a3) * 0.25f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq3_xxs_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint32_t* __restrict__ iq3xxs_grid, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1568;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.25f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq3xxs_soa16_dp32_row(0, ql_lo, ql_hi, aux4.x, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq3xxs_soa16_dp32_row(1, ql_lo, ql_hi, aux4.y, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq3xxs_soa16_dp32_row(2, ql_lo, ql_hi, aux4.z, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq3xxs_soa16_dp32_row(3, ql_lo, ql_hi, aux4.w, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq3_xxs_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint32_t* __restrict__ iq3xxs_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 1568;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq3xxs_soa16_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq3xxs_soa16_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq3xxs_soa16_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.25f, v1 = warp_reduce_sum8(acc1[m]) * 0.25f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.25f, v3 = warp_reduce_sum8(acc3[m]) * 0.25f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq3_xxs_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint32_t* __restrict__ iq3xxs_grid, int n_descs, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1568;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq3xxs_soa16_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq3xxs_soa16_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq3xxs_soa16_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.25f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(dst_cur + (size_t)(mb + m) * N + r0) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_xxs_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3xxs_grid, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1568 + (size_t)b * 1568;
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t a1 = (r == 0) ? aux4.x : (r == 1) ? aux4.y : (r == 2) ? aux4.z : aux4.w;
        const float db = dw * (0.25f * (float)(((a1 >> 28) << 1) | 1u));
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_s7(out +  0, make_uint2(s_grid[(ql_lo.x >> sh) & 0xffu], s_grid[(ql_lo.y >> sh) & 0xffu]), a1 & 127u, db);
        store_dequant8_f16_s7(out +  8, make_uint2(s_grid[(ql_lo.z >> sh) & 0xffu], s_grid[(ql_lo.w >> sh) & 0xffu]), (a1 >> 7) & 127u, db);
        store_dequant8_f16_s7(out + 16, make_uint2(s_grid[(ql_hi.x >> sh) & 0xffu], s_grid[(ql_hi.y >> sh) & 0xffu]), (a1 >> 14) & 127u, db);
        store_dequant8_f16_s7(out + 24, make_uint2(s_grid[(ql_hi.z >> sh) & 0xffu], s_grid[(ql_hi.w >> sh) & 0xffu]), (a1 >> 21) & 127u, db);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_xs_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2xs_grid, int ff_exp, int K
) {
    __shared__ uint2 s_grid[512];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 1184;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2xs_soa16_dp32_row(0, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2xs_soa16_dp32_row(1, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2xs_soa16_dp32_row(2, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2xs_soa16_dp32_row(3, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.125f, v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f, v3 = warp_reduce_sum8(a3) * 0.125f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_xs_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint64_t* __restrict__ iq2xs_grid, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1184;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.125f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2xs_soa16_dp32_row(0, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2xs_soa16_dp32_row(1, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2xs_soa16_dp32_row(2, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2xs_soa16_dp32_row(3, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xs_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2xs_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint2 s_grid[512];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 1184;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2xs_soa16_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2xs_soa16_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2xs_soa16_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f, v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f, v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq2_xs_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint64_t* __restrict__ iq2xs_grid, int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1184;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2xs_soa16_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2xs_soa16_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2xs_soa16_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(dst_cur + (size_t)(mb + m) * N + r0) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xs_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xs_grid, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1184 + (size_t)b * 1184;
    const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int q_sh = (r & 1) * 16;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc_b = (sc4 >> (r * 8)) & 0xffu;
        const float db_lo = dw * (0.125f * (float)(((sc_b & 0x0fu) << 1) | 1u));
        const float db_hi = dw * (0.125f * (float)(((sc_b >> 4) << 1) | 1u));
        const uint32_t q0 = (((r < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
        const uint32_t q1 = (((r < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
        const uint32_t q2 = (((r < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
        const uint32_t q3 = (((r < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_s7(out +  0, s_grid[q0 & 511u], q0 >> 9, db_lo);
        store_dequant8_f16_s7(out +  8, s_grid[q1 & 511u], q1 >> 9, db_lo);
        store_dequant8_f16_s7(out + 16, s_grid[q2 & 511u], q2 >> 9, db_hi);
        store_dequant8_f16_s7(out + 24, s_grid[q3 & 511u], q3 >> 9, db_hi);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_xxs_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2xxs_grid, int ff_exp, int K
) {
    __shared__ uint2 s_grid[256];
    __shared__ float s_gu[128];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 1056;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2xxs_soa16_dp32_row(0, aux0, aux1.x, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2xxs_soa16_dp32_row(1, aux0, aux1.y, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2xxs_soa16_dp32_row(2, aux0, aux1.z, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2xxs_soa16_dp32_row(3, aux0, aux1.w, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.125f, v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f, v3 = warp_reduce_sum8(a3) * 0.125f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_xxs_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint64_t* __restrict__ iq2xxs_grid, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1056;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.125f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2xxs_soa16_dp32_row(0, aux0, aux1.x, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2xxs_soa16_dp32_row(1, aux0, aux1.y, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2xxs_soa16_dp32_row(2, aux0, aux1.z, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2xxs_soa16_dp32_row(3, aux0, aux1.w, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xxs_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2xxs_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint2 s_grid[256];
    __shared__ float s_gu[128];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 1056;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_grouped_row(0, aux0, aux1.x, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2xxs_soa16_grouped_row(1, aux0, aux1.y, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2xxs_soa16_grouped_row(2, aux0, aux1.z, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2xxs_soa16_grouped_row(3, aux0, aux1.w, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f, v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f, v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xxs_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint64_t* __restrict__ iq2xxs_grid, int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1056;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_grouped_row(0, aux0, aux1.x, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2xxs_soa16_grouped_row(1, aux0, aux1.y, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2xxs_soa16_grouped_row(2, aux0, aux1.z, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2xxs_soa16_grouped_row(3, aux0, aux1.w, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(dst_cur + (size_t)(mb + m) * N + r0) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xxs_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xxs_grid, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1056 + (size_t)b * 1056;
    const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t a1 = (r == 0) ? aux1.x : (r == 1) ? aux1.y : (r == 2) ? aux1.z : aux1.w;
        const float db = dw * (0.125f * (float)(((a1 >> 28) << 1) | 1u));
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_s7(out +  0, s_grid[(aux0.x >> sh) & 0xffu], a1 & 127u, db);
        store_dequant8_f16_s7(out +  8, s_grid[(aux0.y >> sh) & 0xffu], (a1 >> 7) & 127u, db);
        store_dequant8_f16_s7(out + 16, s_grid[(aux0.z >> sh) & 0xffu], (a1 >> 14) & 127u, db);
        store_dequant8_f16_s7(out + 24, s_grid[(aux0.w >> sh) & 0xffu], (a1 >> 21) & 127u, db);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_topk_iq1_m_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq1s_grid, int ff_exp, int K
) {
    __shared__ uint2 s_grid[2048];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 896;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            uint32_t sc24;
            float2 dw01, dw23;
            iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            const int sq0 = __dp4a(0x01010101, x0.x, __dp4a(0x01010101, x0.y, 0));
            const int sq1 = __dp4a(0x01010101, x1.x, __dp4a(0x01010101, x1.y, 0));
            const int sq2 = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
            const int sq3 = __dp4a(0x01010101, x3.x, __dp4a(0x01010101, x3.y, 0));
            iq1m_soa16_dp32_row(0, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw01.x, dy, a0);
            iq1m_soa16_dp32_row(1, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw01.y, dy, a1);
            iq1m_soa16_dp32_row(2, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw23.x, dy, a2);
            iq1m_soa16_dp32_row(3, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.125f, v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f, v3 = warp_reduce_sum8(a3) * 0.125f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_topk_iq1_m_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint64_t* __restrict__ iq1s_grid, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 896;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.125f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            uint32_t sc24;
            float2 dw01, dw23;
            iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            const int sq0 = __dp4a(0x01010101, x0.x, __dp4a(0x01010101, x0.y, 0));
            const int sq1 = __dp4a(0x01010101, x1.x, __dp4a(0x01010101, x1.y, 0));
            const int sq2 = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
            const int sq3 = __dp4a(0x01010101, x3.x, __dp4a(0x01010101, x3.y, 0));
            iq1m_soa16_dp32_row(0, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw01.x, dy, a0);
            iq1m_soa16_dp32_row(1, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw01.y, dy, a1);
            iq1m_soa16_dp32_row(2, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw23.x, dy, a2);
            iq1m_soa16_dp32_row(3, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq1_m_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq1s_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint2 s_grid[2048];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 896;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            uint32_t sc24;
            float2 dw01, dw23;
            iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
            const int b_ib = b * 8 + ib;
            iq1m_soa16_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq1m_soa16_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq1m_soa16_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq1m_soa16_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f, v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f, v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq1_m_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint64_t* __restrict__ iq1s_grid, int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 896;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            uint32_t sc24;
            float2 dw01, dw23;
            iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
            const int b_ib = b * 8 + ib;
            iq1m_soa16_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq1m_soa16_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq1m_soa16_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq1m_soa16_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(dst_cur + (size_t)(mb + m) * N + r0) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_dequant_iq1_m_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq1s_grid, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 896 + (size_t)b * 896;
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
    uint32_t sc24;
    float2 dw01, dw23;
    iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int qs_sh = r * 8, qh_sh0 = r * 4, qh_sh1 = 16 + r * 4;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc6 = (sc24 >> (r * 6)) & 63u;
        const float dl_lo = dw * (float)(((sc6 & 7u) << 1) | 1u);
        const float dl_hi = dw * (float)(((sc6 >> 3) << 1) | 1u);
        const uint2 gv[4] = {
            s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)],
            s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)],
            s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)],
            s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)]
        };
        const float del[4] = {
            (qh4.x & (8u << qh_sh0)) ? -0.125f : 0.125f, (qh4.x & (8u << qh_sh1)) ? -0.125f : 0.125f,
            (qh4.y & (8u << qh_sh0)) ? -0.125f : 0.125f, (qh4.y & (8u << qh_sh1)) ? -0.125f : 0.125f
        };
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float dl = (c < 2) ? dl_lo : dl_hi;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[c * 8 + j] = __float2half_rn(dl * ((float)(int8_t)((gv[c].x >> (8 * j)) & 0xffu) + del[c]));
                out[c * 8 + 4 + j] = __float2half_rn(dl * ((float)(int8_t)((gv[c].y >> (8 * j)) & 0xffu) + del[c]));
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq4_nl_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 5, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 288;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = ib; b < nb; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            a0 = fmaf(dw01.x * dy, (float)iq4_chunk4_dp(q3, 0, x1.y, x3.y, iq4_chunk4_dp(q2, 0, x1.x, x3.x, iq4_chunk4_dp(q1, 0, x0.y, x2.y, iq4_chunk4_dp(q0, 0, x0.x, x2.x, 0)))), a0);
            a1 = fmaf(dw01.y * dy, (float)iq4_chunk4_dp(q3, 8, x1.y, x3.y, iq4_chunk4_dp(q2, 8, x1.x, x3.x, iq4_chunk4_dp(q1, 8, x0.y, x2.y, iq4_chunk4_dp(q0, 8, x0.x, x2.x, 0)))), a1);
            a2 = fmaf(dw23.x * dy, (float)iq4_chunk4_dp(q3, 16, x1.y, x3.y, iq4_chunk4_dp(q2, 16, x1.x, x3.x, iq4_chunk4_dp(q1, 16, x0.y, x2.y, iq4_chunk4_dp(q0, 16, x0.x, x2.x, 0)))), a2);
            a3 = fmaf(dw23.y * dy, (float)iq4_chunk4_dp(q3, 24, x1.y, x3.y, iq4_chunk4_dp(q2, 24, x1.x, x3.x, iq4_chunk4_dp(q1, 24, x0.y, x2.y, iq4_chunk4_dp(q0, 24, x0.x, x2.x, 0)))), a3);
        }
        const float v0 = warp_reduce_sum8(a0), v1 = warp_reduce_sum8(a1);
        const float v2 = warp_reduce_sum8(a2), v3 = warp_reduce_sum8(a3);
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq4_nl_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, int n_descs, int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 288;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = ib; b < nb; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_qw* yb = x_base + (size_t)dp->tok_ids[m] * nb + b;
                    const float dy = __ldg(&yb->ds.x);
                    const int2* qp = reinterpret_cast<const int2*>(yb->qs);
                    const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
                    acc0[m] = fmaf(dw01.x * dy, (float)iq4_chunk4_dp(q3, 0, x1.y, x3.y, iq4_chunk4_dp(q2, 0, x1.x, x3.x, iq4_chunk4_dp(q1, 0, x0.y, x2.y, iq4_chunk4_dp(q0, 0, x0.x, x2.x, 0)))), acc0[m]);
                    acc1[m] = fmaf(dw01.y * dy, (float)iq4_chunk4_dp(q3, 8, x1.y, x3.y, iq4_chunk4_dp(q2, 8, x1.x, x3.x, iq4_chunk4_dp(q1, 8, x0.y, x2.y, iq4_chunk4_dp(q0, 8, x0.x, x2.x, 0)))), acc1[m]);
                    acc2[m] = fmaf(dw23.x * dy, (float)iq4_chunk4_dp(q3, 16, x1.y, x3.y, iq4_chunk4_dp(q2, 16, x1.x, x3.x, iq4_chunk4_dp(q1, 16, x0.y, x2.y, iq4_chunk4_dp(q0, 16, x0.x, x2.x, 0)))), acc2[m]);
                    acc3[m] = fmaf(dw23.y * dy, (float)iq4_chunk4_dp(q3, 24, x1.y, x3.y, iq4_chunk4_dp(q2, 24, x1.x, x3.x, iq4_chunk4_dp(q1, 24, x0.y, x2.y, iq4_chunk4_dp(q0, 24, x0.x, x2.x, 0)))), acc3[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]), v1 = warp_reduce_sum8(acc1[m]);
            const float v2 = warp_reduce_sum8(acc2[m]), v3 = warp_reduce_sum8(acc3[m]);
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_q2_0_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb64 = K >> 6, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb64 * 288;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = ib; b < nb64; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* y0 = y_row + b * 2;
            const block_q8_1_qw* y1 = y0 + 1;
            const float dy0 = __ldg(&y0->ds.x), sy0 = __ldg(&y0->ds.y);
            const float dy1 = __ldg(&y1->ds.x), sy1 = __ldg(&y1->ds.y);
            const int2* p0 = reinterpret_cast<const int2*>(y0->qs);
            const int2* p1 = reinterpret_cast<const int2*>(y1->qs);
            const int2 x00 = __ldg(p0+0), x01 = __ldg(p0+1), x02 = __ldg(p0+2), x03 = __ldg(p0+3);
            const int2 x10 = __ldg(p1+0), x11 = __ldg(p1+1), x12 = __ldg(p1+2), x13 = __ldg(p1+3);
            a0 = fmaf(dw01.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 0, x02, x03, q2_0_u4_dp(q0, 0, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 0, x12, x13, q2_0_u4_dp(q2, 0, x10, x11, 0)), -sy1), a0);
            a1 = fmaf(dw01.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 8, x02, x03, q2_0_u4_dp(q0, 8, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 8, x12, x13, q2_0_u4_dp(q2, 8, x10, x11, 0)), -sy1), a1);
            a2 = fmaf(dw23.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 16, x02, x03, q2_0_u4_dp(q0, 16, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 16, x12, x13, q2_0_u4_dp(q2, 16, x10, x11, 0)), -sy1), a2);
            a3 = fmaf(dw23.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 24, x02, x03, q2_0_u4_dp(q0, 24, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 24, x12, x13, q2_0_u4_dp(q2, 24, x10, x11, 0)), -sy1), a3);
        }
        const float v0 = warp_reduce_sum8(a0), v1 = warp_reduce_sum8(a1);
        const float v2 = warp_reduce_sum8(a2), v3 = warp_reduce_sum8(a3);
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_q2_0_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, int n_descs, int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb64 = K >> 6, nb32 = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb64 * 288;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = ib; b < nb64; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_qw* y0 = x_base + (size_t)dp->tok_ids[m] * nb32 + b * 2;
                    const float dy0 = __ldg(&y0->ds.x), sy0 = __ldg(&y0->ds.y);
                    const int2* p0 = reinterpret_cast<const int2*>(y0->qs);
                    const int2 x00 = __ldg(p0+0), x01 = __ldg(p0+1), x02 = __ldg(p0+2), x03 = __ldg(p0+3);
                    acc0[m] = fmaf(dw01.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 0, x02, x03, q2_0_u4_dp(q0, 0, x00, x01, 0)), -sy0), acc0[m]);
                    acc1[m] = fmaf(dw01.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 8, x02, x03, q2_0_u4_dp(q0, 8, x00, x01, 0)), -sy0), acc1[m]);
                    acc2[m] = fmaf(dw23.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 16, x02, x03, q2_0_u4_dp(q0, 16, x00, x01, 0)), -sy0), acc2[m]);
                    acc3[m] = fmaf(dw23.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 24, x02, x03, q2_0_u4_dp(q0, 24, x00, x01, 0)), -sy0), acc3[m]);
                }
            }
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_qw* y1 = x_base + (size_t)dp->tok_ids[m] * nb32 + b * 2 + 1;
                    const float dy1 = __ldg(&y1->ds.x), sy1 = __ldg(&y1->ds.y);
                    const int2* p1 = reinterpret_cast<const int2*>(y1->qs);
                    const int2 x10 = __ldg(p1+0), x11 = __ldg(p1+1), x12 = __ldg(p1+2), x13 = __ldg(p1+3);
                    acc0[m] = fmaf(dw01.x, fmaf(dy1, (float)q2_0_u4_dp(q3, 0, x12, x13, q2_0_u4_dp(q2, 0, x10, x11, 0)), -sy1), acc0[m]);
                    acc1[m] = fmaf(dw01.y, fmaf(dy1, (float)q2_0_u4_dp(q3, 8, x12, x13, q2_0_u4_dp(q2, 8, x10, x11, 0)), -sy1), acc1[m]);
                    acc2[m] = fmaf(dw23.x, fmaf(dy1, (float)q2_0_u4_dp(q3, 16, x12, x13, q2_0_u4_dp(q2, 16, x10, x11, 0)), -sy1), acc2[m]);
                    acc3[m] = fmaf(dw23.y, fmaf(dy1, (float)q2_0_u4_dp(q3, 24, x12, x13, q2_0_u4_dp(q2, 24, x10, x11, 0)), -sy1), acc3[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]), v1 = warp_reduce_sum8(acc1[m]);
            const float v2 = warp_reduce_sum8(acc2[m]), v3 = warp_reduce_sum8(acc3[m]);
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

}
