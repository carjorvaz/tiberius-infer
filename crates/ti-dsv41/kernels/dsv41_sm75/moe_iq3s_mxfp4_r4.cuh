
__device__ __forceinline__ float e8m0_to_fp32_half_dev(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t)(e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int mxfp4_i8_x2(uint32_t nib) {
    const int v = (int)((0xc8643210u >> ((nib & 7u) << 2)) & 0xfu);
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ int pack_mxfp4_4(uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3) {
    const uint32_t b0 = (uint32_t)mxfp4_i8_x2(n0) & 0xffu;
    const uint32_t b1 = (uint32_t)mxfp4_i8_x2(n1) & 0xffu;
    const uint32_t b2 = (uint32_t)mxfp4_i8_x2(n2) & 0xffu;
    const uint32_t b3 = (uint32_t)mxfp4_i8_x2(n3) & 0xffu;
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ int mxfp4_chunk4_dp(uint4 qb4, int sh, int q_lo, int q_hi, int acc) {
    const uint32_t b0 = (qb4.x >> sh) & 0xffu;
    const uint32_t b1 = (qb4.y >> sh) & 0xffu;
    const uint32_t b2 = (qb4.z >> sh) & 0xffu;
    const uint32_t b3 = (qb4.w >> sh) & 0xffu;
    const int w_lo = pack_mxfp4_4(b0 & 0x0fu, b1 & 0x0fu, b2 & 0x0fu, b3 & 0x0fu);
    const int w_hi = pack_mxfp4_4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4);
    return __dp4a(w_lo, q_lo, __dp4a(w_hi, q_hi, acc));
}

__device__ __forceinline__ void store_dequant4_f16_mxfp4(
    __half* dst, uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3, float dw
) {
    __align__(8) __half2 p[2];
    p[0] = __floats2half2_rn(dw * (float)mxfp4_i8_x2(n0), dw * (float)mxfp4_i8_x2(n1));
    p[1] = __floats2half2_rn(dw * (float)mxfp4_i8_x2(n2), dw * (float)mxfp4_i8_x2(n3));
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(p);
}

__device__ __forceinline__ void iq3s_soa16_v2_dp32_row(
    int R,
    const uint4 ql_lo, const uint4 ql_hi, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4, int ib_odd,
    const uint32_t* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    const uint32_t qh_r = (qh4 >> sh) & 0xffu;
    const uint32_t i0 = ((ql_lo.x >> sh) & 0xffu) | ((qh_r & 1u) << 8);
    const uint32_t i1 = ((ql_lo.y >> sh) & 0xffu) | (((qh_r >> 1) & 1u) << 8);
    const uint32_t i2 = ((ql_lo.z >> sh) & 0xffu) | (((qh_r >> 2) & 1u) << 8);
    const uint32_t i3 = ((ql_lo.w >> sh) & 0xffu) | (((qh_r >> 3) & 1u) << 8);
    const uint32_t i4 = ((ql_hi.x >> sh) & 0xffu) | (((qh_r >> 4) & 1u) << 8);
    const uint32_t i5 = ((ql_hi.y >> sh) & 0xffu) | (((qh_r >> 5) & 1u) << 8);
    const uint32_t i6 = ((ql_hi.z >> sh) & 0xffu) | (((qh_r >> 6) & 1u) << 8);
    const uint32_t i7 = ((ql_hi.w >> sh) & 0xffu) | (((qh_r >> 7) & 1u) << 8);
    int dp = dp8_iq2_s8(make_uint2(s_grid[i0], s_grid[i1]), (sgn4.x >> sh) & 0xffu, q8_0, 0);
    dp = dp8_iq2_s8(make_uint2(s_grid[i2], s_grid[i3]), (sgn4.y >> sh) & 0xffu, q8_1, dp);
    dp = dp8_iq2_s8(make_uint2(s_grid[i4], s_grid[i5]), (sgn4.z >> sh) & 0xffu, q8_2, dp);
    dp = dp8_iq2_s8(make_uint2(s_grid[i6], s_grid[i7]), (sgn4.w >> sh) & 0xffu, q8_3, dp);
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls = (int)((((ib_odd ? (sc_b >> 4) : (sc_b & 0x0fu)) << 1)) | 1u);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq3s_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ bp, int lane, int g, int ib,
    const uint32_t* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy, float& a0, float& a1, float& a2, float& a3
) {
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 sgn4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int odd = ib & 1;
    iq3s_soa16_v2_dp32_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq3s_soa16_v2_dp32_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq3s_soa16_v2_dp32_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq3s_soa16_v2_dp32_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq3s_soa16_v2_grouped_row(
    int R,
    const uint4 ql_lo, const uint4 ql_hi, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4, int odd, float dw,
    const uint32_t* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls = (int)((((odd ? (sc_b >> 4) : (sc_b & 0x0fu)) << 1)) | 1u);
    const uint32_t qh_r = (qh4 >> sh) & 0xffu;
    const uint32_t i0 = ((ql_lo.x >> sh) & 0xffu) | ((qh_r & 1u) << 8);
    const uint32_t i1 = ((ql_lo.y >> sh) & 0xffu) | (((qh_r >> 1) & 1u) << 8);
    const uint32_t i2 = ((ql_lo.z >> sh) & 0xffu) | (((qh_r >> 2) & 1u) << 8);
    const uint32_t i3 = ((ql_lo.w >> sh) & 0xffu) | (((qh_r >> 3) & 1u) << 8);
    const uint32_t i4 = ((ql_hi.x >> sh) & 0xffu) | (((qh_r >> 4) & 1u) << 8);
    const uint32_t i5 = ((ql_hi.y >> sh) & 0xffu) | (((qh_r >> 5) & 1u) << 8);
    const uint32_t i6 = ((ql_hi.z >> sh) & 0xffu) | (((qh_r >> 6) & 1u) << 8);
    const uint32_t i7 = ((ql_hi.w >> sh) & 0xffu) | (((qh_r >> 7) & 1u) << 8);
    const uint2 g01 = make_uint2(s_grid[i0], s_grid[i1]);
    const uint2 g23 = make_uint2(s_grid[i2], s_grid[i3]);
    const uint2 g45 = make_uint2(s_grid[i4], s_grid[i5]);
    const uint2 g67 = make_uint2(s_grid[i6], s_grid[i7]);
    const uint32_t s0 = (sgn4.x >> sh) & 0xffu;
    const uint32_t s1 = (sgn4.y >> sh) & 0xffu;
    const uint32_t s2 = (sgn4.z >> sh) & 0xffu;
    const uint32_t s3 = (sgn4.w >> sh) & 0xffu;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            int dp = dp8_iq2_s8(g01, s0, __ldg(qp + 0), 0);
            dp = dp8_iq2_s8(g23, s1, __ldg(qp + 1), dp);
            dp = dp8_iq2_s8(g45, s2, __ldg(qp + 2), dp);
            dp = dp8_iq2_s8(g67, s3, __ldg(qp + 3), dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__device__ __forceinline__ void mxfp4_soa16_v2_dp32_row(
    int R,
    const uint4 q0, const uint4 q1, const uint4 q2, const uint4 q3,
    const uint32_t e4,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy, float& acc
) {
    const int sh = R * 8;
    const float dw = e8m0_to_fp32_half_dev((uint8_t)((e4 >> sh) & 0xffu));
    int dp = mxfp4_chunk4_dp(q0, sh, q8_0.x, q8_2.x, 0);
    dp = mxfp4_chunk4_dp(q1, sh, q8_0.y, q8_2.y, dp);
    dp = mxfp4_chunk4_dp(q2, sh, q8_1.x, q8_3.x, dp);
    dp = mxfp4_chunk4_dp(q3, sh, q8_1.y, q8_3.y, dp);
    acc = fmaf(dw * dy, (float)dp, acc);
}

__device__ __forceinline__ void mxfp4_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ bp, int lane,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy, float& a0, float& a1, float& a2, float& a3
) {
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
    mxfp4_soa16_v2_dp32_row(0, q0, q1, q2, q3, e4, q8_0, q8_1, q8_2, q8_3, dy, a0);
    mxfp4_soa16_v2_dp32_row(1, q0, q1, q2, q3, e4, q8_0, q8_1, q8_2, q8_3, dy, a1);
    mxfp4_soa16_v2_dp32_row(2, q0, q1, q2, q3, e4, q8_0, q8_1, q8_2, q8_3, dy, a2);
    mxfp4_soa16_v2_dp32_row(3, q0, q1, q2, q3, e4, q8_0, q8_1, q8_2, q8_3, dy, a3);
}

__device__ __forceinline__ void mxfp4_soa16_v2_grouped_row(
    int R,
    const uint4 q0, const uint4 q1, const uint4 q2, const uint4 q3,
    const uint32_t e4,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const float dw = e8m0_to_fp32_half_dev((uint8_t)((e4 >> sh) & 0xffu));
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
            int dp = mxfp4_chunk4_dp(q0, sh, x0.x, x2.x, 0);
            dp = mxfp4_chunk4_dp(q1, sh, x0.y, x2.y, dp);
            dp = mxfp4_chunk4_dp(q2, sh, x1.x, x3.x, dp);
            dp = mxfp4_chunk4_dp(q3, sh, x1.y, x3.y, dp);
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq3_s_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_grid,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 110;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int s_off = 74 + ib32 * 4 + l;
    const int qh_sh = l * 2;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 110;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint32_t qh = __ldg(blk + 66 + ib32);
        const uint32_t i0 = (uint32_t)__ldg(blk + q_off) | (((qh >> qh_sh) & 1u) << 8);
        const uint32_t i1 = (uint32_t)__ldg(blk + q_off + 1) | (((qh >> (qh_sh + 1)) & 1u) << 8);
        const uint32_t signs = __ldg(blk + s_off);
        const uint8_t sc_b = __ldg(blk + 106 + (ib32 >> 1));
        const int ls = (int)((((ib32 & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) << 1) | 1u);
        const float d_w_ls = d_w * (float)ls;
        const int w_lo = apply_sign4_i8(s_grid[i0], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_grid[i1], (signs >> 4) & 0x0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(d_w_ls * d_y, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void gemv_mxfp4_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 136;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int b_off = ib32 * 17;
    const int q_off = b_off + 1 + l * 4;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 136;
        const float dw = e8m0_to_fp32_half_dev(__ldg(blk + b_off));
        const uint32_t b0 = __ldg(blk + q_off + 0);
        const uint32_t b1 = __ldg(blk + q_off + 1);
        const uint32_t b2 = __ldg(blk + q_off + 2);
        const uint32_t b3 = __ldg(blk + q_off + 3);
        const int w_lo = pack_mxfp4_4(b0 & 0x0fu, b1 & 0x0fu, b2 & 0x0fu, b3 & 0x0fu);
        const int w_hi = pack_mxfp4_4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float dy = __ldg(&yb->ds.x);
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            const int dp = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__global__ void k_repack_iq3_s_soa16_oop(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 110;
    const size_t tile_bytes = (size_t)16 * (size_t)row_bytes;
    const uint8_t* src_tile = src + (size_t)tile * tile_bytes;
    uint8_t* dst_tile = dst + (size_t)tile * tile_bytes;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = 2 + ib * 8;
    const int s_base = 74 + ib * 4;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = dst_tile + (size_t)b * 1760;
        const uint8_t* r0 = src_tile + (size_t)(g * 4 + 0) * row_bytes + (size_t)b * 110;
        const uint8_t* r1 = src_tile + (size_t)(g * 4 + 1) * row_bytes + (size_t)b * 110;
        const uint8_t* r2 = src_tile + (size_t)(g * 4 + 2) * row_bytes + (size_t)b * 110;
        const uint8_t* r3 = src_tile + (size_t)(g * 4 + 3) * row_bytes + (size_t)b * 110;

        uint32_t qlo[4], qhi[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = q_base + l;
            const int o1 = q_base + 4 + l;
            const int os = s_base + l;
            qlo[l] = (uint32_t)__ldg(r0 + o0) | ((uint32_t)__ldg(r1 + o0) << 8)
                   | ((uint32_t)__ldg(r2 + o0) << 16) | ((uint32_t)__ldg(r3 + o0) << 24);
            qhi[l] = (uint32_t)__ldg(r0 + o1) | ((uint32_t)__ldg(r1 + o1) << 8)
                   | ((uint32_t)__ldg(r2 + o1) << 16) | ((uint32_t)__ldg(r3 + o1) << 24);
            sg[l]  = (uint32_t)__ldg(r0 + os) | ((uint32_t)__ldg(r1 + os) << 8)
                   | ((uint32_t)__ldg(r2 + os) << 16) | ((uint32_t)__ldg(r3 + os) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);
        const uint32_t qh4 = (uint32_t)__ldg(r0 + 66 + ib) | ((uint32_t)__ldg(r1 + 66 + ib) << 8)
                           | ((uint32_t)__ldg(r2 + 66 + ib) << 16) | ((uint32_t)__ldg(r3 + 66 + ib) << 24);
        reinterpret_cast<uint32_t*>(bp + 1536)[lane] = qh4;
        if ((ib & 1) == 0) {
            const int si = ib >> 1;
            const uint32_t sc4 = (uint32_t)__ldg(r0 + 106 + si) | ((uint32_t)__ldg(r1 + 106 + si) << 8)
                               | ((uint32_t)__ldg(r2 + 106 + si) << 16) | ((uint32_t)__ldg(r3 + 106 + si) << 24);
            reinterpret_cast<uint32_t*>(bp + 1664)[g * 4 + si] = sc4;
        }
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1728)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_mxfp4_soa16_oop(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 136;
    const size_t tile_bytes = (size_t)16 * (size_t)row_bytes;
    const uint8_t* src_tile = src + (size_t)tile * tile_bytes;
    uint8_t* dst_tile = dst + (size_t)tile * tile_bytes;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int b_off = ib * 17;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = dst_tile + (size_t)b * 2176;
        const uint8_t* r0 = src_tile + (size_t)(g * 4 + 0) * row_bytes + (size_t)b * 136 + b_off;
        const uint8_t* r1 = src_tile + (size_t)(g * 4 + 1) * row_bytes + (size_t)b * 136 + b_off;
        const uint8_t* r2 = src_tile + (size_t)(g * 4 + 2) * row_bytes + (size_t)b * 136 + b_off;
        const uint8_t* r3 = src_tile + (size_t)(g * 4 + 3) * row_bytes + (size_t)b * 136 + b_off;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = 1 + c * 4 + l;
                qw[l] = (uint32_t)__ldg(r0 + o) | ((uint32_t)__ldg(r1 + o) << 8)
                      | ((uint32_t)__ldg(r2 + o) << 16) | ((uint32_t)__ldg(r3 + o) << 24);
            }
            reinterpret_cast<uint4*>(bp + c * 512)[lane] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        const uint32_t e4 = (uint32_t)__ldg(r0) | ((uint32_t)__ldg(r1) << 8)
                          | ((uint32_t)__ldg(r2) << 16) | ((uint32_t)__ldg(r3) << 24);
        reinterpret_cast<uint32_t*>(bp + 2048)[lane] = e4;
    }
}

__global__ void k_repack_r4_to_soa16_iq1_m(
    const uint8_t* __restrict__ src_r4, uint8_t* __restrict__ dst_soa, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    const uint8_t* r4_grp = src_r4 + (size_t)rg * (size_t)nb * 232;
    uint8_t* dst_tile = dst_soa + (size_t)tile * (size_t)nb * 896;

    for (int b = warp; b < nb; b += 8) {
        const uint8_t* rb = r4_grp + (size_t)b * 232;
        uint8_t* blk_dst = dst_tile + (size_t)b * 896;
        uint32_t ql[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 4 + l;
            ql[l] = (uint32_t)__ldg(rb + 0 * 32 + o) | ((uint32_t)__ldg(rb + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(rb + 2 * 32 + o) << 16) | ((uint32_t)__ldg(rb + 3 * 32 + o) << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);

        const uint8_t* qhp = rb + 128;
        const int qo = ib * 2;
        const uint32_t b0_0 = __ldg(qhp + 0 * 16 + qo),     b0_1 = __ldg(qhp + 1 * 16 + qo);
        const uint32_t b0_2 = __ldg(qhp + 2 * 16 + qo),     b0_3 = __ldg(qhp + 3 * 16 + qo);
        const uint32_t b1_0 = __ldg(qhp + 0 * 16 + qo + 1), b1_1 = __ldg(qhp + 1 * 16 + qo + 1);
        const uint32_t b1_2 = __ldg(qhp + 2 * 16 + qo + 1), b1_3 = __ldg(qhp + 3 * 16 + qo + 1);
        const uint32_t h0 = (b0_0 & 0xfu) | ((b0_1 & 0xfu) << 4) | ((b0_2 & 0xfu) << 8) | ((b0_3 & 0xfu) << 12);
        const uint32_t h1 = (b0_0 >> 4)   | ((b0_1 >> 4) << 4)   | ((b0_2 >> 4) << 8)   | ((b0_3 >> 4) << 12);
        const uint32_t h2 = (b1_0 & 0xfu) | ((b1_1 & 0xfu) << 4) | ((b1_2 & 0xfu) << 8) | ((b1_3 & 0xfu) << 12);
        const uint32_t h3 = (b1_0 >> 4)   | ((b1_1 >> 4) << 4)   | ((b1_2 >> 4) << 8)   | ((b1_3 >> 4) << 12);
        reinterpret_cast<uint2*>(blk_dst + 512)[lane] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));

        if (ib == 0) {
            const uint16_t* dp = reinterpret_cast<const uint16_t*>(rb + 224);
            const uint32_t d01 = (uint32_t)__ldg(dp + 0) | ((uint32_t)__ldg(dp + 1) << 16);
            const uint32_t d23 = (uint32_t)__ldg(dp + 2) | ((uint32_t)__ldg(dp + 3) << 16);
            reinterpret_cast<uint2*>(blk_dst + 768)[g] = make_uint2(d01, d23);
        }

        const uint8_t* scp = rb + 192;
        const uint32_t c0 = __ldg(scp + 0 * 8 + ib);
        const uint32_t c1 = __ldg(scp + 1 * 8 + ib);
        const uint32_t c2 = __ldg(scp + 2 * 8 + ib);
        const uint32_t c3 = __ldg(scp + 3 * 8 + ib);
        const uint32_t s0_6 = ((c0 & 0x0fu) >> 1) | (((c0 >> 5) & 7u) << 3);
        const uint32_t s1_6 = ((c1 & 0x0fu) >> 1) | (((c1 >> 5) & 7u) << 3);
        const uint32_t s2_6 = ((c2 & 0x0fu) >> 1) | (((c2 >> 5) & 7u) << 3);
        const uint32_t s3_6 = ((c3 & 0x0fu) >> 1) | (((c3 >> 5) & 7u) << 3);
        const uint32_t sc24 = s0_6 | (s1_6 << 6) | (s2_6 << 12) | (s3_6 << 18);

        const uint32_t sc_next = __shfl_sync(0xffffffffu, sc24, (g << 3) | ((ib + 1) & 7));
        uint32_t* sc_dst = reinterpret_cast<uint32_t*>(blk_dst + 800 + g * 24);
        if (ib == 0)      sc_dst[0] = sc24 | (sc_next << 24);
        else if (ib == 1) sc_dst[1] = (sc24 >> 8) | (sc_next << 16);
        else if (ib == 2) sc_dst[2] = (sc24 >> 16) | (sc_next << 8);
        else if (ib == 4) sc_dst[3] = sc24 | (sc_next << 24);
        else if (ib == 5) sc_dst[4] = (sc24 >> 8) | (sc_next << 16);
        else if (ib == 6) sc_dst[5] = (sc24 >> 16) | (sc_next << 8);
    }
}

__global__ void k_repack_r4_to_soa16_iq2_xxs(
    const uint8_t* __restrict__ src_r4, uint8_t* __restrict__ dst_soa, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    const uint8_t* r4_grp = src_r4 + (size_t)rg * (size_t)nb * 280;
    uint8_t* dst_tile = dst_soa + (size_t)tile * (size_t)nb * 1056;

    for (int b = warp; b < nb; b += 8) {
        const uint8_t* rb = r4_grp + (size_t)b * 280;
        uint8_t* blk_dst = dst_tile + (size_t)b * 1056;
        uint32_t ql[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 4 + l;
            ql[l] = (uint32_t)__ldg(rb + 0 * 32 + o) | ((uint32_t)__ldg(rb + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(rb + 2 * 32 + o) << 16) | ((uint32_t)__ldg(rb + 3 * 32 + o) << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);

        const uint8_t* sp = rb + 128;
        const uint8_t* scp = rb + 256;
        uint32_t a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t sc_b = __ldg(scp + k * 4 + (ib >> 1));
            const uint32_t sc_n = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
            const int so = k * 32 + ib * 4;
            const uint32_t s0 = (uint32_t)__ldg(sp + so + 0) & 0x7fu;
            const uint32_t s1 = (uint32_t)__ldg(sp + so + 1) & 0x7fu;
            const uint32_t s2 = (uint32_t)__ldg(sp + so + 2) & 0x7fu;
            const uint32_t s3 = (uint32_t)__ldg(sp + so + 3) & 0x7fu;
            a[k] = s0 | (s1 << 7) | (s2 << 14) | (s3 << 21) | (sc_n << 28);
        }
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(a[0], a[1], a[2], a[3]);

        if (ib == 0) {
            const uint16_t* dp = reinterpret_cast<const uint16_t*>(rb + 272);
            const uint32_t d01 = (uint32_t)__ldg(dp + 0) | ((uint32_t)__ldg(dp + 1) << 16);
            const uint32_t d23 = (uint32_t)__ldg(dp + 2) | ((uint32_t)__ldg(dp + 3) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1024)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_r4_to_soa16_iq2_xs(
    const uint8_t* __restrict__ src_r4, uint8_t* __restrict__ dst_soa, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    const uint8_t* r4_grp = src_r4 + (size_t)rg * (size_t)nb * 312;
    uint8_t* dst_tile = dst_soa + (size_t)tile * (size_t)nb * 1184;

    for (int b = warp; b < nb; b += 8) {
        const uint8_t* rb = r4_grp + (size_t)b * 312;
        uint8_t* blk_dst = dst_tile + (size_t)b * 1184;
        const uint32_t* hip = reinterpret_cast<const uint32_t*>(rb + 128);
        const uint8_t* sp = rb + 144;
        uint32_t q[4][4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t hi = __ldg(hip + k);
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int gi = ib * 4 + l;
                const uint32_t lo = __ldg(rb + k * 32 + gi);
                const uint32_t hb = (hi >> gi) & 1u;
                const uint32_t s7 = (uint32_t)__ldg(sp + k * 32 + gi) & 0x7fu;
                q[k][l] = lo | (hb << 8) | (s7 << 9);
            }
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(
            q[0][0] | (q[1][0] << 16),
            q[2][0] | (q[3][0] << 16),
            q[0][1] | (q[1][1] << 16),
            q[2][1] | (q[3][1] << 16)
        );
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(
            q[0][2] | (q[1][2] << 16),
            q[2][2] | (q[3][2] << 16),
            q[0][3] | (q[1][3] << 16),
            q[2][3] | (q[3][3] << 16)
        );
        const uint8_t* scp = rb + 272;
        const uint32_t sc4 = (uint32_t)__ldg(scp + 0 * 8 + ib)
                           | ((uint32_t)__ldg(scp + 1 * 8 + ib) << 8)
                           | ((uint32_t)__ldg(scp + 2 * 8 + ib) << 16)
                           | ((uint32_t)__ldg(scp + 3 * 8 + ib) << 24);
        reinterpret_cast<uint32_t*>(blk_dst + 1024)[lane] = sc4;
        if (ib == 0) {
            const uint16_t* dp = reinterpret_cast<const uint16_t*>(rb + 304);
            const uint32_t d01 = (uint32_t)__ldg(dp + 0) | ((uint32_t)__ldg(dp + 1) << 16);
            const uint32_t d23 = (uint32_t)__ldg(dp + 2) | ((uint32_t)__ldg(dp + 3) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1152)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_r4_to_soa16_iq2_s(
    const uint8_t* __restrict__ src_r4, uint8_t* __restrict__ dst_soa, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    const uint8_t* r4_grp = src_r4 + (size_t)rg * (size_t)nb * 328;
    uint8_t* dst_tile = dst_soa + (size_t)tile * (size_t)nb * 1312;

    for (int b = warp; b < nb; b += 8) {
        const uint8_t* rb = r4_grp + (size_t)b * 328;
        uint8_t* blk_dst = dst_tile + (size_t)b * 1312;
        const uint8_t* sp = rb + 128;
        uint32_t ql[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 4 + l;
            ql[l] = (uint32_t)__ldg(rb + 0 * 32 + o) | ((uint32_t)__ldg(rb + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(rb + 2 * 32 + o) << 16) | ((uint32_t)__ldg(rb + 3 * 32 + o) << 24);
            sg[l] = (uint32_t)__ldg(sp + 0 * 32 + o) | ((uint32_t)__ldg(sp + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(sp + 2 * 32 + o) << 16) | ((uint32_t)__ldg(sp + 3 * 32 + o) << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);

        const uint8_t* qhp = rb + 256;
        const uint32_t qh4 = (uint32_t)__ldg(qhp + 0 * 8 + ib) | ((uint32_t)__ldg(qhp + 1 * 8 + ib) << 8)
                           | ((uint32_t)__ldg(qhp + 2 * 8 + ib) << 16) | ((uint32_t)__ldg(qhp + 3 * 8 + ib) << 24);
        reinterpret_cast<uint32_t*>(blk_dst + 1024)[lane] = qh4;

        const uint8_t* scp = rb + 288;
        const uint32_t sc4 = (uint32_t)__ldg(scp + 0 * 8 + ib) | ((uint32_t)__ldg(scp + 1 * 8 + ib) << 8)
                           | ((uint32_t)__ldg(scp + 2 * 8 + ib) << 16) | ((uint32_t)__ldg(scp + 3 * 8 + ib) << 24);
        reinterpret_cast<uint32_t*>(blk_dst + 1152)[lane] = sc4;

        if (ib == 0) {
            const uint16_t* dp = reinterpret_cast<const uint16_t*>(rb + 320);
            const uint32_t d01 = (uint32_t)__ldg(dp + 0) | ((uint32_t)__ldg(dp + 1) << 16);
            const uint32_t d23 = (uint32_t)__ldg(dp + 2) | ((uint32_t)__ldg(dp + 3) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1280)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_r4_to_soa16_iq3_xxs(
    const uint8_t* __restrict__ src_r4, uint8_t* __restrict__ dst_soa, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    const uint8_t* r4_grp = src_r4 + (size_t)rg * (size_t)nb * 408;
    uint8_t* dst_tile = dst_soa + (size_t)tile * (size_t)nb * 1568;

    for (int b = warp; b < nb; b += 8) {
        const uint8_t* rb = r4_grp + (size_t)b * 408;
        uint8_t* blk_dst = dst_tile + (size_t)b * 1568;
        uint32_t qlo[4], qhi[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = ib * 8 + l;
            const int o1 = ib * 8 + 4 + l;
            qlo[l] = (uint32_t)__ldg(rb + 0 * 64 + o0) | ((uint32_t)__ldg(rb + 1 * 64 + o0) << 8)
                   | ((uint32_t)__ldg(rb + 2 * 64 + o0) << 16) | ((uint32_t)__ldg(rb + 3 * 64 + o0) << 24);
            qhi[l] = (uint32_t)__ldg(rb + 0 * 64 + o1) | ((uint32_t)__ldg(rb + 1 * 64 + o1) << 8)
                   | ((uint32_t)__ldg(rb + 2 * 64 + o1) << 16) | ((uint32_t)__ldg(rb + 3 * 64 + o1) << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);

        const uint8_t* sp = rb + 256;
        const uint8_t* scp = rb + 384;
        uint32_t a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t sc_b = __ldg(scp + k * 4 + (ib >> 1));
            const uint32_t sc_n = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
            const int so = k * 32 + ib * 4;
            const uint32_t s0 = (uint32_t)__ldg(sp + so + 0) & 0x7fu;
            const uint32_t s1 = (uint32_t)__ldg(sp + so + 1) & 0x7fu;
            const uint32_t s2 = (uint32_t)__ldg(sp + so + 2) & 0x7fu;
            const uint32_t s3 = (uint32_t)__ldg(sp + so + 3) & 0x7fu;
            a[k] = s0 | (s1 << 7) | (s2 << 14) | (s3 << 21) | (sc_n << 28);
        }
        reinterpret_cast<uint4*>(blk_dst + 1024)[lane] = make_uint4(a[0], a[1], a[2], a[3]);

        if (ib == 0) {
            const uint16_t* dp = reinterpret_cast<const uint16_t*>(rb + 400);
            const uint32_t d01 = (uint32_t)__ldg(dp + 0) | ((uint32_t)__ldg(dp + 1) << 16);
            const uint32_t d23 = (uint32_t)__ldg(dp + 2) | ((uint32_t)__ldg(dp + 3) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1536)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_r4_to_soa16_iq3_s(
    const uint8_t* __restrict__ src_r4, uint8_t* __restrict__ dst_soa, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    const uint8_t* r4_grp = src_r4 + (size_t)rg * (size_t)nb * 440;
    uint8_t* dst_tile = dst_soa + (size_t)tile * (size_t)nb * 1760;

    for (int b = warp; b < nb; b += 8) {
        const uint8_t* rb = r4_grp + (size_t)b * 440;
        uint8_t* bp = dst_tile + (size_t)b * 1760;
        const uint8_t* sp = rb + 256;
        uint32_t qlo[4], qhi[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = ib * 8 + l;
            const int o1 = ib * 8 + 4 + l;
            const int os = ib * 4 + l;
            qlo[l] = (uint32_t)__ldg(rb + 0 * 64 + o0) | ((uint32_t)__ldg(rb + 1 * 64 + o0) << 8)
                   | ((uint32_t)__ldg(rb + 2 * 64 + o0) << 16) | ((uint32_t)__ldg(rb + 3 * 64 + o0) << 24);
            qhi[l] = (uint32_t)__ldg(rb + 0 * 64 + o1) | ((uint32_t)__ldg(rb + 1 * 64 + o1) << 8)
                   | ((uint32_t)__ldg(rb + 2 * 64 + o1) << 16) | ((uint32_t)__ldg(rb + 3 * 64 + o1) << 24);
            sg[l]  = (uint32_t)__ldg(sp + 0 * 32 + os) | ((uint32_t)__ldg(sp + 1 * 32 + os) << 8)
                   | ((uint32_t)__ldg(sp + 2 * 32 + os) << 16) | ((uint32_t)__ldg(sp + 3 * 32 + os) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);

        const uint8_t* qhp = rb + 384;
        const uint32_t qh4 = (uint32_t)__ldg(qhp + 0 * 8 + ib) | ((uint32_t)__ldg(qhp + 1 * 8 + ib) << 8)
                           | ((uint32_t)__ldg(qhp + 2 * 8 + ib) << 16) | ((uint32_t)__ldg(qhp + 3 * 8 + ib) << 24);
        reinterpret_cast<uint32_t*>(bp + 1536)[lane] = qh4;

        if ((ib & 1) == 0) {
            const int si = ib >> 1;
            const uint8_t* scp = rb + 416;
            const uint32_t sc4 = (uint32_t)__ldg(scp + 0 * 4 + si) | ((uint32_t)__ldg(scp + 1 * 4 + si) << 8)
                               | ((uint32_t)__ldg(scp + 2 * 4 + si) << 16) | ((uint32_t)__ldg(scp + 3 * 4 + si) << 24);
            reinterpret_cast<uint32_t*>(bp + 1664)[g * 4 + si] = sc4;
        }
        if (ib == 0) {
            const uint16_t* dp = reinterpret_cast<const uint16_t*>(rb + 432);
            const uint32_t d01 = (uint32_t)__ldg(dp + 0) | ((uint32_t)__ldg(dp + 1) << 16);
            const uint32_t d23 = (uint32_t)__ldg(dp + 2) | ((uint32_t)__ldg(dp + 3) << 16);
            reinterpret_cast<uint2*>(bp + 1728)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_r4_to_soa16_mxfp4(
    const uint8_t* __restrict__ src_r4, uint8_t* __restrict__ dst_soa, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    const uint8_t* r4_grp = src_r4 + (size_t)rg * (size_t)nb * 544;
    uint8_t* dst_tile = dst_soa + (size_t)tile * (size_t)nb * 2176;

    for (int b = warp; b < nb; b += 8) {
        const uint8_t* rb = r4_grp + (size_t)b * 544;
        uint8_t* bp = dst_tile + (size_t)b * 2176;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = ib * 16 + c * 4 + l;
                qw[l] = (uint32_t)__ldg(rb + 0 * 128 + o) | ((uint32_t)__ldg(rb + 1 * 128 + o) << 8)
                      | ((uint32_t)__ldg(rb + 2 * 128 + o) << 16) | ((uint32_t)__ldg(rb + 3 * 128 + o) << 24);
            }
            reinterpret_cast<uint4*>(bp + c * 512)[lane] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        const uint8_t* ep = rb + 512;
        const uint32_t e4 = (uint32_t)__ldg(ep + 0 * 8 + ib) | ((uint32_t)__ldg(ep + 1 * 8 + ib) << 8)
                          | ((uint32_t)__ldg(ep + 2 * 8 + ib) << 16) | ((uint32_t)__ldg(ep + 3 * 8 + ib) << 24);
        reinterpret_cast<uint32_t*>(bp + 2048)[lane] = e4;
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq3_s_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint32_t* __restrict__ iq3s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[512];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq3s_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1760, lane, g, ib, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0);
        const float v1 = warp_reduce_sum8(a1);
        const float v2 = warp_reduce_sum8(a2);
        const float v3 = warp_reduce_sum8(a3);

        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq3_s_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint32_t* __restrict__ iq3s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq3s_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1760, lane, g, ib, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_moe_grouped_iq3_s_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint32_t* __restrict__ iq3s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[512];
    __shared__ float s_gu[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 sgn4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3s_soa16_v2_grouped_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq3s_soa16_v2_grouped_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq3s_soa16_v2_grouped_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq3s_soa16_v2_grouped_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]);
                const float v1 = warp_reduce_sum8(acc1[m]);
                const float v2 = warp_reduce_sum8(acc2[m]);
                const float v3 = warp_reduce_sum8(acc3[m]);
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_moe_grouped_iq3_s_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint32_t* __restrict__ iq3s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 sgn4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int mb = dp->mid_base;
            const int b_ib = b * 8 + ib;
            iq3s_soa16_v2_grouped_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq3s_soa16_v2_grouped_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq3s_soa16_v2_grouped_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq3s_soa16_v2_grouped_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq3_s_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3s_grid,
    int M, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1760;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 sgn4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3s_soa16_v2_grouped_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq3s_soa16_v2_grouped_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq3s_soa16_v2_grouped_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq3s_soa16_v2_grouped_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]);
                const float v1 = warp_reduce_sum8(acc1[m]);
                const float v2 = warp_reduce_sum8(acc2[m]);
                const float v3 = warp_reduce_sum8(acc3[m]);
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_s_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint32_t* __restrict__ iq3s_grid,
    int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1760 + (size_t)b * 1760;
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 sgn4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc_b = (sc4 >> sh) & 0xffu;
        const float db = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
        const uint32_t qh_r = (qh4 >> sh) & 0xffu;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq2_s8(out +  0, make_uint2(s_grid[((ql_lo.x >> sh) & 0xffu) | ((qh_r & 1u) << 8)], s_grid[((ql_lo.y >> sh) & 0xffu) | (((qh_r >> 1) & 1u) << 8)]), (sgn4.x >> sh) & 0xffu, db);
        store_dequant8_f16_iq2_s8(out +  8, make_uint2(s_grid[((ql_lo.z >> sh) & 0xffu) | (((qh_r >> 2) & 1u) << 8)], s_grid[((ql_lo.w >> sh) & 0xffu) | (((qh_r >> 3) & 1u) << 8)]), (sgn4.y >> sh) & 0xffu, db);
        store_dequant8_f16_iq2_s8(out + 16, make_uint2(s_grid[((ql_hi.x >> sh) & 0xffu) | (((qh_r >> 4) & 1u) << 8)], s_grid[((ql_hi.y >> sh) & 0xffu) | (((qh_r >> 5) & 1u) << 8)]), (sgn4.z >> sh) & 0xffu, db);
        store_dequant8_f16_iq2_s8(out + 24, make_uint2(s_grid[((ql_hi.z >> sh) & 0xffu) | (((qh_r >> 6) & 1u) << 8)], s_grid[((ql_hi.w >> sh) & 0xffu) | (((qh_r >> 7) & 1u) << 8)]), (sgn4.w >> sh) & 0xffu, db);
    }
}

__global__ void k_gemv_iq3_s_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3s_grid,
    int M, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq3_s_q8_1_impl<1>(W, X_q8_1, Y, s_grid, n, N, K); break;
        case 2: gemv_iq3_s_q8_1_impl<2>(W, X_q8_1, Y, s_grid, n, N, K); break;
        case 3: gemv_iq3_s_q8_1_impl<3>(W, X_q8_1, Y, s_grid, n, N, K); break;
        case 4: gemv_iq3_s_q8_1_impl<4>(W, X_q8_1, Y, s_grid, n, N, K); break;
        case 5: gemv_iq3_s_q8_1_impl<5>(W, X_q8_1, Y, s_grid, n, N, K); break;
        case 6: gemv_iq3_s_q8_1_impl<6>(W, X_q8_1, Y, s_grid, n, N, K); break;
        case 7: gemv_iq3_s_q8_1_impl<7>(W, X_q8_1, Y, s_grid, n, N, K); break;
        case 8: gemv_iq3_s_q8_1_impl<8>(W, X_q8_1, Y, s_grid, n, N, K); break;
        default: break;
    }
}

__global__ void k_dequant_iq3_s_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint32_t* __restrict__ iq3s_grid,
    int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 110;
    const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint32_t qh = __ldg(blk + 66 + ib32);
    const uint32_t i0 = (uint32_t)__ldg(blk + 2 + ib32 * 8 + l * 2) | (((qh >> (l * 2)) & 1u) << 8);
    const uint32_t i1 = (uint32_t)__ldg(blk + 2 + ib32 * 8 + l * 2 + 1) | (((qh >> (l * 2 + 1)) & 1u) << 8);
    const uint32_t signs = __ldg(blk + 74 + ib32 * 4 + l);
    const uint8_t sc_b = __ldg(blk + 106 + (ib32 >> 1));
    const float db = d_w * (float)(2u * ((ib32 & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    store_dequant8_f16_iq2_s8(out, make_uint2(s_grid[i0], s_grid[i1]), signs, db);
}

__global__ void k_moe6_iq3_s_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint32_t* __restrict__ iq3s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 110;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int s_off = 74 + ib32 * 4 + l;
    const int qh_sh = l * 2;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 110;
        const uint8_t* bu = wu_row + (size_t)b * 110;
        const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
        const uint32_t qhg = __ldg(bg + 66 + ib32);
        const uint32_t ig0 = (uint32_t)__ldg(bg + q_off) | (((qhg >> qh_sh) & 1u) << 8);
        const uint32_t ig1 = (uint32_t)__ldg(bg + q_off + 1) | (((qhg >> (qh_sh + 1)) & 1u) << 8);
        const uint32_t sg = __ldg(bg + s_off);
        const uint8_t scg = __ldg(bg + 106 + (ib32 >> 1));
        const float lsg = (float)(2u * ((ib32 & 1) ? (scg >> 4) : (scg & 0x0fu)) + 1u);

        const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
        const uint32_t qhu = __ldg(bu + 66 + ib32);
        const uint32_t iu0 = (uint32_t)__ldg(bu + q_off) | (((qhu >> qh_sh) & 1u) << 8);
        const uint32_t iu1 = (uint32_t)__ldg(bu + q_off + 1) | (((qhu >> (qh_sh + 1)) & 1u) << 8);
        const uint32_t su = __ldg(bu + s_off);
        const uint8_t scu = __ldg(bu + 106 + (ib32 >> 1));
        const float lsu = (float)(2u * ((ib32 & 1) ? (scu >> 4) : (scu & 0x0fu)) + 1u);

        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        acc_g += (dwg * lsg * dy) * (float)dp8_iq2_s8(make_uint2(s_grid[ig0], s_grid[ig1]), sg, q8, 0);
        acc_u += (dwu * lsu * dy) * (float)dp8_iq2_s8(make_uint2(s_grid[iu0], s_grid[iu1]), su, q8, 0);
    }

    const float g = warp_reduce_sum(acc_g);
    const float u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_iq3_s_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint32_t* __restrict__ iq3s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 110;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5);
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int s_off = 74 + ib32 * 4 + l;
    const int qh_sh = l * 2;
    float a0 = 0.0f, a1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = wd0 + (size_t)b * 110;
        const uint8_t* b1 = wd1 + (size_t)b * 110;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(b0)));
        const uint32_t qh0 = __ldg(b0 + 66 + ib32);
        const uint32_t i00 = (uint32_t)__ldg(b0 + q_off) | (((qh0 >> qh_sh) & 1u) << 8);
        const uint32_t i01 = (uint32_t)__ldg(b0 + q_off + 1) | (((qh0 >> (qh_sh + 1)) & 1u) << 8);
        const uint32_t s0 = __ldg(b0 + s_off);
        const uint8_t sc0 = __ldg(b0 + 106 + (ib32 >> 1));
        const float ls0 = (float)(2u * ((ib32 & 1) ? (sc0 >> 4) : (sc0 & 0x0fu)) + 1u);

        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(b1)));
        const uint32_t qh1 = __ldg(b1 + 66 + ib32);
        const uint32_t i10 = (uint32_t)__ldg(b1 + q_off) | (((qh1 >> qh_sh) & 1u) << 8);
        const uint32_t i11 = (uint32_t)__ldg(b1 + q_off + 1) | (((qh1 >> (qh_sh + 1)) & 1u) << 8);
        const uint32_t s1 = __ldg(b1 + s_off);
        const uint8_t sc1 = __ldg(b1 + 106 + (ib32 >> 1));
        const float ls1 = (float)(2u * ((ib32 & 1) ? (sc1 >> 4) : (sc1 & 0x0fu)) + 1u);

        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        a0 += (dw0 * ls0 * dy) * (float)dp8_iq2_s8(make_uint2(s_grid[i00], s_grid[i01]), s0, q8, 0);
        a1 += (dw1 * ls1 * dy) * (float)dp8_iq2_s8(make_uint2(s_grid[i10], s_grid[i11]), s1, q8, 0);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq3_s_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint32_t* __restrict__ iq3s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[512];
    __shared__ float s_mid[4][32];
    if (threadIdx.x < 512) {
        s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 110;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int s_off = 74 + ib32 * 4 + l;
    const int qh_sh = l * 2;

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
                const uint8_t* bg = wg_row + (size_t)b * 110;
                const uint8_t* bu = wu_row + (size_t)b * 110;
                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
                const uint32_t qhg = __ldg(bg + 66 + ib32);
                const uint32_t ig0 = (uint32_t)__ldg(bg + q_off) | (((qhg >> qh_sh) & 1u) << 8);
                const uint32_t ig1 = (uint32_t)__ldg(bg + q_off + 1) | (((qhg >> (qh_sh + 1)) & 1u) << 8);
                const uint32_t sg = __ldg(bg + s_off);
                const uint8_t scg = __ldg(bg + 106 + (ib32 >> 1));
                const float dwg_ls = dwg * (float)(2u * ((ib32 & 1) ? (scg >> 4) : (scg & 0x0fu)) + 1u);
                const int wg_lo = apply_sign4_i8(s_grid[ig0], sg & 0x0fu);
                const int wg_hi = apply_sign4_i8(s_grid[ig1], (sg >> 4) & 0x0fu);

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
                const uint32_t qhu = __ldg(bu + 66 + ib32);
                const uint32_t iu0 = (uint32_t)__ldg(bu + q_off) | (((qhu >> qh_sh) & 1u) << 8);
                const uint32_t iu1 = (uint32_t)__ldg(bu + q_off + 1) | (((qhu >> (qh_sh + 1)) & 1u) << 8);
                const uint32_t su = __ldg(bu + s_off);
                const uint8_t scu = __ldg(bu + 106 + (ib32 >> 1));
                const float dwu_ls = dwu * (float)(2u * ((ib32 & 1) ? (scu >> 4) : (scu & 0x0fu)) + 1u);
                const int wu_lo = apply_sign4_i8(s_grid[iu0], su & 0x0fu);
                const int wu_hi = apply_sign4_i8(s_grid[iu1], (su >> 4) & 0x0fu);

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
                const float g = warp_reduce_sum(ag[m]);
                const float u = warp_reduce_sum(au[m]);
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

__global__ void k_moe_grouped_iq3_s_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint32_t* __restrict__ iq3s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 110;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int s_off = 74 + ib32 * 4 + l;
    const int qh_sh = l * 2;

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
            const uint8_t* blk = wd + (size_t)b * 110;
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
            const uint32_t qh = __ldg(blk + 66 + ib32);
            const uint32_t i0 = (uint32_t)__ldg(blk + q_off) | (((qh >> qh_sh) & 1u) << 8);
            const uint32_t i1 = (uint32_t)__ldg(blk + q_off + 1) | (((qh >> (qh_sh + 1)) & 1u) << 8);
            const uint32_t s = __ldg(blk + s_off);
            const uint8_t sc = __ldg(blk + 106 + (ib32 >> 1));
            const float dw_ls = dw * (float)(2u * ((ib32 & 1) ? (sc >> 4) : (sc & 0x0fu)) + 1u);
            const int w_lo = apply_sign4_i8(s_grid[i0], s & 0x0fu);
            const int w_hi = apply_sign4_i8(s_grid[i1], (s >> 4) & 0x0fu);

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
                const float v = warp_reduce_sum(acc[m]) * __ldg(&dp->weights[m]);
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_mxfp4_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ float s_gu[128];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            mxfp4_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 2176, lane,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0);
        const float v1 = warp_reduce_sum8(a1);
        const float v2 = warp_reduce_sum8(a2);
        const float v3 = warp_reduce_sum8(a3);

        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_mxfp4_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_hits, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            mxfp4_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 2176, lane,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_mxfp4_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ float s_gu[512];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            mxfp4_soa16_v2_grouped_row(0, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            mxfp4_soa16_v2_grouped_row(1, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            mxfp4_soa16_v2_grouped_row(2, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            mxfp4_soa16_v2_grouped_row(3, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]);
                const float v1 = warp_reduce_sum8(acc1[m]);
                const float v2 = warp_reduce_sum8(acc2[m]);
                const float v3 = warp_reduce_sum8(acc3[m]);
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_moe_grouped_mxfp4_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    int n_descs, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int mb = dp->mid_base;
            const int b_ib = b * 8 + ib;
            mxfp4_soa16_v2_grouped_row(0, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            mxfp4_soa16_v2_grouped_row(1, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            mxfp4_soa16_v2_grouped_row(2, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            mxfp4_soa16_v2_grouped_row(3, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_mxfp4_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 2176;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            mxfp4_soa16_v2_grouped_row(0, q0, q1, q2, q3, e4, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            mxfp4_soa16_v2_grouped_row(1, q0, q1, q2, q3, e4, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            mxfp4_soa16_v2_grouped_row(2, q0, q1, q2, q3, e4, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            mxfp4_soa16_v2_grouped_row(3, q0, q1, q2, q3, e4, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]);
                const float v1 = warp_reduce_sum8(acc1[m]);
                const float v2 = warp_reduce_sum8(acc2[m]);
                const float v3 = warp_reduce_sum8(acc3[m]);
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_mxfp4_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 2176 + (size_t)b * 2176;
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = e8m0_to_fp32_half_dev((uint8_t)((e4 >> sh) & 0xffu));
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        const uint4 qs[4] = {q0, q1, q2, q3};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t b0 = (qs[c].x >> sh) & 0xffu;
            const uint32_t b1 = (qs[c].y >> sh) & 0xffu;
            const uint32_t b2 = (qs[c].z >> sh) & 0xffu;
            const uint32_t b3 = (qs[c].w >> sh) & 0xffu;
            store_dequant4_f16_mxfp4(out + c * 4,      b0 & 0x0fu, b1 & 0x0fu, b2 & 0x0fu, b3 & 0x0fu, dw);
            store_dequant4_f16_mxfp4(out + 16 + c * 4, b0 >> 4,    b1 >> 4,    b2 >> 4,    b3 >> 4,    dw);
        }
    }
}

__global__ void k_gemv_mxfp4_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_mxfp4_q8_1_impl<1>(W, X_q8_1, Y, n, N, K); break;
        case 2: gemv_mxfp4_q8_1_impl<2>(W, X_q8_1, Y, n, N, K); break;
        case 3: gemv_mxfp4_q8_1_impl<3>(W, X_q8_1, Y, n, N, K); break;
        case 4: gemv_mxfp4_q8_1_impl<4>(W, X_q8_1, Y, n, N, K); break;
        case 5: gemv_mxfp4_q8_1_impl<5>(W, X_q8_1, Y, n, N, K); break;
        case 6: gemv_mxfp4_q8_1_impl<6>(W, X_q8_1, Y, n, N, K); break;
        case 7: gemv_mxfp4_q8_1_impl<7>(W, X_q8_1, Y, n, N, K); break;
        case 8: gemv_mxfp4_q8_1_impl<8>(W, X_q8_1, Y, n, N, K); break;
        default: break;
    }
}

__global__ void k_dequant_mxfp4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* blk = W + (size_t)blk_idx * 136 + ib32 * 17;
    const float dw = e8m0_to_fp32_half_dev(__ldg(blk));
    const uint32_t b0 = __ldg(blk + 1 + l * 4 + 0);
    const uint32_t b1 = __ldg(blk + 1 + l * 4 + 1);
    const uint32_t b2 = __ldg(blk + 1 + l * 4 + 2);
    const uint32_t b3 = __ldg(blk + 1 + l * 4 + 3);
    __half* out = dst + (size_t)blk_idx * 256 + ib32 * 32;
    store_dequant4_f16_mxfp4(out + l * 4,      b0 & 0x0fu, b1 & 0x0fu, b2 & 0x0fu, b3 & 0x0fu, dw);
    store_dequant4_f16_mxfp4(out + 16 + l * 4, b0 >> 4,    b1 >> 4,    b2 >> 4,    b3 >> 4,    dw);
}

__global__ void k_moe6_mxfp4_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    int n_hits, int ff_exp, int K, float clamp
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 136;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int b_off = ib32 * 17;
    const int q_off = b_off + 1 + l * 4;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 136;
        const uint8_t* bu = wu_row + (size_t)b * 136;
        const float dwg = e8m0_to_fp32_half_dev(__ldg(bg + b_off));
        const uint32_t bg0 = __ldg(bg + q_off + 0), bg1 = __ldg(bg + q_off + 1);
        const uint32_t bg2 = __ldg(bg + q_off + 2), bg3 = __ldg(bg + q_off + 3);
        const int wg_lo = pack_mxfp4_4(bg0 & 0x0fu, bg1 & 0x0fu, bg2 & 0x0fu, bg3 & 0x0fu);
        const int wg_hi = pack_mxfp4_4(bg0 >> 4, bg1 >> 4, bg2 >> 4, bg3 >> 4);

        const float dwu = e8m0_to_fp32_half_dev(__ldg(bu + b_off));
        const uint32_t bu0 = __ldg(bu + q_off + 0), bu1 = __ldg(bu + q_off + 1);
        const uint32_t bu2 = __ldg(bu + q_off + 2), bu3 = __ldg(bu + q_off + 3);
        const int wu_lo = pack_mxfp4_4(bu0 & 0x0fu, bu1 & 0x0fu, bu2 & 0x0fu, bu3 & 0x0fu);
        const int wu_hi = pack_mxfp4_4(bu0 >> 4, bu1 >> 4, bu2 >> 4, bu3 >> 4);

        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        const int q_lo = __ldg(qp + l);
        const int q_hi = __ldg(qp + 4 + l);
        acc_g += (dwg * dy) * (float)__dp4a(wg_lo, q_lo, __dp4a(wg_hi, q_hi, 0));
        acc_u += (dwu * dy) * (float)__dp4a(wu_lo, q_lo, __dp4a(wu_hi, q_hi, 0));
    }

    const float g = warp_reduce_sum(acc_g);
    const float u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_mxfp4_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    int n_hits, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 136;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5);
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int b_off = ib32 * 17;
    const int q_off = b_off + 1 + l * 4;
    float a0 = 0.0f, a1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* r0 = wd0 + (size_t)b * 136;
        const uint8_t* r1 = wd1 + (size_t)b * 136;
        const float dw0 = e8m0_to_fp32_half_dev(__ldg(r0 + b_off));
        const uint32_t b00 = __ldg(r0 + q_off + 0), b01 = __ldg(r0 + q_off + 1);
        const uint32_t b02 = __ldg(r0 + q_off + 2), b03 = __ldg(r0 + q_off + 3);
        const int w0_lo = pack_mxfp4_4(b00 & 0x0fu, b01 & 0x0fu, b02 & 0x0fu, b03 & 0x0fu);
        const int w0_hi = pack_mxfp4_4(b00 >> 4, b01 >> 4, b02 >> 4, b03 >> 4);

        const float dw1 = e8m0_to_fp32_half_dev(__ldg(r1 + b_off));
        const uint32_t b10 = __ldg(r1 + q_off + 0), b11 = __ldg(r1 + q_off + 1);
        const uint32_t b12 = __ldg(r1 + q_off + 2), b13 = __ldg(r1 + q_off + 3);
        const int w1_lo = pack_mxfp4_4(b10 & 0x0fu, b11 & 0x0fu, b12 & 0x0fu, b13 & 0x0fu);
        const int w1_hi = pack_mxfp4_4(b10 >> 4, b11 >> 4, b12 >> 4, b13 >> 4);

        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        const int q_lo = __ldg(qp + l);
        const int q_hi = __ldg(qp + 4 + l);
        a0 += (dw0 * dy) * (float)__dp4a(w0_lo, q_lo, __dp4a(w0_hi, q_hi, 0));
        a1 += (dw1 * dy) * (float)__dp4a(w1_lo, q_lo, __dp4a(w1_hi, q_hi, 0));
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_mxfp4_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ float s_mid[4][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 136;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int b_off = ib32 * 17;
    const int q_off = b_off + 1 + l * 4;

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
                const uint8_t* bg = wg_row + (size_t)b * 136;
                const uint8_t* bu = wu_row + (size_t)b * 136;
                const float dwg = e8m0_to_fp32_half_dev(__ldg(bg + b_off));
                const uint32_t bg0 = __ldg(bg + q_off + 0), bg1 = __ldg(bg + q_off + 1);
                const uint32_t bg2 = __ldg(bg + q_off + 2), bg3 = __ldg(bg + q_off + 3);
                const int wg_lo = pack_mxfp4_4(bg0 & 0x0fu, bg1 & 0x0fu, bg2 & 0x0fu, bg3 & 0x0fu);
                const int wg_hi = pack_mxfp4_4(bg0 >> 4, bg1 >> 4, bg2 >> 4, bg3 >> 4);

                const float dwu = e8m0_to_fp32_half_dev(__ldg(bu + b_off));
                const uint32_t bu0 = __ldg(bu + q_off + 0), bu1 = __ldg(bu + q_off + 1);
                const uint32_t bu2 = __ldg(bu + q_off + 2), bu3 = __ldg(bu + q_off + 3);
                const int wu_lo = pack_mxfp4_4(bu0 & 0x0fu, bu1 & 0x0fu, bu2 & 0x0fu, bu3 & 0x0fu);
                const int wu_hi = pack_mxfp4_4(bu0 >> 4, bu1 >> 4, bu2 >> 4, bu3 >> 4);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib32;
                        const float dy = __ldg(&yb->ds.x);
                        const int* qp = reinterpret_cast<const int*>(yb->qs);
                        const int q_lo = __ldg(qp + l);
                        const int q_hi = __ldg(qp + 4 + l);
                        ag[m] += (dwg * dy) * (float)__dp4a(wg_lo, q_lo, __dp4a(wg_hi, q_hi, 0));
                        au[m] += (dwu * dy) * (float)__dp4a(wu_lo, q_lo, __dp4a(wu_hi, q_hi, 0));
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

__global__ void k_moe_grouped_mxfp4_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    int n_descs, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 136;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int b_off = ib32 * 17;
    const int q_off = b_off + 1 + l * 4;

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
            const uint8_t* blk = wd + (size_t)b * 136;
            const float dw = e8m0_to_fp32_half_dev(__ldg(blk + b_off));
            const uint32_t b0 = __ldg(blk + q_off + 0), b1 = __ldg(blk + q_off + 1);
            const uint32_t b2 = __ldg(blk + q_off + 2), b3 = __ldg(blk + q_off + 3);
            const int w_lo = pack_mxfp4_4(b0 & 0x0fu, b1 & 0x0fu, b2 & 0x0fu, b3 & 0x0fu);
            const int w_hi = pack_mxfp4_4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib32;
                    const float dy = __ldg(&yb->ds.x);
                    const int* qp = reinterpret_cast<const int*>(yb->qs);
                    const int q_lo = __ldg(qp + l);
                    const int q_hi = __ldg(qp + 4 + l);
                    acc[m] += (dw * dy) * (float)__dp4a(w_lo, q_lo, __dp4a(w_hi, q_hi, 0));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = warp_reduce_sum(acc[m]) * __ldg(&dp->weights[m]);
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

}
