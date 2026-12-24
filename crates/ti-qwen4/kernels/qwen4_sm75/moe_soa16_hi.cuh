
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

__device__ __forceinline__ void iq3s_soa16_dp32_row(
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

__device__ __forceinline__ void iq3s_soa16_dp32_4rows(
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
    iq3s_soa16_dp32_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq3s_soa16_dp32_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq3s_soa16_dp32_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq3s_soa16_dp32_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq3s_soa16_grouped_row(
    int R,
    const uint4 ql_lo, const uint4 ql_hi, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4, int odd, float dw,
    const uint32_t* __restrict__ s_grid,
    const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls = (int)((((odd ? (sc_b >> 4) : (sc_b & 0x0fu)) << 1)) | 1u);
    const uint32_t qh_r = (qh4 >> sh) & 0xffu;

    int dp0 = 0, dp1 = 0, dp2 = 0, dp3 = 0;
    {
        const uint32_t sx = (sgn4.x >> sh) & 0xffu;
        const uint32_t sy = (sgn4.y >> sh) & 0xffu;
        const int w0 = apply_sign4_i8(s_grid[((ql_lo.x >> sh) & 0xffu) | ((qh_r & 1u) << 8)], sx & 0x0fu);
        const int w1 = apply_sign4_i8(s_grid[((ql_lo.y >> sh) & 0xffu) | (((qh_r >> 1) & 1u) << 8)], (sx >> 4) & 0x0fu);
        const int w2 = apply_sign4_i8(s_grid[((ql_lo.z >> sh) & 0xffu) | (((qh_r >> 2) & 1u) << 8)], sy & 0x0fu);
        const int w3 = apply_sign4_i8(s_grid[((ql_lo.w >> sh) & 0xffu) | (((qh_r >> 3) & 1u) << 8)], (sy >> 4) & 0x0fu);
        if (m_cnt > 0) {
            const int2* qp = reinterpret_cast<const int2*>((x_base + (size_t)t0 * nb32 + b_ib)->qs);
            const int2 q0 = __ldg(qp + 0);
            const int2 q1 = __ldg(qp + 1);
            dp0 = __dp4a(w0, q0.x, __dp4a(w1, q0.y, __dp4a(w2, q1.x, __dp4a(w3, q1.y, 0))));
        }
        if (m_cnt > 1) {
            const int2* qp = reinterpret_cast<const int2*>((x_base + (size_t)t1 * nb32 + b_ib)->qs);
            const int2 q0 = __ldg(qp + 0);
            const int2 q1 = __ldg(qp + 1);
            dp1 = __dp4a(w0, q0.x, __dp4a(w1, q0.y, __dp4a(w2, q1.x, __dp4a(w3, q1.y, 0))));
        }
        if (m_cnt > 2) {
            const int2* qp = reinterpret_cast<const int2*>((x_base + (size_t)t2 * nb32 + b_ib)->qs);
            const int2 q0 = __ldg(qp + 0);
            const int2 q1 = __ldg(qp + 1);
            dp2 = __dp4a(w0, q0.x, __dp4a(w1, q0.y, __dp4a(w2, q1.x, __dp4a(w3, q1.y, 0))));
        }
        if (m_cnt > 3) {
            const int2* qp = reinterpret_cast<const int2*>((x_base + (size_t)t3 * nb32 + b_ib)->qs);
            const int2 q0 = __ldg(qp + 0);
            const int2 q1 = __ldg(qp + 1);
            dp3 = __dp4a(w0, q0.x, __dp4a(w1, q0.y, __dp4a(w2, q1.x, __dp4a(w3, q1.y, 0))));
        }
    }
    {
        const uint32_t sz = (sgn4.z >> sh) & 0xffu;
        const uint32_t sw = (sgn4.w >> sh) & 0xffu;
        const int w4 = apply_sign4_i8(s_grid[((ql_hi.x >> sh) & 0xffu) | (((qh_r >> 4) & 1u) << 8)], sz & 0x0fu);
        const int w5 = apply_sign4_i8(s_grid[((ql_hi.y >> sh) & 0xffu) | (((qh_r >> 5) & 1u) << 8)], (sz >> 4) & 0x0fu);
        const int w6 = apply_sign4_i8(s_grid[((ql_hi.z >> sh) & 0xffu) | (((qh_r >> 6) & 1u) << 8)], sw & 0x0fu);
        const int w7 = apply_sign4_i8(s_grid[((ql_hi.w >> sh) & 0xffu) | (((qh_r >> 7) & 1u) << 8)], (sw >> 4) & 0x0fu);
        if (m_cnt > 0) {
            const block_q8_1_qw* yb = x_base + (size_t)t0 * nb32 + b_ib;
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 q2 = __ldg(qp + 2);
            const int2 q3 = __ldg(qp + 3);
            dp0 = __dp4a(w4, q2.x, __dp4a(w5, q2.y, __dp4a(w6, q3.x, __dp4a(w7, q3.y, dp0))));
            acc[0] = fmaf(dw * __ldg(&yb->ds.x), (float)(ls * dp0), acc[0]);
        }
        if (m_cnt > 1) {
            const block_q8_1_qw* yb = x_base + (size_t)t1 * nb32 + b_ib;
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 q2 = __ldg(qp + 2);
            const int2 q3 = __ldg(qp + 3);
            dp1 = __dp4a(w4, q2.x, __dp4a(w5, q2.y, __dp4a(w6, q3.x, __dp4a(w7, q3.y, dp1))));
            acc[1] = fmaf(dw * __ldg(&yb->ds.x), (float)(ls * dp1), acc[1]);
        }
        if (m_cnt > 2) {
            const block_q8_1_qw* yb = x_base + (size_t)t2 * nb32 + b_ib;
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 q2 = __ldg(qp + 2);
            const int2 q3 = __ldg(qp + 3);
            dp2 = __dp4a(w4, q2.x, __dp4a(w5, q2.y, __dp4a(w6, q3.x, __dp4a(w7, q3.y, dp2))));
            acc[2] = fmaf(dw * __ldg(&yb->ds.x), (float)(ls * dp2), acc[2]);
        }
        if (m_cnt > 3) {
            const block_q8_1_qw* yb = x_base + (size_t)t3 * nb32 + b_ib;
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 q2 = __ldg(qp + 2);
            const int2 q3 = __ldg(qp + 3);
            dp3 = __dp4a(w4, q2.x, __dp4a(w5, q2.y, __dp4a(w6, q3.x, __dp4a(w7, q3.y, dp3))));
            acc[3] = fmaf(dw * __ldg(&yb->ds.x), (float)(ls * dp3), acc[3]);
        }
    }
}

__device__ __forceinline__ int iq4_chunk4_dp(uint4 qb4, int sh, int q_lo, int q_hi, int acc) {
    const uint8_t b0 = (qb4.x >> sh) & 0xffu;
    const uint8_t b1 = (qb4.y >> sh) & 0xffu;
    const uint8_t b2 = (qb4.z >> sh) & 0xffu;
    const uint8_t b3 = (qb4.w >> sh) & 0xffu;
    const int w_lo = pack_iq4nl_4(b0 & 0x0fu, b1 & 0x0fu, b2 & 0x0fu, b3 & 0x0fu);
    const int w_hi = pack_iq4nl_4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4);
    return __dp4a(w_lo, q_lo, __dp4a(w_hi, q_hi, acc));
}

__device__ __forceinline__ void iq4xs_soa16_dp32_row(
    int R,
    const uint4 q0, const uint4 q1, const uint4 q2, const uint4 q3,
    const uint32_t sl4, const uint16_t sch_r, int ib,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    const uint32_t sl_b = (sl4 >> sh) & 0xffu;
    const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sch_r >> (2 * ib)) & 3u) << 4)) - 32;
    int dp = iq4_chunk4_dp(q0, sh, q8_0.x, q8_2.x, 0);
    dp = iq4_chunk4_dp(q1, sh, q8_0.y, q8_2.y, dp);
    dp = iq4_chunk4_dp(q2, sh, q8_1.x, q8_3.x, dp);
    dp = iq4_chunk4_dp(q3, sh, q8_1.y, q8_3.y, dp);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq4xs_soa16_dp32_4rows(
    const uint8_t* __restrict__ bp, int lane, int g, int ib,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy, float& a0, float& a1, float& a2, float& a3
) {
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
    const uint2 sch4 = __ldg(reinterpret_cast<const uint2*>(bp + 2112) + g);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 2144) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq4xs_soa16_dp32_row(0, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x & 0xffffu), ib, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq4xs_soa16_dp32_row(1, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x >> 16), ib, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq4xs_soa16_dp32_row(2, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y & 0xffffu), ib, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq4xs_soa16_dp32_row(3, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y >> 16), ib, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq4xs_soa16_grouped_row(
    int R,
    const uint4 q0, const uint4 q1, const uint4 q2, const uint4 q3,
    const uint32_t sl4, const uint16_t sch_r, int ib, float dw,
    const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const uint32_t sl_b = (sl4 >> sh) & 0xffu;
    const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sch_r >> (2 * ib)) & 3u) << 4)) - 32;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
            int dp = iq4_chunk4_dp(q0, sh, x0.x, x2.x, 0);
            dp = iq4_chunk4_dp(q1, sh, x0.y, x2.y, dp);
            dp = iq4_chunk4_dp(q2, sh, x1.x, x3.x, dp);
            dp = iq4_chunk4_dp(q3, sh, x1.y, x3.y, dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__device__ __forceinline__ int q2_0_u4_dp(uint4 qb4, int sh, int2 q0, int2 q1, int acc) {
    const uint8_t b0 = (qb4.x >> sh) & 0xffu;
    const uint8_t b1 = (qb4.y >> sh) & 0xffu;
    const uint8_t b2 = (qb4.z >> sh) & 0xffu;
    const uint8_t b3 = (qb4.w >> sh) & 0xffu;
    const int w0 = (int)((b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24));
    const int w1 = (int)((b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24));
    const int w2 = (int)((b2 & 3u) | (((b2 >> 2) & 3u) << 8) | (((b2 >> 4) & 3u) << 16) | (((b2 >> 6) & 3u) << 24));
    const int w3 = (int)((b3 & 3u) | (((b3 >> 2) & 3u) << 8) | (((b3 >> 4) & 3u) << 16) | (((b3 >> 6) & 3u) << 24));
    acc = __dp4a(w0, q0.x, acc);
    acc = __dp4a(w1, q0.y, acc);
    acc = __dp4a(w2, q1.x, acc);
    acc = __dp4a(w3, q1.y, acc);
    return acc;
}

extern "C" {

__global__ void k_repack_iq3_s_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 110;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_u4[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = 2 + ib * 8;
    const int s_base = 74 + ib * 4;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1760;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 110;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 110;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 110;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 110;

        uint32_t qlo[4], qhi[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = q_base + l;
            const int o1 = q_base + 4 + l;
            const int os = s_base + l;
            qlo[l] = (uint32_t)r0[o0] | ((uint32_t)r1[o0] << 8) | ((uint32_t)r2[o0] << 16) | ((uint32_t)r3[o0] << 24);
            qhi[l] = (uint32_t)r0[o1] | ((uint32_t)r1[o1] << 8) | ((uint32_t)r2[o1] << 16) | ((uint32_t)r3[o1] << 24);
            sg[l]  = (uint32_t)r0[os] | ((uint32_t)r1[os] << 8) | ((uint32_t)r2[os] << 16) | ((uint32_t)r3[os] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);
        const uint32_t qh4 = (uint32_t)r0[66 + ib] | ((uint32_t)r1[66 + ib] << 8) | ((uint32_t)r2[66 + ib] << 16) | ((uint32_t)r3[66 + ib] << 24);
        reinterpret_cast<uint32_t*>(bp + 1536)[lane] = qh4;
        if ((ib & 1) == 0) {
            const int si = ib >> 1;
            const uint32_t sc4 = (uint32_t)r0[106 + si] | ((uint32_t)r1[106 + si] << 8) | ((uint32_t)r2[106 + si] << 16) | ((uint32_t)r3[106 + si] << 24);
            reinterpret_cast<uint32_t*>(bp + 1664)[g * 4 + si] = sc4;
        }
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1728)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq4_xs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 136;
    const int half_bytes = 8 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)(16 * row_bytes);
    const int n_u4 = half_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_lo = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_lo[i];
    __syncthreads();

    const int n_u32 = half_bytes >> 2;
    uint32_t* t_u32 = reinterpret_cast<uint32_t*>(tile_ptr);
    for (int idx = threadIdx.x; idx < n_u32; idx += blockDim.x) {
        const int blk_r = idx / 34;
        const int w = idx - blk_r * 34;
        const int b = blk_r >> 3;
        const int r = blk_r & 7;
        t_u32[idx] = reinterpret_cast<const uint32_t*>(s_raw + r * row_bytes + b * 136)[w];
    }
    __syncthreads();

    const uint4* g_hi = reinterpret_cast<const uint4*>(tile_ptr + half_bytes);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_hi[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = 8 + ib * 16;

    for (int hi = nb; hi > 0; ) {
        const int lo = (hi == 1) ? 0 : ((hi + 1) >> 1);
        for (int b = lo + warp; b < hi; b += 8) {
            const uint8_t* r0;
            const uint8_t* r1;
            const uint8_t* r2;
            const uint8_t* r3;
            if (g < 2) {
                const uint8_t* blk_lo = tile_ptr + (size_t)b * 1088 + (g * 4) * 136;
                r0 = blk_lo + 0 * 136;
                r1 = blk_lo + 1 * 136;
                r2 = blk_lo + 2 * 136;
                r3 = blk_lo + 3 * 136;
            } else {
                const int rh = (g - 2) * 4;
                r0 = s_raw + (rh + 0) * row_bytes + b * 136;
                r1 = s_raw + (rh + 1) * row_bytes + b * 136;
                r2 = s_raw + (rh + 2) * row_bytes + b * 136;
                r3 = s_raw + (rh + 3) * row_bytes + b * 136;
            }

            uint4 qv[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t qw[4];
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int o = q_base + c * 4 + l;
                    qw[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8) | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
                }
                qv[c] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
            }
            uint32_t sl4 = 0u;
            if ((ib & 1) == 0) {
                const int si = ib >> 1;
                sl4 = (uint32_t)r0[4 + si] | ((uint32_t)r1[4 + si] << 8) | ((uint32_t)r2[4 + si] << 16) | ((uint32_t)r3[4 + si] << 24);
            }
            uint32_t sh01 = 0u, sh23 = 0u, d01 = 0u, d23 = 0u;
            if (ib == 0) {
                sh01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0 + 2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1 + 2)) << 16);
                sh23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2 + 2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3 + 2)) << 16);
                d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
                d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            }
            __syncwarp();

            uint8_t* bp = tile_ptr + (size_t)b * 2176;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                reinterpret_cast<uint4*>(bp + c * 512)[lane] = qv[c];
            }
            if ((ib & 1) == 0) {
                const int si = ib >> 1;
                reinterpret_cast<uint32_t*>(bp + 2048)[g * 4 + si] = sl4;
            }
            if (ib == 0) {
                reinterpret_cast<uint2*>(bp + 2112)[g] = make_uint2(sh01, sh23);
                reinterpret_cast<uint2*>(bp + 2144)[g] = make_uint2(d01, d23);
            }
        }
        __syncthreads();
        hi = lo;
    }
}

__global__ void k_repack_iq4_nl_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 5;
    const int row_bytes = nb * 18;
    const int half_bytes = 8 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)(16 * row_bytes);
    const int n_u4 = half_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_lo = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_lo[i];
    __syncthreads();

    const int n_u16 = half_bytes >> 1;
    uint16_t* t_u16 = reinterpret_cast<uint16_t*>(tile_ptr);
    for (int idx = threadIdx.x; idx < n_u16; idx += blockDim.x) {
        const int blk_r = idx / 9;
        const int w = idx - blk_r * 9;
        const int b = blk_r >> 3;
        const int r = blk_r & 7;
        t_u16[idx] = reinterpret_cast<const uint16_t*>(s_raw + r * row_bytes + b * 18)[w];
    }
    __syncthreads();

    const uint4* g_hi = reinterpret_cast<const uint4*>(tile_ptr + half_bytes);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_hi[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;

    for (int hi = nb; hi > 0; ) {
        const int lo = (hi == 1) ? 0 : ((hi + 1) >> 1);
        for (int b0 = lo + warp * 8; b0 < hi; b0 += 64) {
            const int b = b0 + ib;
            const bool active = (b < hi);
            uint4 qv[4];
            uint32_t d01 = 0u, d23 = 0u;
            if (active) {
                const uint8_t* r0;
                const uint8_t* r1;
                const uint8_t* r2;
                const uint8_t* r3;
                if (g < 2) {
                    const uint8_t* blk_lo = tile_ptr + (size_t)b * 144 + (g * 4) * 18;
                    r0 = blk_lo + 0 * 18;
                    r1 = blk_lo + 1 * 18;
                    r2 = blk_lo + 2 * 18;
                    r3 = blk_lo + 3 * 18;
                } else {
                    const int rh = (g - 2) * 4;
                    r0 = s_raw + (rh + 0) * row_bytes + b * 18;
                    r1 = s_raw + (rh + 1) * row_bytes + b * 18;
                    r2 = s_raw + (rh + 2) * row_bytes + b * 18;
                    r3 = s_raw + (rh + 3) * row_bytes + b * 18;
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t qw[4];
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int o = 2 + c * 4 + l;
                        qw[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8) | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
                    }
                    qv[c] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
                }
                d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
                d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            }
            __syncwarp();
            if (active) {
                uint8_t* bp = tile_ptr + (size_t)b * 288;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    reinterpret_cast<uint4*>(bp)[g * 4 + c] = qv[c];
                }
                reinterpret_cast<uint2*>(bp + 256)[g] = make_uint2(d01, d23);
            }
        }
        __syncthreads();
        hi = lo;
    }
}

__global__ void k_repack_q2_0_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 6;
    const int row_bytes = nb * 18;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_u4[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    for (int b0 = warp * 8; b0 < nb; b0 += 64) {
        const int b = b0 + ib;
        if (b >= nb) continue;
        uint8_t* bp = tile_ptr + (size_t)b * 288;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 18;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 18;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 18;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 18;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = 2 + c * 4 + l;
                qw[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8) | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
            }
            reinterpret_cast<uint4*>(bp)[g * 4 + c] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
        const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
        reinterpret_cast<uint2*>(bp + 256)[g] = make_uint2(d01, d23);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq3_s_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8,
    const uint32_t* __restrict__ iq3s_grid,
    int ff_exp, int K
) {
    __shared__ uint32_t s_grid[512];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int n_hits = desc->n_hits;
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
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up ? desc->u_ptrs[h] : desc->g_ptrs[h];
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq3s_soa16_dp32_4rows(w_tile + (size_t)b * 1760, lane, g, ib, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3);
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

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq3_s_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down,
    const uint32_t* __restrict__ iq3s_grid,
    int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h];
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq3s_soa16_dp32_4rows(w_tile + (size_t)b * 1760, lane, g, ib, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq3_s_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint32_t* __restrict__ iq3s_grid,
    int n_descs, int ff_exp, int K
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
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3s_soa16_grouped_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq3s_soa16_grouped_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq3s_soa16_grouped_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq3s_soa16_grouped_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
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

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq3_s_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint32_t* __restrict__ iq3s_grid,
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
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3s_soa16_grouped_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq3s_soa16_grouped_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq3s_soa16_grouped_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq3s_soa16_grouped_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(dst_cur + (size_t)(mb + m) * N + r0) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_s_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3s_grid, int N, int K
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
    const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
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
        store_dequant8_f16_s8(out +  0, make_uint2(s_grid[((ql_lo.x >> sh) & 0xffu) | ((qh_r & 1u) << 8)], s_grid[((ql_lo.y >> sh) & 0xffu) | (((qh_r >> 1) & 1u) << 8)]), (sgn4.x >> sh) & 0xffu, db);
        store_dequant8_f16_s8(out +  8, make_uint2(s_grid[((ql_lo.z >> sh) & 0xffu) | (((qh_r >> 2) & 1u) << 8)], s_grid[((ql_lo.w >> sh) & 0xffu) | (((qh_r >> 3) & 1u) << 8)]), (sgn4.y >> sh) & 0xffu, db);
        store_dequant8_f16_s8(out + 16, make_uint2(s_grid[((ql_hi.x >> sh) & 0xffu) | (((qh_r >> 4) & 1u) << 8)], s_grid[((ql_hi.y >> sh) & 0xffu) | (((qh_r >> 5) & 1u) << 8)]), (sgn4.z >> sh) & 0xffu, db);
        store_dequant8_f16_s8(out + 24, make_uint2(s_grid[((ql_hi.z >> sh) & 0xffu) | (((qh_r >> 6) & 1u) << 8)], s_grid[((ql_hi.w >> sh) & 0xffu) | (((qh_r >> 7) & 1u) << 8)]), (sgn4.w >> sh) & 0xffu, db);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq4_xs_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int n_hits = desc->n_hits;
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
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq4xs_soa16_dp32_4rows(w_tile + (size_t)b * 2176, lane, g, ib,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3);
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

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq4_xs_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8, float* __restrict__ tmp_down,
    int N, int K
) {
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h];
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq4xs_soa16_dp32_4rows(w_tile + (size_t)b * 2176, lane, g, ib,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq4_xs_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, int n_descs, int ff_exp, int K
) {
    __shared__ float s_gu[128];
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
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
            const uint2 sch4 = __ldg(reinterpret_cast<const uint2*>(bp + 2112) + g);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 2144) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq4xs_soa16_grouped_row(0, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x & 0xffffu), ib, dw01.x, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq4xs_soa16_grouped_row(1, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x >> 16), ib, dw01.y, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq4xs_soa16_grouped_row(2, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y & 0xffffu), ib, dw23.x, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq4xs_soa16_grouped_row(3, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y >> 16), ib, dw23.y, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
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

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq4_xs_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, int n_descs, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
            const uint2 sch4 = __ldg(reinterpret_cast<const uint2*>(bp + 2112) + g);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 2144) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq4xs_soa16_grouped_row(0, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x & 0xffffu), ib, dw01.x, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq4xs_soa16_grouped_row(1, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x >> 16), ib, dw01.y, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq4xs_soa16_grouped_row(2, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y & 0xffffu), ib, dw23.x, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq4xs_soa16_grouped_row(3, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y >> 16), ib, dw23.y, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(dst_cur + (size_t)(mb + m) * N + r0) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq4_xs_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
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
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 2176 + (size_t)b * 2176;
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
    const uint2 sch4 = __ldg(reinterpret_cast<const uint2*>(bp + 2112) + g);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 2144) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint16_t sch_r = (r == 0) ? (uint16_t)(sch4.x & 0xffffu) : (r == 1) ? (uint16_t)(sch4.x >> 16)
                             : (r == 2) ? (uint16_t)(sch4.y & 0xffffu) : (uint16_t)(sch4.y >> 16);
        const uint32_t sl_b = (sl4 >> sh) & 0xffu;
        const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sch_r >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = dw * (float)ls;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        const uint4 qs[4] = {q0, q1, q2, q3};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint8_t b0 = (qs[c].x >> sh) & 0xffu, b1 = (qs[c].y >> sh) & 0xffu;
            const uint8_t b2 = (qs[c].z >> sh) & 0xffu, b3 = (qs[c].w >> sh) & 0xffu;
            out[c * 4 + 0] = __float2half_rn(dl * (float)s_lut[b0 & 0x0fu]);
            out[c * 4 + 1] = __float2half_rn(dl * (float)s_lut[b1 & 0x0fu]);
            out[c * 4 + 2] = __float2half_rn(dl * (float)s_lut[b2 & 0x0fu]);
            out[c * 4 + 3] = __float2half_rn(dl * (float)s_lut[b3 & 0x0fu]);
            out[16 + c * 4 + 0] = __float2half_rn(dl * (float)s_lut[b0 >> 4]);
            out[16 + c * 4 + 1] = __float2half_rn(dl * (float)s_lut[b1 >> 4]);
            out[16 + c * 4 + 2] = __float2half_rn(dl * (float)s_lut[b2 >> 4]);
            out[16 + c * 4 + 3] = __float2half_rn(dl * (float)s_lut[b3 >> 4]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq4_nl_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8, float* __restrict__ tmp_down,
    int N, int K
) {
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 5;
    const size_t tile_bytes = (size_t)nb * 288;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h];
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb;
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
            const int2 x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
            a0 = fmaf(dw01.x * dy, (float)iq4_chunk4_dp(q3, 0, x1.y, x3.y, iq4_chunk4_dp(q2, 0, x1.x, x3.x, iq4_chunk4_dp(q1, 0, x0.y, x2.y, iq4_chunk4_dp(q0, 0, x0.x, x2.x, 0)))), a0);
            a1 = fmaf(dw01.y * dy, (float)iq4_chunk4_dp(q3, 8, x1.y, x3.y, iq4_chunk4_dp(q2, 8, x1.x, x3.x, iq4_chunk4_dp(q1, 8, x0.y, x2.y, iq4_chunk4_dp(q0, 8, x0.x, x2.x, 0)))), a1);
            a2 = fmaf(dw23.x * dy, (float)iq4_chunk4_dp(q3, 16, x1.y, x3.y, iq4_chunk4_dp(q2, 16, x1.x, x3.x, iq4_chunk4_dp(q1, 16, x0.y, x2.y, iq4_chunk4_dp(q0, 16, x0.x, x2.x, 0)))), a2);
            a3 = fmaf(dw23.y * dy, (float)iq4_chunk4_dp(q3, 24, x1.y, x3.y, iq4_chunk4_dp(q2, 24, x1.x, x3.x, iq4_chunk4_dp(q1, 24, x0.y, x2.y, iq4_chunk4_dp(q0, 24, x0.x, x2.x, 0)))), a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq4_nl_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, int n_descs, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 5;
    const size_t tile_bytes = (size_t)nb * 288;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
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
                    const block_q8_1_qw* yb = mid_base + (size_t)(mb + m) * nb + b;
                    const float dy = __ldg(&yb->ds.x);
                    const int2* qp = reinterpret_cast<const int2*>(yb->qs);
                    const int2 x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
                    acc0[m] = fmaf(dw01.x * dy, (float)iq4_chunk4_dp(q3, 0, x1.y, x3.y, iq4_chunk4_dp(q2, 0, x1.x, x3.x, iq4_chunk4_dp(q1, 0, x0.y, x2.y, iq4_chunk4_dp(q0, 0, x0.x, x2.x, 0)))), acc0[m]);
                    acc1[m] = fmaf(dw01.y * dy, (float)iq4_chunk4_dp(q3, 8, x1.y, x3.y, iq4_chunk4_dp(q2, 8, x1.x, x3.x, iq4_chunk4_dp(q1, 8, x0.y, x2.y, iq4_chunk4_dp(q0, 8, x0.x, x2.x, 0)))), acc1[m]);
                    acc2[m] = fmaf(dw23.x * dy, (float)iq4_chunk4_dp(q3, 16, x1.y, x3.y, iq4_chunk4_dp(q2, 16, x1.x, x3.x, iq4_chunk4_dp(q1, 16, x0.y, x2.y, iq4_chunk4_dp(q0, 16, x0.x, x2.x, 0)))), acc2[m]);
                    acc3[m] = fmaf(dw23.y * dy, (float)iq4_chunk4_dp(q3, 24, x1.y, x3.y, iq4_chunk4_dp(q2, 24, x1.x, x3.x, iq4_chunk4_dp(q1, 24, x0.y, x2.y, iq4_chunk4_dp(q0, 24, x0.x, x2.x, 0)))), acc3[m]);
                }
            }
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(dst_cur + (size_t)(mb + m) * N + r0) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq4_nl_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    if (ib >= 4) return;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 288 + (size_t)b * 288;
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + ib);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 32;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float d = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint8_t b0 = (qb.x >> sh) & 0xffu, b1 = (qb.y >> sh) & 0xffu;
        const uint8_t b2 = (qb.z >> sh) & 0xffu, b3 = (qb.w >> sh) & 0xffu;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        out[ib * 4 + 0] = __float2half_rn(d * (float)s_lut[b0 & 0x0fu]);
        out[ib * 4 + 1] = __float2half_rn(d * (float)s_lut[b1 & 0x0fu]);
        out[ib * 4 + 2] = __float2half_rn(d * (float)s_lut[b2 & 0x0fu]);
        out[ib * 4 + 3] = __float2half_rn(d * (float)s_lut[b3 & 0x0fu]);
        out[16 + ib * 4 + 0] = __float2half_rn(d * (float)s_lut[b0 >> 4]);
        out[16 + ib * 4 + 1] = __float2half_rn(d * (float)s_lut[b1 >> 4]);
        out[16 + ib * 4 + 2] = __float2half_rn(d * (float)s_lut[b2 >> 4]);
        out[16 + ib * 4 + 3] = __float2half_rn(d * (float)s_lut[b3 >> 4]);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_q2_0_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8, float* __restrict__ tmp_down,
    int N, int K
) {
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb64 * 288;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h];
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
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
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_q2_0_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, int n_descs, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb64 * 288;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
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
                    const block_q8_1_qw* y0 = mid_base + (size_t)(mb + m) * nb32 + b * 2;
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
                    const block_q8_1_qw* y1 = mid_base + (size_t)(mb + m) * nb32 + b * 2 + 1;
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
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(dst_cur + (size_t)(mb + m) * N + r0) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_q2_0_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 6;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    if (ib >= 4) return;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 288 + (size_t)b * 288;
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + ib);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 64 + ib * 16;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float d = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint8_t bs[4] = {
            (uint8_t)((qb.x >> sh) & 0xffu), (uint8_t)((qb.y >> sh) & 0xffu),
            (uint8_t)((qb.z >> sh) & 0xffu), (uint8_t)((qb.w >> sh) & 0xffu)
        };
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t u = bs[j];
            out[j * 4 + 0] = __float2half_rn(d * (float)((int)(u & 3u) - 1));
            out[j * 4 + 1] = __float2half_rn(d * (float)((int)((u >> 2) & 3u) - 1));
            out[j * 4 + 2] = __float2half_rn(d * (float)((int)((u >> 4) & 3u) - 1));
            out[j * 4 + 3] = __float2half_rn(d * (float)((int)((u >> 6) & 3u) - 1));
        }
    }
}

}
