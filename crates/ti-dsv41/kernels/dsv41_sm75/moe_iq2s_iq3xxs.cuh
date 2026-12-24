
template<int MT>
__device__ __forceinline__ void gemv_iq2_s_q8_1_impl(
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
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 82;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 82;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint32_t ql = __ldg(blk + 2 + lane);
        const uint32_t signs = __ldg(blk + 34 + lane);
        const uint32_t qh = __ldg(blk + 66 + ib32);
        const uint32_t gidx = ql | (((qh >> qh_sh) & 3u) << 8);
        const uint8_t sc_b = __ldg(blk + 74 + ib32);
        const float d_w_ls = d_w * (float)(int)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);

        const int w_lo = apply_sign4_i8(s_lo[gidx], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_hi[gidx], (signs >> 4) & 0x0fu);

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
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq3_xxs_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_grid,
    const uint8_t* s_ksigns,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 98;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
    const int sign_shift = 7 * l;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 98;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint8_t g0 = __ldg(blk + q_off);
        const uint8_t g1 = __ldg(blk + q_off + 1);
        const uint32_t aux1 = load_u32_ldg_aligned2(blk + a_off);
        const uint8_t signs = s_ksigns[(aux1 >> sign_shift) & 127u];
        const float d_w_ls = d_w * (float)(int)(2u * (aux1 >> 28) + 1u);

        const int w_lo = apply_sign4_i8(s_grid[g0], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_grid[g1], (signs >> 4) & 0x0fu);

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
        const float v = warp_reduce_sum(acc[m]) * 0.25f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__device__ __forceinline__ int dp8_iq2_s8(uint2 gv, uint32_t s8, int2 q8, int acc) {
    return __dp4a(apply_sign4_i8_v2(gv.x, s8 & 0x0fu), q8.x,
           __dp4a(apply_sign4_i8_v2(gv.y, (s8 >> 4) & 0x0fu), q8.y, acc));
}

__device__ __forceinline__ void store_dequant8_f16_iq2_s8(
    __half* dst, uint2 gv, uint32_t s8, float db
) {
    const uint32_t w0 = (uint32_t)apply_sign4_i8_v2(gv.x, s8 & 0x0fu);
    const uint32_t w1 = (uint32_t)apply_sign4_i8_v2(gv.y, (s8 >> 4) & 0x0fu);
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(db * (float)(int8_t)(w0 & 0xffu),       db * (float)(int8_t)((w0 >> 8) & 0xffu));
    p[1] = __floats2half2_rn(db * (float)(int8_t)((w0 >> 16) & 0xffu), db * (float)(int8_t)((w0 >> 24) & 0xffu));
    p[2] = __floats2half2_rn(db * (float)(int8_t)(w1 & 0xffu),       db * (float)(int8_t)((w1 >> 8) & 0xffu));
    p[3] = __floats2half2_rn(db * (float)(int8_t)((w1 >> 16) & 0xffu), db * (float)(int8_t)((w1 >> 24) & 0xffu));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ float iq2s_dp_term(
    float dw, uint32_t g_lo, uint32_t g_hi, uint32_t s8, uint8_t sc_b, int l, int2 q8, float dy
) {
    const float dw_ls = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
    const int w_lo = apply_sign4_i8(g_lo, s8 & 0x0fu);
    const int w_hi = apply_sign4_i8(g_hi, (s8 >> 4) & 0x0fu);
    return (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
}

__device__ __forceinline__ float iq3xxs_dp_term(
    float dw, uint32_t g0, uint32_t g1, uint32_t aux1, int sign_shift, int2 q8, float dy
) {
    const uint32_t s = parity_sign8((aux1 >> sign_shift) & 127u);
    const float dw_ls = dw * (float)(2u * (aux1 >> 28) + 1u);
    const int w_lo = apply_sign4_i8(g0, s & 0x0fu);
    const int w_hi = apply_sign4_i8(g1, (s >> 4) & 0x0fu);
    return (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
}

__device__ __forceinline__ void iq2s_soa16_v2_dp32_row(
    int R,
    const uint4 ql4, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4,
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
    acc = fmaf(dwy, (float)(ls_lo * dp_lo), acc);
    acc = fmaf(dwy, (float)(ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq2s_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(blk_base + 512) + lane);
    const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(blk_base + 1024) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(blk_base + 1152) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(blk_base + 1280) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq2s_soa16_v2_dp32_row(0, ql4, sgn4, qh4, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq2s_soa16_v2_dp32_row(1, ql4, sgn4, qh4, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq2s_soa16_v2_dp32_row(2, ql4, sgn4, qh4, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq2s_soa16_v2_dp32_row(3, ql4, sgn4, qh4, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq2s_soa16_v2_grouped_row(
    int R,
    const uint4 ql4, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4, const float dw,
    const uint2* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int sh = R * 8;
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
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
            const float dwy = dw * dy;
            acc[m] = fmaf(dwy, (float)(ls_lo * dp_lo), acc[m]);
            acc[m] = fmaf(dwy, (float)(ls_hi * dp_hi), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq3xxs_soa16_v2_dp32_row(
    int R,
    const uint4 ql_lo, const uint4 ql_hi, const uint32_t a1,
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

__device__ __forceinline__ void iq3xxs_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g,
    const uint32_t* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(blk_base + 512) + lane);
    const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(blk_base + 1024) + lane);
    const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(blk_base + 1536) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq3xxs_soa16_v2_dp32_row(0, ql_lo, ql_hi, aux4.x, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq3xxs_soa16_v2_dp32_row(1, ql_lo, ql_hi, aux4.y, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq3xxs_soa16_v2_dp32_row(2, ql_lo, ql_hi, aux4.z, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq3xxs_soa16_v2_dp32_row(3, ql_lo, ql_hi, aux4.w, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq3xxs_soa16_v2_grouped_row(
    int R,
    const uint4 ql_lo, const uint4 ql_hi, const uint32_t a1, const float dw,
    const uint32_t* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int sh = R * 8;
    const int ls = (int)(((a1 >> 28) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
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

__global__ void k_repack_iq2_s_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 82;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;

    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = 2 + ib * 4;
    const int s_base = 34 + ib * 4;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 1312;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 82;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 82;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 82;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 82;

        uint32_t ql[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int oq = q_base + l;
            const int os = s_base + l;
            ql[l] = (uint32_t)r0[oq] | ((uint32_t)r1[oq] << 8)
                  | ((uint32_t)r2[oq] << 16) | ((uint32_t)r3[oq] << 24);
            sg[l] = (uint32_t)r0[os] | ((uint32_t)r1[os] << 8)
                  | ((uint32_t)r2[os] << 16) | ((uint32_t)r3[os] << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);

        const uint32_t qh4 = (uint32_t)r0[66 + ib]
                           | ((uint32_t)r1[66 + ib] << 8)
                           | ((uint32_t)r2[66 + ib] << 16)
                           | ((uint32_t)r3[66 + ib] << 24);
        reinterpret_cast<uint32_t*>(blk_dst + 1024)[lane] = qh4;

        const uint32_t sc4 = (uint32_t)r0[74 + ib]
                           | ((uint32_t)r1[74 + ib] << 8)
                           | ((uint32_t)r2[74 + ib] << 16)
                           | ((uint32_t)r3[74 + ib] << 24);
        reinterpret_cast<uint32_t*>(blk_dst + 1152)[lane] = sc4;

        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1280)[g] = make_uint2(d01, d23);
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
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = 2 + ib * 8;
    const int a_off = 66 + ib * 4;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 1568;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 98;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 98;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 98;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 98;

        uint32_t qlo[4], qhi[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = q_base + l;
            const int o1 = q_base + 4 + l;
            qlo[l] = (uint32_t)r0[o0] | ((uint32_t)r1[o0] << 8)
                   | ((uint32_t)r2[o0] << 16) | ((uint32_t)r3[o0] << 24);
            qhi[l] = (uint32_t)r0[o1] | ((uint32_t)r1[o1] << 8)
                   | ((uint32_t)r2[o1] << 16) | ((uint32_t)r3[o1] << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);

        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(r0 + a_off);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(r1 + a_off);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(r2 + a_off);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(r3 + a_off);
        reinterpret_cast<uint4*>(blk_dst + 1024)[lane] = make_uint4(
            (uint32_t)p0[0] | ((uint32_t)p0[1] << 16),
            (uint32_t)p1[0] | ((uint32_t)p1[1] << 16),
            (uint32_t)p2[0] | ((uint32_t)p2[1] << 16),
            (uint32_t)p3[0] | ((uint32_t)p3[1] << 16)
        );

        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1536)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_s_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[1024];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1312;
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
            iq2s_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1312, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.125f;
        const float v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f;
        const float v3 = warp_reduce_sum8(a3) * 0.125f;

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

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_s_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1312;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2s_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1312, lane, g, s_grid,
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

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_s_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[1024];
    __shared__ float s_gu[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1312;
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
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2s_soa16_v2_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2s_soa16_v2_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2s_soa16_v2_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2s_soa16_v2_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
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

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq2_s_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1312;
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
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        #pragma unroll 1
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
            iq2s_soa16_v2_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2s_soa16_v2_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2s_soa16_v2_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2s_soa16_v2_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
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

__global__ void __launch_bounds__(256, 4) k_gemv_iq2_s_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2s_grid,
    int M, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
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
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1312;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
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
            iq2s_soa16_v2_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq2s_soa16_v2_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq2s_soa16_v2_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq2s_soa16_v2_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_s_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2s_grid,
    int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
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
        const uint32_t i0 = ((ql4.x >> sh) & 0xffu) | ((qh_r & 3u) << 8);
        const uint32_t i1 = ((ql4.y >> sh) & 0xffu) | (((qh_r >> 2) & 3u) << 8);
        const uint32_t i2 = ((ql4.z >> sh) & 0xffu) | (((qh_r >> 4) & 3u) << 8);
        const uint32_t i3 = ((ql4.w >> sh) & 0xffu) | (((qh_r >> 6) & 3u) << 8);
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq2_s8(out +  0, s_grid[i0], (sgn4.x >> sh) & 0xffu, db_lo);
        store_dequant8_f16_iq2_s8(out +  8, s_grid[i1], (sgn4.y >> sh) & 0xffu, db_lo);
        store_dequant8_f16_iq2_s8(out + 16, s_grid[i2], (sgn4.z >> sh) & 0xffu, db_hi);
        store_dequant8_f16_iq2_s8(out + 24, s_grid[i3], (sgn4.w >> sh) & 0xffu, db_hi);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq3_xxs_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1568;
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
            iq3xxs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1568, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.25f;
        const float v1 = warp_reduce_sum8(a1) * 0.25f;
        const float v2 = warp_reduce_sum8(a2) * 0.25f;
        const float v3 = warp_reduce_sum8(a3) * 0.25f;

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

__global__ void __launch_bounds__(256, 4) k_moe6_iq3_xxs_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1568;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.25f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq3xxs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1568, lane, g, s_grid,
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

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq3_xxs_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_gu[512];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1568;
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
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_v2_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq3xxs_soa16_v2_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq3xxs_soa16_v2_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq3xxs_soa16_v2_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.25f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.25f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.25f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.25f;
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

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq3_xxs_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1568;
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
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_v2_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq3xxs_soa16_v2_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq3xxs_soa16_v2_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq3xxs_soa16_v2_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.25f;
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

__global__ void __launch_bounds__(256, 4) k_gemv_iq3_xxs_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3xxs_grid,
    int M, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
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
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1568;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_v2_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq3xxs_soa16_v2_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq3xxs_soa16_v2_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq3xxs_soa16_v2_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.25f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.25f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.25f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.25f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_xxs_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint32_t* __restrict__ iq3xxs_grid,
    int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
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
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1568 + (size_t)b * 1568;
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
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
        store_dequant8_f16_iq2(out +  0, make_uint2(s_grid[(ql_lo.x >> sh) & 0xffu], s_grid[(ql_lo.y >> sh) & 0xffu]), a1 & 127u, db);
        store_dequant8_f16_iq2(out +  8, make_uint2(s_grid[(ql_lo.z >> sh) & 0xffu], s_grid[(ql_lo.w >> sh) & 0xffu]), (a1 >> 7) & 127u, db);
        store_dequant8_f16_iq2(out + 16, make_uint2(s_grid[(ql_hi.x >> sh) & 0xffu], s_grid[(ql_hi.y >> sh) & 0xffu]), (a1 >> 14) & 127u, db);
        store_dequant8_f16_iq2(out + 24, make_uint2(s_grid[(ql_hi.z >> sh) & 0xffu], s_grid[(ql_hi.w >> sh) & 0xffu]), (a1 >> 21) & 127u, db);
    }
}

__global__ void k_gemv_iq2_s_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2s_grid,
    int M, int N, int K
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq2_s_q8_1_impl<1>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 2: gemv_iq2_s_q8_1_impl<2>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 3: gemv_iq2_s_q8_1_impl<3>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 4: gemv_iq2_s_q8_1_impl<4>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 5: gemv_iq2_s_q8_1_impl<5>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 6: gemv_iq2_s_q8_1_impl<6>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 7: gemv_iq2_s_q8_1_impl<7>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 8: gemv_iq2_s_q8_1_impl<8>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_iq3_xxs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3xxs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int M, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_ksigns[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq3_xxs_q8_1_impl<1>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 2: gemv_iq3_xxs_q8_1_impl<2>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 3: gemv_iq3_xxs_q8_1_impl<3>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 4: gemv_iq3_xxs_q8_1_impl<4>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 5: gemv_iq3_xxs_q8_1_impl<5>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 6: gemv_iq3_xxs_q8_1_impl<6>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 7: gemv_iq3_xxs_q8_1_impl<7>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 8: gemv_iq3_xxs_q8_1_impl<8>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        default: break;
    }
}

__global__ void k_dequant_iq2_s_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2s_grid,
    int N, int K
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 82;
    const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk))) * 0.25f;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint32_t ql = __ldg(blk + 2 + lane);
    const uint32_t signs = __ldg(blk + 34 + lane);
    const uint32_t qh = __ldg(blk + 66 + ib32);
    const uint32_t gidx = ql | (((qh >> (2 * l)) & 3u) << 8);
    const uint32_t g_lo = s_lo[gidx];
    const uint32_t g_hi = s_hi[gidx];
    const uint8_t sc_b = __ldg(blk + 74 + ib32);
    const float db = d_w * (0.5f + (float)((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)));

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn((float)(g_lo & 0xffu) * ((signs & 1u) ? -db : db), (float)((g_lo >> 8) & 0xffu) * ((signs & 2u) ? -db : db));
    p[1] = __floats2half2_rn((float)((g_lo >> 16) & 0xffu) * ((signs & 4u) ? -db : db), (float)((g_lo >> 24) & 0xffu) * ((signs & 8u) ? -db : db));
    p[2] = __floats2half2_rn((float)(g_hi & 0xffu) * ((signs & 16u) ? -db : db), (float)((g_hi >> 8) & 0xffu) * ((signs & 32u) ? -db : db));
    p[3] = __floats2half2_rn((float)((g_hi >> 16) & 0xffu) * ((signs & 64u) ? -db : db), (float)((g_hi >> 24) & 0xffu) * ((signs & 128u) ? -db : db));
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void k_dequant_iq3_xxs_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint32_t* __restrict__ iq3xxs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int N, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_ksigns[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 98;
    const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk))) * 0.5f;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t g0 = __ldg(blk + 2 + ib32 * 8 + l * 2);
    const uint8_t g1 = __ldg(blk + 2 + ib32 * 8 + l * 2 + 1);
    const uint32_t aux1 = load_u32_ldg_aligned2(blk + 66 + ib32 * 4);
    const uint32_t g_lo = s_grid[g0];
    const uint32_t g_hi = s_grid[g1];
    const uint8_t signs = s_ksigns[(aux1 >> (7 * l)) & 127u];
    const float db = d_w * (0.5f + (float)(aux1 >> 28));

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn((float)(g_lo & 0xffu) * ((signs & 1u) ? -db : db), (float)((g_lo >> 8) & 0xffu) * ((signs & 2u) ? -db : db));
    p[1] = __floats2half2_rn((float)((g_lo >> 16) & 0xffu) * ((signs & 4u) ? -db : db), (float)((g_lo >> 24) & 0xffu) * ((signs & 8u) ? -db : db));
    p[2] = __floats2half2_rn((float)(g_hi & 0xffu) * ((signs & 16u) ? -db : db), (float)((g_hi >> 8) & 0xffu) * ((signs & 32u) ? -db : db));
    p[3] = __floats2half2_rn((float)((g_hi >> 16) & 0xffu) * ((signs & 64u) ? -db : db), (float)((g_hi >> 24) & 0xffu) * ((signs & 128u) ? -db : db));
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void k_moe6_iq2_s_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint64_t* __restrict__ iq2s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 82;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 82;
        const uint8_t* bu = wu_row + (size_t)b * 82;
        const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
        const uint32_t ig = (uint32_t)__ldg(bg + 2 + lane) | (((uint32_t)__ldg(bg + 66 + ib32) >> qh_sh & 3u) << 8);
        const uint32_t sg = __ldg(bg + 34 + lane);
        const uint8_t scg = __ldg(bg + 74 + ib32);
        const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
        const uint32_t iu = (uint32_t)__ldg(bu + 2 + lane) | (((uint32_t)__ldg(bu + 66 + ib32) >> qh_sh & 3u) << 8);
        const uint32_t su = __ldg(bu + 34 + lane);
        const uint8_t scu = __ldg(bu + 74 + ib32);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        acc_g += iq2s_dp_term(dwg, s_lo[ig], s_hi[ig], sg, scg, l, q8, dy);
        acc_u += iq2s_dp_term(dwu, s_lo[iu], s_hi[iu], su, scu, l, q8, dy);
    }

    const float g = warp_reduce_sum(acc_g) * 0.125f;
    const float u = warp_reduce_sum(acc_u) * 0.125f;
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_iq2_s_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 82;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;
    float a0 = 0.0f, a1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = wd0 + (size_t)b * 82;
        const uint8_t* b1 = wd1 + (size_t)b * 82;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(b0)));
        const uint32_t i0 = (uint32_t)__ldg(b0 + 2 + lane) | (((uint32_t)__ldg(b0 + 66 + ib32) >> qh_sh & 3u) << 8);
        const uint32_t s0 = __ldg(b0 + 34 + lane);
        const uint8_t sc0 = __ldg(b0 + 74 + ib32);
        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(b1)));
        const uint32_t i1 = (uint32_t)__ldg(b1 + 2 + lane) | (((uint32_t)__ldg(b1 + 66 + ib32) >> qh_sh & 3u) << 8);
        const uint32_t s1 = __ldg(b1 + 34 + lane);
        const uint8_t sc1 = __ldg(b1 + 74 + ib32);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        a0 += iq2s_dp_term(dw0, s_lo[i0], s_hi[i0], s0, sc0, l, q8, dy);
        a1 += iq2s_dp_term(dw1, s_lo[i1], s_hi[i1], s1, sc1, l, q8, dy);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void k_moe6_iq3_xxs_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 98;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
    const int sign_shift = 7 * l;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 98;
        const uint8_t* bu = wu_row + (size_t)b * 98;
        const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
        const uint8_t gg0 = __ldg(bg + q_off), gg1 = __ldg(bg + q_off + 1);
        const uint32_t ag = load_u32_ldg_aligned2(bg + a_off);
        const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
        const uint8_t gu0 = __ldg(bu + q_off), gu1 = __ldg(bu + q_off + 1);
        const uint32_t au = load_u32_ldg_aligned2(bu + a_off);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        acc_g += iq3xxs_dp_term(dwg, s_grid[gg0], s_grid[gg1], ag, sign_shift, q8, dy);
        acc_u += iq3xxs_dp_term(dwu, s_grid[gu0], s_grid[gu1], au, sign_shift, q8, dy);
    }

    const float g = warp_reduce_sum(acc_g) * 0.25f;
    const float u = warp_reduce_sum(acc_u) * 0.25f;
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_iq3_xxs_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 98;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.25f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
    const int sign_shift = 7 * l;
    float a0 = 0.0f, a1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = wd0 + (size_t)b * 98;
        const uint8_t* b1 = wd1 + (size_t)b * 98;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(b0)));
        const uint8_t g00 = __ldg(b0 + q_off), g01 = __ldg(b0 + q_off + 1);
        const uint32_t ax0 = load_u32_ldg_aligned2(b0 + a_off);
        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(b1)));
        const uint8_t g10 = __ldg(b1 + q_off), g11 = __ldg(b1 + q_off + 1);
        const uint32_t ax1 = load_u32_ldg_aligned2(b1 + a_off);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        a0 += iq3xxs_dp_term(dw0, s_grid[g00], s_grid[g01], ax0, sign_shift, q8, dy);
        a1 += iq3xxs_dp_term(dw1, s_grid[g10], s_grid[g11], ax1, sign_shift, q8, dy);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq2_s_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    __shared__ float s_mid[4][32];
    const uint64_t ge = __ldg(iq2s_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 82;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;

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
                const uint8_t* bg = wg_row + (size_t)b * 82;
                const uint8_t* bu = wu_row + (size_t)b * 82;
                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
                const uint32_t ig = (uint32_t)__ldg(bg + 2 + lane) | (((uint32_t)__ldg(bg + 66 + ib32) >> qh_sh & 3u) << 8);
                const uint32_t sg = __ldg(bg + 34 + lane);
                const uint8_t scg = __ldg(bg + 74 + ib32);
                const float dwg_ls = dwg * (float)(2u * ((l < 2) ? (scg & 0x0fu) : (scg >> 4)) + 1u);
                const int wg_lo = apply_sign4_i8(s_lo[ig], sg & 0x0fu);
                const int wg_hi = apply_sign4_i8(s_hi[ig], (sg >> 4) & 0x0fu);

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
                const uint32_t iu = (uint32_t)__ldg(bu + 2 + lane) | (((uint32_t)__ldg(bu + 66 + ib32) >> qh_sh & 3u) << 8);
                const uint32_t su = __ldg(bu + 34 + lane);
                const uint8_t scu = __ldg(bu + 74 + ib32);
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

__global__ void k_moe_grouped_iq2_s_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 82;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;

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
            const uint8_t* blk = wd + (size_t)b * 82;
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
            const uint32_t idx = (uint32_t)__ldg(blk + 2 + lane) | (((uint32_t)__ldg(blk + 66 + ib32) >> qh_sh & 3u) << 8);
            const uint32_t s = __ldg(blk + 34 + lane);
            const uint8_t sc = __ldg(blk + 74 + ib32);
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

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq3_xxs_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_mid[4][32];
    if (threadIdx.x < 256) {
        s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 98;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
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
                const uint8_t* bg = wg_row + (size_t)b * 98;
                const uint8_t* bu = wu_row + (size_t)b * 98;
                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
                const uint8_t gg0 = __ldg(bg + q_off), gg1 = __ldg(bg + q_off + 1);
                const uint32_t auxg = load_u32_ldg_aligned2(bg + a_off);
                const uint32_t sg = parity_sign8((auxg >> sign_shift) & 127u);
                const float dwg_ls = dwg * (float)(2u * (auxg >> 28) + 1u);
                const int wg_lo = apply_sign4_i8(s_grid[gg0], sg & 0x0fu);
                const int wg_hi = apply_sign4_i8(s_grid[gg1], (sg >> 4) & 0x0fu);

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
                const uint8_t gu0 = __ldg(bu + q_off), gu1 = __ldg(bu + q_off + 1);
                const uint32_t auxu = load_u32_ldg_aligned2(bu + a_off);
                const uint32_t su = parity_sign8((auxu >> sign_shift) & 127u);
                const float dwu_ls = dwu * (float)(2u * (auxu >> 28) + 1u);
                const int wu_lo = apply_sign4_i8(s_grid[gu0], su & 0x0fu);
                const int wu_hi = apply_sign4_i8(s_grid[gu1], (su >> 4) & 0x0fu);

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
                const float g = warp_reduce_sum(ag[m]) * 0.25f;
                const float u = warp_reduce_sum(au[m]) * 0.25f;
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

__global__ void k_moe_grouped_iq3_xxs_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 98;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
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
            const uint8_t* blk = wd + (size_t)b * 98;
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
            const uint8_t g0 = __ldg(blk + q_off), g1 = __ldg(blk + q_off + 1);
            const uint32_t aux1 = load_u32_ldg_aligned2(blk + a_off);
            const uint32_t s = parity_sign8((aux1 >> sign_shift) & 127u);
            const float dw_ls = dw * (float)(2u * (aux1 >> 28) + 1u);
            const int w_lo = apply_sign4_i8(s_grid[g0], s & 0x0fu);
            const int w_hi = apply_sign4_i8(s_grid[g1], (s >> 4) & 0x0fu);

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
                const float v = warp_reduce_sum(acc[m]) * (0.25f * __ldg(&dp->weights[m]));
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

}
