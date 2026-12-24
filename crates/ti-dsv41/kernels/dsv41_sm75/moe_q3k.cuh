__device__ __forceinline__ int q3k_unpack4_aos(
    uint32_t q_raw, uint32_t h_raw, int shift, int ib32
) {
    const uint32_t q4 = (q_raw >> shift) & 0x03030303u;
    const uint32_t m_inv = (~(h_raw >> ib32)) & 0x01010101u;
    return (int)(q4 | (m_inv * 0xfcu));
}

__device__ __forceinline__ int q3k_aos_scale(
    const uint8_t* __restrict__ blk, int ib32, int l
) {
    const int half_l = l >> 1;
    const int lo_off = 96 + ((ib32 & 3) << 1) + half_l;
    const int hi_off = 104 + ((ib32 & 1) << 1) + half_l;
    const uint32_t lo = ((uint32_t)__ldg(blk + lo_off) >> (ib32 & 4)) & 0x0fu;
    const uint32_t hi = ((uint32_t)__ldg(blk + hi_off) >> ((ib32 >> 1) << 1)) & 0x03u;
    return (int)(lo | (hi << 4)) - 32;
}

__device__ __forceinline__ void q3k_unpack_sc_pair_soa(
    uint32_t a_lo, uint32_t a_hi, int ib, int& sc0, int& sc1
) {
    const int byte_sh = (ib & 1) << 4;
    const int lo_sh = ib & 4;
    const int hi_sh = (ib >> 1) << 1;
    const uint32_t lo16 = (a_lo >> byte_sh) >> lo_sh;
    const uint32_t hi16 = (a_hi >> byte_sh) >> hi_sh;
    sc0 = (int)((lo16 & 0x0fu) | ((hi16 & 0x03u) << 4)) - 32;
    sc1 = (int)(((lo16 >> 8) & 0x0fu) | (((hi16 >> 8) & 0x03u) << 4)) - 32;
}

__device__ __forceinline__ void q3k_pack_subblock(
    const uint8_t* __restrict__ hmask,
    const uint8_t* __restrict__ qs,
    int ib,
    uint32_t& q2_lo_out,
    uint32_t& q2_hi_out,
    uint32_t& nhm_out
) {
    const int shift = (ib & 3) << 1;
    const uint8_t* qp = qs + ((ib >> 2) << 5);
    uint32_t q2_lo = 0u;
    uint32_t q2_hi = 0u;
    uint32_t nhm = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b_lo = 0u;
        uint32_t b_hi = 0u;
        uint32_t b_nhm = 0u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int k_lo = c * 4 + j;
            const int k_hi = 16 + k_lo;
            b_lo |= (((uint32_t)__ldg(qp + k_lo) >> shift) & 3u) << (c * 2);
            b_hi |= (((uint32_t)__ldg(qp + k_hi) >> shift) & 3u) << (c * 2);
            b_nhm |= (((~(uint32_t)__ldg(hmask + k_lo)) >> ib) & 1u) << c;
            b_nhm |= (((~(uint32_t)__ldg(hmask + k_hi)) >> ib) & 1u) << (4 + c);
        }
        q2_lo |= b_lo << (j * 8);
        q2_hi |= b_hi << (j * 8);
        nhm |= b_nhm << (j * 8);
    }
    q2_lo_out = q2_lo;
    q2_hi_out = q2_hi;
    nhm_out = nhm;
}

__device__ __forceinline__ void store_dequant4_f16_q3k(__half* dst, uint32_t w4, float dl) {
    const int8_t v0 = (int8_t)(w4 & 0xffu);
    const int8_t v1 = (int8_t)((w4 >> 8) & 0xffu);
    const int8_t v2 = (int8_t)((w4 >> 16) & 0xffu);
    const int8_t v3 = (int8_t)((w4 >> 24) & 0xffu);
    __align__(8) __half2 p[2];
    p[0] = __floats2half2_rn(dl * (float)v0, dl * (float)v1);
    p[1] = __floats2half2_rn(dl * (float)v2, dl * (float)v3);
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(p);
}

__device__ __forceinline__ void q3k_soa16_dp32_row(
    uint32_t q2_lo, uint32_t q2_hi, uint32_t nhm,
    uint32_t a_lo, uint32_t a_hi, int ib, float dw,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy, float& acc
) {
    int sc0, sc1;
    q3k_unpack_sc_pair_soa(a_lo, a_hi, ib, sc0, sc1);
    const uint32_t w0 = (q2_lo & 0x03030303u)        | (((nhm     ) & 0x01010101u) * 0xfcu);
    const uint32_t w1 = ((q2_lo >> 2) & 0x03030303u) | (((nhm >> 1) & 0x01010101u) * 0xfcu);
    const uint32_t w2 = ((q2_lo >> 4) & 0x03030303u) | (((nhm >> 2) & 0x01010101u) * 0xfcu);
    const uint32_t w3 = ((q2_lo >> 6) & 0x03030303u) | (((nhm >> 3) & 0x01010101u) * 0xfcu);
    int dp0 = __dp4a((int)w0, q8_0.x, 0);
    dp0 = __dp4a((int)w1, q8_0.y, dp0);
    dp0 = __dp4a((int)w2, q8_1.x, dp0);
    dp0 = __dp4a((int)w3, q8_1.y, dp0);
    const uint32_t w4 = (q2_hi & 0x03030303u)        | (((nhm >> 4) & 0x01010101u) * 0xfcu);
    const uint32_t w5 = ((q2_hi >> 2) & 0x03030303u) | (((nhm >> 5) & 0x01010101u) * 0xfcu);
    const uint32_t w6 = ((q2_hi >> 4) & 0x03030303u) | (((nhm >> 6) & 0x01010101u) * 0xfcu);
    const uint32_t w7 = ((q2_hi >> 6) & 0x03030303u) | (((nhm >> 7) & 0x01010101u) * 0xfcu);
    int dp1 = __dp4a((int)w4, q8_2.x, 0);
    dp1 = __dp4a((int)w5, q8_2.y, dp1);
    dp1 = __dp4a((int)w6, q8_3.x, dp1);
    dp1 = __dp4a((int)w7, q8_3.y, dp1);
    acc = fmaf(dw * dy, (float)(sc0 * dp0 + sc1 * dp1), acc);
}

__device__ __forceinline__ void q3k_soa16_dp32_4rows(
    const uint8_t* __restrict__ bp, int lane, int g, int ib,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy, float& a0, float& a1, float& a2, float& a3
) {
    const uint4 q2_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q2_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 nhm4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 sc_lo = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + ((ib >> 1) & 1));
    const uint4 sc_hi = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + 2);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    q3k_soa16_dp32_row(q2_lo.x, q2_hi.x, nhm4.x, sc_lo.x, sc_hi.x, ib, dw01.x, q8_0, q8_1, q8_2, q8_3, dy, a0);
    q3k_soa16_dp32_row(q2_lo.y, q2_hi.y, nhm4.y, sc_lo.y, sc_hi.y, ib, dw01.y, q8_0, q8_1, q8_2, q8_3, dy, a1);
    q3k_soa16_dp32_row(q2_lo.z, q2_hi.z, nhm4.z, sc_lo.z, sc_hi.z, ib, dw23.x, q8_0, q8_1, q8_2, q8_3, dy, a2);
    q3k_soa16_dp32_row(q2_lo.w, q2_hi.w, nhm4.w, sc_lo.w, sc_hi.w, ib, dw23.y, q8_0, q8_1, q8_2, q8_3, dy, a3);
}

__device__ __forceinline__ void q3k_soa16_grouped_row(
    uint32_t q2_lo, uint32_t q2_hi, uint32_t nhm,
    uint32_t a_lo, uint32_t a_hi, int ib, float dw,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    int sc0, sc1;
    q3k_unpack_sc_pair_soa(a_lo, a_hi, ib, sc0, sc1);
    const int w0 = (int)((q2_lo & 0x03030303u)        | (((nhm     ) & 0x01010101u) * 0xfcu));
    const int w1 = (int)(((q2_lo >> 2) & 0x03030303u) | (((nhm >> 1) & 0x01010101u) * 0xfcu));
    const int w2 = (int)(((q2_lo >> 4) & 0x03030303u) | (((nhm >> 2) & 0x01010101u) * 0xfcu));
    const int w3 = (int)(((q2_lo >> 6) & 0x03030303u) | (((nhm >> 3) & 0x01010101u) * 0xfcu));
    const int w4 = (int)((q2_hi & 0x03030303u)        | (((nhm >> 4) & 0x01010101u) * 0xfcu));
    const int w5 = (int)(((q2_hi >> 2) & 0x03030303u) | (((nhm >> 5) & 0x01010101u) * 0xfcu));
    const int w6 = (int)(((q2_hi >> 4) & 0x03030303u) | (((nhm >> 6) & 0x01010101u) * 0xfcu));
    const int w7 = (int)(((q2_hi >> 6) & 0x03030303u) | (((nhm >> 7) & 0x01010101u) * 0xfcu));
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 q0 = __ldg(qp + 0);
            const int2 q1 = __ldg(qp + 1);
            const int2 q2 = __ldg(qp + 2);
            const int2 q3 = __ldg(qp + 3);
            int dp0 = __dp4a(w0, q0.x, 0);
            dp0 = __dp4a(w1, q0.y, dp0);
            dp0 = __dp4a(w2, q1.x, dp0);
            dp0 = __dp4a(w3, q1.y, dp0);
            int dp1 = __dp4a(w4, q2.x, 0);
            dp1 = __dp4a(w5, q2.y, dp1);
            dp1 = __dp4a(w6, q3.x, dp1);
            dp1 = __dp4a(w7, q3.y, dp1);
            acc[m] = fmaf(dw * dy, (float)(sc0 * dp0 + sc1 * dp1), acc[m]);
        }
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q3_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 110;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = (ib32 & 3) << 1;
    const int q_off = 32 + ((ib32 >> 2) << 5) + l * 8;
    const int h_off = l * 8;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 110;
        const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk + 108)));
        const float dw_sc = dw * (float)q3k_aos_scale(blk, ib32, l);
        const uint32_t q_raw0 = load_u32_ldg_aligned2(blk + q_off);
        const uint32_t h_raw0 = load_u32_ldg_aligned2(blk + h_off);
        const uint32_t q_raw1 = load_u32_ldg_aligned2(blk + q_off + 4);
        const uint32_t h_raw1 = load_u32_ldg_aligned2(blk + h_off + 4);
        const int w_lo = q3k_unpack4_aos(q_raw0, h_raw0, shift, ib32);
        const int w_hi = q3k_unpack4_aos(q_raw1, h_raw1, shift, ib32);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = x_base + (size_t)m * nb32 + b * 8 + ib32;
            const float dy = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            acc[m] += (dw_sc * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

extern "C" {

__global__ void k_repack_q3_k_soa16_oop(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 110;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int r0 = tile * 16 + g * 4;
    uint8_t* dst_tile = dst + (size_t)tile * (size_t)nb * 1760;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = dst_tile + (size_t)b * 1760;
        const uint8_t* b0 = src + (size_t)(r0 + 0) * row_bytes + (size_t)b * 110;
        const uint8_t* b1 = src + (size_t)(r0 + 1) * row_bytes + (size_t)b * 110;
        const uint8_t* b2 = src + (size_t)(r0 + 2) * row_bytes + (size_t)b * 110;
        const uint8_t* b3 = src + (size_t)(r0 + 3) * row_bytes + (size_t)b * 110;
        uint32_t lo0, hi0, hm0, lo1, hi1, hm1, lo2, hi2, hm2, lo3, hi3, hm3;
        q3k_pack_subblock(b0, b0 + 32, ib, lo0, hi0, hm0);
        q3k_pack_subblock(b1, b1 + 32, ib, lo1, hi1, hm1);
        q3k_pack_subblock(b2, b2 + 32, ib, lo2, hi2, hm2);
        q3k_pack_subblock(b3, b3 + 32, ib, lo3, hi3, hm3);
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(lo0, lo1, lo2, lo3);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(hi0, hi1, hi2, hi3);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(hm0, hm1, hm2, hm3);
        if (ib < 3) {
            const int soff = 96 + ib * 4;
            reinterpret_cast<uint4*>(bp + 1536)[g * 3 + ib] = make_uint4(
                load_u32_ldg_aligned2(b0 + soff),
                load_u32_ldg_aligned2(b1 + soff),
                load_u32_ldg_aligned2(b2 + soff),
                load_u32_ldg_aligned2(b3 + soff)
            );
        }
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(b0 + 108))
                               | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(b1 + 108)) << 16);
            const uint32_t d23 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(b2 + 108))
                               | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(b3 + 108)) << 16);
            reinterpret_cast<uint2*>(bp + 1728)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_r4_to_soa16_q3_k(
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
        uint32_t lo0, hi0, hm0, lo1, hi1, hm1, lo2, hi2, hm2, lo3, hi3, hm3;
        q3k_pack_subblock(rb + 0 * 32, rb + 128 + 0 * 64, ib, lo0, hi0, hm0);
        q3k_pack_subblock(rb + 1 * 32, rb + 128 + 1 * 64, ib, lo1, hi1, hm1);
        q3k_pack_subblock(rb + 2 * 32, rb + 128 + 2 * 64, ib, lo2, hi2, hm2);
        q3k_pack_subblock(rb + 3 * 32, rb + 128 + 3 * 64, ib, lo3, hi3, hm3);
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(lo0, lo1, lo2, lo3);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(hi0, hi1, hi2, hi3);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(hm0, hm1, hm2, hm3);
        if (ib < 3) {
            const int soff = ib * 4;
            reinterpret_cast<uint4*>(bp + 1536)[g * 3 + ib] = make_uint4(
                load_u32_ldg_aligned2(rb + 384 + 0 * 12 + soff),
                load_u32_ldg_aligned2(rb + 384 + 1 * 12 + soff),
                load_u32_ldg_aligned2(rb + 384 + 2 * 12 + soff),
                load_u32_ldg_aligned2(rb + 384 + 3 * 12 + soff)
            );
        }
        if (ib == 0) {
            const uint16_t* dp = reinterpret_cast<const uint16_t*>(rb + 432);
            const uint32_t d01 = (uint32_t)__ldg(dp + 0) | ((uint32_t)__ldg(dp + 1) << 16);
            const uint32_t d23 = (uint32_t)__ldg(dp + 2) | ((uint32_t)__ldg(dp + 3) << 16);
            reinterpret_cast<uint2*>(bp + 1728)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_q3_k_soa16_gate_up_swiglu_q8(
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
            q3k_soa16_dp32_4rows(
                w_tile + (size_t)b * 1760, lane, g, ib,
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

__global__ void __launch_bounds__(256, 4) k_moe6_q3_k_soa16_down_p4(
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
            q3k_soa16_dp32_4rows(
                w_tile + (size_t)b * 1760, lane, g, ib,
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

__global__ void __launch_bounds__(256, 3) k_moe_grouped_q3_k_soa16_gate_up_swiglu_q8(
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

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 q2_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q2_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 nhm4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 sc_lo = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + ((ib >> 1) & 1));
            const uint4 sc_hi = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + 2);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            q3k_soa16_grouped_row(q2_lo.x, q2_hi.x, nhm4.x, sc_lo.x, sc_hi.x, ib, dw01.x, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            q3k_soa16_grouped_row(q2_lo.y, q2_hi.y, nhm4.y, sc_lo.y, sc_hi.y, ib, dw01.y, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            q3k_soa16_grouped_row(q2_lo.z, q2_hi.z, nhm4.z, sc_lo.z, sc_hi.z, ib, dw23.x, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            q3k_soa16_grouped_row(q2_lo.w, q2_hi.w, nhm4.w, sc_lo.w, sc_hi.w, ib, dw23.y, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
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

__global__ void __launch_bounds__(256, 2) k_moe_grouped_q3_k_soa16_down_scatter_add(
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

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 q2_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q2_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 nhm4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 sc_lo = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + ((ib >> 1) & 1));
            const uint4 sc_hi = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + 2);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int mb = dp->mid_base;
            const int b_ib = b * 8 + ib;
            q3k_soa16_grouped_row(q2_lo.x, q2_hi.x, nhm4.x, sc_lo.x, sc_hi.x, ib, dw01.x, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc0);
            q3k_soa16_grouped_row(q2_lo.y, q2_hi.y, nhm4.y, sc_lo.y, sc_hi.y, ib, dw01.y, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc1);
            q3k_soa16_grouped_row(q2_lo.z, q2_hi.z, nhm4.z, sc_lo.z, sc_hi.z, ib, dw23.x, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc2);
            q3k_soa16_grouped_row(q2_lo.w, q2_hi.w, nhm4.w, sc_lo.w, sc_hi.w, ib, dw23.y, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc3);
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

__global__ void __launch_bounds__(256, 4) k_gemv_q3_k_soa16_q8_1(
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
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1760;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 q2_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q2_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 nhm4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 sc_lo = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + ((ib >> 1) & 1));
            const uint4 sc_hi = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + 2);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            q3k_soa16_grouped_row(q2_lo.x, q2_hi.x, nhm4.x, sc_lo.x, sc_hi.x, ib, dw01.x, x_base, nb32, b_ib, mc, m0, m0 + 1, m0 + 2, m0 + 3, acc0);
            q3k_soa16_grouped_row(q2_lo.y, q2_hi.y, nhm4.y, sc_lo.y, sc_hi.y, ib, dw01.y, x_base, nb32, b_ib, mc, m0, m0 + 1, m0 + 2, m0 + 3, acc1);
            q3k_soa16_grouped_row(q2_lo.z, q2_hi.z, nhm4.z, sc_lo.z, sc_hi.z, ib, dw23.x, x_base, nb32, b_ib, mc, m0, m0 + 1, m0 + 2, m0 + 3, acc2);
            q3k_soa16_grouped_row(q2_lo.w, q2_hi.w, nhm4.w, sc_lo.w, sc_hi.w, ib, dw23.y, x_base, nb32, b_ib, mc, m0, m0 + 1, m0 + 2, m0 + 3, acc3);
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

__device__ __forceinline__ void dequant_q3_k_soa16_row_f16(
    __half* __restrict__ out,
    uint32_t ql, uint32_t qh, uint32_t nh, uint32_t sl, uint32_t sh,
    int ib, float dw
) {
    int sc0, sc1;
    q3k_unpack_sc_pair_soa(sl, sh, ib, sc0, sc1);
    const float dl0 = dw * (float)sc0;
    const float dl1 = dw * (float)sc1;
    store_dequant4_f16_q3k(out +  0, (ql & 0x03030303u)        | (((nh     ) & 0x01010101u) * 0xfcu), dl0);
    store_dequant4_f16_q3k(out +  4, ((ql >> 2) & 0x03030303u) | (((nh >> 1) & 0x01010101u) * 0xfcu), dl0);
    store_dequant4_f16_q3k(out +  8, ((ql >> 4) & 0x03030303u) | (((nh >> 2) & 0x01010101u) * 0xfcu), dl0);
    store_dequant4_f16_q3k(out + 12, ((ql >> 6) & 0x03030303u) | (((nh >> 3) & 0x01010101u) * 0xfcu), dl0);
    store_dequant4_f16_q3k(out + 16, (qh & 0x03030303u)        | (((nh >> 4) & 0x01010101u) * 0xfcu), dl1);
    store_dequant4_f16_q3k(out + 20, ((qh >> 2) & 0x03030303u) | (((nh >> 5) & 0x01010101u) * 0xfcu), dl1);
    store_dequant4_f16_q3k(out + 24, ((qh >> 4) & 0x03030303u) | (((nh >> 6) & 0x01010101u) * 0xfcu), dl1);
    store_dequant4_f16_q3k(out + 28, ((qh >> 6) & 0x03030303u) | (((nh >> 7) & 0x01010101u) * 0xfcu), dl1);
}

__global__ void __launch_bounds__(256, 2) k_dequant_q3_k_soa16_f16(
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
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1760 + (size_t)b * 1760;
    const uint4 q2_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q2_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 nhm4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 sc_lo = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + ((ib >> 1) & 1));
    const uint4 sc_hi = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + g * 3 + 2);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    dequant_q3_k_soa16_row_f16(dst + (size_t)(n0 + 0) * (size_t)K + k_off, q2_lo.x, q2_hi.x, nhm4.x, sc_lo.x, sc_hi.x, ib, dw01.x);
    dequant_q3_k_soa16_row_f16(dst + (size_t)(n0 + 1) * (size_t)K + k_off, q2_lo.y, q2_hi.y, nhm4.y, sc_lo.y, sc_hi.y, ib, dw01.y);
    dequant_q3_k_soa16_row_f16(dst + (size_t)(n0 + 2) * (size_t)K + k_off, q2_lo.z, q2_hi.z, nhm4.z, sc_lo.z, sc_hi.z, ib, dw23.x);
    dequant_q3_k_soa16_row_f16(dst + (size_t)(n0 + 3) * (size_t)K + k_off, q2_lo.w, q2_hi.w, nhm4.w, sc_lo.w, sc_hi.w, ib, dw23.y);
}

__global__ void k_gemv_q3_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q3_k_q8_1_impl<1>(W, X_q8_1, Y, n, N, K); break;
        case 2: gemv_q3_k_q8_1_impl<2>(W, X_q8_1, Y, n, N, K); break;
        case 3: gemv_q3_k_q8_1_impl<3>(W, X_q8_1, Y, n, N, K); break;
        case 4: gemv_q3_k_q8_1_impl<4>(W, X_q8_1, Y, n, N, K); break;
        case 5: gemv_q3_k_q8_1_impl<5>(W, X_q8_1, Y, n, N, K); break;
        case 6: gemv_q3_k_q8_1_impl<6>(W, X_q8_1, Y, n, N, K); break;
        case 7: gemv_q3_k_q8_1_impl<7>(W, X_q8_1, Y, n, N, K); break;
        case 8: gemv_q3_k_q8_1_impl<8>(W, X_q8_1, Y, n, N, K); break;
        default: break;
    }
}

__global__ void k_dequant_q3_k_f16(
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
    const int shift = (ib32 & 3) << 1;
    const int q_off = 32 + ((ib32 >> 2) << 5) + l * 8;
    const int h_off = l * 8;
    const uint8_t* blk = W + (size_t)blk_idx * 110;
    const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk + 108)));
    const float dl = dw * (float)q3k_aos_scale(blk, ib32, l);
    const uint32_t w_lo = (uint32_t)q3k_unpack4_aos(
        load_u32_ldg_aligned2(blk + q_off), load_u32_ldg_aligned2(blk + h_off), shift, ib32
    );
    const uint32_t w_hi = (uint32_t)q3k_unpack4_aos(
        load_u32_ldg_aligned2(blk + q_off + 4), load_u32_ldg_aligned2(blk + h_off + 4), shift, ib32
    );
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    store_dequant4_f16_q3k(out + 0, w_lo, dl);
    store_dequant4_f16_q3k(out + 4, w_hi, dl);
}

__global__ void k_moe6_q3_k_gate_up_swiglu(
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
    const size_t row_bytes = (size_t)nb * 110;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = (ib32 & 3) << 1;
    const int q_off = 32 + ((ib32 >> 2) << 5) + l * 8;
    const int h_off = l * 8;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 110;
        const uint8_t* bu = wu_row + (size_t)b * 110;
        const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg + 108)))
                        * (float)q3k_aos_scale(bg, ib32, l);
        const int wg_lo = q3k_unpack4_aos(
            load_u32_ldg_aligned2(bg + q_off), load_u32_ldg_aligned2(bg + h_off), shift, ib32
        );
        const int wg_hi = q3k_unpack4_aos(
            load_u32_ldg_aligned2(bg + q_off + 4), load_u32_ldg_aligned2(bg + h_off + 4), shift, ib32
        );

        const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu + 108)))
                        * (float)q3k_aos_scale(bu, ib32, l);
        const int wu_lo = q3k_unpack4_aos(
            load_u32_ldg_aligned2(bu + q_off), load_u32_ldg_aligned2(bu + h_off), shift, ib32
        );
        const int wu_hi = q3k_unpack4_aos(
            load_u32_ldg_aligned2(bu + q_off + 4), load_u32_ldg_aligned2(bu + h_off + 4), shift, ib32
        );

        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        acc_g += (dwg * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
        acc_u += (dwu * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
    }

    const float g = warp_reduce_sum(acc_g);
    const float u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_q3_k_down_add(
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
    const size_t row_bytes = (size_t)nb * 110;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5);
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = (ib32 & 3) << 1;
    const int q_off = 32 + ((ib32 >> 2) << 5) + l * 8;
    const int h_off = l * 8;
    float a0 = 0.0f, a1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* r0 = wd0 + (size_t)b * 110;
        const uint8_t* r1 = wd1 + (size_t)b * 110;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(r0 + 108)))
                        * (float)q3k_aos_scale(r0, ib32, l);
        const int w0_lo = q3k_unpack4_aos(
            load_u32_ldg_aligned2(r0 + q_off), load_u32_ldg_aligned2(r0 + h_off), shift, ib32
        );
        const int w0_hi = q3k_unpack4_aos(
            load_u32_ldg_aligned2(r0 + q_off + 4), load_u32_ldg_aligned2(r0 + h_off + 4), shift, ib32
        );

        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(r1 + 108)))
                        * (float)q3k_aos_scale(r1, ib32, l);
        const int w1_lo = q3k_unpack4_aos(
            load_u32_ldg_aligned2(r1 + q_off), load_u32_ldg_aligned2(r1 + h_off), shift, ib32
        );
        const int w1_hi = q3k_unpack4_aos(
            load_u32_ldg_aligned2(r1 + q_off + 4), load_u32_ldg_aligned2(r1 + h_off + 4), shift, ib32
        );

        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        a0 += (dw0 * dy) * (float)__dp4a(w0_lo, q8.x, __dp4a(w0_hi, q8.y, 0));
        a1 += (dw1 * dy) * (float)__dp4a(w1_lo, q8.x, __dp4a(w1_hi, q8.y, 0));
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_q3_k_gate_up_swiglu_q8(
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
    const size_t row_bytes = (size_t)nb * 110;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = (ib32 & 3) << 1;
    const int q_off = 32 + ((ib32 >> 2) << 5) + l * 8;
    const int h_off = l * 8;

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
                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg + 108)))
                                * (float)q3k_aos_scale(bg, ib32, l);
                const int wg_lo = q3k_unpack4_aos(
                    load_u32_ldg_aligned2(bg + q_off), load_u32_ldg_aligned2(bg + h_off), shift, ib32
                );
                const int wg_hi = q3k_unpack4_aos(
                    load_u32_ldg_aligned2(bg + q_off + 4), load_u32_ldg_aligned2(bg + h_off + 4), shift, ib32
                );

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu + 108)))
                                * (float)q3k_aos_scale(bu, ib32, l);
                const int wu_lo = q3k_unpack4_aos(
                    load_u32_ldg_aligned2(bu + q_off), load_u32_ldg_aligned2(bu + h_off), shift, ib32
                );
                const int wu_hi = q3k_unpack4_aos(
                    load_u32_ldg_aligned2(bu + q_off + 4), load_u32_ldg_aligned2(bu + h_off + 4), shift, ib32
                );

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib32;
                        const float dy = __ldg(&yb->ds.x);
                        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                        ag[m] += (dwg * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
                        au[m] += (dwu * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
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

__global__ void k_moe_grouped_q3_k_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    int n_descs, int N, int K
) {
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
    const int shift = (ib32 & 3) << 1;
    const int q_off = 32 + ((ib32 >> 2) << 5) + l * 8;
    const int h_off = l * 8;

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
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk + 108)))
                           * (float)q3k_aos_scale(blk, ib32, l);
            const int w_lo = q3k_unpack4_aos(
                load_u32_ldg_aligned2(blk + q_off), load_u32_ldg_aligned2(blk + h_off), shift, ib32
            );
            const int w_hi = q3k_unpack4_aos(
                load_u32_ldg_aligned2(blk + q_off + 4), load_u32_ldg_aligned2(blk + h_off + 4), shift, ib32
            );

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib32;
                    const float dy = __ldg(&yb->ds.x);
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                    acc[m] += (dw * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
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

__device__ __forceinline__ void dsv_lora_r8_epilogue(
    const float* __restrict__ B_T,
    float* __restrict__ y,
    float sc,
    int t,
    int out_dim,
    int rank,
    float s_warp[8][8],
    float s_h[8]
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __syncthreads();

    if (wid == 0) {
        #pragma unroll 1
        for (int r = 0; r < rank; ++r) {
            float v = (lane < 8) ? s_warp[r][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                s_h[r] = v * sc;
            }
        }
    }
    __syncthreads();

    const int g_chunks = (int)gridDim.x;
    const int g_id = (int)blockIdx.x;
    const int slice_raw = (out_dim + g_chunks - 1) / g_chunks;
    const int slice_aligned = (slice_raw + 3) & ~3;
    const int o0 = min(out_dim, g_id * slice_aligned);
    const int o1 = min(out_dim, o0 + slice_aligned);
    if (o0 >= o1) {
        return;
    }

    float* y_row = y + (size_t)t * (size_t)out_dim;
    const bool vec4_ok = ((out_dim & 3) == 0)
        && ((((uintptr_t)B_T | (uintptr_t)y_row) & 15u) == 0u);
    if (vec4_ok) {
        const int o4_begin = o0 >> 2;
        const int o4_end = o1 >> 2;
        const int od4 = out_dim >> 2;
        const float4* b4 = reinterpret_cast<const float4*>(B_T);
        float4* y4 = reinterpret_cast<float4*>(y_row);
        #pragma unroll 1
        for (int o4 = o4_begin + tid; o4 < o4_end; o4 += 256) {
            float4 acc_y = y4[o4];
            const float4* bp = b4 + o4;
            #pragma unroll 1
            for (int r = 0; r < rank; ++r) {
                const float hr = s_h[r];
                const float4 bv = __ldg(bp);
                acc_y.x = fmaf(bv.x, hr, acc_y.x);
                acc_y.y = fmaf(bv.y, hr, acc_y.y);
                acc_y.z = fmaf(bv.z, hr, acc_y.z);
                acc_y.w = fmaf(bv.w, hr, acc_y.w);
                bp += od4;
            }
            y4[o4] = acc_y;
        }
    } else {
        #pragma unroll 1
        for (int o = o0 + tid; o < o1; o += 256) {
            float acc_y = y_row[o];
            const float* bp = B_T + o;
            #pragma unroll 1
            for (int r = 0; r < rank; ++r) {
                acc_y = fmaf(__ldg(bp), s_h[r], acc_y);
                bp += out_dim;
            }
            y_row[o] = acc_y;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_lora_add_r8_f32(
    const float* __restrict__ A,
    const float* __restrict__ B_T,
    const float* __restrict__ x,
    float* __restrict__ y,
    const float* __restrict__ d_row_scales,
    int m,
    int in_dim,
    int out_dim,
    int rank
) {
    __shared__ float s_warp[8][8];
    __shared__ float s_h[8];

    const int t = (int)blockIdx.y;
    if (t >= m || in_dim <= 0 || out_dim <= 0 || rank <= 0 || rank > 8) {
        return;
    }
    const float sc = __ldg(d_row_scales + t);
    if (sc == 0.0f) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* x_row = x + (size_t)t * (size_t)in_dim;
    const bool vec4_ok = ((in_dim & 3) == 0)
        && ((((uintptr_t)A | (uintptr_t)x_row) & 15u) == 0u);

    #pragma unroll 1
    for (int r0 = 0; r0 < rank; r0 += 4) {
        const int r_rem = rank - r0;
        const bool h1 = (r_rem > 1);
        const bool h2 = (r_rem > 2);
        const bool h3 = (r_rem > 3);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        const float* a_base = A + (size_t)r0 * (size_t)in_dim;

        if (vec4_ok) {
            const int k4 = in_dim >> 2;
            const int k4_2 = k4 + k4;
            const int k4_3 = k4_2 + k4;
            const float4* x4 = reinterpret_cast<const float4*>(x_row);
            const float4* a4 = reinterpret_cast<const float4*>(a_base);
            #pragma unroll 1
            for (int k = tid; k < k4; k += 256) {
                const float4 xv = __ldg(x4 + k);
                const float4* ap = a4 + k;
                {
                    const float4 av = __ldg(ap);
                    acc0 = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, acc0))));
                }
                if (h1) {
                    const float4 av = __ldg(ap + k4);
                    acc1 = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, acc1))));
                }
                if (h2) {
                    const float4 av = __ldg(ap + k4_2);
                    acc2 = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, acc2))));
                }
                if (h3) {
                    const float4 av = __ldg(ap + k4_3);
                    acc3 = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, acc3))));
                }
            }
        } else {
            const size_t stride = (size_t)in_dim;
            #pragma unroll 1
            for (int k = tid; k < in_dim; k += 256) {
                const float xv = __ldg(x_row + k);
                const float* ap = a_base + k;
                acc0 = fmaf(__ldg(ap), xv, acc0);
                if (h1) {
                    acc1 = fmaf(__ldg(ap + stride), xv, acc1);
                }
                if (h2) {
                    acc2 = fmaf(__ldg(ap + stride * 2u), xv, acc2);
                }
                if (h3) {
                    acc3 = fmaf(__ldg(ap + stride * 3u), xv, acc3);
                }
            }
        }

        const float w0 = warp_reduce_sum(acc0);
        if (lane == 0) {
            s_warp[r0][wid] = w0;
        }
        if (h1) {
            const float w1 = warp_reduce_sum(acc1);
            if (lane == 0) {
                s_warp[r0 + 1][wid] = w1;
            }
        }
        if (h2) {
            const float w2 = warp_reduce_sum(acc2);
            if (lane == 0) {
                s_warp[r0 + 2][wid] = w2;
            }
        }
        if (h3) {
            const float w3 = warp_reduce_sum(acc3);
            if (lane == 0) {
                s_warp[r0 + 3][wid] = w3;
            }
        }
    }

    dsv_lora_r8_epilogue(B_T, y, sc, t, out_dim, rank, s_warp, s_h);
}

__global__ void __launch_bounds__(256, 4) k_lora_add_r8_f16(
    const float* __restrict__ A,
    const float* __restrict__ B_T,
    const __half* __restrict__ x,
    float* __restrict__ y,
    const float* __restrict__ d_row_scales,
    int m,
    int in_dim,
    int out_dim,
    int rank
) {
    __shared__ float s_warp[8][8];
    __shared__ float s_h[8];

    const int t = (int)blockIdx.y;
    if (t >= m || in_dim <= 0 || out_dim <= 0 || rank <= 0 || rank > 8) {
        return;
    }
    const float sc = __ldg(d_row_scales + t);
    if (sc == 0.0f) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __half* x_row = x + (size_t)t * (size_t)in_dim;
    const bool vec4_ok = ((in_dim & 3) == 0)
        && (((uintptr_t)A & 15u) == 0u)
        && (((uintptr_t)x_row & 7u) == 0u);

    #pragma unroll 1
    for (int r0 = 0; r0 < rank; r0 += 4) {
        const int r_rem = rank - r0;
        const bool h1 = (r_rem > 1);
        const bool h2 = (r_rem > 2);
        const bool h3 = (r_rem > 3);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        const float* a_base = A + (size_t)r0 * (size_t)in_dim;

        if (vec4_ok) {
            const int k4 = in_dim >> 2;
            const int k4_2 = k4 + k4;
            const int k4_3 = k4_2 + k4;
            const uint2* x4 = reinterpret_cast<const uint2*>(x_row);
            const float4* a4 = reinterpret_cast<const float4*>(a_base);
            #pragma unroll 1
            for (int k = tid; k < k4; k += 256) {
                const uint2 xh = __ldg(x4 + k);
                const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xh.x));
                const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xh.y));
                const float4* ap = a4 + k;
                {
                    const float4 av = __ldg(ap);
                    acc0 = fmaf(av.x, x01.x, fmaf(av.y, x01.y, fmaf(av.z, x23.x, fmaf(av.w, x23.y, acc0))));
                }
                if (h1) {
                    const float4 av = __ldg(ap + k4);
                    acc1 = fmaf(av.x, x01.x, fmaf(av.y, x01.y, fmaf(av.z, x23.x, fmaf(av.w, x23.y, acc1))));
                }
                if (h2) {
                    const float4 av = __ldg(ap + k4_2);
                    acc2 = fmaf(av.x, x01.x, fmaf(av.y, x01.y, fmaf(av.z, x23.x, fmaf(av.w, x23.y, acc2))));
                }
                if (h3) {
                    const float4 av = __ldg(ap + k4_3);
                    acc3 = fmaf(av.x, x01.x, fmaf(av.y, x01.y, fmaf(av.z, x23.x, fmaf(av.w, x23.y, acc3))));
                }
            }
        } else {
            const size_t stride = (size_t)in_dim;
            #pragma unroll 1
            for (int k = tid; k < in_dim; k += 256) {
                const float xv = __half2float(__ldg(x_row + k));
                const float* ap = a_base + k;
                acc0 = fmaf(__ldg(ap), xv, acc0);
                if (h1) {
                    acc1 = fmaf(__ldg(ap + stride), xv, acc1);
                }
                if (h2) {
                    acc2 = fmaf(__ldg(ap + stride * 2u), xv, acc2);
                }
                if (h3) {
                    acc3 = fmaf(__ldg(ap + stride * 3u), xv, acc3);
                }
            }
        }

        const float w0 = warp_reduce_sum(acc0);
        if (lane == 0) {
            s_warp[r0][wid] = w0;
        }
        if (h1) {
            const float w1 = warp_reduce_sum(acc1);
            if (lane == 0) {
                s_warp[r0 + 1][wid] = w1;
            }
        }
        if (h2) {
            const float w2 = warp_reduce_sum(acc2);
            if (lane == 0) {
                s_warp[r0 + 2][wid] = w2;
            }
        }
        if (h3) {
            const float w3 = warp_reduce_sum(acc3);
            if (lane == 0) {
                s_warp[r0 + 3][wid] = w3;
            }
        }
    }

    dsv_lora_r8_epilogue(B_T, y, sc, t, out_dim, rank, s_warp, s_h);
}

__global__ void __launch_bounds__(256, 4) k_lora_add_r8_q8_1(
    const float* __restrict__ A,
    const float* __restrict__ B_T,
    const uint8_t* __restrict__ x,
    float* __restrict__ y,
    const float* __restrict__ d_row_scales,
    int m,
    int in_dim,
    int out_dim,
    int rank
) {
    __shared__ float s_warp[8][8];
    __shared__ float s_h[8];

    const int t = (int)blockIdx.y;
    if (t >= m || in_dim <= 0 || (in_dim & 31) != 0 || out_dim <= 0 || rank <= 0 || rank > 8) {
        return;
    }
    const float sc = __ldg(d_row_scales + t);
    if (sc == 0.0f) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int nb32 = in_dim >> 5;
    const block_q8_1_dsv* xb_row = reinterpret_cast<const block_q8_1_dsv*>(x) + (size_t)t * (size_t)nb32;
    const bool a_vec4 = (((uintptr_t)A & 15u) == 0u);

    #pragma unroll 1
    for (int r0 = 0; r0 < rank; r0 += 4) {
        const int r_rem = rank - r0;
        const bool h1 = (r_rem > 1);
        const bool h2 = (r_rem > 2);
        const bool h3 = (r_rem > 3);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        const float* a_base = A + (size_t)r0 * (size_t)in_dim;

        if (a_vec4) {
            const int k4 = in_dim >> 2;
            const int k4_2 = k4 + k4;
            const int k4_3 = k4_2 + k4;
            const float4* a4 = reinterpret_cast<const float4*>(a_base);
            #pragma unroll 1
            for (int b = grp; b < nb32; b += 32) {
                const block_q8_1_dsv* blk = xb_row + b;
                const float dx = __ldg(&blk->ds.x);
                const uint32_t q4 = (uint32_t)__ldg(reinterpret_cast<const int*>(blk->qs) + sub);
                const float x0 = dx * (float)(int8_t)(q4 & 0xffu);
                const float x1 = dx * (float)(int8_t)((q4 >> 8) & 0xffu);
                const float x2 = dx * (float)(int8_t)((q4 >> 16) & 0xffu);
                const float x3 = dx * (float)(int8_t)((q4 >> 24) & 0xffu);
                const float4* ap = a4 + (b * 8 + sub);
                {
                    const float4 av = __ldg(ap);
                    acc0 = fmaf(av.x, x0, fmaf(av.y, x1, fmaf(av.z, x2, fmaf(av.w, x3, acc0))));
                }
                if (h1) {
                    const float4 av = __ldg(ap + k4);
                    acc1 = fmaf(av.x, x0, fmaf(av.y, x1, fmaf(av.z, x2, fmaf(av.w, x3, acc1))));
                }
                if (h2) {
                    const float4 av = __ldg(ap + k4_2);
                    acc2 = fmaf(av.x, x0, fmaf(av.y, x1, fmaf(av.z, x2, fmaf(av.w, x3, acc2))));
                }
                if (h3) {
                    const float4 av = __ldg(ap + k4_3);
                    acc3 = fmaf(av.x, x0, fmaf(av.y, x1, fmaf(av.z, x2, fmaf(av.w, x3, acc3))));
                }
            }
        } else {
            const size_t stride = (size_t)in_dim;
            #pragma unroll 1
            for (int b = grp; b < nb32; b += 32) {
                const block_q8_1_dsv* blk = xb_row + b;
                const float dx = __ldg(&blk->ds.x);
                const uint32_t q4 = (uint32_t)__ldg(reinterpret_cast<const int*>(blk->qs) + sub);
                const float x0 = dx * (float)(int8_t)(q4 & 0xffu);
                const float x1 = dx * (float)(int8_t)((q4 >> 8) & 0xffu);
                const float x2 = dx * (float)(int8_t)((q4 >> 16) & 0xffu);
                const float x3 = dx * (float)(int8_t)((q4 >> 24) & 0xffu);
                const float* ap = a_base + (b * 32 + sub * 4);
                acc0 = fmaf(__ldg(ap), x0, fmaf(__ldg(ap + 1), x1, fmaf(__ldg(ap + 2), x2, fmaf(__ldg(ap + 3), x3, acc0))));
                if (h1) {
                    const float* a1 = ap + stride;
                    acc1 = fmaf(__ldg(a1), x0, fmaf(__ldg(a1 + 1), x1, fmaf(__ldg(a1 + 2), x2, fmaf(__ldg(a1 + 3), x3, acc1))));
                }
                if (h2) {
                    const float* a2 = ap + stride * 2u;
                    acc2 = fmaf(__ldg(a2), x0, fmaf(__ldg(a2 + 1), x1, fmaf(__ldg(a2 + 2), x2, fmaf(__ldg(a2 + 3), x3, acc2))));
                }
                if (h3) {
                    const float* a3 = ap + stride * 3u;
                    acc3 = fmaf(__ldg(a3), x0, fmaf(__ldg(a3 + 1), x1, fmaf(__ldg(a3 + 2), x2, fmaf(__ldg(a3 + 3), x3, acc3))));
                }
            }
        }

        const float w0 = warp_reduce_sum(acc0);
        if (lane == 0) {
            s_warp[r0][wid] = w0;
        }
        if (h1) {
            const float w1 = warp_reduce_sum(acc1);
            if (lane == 0) {
                s_warp[r0 + 1][wid] = w1;
            }
        }
        if (h2) {
            const float w2 = warp_reduce_sum(acc2);
            if (lane == 0) {
                s_warp[r0 + 2][wid] = w2;
            }
        }
        if (h3) {
            const float w3 = warp_reduce_sum(acc3);
            if (lane == 0) {
                s_warp[r0 + 3][wid] = w3;
            }
        }
    }

    dsv_lora_r8_epilogue(B_T, y, sc, t, out_dim, rank, s_warp, s_h);
}

}
