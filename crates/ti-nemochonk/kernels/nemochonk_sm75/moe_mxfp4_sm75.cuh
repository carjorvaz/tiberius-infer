struct __align__(8) NcMoeGroup4Desc {
    uint64_t up_ptr;
    uint64_t down_ptr;
    int32_t m_cnt;
    int32_t mid_base;
    int32_t tok_ids[4];
    int32_t slot_ids[4];
    float weights[4];
};

__device__ __forceinline__ uint32_t nc_soa16_extract_row_u32(uint4 qb4, int R) {
    const uint32_t sel = (uint32_t)(R | ((R + 4) << 4));
    const uint32_t lo2 = __byte_perm(qb4.x, qb4.y, sel);
    const uint32_t hi2 = __byte_perm(qb4.z, qb4.w, sel);
    return __byte_perm(lo2, hi2, 0x5410u);
}

__device__ __forceinline__ void nc_mxfp4_soa16_dp32_row_paired(
    int R,
    const uint4 q0,
    const uint4 q1,
    const uint4 q2,
    const uint4 q3,
    const uint32_t e4,
    const int2 p0,
    const int2 p1,
    const int2 p2,
    const int2 p3,
    const float dy,
    float& acc
) {
    const float dw = nc_e8m0_to_fp32_half((uint8_t)((e4 >> (R * 8)) & 0xffu));
    int dp = nc_mxfp4_word_dp4a_paired(nc_soa16_extract_row_u32(q0, R), p0.x, p0.y, 0);
    dp = nc_mxfp4_word_dp4a_paired(nc_soa16_extract_row_u32(q1, R), p1.x, p1.y, dp);
    dp = nc_mxfp4_word_dp4a_paired(nc_soa16_extract_row_u32(q2, R), p2.x, p2.y, dp);
    dp = nc_mxfp4_word_dp4a_paired(nc_soa16_extract_row_u32(q3, R), p3.x, p3.y, dp);
    acc = fmaf(dw * dy, (float)dp, acc);
}

__device__ __forceinline__ void nc_mxfp4_soa16_dp32_4rows(
    const uint8_t* __restrict__ bp,
    int lane,
    const int2 q8_0,
    const int2 q8_1,
    const int2 q8_2,
    const int2 q8_3,
    const float dy,
    float& a0,
    float& a1,
    float& a2,
    float& a3
) {
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
    const int2 p0 = make_int2(
        (int)__byte_perm((uint32_t)q8_0.x, (uint32_t)q8_2.x, 0x5140u),
        (int)__byte_perm((uint32_t)q8_0.x, (uint32_t)q8_2.x, 0x7362u)
    );
    const int2 p1 = make_int2(
        (int)__byte_perm((uint32_t)q8_0.y, (uint32_t)q8_2.y, 0x5140u),
        (int)__byte_perm((uint32_t)q8_0.y, (uint32_t)q8_2.y, 0x7362u)
    );
    const int2 p2 = make_int2(
        (int)__byte_perm((uint32_t)q8_1.x, (uint32_t)q8_3.x, 0x5140u),
        (int)__byte_perm((uint32_t)q8_1.x, (uint32_t)q8_3.x, 0x7362u)
    );
    const int2 p3 = make_int2(
        (int)__byte_perm((uint32_t)q8_1.y, (uint32_t)q8_3.y, 0x5140u),
        (int)__byte_perm((uint32_t)q8_1.y, (uint32_t)q8_3.y, 0x7362u)
    );
    nc_mxfp4_soa16_dp32_row_paired(0, q0, q1, q2, q3, e4, p0, p1, p2, p3, dy, a0);
    nc_mxfp4_soa16_dp32_row_paired(1, q0, q1, q2, q3, e4, p0, p1, p2, p3, dy, a1);
    nc_mxfp4_soa16_dp32_row_paired(2, q0, q1, q2, q3, e4, p0, p1, p2, p3, dy, a2);
    nc_mxfp4_soa16_dp32_row_paired(3, q0, q1, q2, q3, e4, p0, p1, p2, p3, dy, a3);
}

__device__ __forceinline__ void nc_mxfp4_soa16_grouped_row(
    int R,
    const uint4 q0,
    const uint4 q1,
    const uint4 q2,
    const uint4 q3,
    const uint32_t e4,
    const nc_block_q8_1* __restrict__ x_base,
    int nb32,
    int b_ib,
    int m_cnt,
    int t0,
    int t1,
    int t2,
    int t3,
    float acc[4]
) {
    const float dw = nc_e8m0_to_fp32_half((uint8_t)((e4 >> (R * 8)) & 0xffu));
    const uint32_t r0 = nc_soa16_extract_row_u32(q0, R);
    const uint32_t r1 = nc_soa16_extract_row_u32(q1, R);
    const uint32_t r2 = nc_soa16_extract_row_u32(q2, R);
    const uint32_t r3 = nc_soa16_extract_row_u32(q3, R);
    int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
    nc_mxfp4_word_to_i8x2_split(r0, w0_lo, w0_hi);
    nc_mxfp4_word_to_i8x2_split(r1, w1_lo, w1_hi);
    nc_mxfp4_word_to_i8x2_split(r2, w2_lo, w2_hi);
    nc_mxfp4_word_to_i8x2_split(r3, w3_lo, w3_hi);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            int dp = __dp4a(w0_lo, x0.x, __dp4a(w0_hi, x2.x, 0));
            dp = __dp4a(w1_lo, x0.y, __dp4a(w1_hi, x2.y, dp));
            dp = __dp4a(w2_lo, x1.x, __dp4a(w2_hi, x3.x, dp));
            dp = __dp4a(w3_lo, x1.y, __dp4a(w3_hi, x3.y, dp));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }
}

__device__ __forceinline__ void nc_mxfp4_soa16_grouped8_row(
    int R,
    const uint4 q0,
    const uint4 q1,
    const uint4 q2,
    const uint4 q3,
    const uint32_t e4,
    const nc_block_q8_1* __restrict__ x_base,
    int nb32,
    int b_ib,
    int m_cnt,
    int t0,
    int t1,
    int t2,
    int t3,
    int t4,
    int t5,
    int t6,
    int t7,
    float acc[8]
) {
    const float dw = nc_e8m0_to_fp32_half((uint8_t)((e4 >> (R * 8)) & 0xffu));
    const uint32_t r0 = nc_soa16_extract_row_u32(q0, R);
    const uint32_t r1 = nc_soa16_extract_row_u32(q1, R);
    const uint32_t r2 = nc_soa16_extract_row_u32(q2, R);
    const uint32_t r3 = nc_soa16_extract_row_u32(q3, R);
    int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
    nc_mxfp4_word_to_i8x2_split(r0, w0_lo, w0_hi);
    nc_mxfp4_word_to_i8x2_split(r1, w1_lo, w1_hi);
    nc_mxfp4_word_to_i8x2_split(r2, w2_lo, w2_hi);
    nc_mxfp4_word_to_i8x2_split(r3, w3_lo, w3_hi);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : (m == 3) ? t3
                : (m == 4) ? t4 : (m == 5) ? t5 : (m == 6) ? t6 : t7;
            const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            int dp = __dp4a(w0_lo, x0.x, __dp4a(w0_hi, x2.x, 0));
            dp = __dp4a(w1_lo, x0.y, __dp4a(w1_hi, x2.y, dp));
            dp = __dp4a(w2_lo, x1.x, __dp4a(w2_hi, x3.x, dp));
            dp = __dp4a(w3_lo, x1.y, __dp4a(w3_hi, x3.y, dp));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }
}

template<int MT>
__device__ __forceinline__ void nc_gemv_mxfp4_raw_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb32 * 17u;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = sub_b; b < nb32; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 17u;
        const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
        const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
        int w_lo, w_hi;
        nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const nc_block_q8_1* yb = x_base + (size_t)m * (size_t)nb32 + b;
            const float dy = __ldg(&yb->ds.x);
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            const int dp = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = v;
        }
    }
}

template<int MC>
__device__ __forceinline__ void nc_mxfp4_soa16_grouped4_row(
    int R,
    const uint4 q0,
    const uint4 q1,
    const uint4 q2,
    const uint4 q3,
    const uint32_t e4,
    const nc_block_q8_1* __restrict__ x_base,
    int nb32,
    int b_ib,
    int t0,
    int t1,
    int t2,
    int t3,
    float acc[MC]
) {
    const float dw = nc_e8m0_to_fp32_half((uint8_t)((e4 >> (R * 8)) & 0xffu));
    const uint32_t r0 = nc_soa16_extract_row_u32(q0, R);
    const uint32_t r1 = nc_soa16_extract_row_u32(q1, R);
    const uint32_t r2 = nc_soa16_extract_row_u32(q2, R);
    const uint32_t r3 = nc_soa16_extract_row_u32(q3, R);
    int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
    nc_mxfp4_word_to_i8x2_split(r0, w0_lo, w0_hi);
    nc_mxfp4_word_to_i8x2_split(r1, w1_lo, w1_hi);
    nc_mxfp4_word_to_i8x2_split(r2, w2_lo, w2_hi);
    nc_mxfp4_word_to_i8x2_split(r3, w3_lo, w3_hi);
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
        const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b_ib;
        const float dy = __ldg(&yb->ds.x);
        const int2* qp = reinterpret_cast<const int2*>(yb->qs);
        const int2 x0 = __ldg(qp + 0);
        const int2 x1 = __ldg(qp + 1);
        const int2 x2 = __ldg(qp + 2);
        const int2 x3 = __ldg(qp + 3);
        int dp = __dp4a(w0_lo, x0.x, __dp4a(w0_hi, x2.x, 0));
        dp = __dp4a(w1_lo, x0.y, __dp4a(w1_hi, x2.y, dp));
        dp = __dp4a(w2_lo, x1.x, __dp4a(w2_hi, x3.x, dp));
        dp = __dp4a(w3_lo, x1.y, __dp4a(w3_hi, x3.y, dp));
        acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
    }
}

template<int MC>
__device__ __forceinline__ void nc_moe_grouped4_soa16_up_tile(
    const uint8_t* __restrict__ w_tile,
    const nc_block_q8_1* __restrict__ x_base,
    int nb,
    int nb32_x,
    int wid,
    int lane,
    int g,
    int ib,
    int t0,
    int t1,
    int t2,
    int t3,
    float clamp,
    float s_mid[4][128]
) {
    float acc0[MC];
    float acc1[MC];
    float acc2[MC];
    float acc3[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = w_tile + (size_t)b * 2176u;
        const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
        const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
        const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
        const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
        const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
        const int b_ib = b * 8 + ib;
        nc_mxfp4_soa16_grouped4_row<MC>(0, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, t0, t1, t2, t3, acc0);
        nc_mxfp4_soa16_grouped4_row<MC>(1, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, t0, t1, t2, t3, acc1);
        nc_mxfp4_soa16_grouped4_row<MC>(2, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, t0, t1, t2, t3, acc2);
        nc_mxfp4_soa16_grouped4_row<MC>(3, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, t0, t1, t2, t3, acc3);
    }

    const int base = wid * 16 + g * 4;
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        const float v0 = nc_warp_reduce_sum8(acc0[m]);
        const float v1 = nc_warp_reduce_sum8(acc1[m]);
        const float v2 = nc_warp_reduce_sum8(acc2[m]);
        const float v3 = nc_warp_reduce_sum8(acc3[m]);
        if (ib == 0) {
            s_mid[m][base + 0] = nc_relu2_tanh16(v0, clamp);
            s_mid[m][base + 1] = nc_relu2_tanh16(v1, clamp);
            s_mid[m][base + 2] = nc_relu2_tanh16(v2, clamp);
            s_mid[m][base + 3] = nc_relu2_tanh16(v3, clamp);
        }
    }
}

template<int MC>
__device__ __forceinline__ void nc_moe_grouped4_soa16_down_tile(
    const NcMoeGroup4Desc* __restrict__ dp,
    const uint8_t* __restrict__ w_tile,
    const nc_block_q8_1* __restrict__ mid_base,
    float* __restrict__ tmp_down,
    int nb,
    int nb32,
    int mb,
    int top_k,
    int dl,
    int row_base,
    int lane,
    int g,
    int ib
) {
    float acc0[MC];
    float acc1[MC];
    float acc2[MC];
    float acc3[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = w_tile + (size_t)b * 2176u;
        const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
        const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
        const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
        const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
        const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
        const int b_ib = b * 8 + ib;
        nc_mxfp4_soa16_grouped4_row<MC>(0, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, mb, mb + 1, mb + 2, mb + 3, acc0);
        nc_mxfp4_soa16_grouped4_row<MC>(1, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, mb, mb + 1, mb + 2, mb + 3, acc1);
        nc_mxfp4_soa16_grouped4_row<MC>(2, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, mb, mb + 1, mb + 2, mb + 3, acc2);
        nc_mxfp4_soa16_grouped4_row<MC>(3, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, mb, mb + 1, mb + 2, mb + 3, acc3);
    }

    const int r0 = row_base + g * 4;
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        const float wt = __ldg(&dp->weights[m]);
        const float v0 = nc_warp_reduce_sum8(acc0[m]) * wt;
        const float v1 = nc_warp_reduce_sum8(acc1[m]) * wt;
        const float v2 = nc_warp_reduce_sum8(acc2[m]) * wt;
        const float v3 = nc_warp_reduce_sum8(acc3[m]) * wt;
        if (ib == 0) {
            const int tok = __ldg(&dp->tok_ids[m]);
            const int sl = __ldg(&dp->slot_ids[m]);
            float* dst = tmp_down + ((size_t)tok * (size_t)top_k + (size_t)sl) * (size_t)dl + r0;
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        }
    }
}

template<int MC>
__device__ __forceinline__ void nc_moe_coexec_r4_up_chunk(
    const uint8_t* __restrict__ W_r4,
    const nc_block_q8_1* __restrict__ x_base,
    int nb32,
    int rg,
    int t0,
    int t1,
    int t2,
    int t3,
    float clamp,
    float s_mid[4][32]
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int sub_b = lane >> 2;
    const int l = lane & 3;
    const bool aligned4 = (((uintptr_t)W_r4 & 3u) == 0u);
    const uint8_t* w_rg = W_r4 + (size_t)rg * (size_t)nb32 * 68u;

    float acc0[MC];
    float acc1[MC];
    float acc2[MC];
    float acc3[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    for (int b = sub_b; b < nb32; b += 8) {
        const uint8_t* blk = w_rg + (size_t)b * 68u;
        const uint32_t q0 = aligned4
            ? __ldg(reinterpret_cast<const uint32_t*>(blk + l * 4))
            : nc_load_u32_unaligned_ldg(blk + l * 4);
        const uint32_t q1 = aligned4
            ? __ldg(reinterpret_cast<const uint32_t*>(blk + 16 + l * 4))
            : nc_load_u32_unaligned_ldg(blk + 16 + l * 4);
        const uint32_t q2 = aligned4
            ? __ldg(reinterpret_cast<const uint32_t*>(blk + 32 + l * 4))
            : nc_load_u32_unaligned_ldg(blk + 32 + l * 4);
        const uint32_t q3 = aligned4
            ? __ldg(reinterpret_cast<const uint32_t*>(blk + 48 + l * 4))
            : nc_load_u32_unaligned_ldg(blk + 48 + l * 4);
        const float dw0 = nc_e8m0_to_fp32_half(__ldg(blk + 64));
        const float dw1 = nc_e8m0_to_fp32_half(__ldg(blk + 65));
        const float dw2 = nc_e8m0_to_fp32_half(__ldg(blk + 66));
        const float dw3 = nc_e8m0_to_fp32_half(__ldg(blk + 67));
        int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
        nc_mxfp4_word_to_i8x2_split(q0, w0_lo, w0_hi);
        nc_mxfp4_word_to_i8x2_split(q1, w1_lo, w1_hi);
        nc_mxfp4_word_to_i8x2_split(q2, w2_lo, w2_hi);
        nc_mxfp4_word_to_i8x2_split(q3, w3_lo, w3_hi);

        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const int tok_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const nc_block_q8_1* yb = x_base + (size_t)tok_m * (size_t)nb32 + b;
            const float dy = __ldg(&yb->ds.x);
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            const int x_lo = __ldg(qp + l);
            const int x_hi = __ldg(qp + 4 + l);
            acc0[m] = fmaf(dw0 * dy, (float)__dp4a(w0_lo, x_lo, __dp4a(w0_hi, x_hi, 0)), acc0[m]);
            acc1[m] = fmaf(dw1 * dy, (float)__dp4a(w1_lo, x_lo, __dp4a(w1_hi, x_hi, 0)), acc1[m]);
            acc2[m] = fmaf(dw2 * dy, (float)__dp4a(w2_lo, x_lo, __dp4a(w2_hi, x_hi, 0)), acc2[m]);
            acc3[m] = fmaf(dw3 * dy, (float)__dp4a(w3_lo, x_lo, __dp4a(w3_hi, x_hi, 0)), acc3[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        const float v0 = nc_warp_reduce_sum(acc0[m]);
        const float v1 = nc_warp_reduce_sum(acc1[m]);
        const float v2 = nc_warp_reduce_sum(acc2[m]);
        const float v3 = nc_warp_reduce_sum(acc3[m]);
        if (lane == 0) {
            s_mid[m][wid * 4 + 0] = nc_relu2_tanh16(v0, clamp);
            s_mid[m][wid * 4 + 1] = nc_relu2_tanh16(v1, clamp);
            s_mid[m][wid * 4 + 2] = nc_relu2_tanh16(v2, clamp);
            s_mid[m][wid * 4 + 3] = nc_relu2_tanh16(v3, clamp);
        }
    }
}

template<int MC>
__device__ __forceinline__ void nc_moe_coexec_col_down_chunk(
    const uint8_t* __restrict__ W_col,
    const nc_block_q8_1* __restrict__ mid_base,
    const float* __restrict__ weights,
    const int32_t* __restrict__ out_tok_ids,
    float* __restrict__ y_lat,
    int m0,
    int dl,
    int nb_cols,
    size_t col_nb,
    size_t group_bytes,
    int row,
    size_t byte_off,
    bool is_hi,
    int add_to_dst
) {
    float acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        acc[m] = 0.0f;
    }

    for (int bg = 0; bg < nb_cols; ++bg) {
        const uint8_t* grp = W_col + (size_t)bg * group_bytes;
        const float dw = nc_e8m0_to_fp32_half(__ldg(grp + row));
        const uint8_t* cols_data = grp + (size_t)dl;
        int dp[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            dp[m] = 0;
        }
        #pragma unroll 1
        for (int c4 = 0; c4 < 8; ++c4) {
            const uint8_t* cp0 = cols_data + (size_t)(c4 * 4) * col_nb + byte_off;
            const uint8_t b0 = __ldg(cp0);
            const uint8_t b1 = __ldg(cp0 + col_nb);
            const uint8_t b2 = __ldg(cp0 + col_nb * 2u);
            const uint8_t b3 = __ldg(cp0 + col_nb * 3u);
            const uint32_t n0 = is_hi ? (uint32_t)(b0 >> 4) : (uint32_t)(b0 & 0x0fu);
            const uint32_t n1 = is_hi ? (uint32_t)(b1 >> 4) : (uint32_t)(b1 & 0x0fu);
            const uint32_t n2 = is_hi ? (uint32_t)(b2 >> 4) : (uint32_t)(b2 & 0x0fu);
            const uint32_t n3 = is_hi ? (uint32_t)(b3 >> 4) : (uint32_t)(b3 & 0x0fu);
            const int w4 = nc_mxfp4_packed4_to_i8x4(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const nc_block_q8_1* yb = mid_base + (size_t)(m0 + m) * (size_t)nb_cols + bg;
                const int x4 = __ldg(reinterpret_cast<const int*>(yb->qs) + c4);
                dp[m] = __dp4a(w4, x4, dp[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const nc_block_q8_1* yb = mid_base + (size_t)(m0 + m) * (size_t)nb_cols + bg;
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp[m], acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        const float wt = (weights != nullptr) ? __ldg(weights + m0 + m) : 1.0f;
        const int out_row = (out_tok_ids != nullptr) ? __ldg(out_tok_ids + m0 + m) : (m0 + m);
        float* dst = y_lat + (size_t)out_row * (size_t)dl + row;
        *dst = (add_to_dst != 0) ? fmaf(acc[m], wt, *dst) : (acc[m] * wt);
    }
}

template<int MC, typename DescT>
__device__ __forceinline__ void nc_moe_grouped_col_sparse_down_tile4(
    const DescT* __restrict__ dp,
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ mid_f32_base,
    const uint32_t* __restrict__ mid_mask_base,
    float* __restrict__ tmp_down,
    float s_red[2][128],
    int mb,
    int top_k,
    int dl,
    int fe,
    int nb_cols,
    size_t col_nb,
    size_t group_bytes,
    int t_n,
    int n_full_r32,
    int rem_r,
    int full_rows,
    int wid,
    int lane
) {
    const int local_rblk = lane >> 3;
    const int pair = (lane & 7) << 1;
    const int r_blk = t_n * 4 + local_rblk;
    const bool aligned2 = ((((uintptr_t)W_col) | (size_t)dl | col_nb) & 1u) == 0u;

    int row_lo0 = 0;
    int row_lo1 = 0;
    int row_hi0 = 0;
    int row_hi1 = 0;
    bool has_lo0 = false;
    bool has_lo1 = false;
    bool has_hi0 = false;
    bool has_hi1 = false;
    bool fast_full = false;
    size_t byte_off = 0u;

    if (r_blk < n_full_r32) {
        row_lo0 = r_blk * 32 + pair;
        row_lo1 = row_lo0 + 1;
        row_hi0 = row_lo0 + 16;
        row_hi1 = row_lo0 + 17;
        byte_off = (size_t)r_blk * 16u + (size_t)pair;
        has_lo0 = true;
        has_lo1 = true;
        has_hi0 = true;
        has_hi1 = true;
        fast_full = true;
    } else if (r_blk == n_full_r32 && rem_r > 0) {
        const int n_pairs = (rem_r + 1) >> 1;
        if (pair < n_pairs) {
            row_lo0 = full_rows + pair * 2;
            row_hi0 = row_lo0 + 1;
            byte_off = (size_t)n_full_r32 * 16u + (size_t)pair;
            has_lo0 = true;
            has_hi0 = (row_hi0 < dl);
        }
        if ((pair + 1) < n_pairs) {
            row_lo1 = full_rows + (pair + 1) * 2;
            row_hi1 = row_lo1 + 1;
            has_lo1 = true;
            has_hi1 = (row_hi1 < dl);
        }
    }

    float tot_lo0[MC];
    float tot_lo1[MC];
    float tot_hi0[MC];
    float tot_hi1[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        tot_lo0[m] = 0.0f;
        tot_lo1[m] = 0.0f;
        tot_hi0[m] = 0.0f;
        tot_hi1[m] = 0.0f;
    }

    const int bg_half = (nb_cols + 1) >> 1;
    const int bg0 = wid * bg_half;
    const int bg1 = min(nb_cols, bg0 + bg_half);

    for (int bg = bg0; bg < bg1; ++bg) {
        uint32_t um = 0u;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            um |= __ldg(mid_mask_base + (size_t)(mb + m) * (size_t)nb_cols + bg);
        }
        if (um == 0u) {
            continue;
        }
        const int k_base = bg << 5;
        float my_x[MC];
        const bool lane_act = ((um >> lane) & 1u) != 0u;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            my_x[m] = lane_act ? __ldg(mid_f32_base + (size_t)(mb + m) * (size_t)fe + k_base + lane) : 0.0f;
        }

        const uint8_t* grp = W_col + (size_t)bg * group_bytes;
        float dw_lo0 = 0.0f;
        float dw_lo1 = 0.0f;
        float dw_hi0 = 0.0f;
        float dw_hi1 = 0.0f;
        if (fast_full && aligned2) {
            const uint32_t slo = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(grp + row_lo0));
            const uint32_t shi = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(grp + row_hi0));
            dw_lo0 = nc_e8m0_to_fp32_half((uint8_t)(slo & 0xffu));
            dw_lo1 = nc_e8m0_to_fp32_half((uint8_t)(slo >> 8));
            dw_hi0 = nc_e8m0_to_fp32_half((uint8_t)(shi & 0xffu));
            dw_hi1 = nc_e8m0_to_fp32_half((uint8_t)(shi >> 8));
        } else {
            dw_lo0 = has_lo0 ? nc_e8m0_to_fp32_half(__ldg(grp + row_lo0)) : 0.0f;
            dw_lo1 = has_lo1 ? nc_e8m0_to_fp32_half(__ldg(grp + row_lo1)) : 0.0f;
            dw_hi0 = has_hi0 ? nc_e8m0_to_fp32_half(__ldg(grp + row_hi0)) : 0.0f;
            dw_hi1 = has_hi1 ? nc_e8m0_to_fp32_half(__ldg(grp + row_hi1)) : 0.0f;
        }
        const uint8_t* cols_data = grp + (size_t)dl;
        float grp_lo0[MC];
        float grp_lo1[MC];
        float grp_hi0[MC];
        float grp_hi1[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            grp_lo0[m] = 0.0f;
            grp_lo1[m] = 0.0f;
            grp_hi0[m] = 0.0f;
            grp_hi1[m] = 0.0f;
        }

        while (um != 0u) {
            const int c = __ffs((int)um) - 1;
            um &= (um - 1u);
            uint32_t p16 = 0u;
            if (fast_full && aligned2) {
                p16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(cols_data + (size_t)c * col_nb + byte_off));
            } else if (has_lo0) {
                const uint8_t* cp = cols_data + (size_t)c * col_nb + byte_off;
                p16 = (uint32_t)__ldg(cp);
                if (has_lo1) {
                    p16 |= ((uint32_t)__ldg(cp + 1) << 8);
                }
            }
            const int w4 = nc_mxfp4_packed4_to_i8x4(p16);
            const float w_lo0 = (float)(int8_t)(w4 & 0xff);
            const float w_hi0 = (float)(int8_t)((w4 >> 8) & 0xff);
            const float w_lo1 = (float)(int8_t)((w4 >> 16) & 0xff);
            const float w_hi1 = (float)(int8_t)((w4 >> 24) & 0xff);
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float xv = __shfl_sync(0xffffffffu, my_x[m], c);
                grp_lo0[m] = fmaf(w_lo0, xv, grp_lo0[m]);
                grp_hi0[m] = fmaf(w_hi0, xv, grp_hi0[m]);
                grp_lo1[m] = fmaf(w_lo1, xv, grp_lo1[m]);
                grp_hi1[m] = fmaf(w_hi1, xv, grp_hi1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            tot_lo0[m] = fmaf(dw_lo0, grp_lo0[m], tot_lo0[m]);
            tot_lo1[m] = fmaf(dw_lo1, grp_lo1[m], tot_lo1[m]);
            tot_hi0[m] = fmaf(dw_hi0, grp_hi0[m], tot_hi0[m]);
            tot_hi1[m] = fmaf(dw_hi1, grp_hi1[m], tot_hi1[m]);
        }
    }

    const int tile_row0 = t_n * 128;
    const int tid = (wid << 5) | lane;
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        if (has_lo0) s_red[wid][row_lo0 - tile_row0] = tot_lo0[m];
        if (has_lo1) s_red[wid][row_lo1 - tile_row0] = tot_lo1[m];
        if (has_hi0) s_red[wid][row_hi0 - tile_row0] = tot_hi0[m];
        if (has_hi1) s_red[wid][row_hi1 - tile_row0] = tot_hi1[m];
        __syncthreads();
        const float wt = __ldg(&dp->weights[m]);
        const int tok = __ldg(&dp->tok_ids[m]);
        const int sl = __ldg(&dp->slot_ids[m]);
        float* dst = tmp_down + ((size_t)tok * (size_t)top_k + (size_t)sl) * (size_t)dl;
        const int r_a = tile_row0 + tid;
        const int r_b = tile_row0 + tid + 64;
        if (r_a < dl) {
            dst[r_a] = (s_red[0][tid] + s_red[1][tid]) * wt;
        }
        if (r_b < dl) {
            dst[r_b] = (s_red[0][tid + 64] + s_red[1][tid + 64]) * wt;
        }
        __syncthreads();
    }
}

template<int MC, typename DescT>
__device__ __forceinline__ void nc_moe_grouped_col_sparse_down_tile(
    const DescT* __restrict__ dp,
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ mid_f32_base,
    const uint32_t* __restrict__ mid_mask_base,
    float* __restrict__ tmp_down,
    int mb,
    int top_k,
    int dl,
    int fe,
    int nb_cols,
    size_t col_nb,
    size_t group_bytes,
    int row_lo,
    int row_hi,
    bool has_lo,
    bool has_hi,
    size_t byte_off,
    int lane
) {
    float tot_lo[MC];
    float tot_hi[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        tot_lo[m] = 0.0f;
        tot_hi[m] = 0.0f;
    }

    for (int bg = 0; bg < nb_cols; ++bg) {
        uint32_t um = 0u;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            um |= __ldg(mid_mask_base + (size_t)(mb + m) * (size_t)nb_cols + bg);
        }
        if (um == 0u) {
            continue;
        }
        const int k_base = bg << 5;
        float my_x[MC];
        const bool lane_act = ((um >> lane) & 1u) != 0u;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            my_x[m] = lane_act ? __ldg(mid_f32_base + (size_t)(mb + m) * (size_t)fe + k_base + lane) : 0.0f;
        }
        const uint8_t* grp = W_col + (size_t)bg * group_bytes;
        const float dw_lo = has_lo ? nc_e8m0_to_fp32_half(__ldg(grp + row_lo)) : 0.0f;
        const float dw_hi = has_hi ? nc_e8m0_to_fp32_half(__ldg(grp + row_hi)) : 0.0f;
        const uint8_t* cols_data = grp + (size_t)dl;
        float grp_lo[MC];
        float grp_hi[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            grp_lo[m] = 0.0f;
            grp_hi[m] = 0.0f;
        }
        while (um != 0u) {
            const int c = __ffs((int)um) - 1;
            um &= (um - 1u);
            const uint8_t packed = has_lo ? __ldg(cols_data + (size_t)c * col_nb + byte_off) : 0u;
            const int w2 = nc_mxfp4_packed4_to_i8x4((uint32_t)packed);
            const float w_lo = (float)(int8_t)(w2 & 0xff);
            const float w_hi = (float)(int8_t)((w2 >> 8) & 0xff);
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float xv = __shfl_sync(0xffffffffu, my_x[m], c);
                grp_lo[m] = fmaf(w_lo, xv, grp_lo[m]);
                grp_hi[m] = fmaf(w_hi, xv, grp_hi[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            tot_lo[m] = fmaf(dw_lo, grp_lo[m], tot_lo[m]);
            tot_hi[m] = fmaf(dw_hi, grp_hi[m], tot_hi[m]);
        }
    }

    if (has_lo) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float wt = __ldg(&dp->weights[m]);
            const int tok = __ldg(&dp->tok_ids[m]);
            const int sl = __ldg(&dp->slot_ids[m]);
            float* dst = tmp_down + ((size_t)tok * (size_t)top_k + (size_t)sl) * (size_t)dl;
            dst[row_lo] = tot_lo[m] * wt;
            if (has_hi) {
                dst[row_hi] = tot_hi[m] * wt;
            }
        }
    }
}

template<int MC>
__device__ __forceinline__ void nc_moe_grouped8_col_down_q8_tile(
    const NcMoeGroup8Desc* __restrict__ dp,
    const uint8_t* __restrict__ W_col,
    const nc_block_q8_1* __restrict__ mid_base,
    float* __restrict__ tmp_down,
    int mb,
    int top_k,
    int dl,
    int nb_cols,
    size_t col_nb,
    size_t group_bytes,
    int row_lo,
    int row_hi,
    bool has_lo,
    bool has_hi,
    size_t byte_off,
    int lane
) {
    float tot_lo[MC];
    float tot_hi[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        tot_lo[m] = 0.0f;
        tot_hi[m] = 0.0f;
    }

    for (int bg = 0; bg < nb_cols; ++bg) {
        uint32_t um = 0u;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const nc_block_q8_1* yb = mid_base + (size_t)(mb + m) * (size_t)nb_cols + bg;
            const int8_t qv = __ldg(yb->qs + lane);
            um |= __ballot_sync(0xffffffffu, qv != 0);
        }
        if (um == 0u) {
            continue;
        }
        const uint8_t* grp = W_col + (size_t)bg * group_bytes;
        const float dw_lo = has_lo ? nc_e8m0_to_fp32_half(__ldg(grp + row_lo)) : 0.0f;
        const float dw_hi = has_hi ? nc_e8m0_to_fp32_half(__ldg(grp + row_hi)) : 0.0f;
        const uint8_t* cols_data = grp + (size_t)dl;
        int grp_lo[MC];
        int grp_hi[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            grp_lo[m] = 0;
            grp_hi[m] = 0;
        }
        while (um != 0u) {
            const int c = __ffs((int)um) - 1;
            um &= (um - 1u);
            const uint8_t packed = has_lo ? __ldg(cols_data + (size_t)c * col_nb + byte_off) : 0u;
            const int w2 = nc_mxfp4_packed4_to_i8x4((uint32_t)packed);
            const int w_lo = (int)(int8_t)(w2 & 0xff);
            const int w_hi = (int)(int8_t)((w2 >> 8) & 0xff);
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const nc_block_q8_1* yb = mid_base + (size_t)(mb + m) * (size_t)nb_cols + bg;
                const int qv = (int)__ldg(yb->qs + c);
                grp_lo[m] += w_lo * qv;
                grp_hi[m] += w_hi * qv;
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const nc_block_q8_1* yb = mid_base + (size_t)(mb + m) * (size_t)nb_cols + bg;
            const float dy = __ldg(&yb->ds.x);
            tot_lo[m] = fmaf(dw_lo * dy, (float)grp_lo[m], tot_lo[m]);
            tot_hi[m] = fmaf(dw_hi * dy, (float)grp_hi[m], tot_hi[m]);
        }
    }

    if (has_lo) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float wt = __ldg(&dp->weights[m]);
            const int tok = __ldg(&dp->tok_ids[m]);
            const int sl = __ldg(&dp->slot_ids[m]);
            float* dst = tmp_down + ((size_t)tok * (size_t)top_k + (size_t)sl) * (size_t)dl;
            dst[row_lo] = tot_lo[m] * wt;
            if (has_hi) {
                dst[row_hi] = tot_hi[m] * wt;
            }
        }
    }
}

template<int MC>
__device__ __forceinline__ void nc_moe_coexec_col_sparse_down_chunk(
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ mid_f32_base,
    const uint32_t* __restrict__ mid_mask_base,
    const float* __restrict__ weights,
    const int32_t* __restrict__ out_tok_ids,
    float* __restrict__ y_lat,
    float s_red[2][128],
    int m0,
    int dl,
    int fe,
    int nb_cols,
    size_t col_nb,
    size_t group_bytes,
    int t_n,
    int n_full_r32,
    int rem_r,
    int full_rows,
    int wid,
    int lane,
    int add_to_dst
) {
    const int local_rblk = lane >> 3;
    const int pair = (lane & 7) << 1;
    const int r_blk = t_n * 4 + local_rblk;
    const bool aligned2 = ((((uintptr_t)W_col) | (size_t)dl | col_nb) & 1u) == 0u;

    int row_lo0 = 0;
    int row_lo1 = 0;
    int row_hi0 = 0;
    int row_hi1 = 0;
    bool has_lo0 = false;
    bool has_lo1 = false;
    bool has_hi0 = false;
    bool has_hi1 = false;
    bool fast_full = false;
    size_t byte_off = 0u;

    if (r_blk < n_full_r32) {
        row_lo0 = r_blk * 32 + pair;
        row_lo1 = row_lo0 + 1;
        row_hi0 = row_lo0 + 16;
        row_hi1 = row_lo0 + 17;
        byte_off = (size_t)r_blk * 16u + (size_t)pair;
        has_lo0 = true;
        has_lo1 = true;
        has_hi0 = true;
        has_hi1 = true;
        fast_full = true;
    } else if (r_blk == n_full_r32 && rem_r > 0) {
        const int n_pairs = (rem_r + 1) >> 1;
        if (pair < n_pairs) {
            row_lo0 = full_rows + pair * 2;
            row_hi0 = row_lo0 + 1;
            byte_off = (size_t)n_full_r32 * 16u + (size_t)pair;
            has_lo0 = true;
            has_hi0 = (row_hi0 < dl);
        }
        if ((pair + 1) < n_pairs) {
            row_lo1 = full_rows + (pair + 1) * 2;
            row_hi1 = row_lo1 + 1;
            has_lo1 = true;
            has_hi1 = (row_hi1 < dl);
        }
    }

    float tot_lo0[MC];
    float tot_lo1[MC];
    float tot_hi0[MC];
    float tot_hi1[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        tot_lo0[m] = 0.0f;
        tot_lo1[m] = 0.0f;
        tot_hi0[m] = 0.0f;
        tot_hi1[m] = 0.0f;
    }

    const int bg_half = (nb_cols + 1) >> 1;
    const int bg0 = wid * bg_half;
    const int bg1 = min(nb_cols, bg0 + bg_half);

    for (int bg = bg0; bg < bg1; ++bg) {
        uint32_t um = 0u;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            um |= __ldg(mid_mask_base + (size_t)(m0 + m) * (size_t)nb_cols + bg);
        }
        if (um == 0u) {
            continue;
        }
        const int k_base = bg << 5;
        float my_x[MC];
        const bool lane_act = ((um >> lane) & 1u) != 0u;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            my_x[m] = lane_act ? __ldg(mid_f32_base + (size_t)(m0 + m) * (size_t)fe + k_base + lane) : 0.0f;
        }

        const uint8_t* grp = W_col + (size_t)bg * group_bytes;
        float dw_lo0 = 0.0f;
        float dw_lo1 = 0.0f;
        float dw_hi0 = 0.0f;
        float dw_hi1 = 0.0f;
        if (fast_full && aligned2) {
            const uint32_t slo = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(grp + row_lo0));
            const uint32_t shi = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(grp + row_hi0));
            dw_lo0 = nc_e8m0_to_fp32_half((uint8_t)(slo & 0xffu));
            dw_lo1 = nc_e8m0_to_fp32_half((uint8_t)(slo >> 8));
            dw_hi0 = nc_e8m0_to_fp32_half((uint8_t)(shi & 0xffu));
            dw_hi1 = nc_e8m0_to_fp32_half((uint8_t)(shi >> 8));
        } else {
            dw_lo0 = has_lo0 ? nc_e8m0_to_fp32_half(__ldg(grp + row_lo0)) : 0.0f;
            dw_lo1 = has_lo1 ? nc_e8m0_to_fp32_half(__ldg(grp + row_lo1)) : 0.0f;
            dw_hi0 = has_hi0 ? nc_e8m0_to_fp32_half(__ldg(grp + row_hi0)) : 0.0f;
            dw_hi1 = has_hi1 ? nc_e8m0_to_fp32_half(__ldg(grp + row_hi1)) : 0.0f;
        }
        const uint8_t* cols_data = grp + (size_t)dl;
        float grp_lo0[MC];
        float grp_lo1[MC];
        float grp_hi0[MC];
        float grp_hi1[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            grp_lo0[m] = 0.0f;
            grp_lo1[m] = 0.0f;
            grp_hi0[m] = 0.0f;
            grp_hi1[m] = 0.0f;
        }

        while (um != 0u) {
            const int c = __ffs((int)um) - 1;
            um &= (um - 1u);
            uint32_t p16 = 0u;
            if (fast_full && aligned2) {
                p16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(cols_data + (size_t)c * col_nb + byte_off));
            } else if (has_lo0) {
                const uint8_t* cp = cols_data + (size_t)c * col_nb + byte_off;
                p16 = (uint32_t)__ldg(cp);
                if (has_lo1) {
                    p16 |= ((uint32_t)__ldg(cp + 1) << 8);
                }
            }
            const int w4 = nc_mxfp4_packed4_to_i8x4(p16);
            const float w_lo0 = (float)(int8_t)(w4 & 0xff);
            const float w_hi0 = (float)(int8_t)((w4 >> 8) & 0xff);
            const float w_lo1 = (float)(int8_t)((w4 >> 16) & 0xff);
            const float w_hi1 = (float)(int8_t)((w4 >> 24) & 0xff);
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float xv = __shfl_sync(0xffffffffu, my_x[m], c);
                grp_lo0[m] = fmaf(w_lo0, xv, grp_lo0[m]);
                grp_hi0[m] = fmaf(w_hi0, xv, grp_hi0[m]);
                grp_lo1[m] = fmaf(w_lo1, xv, grp_lo1[m]);
                grp_hi1[m] = fmaf(w_hi1, xv, grp_hi1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            tot_lo0[m] = fmaf(dw_lo0, grp_lo0[m], tot_lo0[m]);
            tot_lo1[m] = fmaf(dw_lo1, grp_lo1[m], tot_lo1[m]);
            tot_hi0[m] = fmaf(dw_hi0, grp_hi0[m], tot_hi0[m]);
            tot_hi1[m] = fmaf(dw_hi1, grp_hi1[m], tot_hi1[m]);
        }
    }

    const int tile_row0 = t_n * 128;
    const int tid = (wid << 5) | lane;
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        if (has_lo0) s_red[wid][row_lo0 - tile_row0] = tot_lo0[m];
        if (has_lo1) s_red[wid][row_lo1 - tile_row0] = tot_lo1[m];
        if (has_hi0) s_red[wid][row_hi0 - tile_row0] = tot_hi0[m];
        if (has_hi1) s_red[wid][row_hi1 - tile_row0] = tot_hi1[m];
        __syncthreads();
        const float wt = (weights != nullptr) ? __ldg(weights + m0 + m) : 1.0f;
        const int out_row = (out_tok_ids != nullptr) ? __ldg(out_tok_ids + m0 + m) : (m0 + m);
        float* dst_row = y_lat + (size_t)out_row * (size_t)dl;
        const int r_a = tile_row0 + tid;
        const int r_b = tile_row0 + tid + 64;
        if (r_a < dl) {
            const float sum_a = s_red[0][tid] + s_red[1][tid];
            dst_row[r_a] = (add_to_dst != 0) ? fmaf(sum_a, wt, dst_row[r_a]) : (sum_a * wt);
        }
        if (r_b < dl) {
            const float sum_b = s_red[0][tid + 64] + s_red[1][tid + 64];
            dst_row[r_b] = (add_to_dst != 0) ? fmaf(sum_b, wt, dst_row[r_b]) : (sum_b * wt);
        }
        __syncthreads();
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 2) k_nc_moe_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M,
    int n_expert,
    int top_k,
    int bias_in_logit_space,
    int norm_topk_prob,
    float routed_scale,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    int steer_in_logit_space
) {
    __shared__ float s_probs[512];
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_picked[16];
    __shared__ int32_t s_best;

    const int t = (int)blockIdx.x;
    if (t >= M || n_expert <= 0 || n_expert > 512 || top_k <= 0 || top_k > 16 || top_k > n_expert) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* lt = logits + (size_t)t * (size_t)n_expert;
    const float ss = (steer_bias != nullptr && row_steer_scales != nullptr)
        ? __ldg(row_steer_scales + t)
        : 0.0f;

    const int e0 = tid;
    const int e1 = tid + 256;
    int valid0 = (e0 < n_expert) ? 1 : 0;
    int valid1 = (e1 < n_expert) ? 1 : 0;
    float sel0 = -INFINITY;
    float sel1 = -INFINITY;

    if (valid0) {
        const float l_raw = __ldg(lt + e0);
        const float sb = (ss != 0.0f) ? (ss * __ldg(steer_bias + e0)) : 0.0f;
        const float l = (ss != 0.0f && steer_in_logit_space != 0) ? (l_raw + sb) : l_raw;
        const float p = nc_sigmoid_f32(l);
        const float b = (bias != nullptr) ? __ldg(bias + e0) : 0.0f;
        s_probs[e0] = p;
        const float base_sel = (bias_in_logit_space != 0) ? (l + b) : (p + b);
        sel0 = (ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
    }
    if (valid1) {
        const float l_raw = __ldg(lt + e1);
        const float sb = (ss != 0.0f) ? (ss * __ldg(steer_bias + e1)) : 0.0f;
        const float l = (ss != 0.0f && steer_in_logit_space != 0) ? (l_raw + sb) : l_raw;
        const float p = nc_sigmoid_f32(l);
        const float b = (bias != nullptr) ? __ldg(bias + e1) : 0.0f;
        s_probs[e1] = p;
        const float base_sel = (bias_in_logit_space != 0) ? (l + b) : (p + b);
        sel1 = (ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float v = -INFINITY;
        int32_t idx = -1;
        if (valid0) {
            v = sel0;
            idx = e0;
        }
        if (valid1 && (idx < 0 || sel1 > v || (sel1 == v && e1 < idx))) {
            v = sel1;
            idx = e1;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int32_t oidx = __shfl_down_sync(0xffffffffu, idx, off);
            if (oidx >= 0 && (idx < 0 || ov > v || (ov == v && oidx < idx))) {
                v = ov;
                idx = oidx;
            }
        }
        if (lane == 0) {
            s_wval[wid] = v;
            s_widx[wid] = idx;
        }
        __syncthreads();

        if (wid == 0) {
            float bv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t bidx = (lane < 8) ? s_widx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
                if (oidx >= 0 && (bidx < 0 || ov > bv || (ov == bv && oidx < bidx))) {
                    bv = ov;
                    bidx = oidx;
                }
            }
            if (lane == 0) {
                const int32_t best = (bidx >= 0) ? bidx : 0;
                s_picked[k] = best;
                s_best = best;
            }
        }
        __syncthreads();

        const int32_t chosen = s_best;
        if (e0 == chosen) {
            valid0 = 0;
        }
        if (e1 == chosen) {
            valid1 = 0;
        }
        __syncthreads();
    }

    if (tid == 0) {
        double prob_sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            prob_sum += (double)s_probs[s_picked[k]];
        }
        const double denom = (norm_topk_prob != 0)
            ? fmax(prob_sum, 6.103515625e-5)
            : 1.0;
        const double inv_denom = (double)routed_scale / denom;
        int32_t* dst_ids = out_ids + (size_t)t * (size_t)top_k;
        float* dst_w = out_weights + (size_t)t * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = s_picked[k];
            dst_ids[k] = id;
            dst_w[k] = (float)((double)s_probs[id] * inv_denom);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_router_gemv_topk(
    const float* __restrict__ w_gate_inp,
    const float* __restrict__ x_routed,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M,
    int D,
    int n_expert,
    int top_k,
    int bias_in_logit_space,
    int norm_topk_prob,
    float routed_scale,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    int steer_in_logit_space
) {
    __shared__ float s_probs[512];
    __shared__ float s_sel[512];
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_picked[16];
    __shared__ int32_t s_best;

    const int t = (int)blockIdx.x;
    if (t >= M || D <= 0 || n_expert <= 0 || n_expert > 512 || top_k <= 0 || top_k > 16 || top_k > n_expert) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xt = x_routed + (size_t)t * (size_t)D;
    const bool vec4 = ((D & 3) == 0) && ((((uintptr_t)w_gate_inp | (uintptr_t)xt) & 15u) == 0u);
    const float ss = (steer_bias != nullptr && row_steer_scales != nullptr)
        ? __ldg(row_steer_scales + t)
        : 0.0f;

    for (int e = wid; e < n_expert; e += 8) {
        const float* wr = w_gate_inp + (size_t)e * (size_t)D;
        float acc = 0.0f;
        if (vec4) {
            for (int k = lane * 4; k < D; k += 128) {
                const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + k));
                const float4 xv = __ldg(reinterpret_cast<const float4*>(xt + k));
                acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
            }
        } else {
            for (int k = lane; k < D; k += 32) {
                acc = fmaf(__ldg(wr + k), __ldg(xt + k), acc);
            }
        }
        const float l_raw = nc_warp_reduce_sum(acc);
        if (lane == 0) {
            const float sb = (ss != 0.0f) ? (ss * __ldg(steer_bias + e)) : 0.0f;
            const float l = (ss != 0.0f && steer_in_logit_space != 0) ? (l_raw + sb) : l_raw;
            const float p = nc_sigmoid_f32(l);
            const float b = (bias != nullptr) ? __ldg(bias + e) : 0.0f;
            s_probs[e] = p;
            const float base_sel = (bias_in_logit_space != 0) ? (l + b) : (p + b);
            s_sel[e] = (ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
        }
    }
    __syncthreads();

    const int e0 = tid;
    const int e1 = tid + 256;
    int valid0 = (e0 < n_expert) ? 1 : 0;
    int valid1 = (e1 < n_expert) ? 1 : 0;
    const float sel0 = valid0 ? s_sel[e0] : -INFINITY;
    const float sel1 = valid1 ? s_sel[e1] : -INFINITY;

    for (int k = 0; k < top_k; ++k) {
        float v = -INFINITY;
        int32_t idx = -1;
        if (valid0) {
            v = sel0;
            idx = e0;
        }
        if (valid1 && (idx < 0 || sel1 > v || (sel1 == v && e1 < idx))) {
            v = sel1;
            idx = e1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int32_t oidx = __shfl_down_sync(0xffffffffu, idx, off);
            if (oidx >= 0 && (idx < 0 || ov > v || (ov == v && oidx < idx))) {
                v = ov;
                idx = oidx;
            }
        }
        if (lane == 0) {
            s_wval[wid] = v;
            s_widx[wid] = idx;
        }
        __syncthreads();

        if (wid == 0) {
            float bv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t bidx = (lane < 8) ? s_widx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
                if (oidx >= 0 && (bidx < 0 || ov > bv || (ov == bv && oidx < bidx))) {
                    bv = ov;
                    bidx = oidx;
                }
            }
            if (lane == 0) {
                const int32_t best = (bidx >= 0) ? bidx : 0;
                s_picked[k] = best;
                s_best = best;
            }
        }
        __syncthreads();

        const int32_t chosen = s_best;
        if (e0 == chosen) {
            valid0 = 0;
        }
        if (e1 == chosen) {
            valid1 = 0;
        }
        __syncthreads();
    }

    if (tid == 0) {
        double prob_sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            prob_sum += (double)s_probs[s_picked[k]];
        }
        const double denom = (norm_topk_prob != 0)
            ? fmax(prob_sum, 6.103515625e-5)
            : 1.0;
        const double inv_denom = (double)routed_scale / denom;
        int32_t* dst_ids = out_ids + (size_t)t * (size_t)top_k;
        float* dst_w = out_weights + (size_t)t * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = s_picked[k];
            dst_ids[k] = id;
            dst_w[k] = (float)((double)s_probs[id] * inv_denom);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_mxfp4_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || K <= 0 || (K & 31) != 0) {
        return;
    }
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8_1 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_mxfp4_raw_impl<1>(W, xm, ym, n, N, K); break;
            case 2: nc_gemv_mxfp4_raw_impl<2>(W, xm, ym, n, N, K); break;
            case 3: nc_gemv_mxfp4_raw_impl<3>(W, xm, ym, n, N, K); break;
            case 4: nc_gemv_mxfp4_raw_impl<4>(W, xm, ym, n, N, K); break;
            case 5: nc_gemv_mxfp4_raw_impl<5>(W, xm, ym, n, N, K); break;
            case 6: nc_gemv_mxfp4_raw_impl<6>(W, xm, ym, n, N, K); break;
            case 7: nc_gemv_mxfp4_raw_impl<7>(W, xm, ym, n, N, K); break;
            default: nc_gemv_mxfp4_raw_impl<8>(W, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_dequant_mxfp4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int tid = (int)threadIdx.x;
    const int local_blk = tid >> 2;
    const int l = tid & 3;
    const int nb32 = K >> 5;
    const int blk_idx = (int)blockIdx.x * 64 + local_blk;
    if (blk_idx >= N * nb32 || nb32 <= 0) {
        return;
    }
    const uint8_t* blk = W + (size_t)blk_idx * 17u;
    const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
    const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
    int w_lo, w_hi;
    nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
    __half* out = dst + (size_t)blk_idx * 32u;
    nc_store_dequant4_f16_i8x4(out + l * 4, w_lo, dw);
    nc_store_dequant4_f16_i8x4(out + 16 + l * 4, w_hi, dw);
}

__global__ void __launch_bounds__(256, 4) k_nc_dequant_mxfp4_r4_f16(
    const uint8_t* __restrict__ W_r4,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int nb = K >> 5;
    if (N <= 0 || nb <= 0 || (K & 31) != 0) {
        return;
    }
    const int n_groups = (N + 3) >> 2;
    const int tid = (int)threadIdx.x;
    const int local_blk = tid >> 4;
    const int lane16 = tid & 15;
    const int sub_r = lane16 >> 2;
    const int w = lane16 & 3;
    const int blk_idx = (int)blockIdx.x * 16 + local_blk;
    if (blk_idx >= n_groups * nb) {
        return;
    }
    const int rg = blk_idx / nb;
    const int b = blk_idx - rg * nb;
    const int row = rg * 4 + sub_r;
    if (row >= N) {
        return;
    }
    const uint8_t* blk = W_r4 + (size_t)blk_idx * 68u;
    const uint32_t q4 = (((uintptr_t)W_r4 & 3u) == 0u)
        ? __ldg(reinterpret_cast<const uint32_t*>(blk + sub_r * 16 + w * 4))
        : nc_load_u32_unaligned_ldg(blk + sub_r * 16 + w * 4);
    const float dw = nc_e8m0_to_fp32_half(__ldg(blk + 64 + sub_r));
    int w_lo, w_hi;
    nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
    __half* out = dst + (size_t)row * (size_t)K + (size_t)b * 32u;
    nc_store_dequant4_f16_i8x4(out + w * 4, w_lo, dw);
    nc_store_dequant4_f16_i8x4(out + 16 + w * 4, w_hi, dw);
}

__global__ void __launch_bounds__(128, 4) k_nc_dequant_mxfp4_col_f16(
    const uint8_t* __restrict__ W_col,
    __half* __restrict__ dst,
    int N,
    int K
) {
    __shared__ int8_t s_q[32][33];
    __shared__ float s_scale[32];

    const int nb_cols = K >> 5;
    const int bg = (int)blockIdx.y;
    const int r_blk = (int)blockIdx.x;
    if (N <= 0 || nb_cols <= 0 || (K & 31) != 0 || bg >= nb_cols) {
        return;
    }
    const int n_full_r32 = N >> 5;
    const int rem_r = N & 31;
    const int n_r_tiles = n_full_r32 + ((rem_r > 0) ? 1 : 0);
    if (r_blk >= n_r_tiles) {
        return;
    }

    const int col_nb = n_full_r32 * 16 + ((rem_r + 1) >> 1);
    const size_t group_bytes = (size_t)N + 32u * (size_t)col_nb;
    const uint8_t* g = W_col + (size_t)bg * group_bytes;
    const uint8_t* scales = g;
    const uint8_t* cols_data = g + (size_t)N;

    const int tid = (int)threadIdx.x;
    const int c = tid >> 2;
    const int w = tid & 3;
    const int r_base = r_blk * 32;

    if (r_blk < n_full_r32) {
        if (tid < 32) {
            s_scale[tid] = nc_e8m0_to_fp32_half(__ldg(scales + r_base + tid));
        }
        const uint8_t* cp = cols_data + (size_t)c * (size_t)col_nb + (size_t)r_blk * 16u + w * 4;
        const uint32_t q4 = nc_load_u32_unaligned_ldg(cp);
        int w_lo_i, w_hi_i;
        nc_mxfp4_word_to_i8x2_split(q4, w_lo_i, w_hi_i);
        const uint32_t w_lo = (uint32_t)w_lo_i;
        const uint32_t w_hi = (uint32_t)w_hi_i;
        const int r0 = w * 4;
        s_q[r0 + 0][c] = (int8_t)(w_lo & 0xffu);
        s_q[r0 + 1][c] = (int8_t)((w_lo >> 8) & 0xffu);
        s_q[r0 + 2][c] = (int8_t)((w_lo >> 16) & 0xffu);
        s_q[r0 + 3][c] = (int8_t)((w_lo >> 24) & 0xffu);
        s_q[16 + r0 + 0][c] = (int8_t)(w_hi & 0xffu);
        s_q[16 + r0 + 1][c] = (int8_t)((w_hi >> 8) & 0xffu);
        s_q[16 + r0 + 2][c] = (int8_t)((w_hi >> 16) & 0xffu);
        s_q[16 + r0 + 3][c] = (int8_t)((w_hi >> 24) & 0xffu);
    } else {
        if (tid < rem_r) {
            s_scale[tid] = nc_e8m0_to_fp32_half(__ldg(scales + r_base + tid));
        }
        const int n_pairs = (rem_r + 1) >> 1;
        const uint8_t* cp = cols_data + (size_t)c * (size_t)col_nb + (size_t)n_full_r32 * 16u;
        #pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const int pair = w * 4 + j;
            if (pair < n_pairs) {
                const uint32_t bval = (uint32_t)__ldg(cp + pair);
                const uint32_t w2 = (uint32_t)nc_mxfp4_packed4_to_i8x4(bval);
                s_q[pair * 2][c] = (int8_t)(w2 & 0xffu);
                if (pair * 2 + 1 < rem_r) {
                    s_q[pair * 2 + 1][c] = (int8_t)((w2 >> 8) & 0xffu);
                }
            }
        }
    }
    __syncthreads();

    const int r_loc = tid >> 2;
    const int seg = tid & 3;
    const int row = r_base + r_loc;
    if (row >= N) {
        return;
    }
    const float dw = s_scale[r_loc];
    const int8_t* qr = &s_q[r_loc][seg * 8];
    __align__(8) __half2 p0[2];
    p0[0] = __floats2half2_rn(dw * (float)qr[0], dw * (float)qr[1]);
    p0[1] = __floats2half2_rn(dw * (float)qr[2], dw * (float)qr[3]);
    __align__(8) __half2 p1[2];
    p1[0] = __floats2half2_rn(dw * (float)qr[4], dw * (float)qr[5]);
    p1[1] = __floats2half2_rn(dw * (float)qr[6], dw * (float)qr[7]);
    __half* out = dst + (size_t)row * (size_t)K + (size_t)bg * 32u + (size_t)seg * 8u;
    *reinterpret_cast<uint2*>(out) = *reinterpret_cast<const uint2*>(p0);
    *reinterpret_cast<uint2*>(out + 4) = *reinterpret_cast<const uint2*>(p1);
}

__global__ void k_nc_repack_mxfp4_soa16(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    if (tile >= (N >> 4) || (K & 255) != 0) {
        return;
    }
    const int nb = K >> 8;
    const int row_bytes = nb * 136;
    const size_t tile_bytes = (size_t)16 * (size_t)row_bytes;
    const uint8_t* src_tile = src + (size_t)tile * tile_bytes;
    uint8_t* dst_tile = dst + (size_t)tile * tile_bytes;

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int b_off = ib * 17;

    for (int b = wid; b < nb; b += 8) {
        uint8_t* bp = dst_tile + (size_t)b * 2176u;
        const uint8_t* r0 = src_tile + (size_t)(g * 4 + 0) * (size_t)row_bytes + (size_t)b * 136u + b_off;
        const uint8_t* r1 = src_tile + (size_t)(g * 4 + 1) * (size_t)row_bytes + (size_t)b * 136u + b_off;
        const uint8_t* r2 = src_tile + (size_t)(g * 4 + 2) * (size_t)row_bytes + (size_t)b * 136u + b_off;
        const uint8_t* r3 = src_tile + (size_t)(g * 4 + 3) * (size_t)row_bytes + (size_t)b * 136u + b_off;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = 1 + c * 4 + l;
                qw[l] = (uint32_t)__ldg(r0 + o)
                    | ((uint32_t)__ldg(r1 + o) << 8)
                    | ((uint32_t)__ldg(r2 + o) << 16)
                    | ((uint32_t)__ldg(r3 + o) << 24);
            }
            reinterpret_cast<uint4*>(bp + (size_t)c * 512u)[lane] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        const uint32_t e4 = (uint32_t)__ldg(r0)
            | ((uint32_t)__ldg(r1) << 8)
            | ((uint32_t)__ldg(r2) << 16)
            | ((uint32_t)__ldg(r3) << 24);
        reinterpret_cast<uint32_t*>(bp + 2048)[lane] = e4;
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_dequant_mxfp4_soa16_f16(
    const uint8_t* __restrict__ W_soa,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = (int)blockIdx.x * 8 + wid;
    if (tile_blk >= (N >> 4) * nb || nb <= 0) {
        return;
    }

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W_soa + ((size_t)tile * (size_t)nb + (size_t)b) * 2176u;
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256u + (size_t)ib * 32u;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float dw = nc_e8m0_to_fp32_half((uint8_t)((e4 >> (r * 8)) & 0xffu));
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        const uint32_t w0 = nc_soa16_extract_row_u32(q0, r);
        const uint32_t w1 = nc_soa16_extract_row_u32(q1, r);
        const uint32_t w2 = nc_soa16_extract_row_u32(q2, r);
        const uint32_t w3 = nc_soa16_extract_row_u32(q3, r);
        int d0_lo, d0_hi, d1_lo, d1_hi, d2_lo, d2_hi, d3_lo, d3_hi;
        nc_mxfp4_word_to_i8x2_split(w0, d0_lo, d0_hi);
        nc_mxfp4_word_to_i8x2_split(w1, d1_lo, d1_hi);
        nc_mxfp4_word_to_i8x2_split(w2, d2_lo, d2_hi);
        nc_mxfp4_word_to_i8x2_split(w3, d3_lo, d3_hi);
        nc_store_dequant4_f16_i8x4(out + 0, d0_lo, dw);
        nc_store_dequant4_f16_i8x4(out + 16, d0_hi, dw);
        nc_store_dequant4_f16_i8x4(out + 4, d1_lo, dw);
        nc_store_dequant4_f16_i8x4(out + 20, d1_hi, dw);
        nc_store_dequant4_f16_i8x4(out + 8, d2_lo, dw);
        nc_store_dequant4_f16_i8x4(out + 24, d2_hi, dw);
        nc_store_dequant4_f16_i8x4(out + 12, d3_lo, dw);
        nc_store_dequant4_f16_i8x4(out + 28, d3_hi, dw);
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_up_relu2_q8(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[32];
    const int n_hits = __ldg(&desc->n_hits);
    const int h = (int)blockIdx.y;
    const int blk32 = (int)blockIdx.x;
    const int n_q8 = fe >> 5;
    if (h >= n_hits || blk32 >= n_q8 || (K & 31) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(__ldg(&desc->up_ptrs[h]));
    const nc_block_q8_1* x_row = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;
    const int row0 = blk32 * 32 + wid * 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint8_t* r0 = w_base + (size_t)row0 * row_bytes;
    const uint8_t* r1 = r0 + row_bytes;
    const uint8_t* r2 = r1 + row_bytes;
    const uint8_t* r3 = r2 + row_bytes;

    for (int b = sub_b; b < nb32; b += 8) {
        const nc_block_q8_1* yb = x_row + b;
        const float dy = __ldg(&yb->ds.x);
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        const int q_lo = __ldg(qp + l);
        const int q_hi = __ldg(qp + 4 + l);
        const int q_p0 = (int)__byte_perm((uint32_t)q_lo, (uint32_t)q_hi, 0x5140u);
        const int q_p1 = (int)__byte_perm((uint32_t)q_lo, (uint32_t)q_hi, 0x7362u);
        const size_t bo = (size_t)b * 17u;

        {
            const uint8_t* blk = r0 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_p0, q_p1, 0);
            a0 = fmaf(dw * dy, (float)dp, a0);
        }
        {
            const uint8_t* blk = r1 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_p0, q_p1, 0);
            a1 = fmaf(dw * dy, (float)dp, a1);
        }
        {
            const uint8_t* blk = r2 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_p0, q_p1, 0);
            a2 = fmaf(dw * dy, (float)dp, a2);
        }
        {
            const uint8_t* blk = r3 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_p0, q_p1, 0);
            a3 = fmaf(dw * dy, (float)dp, a3);
        }
    }

    const float v0 = nc_warp_reduce_sum(a0);
    const float v1 = nc_warp_reduce_sum(a1);
    const float v2 = nc_warp_reduce_sum(a2);
    const float v3 = nc_warp_reduce_sum(a3);
    if (lane == 0) {
        s_mid[wid * 4 + 0] = nc_relu2_tanh16(v0, clamp);
        s_mid[wid * 4 + 1] = nc_relu2_tanh16(v1, clamp);
        s_mid[wid * 4 + 2] = nc_relu2_tanh16(v2, clamp);
        s_mid[wid * 4 + 3] = nc_relu2_tanh16(v3, clamp);
    }
    __syncthreads();

    if (wid == 0) {
        const float v = s_mid[lane];
        const float amax = nc_warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = nc_warp_reduce_sum((float)q);
        nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
            + (size_t)h * (size_t)n_q8 + blk32;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = make_float2(dq, dq * sum_q);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_down_p4(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int dl,
    int fe
) {
    const int n_hits = __ldg(&desc->n_hits);
    const int h = (int)blockIdx.y;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n0 = ((int)blockIdx.x * 8 + wid) * 2;
    if (h >= n_hits || n0 >= dl || (fe & 31) != 0) {
        return;
    }
    const bool has1 = (n0 + 1) < dl;
    const int nb32 = fe >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(__ldg(&desc->down_ptrs[h])) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = __ldg(&desc->weights[h]);
    const nc_block_q8_1* y_row = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1) + (size_t)h * (size_t)nb32;

    const int sub_b = lane >> 2;
    const int l = lane & 3;
    float a0 = 0.0f;
    float a1 = 0.0f;

    for (int b = sub_b; b < nb32; b += 8) {
        const nc_block_q8_1* yb = y_row + b;
        const float dy = __ldg(&yb->ds.x);
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        const int q_lo = __ldg(qp + l);
        const int q_hi = __ldg(qp + 4 + l);
        const int q_p0 = (int)__byte_perm((uint32_t)q_lo, (uint32_t)q_hi, 0x5140u);
        const int q_p1 = (int)__byte_perm((uint32_t)q_lo, (uint32_t)q_hi, 0x7362u);
        const size_t bo = (size_t)b * 17u;

        const uint8_t* b0 = wd0 + bo;
        const float dw0 = nc_e8m0_to_fp32_half(__ldg(b0));
        const int dp0 = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(b0 + 1 + l * 4), q_p0, q_p1, 0);
        a0 = fmaf(dw0 * dy, (float)dp0, a0);

        if (has1) {
            const uint8_t* b1 = wd1 + bo;
            const float dw1 = nc_e8m0_to_fp32_half(__ldg(b1));
            const int dp1 = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(b1 + 1 + l * 4), q_p0, q_p1, 0);
            a1 = fmaf(dw1 * dy, (float)dp1, a1);
        }
    }

    const float t0 = nc_warp_reduce_sum(a0) * wt;
    const float t1 = nc_warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        tmp_down[(size_t)h * (size_t)dl + n0] = t0;
        if (has1) {
            tmp_down[(size_t)h * (size_t)dl + n0 + 1] = t1;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped_mxfp4_up_relu2_q8(
    const NcMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][32];
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const int n_q8 = fe >> 5;
    const int total_tiles = n_descs * n_q8;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_q8;
        const int blk32 = tile - di * n_q8;
        const NcMoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr));

        for (int sub_r = 0; sub_r < 4; ++sub_r) {
            const int r_loc = wid * 4 + sub_r;
            const int n = blk32 * 32 + r_loc;
            const uint8_t* w_row = w_base + (size_t)n * row_bytes;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = sub_b; b < nb32; b += 8) {
                const uint8_t* blk = w_row + (size_t)b * 17u;
                const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
                const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
                int w_lo, w_hi;
                nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b;
                        const float dy = __ldg(&yb->ds.x);
                        const int* qp = reinterpret_cast<const int*>(yb->qs);
                        const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                        acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const float v = nc_warp_reduce_sum(acc[m]);
                    if (lane == 0) {
                        s_mid[m][r_loc] = nc_relu2_tanh16(v, clamp);
                    }
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            const float v = s_mid[wid][lane];
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                + (size_t)(mid_base + wid) * (size_t)n_q8 + blk32;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sum_q);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped_mxfp4_down_scatter_add(
    const NcMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_lat,
    int n_descs,
    int dl,
    int fe
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = fe >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const int n_tiles_n = (dl + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + wid;
        if (n >= dl) {
            continue;
        }
        const NcMoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = sub_b; b < nb32; b += 8) {
            const uint8_t* blk = wd + (size_t)b * 17u;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
            int w_lo, w_hi;
            nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const nc_block_q8_1* yb = mid_base + (size_t)(mid_base_i + m) * (size_t)nb32 + b;
                    const float dy = __ldg(&yb->ds.x);
                    const int* qp = reinterpret_cast<const int*>(yb->qs);
                    const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                    acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = nc_warp_reduce_sum(acc[m]) * __ldg(&dp->weights[m]);
                if (lane == 0) {
                    atomicAdd(&dst_lat[(size_t)__ldg(&dp->tok_ids[m]) * (size_t)dl + n], v);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_soa16_up_relu2_q8(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[128];
    const int n_hits = __ldg(&desc->n_hits);
    if (n_hits <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_h = fe >> 7;
    const int n_q8_h = fe >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const nc_block_q8_1* x_row = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk128 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&desc->up_ptrs[h]))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const nc_block_q8_1* yb = x_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            nc_mxfp4_soa16_dp32_4rows(
                w_tile + (size_t)b * 2176u,
                lane,
                __ldg(qp + 0),
                __ldg(qp + 1),
                __ldg(qp + 2),
                __ldg(qp + 3),
                dy,
                a0,
                a1,
                a2,
                a3
            );
        }

        const float v0 = nc_warp_reduce_sum8(a0);
        const float v1 = nc_warp_reduce_sum8(a1);
        const float v2 = nc_warp_reduce_sum8(a2);
        const float v3 = nc_warp_reduce_sum8(a3);
        if (ib == 0) {
            const int base = wid * 16 + g * 4;
            s_mid[base + 0] = nc_relu2_tanh16(v0, clamp);
            s_mid[base + 1] = nc_relu2_tanh16(v1, clamp);
            s_mid[base + 2] = nc_relu2_tanh16(v2, clamp);
            s_mid[base + 3] = nc_relu2_tanh16(v3, clamp);
        }
        __syncthreads();

        if (wid < 4) {
            const float v = s_mid[wid * 32 + lane];
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                + (size_t)h * (size_t)n_q8_h + blk128 * 4 + wid;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sum_q);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_soa16_down_p4(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int dl,
    int fe
) {
    const int n_hits = __ldg(&desc->n_hits);
    if (n_hits <= 0 || (fe & 255) != 0 || (dl & 15) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = fe >> 8;
    const int nb32 = fe >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + wid * 16;
        if (row_base >= dl) {
            continue;
        }
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&desc->down_ptrs[h]))
            + (size_t)(t_n * 8 + wid) * tile_bytes;
        const float wt = __ldg(&desc->weights[h]);
        const nc_block_q8_1* y_row = mid_base + (size_t)h * (size_t)nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const nc_block_q8_1* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            nc_mxfp4_soa16_dp32_4rows(
                w_tile + (size_t)b * 2176u,
                lane,
                __ldg(qp + 0),
                __ldg(qp + 1),
                __ldg(qp + 2),
                __ldg(qp + 3),
                dy,
                a0,
                a1,
                a2,
                a3
            );
        }

        const float v0 = nc_warp_reduce_sum8(a0) * wt;
        const float v1 = nc_warp_reduce_sum8(a1) * wt;
        const float v2 = nc_warp_reduce_sum8(a2) * wt;
        const float v3 = nc_warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * (size_t)dl + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped_mxfp4_soa16_up_relu2_q8(
    const NcMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][128];
    if (n_descs <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_d = fe >> 7;
    const int n_q8_d = fe >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk128 = tile - di * n_tiles_d;
        const NcMoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176u;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            nc_mxfp4_soa16_grouped_row(0, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, acc0);
            nc_mxfp4_soa16_grouped_row(1, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, acc1);
            nc_mxfp4_soa16_grouped_row(2, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, acc2);
            nc_mxfp4_soa16_grouped_row(3, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = nc_warp_reduce_sum8(acc0[m]);
                const float v1 = nc_warp_reduce_sum8(acc1[m]);
                const float v2 = nc_warp_reduce_sum8(acc2[m]);
                const float v3 = nc_warp_reduce_sum8(acc3[m]);
                if (ib == 0) {
                    const int base = wid * 16 + g * 4;
                    s_mid[m][base + 0] = nc_relu2_tanh16(v0, clamp);
                    s_mid[m][base + 1] = nc_relu2_tanh16(v1, clamp);
                    s_mid[m][base + 2] = nc_relu2_tanh16(v2, clamp);
                    s_mid[m][base + 3] = nc_relu2_tanh16(v3, clamp);
                }
            }
        }
        __syncthreads();

        const int m_q = wid >> 1;
        const int half_q = wid & 1;
        if (m_q < m_cnt) {
            #pragma unroll
            for (int sub_q = 0; sub_q < 2; ++sub_q) {
                const int q_idx = half_q * 2 + sub_q;
                const float v = s_mid[m_q][q_idx * 32 + lane];
                const float amax = nc_warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                q = max(-127, min(127, q));
                const float sum_q = nc_warp_reduce_sum((float)q);
                nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                    + (size_t)(mid_base + m_q) * (size_t)n_q8_d + blk128 * 4 + q_idx;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) {
                    dst->ds = make_float2(dq, dq * sum_q);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped_mxfp4_soa16_down_scatter_add(
    const NcMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_lat,
    int n_descs,
    int dl,
    int fe
) {
    if (n_descs <= 0 || (fe & 255) != 0 || (dl & 15) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = fe >> 8;
    const int nb32 = fe >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + wid * 16;
        if (row_base >= dl) {
            continue;
        }
        const NcMoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mb = __ldg(&dp->mid_base);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr))
            + (size_t)(t_n * 8 + wid) * tile_bytes;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176u;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            nc_mxfp4_soa16_grouped_row(0, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc0);
            nc_mxfp4_soa16_grouped_row(1, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc1);
            nc_mxfp4_soa16_grouped_row(2, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc2);
            nc_mxfp4_soa16_grouped_row(3, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = __ldg(&dp->weights[m]);
                const float v0 = nc_warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = nc_warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = nc_warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = nc_warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_lat + (size_t)__ldg(&dp->tok_ids[m]) * (size_t)dl + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void k_nc_moe_reduce_routed_norm_f32(
    const float* __restrict__ tmp_down,
    const float* __restrict__ cpu_miss_lat,
    const float* __restrict__ ffn_routed_norm,
    float* __restrict__ y_lat_out,
    int n_hits,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    if (dl <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cpu_miss_lat != nullptr) ? __ldg(cpu_miss_lat + d) : 0.0f;
        for (int h = 0; h < n_hits; ++h) {
            acc += __ldg(tmp_down + (size_t)h * (size_t)dl + d);
        }
        y_lat_out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        const float wi = (ffn_routed_norm != nullptr) ? __ldg(ffn_routed_norm + d) : 1.0f;
        y_lat_out[d] = y_lat_out[d] * inv * wi;
    }
}

__global__ void k_nc_moe_reduce_routed_norm_from_desc_f32(
    const float* __restrict__ tmp_down,
    const NcMoeTopKDesc* __restrict__ desc,
    const float* __restrict__ cpu_miss_lat,
    const float* __restrict__ ffn_routed_norm,
    float* __restrict__ y_lat_out,
    uint8_t* __restrict__ y_lat_q8_1,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    if (dl <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int n_hits = (desc != nullptr) ? __ldg(&desc->n_hits) : 0;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cpu_miss_lat != nullptr) ? __ldg(cpu_miss_lat + d) : 0.0f;
        for (int h = 0; h < n_hits; ++h) {
            acc += __ldg(tmp_down + (size_t)h * (size_t)dl + d);
        }
        y_lat_out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if (y_lat_q8_1 == nullptr || (dl & 31) != 0) {
        for (int d = tid; d < dl; d += (int)blockDim.x) {
            const float wi = (ffn_routed_norm != nullptr) ? __ldg(ffn_routed_norm + d) : 1.0f;
            y_lat_out[d] = y_lat_out[d] * inv * wi;
        }
        return;
    }

    const int nb32 = dl >> 5;
    nc_block_q8_1* qr = reinterpret_cast<nc_block_q8_1*>(y_lat_q8_1);
    for (int blk = wid; blk < nb32; blk += n_warps) {
        const int d = blk * 32 + lane;
        const float wi = (ffn_routed_norm != nullptr) ? __ldg(ffn_routed_norm + d) : 1.0f;
        const float v = y_lat_out[d] * inv * wi;
        y_lat_out[d] = v;
        const float amax = nc_warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = nc_warp_reduce_sum((float)q);
        nc_block_q8_1* dst = qr + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = make_float2(dq, dq * sum_q);
        }
    }
}

__global__ void k_nc_add_from_mapped_f32(
    float* __restrict__ dst,
    const volatile float* __restrict__ mapped_src,
    int n
) {
    const int idx = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 4;
    if (idx + 3 < n && ((((uintptr_t)dst | (uintptr_t)mapped_src) & 15u) == 0u)) {
        const float4 sv = nc_ld_volatile_f32x4(mapped_src + idx);
        float4* d4 = reinterpret_cast<float4*>(dst + idx);
        float4 dv = *d4;
        dv.x += sv.x;
        dv.y += sv.y;
        dv.z += sv.z;
        dv.w += sv.w;
        *d4 = dv;
    } else {
        for (int i = idx; i < n && i < idx + 4; ++i) {
            dst[i] += nc_ld_volatile_f32(mapped_src + i);
        }
    }
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_up_relu2_q8_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[8][32]
) {
    if (n_descs <= 0 || (K & 31) != 0 || (fe & 31) != 0) {
        return;
    }
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const int n_q8 = fe >> 5;
    const int total_tiles = n_descs * n_q8;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_q8;
        const int blk32 = tile - di * n_q8;
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int t4 = __ldg(&dp->tok_ids[4]);
        const int t5 = __ldg(&dp->tok_ids[5]);
        const int t6 = __ldg(&dp->tok_ids[6]);
        const int t7 = __ldg(&dp->tok_ids[7]);
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr));

        for (int sub_r = 0; sub_r < 4; ++sub_r) {
            const int r_loc = wid * 4 + sub_r;
            const int n = blk32 * 32 + r_loc;
            const uint8_t* w_row = w_base + (size_t)n * row_bytes;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = sub_b; b < nb32; b += 8) {
                const uint8_t* blk = w_row + (size_t)b * 17u;
                const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
                const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
                int w_lo, w_hi;
                nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : (m == 3) ? t3
                            : (m == 4) ? t4 : (m == 5) ? t5 : (m == 6) ? t6 : t7;
                        const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b;
                        const float dy = __ldg(&yb->ds.x);
                        const int* qp = reinterpret_cast<const int*>(yb->qs);
                        const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                        acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cnt) {
                    const float v = nc_warp_reduce_sum(acc[m]);
                    if (lane == 0) {
                        s_mid[m][r_loc] = nc_relu2_tanh16(v, clamp);
                    }
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            const float v = s_mid[wid][lane];
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                + (size_t)(mid_base + wid) * (size_t)n_q8 + blk32;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sum_q);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_up_relu2_q8(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][32];
    nc_moe_grouped8_mxfp4_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_up_relu2_q8_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][32];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_down_det_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    if (n_descs <= 0 || (fe & 31) != 0) {
        return;
    }
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = fe >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const int n_tiles_n = (dl + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + wid;
        if (n >= dl) {
            continue;
        }
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = sub_b; b < nb32; b += 8) {
            const uint8_t* blk = wd + (size_t)b * 17u;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
            int w_lo, w_hi;
            nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cnt) {
                    const nc_block_q8_1* yb = mid_base + (size_t)(mid_base_i + m) * (size_t)nb32 + b;
                    const float dy = __ldg(&yb->ds.x);
                    const int* qp = reinterpret_cast<const int*>(yb->qs);
                    const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                    acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                const float v = nc_warp_reduce_sum(acc[m]) * __ldg(&dp->weights[m]);
                if (lane == 0) {
                    const int tok = __ldg(&dp->tok_ids[m]);
                    const int sl = __ldg(&dp->slot_ids[m]);
                    tmp_down[((size_t)tok * (size_t)top_k + (size_t)sl) * (size_t)dl + n] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_down_det(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    nc_moe_grouped8_mxfp4_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_down_det_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const int32_t* __restrict__ d_n_descs,
    int top_k,
    int dl,
    int fe
) {
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[8][128]
) {
    if (n_descs <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_d = fe >> 7;
    const int n_q8_d = fe >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk128 = tile - di * n_tiles_d;
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int t4 = __ldg(&dp->tok_ids[4]);
        const int t5 = __ldg(&dp->tok_ids[5]);
        const int t6 = __ldg(&dp->tok_ids[6]);
        const int t7 = __ldg(&dp->tok_ids[7]);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176u;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            nc_mxfp4_soa16_grouped8_row(0, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc0);
            nc_mxfp4_soa16_grouped8_row(1, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc1);
            nc_mxfp4_soa16_grouped8_row(2, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc2);
            nc_mxfp4_soa16_grouped8_row(3, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc3);
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                const float v0 = nc_warp_reduce_sum8(acc0[m]);
                const float v1 = nc_warp_reduce_sum8(acc1[m]);
                const float v2 = nc_warp_reduce_sum8(acc2[m]);
                const float v3 = nc_warp_reduce_sum8(acc3[m]);
                if (ib == 0) {
                    const int base = wid * 16 + g * 4;
                    s_mid[m][base + 0] = nc_relu2_tanh16(v0, clamp);
                    s_mid[m][base + 1] = nc_relu2_tanh16(v1, clamp);
                    s_mid[m][base + 2] = nc_relu2_tanh16(v2, clamp);
                    s_mid[m][base + 3] = nc_relu2_tanh16(v3, clamp);
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            #pragma unroll
            for (int sub_q = 0; sub_q < 4; ++sub_q) {
                const float v = s_mid[wid][sub_q * 32 + lane];
                const float amax = nc_warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                q = max(-127, min(127, q));
                const float sum_q = nc_warp_reduce_sum((float)q);
                nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                    + (size_t)(mid_base + wid) * (size_t)n_q8_d + blk128 * 4 + sub_q;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) {
                    dst->ds = make_float2(dq, dq * sum_q);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_up_relu2_q8(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][128];
    nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][128];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_soa16_down_det_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    if (n_descs <= 0 || (fe & 255) != 0 || (dl & 15) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = fe >> 8;
    const int nb32 = fe >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + wid * 16;
        if (row_base >= dl) {
            continue;
        }
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mb = __ldg(&dp->mid_base);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr))
            + (size_t)(t_n * 8 + wid) * tile_bytes;

        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176u;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            nc_mxfp4_soa16_grouped8_row(0, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, mb + 4, mb + 5, mb + 6, mb + 7, acc0);
            nc_mxfp4_soa16_grouped8_row(1, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, mb + 4, mb + 5, mb + 6, mb + 7, acc1);
            nc_mxfp4_soa16_grouped8_row(2, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, mb + 4, mb + 5, mb + 6, mb + 7, acc2);
            nc_mxfp4_soa16_grouped8_row(3, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, mb + 4, mb + 5, mb + 6, mb + 7, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                const float wt = __ldg(&dp->weights[m]);
                const float v0 = nc_warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = nc_warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = nc_warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = nc_warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    const int tok = __ldg(&dp->tok_ids[m]);
                    const int sl = __ldg(&dp->slot_ids[m]);
                    float* dst = tmp_down + ((size_t)tok * (size_t)top_k + (size_t)sl) * (size_t)dl + r0;
                    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_down_det(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    nc_moe_grouped8_mxfp4_soa16_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_down_det_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const int32_t* __restrict__ d_n_descs,
    int top_k,
    int dl,
    int fe
) {
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_soa16_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__global__ void k_nc_moe_reduce_routed_norm_batched_f32(
    const float* __restrict__ tmp_down,
    const uint32_t* __restrict__ hit_masks,
    const float* __restrict__ cpu_miss_lat,
    const float* __restrict__ ffn_routed_norm,
    float* __restrict__ y_lat_out,
    int M,
    int top_k,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int t = (int)blockIdx.x;
    if (t >= M || dl <= 0 || top_k < 0 || top_k > 32) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const uint32_t mask = (hit_masks != nullptr)
        ? __ldg(hit_masks + t)
        : ((top_k == 32) ? 0xffffffffu : ((1u << top_k) - 1u));
    const float* td_t = tmp_down + (size_t)t * (size_t)top_k * (size_t)dl;
    const float* cm_t = (cpu_miss_lat != nullptr) ? (cpu_miss_lat + (size_t)t * (size_t)dl) : nullptr;
    float* out_t = y_lat_out + (size_t)t * (size_t)dl;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cm_t != nullptr) ? __ldg(cm_t + d) : 0.0f;
        if (mask != 0u && tmp_down != nullptr) {
            for (int s = 0; s < top_k; ++s) {
                if ((mask >> s) & 1u) {
                    acc += __ldg(td_t + (size_t)s * (size_t)dl + d);
                }
            }
        }
        out_t[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        const float wi = (ffn_routed_norm != nullptr) ? __ldg(ffn_routed_norm + d) : 1.0f;
        out_t[d] = out_t[d] * inv * wi;
    }
}

__global__ void k_nc_moe_reduce_routed_norm_from_mapped_f32(
    const volatile float* tmp_down,
    const volatile uint32_t* hit_masks,
    const volatile float* mapped_cpu_miss_lat,
    const volatile float* ffn_routed_norm,
    float* y_lat_out,
    int M,
    int top_k,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int t = (int)blockIdx.x;
    if (t >= M || dl <= 0 || top_k < 0 || top_k > 32) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const uint32_t mask = (hit_masks != nullptr)
        ? nc_ld_volatile_u32(hit_masks + t)
        : ((top_k == 32) ? 0xffffffffu : ((1u << top_k) - 1u));
    const volatile float* td_t = tmp_down + (size_t)t * (size_t)top_k * (size_t)dl;
    const volatile float* cm_t = (mapped_cpu_miss_lat != nullptr)
        ? (mapped_cpu_miss_lat + (size_t)t * (size_t)dl)
        : nullptr;
    float* out_t = y_lat_out + (size_t)t * (size_t)dl;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cm_t != nullptr) ? nc_ld_volatile_f32(cm_t + d) : 0.0f;
        if (mask != 0u && tmp_down != nullptr) {
            for (int s = 0; s < top_k; ++s) {
                if ((mask >> s) & 1u) {
                    acc += nc_ld_volatile_f32(td_t + (size_t)s * (size_t)dl + d);
                }
            }
        }
        out_t[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        const float wi = (ffn_routed_norm != nullptr) ? nc_ld_volatile_f32(ffn_routed_norm + d) : 1.0f;
        out_t[d] = out_t[d] * inv * wi;
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_moe_plan_and_publish(
    const int32_t* __restrict__ d_moe_ids,
    const float* __restrict__ d_moe_weights,
    const float* __restrict__ d_z_lat,
    const uint64_t* __restrict__ d_vram_layer_table,
    NcMoeTopKDesc* __restrict__ d_moe_desc,
    int32_t* __restrict__ d_has_cpu,
    float* __restrict__ io_z_lat,
    int32_t* __restrict__ io_miss_eids,
    int32_t* __restrict__ io_miss_toks,
    float* __restrict__ io_miss_weights,
    volatile int32_t* io_n_misses,
    volatile uint64_t* io_ready,
    volatile uint64_t* io_done,
    uint64_t up_bytes,
    uint64_t task_tag,
    int top_k,
    int n_expert,
    int dl
) {
    __shared__ int32_t s_n_misses;
    if (top_k <= 0 || top_k > 16 || n_expert <= 0 || dl <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    if (tid < 32) {
        const bool active = (tid < top_k);
        const int32_t eid = active ? __ldg(d_moe_ids + tid) : -1;
        const float wt = active ? __ldg(d_moe_weights + tid) : 0.0f;
        const uint64_t up_ptr = (active && eid >= 0 && eid < n_expert)
            ? __ldg(d_vram_layer_table + eid)
            : 0ull;
        const bool is_hit = active && (up_ptr != 0ull);
        const bool is_miss = active && (up_ptr == 0ull);
        const uint32_t hit_mask = __ballot_sync(0xffffffffu, is_hit);
        const uint32_t miss_mask = __ballot_sync(0xffffffffu, is_miss);
        const uint32_t below = (1u << tid) - 1u;
        const int hit_pos = __popc(hit_mask & below);
        const int miss_pos = __popc(miss_mask & below);
        const int n_hits = __popc(hit_mask);
        const int n_misses = __popc(miss_mask);
        if (is_hit) {
            d_moe_desc->up_ptrs[hit_pos] = up_ptr;
            d_moe_desc->down_ptrs[hit_pos] = up_ptr + up_bytes;
            d_moe_desc->weights[hit_pos] = wt;
        }
        if (is_miss) {
            io_miss_eids[miss_pos] = eid;
            io_miss_toks[miss_pos] = 0;
            io_miss_weights[miss_pos] = wt;
        }
        if (tid == 0) {
            d_moe_desc->n_hits = n_hits;
            s_n_misses = n_misses;
        }
    }
    __syncthreads();

    const int n_misses = s_n_misses;
    if (n_misses == 0) {
        if (tid == 0) {
            *d_has_cpu = 0;
            nc_st_volatile_i32(io_n_misses, 0);
            nc_st_volatile_u64(io_done, 1ull);
            __threadfence_system();
        }
        return;
    }

    const bool vec4_ok = ((dl & 3) == 0)
        && ((((uintptr_t)d_z_lat | (uintptr_t)io_z_lat) & 15u) == 0u);
    if (vec4_ok) {
        const int d4 = dl >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(d_z_lat);
        float4* dst4 = reinterpret_cast<float4*>(io_z_lat);
        #pragma unroll 1
        for (int i = tid; i < d4; i += 256) {
            dst4[i] = __ldg(s4 + i);
        }
    } else {
        #pragma unroll 1
        for (int i = tid; i < dl; i += 256) {
            io_z_lat[i] = __ldg(d_z_lat + i);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        *d_has_cpu = 1;
        nc_st_volatile_i32(io_n_misses, n_misses);
        nc_st_volatile_u64(io_done, 0ull);
        __threadfence_system();
        const uint64_t tw = task_tag | (uint64_t)(uint32_t)n_misses;
        nc_st_volatile_u64(io_ready, (tw != 0ull) ? tw : (uint64_t)(uint32_t)n_misses);
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_plan_and_publish_grouped8(
    const int32_t* __restrict__ d_moe_ids,
    const float* __restrict__ d_moe_weights,
    const float* __restrict__ d_z_lat,
    const uint64_t* __restrict__ d_vram_layer_table,
    NcMoeGroup8Desc* __restrict__ d_group8_descs,
    int32_t* __restrict__ d_n_descs,
    uint32_t* __restrict__ d_hit_masks,
    int32_t* __restrict__ d_has_cpu,
    float* __restrict__ io_z_lat,
    int32_t* __restrict__ io_miss_eids,
    int32_t* __restrict__ io_miss_toks,
    float* __restrict__ io_miss_weights,
    volatile int32_t* io_n_misses,
    volatile uint64_t* io_ready,
    volatile uint64_t* io_done,
    uint64_t up_bytes,
    uint64_t task_tag,
    int m,
    int top_k,
    int n_expert,
    int dl
) {
    __shared__ int32_t s_hit_cnt[8];
    __shared__ int32_t s_miss_cnt[8];
    __shared__ int32_t s_hit_off[8];
    __shared__ int32_t s_miss_off[8];
    __shared__ int32_t s_hit_eid[128];
    __shared__ int32_t s_hit_tok[128];
    __shared__ int32_t s_hit_slot[128];
    __shared__ float s_hit_wt[128];
    __shared__ uint64_t s_hit_up[128];
    __shared__ int16_t s_order[128];
    __shared__ int32_t s_n_hits;
    __shared__ int32_t s_n_misses;

    if (m <= 0 || m > 8 || top_k <= 0 || top_k > 16 || n_expert <= 0 || dl <= 0) {
        return;
    }
    const int total_slots = m * top_k;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const bool active = (tid < total_slots);
    const int tok = active ? (tid / top_k) : 0;
    const int slot = active ? (tid - tok * top_k) : 0;
    const int32_t eid = active ? __ldg(d_moe_ids + tid) : -1;
    const float wt = active ? __ldg(d_moe_weights + tid) : 0.0f;
    const uint64_t up_ptr = (active && eid >= 0 && eid < n_expert)
        ? __ldg(d_vram_layer_table + eid)
        : 0ull;
    const bool is_hit = active && (up_ptr != 0ull);
    const bool is_miss = active && (up_ptr == 0ull);
    const uint32_t hit_mask = __ballot_sync(0xffffffffu, is_hit);
    const uint32_t miss_mask = __ballot_sync(0xffffffffu, is_miss);
    const uint32_t below = (1u << lane) - 1u;
    const int hit_pos_w = __popc(hit_mask & below);
    const int miss_pos_w = __popc(miss_mask & below);
    if (lane == 0) {
        s_hit_cnt[wid] = __popc(hit_mask);
        s_miss_cnt[wid] = __popc(miss_mask);
    }
    __syncthreads();

    if (tid == 0) {
        int h_sum = 0;
        int m_sum = 0;
        #pragma unroll 1
        for (int w = 0; w < 8; ++w) {
            s_hit_off[w] = h_sum;
            s_miss_off[w] = m_sum;
            h_sum += s_hit_cnt[w];
            m_sum += s_miss_cnt[w];
        }
        s_n_hits = h_sum;
        s_n_misses = m_sum;
    }
    __syncthreads();

    if (is_hit) {
        const int pos = s_hit_off[wid] + hit_pos_w;
        s_hit_eid[pos] = eid;
        s_hit_tok[pos] = tok;
        s_hit_slot[pos] = slot;
        s_hit_wt[pos] = wt;
        s_hit_up[pos] = up_ptr;
    }
    if (is_miss) {
        const int pos = s_miss_off[wid] + miss_pos_w;
        io_miss_eids[pos] = eid;
        io_miss_toks[pos] = tok;
        io_miss_weights[pos] = wt;
    }
    if (tid < m) {
        uint32_t mask = 0u;
        const int base = tid * top_k;
        #pragma unroll 1
        for (int j = 0; j < top_k; ++j) {
            const int32_t ej = __ldg(d_moe_ids + base + j);
            if (ej >= 0 && ej < n_expert && __ldg(d_vram_layer_table + ej) != 0ull) {
                mask |= (1u << j);
            }
        }
        d_hit_masks[tid] = mask;
    }
    __syncthreads();

    if (tid == 0) {
        const int n_hits = s_n_hits;
        #pragma unroll 1
        for (int i = 0; i < n_hits; ++i) {
            const int32_t eid_i = s_hit_eid[i];
            int j = i;
            #pragma unroll 1
            while (j > 0 && s_hit_eid[s_order[j - 1]] > eid_i) {
                s_order[j] = s_order[j - 1];
                --j;
            }
            s_order[j] = (int16_t)i;
        }
        int n_descs = 0;
        int mid_base = 0;
        int idx = 0;
        #pragma unroll 1
        while (idx < n_hits) {
            const int first_i = (int)s_order[idx];
            const int32_t cur_eid = s_hit_eid[first_i];
            const uint64_t cur_up = s_hit_up[first_i];
            NcMoeGroup8Desc* gd = d_group8_descs + n_descs;
            gd->up_ptr = cur_up;
            gd->down_ptr = cur_up + up_bytes;
            gd->mid_base = mid_base;
            int cnt = 0;
            #pragma unroll 1
            while (idx < n_hits && cnt < 8) {
                const int cur_i = (int)s_order[idx];
                if (s_hit_eid[cur_i] != cur_eid) {
                    break;
                }
                gd->tok_ids[cnt] = s_hit_tok[cur_i];
                gd->slot_ids[cnt] = s_hit_slot[cur_i];
                gd->weights[cnt] = s_hit_wt[cur_i];
                ++cnt;
                ++idx;
            }
            gd->m_cnt = cnt;
            mid_base += cnt;
            ++n_descs;
        }
        *d_n_descs = n_descs;
    }
    __syncthreads();

    const int n_misses = s_n_misses;
    if (n_misses == 0) {
        if (tid == 0) {
            *d_has_cpu = 0;
            nc_st_volatile_i32(io_n_misses, 0);
            nc_st_volatile_u64(io_done, 1ull);
            __threadfence_system();
        }
        return;
    }

    const int total_z = m * dl;
    const bool vec4_ok = ((total_z & 3) == 0)
        && ((((uintptr_t)d_z_lat | (uintptr_t)io_z_lat) & 15u) == 0u);
    if (vec4_ok) {
        const int z4 = total_z >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(d_z_lat);
        float4* dst4 = reinterpret_cast<float4*>(io_z_lat);
        #pragma unroll 1
        for (int i = tid; i < z4; i += 256) {
            dst4[i] = __ldg(s4 + i);
        }
    } else {
        #pragma unroll 1
        for (int i = tid; i < total_z; i += 256) {
            io_z_lat[i] = __ldg(d_z_lat + i);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        *d_has_cpu = 1;
        nc_st_volatile_i32(io_n_misses, n_misses);
        nc_st_volatile_u64(io_done, 0ull);
        __threadfence_system();
        const uint64_t tw = task_tag | (uint64_t)(uint32_t)n_misses;
        nc_st_volatile_u64(io_ready, (tw != 0ull) ? tw : (uint64_t)(uint32_t)n_misses);
        __threadfence_system();
    }
}

__global__ void k_nc_moe_reduce_routed_norm_from_mapped_desc_guarded_f32(
    const volatile float* tmp_down,
    const volatile NcMoeTopKDesc* desc,
    const volatile float* mapped_cpu_miss_lat,
    const volatile int32_t* d_has_cpu,
    const volatile float* ffn_routed_norm,
    float* y_lat_out,
    uint8_t* y_lat_q8_1,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    if (dl <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int n_hits = (desc != nullptr) ? nc_ld_volatile_i32(&desc->n_hits) : 0;
    const int has_cpu = (d_has_cpu != nullptr) ? nc_ld_volatile_i32(d_has_cpu) : 1;
    const bool read_cpu = (has_cpu != 0) && (mapped_cpu_miss_lat != nullptr);

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = read_cpu ? nc_ld_volatile_f32(mapped_cpu_miss_lat + d) : 0.0f;
        for (int h = 0; h < n_hits; ++h) {
            acc += nc_ld_volatile_f32(tmp_down + (size_t)h * (size_t)dl + d);
        }
        y_lat_out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if (y_lat_q8_1 == nullptr || (dl & 31) != 0) {
        for (int d = tid; d < dl; d += (int)blockDim.x) {
            const float wi = (ffn_routed_norm != nullptr) ? nc_ld_volatile_f32(ffn_routed_norm + d) : 1.0f;
            y_lat_out[d] = y_lat_out[d] * inv * wi;
        }
        return;
    }

    const int nb32 = dl >> 5;
    nc_block_q8_1* qr = reinterpret_cast<nc_block_q8_1*>(y_lat_q8_1);
    for (int blk = wid; blk < nb32; blk += n_warps) {
        const int d = blk * 32 + lane;
        const float wi = (ffn_routed_norm != nullptr) ? nc_ld_volatile_f32(ffn_routed_norm + d) : 1.0f;
        const float v = y_lat_out[d] * inv * wi;
        y_lat_out[d] = v;
        const float amax = nc_warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = nc_warp_reduce_sum((float)q);
        nc_block_q8_1* dst = qr + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = make_float2(dq, dq * sum_q);
        }
    }
}

__global__ void k_nc_moe_reduce_routed_norm_from_mapped_guarded_f32(
    const volatile float* tmp_down,
    const volatile uint32_t* hit_masks,
    const volatile float* mapped_cpu_miss_lat,
    const volatile int32_t* d_has_cpu,
    const volatile float* ffn_routed_norm,
    float* y_lat_out,
    int M,
    int top_k,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int t = (int)blockIdx.x;
    if (t >= M || dl <= 0 || top_k < 0 || top_k > 32) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int has_cpu = (d_has_cpu != nullptr) ? nc_ld_volatile_i32(d_has_cpu) : 1;
    const uint32_t mask = (hit_masks != nullptr)
        ? nc_ld_volatile_u32(hit_masks + t)
        : ((top_k == 32) ? 0xffffffffu : ((1u << top_k) - 1u));
    const volatile float* td_t = tmp_down + (size_t)t * (size_t)top_k * (size_t)dl;
    const volatile float* cm_t = (has_cpu != 0 && mapped_cpu_miss_lat != nullptr)
        ? (mapped_cpu_miss_lat + (size_t)t * (size_t)dl)
        : nullptr;
    float* out_t = y_lat_out + (size_t)t * (size_t)dl;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cm_t != nullptr) ? nc_ld_volatile_f32(cm_t + d) : 0.0f;
        if (mask != 0u && tmp_down != nullptr) {
            for (int s = 0; s < top_k; ++s) {
                if ((mask >> s) & 1u) {
                    acc += nc_ld_volatile_f32(td_t + (size_t)s * (size_t)dl + d);
                }
            }
        }
        out_t[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        const float wi = (ffn_routed_norm != nullptr) ? nc_ld_volatile_f32(ffn_routed_norm + d) : 1.0f;
        out_t[d] = out_t[d] * inv * wi;
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_router_topk_cache_prior(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const uint32_t* __restrict__ resident_bits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M,
    int n_expert,
    int top_k,
    int protected_k,
    int bonus_bps,
    int bias_in_logit_space,
    int norm_topk_prob,
    float routed_scale,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    int steer_in_logit_space
) {
    __shared__ float s_probs[512];
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_picked[16];
    __shared__ int32_t s_best;

    const int t = (int)blockIdx.x;
    if (t >= M || n_expert <= 0 || n_expert > 512 || top_k <= 0 || top_k > 16 || top_k > n_expert) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* lt = logits + (size_t)t * (size_t)n_expert;
    const int prot_k = max(0, min(protected_k, top_k));
    const bool use_bonus = (resident_bits != nullptr) && (bonus_bps > 10000) && (prot_k < top_k);
    const float bonus_scale = use_bonus ? ((float)bonus_bps * 1e-4f) : 1.0f;
    const float bonus_log = use_bonus ? logf(bonus_scale) : 0.0f;
    const float ss = (steer_bias != nullptr && row_steer_scales != nullptr)
        ? __ldg(row_steer_scales + t)
        : 0.0f;

    const int e0 = tid;
    const int e1 = tid + 256;
    int valid0 = (e0 < n_expert) ? 1 : 0;
    int valid1 = (e1 < n_expert) ? 1 : 0;
    float sel_u0 = -INFINITY;
    float sel_b0 = -INFINITY;
    float sel_u1 = -INFINITY;
    float sel_b1 = -INFINITY;

    if (valid0) {
        const float l_raw = __ldg(lt + e0);
        const float sb = (ss != 0.0f) ? (ss * __ldg(steer_bias + e0)) : 0.0f;
        const float l = (ss != 0.0f && steer_in_logit_space != 0) ? (l_raw + sb) : l_raw;
        const float p = nc_sigmoid_f32(l);
        const float b = (bias != nullptr) ? __ldg(bias + e0) : 0.0f;
        s_probs[e0] = p;
        const float base_sel = (bias_in_logit_space != 0) ? (l + b) : (p + b);
        sel_u0 = (ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
        const bool is_res = use_bonus && (((__ldg(resident_bits + (e0 >> 5)) >> (e0 & 31)) & 1u) != 0u);
        if (is_res) {
            if (bias_in_logit_space != 0) {
                sel_b0 = sel_u0 + bonus_log;
            } else {
                const float bp = fmaf(bonus_scale, p, b);
                sel_b0 = (ss != 0.0f && steer_in_logit_space == 0) ? (bp + sb) : bp;
            }
        } else {
            sel_b0 = sel_u0;
        }
    }
    if (valid1) {
        const float l_raw = __ldg(lt + e1);
        const float sb = (ss != 0.0f) ? (ss * __ldg(steer_bias + e1)) : 0.0f;
        const float l = (ss != 0.0f && steer_in_logit_space != 0) ? (l_raw + sb) : l_raw;
        const float p = nc_sigmoid_f32(l);
        const float b = (bias != nullptr) ? __ldg(bias + e1) : 0.0f;
        s_probs[e1] = p;
        const float base_sel = (bias_in_logit_space != 0) ? (l + b) : (p + b);
        sel_u1 = (ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
        const bool is_res = use_bonus && (((__ldg(resident_bits + (e1 >> 5)) >> (e1 & 31)) & 1u) != 0u);
        if (is_res) {
            if (bias_in_logit_space != 0) {
                sel_b1 = sel_u1 + bonus_log;
            } else {
                const float bp = fmaf(bonus_scale, p, b);
                sel_b1 = (ss != 0.0f && steer_in_logit_space == 0) ? (bp + sb) : bp;
            }
        } else {
            sel_b1 = sel_u1;
        }
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        const float c0 = (k < prot_k) ? sel_u0 : sel_b0;
        const float c1 = (k < prot_k) ? sel_u1 : sel_b1;
        float v = -INFINITY;
        int32_t idx = -1;
        if (valid0) {
            v = c0;
            idx = e0;
        }
        if (valid1 && (idx < 0 || c1 > v || (c1 == v && e1 < idx))) {
            v = c1;
            idx = e1;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int32_t oidx = __shfl_down_sync(0xffffffffu, idx, off);
            if (oidx >= 0 && (idx < 0 || ov > v || (ov == v && oidx < idx))) {
                v = ov;
                idx = oidx;
            }
        }
        if (lane == 0) {
            s_wval[wid] = v;
            s_widx[wid] = idx;
        }
        __syncthreads();

        if (wid == 0) {
            float bv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t bidx = (lane < 8) ? s_widx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
                if (oidx >= 0 && (bidx < 0 || ov > bv || (ov == bv && oidx < bidx))) {
                    bv = ov;
                    bidx = oidx;
                }
            }
            if (lane == 0) {
                const int32_t best = (bidx >= 0) ? bidx : 0;
                s_picked[k] = best;
                s_best = best;
            }
        }
        __syncthreads();

        const int32_t chosen = s_best;
        if (e0 == chosen) {
            valid0 = 0;
        }
        if (e1 == chosen) {
            valid1 = 0;
        }
        __syncthreads();
    }

    if (tid == 0) {
        double prob_sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            prob_sum += (double)s_probs[s_picked[k]];
        }
        const double denom = (norm_topk_prob != 0)
            ? fmax(prob_sum, 6.103515625e-5)
            : 1.0;
        const double inv_denom = (double)routed_scale / denom;
        int32_t* dst_ids = out_ids + (size_t)t * (size_t)top_k;
        float* dst_w = out_weights + (size_t)t * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = s_picked[k];
            dst_ids[k] = id;
            dst_w[k] = (float)((double)s_probs[id] * inv_denom);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_router_gemv_topk_cache_prior(
    const float* __restrict__ w_gate_inp,
    const float* __restrict__ x_routed,
    const float* __restrict__ bias,
    const uint32_t* __restrict__ resident_bits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M,
    int D,
    int n_expert,
    int top_k,
    int protected_k,
    int bonus_bps,
    int bias_in_logit_space,
    int norm_topk_prob,
    float routed_scale,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    int steer_in_logit_space
) {
    __shared__ float s_probs[512];
    __shared__ float s_sel[512];
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_picked[16];
    __shared__ int32_t s_best;

    const int t = (int)blockIdx.x;
    if (t >= M || D <= 0 || n_expert <= 0 || n_expert > 512 || top_k <= 0 || top_k > 16 || top_k > n_expert) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xt = x_routed + (size_t)t * (size_t)D;
    const bool vec4 = ((D & 3) == 0) && ((((uintptr_t)w_gate_inp | (uintptr_t)xt) & 15u) == 0u);
    const float ss = (steer_bias != nullptr && row_steer_scales != nullptr)
        ? __ldg(row_steer_scales + t)
        : 0.0f;

    for (int e = wid; e < n_expert; e += 8) {
        const float* wr = w_gate_inp + (size_t)e * (size_t)D;
        float acc = 0.0f;
        if (vec4) {
            for (int k = lane * 4; k < D; k += 128) {
                const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + k));
                const float4 xv = __ldg(reinterpret_cast<const float4*>(xt + k));
                acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
            }
        } else {
            for (int k = lane; k < D; k += 32) {
                acc = fmaf(__ldg(wr + k), __ldg(xt + k), acc);
            }
        }
        const float l_raw = nc_warp_reduce_sum(acc);
        if (lane == 0) {
            const float sb = (ss != 0.0f) ? (ss * __ldg(steer_bias + e)) : 0.0f;
            const float l = (ss != 0.0f && steer_in_logit_space != 0) ? (l_raw + sb) : l_raw;
            const float p = nc_sigmoid_f32(l);
            const float b = (bias != nullptr) ? __ldg(bias + e) : 0.0f;
            s_probs[e] = p;
            const float base_sel = (bias_in_logit_space != 0) ? (l + b) : (p + b);
            s_sel[e] = (ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
        }
    }
    __syncthreads();

    const int prot_k = max(0, min(protected_k, top_k));
    const bool use_bonus = (resident_bits != nullptr) && (bonus_bps > 10000) && (prot_k < top_k);
    const float bonus_scale = use_bonus ? ((float)bonus_bps * 1e-4f) : 1.0f;
    const float bonus_log = use_bonus ? logf(bonus_scale) : 0.0f;

    const int e0 = tid;
    const int e1 = tid + 256;
    int valid0 = (e0 < n_expert) ? 1 : 0;
    int valid1 = (e1 < n_expert) ? 1 : 0;
    float sel_u0 = -INFINITY;
    float sel_b0 = -INFINITY;
    float sel_u1 = -INFINITY;
    float sel_b1 = -INFINITY;

    if (valid0) {
        const float p0 = s_probs[e0];
        sel_u0 = s_sel[e0];
        const bool is_res = use_bonus && (((__ldg(resident_bits + (e0 >> 5)) >> (e0 & 31)) & 1u) != 0u);
        if (is_res) {
            if (bias_in_logit_space != 0) {
                sel_b0 = sel_u0 + bonus_log;
            } else {
                const float b0 = (bias != nullptr) ? __ldg(bias + e0) : 0.0f;
                const float bp = fmaf(bonus_scale, p0, b0);
                sel_b0 = (ss != 0.0f && steer_in_logit_space == 0) ? (bp + ss * __ldg(steer_bias + e0)) : bp;
            }
        } else {
            sel_b0 = sel_u0;
        }
    }
    if (valid1) {
        const float p1 = s_probs[e1];
        sel_u1 = s_sel[e1];
        const bool is_res = use_bonus && (((__ldg(resident_bits + (e1 >> 5)) >> (e1 & 31)) & 1u) != 0u);
        if (is_res) {
            if (bias_in_logit_space != 0) {
                sel_b1 = sel_u1 + bonus_log;
            } else {
                const float b1 = (bias != nullptr) ? __ldg(bias + e1) : 0.0f;
                const float bp = fmaf(bonus_scale, p1, b1);
                sel_b1 = (ss != 0.0f && steer_in_logit_space == 0) ? (bp + ss * __ldg(steer_bias + e1)) : bp;
            }
        } else {
            sel_b1 = sel_u1;
        }
    }

    for (int k = 0; k < top_k; ++k) {
        const float c0 = (k < prot_k) ? sel_u0 : sel_b0;
        const float c1 = (k < prot_k) ? sel_u1 : sel_b1;
        float v = -INFINITY;
        int32_t idx = -1;
        if (valid0) {
            v = c0;
            idx = e0;
        }
        if (valid1 && (idx < 0 || c1 > v || (c1 == v && e1 < idx))) {
            v = c1;
            idx = e1;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int32_t oidx = __shfl_down_sync(0xffffffffu, idx, off);
            if (oidx >= 0 && (idx < 0 || ov > v || (ov == v && oidx < idx))) {
                v = ov;
                idx = oidx;
            }
        }
        if (lane == 0) {
            s_wval[wid] = v;
            s_widx[wid] = idx;
        }
        __syncthreads();

        if (wid == 0) {
            float bv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t bidx = (lane < 8) ? s_widx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
                if (oidx >= 0 && (bidx < 0 || ov > bv || (ov == bv && oidx < bidx))) {
                    bv = ov;
                    bidx = oidx;
                }
            }
            if (lane == 0) {
                const int32_t best = (bidx >= 0) ? bidx : 0;
                s_picked[k] = best;
                s_best = best;
            }
        }
        __syncthreads();

        const int32_t chosen = s_best;
        if (e0 == chosen) {
            valid0 = 0;
        }
        if (e1 == chosen) {
            valid1 = 0;
        }
        __syncthreads();
    }

    if (tid == 0) {
        double prob_sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            prob_sum += (double)s_probs[s_picked[k]];
        }
        const double denom = (norm_topk_prob != 0)
            ? fmax(prob_sum, 6.103515625e-5)
            : 1.0;
        const double inv_denom = (double)routed_scale / denom;
        int32_t* dst_ids = out_ids + (size_t)t * (size_t)top_k;
        float* dst_w = out_weights + (size_t)t * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = s_picked[k];
            dst_ids[k] = id;
            dst_w[k] = (float)((double)s_probs[id] * inv_denom);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_plan_and_publish_grouped4(
    const int32_t* __restrict__ d_moe_ids,
    const float* __restrict__ d_moe_weights,
    const float* __restrict__ d_z_lat,
    const uint64_t* __restrict__ d_vram_layer_table,
    NcMoeGroup4Desc* __restrict__ d_group4_descs,
    int32_t* __restrict__ d_n_descs,
    uint32_t* __restrict__ d_hit_masks,
    int32_t* __restrict__ d_has_cpu,
    float* __restrict__ io_z_lat,
    int32_t* __restrict__ io_miss_eids,
    int32_t* __restrict__ io_miss_toks,
    float* __restrict__ io_miss_weights,
    volatile int32_t* io_n_misses,
    volatile uint64_t* io_ready,
    volatile uint64_t* io_done,
    uint64_t up_bytes,
    uint64_t task_tag,
    int m,
    int top_k,
    int n_expert,
    int dl
) {
    __shared__ int32_t s_hit_cnt[2];
    __shared__ int32_t s_miss_cnt[2];
    __shared__ int32_t s_hit_off[2];
    __shared__ int32_t s_miss_off[2];
    __shared__ int32_t s_uniq_cnt[2];
    __shared__ int32_t s_hit_eid[64];
    __shared__ int32_t s_hit_tok[64];
    __shared__ int32_t s_hit_slot[64];
    __shared__ float s_hit_wt[64];
    __shared__ uint64_t s_hit_up[64];
    __shared__ int32_t s_desc_cnt[64];
    __shared__ int32_t s_desc_mid[64];
    __shared__ int32_t s_n_hits;
    __shared__ int32_t s_n_misses;

    if (m <= 0 || m > 4 || top_k <= 0 || top_k > 16 || n_expert <= 0 || dl <= 0) {
        return;
    }
    const int total_slots = m * top_k;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t below = (1u << lane) - 1u;

    bool is_hit = false;
    bool is_miss = false;
    int tok = 0;
    int slot = 0;
    int32_t eid = -1;
    float wt = 0.0f;
    uint64_t up_ptr = 0ull;
    int hit_pos_w = 0;
    int miss_pos_w = 0;

    if (wid < 2) {
        const bool active = (tid < total_slots);
        tok = active ? (tid / top_k) : 0;
        slot = active ? (tid - tok * top_k) : 0;
        eid = active ? __ldg(d_moe_ids + tid) : -1;
        wt = active ? __ldg(d_moe_weights + tid) : 0.0f;
        up_ptr = (active && eid >= 0 && eid < n_expert)
            ? __ldg(d_vram_layer_table + eid)
            : 0ull;
        is_hit = active && (up_ptr != 0ull);
        is_miss = active && (up_ptr == 0ull);
        const uint32_t hit_mask = __ballot_sync(0xffffffffu, is_hit);
        const uint32_t miss_mask = __ballot_sync(0xffffffffu, is_miss);
        hit_pos_w = __popc(hit_mask & below);
        miss_pos_w = __popc(miss_mask & below);
        if (lane == 0) {
            s_hit_cnt[wid] = __popc(hit_mask);
            s_miss_cnt[wid] = __popc(miss_mask);
        }
    }
    __syncthreads();

    if (tid == 0) {
        s_hit_off[0] = 0;
        s_hit_off[1] = s_hit_cnt[0];
        s_n_hits = s_hit_cnt[0] + s_hit_cnt[1];
        s_miss_off[0] = 0;
        s_miss_off[1] = s_miss_cnt[0];
        s_n_misses = s_miss_cnt[0] + s_miss_cnt[1];
    }
    __syncthreads();

    if (is_hit) {
        const int pos = s_hit_off[wid] + hit_pos_w;
        s_hit_eid[pos] = eid;
        s_hit_tok[pos] = tok;
        s_hit_slot[pos] = slot;
        s_hit_wt[pos] = wt;
        s_hit_up[pos] = up_ptr;
    }
    if (is_miss) {
        const int pos = s_miss_off[wid] + miss_pos_w;
        io_miss_eids[pos] = eid;
        io_miss_toks[pos] = tok;
        io_miss_weights[pos] = wt;
    }
    if (tid < m) {
        uint32_t mask = 0u;
        const int base = tid * top_k;
        #pragma unroll 1
        for (int j = 0; j < top_k; ++j) {
            const int32_t ej = __ldg(d_moe_ids + base + j);
            if (ej >= 0 && ej < n_expert && __ldg(d_vram_layer_table + ej) != 0ull) {
                mask |= (1u << j);
            }
        }
        d_hit_masks[tid] = mask;
    }
    __syncthreads();

    const int n_hits = s_n_hits;
    bool is_head = false;
    int my_cnt = 0;
    int idx0 = 0;
    int idx1 = 0;
    int idx2 = 0;
    int idx3 = 0;
    int head_pos_w = 0;

    if (wid < 2) {
        if (tid < n_hits) {
            const int32_t eid_i = s_hit_eid[tid];
            int prior = 0;
            #pragma unroll 1
            for (int j = 0; j < tid; ++j) {
                if (s_hit_eid[j] == eid_i) {
                    ++prior;
                }
            }
            if ((prior & 3) == 0) {
                is_head = true;
                idx0 = tid;
                my_cnt = 1;
                #pragma unroll 1
                for (int j = tid + 1; j < n_hits && my_cnt < 4; ++j) {
                    if (s_hit_eid[j] == eid_i) {
                        if (my_cnt == 1) {
                            idx1 = j;
                        } else if (my_cnt == 2) {
                            idx2 = j;
                        } else {
                            idx3 = j;
                        }
                        ++my_cnt;
                    }
                }
            }
        }
        const uint32_t head_mask = __ballot_sync(0xffffffffu, is_head);
        head_pos_w = __popc(head_mask & below);
        if (lane == 0) {
            s_uniq_cnt[wid] = __popc(head_mask);
        }
    }
    __syncthreads();

    const int n_descs = s_uniq_cnt[0] + s_uniq_cnt[1];
    const int d_idx = ((wid == 0) ? 0 : s_uniq_cnt[0]) + head_pos_w;
    if (is_head) {
        s_desc_cnt[d_idx] = my_cnt;
    }
    __syncthreads();

    if (wid == 0) {
        const int c0 = (lane < n_descs) ? s_desc_cnt[lane] : 0;
        int p0 = c0;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, p0, off);
            if (lane >= off) {
                p0 += v;
            }
        }
        if (lane < n_descs) {
            s_desc_mid[lane] = p0 - c0;
        }
        const int tot0 = __shfl_sync(0xffffffffu, p0, 31);
        const int i1 = lane + 32;
        const int c1 = (i1 < n_descs) ? s_desc_cnt[i1] : 0;
        int p1 = c1;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, p1, off);
            if (lane >= off) {
                p1 += v;
            }
        }
        if (i1 < n_descs) {
            s_desc_mid[i1] = tot0 + (p1 - c1);
        }
        if (lane == 0) {
            *d_n_descs = n_descs;
        }
    }
    __syncthreads();

    if (is_head) {
        const uint64_t cur_up = s_hit_up[idx0];
        NcMoeGroup4Desc* gd = d_group4_descs + d_idx;
        gd->up_ptr = cur_up;
        gd->down_ptr = cur_up + up_bytes;
        gd->m_cnt = my_cnt;
        gd->mid_base = s_desc_mid[d_idx];
        gd->tok_ids[0] = s_hit_tok[idx0];
        gd->slot_ids[0] = s_hit_slot[idx0];
        gd->weights[0] = s_hit_wt[idx0];
        gd->tok_ids[1] = (my_cnt > 1) ? s_hit_tok[idx1] : 0;
        gd->slot_ids[1] = (my_cnt > 1) ? s_hit_slot[idx1] : 0;
        gd->weights[1] = (my_cnt > 1) ? s_hit_wt[idx1] : 0.0f;
        gd->tok_ids[2] = (my_cnt > 2) ? s_hit_tok[idx2] : 0;
        gd->slot_ids[2] = (my_cnt > 2) ? s_hit_slot[idx2] : 0;
        gd->weights[2] = (my_cnt > 2) ? s_hit_wt[idx2] : 0.0f;
        gd->tok_ids[3] = (my_cnt > 3) ? s_hit_tok[idx3] : 0;
        gd->slot_ids[3] = (my_cnt > 3) ? s_hit_slot[idx3] : 0;
        gd->weights[3] = (my_cnt > 3) ? s_hit_wt[idx3] : 0.0f;
    }
    __syncthreads();

    const int n_misses = s_n_misses;
    if (n_misses == 0) {
        if (tid == 0) {
            *d_has_cpu = 0;
            nc_st_volatile_i32(io_n_misses, 0);
            nc_st_volatile_u64(io_done, 1ull);
            __threadfence_system();
        }
        return;
    }

    const int total_z = m * dl;
    const bool vec4_ok = ((total_z & 3) == 0)
        && ((((uintptr_t)d_z_lat | (uintptr_t)io_z_lat) & 15u) == 0u);
    if (vec4_ok) {
        const int z4 = total_z >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(d_z_lat);
        float4* dst4 = reinterpret_cast<float4*>(io_z_lat);
        #pragma unroll 1
        for (int i = tid; i < z4; i += 256) {
            dst4[i] = __ldg(s4 + i);
        }
    } else {
        #pragma unroll 1
        for (int i = tid; i < total_z; i += 256) {
            io_z_lat[i] = __ldg(d_z_lat + i);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        *d_has_cpu = 1;
        nc_st_volatile_i32(io_n_misses, n_misses);
        nc_st_volatile_u64(io_done, 0ull);
        __threadfence_system();
        const uint64_t tw = task_tag | (uint64_t)(uint32_t)n_misses;
        nc_st_volatile_u64(io_ready, (tw != 0ull) ? tw : (uint64_t)(uint32_t)n_misses);
        __threadfence_system();
    }
}

__device__ __forceinline__ void nc_moe_grouped4_mxfp4_up_relu2_q8_body(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[4][32]
) {
    if (n_descs <= 0 || (fe & 31) != 0 || (K & 31) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int sub_b = lane >> 2;
    const int l = lane & 3;
    const int nb32 = K >> 5;
    const int n_tiles_d = fe >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk32 = tile - di * n_tiles_d;
        const NcMoeGroup4Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        if (m_cnt <= 0 || m_cnt > 4) {
            continue;
        }
        const int mid_base = __ldg(&dp->mid_base);
        const uint8_t* w_up = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr));

        int tok_id[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            tok_id[m] = (m < m_cnt) ? __ldg(&dp->tok_ids[m]) : 0;
        }

        #pragma unroll 1
        for (int r_pass = 0; r_pass < 4; ++r_pass) {
            const int r_loc = r_pass * 8 + wid;
            const int n = blk32 * 32 + r_loc;
            const uint8_t* w_row = w_up + (size_t)n * (size_t)nb32 * 17u;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int b = sub_b; b < nb32; b += 8) {
                const uint8_t* blk = w_row + (size_t)b * 17u;
                const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
                const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
                int w_lo, w_hi;
                nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const nc_block_q8_1* yb = x_base + (size_t)tok_id[m] * (size_t)nb32 + b;
                        const float dy = __ldg(&yb->ds.x);
                        const int* qp = reinterpret_cast<const int*>(yb->qs);
                        const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                        acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const float v = nc_warp_reduce_sum(acc[m]);
                    if (lane == 0) {
                        s_mid[m][r_loc] = nc_relu2_tanh16(v, clamp);
                    }
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            const float v = s_mid[wid][lane];
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                + (size_t)(mid_base + wid) * (size_t)n_tiles_d + blk32;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sum_q);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_up_relu2_q8(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][32];
    nc_moe_grouped4_mxfp4_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_up_relu2_q8_devcount(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][32];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped4_mxfp4_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__device__ __forceinline__ void nc_moe_grouped4_mxfp4_down_det_body(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    if (n_descs <= 0 || (fe & 31) != 0 || dl <= 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int sub_b = lane >> 2;
    const int l = lane & 3;
    const int nb32 = fe >> 5;
    const int n_tiles_n = (dl + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int n = t_n * 8 + wid;
        if (n >= dl) {
            continue;
        }
        const NcMoeGroup4Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        if (m_cnt <= 0 || m_cnt > 4) {
            continue;
        }
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* w_down = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr));
        const uint8_t* w_row = w_down + (size_t)n * (size_t)nb32 * 17u;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = sub_b; b < nb32; b += 8) {
            const uint8_t* blk = w_row + (size_t)b * 17u;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
            int w_lo, w_hi;
            nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const nc_block_q8_1* yb = mid_base + (size_t)(mid_base_i + m) * (size_t)nb32 + b;
                    const float dy = __ldg(&yb->ds.x);
                    const int* qp = reinterpret_cast<const int*>(yb->qs);
                    const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                    acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = nc_warp_reduce_sum(acc[m]) * __ldg(&dp->weights[m]);
                if (lane == 0) {
                    const int tok = __ldg(&dp->tok_ids[m]);
                    const int sl = __ldg(&dp->slot_ids[m]);
                    tmp_down[((size_t)tok * (size_t)top_k + (size_t)sl) * (size_t)dl + n] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_down_det(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    nc_moe_grouped4_mxfp4_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_down_det_devcount(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const int32_t* __restrict__ d_n_descs,
    int top_k,
    int dl,
    int fe
) {
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped4_mxfp4_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__device__ __forceinline__ void nc_moe_grouped4_mxfp4_soa16_up_relu2_q8_body(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[4][128]
) {
    if (n_descs <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_d = fe >> 7;
    const int n_q8_d = fe >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk128 = tile - di * n_tiles_d;
        const NcMoeGroup4Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        if (m_cnt <= 0 || m_cnt > 4) {
            continue;
        }
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = (m_cnt > 1) ? __ldg(&dp->tok_ids[1]) : 0;
        const int t2 = (m_cnt > 2) ? __ldg(&dp->tok_ids[2]) : 0;
        const int t3 = (m_cnt > 3) ? __ldg(&dp->tok_ids[3]) : 0;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        switch (m_cnt) {
            case 1:
                nc_moe_grouped4_soa16_up_tile<1>(w_tile, x_base, nb, nb32_x, wid, lane, g, ib, t0, t1, t2, t3, clamp, s_mid);
                break;
            case 2:
                nc_moe_grouped4_soa16_up_tile<2>(w_tile, x_base, nb, nb32_x, wid, lane, g, ib, t0, t1, t2, t3, clamp, s_mid);
                break;
            case 3:
                nc_moe_grouped4_soa16_up_tile<3>(w_tile, x_base, nb, nb32_x, wid, lane, g, ib, t0, t1, t2, t3, clamp, s_mid);
                break;
            default:
                nc_moe_grouped4_soa16_up_tile<4>(w_tile, x_base, nb, nb32_x, wid, lane, g, ib, t0, t1, t2, t3, clamp, s_mid);
                break;
        }
        __syncthreads();

        const int n_q_blks = m_cnt * 4;
        for (int qb = wid; qb < n_q_blks; qb += 8) {
            const int m = qb >> 2;
            const int sub_q = qb & 3;
            const float v = s_mid[m][sub_q * 32 + lane];
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                + (size_t)(mid_base + m) * (size_t)n_q8_d + blk128 * 4 + sub_q;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sum_q);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_soa16_up_relu2_q8(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][128];
    nc_moe_grouped4_mxfp4_soa16_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_soa16_up_relu2_q8_devcount(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][128];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped4_mxfp4_soa16_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__device__ __forceinline__ void nc_moe_grouped4_mxfp4_soa16_down_det_body(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    if (n_descs <= 0 || (fe & 255) != 0 || (dl & 15) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = fe >> 8;
    const int nb32 = fe >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + wid * 16;
        if (row_base >= dl) {
            continue;
        }
        const NcMoeGroup4Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        if (m_cnt <= 0 || m_cnt > 4) {
            continue;
        }
        const int mb = __ldg(&dp->mid_base);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr))
            + (size_t)(t_n * 8 + wid) * tile_bytes;

        switch (m_cnt) {
            case 1:
                nc_moe_grouped4_soa16_down_tile<1>(dp, w_tile, mid_base, tmp_down, nb, nb32, mb, top_k, dl, row_base, lane, g, ib);
                break;
            case 2:
                nc_moe_grouped4_soa16_down_tile<2>(dp, w_tile, mid_base, tmp_down, nb, nb32, mb, top_k, dl, row_base, lane, g, ib);
                break;
            case 3:
                nc_moe_grouped4_soa16_down_tile<3>(dp, w_tile, mid_base, tmp_down, nb, nb32, mb, top_k, dl, row_base, lane, g, ib);
                break;
            default:
                nc_moe_grouped4_soa16_down_tile<4>(dp, w_tile, mid_base, tmp_down, nb, nb32, mb, top_k, dl, row_base, lane, g, ib);
                break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_soa16_down_det(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    nc_moe_grouped4_mxfp4_soa16_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_soa16_down_det_devcount(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const int32_t* __restrict__ d_n_descs,
    int top_k,
    int dl,
    int fe
) {
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped4_mxfp4_soa16_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_coexec_r4_up_relu2_q8(
    const uint8_t* __restrict__ W_r4,
    const uint8_t* __restrict__ X_q8_1,
    const int32_t* __restrict__ tok_ids,
    uint8_t* __restrict__ mid_q8_1,
    int m_cnt,
    int fe,
    int dl,
    float clamp
) {
    __shared__ float s_mid[4][32];
    if (m_cnt <= 0 || fe <= 0 || dl <= 0 || (fe & 31) != 0 || (dl & 31) != 0) {
        return;
    }
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk32 = (int)blockIdx.x;
    const int n_tiles = fe >> 5;
    if (blk32 >= n_tiles) {
        return;
    }
    const int nb32 = dl >> 5;
    const int rg = blk32 * 8 + wid;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int m0 = 0; m0 < m_cnt; m0 += 4) {
        const int mc = min(4, m_cnt - m0);
        const int t0 = (tok_ids != nullptr) ? __ldg(tok_ids + m0) : m0;
        const int t1 = (mc > 1) ? ((tok_ids != nullptr) ? __ldg(tok_ids + m0 + 1) : (m0 + 1)) : 0;
        const int t2 = (mc > 2) ? ((tok_ids != nullptr) ? __ldg(tok_ids + m0 + 2) : (m0 + 2)) : 0;
        const int t3 = (mc > 3) ? ((tok_ids != nullptr) ? __ldg(tok_ids + m0 + 3) : (m0 + 3)) : 0;

        switch (mc) {
            case 1:
                nc_moe_coexec_r4_up_chunk<1>(W_r4, x_base, nb32, rg, t0, t1, t2, t3, clamp, s_mid);
                break;
            case 2:
                nc_moe_coexec_r4_up_chunk<2>(W_r4, x_base, nb32, rg, t0, t1, t2, t3, clamp, s_mid);
                break;
            case 3:
                nc_moe_coexec_r4_up_chunk<3>(W_r4, x_base, nb32, rg, t0, t1, t2, t3, clamp, s_mid);
                break;
            default:
                nc_moe_coexec_r4_up_chunk<4>(W_r4, x_base, nb32, rg, t0, t1, t2, t3, clamp, s_mid);
                break;
        }
        __syncthreads();

        if (wid < mc) {
            const float v = s_mid[wid][lane];
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                + (size_t)(m0 + wid) * (size_t)n_tiles + blk32;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sum_q);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(32, 8) k_nc_moe_coexec_col_down_det(
    const uint8_t* __restrict__ W_col,
    const uint8_t* __restrict__ mid_q8_1,
    const float* __restrict__ weights,
    const int32_t* __restrict__ out_tok_ids,
    float* __restrict__ y_lat,
    int m_cnt,
    int dl,
    int fe,
    int add_to_dst
) {
    if (m_cnt <= 0 || dl <= 0 || fe <= 0 || (fe & 31) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int r_blk = (int)blockIdx.x;
    const int row = r_blk * 32 + tid;
    if (row >= dl) {
        return;
    }
    const int m0 = (int)blockIdx.y * 4;
    if (m0 >= m_cnt) {
        return;
    }
    const int mc = min(4, m_cnt - m0);
    const int nb_cols = fe >> 5;
    const int n_full_r32 = dl >> 5;
    const int rem_r = dl & 31;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);
    const size_t group_bytes = (size_t)dl + 32u * col_nb;
    const bool is_full = (r_blk < n_full_r32);
    const size_t byte_off = is_full
        ? ((size_t)r_blk * 16u + (size_t)(tid & 15))
        : ((size_t)n_full_r32 * 16u + (size_t)(tid >> 1));
    const bool is_hi = is_full ? (tid >= 16) : ((tid & 1) != 0);
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    switch (mc) {
        case 1:
            nc_moe_coexec_col_down_chunk<1>(W_col, mid_base, weights, out_tok_ids, y_lat, m0, dl, nb_cols, col_nb, group_bytes, row, byte_off, is_hi, add_to_dst);
            break;
        case 2:
            nc_moe_coexec_col_down_chunk<2>(W_col, mid_base, weights, out_tok_ids, y_lat, m0, dl, nb_cols, col_nb, group_bytes, row, byte_off, is_hi, add_to_dst);
            break;
        case 3:
            nc_moe_coexec_col_down_chunk<3>(W_col, mid_base, weights, out_tok_ids, y_lat, m0, dl, nb_cols, col_nb, group_bytes, row, byte_off, is_hi, add_to_dst);
            break;
        default:
            nc_moe_coexec_col_down_chunk<4>(W_col, mid_base, weights, out_tok_ids, y_lat, m0, dl, nb_cols, col_nb, group_bytes, row, byte_off, is_hi, add_to_dst);
            break;
    }
}

__global__ void __launch_bounds__(128, 4) k_nc_repack_mxfp4_col_major(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    __shared__ uint8_t s_tile[32][16];

    const int nb_cols = K >> 5;
    const int bg = (int)blockIdx.y;
    const int r_blk = (int)blockIdx.x;
    if (N <= 0 || nb_cols <= 0 || (K & 31) != 0 || bg >= nb_cols) {
        return;
    }
    const int n_full_r32 = N >> 5;
    const int rem_r = N & 31;
    const int n_r_tiles = n_full_r32 + ((rem_r > 0) ? 1 : 0);
    if (r_blk >= n_r_tiles) {
        return;
    }

    const size_t row_bytes = (size_t)nb_cols * 17u;
    const size_t bg_off = (size_t)bg * 17u;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);
    const size_t group_bytes = (size_t)N + 32u * col_nb;
    uint8_t* g = dst + (size_t)bg * group_bytes;
    uint8_t* scales = g;
    uint8_t* cols_data = g + (size_t)N;

    const int tid = (int)threadIdx.x;
    const int r_base = r_blk * 32;
    const int i = tid >> 3;
    const int sub = tid & 7;

    if (r_blk < n_full_r32) {
        if (tid < 32) {
            scales[r_base + tid] = __ldg(src + (size_t)(r_base + tid) * row_bytes + bg_off);
        }
        const uint8_t* s0 = src + (size_t)(r_base + i) * row_bytes + bg_off + 1u;
        const uint8_t* s1 = src + (size_t)(r_base + 16 + i) * row_bytes + bg_off + 1u;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c2 = sub + k * 8;
            const uint8_t b0 = __ldg(s0 + c2);
            const uint8_t b1 = __ldg(s1 + c2);
            s_tile[c2][i] = (uint8_t)((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
            s_tile[c2 + 16][i] = (uint8_t)((b0 >> 4) | (b1 & 0xf0u));
        }
    } else {
        if (tid < rem_r) {
            scales[r_base + tid] = __ldg(src + (size_t)(r_base + tid) * row_bytes + bg_off);
        }
        const int n_pairs = (rem_r + 1) >> 1;
        if (i < n_pairs) {
            const int r0 = r_base + i * 2;
            const bool has1 = (r0 + 1) < N;
            const uint8_t* s0 = src + (size_t)r0 * row_bytes + bg_off + 1u;
            const uint8_t* s1 = has1 ? (src + (size_t)(r0 + 1) * row_bytes + bg_off + 1u) : s0;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int c2 = sub + k * 8;
                const uint8_t b0 = __ldg(s0 + c2);
                const uint8_t b1 = has1 ? __ldg(s1 + c2) : 0u;
                s_tile[c2][i] = (uint8_t)((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
                s_tile[c2 + 16][i] = (uint8_t)((b0 >> 4) | (b1 & 0xf0u));
            }
        }
    }
    __syncthreads();

    const int c = tid >> 2;
    const int w = tid & 3;
    if (r_blk < n_full_r32) {
        uint8_t* dst_p = cols_data + (size_t)c * col_nb + (size_t)r_blk * 16u + (size_t)(w * 4);
        if ((((uintptr_t)dst_p) & 3u) == 0u) {
            const uint32_t v = (uint32_t)s_tile[c][w * 4 + 0]
                | ((uint32_t)s_tile[c][w * 4 + 1] << 8)
                | ((uint32_t)s_tile[c][w * 4 + 2] << 16)
                | ((uint32_t)s_tile[c][w * 4 + 3] << 24);
            *reinterpret_cast<uint32_t*>(dst_p) = v;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dst_p[j] = s_tile[c][w * 4 + j];
            }
        }
    } else {
        const int n_pairs = (rem_r + 1) >> 1;
        uint8_t* dst_p = cols_data + (size_t)c * col_nb + (size_t)n_full_r32 * 16u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pair = w * 4 + j;
            if (pair < n_pairs) {
                dst_p[pair] = s_tile[c][pair];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_up_relu2_sparse(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[32];
    const int n_hits = __ldg(&desc->n_hits);
    const int h = (int)blockIdx.y;
    const int blk32 = (int)blockIdx.x;
    const int n_q8 = fe >> 5;
    if (h >= n_hits || blk32 >= n_q8 || (K & 31) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(__ldg(&desc->up_ptrs[h]));
    const nc_block_q8_1* x_row = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;
    const int row0 = blk32 * 32 + wid * 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint8_t* r0 = w_base + (size_t)row0 * row_bytes;
    const uint8_t* r1 = r0 + row_bytes;
    const uint8_t* r2 = r1 + row_bytes;
    const uint8_t* r3 = r2 + row_bytes;

    for (int b = sub_b; b < nb32; b += 8) {
        const nc_block_q8_1* yb = x_row + b;
        const float dy = __ldg(&yb->ds.x);
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        const int q_lo = __ldg(qp + l);
        const int q_hi = __ldg(qp + 4 + l);
        const int q_p0 = (int)__byte_perm((uint32_t)q_lo, (uint32_t)q_hi, 0x5140u);
        const int q_p1 = (int)__byte_perm((uint32_t)q_lo, (uint32_t)q_hi, 0x7362u);
        const size_t bo = (size_t)b * 17u;

        {
            const uint8_t* blk = r0 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_p0, q_p1, 0);
            a0 = fmaf(dw * dy, (float)dp, a0);
        }
        {
            const uint8_t* blk = r1 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_p0, q_p1, 0);
            a1 = fmaf(dw * dy, (float)dp, a1);
        }
        {
            const uint8_t* blk = r2 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_p0, q_p1, 0);
            a2 = fmaf(dw * dy, (float)dp, a2);
        }
        {
            const uint8_t* blk = r3 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a_paired(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_p0, q_p1, 0);
            a3 = fmaf(dw * dy, (float)dp, a3);
        }
    }

    const float v0 = nc_warp_reduce_sum(a0);
    const float v1 = nc_warp_reduce_sum(a1);
    const float v2 = nc_warp_reduce_sum(a2);
    const float v3 = nc_warp_reduce_sum(a3);
    if (lane == 0) {
        s_mid[wid * 4 + 0] = nc_relu2_tanh16(v0, clamp);
        s_mid[wid * 4 + 1] = nc_relu2_tanh16(v1, clamp);
        s_mid[wid * 4 + 2] = nc_relu2_tanh16(v2, clamp);
        s_mid[wid * 4 + 3] = nc_relu2_tanh16(v3, clamp);
    }
    __syncthreads();

    if (wid == 0) {
        const float v = s_mid[lane];
        const uint32_t mask = __ballot_sync(0xffffffffu, v != 0.0f);
        mid_f32[(size_t)h * (size_t)fe + (size_t)blk32 * 32u + lane] = v;
        if (lane == 0) {
            mid_mask[(size_t)h * (size_t)n_q8 + blk32] = mask;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_soa16_up_relu2_sparse(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[128];
    const int n_hits = __ldg(&desc->n_hits);
    if (n_hits <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_h = fe >> 7;
    const int n_q8_h = fe >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const nc_block_q8_1* x_row = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk128 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&desc->up_ptrs[h]))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const nc_block_q8_1* yb = x_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            nc_mxfp4_soa16_dp32_4rows(
                w_tile + (size_t)b * 2176u,
                lane,
                __ldg(qp + 0),
                __ldg(qp + 1),
                __ldg(qp + 2),
                __ldg(qp + 3),
                dy,
                a0,
                a1,
                a2,
                a3
            );
        }

        const float v0 = nc_warp_reduce_sum8(a0);
        const float v1 = nc_warp_reduce_sum8(a1);
        const float v2 = nc_warp_reduce_sum8(a2);
        const float v3 = nc_warp_reduce_sum8(a3);
        if (ib == 0) {
            const int base = wid * 16 + g * 4;
            s_mid[base + 0] = nc_relu2_tanh16(v0, clamp);
            s_mid[base + 1] = nc_relu2_tanh16(v1, clamp);
            s_mid[base + 2] = nc_relu2_tanh16(v2, clamp);
            s_mid[base + 3] = nc_relu2_tanh16(v3, clamp);
        }
        __syncthreads();

        if (wid < 4) {
            const float v = s_mid[wid * 32 + lane];
            const uint32_t mask = __ballot_sync(0xffffffffu, v != 0.0f);
            const int bg = blk128 * 4 + wid;
            mid_f32[(size_t)h * (size_t)fe + (size_t)bg * 32u + lane] = v;
            if (lane == 0) {
                mid_mask[(size_t)h * (size_t)n_q8_h + bg] = mask;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void nc_moe_grouped4_mxfp4_up_relu2_sparse_body(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[4][32]
) {
    if (n_descs <= 0 || (fe & 31) != 0 || (K & 31) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int sub_b = lane >> 2;
    const int l = lane & 3;
    const int nb32 = K >> 5;
    const int n_tiles_d = fe >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk32 = tile - di * n_tiles_d;
        const NcMoeGroup4Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        if (m_cnt <= 0 || m_cnt > 4) {
            continue;
        }
        const int mid_base = __ldg(&dp->mid_base);
        const uint8_t* w_up = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr));

        int tok_id[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            tok_id[m] = (m < m_cnt) ? __ldg(&dp->tok_ids[m]) : 0;
        }

        #pragma unroll 1
        for (int r_pass = 0; r_pass < 4; ++r_pass) {
            const int r_loc = r_pass * 8 + wid;
            const int n = blk32 * 32 + r_loc;
            const uint8_t* w_row = w_up + (size_t)n * (size_t)nb32 * 17u;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int b = sub_b; b < nb32; b += 8) {
                const uint8_t* blk = w_row + (size_t)b * 17u;
                const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
                const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
                int w_lo, w_hi;
                nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const nc_block_q8_1* yb = x_base + (size_t)tok_id[m] * (size_t)nb32 + b;
                        const float dy = __ldg(&yb->ds.x);
                        const int* qp = reinterpret_cast<const int*>(yb->qs);
                        const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                        acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const float v = nc_warp_reduce_sum(acc[m]);
                    if (lane == 0) {
                        s_mid[m][r_loc] = nc_relu2_tanh16(v, clamp);
                    }
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            const float v = s_mid[wid][lane];
            const uint32_t mask = __ballot_sync(0xffffffffu, v != 0.0f);
            const size_t slot = (size_t)(mid_base + wid);
            mid_f32[slot * (size_t)fe + (size_t)blk32 * 32u + lane] = v;
            if (lane == 0) {
                mid_mask[slot * (size_t)n_tiles_d + blk32] = mask;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_up_relu2_sparse(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][32];
    nc_moe_grouped4_mxfp4_up_relu2_sparse_body(descs, X_q8_1, mid_f32, mid_mask, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_up_relu2_sparse_devcount(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][32];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped4_mxfp4_up_relu2_sparse_body(descs, X_q8_1, mid_f32, mid_mask, n_descs, fe, K, clamp, s_mid);
}

__device__ __forceinline__ void nc_moe_grouped4_mxfp4_soa16_up_relu2_sparse_body(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[4][128]
) {
    if (n_descs <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_d = fe >> 7;
    const int n_q8_d = fe >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk128 = tile - di * n_tiles_d;
        const NcMoeGroup4Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        if (m_cnt <= 0 || m_cnt > 4) {
            continue;
        }
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = (m_cnt > 1) ? __ldg(&dp->tok_ids[1]) : 0;
        const int t2 = (m_cnt > 2) ? __ldg(&dp->tok_ids[2]) : 0;
        const int t3 = (m_cnt > 3) ? __ldg(&dp->tok_ids[3]) : 0;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        switch (m_cnt) {
            case 1:
                nc_moe_grouped4_soa16_up_tile<1>(w_tile, x_base, nb, nb32_x, wid, lane, g, ib, t0, t1, t2, t3, clamp, s_mid);
                break;
            case 2:
                nc_moe_grouped4_soa16_up_tile<2>(w_tile, x_base, nb, nb32_x, wid, lane, g, ib, t0, t1, t2, t3, clamp, s_mid);
                break;
            case 3:
                nc_moe_grouped4_soa16_up_tile<3>(w_tile, x_base, nb, nb32_x, wid, lane, g, ib, t0, t1, t2, t3, clamp, s_mid);
                break;
            default:
                nc_moe_grouped4_soa16_up_tile<4>(w_tile, x_base, nb, nb32_x, wid, lane, g, ib, t0, t1, t2, t3, clamp, s_mid);
                break;
        }
        __syncthreads();

        const int n_q_blks = m_cnt * 4;
        for (int qb = wid; qb < n_q_blks; qb += 8) {
            const int m = qb >> 2;
            const int sub_q = qb & 3;
            const float v = s_mid[m][sub_q * 32 + lane];
            const uint32_t mask = __ballot_sync(0xffffffffu, v != 0.0f);
            const int bg = blk128 * 4 + sub_q;
            const size_t slot = (size_t)(mid_base + m);
            mid_f32[slot * (size_t)fe + (size_t)bg * 32u + lane] = v;
            if (lane == 0) {
                mid_mask[slot * (size_t)n_q8_d + bg] = mask;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_soa16_up_relu2_sparse(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][128];
    nc_moe_grouped4_mxfp4_soa16_up_relu2_sparse_body(descs, X_q8_1, mid_f32, mid_mask, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped4_mxfp4_soa16_up_relu2_sparse_devcount(
    const NcMoeGroup4Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][128];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped4_mxfp4_soa16_up_relu2_sparse_body(descs, X_q8_1, mid_f32, mid_mask, n_descs, fe, K, clamp, s_mid);
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_up_relu2_sparse_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[8][32]
) {
    if (n_descs <= 0 || (fe & 31) != 0 || (K & 31) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const int n_q8 = fe >> 5;
    const int total_tiles = n_descs * n_q8;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_q8;
        const int blk32 = tile - di * n_q8;
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int t4 = __ldg(&dp->tok_ids[4]);
        const int t5 = __ldg(&dp->tok_ids[5]);
        const int t6 = __ldg(&dp->tok_ids[6]);
        const int t7 = __ldg(&dp->tok_ids[7]);
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr));

        for (int sub_r = 0; sub_r < 4; ++sub_r) {
            const int r_loc = wid * 4 + sub_r;
            const int n = blk32 * 32 + r_loc;
            const uint8_t* w_row = w_base + (size_t)n * row_bytes;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = sub_b; b < nb32; b += 8) {
                const uint8_t* blk = w_row + (size_t)b * 17u;
                const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
                const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
                int w_lo, w_hi;
                nc_mxfp4_word_to_i8x2_split(q4, w_lo, w_hi);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : (m == 3) ? t3
                            : (m == 4) ? t4 : (m == 5) ? t5 : (m == 6) ? t6 : t7;
                        const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b;
                        const float dy = __ldg(&yb->ds.x);
                        const int* qp = reinterpret_cast<const int*>(yb->qs);
                        const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                        acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cnt) {
                    const float v = nc_warp_reduce_sum(acc[m]);
                    if (lane == 0) {
                        s_mid[m][r_loc] = nc_relu2_tanh16(v, clamp);
                    }
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            const float v = s_mid[wid][lane];
            const uint32_t mask = __ballot_sync(0xffffffffu, v != 0.0f);
            const size_t slot = (size_t)(mid_base + wid);
            mid_f32[slot * (size_t)fe + (size_t)blk32 * 32u + lane] = v;
            if (lane == 0) {
                mid_mask[slot * (size_t)n_q8 + blk32] = mask;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_up_relu2_sparse(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][32];
    nc_moe_grouped8_mxfp4_up_relu2_sparse_body(descs, X_q8_1, mid_f32, mid_mask, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_up_relu2_sparse_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][32];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_up_relu2_sparse_body(descs, X_q8_1, mid_f32, mid_mask, n_descs, fe, K, clamp, s_mid);
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_soa16_up_relu2_sparse_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[8][128]
) {
    if (n_descs <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_d = fe >> 7;
    const int n_q8_d = fe >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk128 = tile - di * n_tiles_d;
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int t4 = __ldg(&dp->tok_ids[4]);
        const int t5 = __ldg(&dp->tok_ids[5]);
        const int t6 = __ldg(&dp->tok_ids[6]);
        const int t7 = __ldg(&dp->tok_ids[7]);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176u;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            nc_mxfp4_soa16_grouped8_row(0, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc0);
            nc_mxfp4_soa16_grouped8_row(1, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc1);
            nc_mxfp4_soa16_grouped8_row(2, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc2);
            nc_mxfp4_soa16_grouped8_row(3, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc3);
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                const float v0 = nc_warp_reduce_sum8(acc0[m]);
                const float v1 = nc_warp_reduce_sum8(acc1[m]);
                const float v2 = nc_warp_reduce_sum8(acc2[m]);
                const float v3 = nc_warp_reduce_sum8(acc3[m]);
                if (ib == 0) {
                    const int base = wid * 16 + g * 4;
                    s_mid[m][base + 0] = nc_relu2_tanh16(v0, clamp);
                    s_mid[m][base + 1] = nc_relu2_tanh16(v1, clamp);
                    s_mid[m][base + 2] = nc_relu2_tanh16(v2, clamp);
                    s_mid[m][base + 3] = nc_relu2_tanh16(v3, clamp);
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            #pragma unroll
            for (int sub_q = 0; sub_q < 4; ++sub_q) {
                const float v = s_mid[wid][sub_q * 32 + lane];
                const uint32_t mask = __ballot_sync(0xffffffffu, v != 0.0f);
                const int bg = blk128 * 4 + sub_q;
                const size_t slot = (size_t)(mid_base + wid);
                mid_f32[slot * (size_t)fe + (size_t)bg * 32u + lane] = v;
                if (lane == 0) {
                    mid_mask[slot * (size_t)n_q8_d + bg] = mask;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_up_relu2_sparse(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][128];
    nc_moe_grouped8_mxfp4_soa16_up_relu2_sparse_body(descs, X_q8_1, mid_f32, mid_mask, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_up_relu2_sparse_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][128];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_soa16_up_relu2_sparse_body(descs, X_q8_1, mid_f32, mid_mask, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_coexec_r4_up_relu2_sparse(
    const uint8_t* __restrict__ W_r4,
    const uint8_t* __restrict__ X_q8_1,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ mid_mask,
    int m_cnt,
    int fe,
    int dl,
    float clamp
) {
    __shared__ float s_mid[4][32];
    if (m_cnt <= 0 || fe <= 0 || dl <= 0 || (fe & 31) != 0 || (dl & 31) != 0) {
        return;
    }
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk32 = (int)blockIdx.x;
    const int n_tiles = fe >> 5;
    if (blk32 >= n_tiles) {
        return;
    }
    const int nb32 = dl >> 5;
    const int rg = blk32 * 8 + wid;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int m0 = 0; m0 < m_cnt; m0 += 4) {
        const int mc = min(4, m_cnt - m0);
        const int t0 = (tok_ids != nullptr) ? __ldg(tok_ids + m0) : m0;
        const int t1 = (mc > 1) ? ((tok_ids != nullptr) ? __ldg(tok_ids + m0 + 1) : (m0 + 1)) : 0;
        const int t2 = (mc > 2) ? ((tok_ids != nullptr) ? __ldg(tok_ids + m0 + 2) : (m0 + 2)) : 0;
        const int t3 = (mc > 3) ? ((tok_ids != nullptr) ? __ldg(tok_ids + m0 + 3) : (m0 + 3)) : 0;

        switch (mc) {
            case 1:
                nc_moe_coexec_r4_up_chunk<1>(W_r4, x_base, nb32, rg, t0, t1, t2, t3, clamp, s_mid);
                break;
            case 2:
                nc_moe_coexec_r4_up_chunk<2>(W_r4, x_base, nb32, rg, t0, t1, t2, t3, clamp, s_mid);
                break;
            case 3:
                nc_moe_coexec_r4_up_chunk<3>(W_r4, x_base, nb32, rg, t0, t1, t2, t3, clamp, s_mid);
                break;
            default:
                nc_moe_coexec_r4_up_chunk<4>(W_r4, x_base, nb32, rg, t0, t1, t2, t3, clamp, s_mid);
                break;
        }
        __syncthreads();

        if (wid < mc) {
            const float v = s_mid[wid][lane];
            const uint32_t mask = __ballot_sync(0xffffffffu, v != 0.0f);
            const size_t slot = (size_t)(m0 + wid);
            mid_f32[slot * (size_t)fe + (size_t)blk32 * 32u + lane] = v;
            if (lane == 0) {
                mid_mask[slot * (size_t)n_tiles + blk32] = mask;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128, 8) k_nc_moe_topk_mxfp4_col_sparse_down(
    const NcMoeTopKDesc* __restrict__ desc,
    const float* __restrict__ mid_f32,
    const uint32_t* __restrict__ mid_mask,
    float* __restrict__ tmp_down,
    int dl,
    int fe
) {
    __shared__ float s_red[4][128];
    const int n_hits = __ldg(&desc->n_hits);
    if (n_hits <= 0 || dl <= 0 || fe <= 0 || (fe & 31) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int local_rblk = lane >> 3;
    const int pair = (lane & 7) << 1;
    const int nb_cols = fe >> 5;
    const int n_full_r32 = dl >> 5;
    const int rem_r = dl & 31;
    const int full_rows = n_full_r32 << 5;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);
    const size_t group_bytes = (size_t)dl + 32u * col_nb;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const int bg_step = (nb_cols + 3) >> 2;
    const int bg0 = wid * bg_step;
    const int bg1 = min(nb_cols, bg0 + bg_step);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int r_blk = t_n * 4 + local_rblk;

        const uint8_t* W_col = reinterpret_cast<const uint8_t*>(__ldg(&desc->down_ptrs[h]));
        const bool aligned2 = ((((uintptr_t)W_col) | (size_t)dl | col_nb) & 1u) == 0u;
        const float wt = __ldg(&desc->weights[h]);
        const float* mid_h = mid_f32 + (size_t)h * (size_t)fe;
        const uint32_t* mask_h = mid_mask + (size_t)h * (size_t)nb_cols;

        int row_lo0 = 0;
        int row_lo1 = 0;
        int row_hi0 = 0;
        int row_hi1 = 0;
        bool has_lo0 = false;
        bool has_lo1 = false;
        bool has_hi0 = false;
        bool has_hi1 = false;
        bool fast_full = false;
        size_t byte_off = 0u;
        if (r_blk < n_full_r32) {
            row_lo0 = r_blk * 32 + pair;
            row_lo1 = row_lo0 + 1;
            row_hi0 = row_lo0 + 16;
            row_hi1 = row_lo0 + 17;
            byte_off = (size_t)r_blk * 16u + (size_t)pair;
            has_lo0 = true;
            has_lo1 = true;
            has_hi0 = true;
            has_hi1 = true;
            fast_full = true;
        } else if (r_blk == n_full_r32 && rem_r > 0) {
            const int n_pairs = (rem_r + 1) >> 1;
            if (pair < n_pairs) {
                row_lo0 = full_rows + pair * 2;
                row_hi0 = row_lo0 + 1;
                byte_off = (size_t)n_full_r32 * 16u + (size_t)pair;
                has_lo0 = true;
                has_hi0 = (row_hi0 < dl);
            }
            if ((pair + 1) < n_pairs) {
                row_lo1 = full_rows + (pair + 1) * 2;
                row_hi1 = row_lo1 + 1;
                has_lo1 = true;
                has_hi1 = (row_hi1 < dl);
            }
        }

        float tot_lo0 = 0.0f;
        float tot_lo1 = 0.0f;
        float tot_hi0 = 0.0f;
        float tot_hi1 = 0.0f;
        for (int bg = bg0; bg < bg1; ++bg) {
            uint32_t um = __ldg(mask_h + bg);
            if (um == 0u) {
                continue;
            }
            const float my_x = (((um >> lane) & 1u) != 0u) ? __ldg(mid_h + (bg << 5) + lane) : 0.0f;
            const uint8_t* grp = W_col + (size_t)bg * group_bytes;
            float dw_lo0 = 0.0f;
            float dw_lo1 = 0.0f;
            float dw_hi0 = 0.0f;
            float dw_hi1 = 0.0f;
            if (fast_full && aligned2) {
                const uint32_t slo = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(grp + row_lo0));
                const uint32_t shi = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(grp + row_hi0));
                dw_lo0 = nc_e8m0_to_fp32_half((uint8_t)(slo & 0xffu));
                dw_lo1 = nc_e8m0_to_fp32_half((uint8_t)(slo >> 8));
                dw_hi0 = nc_e8m0_to_fp32_half((uint8_t)(shi & 0xffu));
                dw_hi1 = nc_e8m0_to_fp32_half((uint8_t)(shi >> 8));
            } else {
                dw_lo0 = has_lo0 ? nc_e8m0_to_fp32_half(__ldg(grp + row_lo0)) : 0.0f;
                dw_lo1 = has_lo1 ? nc_e8m0_to_fp32_half(__ldg(grp + row_lo1)) : 0.0f;
                dw_hi0 = has_hi0 ? nc_e8m0_to_fp32_half(__ldg(grp + row_hi0)) : 0.0f;
                dw_hi1 = has_hi1 ? nc_e8m0_to_fp32_half(__ldg(grp + row_hi1)) : 0.0f;
            }
            const uint8_t* cols_data = grp + (size_t)dl;
            float grp_lo0 = 0.0f;
            float grp_lo1 = 0.0f;
            float grp_hi0 = 0.0f;
            float grp_hi1 = 0.0f;
            while (um != 0u) {
                const int c = __ffs((int)um) - 1;
                um &= (um - 1u);
                const float xv = __shfl_sync(0xffffffffu, my_x, c);
                uint32_t p16 = 0u;
                if (fast_full && aligned2) {
                    p16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(cols_data + (size_t)c * col_nb + byte_off));
                } else if (has_lo0) {
                    const uint8_t* cp = cols_data + (size_t)c * col_nb + byte_off;
                    p16 = (uint32_t)__ldg(cp);
                    if (has_lo1) {
                        p16 |= ((uint32_t)__ldg(cp + 1) << 8);
                    }
                }
                const int w4 = nc_mxfp4_packed4_to_i8x4(p16);
                grp_lo0 = fmaf((float)(int8_t)(w4 & 0xff), xv, grp_lo0);
                grp_hi0 = fmaf((float)(int8_t)((w4 >> 8) & 0xff), xv, grp_hi0);
                grp_lo1 = fmaf((float)(int8_t)((w4 >> 16) & 0xff), xv, grp_lo1);
                grp_hi1 = fmaf((float)(int8_t)((w4 >> 24) & 0xff), xv, grp_hi1);
            }
            tot_lo0 = fmaf(dw_lo0, grp_lo0, tot_lo0);
            tot_lo1 = fmaf(dw_lo1, grp_lo1, tot_lo1);
            tot_hi0 = fmaf(dw_hi0, grp_hi0, tot_hi0);
            tot_hi1 = fmaf(dw_hi1, grp_hi1, tot_hi1);
        }

        const int tile_row0 = t_n * 128;
        if (has_lo0) s_red[wid][row_lo0 - tile_row0] = tot_lo0;
        if (has_lo1) s_red[wid][row_lo1 - tile_row0] = tot_lo1;
        if (has_hi0) s_red[wid][row_hi0 - tile_row0] = tot_hi0;
        if (has_hi1) s_red[wid][row_hi1 - tile_row0] = tot_hi1;
        __syncthreads();

        const int out_row = tile_row0 + tid;
        if (out_row < dl) {
            float* dst = tmp_down + (size_t)h * (size_t)dl;
            dst[out_row] = (s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]) * wt;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void nc_moe_grouped4_mxfp4_col_sparse_down_body(
    const NcMoeGroup4Desc* __restrict__ descs,
    const float* __restrict__ mid_f32,
    const uint32_t* __restrict__ mid_mask,
    float* __restrict__ tmp_down,
    float s_red[2][128],
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    if (n_descs <= 0 || dl <= 0 || fe <= 0 || (fe & 31) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nb_cols = fe >> 5;
    const int n_full_r32 = dl >> 5;
    const int rem_r = dl & 31;
    const int full_rows = n_full_r32 << 5;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);
    const size_t group_bytes = (size_t)dl + 32u * col_nb;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const NcMoeGroup4Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        if (m_cnt <= 0 || m_cnt > 4) {
            continue;
        }
        const int mb = __ldg(&dp->mid_base);
        const uint8_t* W_col = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr));

        switch (m_cnt) {
            case 1:
                nc_moe_grouped_col_sparse_down_tile4<1>(dp, W_col, mid_f32, mid_mask, tmp_down, s_red, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane);
                break;
            case 2:
                nc_moe_grouped_col_sparse_down_tile4<2>(dp, W_col, mid_f32, mid_mask, tmp_down, s_red, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane);
                break;
            case 3:
                nc_moe_grouped_col_sparse_down_tile4<3>(dp, W_col, mid_f32, mid_mask, tmp_down, s_red, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane);
                break;
            default:
                nc_moe_grouped_col_sparse_down_tile4<4>(dp, W_col, mid_f32, mid_mask, tmp_down, s_red, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane);
                break;
        }
    }
}

__global__ void __launch_bounds__(64, 8) k_nc_moe_grouped4_mxfp4_col_sparse_down(
    const NcMoeGroup4Desc* __restrict__ descs,
    const float* __restrict__ mid_f32,
    const uint32_t* __restrict__ mid_mask,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    __shared__ float s_red[2][128];
    nc_moe_grouped4_mxfp4_col_sparse_down_body(descs, mid_f32, mid_mask, tmp_down, s_red, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(64, 8) k_nc_moe_grouped4_mxfp4_col_sparse_down_devcount(
    const NcMoeGroup4Desc* __restrict__ descs,
    const float* __restrict__ mid_f32,
    const uint32_t* __restrict__ mid_mask,
    float* __restrict__ tmp_down,
    const int32_t* __restrict__ d_n_descs,
    int top_k,
    int dl,
    int fe
) {
    __shared__ float s_red[2][128];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped4_mxfp4_col_sparse_down_body(descs, mid_f32, mid_mask, tmp_down, s_red, n_descs, top_k, dl, fe);
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_col_sparse_down_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const float* __restrict__ mid_f32,
    const uint32_t* __restrict__ mid_mask,
    float* __restrict__ tmp_down,
    float s_red[2][128],
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    if (n_descs <= 0 || dl <= 0 || fe <= 0 || (fe & 31) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int local_rblk = tid >> 4;
    const int i = tid & 15;
    const int nb_cols = fe >> 5;
    const int n_full_r32 = dl >> 5;
    const int rem_r = dl & 31;
    const int full_rows = n_full_r32 << 5;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);
    const size_t group_bytes = (size_t)dl + 32u * col_nb;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        if (m_cnt <= 0 || m_cnt > 8) {
            continue;
        }
        const int mb = __ldg(&dp->mid_base);
        const uint8_t* W_col = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr));

        if (m_cnt <= 4) {
            switch (m_cnt) {
                case 1:
                    nc_moe_grouped_col_sparse_down_tile4<1>(dp, W_col, mid_f32, mid_mask, tmp_down, s_red, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane);
                    break;
                case 2:
                    nc_moe_grouped_col_sparse_down_tile4<2>(dp, W_col, mid_f32, mid_mask, tmp_down, s_red, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane);
                    break;
                case 3:
                    nc_moe_grouped_col_sparse_down_tile4<3>(dp, W_col, mid_f32, mid_mask, tmp_down, s_red, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane);
                    break;
                default:
                    nc_moe_grouped_col_sparse_down_tile4<4>(dp, W_col, mid_f32, mid_mask, tmp_down, s_red, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane);
                    break;
            }
            continue;
        }

        const int r_blk = t_n * 4 + local_rblk;
        int row_lo = 0;
        int row_hi = 0;
        bool has_lo = false;
        bool has_hi = false;
        size_t byte_off = 0u;
        if (r_blk < n_full_r32) {
            row_lo = r_blk * 32 + i;
            row_hi = row_lo + 16;
            byte_off = (size_t)r_blk * 16u + (size_t)i;
            has_lo = true;
            has_hi = true;
        } else if (r_blk == n_full_r32 && rem_r > 0) {
            const int n_pairs = (rem_r + 1) >> 1;
            if (i < n_pairs) {
                row_lo = full_rows + i * 2;
                row_hi = row_lo + 1;
                byte_off = (size_t)n_full_r32 * 16u + (size_t)i;
                has_lo = true;
                has_hi = (row_hi < dl);
            }
        }

        switch (m_cnt) {
            case 5:
                nc_moe_grouped_col_sparse_down_tile<5>(dp, W_col, mid_f32, mid_mask, tmp_down, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            case 6:
                nc_moe_grouped_col_sparse_down_tile<6>(dp, W_col, mid_f32, mid_mask, tmp_down, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            case 7:
                nc_moe_grouped_col_sparse_down_tile<7>(dp, W_col, mid_f32, mid_mask, tmp_down, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            default:
                nc_moe_grouped_col_sparse_down_tile<8>(dp, W_col, mid_f32, mid_mask, tmp_down, mb, top_k, dl, fe, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
        }
    }
}

__global__ void __launch_bounds__(64, 4) k_nc_moe_grouped8_mxfp4_col_sparse_down(
    const NcMoeGroup8Desc* __restrict__ descs,
    const float* __restrict__ mid_f32,
    const uint32_t* __restrict__ mid_mask,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    __shared__ float s_red[2][128];
    nc_moe_grouped8_mxfp4_col_sparse_down_body(descs, mid_f32, mid_mask, tmp_down, s_red, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(64, 4) k_nc_moe_grouped8_mxfp4_col_sparse_down_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const float* __restrict__ mid_f32,
    const uint32_t* __restrict__ mid_mask,
    float* __restrict__ tmp_down,
    const int32_t* __restrict__ d_n_descs,
    int top_k,
    int dl,
    int fe
) {
    __shared__ float s_red[2][128];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_col_sparse_down_body(descs, mid_f32, mid_mask, tmp_down, s_red, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(64, 4) k_nc_moe_grouped8_mxfp4_col_down_q8_det(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    if (n_descs <= 0 || dl <= 0 || fe <= 0 || (fe & 31) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int local_rblk = tid >> 4;
    const int i = tid & 15;
    const int nb_cols = fe >> 5;
    const int n_full_r32 = dl >> 5;
    const int rem_r = dl & 31;
    const int full_rows = n_full_r32 << 5;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);
    const size_t group_bytes = (size_t)dl + 32u * col_nb;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int r_blk = t_n * 4 + local_rblk;

        int row_lo = 0;
        int row_hi = 0;
        bool has_lo = false;
        bool has_hi = false;
        size_t byte_off = 0u;
        if (r_blk < n_full_r32) {
            row_lo = r_blk * 32 + i;
            row_hi = row_lo + 16;
            byte_off = (size_t)r_blk * 16u + (size_t)i;
            has_lo = true;
            has_hi = true;
        } else if (r_blk == n_full_r32 && rem_r > 0) {
            const int n_pairs = (rem_r + 1) >> 1;
            if (i < n_pairs) {
                row_lo = full_rows + i * 2;
                row_hi = row_lo + 1;
                byte_off = (size_t)n_full_r32 * 16u + (size_t)i;
                has_lo = true;
                has_hi = (row_hi < dl);
            }
        }

        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        if (m_cnt <= 0 || m_cnt > 8) {
            continue;
        }
        const int mb = __ldg(&dp->mid_base);
        const uint8_t* W_col = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr));

        switch (m_cnt) {
            case 1:
                nc_moe_grouped8_col_down_q8_tile<1>(dp, W_col, mid_base, tmp_down, mb, top_k, dl, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            case 2:
                nc_moe_grouped8_col_down_q8_tile<2>(dp, W_col, mid_base, tmp_down, mb, top_k, dl, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            case 3:
                nc_moe_grouped8_col_down_q8_tile<3>(dp, W_col, mid_base, tmp_down, mb, top_k, dl, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            case 4:
                nc_moe_grouped8_col_down_q8_tile<4>(dp, W_col, mid_base, tmp_down, mb, top_k, dl, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            case 5:
                nc_moe_grouped8_col_down_q8_tile<5>(dp, W_col, mid_base, tmp_down, mb, top_k, dl, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            case 6:
                nc_moe_grouped8_col_down_q8_tile<6>(dp, W_col, mid_base, tmp_down, mb, top_k, dl, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            case 7:
                nc_moe_grouped8_col_down_q8_tile<7>(dp, W_col, mid_base, tmp_down, mb, top_k, dl, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
            default:
                nc_moe_grouped8_col_down_q8_tile<8>(dp, W_col, mid_base, tmp_down, mb, top_k, dl, nb_cols, col_nb, group_bytes, row_lo, row_hi, has_lo, has_hi, byte_off, lane);
                break;
        }
    }
}

__global__ void __launch_bounds__(64, 8) k_nc_moe_coexec_col_sparse_down_det(
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ mid_f32,
    const uint32_t* __restrict__ mid_mask,
    const float* __restrict__ weights,
    const int32_t* __restrict__ out_tok_ids,
    float* __restrict__ y_lat,
    int m_cnt,
    int dl,
    int fe,
    int add_to_dst
) {
    __shared__ float s_red[2][128];
    if (m_cnt <= 0 || dl <= 0 || fe <= 0 || (fe & 31) != 0) {
        return;
    }
    const int m0 = (int)blockIdx.y * 4;
    if (m0 >= m_cnt) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int t_n = (int)blockIdx.x;
    const int nb_cols = fe >> 5;
    const int n_full_r32 = dl >> 5;
    const int rem_r = dl & 31;
    const int full_rows = n_full_r32 << 5;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);
    const size_t group_bytes = (size_t)dl + 32u * col_nb;

    const int mc = min(4, m_cnt - m0);
    switch (mc) {
        case 1:
            nc_moe_coexec_col_sparse_down_chunk<1>(W_col, mid_f32, mid_mask, weights, out_tok_ids, y_lat, s_red, m0, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane, add_to_dst);
            break;
        case 2:
            nc_moe_coexec_col_sparse_down_chunk<2>(W_col, mid_f32, mid_mask, weights, out_tok_ids, y_lat, s_red, m0, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane, add_to_dst);
            break;
        case 3:
            nc_moe_coexec_col_sparse_down_chunk<3>(W_col, mid_f32, mid_mask, weights, out_tok_ids, y_lat, s_red, m0, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane, add_to_dst);
            break;
        default:
            nc_moe_coexec_col_sparse_down_chunk<4>(W_col, mid_f32, mid_mask, weights, out_tok_ids, y_lat, s_red, m0, dl, fe, nb_cols, col_nb, group_bytes, t_n, n_full_r32, rem_r, full_rows, wid, lane, add_to_dst);
            break;
    }
}

}
