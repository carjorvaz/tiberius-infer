__device__ __forceinline__ uint32_t load_u32_a2_any(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
}

__device__ __forceinline__ int sk_soa8_sb_bytes_dyn(int code) {
    return (code == 3) ? 816
         : (code == 4) ? 1072
         : (code == 5) ? 1328
         : (code == 6) ? 1584
         : 2096;
}

template <int CODE>
__device__ __forceinline__ void sk_repack_sb_soa8_q(
    const uint8_t* r0,
    const uint8_t* r1,
    const uint8_t* r2,
    const uint8_t* r3,
    uint8_t* dst_sb,
    int q,
    int lane
) {
    if (lane == 0) {
        const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                           | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
        const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                           | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
        reinterpret_cast<uint2*>(dst_sb)[q] = make_uint2(d01, d23);
    }
    if (lane < 4) {
        const uint32_t sc4 = (uint32_t)r0[2 + lane]
                           | ((uint32_t)r1[2 + lane] << 8)
                           | ((uint32_t)r2[2 + lane] << 16)
                           | ((uint32_t)r3[2 + lane] << 24);
        reinterpret_cast<uint32_t*>(dst_sb + 16 + q * 16)[lane] = sc4;
    }
    const uint8_t* p0 = r0 + 6;
    const uint8_t* p1 = r1 + 6;
    const uint8_t* p2 = r2 + 6;
    const uint8_t* p3 = r3 + 6;
    if (CODE == 8) {
        const int off = lane * 8;
        reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2) * 512)[lane] = make_uint4(
            load_u32_a2_any(p0 + off),
            load_u32_a2_any(p0 + off + 4),
            load_u32_a2_any(p1 + off),
            load_u32_a2_any(p1 + off + 4)
        );
        reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2 + 1) * 512)[lane] = make_uint4(
            load_u32_a2_any(p2 + off),
            load_u32_a2_any(p2 + off + 4),
            load_u32_a2_any(p3 + off),
            load_u32_a2_any(p3 + off + 4)
        );
    } else if (CODE == 3) {
        const int off = lane * 2;
        const uint32_t q01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(p0 + off))
                           | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p1 + off)) << 16);
        const uint32_t q23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(p2 + off))
                           | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p3 + off)) << 16);
        reinterpret_cast<uint2*>(dst_sb + 48 + q * 256)[lane] = make_uint2(q01, q23);
        const uint32_t hb4 = (uint32_t)p0[64 + lane]
                           | ((uint32_t)p1[64 + lane] << 8)
                           | ((uint32_t)p2[64 + lane] << 16)
                           | ((uint32_t)p3[64 + lane] << 24);
        reinterpret_cast<uint32_t*>(dst_sb + 560 + q * 128)[lane] = hb4;
    } else {
        const int off = lane * 4;
        reinterpret_cast<uint4*>(dst_sb + 48 + q * 512)[lane] = make_uint4(
            load_u32_a2_any(p0 + off),
            load_u32_a2_any(p1 + off),
            load_u32_a2_any(p2 + off),
            load_u32_a2_any(p3 + off)
        );
        if (CODE == 5) {
            const uint32_t hb4 = (uint32_t)p0[128 + lane]
                               | ((uint32_t)p1[128 + lane] << 8)
                               | ((uint32_t)p2[128 + lane] << 16)
                               | ((uint32_t)p3[128 + lane] << 24);
            reinterpret_cast<uint32_t*>(dst_sb + 1072 + q * 128)[lane] = hb4;
        } else if (CODE == 6) {
            const int hoff = 128 + lane * 2;
            const uint32_t h01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(p0 + hoff))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p1 + hoff)) << 16);
            const uint32_t h23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(p2 + hoff))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p3 + hoff)) << 16);
            reinterpret_cast<uint2*>(dst_sb + 1072 + q * 256)[lane] = make_uint2(h01, h23);
        }
    }
}

__device__ __forceinline__ void sk_repack_sb_soa8_q_dyn(
    int code_id,
    const uint8_t* r0,
    const uint8_t* r1,
    const uint8_t* r2,
    const uint8_t* r3,
    uint8_t* dst_sb,
    int q,
    int lane
) {
    if (code_id == 4) {
        sk_repack_sb_soa8_q<4>(r0, r1, r2, r3, dst_sb, q, lane);
    } else if (code_id == 5) {
        sk_repack_sb_soa8_q<5>(r0, r1, r2, r3, dst_sb, q, lane);
    } else if (code_id == 6) {
        sk_repack_sb_soa8_q<6>(r0, r1, r2, r3, dst_sb, q, lane);
    } else if (code_id == 3) {
        sk_repack_sb_soa8_q<3>(r0, r1, r2, r3, dst_sb, q, lane);
    } else {
        sk_repack_sb_soa8_q<8>(r0, r1, r2, r3, dst_sb, q, lane);
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void k_repack_sk_soa8_oop(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K,
    int code_id
) {
    const int tile = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int n_sb = K >> 8;
    if (tile >= (N >> 3) || s >= n_sb) return;
    const int q = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int sb_bytes = sk_soa8_sb_bytes_dyn(code_id) >> 3;
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const size_t tile_bytes = (size_t)8 * row_bytes;
    const uint8_t* s_tile = src + (size_t)tile * tile_bytes + (size_t)s * sb_bytes;
    const uint8_t* r0 = s_tile + (size_t)(q * 4 + 0) * row_bytes;
    const uint8_t* r1 = r0 + row_bytes;
    const uint8_t* r2 = r1 + row_bytes;
    const uint8_t* r3 = r2 + row_bytes;
    uint8_t* dst_sb = dst + (size_t)tile * tile_bytes + (size_t)s * (size_t)(sb_bytes * 8);
    sk_repack_sb_soa8_q_dyn(code_id, r0, r1, r2, r3, dst_sb, q, lane);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_repack_sk_soa8_inplace(
    uint8_t* __restrict__ W,
    int N,
    int K,
    int code_id
) {
    __shared__ uint4 s_tile[786];
    const int tile = (int)blockIdx.x;
    const int n_sb = K >> 8;
    if (tile >= (N >> 3) || n_sb > 6) return;
    const int sb_bytes = sk_soa8_sb_bytes_dyn(code_id) >> 3;
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const size_t tile_bytes = (size_t)8 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * tile_bytes;

    const int n_u4 = (int)(tile_bytes >> 4);
    uint4* g_u4 = reinterpret_cast<uint4*>(tile_ptr);
    for (int i = (int)threadIdx.x; i < n_u4; i += 128) {
        s_tile[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* s_raw = reinterpret_cast<const uint8_t*>(s_tile);
    const int total_q = n_sb * 2;
    for (int sq = warp; sq < total_q; sq += 4) {
        const int s = sq >> 1;
        const int q = sq & 1;
        const uint8_t* sb_base = s_raw + (size_t)s * sb_bytes;
        const uint8_t* r0 = sb_base + (size_t)(q * 4 + 0) * row_bytes;
        const uint8_t* r1 = r0 + row_bytes;
        const uint8_t* r2 = r1 + row_bytes;
        const uint8_t* r3 = r2 + row_bytes;
        uint8_t* dst_sb = tile_ptr + (size_t)s * (size_t)(sb_bytes * 8);
        sk_repack_sb_soa8_q_dyn(code_id, r0, r1, r2, r3, dst_sb, q, lane);
    }
}

__device__ __forceinline__ void unpack_nib4_to_w(uint32_t nib4, int& w_lo, int& w_hi) {
    const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
    const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
    w_lo = (int)__byte_perm(lo_nib, hi_nib, 0x5140u);
    w_hi = (int)__byte_perm(lo_nib, hi_nib, 0x7362u);
}

__device__ __forceinline__ void apply_s5k_hb(uint32_t hm, int& w_lo, int& w_hi) {
    w_lo |= (int)(((hm << 4) & 0x00000010u)
                | ((hm << 11) & 0x00001000u)
                | ((hm << 18) & 0x00100000u)
                | ((hm << 25) & 0x10000000u));
    w_hi |= (int)((hm & 0x00000010u)
                | ((hm << 7) & 0x00001000u)
                | ((hm << 14) & 0x00100000u)
                | ((hm << 21) & 0x10000000u));
}

__device__ __forceinline__ void apply_s6k_hi2(uint32_t hi2, int& w_lo, int& w_hi) {
    const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
    const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
    w_lo |= (int)__byte_perm(ha, hb, 0x6420u);
    w_hi |= (int)__byte_perm(ha, hb, 0x7531u);
}

__device__ __forceinline__ void unpack_s3k_to_w(uint32_t x, uint32_t hm, int& w_lo, int& w_hi) {
    const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
    const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
    uint32_t lo = __byte_perm(a, b, 0x6420u);
    uint32_t hi = __byte_perm(a, b, 0x7531u);
    lo |= ((hm << 2) & 0x00000004u)
        | ((hm << 9) & 0x00000400u)
        | ((hm << 16) & 0x00040000u)
        | ((hm << 23) & 0x04000000u);
    hi |= ((hm >> 2) & 0x00000004u)
        | ((hm << 5) & 0x00000400u)
        | ((hm << 12) & 0x00040000u)
        | ((hm << 19) & 0x04000000u);
    w_lo = (int)lo;
    w_hi = (int)hi;
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_load_4rows(
    const uint8_t* __restrict__ sb,
    int q,
    int g,
    int lane,
    int w_lo[4],
    int w_hi[4],
    float eff[4]
) {
    const uint2 dh4 = __ldg(reinterpret_cast<const uint2*>(sb) + q);
    const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&dh4.x));
    const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&dh4.y));
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 16 + q * 16) + g);
    eff[0] = d01.x * ((float)(sc4 & 0xFFu) * (1.0f / 255.0f));
    eff[1] = d01.y * ((float)((sc4 >> 8) & 0xFFu) * (1.0f / 255.0f));
    eff[2] = d23.x * ((float)((sc4 >> 16) & 0xFFu) * (1.0f / 255.0f));
    eff[3] = d23.y * ((float)(sc4 >> 24) * (1.0f / 255.0f));

    if (CODE == 8) {
        const uint4 u01 = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2) * 512) + lane);
        const uint4 u23 = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2 + 1) * 512) + lane);
        w_lo[0] = (int)u01.x; w_hi[0] = (int)u01.y;
        w_lo[1] = (int)u01.z; w_hi[1] = (int)u01.w;
        w_lo[2] = (int)u23.x; w_hi[2] = (int)u23.y;
        w_lo[3] = (int)u23.z; w_hi[3] = (int)u23.w;
    } else if (CODE == 3) {
        const uint2 q4 = __ldg(reinterpret_cast<const uint2*>(sb + 48 + q * 256) + lane);
        const uint32_t hb4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 560 + q * 128) + lane);
        unpack_s3k_to_w(q4.x & 0xFFFFu, hb4 & 0xFFu, w_lo[0], w_hi[0]);
        unpack_s3k_to_w(q4.x >> 16, (hb4 >> 8) & 0xFFu, w_lo[1], w_hi[1]);
        unpack_s3k_to_w(q4.y & 0xFFFFu, (hb4 >> 16) & 0xFFu, w_lo[2], w_hi[2]);
        unpack_s3k_to_w(q4.y >> 16, hb4 >> 24, w_lo[3], w_hi[3]);
    } else {
        const uint4 n4 = __ldg(reinterpret_cast<const uint4*>(sb + 48 + q * 512) + lane);
        unpack_nib4_to_w(n4.x, w_lo[0], w_hi[0]);
        unpack_nib4_to_w(n4.y, w_lo[1], w_hi[1]);
        unpack_nib4_to_w(n4.z, w_lo[2], w_hi[2]);
        unpack_nib4_to_w(n4.w, w_lo[3], w_hi[3]);
        if (CODE == 5) {
            const uint32_t hb4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 1072 + q * 128) + lane);
            apply_s5k_hb(hb4 & 0xFFu, w_lo[0], w_hi[0]);
            apply_s5k_hb((hb4 >> 8) & 0xFFu, w_lo[1], w_hi[1]);
            apply_s5k_hb((hb4 >> 16) & 0xFFu, w_lo[2], w_hi[2]);
            apply_s5k_hb(hb4 >> 24, w_lo[3], w_hi[3]);
        } else if (CODE == 6) {
            const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(sb + 1072 + q * 256) + lane);
            apply_s6k_hi2(h4.x & 0xFFFFu, w_lo[0], w_hi[0]);
            apply_s6k_hi2(h4.x >> 16, w_lo[1], w_hi[1]);
            apply_s6k_hi2(h4.y & 0xFFFFu, w_lo[2], w_hi[2]);
            apply_s6k_hi2(h4.y >> 16, w_lo[3], w_hi[3]);
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_load_2rows(
    const uint8_t* __restrict__ sb,
    int q,
    int half,
    int g,
    int lane,
    int& w0_lo,
    int& w0_hi,
    int& w1_lo,
    int& w1_hi,
    float& eff0,
    float& eff1
) {
    const uint32_t dh2 = __ldg(reinterpret_cast<const uint32_t*>(sb) + q * 2 + half);
    const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&dh2));
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 16 + q * 16) + g);
    const uint32_t sc2 = (half == 0) ? sc4 : (sc4 >> 16);
    eff0 = d01.x * ((float)(sc2 & 0xFFu) * (1.0f / 255.0f));
    eff1 = d01.y * ((float)((sc2 >> 8) & 0xFFu) * (1.0f / 255.0f));

    if (CODE == 8) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2 + half) * 512) + lane);
        w0_lo = (int)u.x; w0_hi = (int)u.y;
        w1_lo = (int)u.z; w1_hi = (int)u.w;
    } else if (CODE == 3) {
        const uint2 q4 = __ldg(reinterpret_cast<const uint2*>(sb + 48 + q * 256) + lane);
        const uint32_t q2 = (half == 0) ? q4.x : q4.y;
        const uint32_t hb4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 560 + q * 128) + lane);
        const uint32_t hb2 = (half == 0) ? hb4 : (hb4 >> 16);
        unpack_s3k_to_w(q2 & 0xFFFFu, hb2 & 0xFFu, w0_lo, w0_hi);
        unpack_s3k_to_w(q2 >> 16, (hb2 >> 8) & 0xFFu, w1_lo, w1_hi);
    } else {
        const uint2 n2 = __ldg(reinterpret_cast<const uint2*>(sb + 48 + q * 512) + lane * 2 + half);
        unpack_nib4_to_w(n2.x, w0_lo, w0_hi);
        unpack_nib4_to_w(n2.y, w1_lo, w1_hi);
        if (CODE == 5) {
            const uint32_t hb4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 1072 + q * 128) + lane);
            const uint32_t hb2 = (half == 0) ? hb4 : (hb4 >> 16);
            apply_s5k_hb(hb2 & 0xFFu, w0_lo, w0_hi);
            apply_s5k_hb((hb2 >> 8) & 0xFFu, w1_lo, w1_hi);
        } else if (CODE == 6) {
            const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(sb + 1072 + q * 256) + lane);
            const uint32_t h2 = (half == 0) ? h4.x : h4.y;
            apply_s6k_hi2(h2 & 0xFFFFu, w0_lo, w0_hi);
            apply_s6k_hi2(h2 >> 16, w1_lo, w1_hi);
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_soa8_accum_4rows_p(
    const int w_lo[4],
    const int w_hi[4],
    const float eff[4],
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[M_CAP],
    float acc1[M_CAP],
    float acc2[M_CAP],
    float acc3[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
    const int n_m = (M_EXACT > 0) ? M_EXACT : M;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < n_m) {
            const int x_row = INDIRECT
                ? (int)((m < 4) ? ((tok_lo >> (m * 8)) & 0xFFu) : ((tok_hi >> ((m - 4) * 8)) & 0xFFu))
                : (m + (int)tok_lo);
            const float4 ds = __ldg(ds4 + (size_t)x_row * nb + b);
            const size_t x_idx = (size_t)x_row * k8_stride + x_off;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w_lo[0], x12.z, dp4a_s32(w_hi[0], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[0], x12.x, dp4a_s32(w_hi[0], x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w_lo[1], x12.z, dp4a_s32(w_hi[1], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[1], x12.x, dp4a_s32(w_hi[1], x12.y, 0)));
                const float t2 = fmaf(ds.y, (float)dp4a_s32(w_lo[2], x12.z, dp4a_s32(w_hi[2], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[2], x12.x, dp4a_s32(w_hi[2], x12.y, 0)));
                const float t3 = fmaf(ds.y, (float)dp4a_s32(w_lo[3], x12.z, dp4a_s32(w_hi[3], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[3], x12.x, dp4a_s32(w_hi[3], x12.y, 0)));
                acc0[m] = fmaf(eff[0], t0, acc0[m]);
                acc1[m] = fmaf(eff[1], t1, acc1[m]);
                acc2[m] = fmaf(eff[2], t2, acc2[m]);
                acc3[m] = fmaf(eff[3], t3, acc3[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w_lo[0], x1.x, dp4a_s32(w_hi[0], x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w_lo[1], x1.x, dp4a_s32(w_hi[1], x1.y, 0));
                const float d2 = ds.x * (float)dp4a_s32(w_lo[2], x1.x, dp4a_s32(w_hi[2], x1.y, 0));
                const float d3 = ds.x * (float)dp4a_s32(w_lo[3], x1.x, dp4a_s32(w_hi[3], x1.y, 0));
                acc0[m] = fmaf(eff[0], d0, acc0[m]);
                acc1[m] = fmaf(eff[1], d1, acc1[m]);
                acc2[m] = fmaf(eff[2], d2, acc2[m]);
                acc3[m] = fmaf(eff[3], d3, acc3[m]);
            }
            if (CODE != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff[0], neg_s, acc0[m]);
                acc1[m] = fmaf(eff[1], neg_s, acc1[m]);
                acc2[m] = fmaf(eff[2], neg_s, acc2[m]);
                acc3[m] = fmaf(eff[3], neg_s, acc3[m]);
            }
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_soa8_accum_2rows_p(
    int w0_lo, int w0_hi, float eff0,
    int w1_lo, int w1_hi, float eff1,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[M_CAP],
    float acc1[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
    const int n_m = (M_EXACT > 0) ? M_EXACT : M;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < n_m) {
            const int x_row = INDIRECT
                ? (int)((m < 4) ? ((tok_lo >> (m * 8)) & 0xFFu) : ((tok_hi >> ((m - 4) * 8)) & 0xFFu))
                : (m + (int)tok_lo);
            const float4 ds = __ldg(ds4 + (size_t)x_row * nb + b);
            const size_t x_idx = (size_t)x_row * k8_stride + x_off;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w0_lo, x12.z, dp4a_s32(w0_hi, x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w0_lo, x12.x, dp4a_s32(w0_hi, x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w1_lo, x12.z, dp4a_s32(w1_hi, x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w1_lo, x12.x, dp4a_s32(w1_hi, x12.y, 0)));
                acc0[m] = fmaf(eff0, t0, acc0[m]);
                acc1[m] = fmaf(eff1, t1, acc1[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w0_lo, x1.x, dp4a_s32(w0_hi, x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w1_lo, x1.x, dp4a_s32(w1_hi, x1.y, 0));
                acc0[m] = fmaf(eff0, d0, acc0[m]);
                acc1[m] = fmaf(eff1, d1, acc1[m]);
            }
            if (CODE != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff0, neg_s, acc0[m]);
                acc1[m] = fmaf(eff1, neg_s, acc1[m]);
            }
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_r4_core(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q
) {
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    for (int s = 0; s < n_sb; ++s) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                *reinterpret_cast<float4*>(Y + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
            }
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_r4_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int g_half = (int)blockIdx.x * 4 + warp;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (M == 1) sk_soa8_r4_core<CODE, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (M == 4) sk_soa8_r4_core<CODE, 4, 4, true>(W, q12, ds4, Y, N, K, 4, tile, q);
        else if (M == 2) sk_soa8_r4_core<CODE, 2, 2, true>(W, q12, ds4, Y, N, K, 2, tile, q);
        else if (M == 3) sk_soa8_r4_core<CODE, 3, 3, true>(W, q12, ds4, Y, N, K, 3, tile, q);
        else sk_soa8_r4_core<CODE, 0, 4, true>(W, q12, ds4, Y, N, K, M, tile, q);
    } else {
        if (M == 1) sk_soa8_r4_core<CODE, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (M == 4) sk_soa8_r4_core<CODE, 4, 4, false>(W, q12, ds4, Y, N, K, 4, tile, q);
        else if (M == 2) sk_soa8_r4_core<CODE, 2, 2, false>(W, q12, ds4, Y, N, K, 2, tile, q);
        else if (M == 3) sk_soa8_r4_core<CODE, 3, 3, false>(W, q12, ds4, Y, N, K, 3, tile, q);
        else sk_soa8_r4_core<CODE, 0, 4, false>(W, q12, ds4, Y, N, K, M, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_r2_core(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q,
    int half
) {
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int s = 0; s < n_sb; ++s) {
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_soa8_load_2rows<CODE>(
            tile_ptr + (size_t)s * sb8_bytes, q, half, g, lane,
            w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1
        );
        sk_soa8_accum_2rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

    const int row0 = tile * 8 + q * 4 + half * 2;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                *reinterpret_cast<float2*>(Y + (size_t)m * N + row0) = make_float2(v0, v1);
            }
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_r2_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int g_pair = (int)blockIdx.x * 4 + warp;
    const int tile = g_pair >> 2;
    const int q = (g_pair >> 1) & 1;
    const int half = g_pair & 1;
    if (g_pair * 2 + 1 >= N) return;
    if (hi) {
        if (M == 8) sk_soa8_r2_core<CODE, 8, 8, true>(W, q12, ds4, Y, N, K, 8, tile, q, half);
        else if (M == 6) sk_soa8_r2_core<CODE, 6, 6, true>(W, q12, ds4, Y, N, K, 6, tile, q, half);
        else if (M == 5) sk_soa8_r2_core<CODE, 5, 5, true>(W, q12, ds4, Y, N, K, 5, tile, q, half);
        else if (M == 7) sk_soa8_r2_core<CODE, 7, 7, true>(W, q12, ds4, Y, N, K, 7, tile, q, half);
        else if (M == 4) sk_soa8_r2_core<CODE, 4, 4, true>(W, q12, ds4, Y, N, K, 4, tile, q, half);
        else sk_soa8_r2_core<CODE, 0, 8, true>(W, q12, ds4, Y, N, K, M, tile, q, half);
    } else {
        if (M == 8) sk_soa8_r2_core<CODE, 8, 8, false>(W, q12, ds4, Y, N, K, 8, tile, q, half);
        else if (M == 6) sk_soa8_r2_core<CODE, 6, 6, false>(W, q12, ds4, Y, N, K, 6, tile, q, half);
        else if (M == 5) sk_soa8_r2_core<CODE, 5, 5, false>(W, q12, ds4, Y, N, K, 5, tile, q, half);
        else if (M == 7) sk_soa8_r2_core<CODE, 7, 7, false>(W, q12, ds4, Y, N, K, 7, tile, q, half);
        else if (M == 4) sk_soa8_r2_core<CODE, 4, 4, false>(W, q12, ds4, Y, N, K, 4, tile, q, half);
        else sk_soa8_r2_core<CODE, 0, 8, false>(W, q12, ds4, Y, N, K, M, tile, q, half);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int CODE, bool HI>
__device__ __forceinline__ void sk_soa8_m1_sk3_core(
    float sh[2][3][4],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int tile
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int q = (warp >= 3) ? 1 : 0;
    const int w3 = warp - q * 3;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float a0[1] = {0.0f}, a1[1] = {0.0f}, a2[1] = {0.0f}, a3[1] = {0.0f};
    for (int s = w3; s < n_sb; s += 3) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, 1, 1, HI, false>(
            w_lo, w_hi, eff, q12, ds4, a0, a1, a2, a3,
            s, g, l, nb, k8_stride, 1, half_bias, 0u, 0u
        );
    }

    float v0 = a0[0], v1 = a1[0], v2 = a2[0], v3 = a3[0];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
    }
    if (lane == 0) {
        sh[q][w3][0] = v0;
        sh[q][w3][1] = v1;
        sh[q][w3][2] = v2;
        sh[q][w3][3] = v3;
    }
    __syncthreads();
    if (w3 == 0 && lane == 0) {
        const int row0 = tile * 8 + q * 4;
        if (row0 + 3 < N) {
            *reinterpret_cast<float4*>(Y + row0) = make_float4(
                sh[q][0][0] + sh[q][1][0] + sh[q][2][0],
                sh[q][0][1] + sh[q][1][1] + sh[q][2][1],
                sh[q][0][2] + sh[q][1][2] + sh[q][2][2],
                sh[q][0][3] + sh[q][1][3] + sh[q][2][3]
            );
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_m1_sk3_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int hi
) {
    __shared__ float sh[2][3][4];
    const int tile = (int)blockIdx.x;
    if (tile * 8 >= N) return;
    if (hi) sk_soa8_m1_sk3_core<CODE, true>(sh, W, q12, ds4, Y, N, K, tile);
    else sk_soa8_m1_sk3_core<CODE, false>(sh, W, q12, ds4, Y, N, K, tile);
}

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s3k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<3>(W, q12, ds4, Y, N, K, hi); }

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s4k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<4>(W, q12, ds4, Y, N, K, hi); }

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s5k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<5>(W, q12, ds4, Y, N, K, hi); }

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s6k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<6>(W, q12, ds4, Y, N, K, hi); }

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s8k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<8>(W, q12, ds4, Y, N, K, hi); }

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_sk4_core(
    float sh[4][4][4],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
                sh[warp][2][m] = v2;
                sh[warp][3][m] = v3;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        const int r = lane >> 2;
        const int m = lane & 3;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            const int row0 = tile * 8 + q * 4;
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_sk4_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][4];
    const int g_half = (int)blockIdx.x;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (M == 1) sk_soa8_sk4_core<CODE, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (M == 4) sk_soa8_sk4_core<CODE, 4, 4, true>(sh, W, q12, ds4, Y, N, K, 4, tile, q);
        else if (M == 2) sk_soa8_sk4_core<CODE, 2, 2, true>(sh, W, q12, ds4, Y, N, K, 2, tile, q);
        else if (M == 3) sk_soa8_sk4_core<CODE, 3, 3, true>(sh, W, q12, ds4, Y, N, K, 3, tile, q);
        else sk_soa8_sk4_core<CODE, 0, 4, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
    } else {
        if (M == 1) sk_soa8_sk4_core<CODE, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (M == 4) sk_soa8_sk4_core<CODE, 4, 4, false>(sh, W, q12, ds4, Y, N, K, 4, tile, q);
        else if (M == 2) sk_soa8_sk4_core<CODE, 2, 2, false>(sh, W, q12, ds4, Y, N, K, 2, tile, q);
        else if (M == 3) sk_soa8_sk4_core<CODE, 3, 3, false>(sh, W, q12, ds4, Y, N, K, 3, tile, q);
        else sk_soa8_sk4_core<CODE, 0, 4, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_sk4_r2_core(
    float sh[4][2][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q,
    int half
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_soa8_load_2rows<CODE>(
            tile_ptr + (size_t)s * sb8_bytes, q, half, g, lane,
            w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1
        );
        sk_soa8_accum_2rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            const int row0 = tile * 8 + q * 4 + half * 2;
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_sk4_r2_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][2][8];
    const int g_pair = (int)blockIdx.x;
    const int tile = g_pair >> 2;
    const int q = (g_pair >> 1) & 1;
    const int half = g_pair & 1;
    if (g_pair * 2 + 1 >= N) return;
    if (hi) {
        if (M == 8) sk_soa8_sk4_r2_core<CODE, 8, 8, true>(sh, W, q12, ds4, Y, N, K, 8, tile, q, half);
        else if (M == 6) sk_soa8_sk4_r2_core<CODE, 6, 6, true>(sh, W, q12, ds4, Y, N, K, 6, tile, q, half);
        else if (M == 5) sk_soa8_sk4_r2_core<CODE, 5, 5, true>(sh, W, q12, ds4, Y, N, K, 5, tile, q, half);
        else if (M == 7) sk_soa8_sk4_r2_core<CODE, 7, 7, true>(sh, W, q12, ds4, Y, N, K, 7, tile, q, half);
        else sk_soa8_sk4_r2_core<CODE, 0, 8, true>(sh, W, q12, ds4, Y, N, K, M, tile, q, half);
    } else {
        if (M == 8) sk_soa8_sk4_r2_core<CODE, 8, 8, false>(sh, W, q12, ds4, Y, N, K, 8, tile, q, half);
        else if (M == 6) sk_soa8_sk4_r2_core<CODE, 6, 6, false>(sh, W, q12, ds4, Y, N, K, 6, tile, q, half);
        else if (M == 5) sk_soa8_sk4_r2_core<CODE, 5, 5, false>(sh, W, q12, ds4, Y, N, K, 5, tile, q, half);
        else if (M == 7) sk_soa8_sk4_r2_core<CODE, 7, 7, false>(sh, W, q12, ds4, Y, N, K, 7, tile, q, half);
        else sk_soa8_sk4_r2_core<CODE, 0, 8, false>(sh, W, q12, ds4, Y, N, K, M, tile, q, half);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

