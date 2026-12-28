struct __align__(16) Dsv41CompactLogitsWireDevice {
    float max_logit;
    int32_t count;
    double sum_exp_all;
    int32_t ids[64];
    float vals[64];
};

struct __align__(8) Dsv41ArgmaxProbWireDevice {
    int32_t token_id;
    float max_logit;
    float top1_prob;
    uint32_t pad0;
    double sum_exp_all;
};

__device__ __forceinline__ bool dsv41_logit_better(float va, int ia, float vb, int ib) {
    return (va > vb) || ((va == vb) && (ia < ib));
}

__device__ __forceinline__ uint32_t dsv41_load_u32_a2(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}

template <int MT>
__device__ __forceinline__ void dsv41_shortlist_q5_k_row(
    const uint8_t* __restrict__ w_row,
    const block_q8_1_dsv* __restrict__ x_base,
    float* __restrict__ y_out,
    int m0, int idx, int n_sub, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        float d_sc0, d_sc1, dm_m0, dm_m1;
        q5k_unpack_scales_fast(hdr, j, &d_sc0, &d_sc1, &dm_m0, &dm_m1);

        const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + lane);
        const uint32_t qh_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + q8_off);
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j)) & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = x_base + (size_t)(m0 + m) * (size_t)nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc[m] = fmaf(d_sc0 * ds_lo.x, (float)dp_lo, fmaf(d_sc1 * ds_hi.x, (float)dp_hi, acc[m]));
            if (q8_off == 0) {
                acc[m] = fmaf(-dm_m0, ds_lo.y, fmaf(-dm_m1, ds_hi.y, acc[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_out[(size_t)(m0 + m) * (size_t)n_sub + (size_t)idx] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void dsv41_shortlist_q6_k_row(
    const uint8_t* __restrict__ w_row,
    const block_q8_1_dsv* __restrict__ x_base,
    float* __restrict__ y_out,
    int m0, int idx, int n_sub, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi_nib = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
        const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
        const float d_sc = d * (float)sc;
        const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
        const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
        const uint32_t ql0 = dsv41_load_u32_a2(ql);
        const uint32_t ql1 = dsv41_load_u32_a2(ql + 4);
        const uint32_t qh0 = dsv41_load_u32_a2(qh);
        const uint32_t qh1 = dsv41_load_u32_a2(qh + 4);
        const uint32_t u0 = ((is_hi_nib ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu)
            | (((qh0 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u1 = ((is_hi_nib ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu)
            | (((qh1 >> qh_sh) & 0x03030303u) << 4);
        const int w0 = (int)((u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u));
        const int w1 = (int)((u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = x_base + (size_t)(m0 + m) * (size_t)nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_out[(size_t)(m0 + m) * (size_t)n_sub + (size_t)idx] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void dsv41_shortlist_q8_0_row(
    const uint8_t* __restrict__ w_row,
    const block_q8_1_dsv* __restrict__ x_base,
    float* __restrict__ y_out,
    int m0, int idx, int n_sub, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const int w4 = (int)dsv41_load_u32_a2(blk + 2 + q_off * 4);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = x_base + (size_t)(m0 + m) * (size_t)nb + b;
            const float d_y = __ldg(&yb->ds.x);
            const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
            acc[m] = fmaf(d_w * d_y, (float)__dp4a(w4, y4, 0), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_out[(size_t)(m0 + m) * (size_t)n_sub + (size_t)idx] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void dsv41_shortlist_q8_0_soa_row(
    const uint8_t* __restrict__ W,
    const block_q8_1_dsv* __restrict__ x_base,
    float* __restrict__ y_out,
    int w_row, int m0, int idx, int n_sub, int vocab_full, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)vocab_full * (size_t)nb;
    const int4* qs_row4 = reinterpret_cast<const int4*>(W + (size_t)w_row * (size_t)nb * 32);
    const __half* d_row = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)w_row * (size_t)nb;
    const int b_off = lane >> 1;
    const int half_b = lane & 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 16) {
        const int4 w16 = __ldg(qs_row4 + b * 2 + half_b);
        const float d_w = __half2float(__ldg(d_row + b));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = x_base + (size_t)(m0 + m) * (size_t)nb + b;
            const float d_y = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp = __dp4a(
                w16.x, y_lo.x,
                __dp4a(w16.y, y_lo.y, __dp4a(w16.z, y_hi.x, __dp4a(w16.w, y_hi.y, 0)))
            );
            acc[m] = fmaf(d_w * d_y, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_out[(size_t)(m0 + m) * (size_t)n_sub + (size_t)idx] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void dsv41_shortlist_q4_k_row(
    const uint8_t* __restrict__ w_row,
    const block_q8_1_dsv* __restrict__ x_base,
    float* __restrict__ y_out,
    int m0, int idx, int n_sub, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        float d_sc0, d_sc1, dm_m0, dm_m1;
        q5k_unpack_scales_fast(hdr, j, &d_sc0, &d_sc1, &dm_m0, &dm_m1);

        const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);
        const int q4_lo = (int)(qs_q & 0x0f0f0f0fu);
        const int q4_hi = (int)((qs_q >> 4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = x_base + (size_t)(m0 + m) * (size_t)nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo = __dp4a(q4_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q4_hi, q8_hi, 0);
            acc[m] = fmaf(d_sc0 * ds_lo.x, (float)dp_lo, fmaf(d_sc1 * ds_hi.x, (float)dp_hi, acc[m]));
            if (q8_off == 0) {
                acc[m] = fmaf(-dm_m0, ds_lo.y, fmaf(-dm_m1, ds_hi.y, acc[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_out[(size_t)(m0 + m) * (size_t)n_sub + (size_t)idx] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void dsv41_shortlist_q4_0_row(
    const uint8_t* __restrict__ w_row,
    const block_q8_1_dsv* __restrict__ x_base,
    float* __restrict__ y_out,
    int m0, int idx, int n_sub, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int b_off = lane >> 2;
    const int sub = lane & 3;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 18;
        const float d_w = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint32_t qp = dsv41_load_u32_a2(blk + 2 + sub * 4);
        const int q_lo = (int)(qp & 0x0f0f0f0fu);
        const int q_hi = (int)((qp >> 4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = x_base + (size_t)(m0 + m) * (size_t)nb + b;
            const float2 ds = __ldg(&yb->ds);
            const int y_lo = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
            const int y_hi = __ldg(reinterpret_cast<const int*>(yb->qs) + 4 + sub);
            const int dp = __dp4a(q_lo, y_lo, __dp4a(q_hi, y_hi, 0));
            acc[m] = fmaf(d_w * ds.x, (float)dp, acc[m]);
            if (sub == 0) {
                acc[m] = fmaf(-8.0f * d_w, ds.y, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_out[(size_t)(m0 + m) * (size_t)n_sub + (size_t)idx] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void dsv41_shortlist_f16_row(
    const __half* __restrict__ w_row,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    int m0, int idx, int n_sub, int K
) {
    const int lane = threadIdx.x & 31;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    if ((K & 3) == 0) {
        const int k4 = K >> 2;
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        for (int i = lane; i < k4; i += 32) {
            const uint2 wh = __ldg(w4 + i);
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&wh.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&wh.y));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + m) * (size_t)K) + i);
                acc[m] = fmaf(f01.x, xv.x, fmaf(f01.y, xv.y, fmaf(f23.x, xv.z, fmaf(f23.y, xv.w, acc[m]))));
            }
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            const float wv = __half2float(__ldg(w_row + i));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)(m0 + m) * (size_t)K + i), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_out[(size_t)(m0 + m) * (size_t)n_sub + (size_t)idx] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void dsv41_shortlist_bf16_row(
    const uint16_t* __restrict__ w_row,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    int m0, int idx, int n_sub, int K
) {
    const int lane = threadIdx.x & 31;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    if ((K & 3) == 0) {
        const int k4 = K >> 2;
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        for (int i = lane; i < k4; i += 32) {
            const uint2 wb = __ldg(w4 + i);
            const float w0 = __uint_as_float(wb.x << 16);
            const float w1 = __uint_as_float(wb.x & 0xffff0000u);
            const float w2 = __uint_as_float(wb.y << 16);
            const float w3 = __uint_as_float(wb.y & 0xffff0000u);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + m) * (size_t)K) + i);
                acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
            }
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            const uint32_t bits = ((uint32_t)__ldg(w_row + i)) << 16;
            const float wv = __uint_as_float(bits);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)(m0 + m) * (size_t)K + i), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_out[(size_t)(m0 + m) * (size_t)n_sub + (size_t)idx] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void dsv41_shortlist_f32_row(
    const float* __restrict__ w_row,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    int m0, int idx, int n_sub, int K
) {
    const int lane = threadIdx.x & 31;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    if ((K & 3) == 0) {
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        for (int i = lane; i < k4; i += 32) {
            const float4 wv = __ldg(w4 + i);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + m) * (size_t)K) + i);
                acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            const float wv = __ldg(w_row + i);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)(m0 + m) * (size_t)K + i), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_out[(size_t)(m0 + m) * (size_t)n_sub + (size_t)idx] = v;
        }
    }
}

#define DSV41_SHORTLIST_DISPATCH(M_VAL, FN, ...) \
    do { \
        switch (M_VAL) { \
            case 1: FN<1>(__VA_ARGS__, 0, idx, n_sub, K); break; \
            case 2: FN<2>(__VA_ARGS__, 0, idx, n_sub, K); break; \
            case 3: FN<3>(__VA_ARGS__, 0, idx, n_sub, K); break; \
            case 4: FN<4>(__VA_ARGS__, 0, idx, n_sub, K); break; \
            case 5: FN<5>(__VA_ARGS__, 0, idx, n_sub, K); break; \
            case 6: FN<6>(__VA_ARGS__, 0, idx, n_sub, K); break; \
            case 7: FN<7>(__VA_ARGS__, 0, idx, n_sub, K); break; \
            case 8: FN<8>(__VA_ARGS__, 0, idx, n_sub, K); break; \
            default: { \
                for (int m0 = 0; m0 < (M_VAL); m0 += 4) { \
                    const int rem = (M_VAL) - m0; \
                    if (rem >= 4) { FN<4>(__VA_ARGS__, m0, idx, n_sub, K); } \
                    else if (rem == 3) { FN<3>(__VA_ARGS__, m0, idx, n_sub, K); } \
                    else if (rem == 2) { FN<2>(__VA_ARGS__, m0, idx, n_sub, K); } \
                    else { FN<1>(__VA_ARGS__, m0, idx, n_sub, K); } \
                } \
                break; \
            } \
        } \
    } while (0)

#define DSV41_SHORTLIST_DISPATCH_SOA(M_VAL, FN, W_PTR, X_PTR, Y_PTR, W_ROW, VOCAB_FULL) \
    do { \
        switch (M_VAL) { \
            case 1: FN<1>(W_PTR, X_PTR, Y_PTR, W_ROW, 0, idx, n_sub, VOCAB_FULL, K); break; \
            case 2: FN<2>(W_PTR, X_PTR, Y_PTR, W_ROW, 0, idx, n_sub, VOCAB_FULL, K); break; \
            case 3: FN<3>(W_PTR, X_PTR, Y_PTR, W_ROW, 0, idx, n_sub, VOCAB_FULL, K); break; \
            case 4: FN<4>(W_PTR, X_PTR, Y_PTR, W_ROW, 0, idx, n_sub, VOCAB_FULL, K); break; \
            case 5: FN<5>(W_PTR, X_PTR, Y_PTR, W_ROW, 0, idx, n_sub, VOCAB_FULL, K); break; \
            case 6: FN<6>(W_PTR, X_PTR, Y_PTR, W_ROW, 0, idx, n_sub, VOCAB_FULL, K); break; \
            case 7: FN<7>(W_PTR, X_PTR, Y_PTR, W_ROW, 0, idx, n_sub, VOCAB_FULL, K); break; \
            case 8: FN<8>(W_PTR, X_PTR, Y_PTR, W_ROW, 0, idx, n_sub, VOCAB_FULL, K); break; \
            default: { \
                for (int m0 = 0; m0 < (M_VAL); m0 += 4) { \
                    const int rem = (M_VAL) - m0; \
                    if (rem >= 4) { FN<4>(W_PTR, X_PTR, Y_PTR, W_ROW, m0, idx, n_sub, VOCAB_FULL, K); } \
                    else if (rem == 3) { FN<3>(W_PTR, X_PTR, Y_PTR, W_ROW, m0, idx, n_sub, VOCAB_FULL, K); } \
                    else if (rem == 2) { FN<2>(W_PTR, X_PTR, Y_PTR, W_ROW, m0, idx, n_sub, VOCAB_FULL, K); } \
                    else { FN<1>(W_PTR, X_PTR, Y_PTR, W_ROW, m0, idx, n_sub, VOCAB_FULL, K); } \
                } \
                break; \
            } \
        } \
    } while (0)

extern "C" {

__global__ void __launch_bounds__(256, 4) k_dsv41_argmax_prob_s1(
    const float* __restrict__ logits,
    const float* __restrict__ inv_temps,
    float scalar_inv_temp,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int M, int vocab
) {
    const int part = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int n_parts = (int)gridDim.x;
    if (row >= M || part >= n_parts) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __uint_as_float(0xff800000u);
    const float inv_t = (inv_temps != nullptr) ? __ldg(inv_temps + row) : scalar_inv_temp;

    const int chunk_sz = (vocab + n_parts - 1) / n_parts;
    const int c0 = part * chunk_sz;
    const int c1 = min(vocab, c0 + chunk_sz);
    const float* row_l = logits + (size_t)row * (size_t)vocab;

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ float s_wm[8];
    __shared__ float s_ws[8];

    float best_v = neg_inf;
    int best_i = vocab;
    float m_sc = neg_inf;
    float s_sc = 0.0f;

    if (inv_t <= 0.0f) {
        for (int pos = c0 + tid; pos < c1; pos += 256) {
            const float v = __ldg(row_l + pos);
            if (dsv41_logit_better(v, pos, best_v, best_i)) {
                best_v = v;
                best_i = pos;
            }
        }
    } else {
        for (int pos = c0 + tid; pos < c1; pos += 256) {
            const float v = __ldg(row_l + pos);
            if (dsv41_logit_better(v, pos, best_v, best_i)) {
                best_v = v;
                best_i = pos;
            }
            const float vs = v * inv_t;
            if (s_sc == 0.0f) {
                m_sc = vs;
                s_sc = 1.0f;
            } else if (vs > m_sc) {
                const float d = m_sc - vs;
                s_sc = (d > -60.0f) ? (s_sc * expf(d) + 1.0f) : 1.0f;
                m_sc = vs;
            } else {
                const float d = vs - m_sc;
                if (d > -60.0f) s_sc += expf(d);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (dsv41_logit_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    if (inv_t > 0.0f) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m_sc, off);
            const float os = __shfl_xor_sync(0xffffffffu, s_sc, off);
            if (os > 0.0f) {
                if (s_sc == 0.0f) {
                    m_sc = om;
                    s_sc = os;
                } else {
                    const float nm = fmaxf(m_sc, om);
                    const float dm = m_sc - nm;
                    const float dom = om - nm;
                    s_sc = ((dm > -60.0f) ? (s_sc * expf(dm)) : 0.0f)
                        + ((dom > -60.0f) ? (os * expf(dom)) : 0.0f);
                    m_sc = nm;
                }
            }
        }
    }

    if (lane == 0) {
        s_wv[warp] = best_v;
        s_wi[warp] = best_i;
        s_wm[warp] = m_sc;
        s_ws[warp] = s_sc;
    }
    __syncthreads();

    if (warp == 0) {
        best_v = (lane < 8) ? s_wv[lane] : neg_inf;
        best_i = (lane < 8) ? s_wi[lane] : vocab;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (dsv41_logit_better(ov, oi, best_v, best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }

        m_sc = (lane < 8) ? s_wm[lane] : neg_inf;
        s_sc = (lane < 8) ? s_ws[lane] : 0.0f;
        if (inv_t > 0.0f) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m_sc, off);
                const float os = __shfl_xor_sync(0xffffffffu, s_sc, off);
                if (os > 0.0f) {
                    if (s_sc == 0.0f) {
                        m_sc = om;
                        s_sc = os;
                    } else {
                        const float nm = fmaxf(m_sc, om);
                        const float dm = m_sc - nm;
                        const float dom = om - nm;
                        s_sc = ((dm > -60.0f) ? (s_sc * expf(dm)) : 0.0f)
                            + ((dom > -60.0f) ? (os * expf(dom)) : 0.0f);
                        m_sc = nm;
                    }
                }
            }
        }

        if (lane == 0) {
            const size_t po = (size_t)row * (size_t)n_parts + (size_t)part;
            const bool valid = (best_i < vocab);
            part_ids[po] = valid ? best_i : 0x7fffffff;
            part_vals[po] = best_v;
            part_max[po] = (inv_t > 0.0f) ? m_sc : best_v;
            part_sum[po] = (inv_t > 0.0f) ? s_sc : (valid ? 1.0f : 0.0f);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dsv41_argmax_prob_s2(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    const float* __restrict__ inv_temps,
    float scalar_inv_temp,
    Dsv41ArgmaxProbWireDevice* __restrict__ out_wire,
    int M, int n_parts, int vocab
) {
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __uint_as_float(0xff800000u);
    const float inv_t = (inv_temps != nullptr) ? __ldg(inv_temps + row) : scalar_inv_temp;
    const size_t p0 = (size_t)row * (size_t)n_parts;

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];

    float best_v = neg_inf;
    int best_i = vocab;
    for (int p = tid; p < n_parts; p += 256) {
        const int id = __ldg(part_ids + p0 + (size_t)p);
        if (id >= 0 && id < vocab) {
            const float v = __ldg(part_vals + p0 + (size_t)p);
            if (dsv41_logit_better(v, id, best_v, best_i)) {
                best_v = v;
                best_i = id;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (dsv41_logit_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_wv[warp] = best_v;
        s_wi[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        best_v = (lane < 8) ? s_wv[lane] : neg_inf;
        best_i = (lane < 8) ? s_wi[lane] : vocab;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (dsv41_logit_better(ov, oi, best_v, best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            double gs = 1.0;
            float prob = 1.0f;
            if (inv_t > 0.0f) {
                double gm = -1e300;
                for (int p = 0; p < n_parts; ++p) {
                    const float ps = __ldg(part_sum + p0 + (size_t)p);
                    if (ps > 0.0f) {
                        const double pm = (double)__ldg(part_max + p0 + (size_t)p);
                        if (pm > gm) gm = pm;
                    }
                }
                double acc = 0.0;
                for (int p = 0; p < n_parts; ++p) {
                    const double ps = (double)__ldg(part_sum + p0 + (size_t)p);
                    if (ps > 0.0) {
                        const double d = (double)__ldg(part_max + p0 + (size_t)p) - gm;
                        if (d > -80.0) acc += ps * exp(d);
                    }
                }
                gs = (acc > 0.0) ? acc : 1.0;
                prob = (float)(1.0 / gs);
            }
            const int32_t safe_id = (best_i >= 0 && best_i < vocab) ? (int32_t)best_i : 0;
            out_wire[row].token_id = safe_id;
            out_wire[row].max_logit = best_v;
            out_wire[row].top1_prob = prob;
            out_wire[row].pad0 = 0u;
            out_wire[row].sum_exp_all = gs;
            __threadfence_system();
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dsv41_argmax_id_4b_s2(
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int32_t* __restrict__ out_ids,
    int M, int n_parts, int vocab
) {
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __uint_as_float(0xff800000u);
    const size_t p0 = (size_t)row * (size_t)n_parts;

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];

    float best_v = neg_inf;
    int best_i = vocab;
    for (int p = tid; p < n_parts; p += 256) {
        const int id = __ldg(part_ids + p0 + (size_t)p);
        if (id >= 0 && id < vocab) {
            const float v = __ldg(part_vals + p0 + (size_t)p);
            if (dsv41_logit_better(v, id, best_v, best_i)) {
                best_v = v;
                best_i = id;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (dsv41_logit_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_wv[warp] = best_v;
        s_wi[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        best_v = (lane < 8) ? s_wv[lane] : neg_inf;
        best_i = (lane < 8) ? s_wi[lane] : vocab;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (dsv41_logit_better(ov, oi, best_v, best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_ids[row] = (best_i >= 0 && best_i < vocab) ? (int32_t)best_i : 0;
            __threadfence_system();
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dsv41_logits_topk64_z_s1(
    const float* __restrict__ logits,
    const float* __restrict__ inv_temps,
    float scalar_inv_temp,
    int top_k_req,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int M, int vocab
) {
    const int part = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int n_parts = (int)gridDim.x;
    if (row >= M || part >= n_parts) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __uint_as_float(0xff800000u);

    const float inv_t = (inv_temps != nullptr) ? __ldg(inv_temps + row) : scalar_inv_temp;
    const int top_k = (inv_t <= 0.0f || top_k_req <= 1) ? 1 : min(64, top_k_req);

    const int chunk_sz = (vocab + n_parts - 1) / n_parts;
    const int c0 = part * chunk_sz;
    const int c1 = min(vocab, c0 + chunk_sz);
    const float* row_l = logits + (size_t)row * (size_t)vocab;

    __shared__ float s_top_v[64];
    __shared__ int32_t s_top_i[64];
    __shared__ float s_wm[8];
    __shared__ float s_ws[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wt[8];
    __shared__ int32_t s_win_thr;

    float m = neg_inf;
    float s = 0.0f;
    int idx = vocab;

    if (top_k == 1) {
        for (int pos = c0 + tid; pos < c1; pos += 256) {
            const float v = __ldg(row_l + pos);
            if (dsv41_logit_better(v, pos, m, idx)) {
                m = v;
                idx = pos;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_down_sync(0xffffffffu, m, off);
            const int oi = __shfl_down_sync(0xffffffffu, idx, off);
            if (dsv41_logit_better(om, oi, m, idx)) {
                m = om;
                idx = oi;
            }
        }
        if (lane == 0) {
            s_wm[warp] = m;
            s_wi[warp] = idx;
        }
        __syncthreads();
        if (warp == 0) {
            m = (lane < 8) ? s_wm[lane] : neg_inf;
            idx = (lane < 8) ? s_wi[lane] : vocab;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float om = __shfl_down_sync(0xffffffffu, m, off);
                const int oi = __shfl_down_sync(0xffffffffu, idx, off);
                if (dsv41_logit_better(om, oi, m, idx)) {
                    m = om;
                    idx = oi;
                }
            }
            if (lane == 0) {
                const size_t po = (size_t)row * (size_t)n_parts + (size_t)part;
                const bool valid = (idx < vocab);
                part_max[po] = m;
                part_sum[po] = valid ? 1.0f : 0.0f;
                part_ids[po * 64] = valid ? idx : 0x7fffffff;
                part_vals[po * 64] = m;
            }
        }
        return;
    }

    for (int pos = c0 + tid; pos < c1; pos += 256) {
        const float v = __ldg(row_l + pos);
        const float vs = v * inv_t;
        if (s == 0.0f) {
            m = vs;
            s = 1.0f;
        } else if (vs > m) {
            const float d = m - vs;
            s = (d > -60.0f) ? (s * expf(d) + 1.0f) : 1.0f;
            m = vs;
        } else {
            const float d = vs - m;
            if (d > -60.0f) s += expf(d);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        if (os > 0.0f) {
            if (s == 0.0f) {
                m = om;
                s = os;
            } else {
                const float nm = fmaxf(m, om);
                const float dm = m - nm;
                const float dom = om - nm;
                s = ((dm > -60.0f) ? (s * expf(dm)) : 0.0f)
                    + ((dom > -60.0f) ? (os * expf(dom)) : 0.0f);
                m = nm;
            }
        }
    }
    if (lane == 0) {
        s_wm[warp] = m;
        s_ws[warp] = s;
    }
    if (tid < top_k) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();
    if (warp == 0) {
        m = (lane < 8) ? s_wm[lane] : neg_inf;
        s = (lane < 8) ? s_ws[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            if (os > 0.0f) {
                if (s == 0.0f) {
                    m = om;
                    s = os;
                } else {
                    const float nm = fmaxf(m, om);
                    const float dm = m - nm;
                    const float dom = om - nm;
                    s = ((dm > -60.0f) ? (s * expf(dm)) : 0.0f)
                        + ((dom > -60.0f) ? (os * expf(dom)) : 0.0f);
                    m = nm;
                }
            }
        }
        if (lane == 0) {
            const size_t po = (size_t)row * (size_t)n_parts + (size_t)part;
            part_max[po] = m;
            part_sum[po] = s;
        }
    }
    __syncthreads();

    for (int base = c0; base < c1; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < c1) {
            my_v = __ldg(row_l + pos);
            my_tok = pos;
            active = dsv41_logit_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1]);
        }
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int ct = active ? my_tok : 0x7fffffff;
            int cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || dsv41_logit_better(ov, ot, cv, ct))) {
                    cv = ov;
                    ct = ot;
                    cthr = othr;
                }
            }
            if (lane == 0) {
                s_wm[warp] = cv;
                s_wi[warp] = ct;
                s_wt[warp] = cthr;
            }
            __syncthreads();
            if (tid == 0) {
                float bv = neg_inf;
                int bt = 0x7fffffff;
                int bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || dsv41_logit_better(s_wm[w], s_wi[w], bv, bt))) {
                        bv = s_wm[w];
                        bt = s_wi[w];
                        bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dsv41_logit_better(bv, bt, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                    int ins = top_k - 1;
                    while (ins > 0 && dsv41_logit_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
                        s_top_v[ins] = s_top_v[ins - 1];
                        s_top_i[ins] = s_top_i[ins - 1];
                        --ins;
                    }
                    s_top_v[ins] = bv;
                    s_top_i[ins] = bt;
                }
                s_win_thr = bthr;
            }
            __syncthreads();
            if (tid == s_win_thr) {
                active = false;
            } else if (active && !dsv41_logit_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                active = false;
            }
        }
    }

    if (tid < top_k) {
        const size_t po = ((size_t)row * (size_t)n_parts + (size_t)part) * 64 + (size_t)tid;
        part_ids[po] = s_top_i[tid];
        part_vals[po] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 4) k_dsv41_logits_topk64_z_s2(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    const float* __restrict__ inv_temps,
    float scalar_inv_temp,
    int top_k_req,
    Dsv41CompactLogitsWireDevice* __restrict__ out_wire,
    int M, int n_parts, int vocab
) {
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __uint_as_float(0xff800000u);

    const float inv_t = (inv_temps != nullptr) ? __ldg(inv_temps + row) : scalar_inv_temp;
    const int top_k = (inv_t <= 0.0f || top_k_req <= 1) ? 1 : min(64, top_k_req);

    __shared__ float s_top_v[64];
    __shared__ int32_t s_top_i[64];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wt[8];
    __shared__ int32_t s_win_thr;
    __shared__ double s_z_all;

    if (tid == 0) {
        if (top_k == 1) {
            s_z_all = 1.0;
        } else {
            const size_t p0 = (size_t)row * (size_t)n_parts;
            double gm = -1e300;
            for (int p = 0; p < n_parts; ++p) {
                const float ps = __ldg(part_sum + p0 + (size_t)p);
                if (ps > 0.0f) {
                    const double pm = (double)__ldg(part_max + p0 + (size_t)p);
                    if (pm > gm) gm = pm;
                }
            }
            double gs = 0.0;
            for (int p = 0; p < n_parts; ++p) {
                const double ps = (double)__ldg(part_sum + p0 + (size_t)p);
                if (ps > 0.0) {
                    const double d = (double)__ldg(part_max + p0 + (size_t)p) - gm;
                    if (d > -80.0) gs += ps * exp(d);
                }
            }
            s_z_all = (gs > 0.0) ? gs : 1.0;
        }
    }
    if (tid < top_k) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();

    const int total = n_parts * top_k;
    const size_t row_base = (size_t)row * (size_t)n_parts * 64;

    for (int base = 0; base < total; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < total) {
            const int p = pos / top_k;
            const int k = pos - p * top_k;
            const size_t src_off = row_base + (size_t)p * 64 + (size_t)k;
            my_tok = __ldg(part_ids + src_off);
            if (my_tok >= 0 && my_tok < vocab) {
                my_v = __ldg(part_vals + src_off);
                active = dsv41_logit_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1]);
            }
        }
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int ct = active ? my_tok : 0x7fffffff;
            int cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || dsv41_logit_better(ov, ot, cv, ct))) {
                    cv = ov;
                    ct = ot;
                    cthr = othr;
                }
            }
            if (lane == 0) {
                s_wv[warp] = cv;
                s_wi[warp] = ct;
                s_wt[warp] = cthr;
            }
            __syncthreads();
            if (tid == 0) {
                float bv = neg_inf;
                int bt = 0x7fffffff;
                int bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || dsv41_logit_better(s_wv[w], s_wi[w], bv, bt))) {
                        bv = s_wv[w];
                        bt = s_wi[w];
                        bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dsv41_logit_better(bv, bt, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                    int ins = top_k - 1;
                    while (ins > 0 && dsv41_logit_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
                        s_top_v[ins] = s_top_v[ins - 1];
                        s_top_i[ins] = s_top_i[ins - 1];
                        --ins;
                    }
                    s_top_v[ins] = bv;
                    s_top_i[ins] = bt;
                }
                s_win_thr = bthr;
            }
            __syncthreads();
            if (tid == s_win_thr) {
                active = false;
            } else if (active && !dsv41_logit_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                active = false;
            }
        }
    }

    if (tid < 64) {
        if (tid < top_k && s_top_i[tid] >= 0 && s_top_i[tid] < vocab) {
            out_wire[row].ids[tid] = s_top_i[tid];
            out_wire[row].vals[tid] = s_top_v[tid];
        } else {
            out_wire[row].ids[tid] = 0x7fffffff;
            out_wire[row].vals[tid] = neg_inf;
        }
    }
    if (tid == 0) {
        int filled = 0;
        while (filled < top_k && s_top_i[filled] >= 0 && s_top_i[filled] < vocab) {
            ++filled;
        }
        if (filled == 0 && vocab > 0) {
            out_wire[row].ids[0] = 0;
            out_wire[row].vals[0] = neg_inf;
            out_wire[row].max_logit = neg_inf;
            out_wire[row].count = 1;
            out_wire[row].sum_exp_all = 1.0;
        } else {
            out_wire[row].max_logit = (filled > 0) ? s_top_v[0] : neg_inf;
            out_wire[row].count = filled;
            out_wire[row].sum_exp_all = s_z_all;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(128, 2) k_dsv41_lm_head_shortlist_q5_k(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ shortlist_ids,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_sub, int vocab_full, int K
) {
    const int idx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = (int)__ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        if ((threadIdx.x & 31) == 0) {
            const float neg_inf = __uint_as_float(0xff800000u);
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)n_sub + (size_t)idx] = neg_inf;
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 176;
    const uint8_t* w_ptr = W + (size_t)w_row * row_bytes;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    DSV41_SHORTLIST_DISPATCH(M, dsv41_shortlist_q5_k_row, w_ptr, x_base, Y);
}

__global__ void __launch_bounds__(128, 2) k_dsv41_lm_head_shortlist_q6_k(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ shortlist_ids,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_sub, int vocab_full, int K
) {
    const int idx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = (int)__ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        if ((threadIdx.x & 31) == 0) {
            const float neg_inf = __uint_as_float(0xff800000u);
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)n_sub + (size_t)idx] = neg_inf;
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 210;
    const uint8_t* w_ptr = W + (size_t)w_row * row_bytes;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    DSV41_SHORTLIST_DISPATCH(M, dsv41_shortlist_q6_k_row, w_ptr, x_base, Y);
}

__global__ void __launch_bounds__(128, 2) k_dsv41_lm_head_shortlist_q8_0(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ shortlist_ids,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_sub, int vocab_full, int K
) {
    const int idx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = (int)__ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        if ((threadIdx.x & 31) == 0) {
            const float neg_inf = __uint_as_float(0xff800000u);
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)n_sub + (size_t)idx] = neg_inf;
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 5) * 34;
    const uint8_t* w_ptr = W + (size_t)w_row * row_bytes;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    DSV41_SHORTLIST_DISPATCH(M, dsv41_shortlist_q8_0_row, w_ptr, x_base, Y);
}

__global__ void __launch_bounds__(128, 2) k_dsv41_lm_head_shortlist_q8_0_soa(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ shortlist_ids,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_sub, int vocab_full, int K
) {
    const int idx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = (int)__ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        if ((threadIdx.x & 31) == 0) {
            const float neg_inf = __uint_as_float(0xff800000u);
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)n_sub + (size_t)idx] = neg_inf;
        }
        return;
    }
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    DSV41_SHORTLIST_DISPATCH_SOA(M, dsv41_shortlist_q8_0_soa_row, W, x_base, Y, w_row, vocab_full);
}

__global__ void __launch_bounds__(128, 2) k_dsv41_lm_head_shortlist_q4_k(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ shortlist_ids,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_sub, int vocab_full, int K
) {
    const int idx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = (int)__ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        if ((threadIdx.x & 31) == 0) {
            const float neg_inf = __uint_as_float(0xff800000u);
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)n_sub + (size_t)idx] = neg_inf;
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 144;
    const uint8_t* w_ptr = W + (size_t)w_row * row_bytes;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    DSV41_SHORTLIST_DISPATCH(M, dsv41_shortlist_q4_k_row, w_ptr, x_base, Y);
}

__global__ void __launch_bounds__(128, 2) k_dsv41_lm_head_shortlist_q4_0(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ shortlist_ids,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_sub, int vocab_full, int K
) {
    const int idx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = (int)__ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        if ((threadIdx.x & 31) == 0) {
            const float neg_inf = __uint_as_float(0xff800000u);
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)n_sub + (size_t)idx] = neg_inf;
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 5) * 18;
    const uint8_t* w_ptr = W + (size_t)w_row * row_bytes;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    DSV41_SHORTLIST_DISPATCH(M, dsv41_shortlist_q4_0_row, w_ptr, x_base, Y);
}

__global__ void __launch_bounds__(128, 2) k_dsv41_lm_head_shortlist_f16(
    const __half* __restrict__ W,
    const int32_t* __restrict__ shortlist_ids,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int n_sub, int vocab_full, int K
) {
    const int idx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = (int)__ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        if ((threadIdx.x & 31) == 0) {
            const float neg_inf = __uint_as_float(0xff800000u);
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)n_sub + (size_t)idx] = neg_inf;
        }
        return;
    }
    const __half* w_ptr = W + (size_t)w_row * (size_t)K;
    DSV41_SHORTLIST_DISPATCH(M, dsv41_shortlist_f16_row, w_ptr, X, Y);
}

__global__ void __launch_bounds__(128, 2) k_dsv41_lm_head_shortlist_bf16(
    const uint16_t* __restrict__ W,
    const int32_t* __restrict__ shortlist_ids,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int n_sub, int vocab_full, int K
) {
    const int idx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = (int)__ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        if ((threadIdx.x & 31) == 0) {
            const float neg_inf = __uint_as_float(0xff800000u);
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)n_sub + (size_t)idx] = neg_inf;
        }
        return;
    }
    const uint16_t* w_ptr = W + (size_t)w_row * (size_t)K;
    DSV41_SHORTLIST_DISPATCH(M, dsv41_shortlist_bf16_row, w_ptr, X, Y);
}

__global__ void __launch_bounds__(128, 2) k_dsv41_lm_head_shortlist_f32(
    const float* __restrict__ W,
    const int32_t* __restrict__ shortlist_ids,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int n_sub, int vocab_full, int K
) {
    const int idx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = (int)__ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        if ((threadIdx.x & 31) == 0) {
            const float neg_inf = __uint_as_float(0xff800000u);
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)n_sub + (size_t)idx] = neg_inf;
        }
        return;
    }
    const float* w_ptr = W + (size_t)w_row * (size_t)K;
    DSV41_SHORTLIST_DISPATCH(M, dsv41_shortlist_f32_row, w_ptr, X, Y);
}

struct __align__(16) Dsv41Hist1024WireDevice {
    double sum_exp_all;
    float global_max;
    int32_t cutoff_bin;
    uint32_t count;
    uint32_t overflow;
    double log_z;
    int32_t ids[2048];
    float vals[2048];
};

__device__ __forceinline__ int dsv41_hist1024_bin(float delta) {
    if (delta <= 0.0f) return 1023;
    const int off = (int)(delta * 64.0f);
    if (off >= 1023) return 0;
    return 1023 - off;
}

__device__ __forceinline__ double dsv41_shfl_xor_f64(double v, int lane_mask) {
    const long long bits = __double_as_longlong(v);
    const int lo = __shfl_xor_sync(0xffffffffu, (int)(bits & 0xffffffffLL), lane_mask);
    const int hi = __shfl_xor_sync(0xffffffffu, (int)((bits >> 32) & 0xffffffffLL), lane_mask);
    return __hiloint2double(hi, lo);
}

__global__ void __launch_bounds__(256, 4) k_dsv41_logits_hist1024_s1(
    const float* __restrict__ logits,
    const float* __restrict__ inv_temps,
    float scalar_inv_temp,
    float* __restrict__ part_max,
    double* __restrict__ part_sum,
    int32_t* __restrict__ part_best_id,
    int M, int vocab
) {
    const int part = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int n_parts = (int)gridDim.x;
    if (row >= M || part >= n_parts) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __uint_as_float(0xff800000u);

    const float inv_t = (inv_temps != nullptr) ? __ldg(inv_temps + row) : scalar_inv_temp;
    const double inv_t64 = (inv_t > 0.0f && isfinite(inv_t)) ? (double)inv_t : 0.0;

    const int chunk_sz = (vocab + n_parts - 1) / n_parts;
    const int c0 = part * chunk_sz;
    const int c1 = min(vocab, c0 + chunk_sz);
    const float* row_l = logits + (size_t)row * (size_t)vocab;

    __shared__ float s_wm[8];
    __shared__ double s_ws[8];
    __shared__ int32_t s_wi[8];

    float m = neg_inf;
    double s = 0.0;
    int32_t bi = 0x7fffffff;

    if (inv_t64 <= 0.0) {
        #pragma unroll 1
        for (int pos = c0 + tid; pos < c1; pos += 256) {
            const float v = __ldg(row_l + pos);
            if (!isfinite(v)) continue;
            if (bi == 0x7fffffff || v > m || (v == m && pos < bi)) {
                m = v;
                bi = pos;
                s = 1.0;
            }
        }
    } else {
        #pragma unroll 1
        for (int pos = c0 + tid; pos < c1; pos += 256) {
            const float v = __ldg(row_l + pos);
            if (!isfinite(v)) continue;
            if (s == 0.0) {
                m = v;
                bi = pos;
                s = 1.0;
            } else if (v > m) {
                const double d = ((double)m - (double)v) * inv_t64;
                s = (d > -80.0) ? (s * exp(d) + 1.0) : 1.0;
                m = v;
                bi = pos;
            } else {
                if (v == m && pos < bi) bi = pos;
                const double d = ((double)v - (double)m) * inv_t64;
                if (d > -80.0) s += exp(d);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const double os = dsv41_shfl_xor_f64(s, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (os > 0.0) {
            if (s == 0.0) {
                m = om;
                s = os;
                bi = oi;
            } else if (inv_t64 <= 0.0) {
                if (om > m || (om == m && oi < bi)) {
                    m = om;
                    bi = oi;
                }
            } else {
                const float nm = fmaxf(m, om);
                const int32_t nbi = (om > m || (om == m && oi < bi)) ? oi : bi;
                const double dm = ((double)m - (double)nm) * inv_t64;
                const double dom = ((double)om - (double)nm) * inv_t64;
                s = ((dm > -80.0) ? (s * exp(dm)) : 0.0)
                    + ((dom > -80.0) ? (os * exp(dom)) : 0.0);
                m = nm;
                bi = nbi;
            }
        }
    }
    if (lane == 0) {
        s_wm[warp] = m;
        s_ws[warp] = s;
        s_wi[warp] = bi;
    }
    __syncthreads();

    if (warp == 0) {
        m = (lane < 8) ? s_wm[lane] : neg_inf;
        s = (lane < 8) ? s_ws[lane] : 0.0;
        bi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const double os = dsv41_shfl_xor_f64(s, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (os > 0.0) {
                if (s == 0.0) {
                    m = om;
                    s = os;
                    bi = oi;
                } else if (inv_t64 <= 0.0) {
                    if (om > m || (om == m && oi < bi)) {
                        m = om;
                        bi = oi;
                    }
                } else {
                    const float nm = fmaxf(m, om);
                    const int32_t nbi = (om > m || (om == m && oi < bi)) ? oi : bi;
                    const double dm = ((double)m - (double)nm) * inv_t64;
                    const double dom = ((double)om - (double)nm) * inv_t64;
                    s = ((dm > -80.0) ? (s * exp(dm)) : 0.0)
                        + ((dom > -80.0) ? (os * exp(dom)) : 0.0);
                    m = nm;
                    bi = nbi;
                }
            }
        }
        if (lane == 0) {
            const size_t po = (size_t)row * (size_t)n_parts + (size_t)part;
            part_max[po] = m;
            part_sum[po] = s;
            part_best_id[po] = bi;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_dsv41_logits_hist1024_s2(
    const float* __restrict__ logits,
    const float* __restrict__ part_max,
    const double* __restrict__ part_sum,
    const int32_t* __restrict__ part_best_id,
    const float* __restrict__ inv_temps,
    const float* __restrict__ top_ps,
    const uint32_t* __restrict__ top_ks,
    float scalar_inv_temp,
    float scalar_top_p,
    uint32_t scalar_top_k,
    Dsv41Hist1024WireDevice* __restrict__ out_wire,
    int M, int n_parts, int vocab
) {
    const int row = (int)blockIdx.x;
    if (row >= M) return;

    const int tid = (int)threadIdx.x;
    const float neg_inf = __uint_as_float(0xff800000u);
    const float inv_t_raw = (inv_temps != nullptr) ? __ldg(inv_temps + row) : scalar_inv_temp;
    const float inv_t = (inv_t_raw > 0.0f && isfinite(inv_t_raw)) ? inv_t_raw : 0.0f;
    const double inv_t64 = (double)inv_t;
    const float top_p_raw = (top_ps != nullptr) ? __ldg(top_ps + row) : scalar_top_p;
    const float top_p = isfinite(top_p_raw) ? fminf(1.0f, fmaxf(1e-6f, top_p_raw)) : 1.0f;
    const uint32_t top_k_req = (top_ks != nullptr) ? __ldg(top_ks + row) : scalar_top_k;

    __shared__ uint32_t s_hist[1024];
    __shared__ float s_bin_sum[1024];

    for (int i = tid; i < 1024; i += 256) {
        s_hist[i] = 0u;
        s_bin_sum[i] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        const size_t p0 = (size_t)row * (size_t)n_parts;
        float gm = neg_inf;
        int32_t gbi = 0x7fffffff;
        bool any = false;
        for (int p = 0; p < n_parts; ++p) {
            const double ps = __ldg(part_sum + p0 + (size_t)p);
            if (ps > 0.0) {
                const float pm = __ldg(part_max + p0 + (size_t)p);
                const int32_t pbi = __ldg(part_best_id + p0 + (size_t)p);
                if (!any || pm > gm || (pm == gm && pbi < gbi)) {
                    gm = pm;
                    gbi = pbi;
                    any = true;
                }
            }
        }
        double gs = 0.0;
        if (any) {
            if (inv_t64 <= 0.0) {
                gs = 1.0;
            } else {
                for (int p = 0; p < n_parts; ++p) {
                    const double ps = __ldg(part_sum + p0 + (size_t)p);
                    if (ps > 0.0) {
                        const float pm = __ldg(part_max + p0 + (size_t)p);
                        const double d = ((double)pm - (double)gm) * inv_t64;
                        if (d > -80.0) gs += ps * exp(d);
                    }
                }
            }
        }
        const uint64_t z_bits = (uint64_t)__double_as_longlong(gs);
        s_hist[0] = __float_as_uint(gm);
        s_hist[1] = (uint32_t)gbi;
        s_hist[2] = (uint32_t)(z_bits & 0xffffffffull);
        s_hist[3] = (uint32_t)(z_bits >> 32);
    }
    __syncthreads();

    const float global_max = __uint_as_float(s_hist[0]);
    const int32_t best_id = (int32_t)s_hist[1];
    const uint64_t z_bits_in = ((uint64_t)s_hist[3] << 32) | (uint64_t)s_hist[2];
    const double global_z = __longlong_as_double((long long)z_bits_in);
    __syncthreads();

    Dsv41Hist1024WireDevice* dst = out_wire + row;
    if (!isfinite(global_max) || best_id < 0 || best_id >= vocab || !(global_z > 0.0)) {
        if (tid == 0) {
            dst->sum_exp_all = 0.0;
            dst->global_max = neg_inf;
            dst->cutoff_bin = 0;
            dst->count = 0u;
            dst->overflow = 1u;
            dst->log_z = 0.0;
        }
        return;
    }
    if (inv_t <= 0.0f || top_k_req == 1u) {
        if (tid == 0) {
            dst->sum_exp_all = 1.0;
            dst->global_max = global_max;
            dst->cutoff_bin = 1023;
            dst->count = 1u;
            dst->overflow = 0u;
            dst->log_z = 0.0;
            dst->ids[0] = best_id;
            dst->vals[0] = global_max;
        }
        return;
    }
    if ((top_k_req == 0u && top_p >= 1.0f) || top_k_req > 2048u) {
        if (tid == 0) {
            dst->sum_exp_all = global_z;
            dst->global_max = global_max;
            dst->cutoff_bin = 0;
            dst->count = 0u;
            dst->overflow = 1u;
            dst->log_z = (double)global_max * inv_t64 + log(global_z);
        }
        return;
    }

    if (tid < 4) {
        s_hist[tid] = 0u;
    }
    __syncthreads();

    const float* row_l = logits + (size_t)row * (size_t)vocab;
    #pragma unroll 1
    for (int pos = tid; pos < vocab; pos += 256) {
        const float v = __ldg(row_l + pos);
        if (!isfinite(v)) continue;
        const float delta = fmaxf(0.0f, (global_max - v) * inv_t);
        const int bin = dsv41_hist1024_bin(delta);
        atomicAdd(&s_hist[bin], 1u);
        if (bin > 0) {
            atomicAdd(&s_bin_sum[bin], expf(-delta));
        }
    }
    __syncthreads();

    int local_cut = 0;
    uint32_t local_over = 1u;
    if (tid == 0) {
        uint32_t cum_cnt = 0u;
        double cum_sum = 0.0;
        const double target_mass = (top_p >= 0.9999f)
            ? (0.99995 * global_z)
            : (fmin((double)top_p + 5e-4, 0.99995) * global_z);
        for (int b = 1023; b >= 1; --b) {
            const uint32_t hc = s_hist[b];
            if (hc == 0u) continue;
            cum_cnt += hc;
            cum_sum += (double)s_bin_sum[b];
            if (cum_cnt > 2048u) {
                local_over = 1u;
                local_cut = 0;
                break;
            }
            const bool met = (top_k_req > 0u)
                ? (cum_cnt >= top_k_req)
                : (cum_cnt >= 1u && cum_sum >= target_mass);
            if (met) {
                local_cut = b;
                local_over = 0u;
                break;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        s_hist[0] = (uint32_t)local_cut;
        s_hist[1] = local_over;
        s_hist[2] = 0u;
    }
    __syncthreads();

    const int cut_bin = (int)s_hist[0];
    const uint32_t over = s_hist[1];
    __syncthreads();

    if (over != 0u) {
        if (tid == 0) {
            dst->sum_exp_all = global_z;
            dst->global_max = global_max;
            dst->cutoff_bin = 0;
            dst->count = 0u;
            dst->overflow = 1u;
            dst->log_z = (double)global_max * inv_t64 + log(global_z);
        }
        return;
    }

    #pragma unroll 1
    for (int pos = tid; pos < vocab; pos += 256) {
        const float v = __ldg(row_l + pos);
        if (!isfinite(v)) continue;
        const float delta = fmaxf(0.0f, (global_max - v) * inv_t);
        if (dsv41_hist1024_bin(delta) >= cut_bin) {
            const uint32_t slot = atomicAdd(&s_hist[2], 1u);
            if (slot < 2048u) {
                dst->ids[slot] = pos;
                dst->vals[slot] = v;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t emitted = s_hist[2];
        dst->sum_exp_all = global_z;
        dst->global_max = global_max;
        dst->cutoff_bin = cut_bin;
        dst->count = (emitted <= 2048u) ? emitted : 2048u;
        dst->overflow = (emitted <= 2048u) ? 0u : 1u;
        dst->log_z = (double)global_max * inv_t64 + log(global_z);
    }
}

}
