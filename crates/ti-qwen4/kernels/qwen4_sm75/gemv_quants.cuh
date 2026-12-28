
template<int MT>
__device__ __forceinline__ void gemv_f32_impl(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const float* wr = W + (size_t)n * K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float wv = __ldg(wr + k);
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = fmaf(wv, __ldg(X + (size_t)m * K + k), acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_f16_impl(
    const __half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const __half* wr = W + (size_t)n * K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float wv = __half2float(__ldg(wr + k));
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = fmaf(wv, __ldg(X + (size_t)m * K + k), acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_bf16_impl(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const uint16_t* wr = W + (size_t)n * K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    const bool aligned16 = ((K & 7) == 0)
        && ((((uintptr_t)W | (uintptr_t)X) & 15u) == 0u);
    if (aligned16) {
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const float w0 = bf16_to_f32((uint16_t)(wv.x & 0xffffu));
            const float w1 = bf16_to_f32((uint16_t)(wv.x >> 16));
            const float w2 = bf16_to_f32((uint16_t)(wv.y & 0xffffu));
            const float w3 = bf16_to_f32((uint16_t)(wv.y >> 16));
            const float w4 = bf16_to_f32((uint16_t)(wv.z & 0xffffu));
            const float w5 = bf16_to_f32((uint16_t)(wv.z >> 16));
            const float w6 = bf16_to_f32((uint16_t)(wv.w & 0xffffu));
            const float w7 = bf16_to_f32((uint16_t)(wv.w >> 16));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float* xm = X + (size_t)m * K + k;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xm));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + 4));
                float s = fmaf(w0, x0.x, fmaf(w1, x0.y, acc[m]));
                s = fmaf(w2, x0.z, fmaf(w3, x0.w, s));
                s = fmaf(w4, x1.x, fmaf(w5, x1.y, s));
                acc[m] = fmaf(w6, x1.z, fmaf(w7, x1.w, s));
            }
        }
    } else {
        for (int k = lane * 2; k + 1 < K; k += 64) {
            const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(wr + k));
            const float w0 = bf16_to_f32((uint16_t)(u & 0xffffu));
            const float w1 = bf16_to_f32((uint16_t)(u >> 16));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(X + (size_t)m * K + k));
                acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[m]));
            }
        }
        if ((K & 1) && lane == 0) {
            const float w_last = bf16_to_f32(__ldg(wr + K - 1));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(w_last, __ldg(X + (size_t)m * K + K - 1), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q8_0_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 34;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        int wq[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wq[j] = (int)load_u32_ldg_aligned2(blk + 2 + j * 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb + b;
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            int dp = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dp = __dp4a(wq[j], __ldg(qp + j), dp);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q8_0_soa_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int8_t* qs_all = reinterpret_cast<const int8_t*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 32);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int grp = lane >> 3;
    const int sub = lane & 7;
    for (int b = grp; b < nb; b += 4) {
        const size_t bi = (size_t)n * nb + b;
        const float dw = __half2float(__ldg(d_all + bi));
        const int w4 = __ldg(reinterpret_cast<const int*>(qs_all + bi * 32) + sub);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb + b;
            const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
            const int dp = __dp4a(w4, q4, 0);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q4_k_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 144;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 144;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
        uint8_t sc, mn;
        get_scale_min_k4(ib, blk + 4, sc, mn);
        const float d_sc = d * (float)sc;
        const float dm_mn = dmin * (float)mn;
        const uint8_t* qp = blk + 16 + grp64 * 32 + sub * 8;
        uint32_t q_lo_4 = __ldg(reinterpret_cast<const uint32_t*>(qp));
        uint32_t q_hi_4 = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
        const int w0 = (int)((is_hi ? (q_lo_4 >> 4) : q_lo_4) & 0x0f0f0f0fu);
        const int w1 = (int)((is_hi ? (q_hi_4 >> 4) : q_hi_4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
            if (sub == 0) acc[m] = fmaf(-dm_mn, __ldg(&yb->ds.y), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q5_k_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 176;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
        uint8_t sc, mn;
        get_scale_min_k4(ib, blk + 4, sc, mn);
        const float d_sc = d * (float)sc;
        const float dm_mn = dmin * (float)mn;
        const uint2 qh_v = __ldg(reinterpret_cast<const uint2*>(blk + 16 + sub * 8));
        const uint2 qs_v = __ldg(reinterpret_cast<const uint2*>(blk + 48 + grp64 * 32 + sub * 8));
        const uint32_t hb0 = ((qh_v.x >> ib) & 0x01010101u) << 4;
        const uint32_t hb1 = ((qh_v.y >> ib) & 0x01010101u) << 4;
        const uint32_t w0 = ((is_hi ? (qs_v.x >> 4) : qs_v.x) & 0x0f0f0f0fu) | hb0;
        const uint32_t w1 = ((is_hi ? (qs_v.y >> 4) : qs_v.y) & 0x0f0f0f0fu) | hb1;

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a((int)w0, q8.x, __dp4a((int)w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
            if (sub == 0) acc[m] = fmaf(-dm_mn, __ldg(&yb->ds.y), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q6_k_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 210;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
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
        const uint8_t* blk = wr + (size_t)b * 210;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
        const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
        const float d_sc = d * (float)sc;
        const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
        const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
        const uint32_t ql0 = load_u32_ldg_aligned2(ql);
        const uint32_t ql1 = load_u32_ldg_aligned2(ql + 4);
        const uint32_t qh0 = load_u32_ldg_aligned2(qh);
        const uint32_t qh1 = load_u32_ldg_aligned2(qh + 4);
        const uint32_t u0 = ((is_hi_nib ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu)
            | (((qh0 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u1 = ((is_hi_nib ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu)
            | (((qh1 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t w0 = (u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u);
        const uint32_t w1 = (u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a((int)w0, q8.x, __dp4a((int)w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq4_nl_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 18;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 18;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        int w_lo[4], w_hi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t q0 = __ldg(blk + 2 + j * 4 + 0);
            const uint8_t q1 = __ldg(blk + 2 + j * 4 + 1);
            const uint8_t q2 = __ldg(blk + 2 + j * 4 + 2);
            const uint8_t q3 = __ldg(blk + 2 + j * 4 + 3);
            w_lo[j] = pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            w_hi[j] = pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb + b;
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            int dp = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dp = __dp4a(w_lo[j], __ldg(qp + j), dp);
                dp = __dp4a(w_hi[j], __ldg(qp + 4 + j), dp);
            }
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q2_0_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb64 * 18;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb64; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 18;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        int wq[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t qb = __ldg(blk + 2 + j);
            const uint32_t u0 = (qb & 3u);
            const uint32_t u1 = ((qb >> 2) & 3u);
            const uint32_t u2 = ((qb >> 4) & 3u);
            const uint32_t u3 = ((qb >> 6) & 3u);
            wq[j] = (int)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* y0 = xb + (size_t)m * nb32 + b * 2;
            const block_q8_1_qw* y1 = y0 + 1;
            const int* qp0 = reinterpret_cast<const int*>(y0->qs);
            const int* qp1 = reinterpret_cast<const int*>(y1->qs);
            int dp0 = 0, dp1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dp0 = __dp4a(wq[j], __ldg(qp0 + j), dp0);
                dp1 = __dp4a(wq[8 + j], __ldg(qp1 + j), dp1);
            }
            const float v0 = fmaf(__ldg(&y0->ds.x), (float)dp0, -__ldg(&y0->ds.y));
            const float v1 = fmaf(__ldg(&y1->ds.x), (float)dp1, -__ldg(&y1->ds.y));
            acc[m] = fmaf(dw, v0 + v1, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq4_xs_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 136;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 136;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t sl_b = __ldg(blk + 4 + (ib >> 1));
        const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = dw * (float)ls;
        const uint8_t* qp = blk + 8 + ib * 16 + sub * 4;
        const uint8_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
        const int w_lo = pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
        const int w_hi = pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int* q8 = reinterpret_cast<const int*>(yb->qs);
            const int dp = __dp4a(w_lo, __ldg(q8 + sub), __dp4a(w_hi, __ldg(q8 + 4 + sub), 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq3_s_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint32_t* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 110;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 110;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t q0 = __ldg(blk + 2 + ib * 8 + l * 2);
        const uint8_t q1 = __ldg(blk + 2 + ib * 8 + l * 2 + 1);
        const uint8_t qh = __ldg(blk + 66 + ib);
        const uint32_t i0 = (uint32_t)q0 | ((((uint32_t)qh >> (2 * l)) & 1u) << 8);
        const uint32_t i1 = (uint32_t)q1 | ((((uint32_t)qh >> (2 * l + 1)) & 1u) << 8);
        const uint32_t sg = __ldg(blk + 74 + ib * 4 + l);
        const uint8_t sc_b = __ldg(blk + 106 + (ib >> 1));
        const uint32_t sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
        const float dl = dw * (float)(2u * sc + 1u);
        const int w_lo = apply_sign4_i8(s_grid[i0], sg & 0x0fu);
        const int w_hi = apply_sign4_i8(s_grid[i1], (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq3_xxs_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint32_t* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 98;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 98;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t g0 = __ldg(blk + 2 + ib * 8 + l * 2);
        const uint8_t g1 = __ldg(blk + 2 + ib * 8 + l * 2 + 1);
        const uint32_t aux = load_u32_ldg_aligned2(blk + 66 + ib * 4);
        const uint32_t sg = parity_sign8((aux >> (7 * l)) & 127u);
        const float dl = dw * (float)(2u * (aux >> 28) + 1u);
        const int w_lo = apply_sign4_i8(s_grid[g0], sg & 0x0fu);
        const int w_hi = apply_sign4_i8(s_grid[g1], (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.25f;
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq2_s_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint2* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 82;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 82;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint32_t ql = __ldg(blk + 2 + lane);
        const uint32_t sg = __ldg(blk + 34 + lane);
        const uint32_t qh = __ldg(blk + 66 + ib);
        const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
        const uint8_t sc_b = __ldg(blk + 74 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        const uint2 gv = s_grid[idx];
        const int w_lo = apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq2_xs_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint2* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 74;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 74;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + lane * 2));
        const uint8_t sc_b = __ldg(blk + 66 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        const uint2 gv = s_grid[qs & 511u];
        const uint32_t sg = parity_sign8(qs >> 9);
        const int w_lo = apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq2_xxs_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint2* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 66;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 66;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t gidx = __ldg(blk + 2 + ib * 8 + l);
        const uint32_t aux1 = load_u32_ldg_aligned2(blk + 2 + ib * 8 + 4);
        const uint32_t sg = parity_sign8((aux1 >> (7 * l)) & 127u);
        const float dl = dw * (float)(2u * (aux1 >> 28) + 1u);
        const uint2 gv = s_grid[gidx];
        const int w_lo = apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq1_m_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint2* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 56;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int sc_pos = (ib >> 1) * 2;
    const int half_b = ib & 1;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 56;
        const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t*>(blk + 48));
        const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t*>(blk + 50));
        const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(blk + 52));
        const uint16_t s3 = __ldg(reinterpret_cast<const uint16_t*>(blk + 54));
        const uint16_t d_bits = ((s0 >> 12) & 0x000fu) | (((s1 >> 12) & 0x000fu) << 4)
                              | (((s2 >> 12) & 0x000fu) << 8) | (((s3 >> 12) & 0x000fu) << 12);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint16_t sc_word = (sc_pos == 0) ? s0 : (sc_pos == 2) ? s1 : (sc_pos == 4) ? s2 : s3;
        const int sc_shift = half_b * 6 + ((l >= 2) ? 3 : 0);
        const float dl = dw * (float)(2u * ((sc_word >> sc_shift) & 7u) + 1u);
        const uint8_t ql = __ldg(blk + lane);
        const uint8_t qh_b = __ldg(blk + 32 + (lane >> 1));
        const uint8_t qh = (lane & 1) ? (qh_b >> 4) : (qh_b & 0x0fu);
        const uint32_t gidx = (uint32_t)ql | ((uint32_t)(qh & 7u) << 8);
        const float delta = (qh & 8u) ? -0.125f : 0.125f;
        const uint2 gv = s_grid[gidx];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a((int)gv.x, q8.x, __dp4a((int)gv.y, q8.y, 0));
            const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp + delta * (float)sq, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

extern "C" {

#define DISPATCH_MT(fn, ...) \
    switch (M) { \
        case 1: fn<1>(__VA_ARGS__); break; \
        case 2: fn<2>(__VA_ARGS__); break; \
        case 3: fn<3>(__VA_ARGS__); break; \
        case 4: fn<4>(__VA_ARGS__); break; \
        case 5: fn<5>(__VA_ARGS__); break; \
        case 6: fn<6>(__VA_ARGS__); break; \
        case 7: fn<7>(__VA_ARGS__); break; \
        case 8: fn<8>(__VA_ARGS__); break; \
        default: break; \
    }

__global__ void k_gemv_f32_f32(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_f32_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_f16_f32(const __half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_f16_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_bf16_f32(const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_bf16_impl, W, X, Y, n, N, K);
}

__global__ void __launch_bounds__(128, 8) k_gemv_bf16_f32_m1_row1(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    __shared__ float s_w[4];
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* wr = W + (size_t)n * K;
    float acc = 0.0f;
    for (int k = tid * 8; k < K; k += 1024) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(X + k));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(X + k + 4));
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xffffu)), x0.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)), x0.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xffffu)), x0.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)), x0.w, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z & 0xffffu)), x1.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z >> 16)), x1.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w & 0xffffu)), x1.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w >> 16)), x1.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) Y[n] = tot;
    }
}

__global__ void __launch_bounds__(128, 8) k_gemv_bf16_f32_m1_sub8(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    const int n = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (n >= N) return;
    const int sub_lane = threadIdx.x & 7;
    const uint16_t* wr = W + (size_t)n * K;
    float acc = 0.0f;
    for (int k = sub_lane * 8; k < K; k += 64) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(X + k));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(X + k + 4));
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xffffu)), x0.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)), x0.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xffffu)), x0.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)), x0.w, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z & 0xffffu)), x1.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z >> 16)), x1.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w & 0xffffu)), x1.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w >> 16)), x1.w, acc);
    }
    const float v = warp_reduce_sum8(acc);
    if (sub_lane == 0) Y[n] = v;
}

__global__ void __launch_bounds__(128, 8) k_gemv_bf16_f32_m1_w4(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    gemv_bf16_impl<1>(W, X, Y, n, N, K);
}

__global__ void __launch_bounds__(256, 4) k_gemv_q6_k_q8_1_m1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + warp * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 210;
    const uint8_t* wr0 = W + (size_t)n0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi_nib = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q8_1_qw* yb = xb + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float dx = __ldg(&yb->ds.x);

        const uint8_t* b0 = wr0 + (size_t)b * 210;
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0 + 208))) * (float)(int8_t)__ldg(b0 + 192 + sc_idx);
        const uint8_t* ql0p = b0 + half_idx * 64 + ql_off + sub * 8;
        const uint8_t* qh0p = b0 + 128 + half_idx * 32 + sub * 8;
        const uint32_t ql0a = load_u32_ldg_aligned2(ql0p);
        const uint32_t ql0b = load_u32_ldg_aligned2(ql0p + 4);
        const uint32_t qh0a = load_u32_ldg_aligned2(qh0p);
        const uint32_t qh0b = load_u32_ldg_aligned2(qh0p + 4);
        const uint32_t u0a = ((is_hi_nib ? (ql0a >> 4) : ql0a) & 0x0f0f0f0fu) | (((qh0a >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u0b = ((is_hi_nib ? (ql0b >> 4) : ql0b) & 0x0f0f0f0fu) | (((qh0b >> qh_sh) & 0x03030303u) << 4);
        const int w0a = (int)((u0a & 0x1f1f1f1fu) | (((~u0a & 0x20202020u) >> 5) * 0xe0u));
        const int w0b = (int)((u0b & 0x1f1f1f1fu) | (((~u0b & 0x20202020u) >> 5) * 0xe0u));
        acc0 = fmaf(d0 * dx, (float)__dp4a(w0a, q8.x, __dp4a(w0b, q8.y, 0)), acc0);

        if (has1) {
            const uint8_t* b1 = wr1 + (size_t)b * 210;
            const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1 + 208))) * (float)(int8_t)__ldg(b1 + 192 + sc_idx);
            const uint8_t* ql1p = b1 + half_idx * 64 + ql_off + sub * 8;
            const uint8_t* qh1p = b1 + 128 + half_idx * 32 + sub * 8;
            const uint32_t ql1a = load_u32_ldg_aligned2(ql1p);
            const uint32_t ql1b = load_u32_ldg_aligned2(ql1p + 4);
            const uint32_t qh1a = load_u32_ldg_aligned2(qh1p);
            const uint32_t qh1b = load_u32_ldg_aligned2(qh1p + 4);
            const uint32_t u1a = ((is_hi_nib ? (ql1a >> 4) : ql1a) & 0x0f0f0f0fu) | (((qh1a >> qh_sh) & 0x03030303u) << 4);
            const uint32_t u1b = ((is_hi_nib ? (ql1b >> 4) : ql1b) & 0x0f0f0f0fu) | (((qh1b >> qh_sh) & 0x03030303u) << 4);
            const int w1a = (int)((u1a & 0x1f1f1f1fu) | (((~u1a & 0x20202020u) >> 5) * 0xe0u));
            const int w1b = (int)((u1b & 0x1f1f1f1fu) | (((~u1b & 0x20202020u) >> 5) * 0xe0u));
            acc1 = fmaf(d1 * dx, (float)__dp4a(w1a, q8.x, __dp4a(w1b, q8.y, 0)), acc1);
        }
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_q5_k_q8_1_m1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + warp * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* wr0 = W + (size_t)n0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q8_1_qw* yb = xb + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float dx = __ldg(&yb->ds.x);
        const float sy = __ldg(&yb->ds.y);

        const uint8_t* b0 = wr0 + (size_t)b * 176;
        uint8_t sc0, mn0;
        get_scale_min_k4(ib, b0 + 4, sc0, mn0);
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0))) * (float)sc0;
        const float m0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0 + 2))) * (float)mn0;
        const uint2 qh0 = __ldg(reinterpret_cast<const uint2*>(b0 + 16 + sub * 8));
        const uint2 qs0 = __ldg(reinterpret_cast<const uint2*>(b0 + 48 + grp64 * 32 + sub * 8));
        const uint32_t w0a = ((is_hi ? (qs0.x >> 4) : qs0.x) & 0x0f0f0f0fu) | (((qh0.x >> ib) & 0x01010101u) << 4);
        const uint32_t w0b = ((is_hi ? (qs0.y >> 4) : qs0.y) & 0x0f0f0f0fu) | (((qh0.y >> ib) & 0x01010101u) << 4);
        acc0 = fmaf(d0 * dx, (float)__dp4a((int)w0a, q8.x, __dp4a((int)w0b, q8.y, 0)), acc0);
        if (sub == 0) acc0 = fmaf(-m0, sy, acc0);

        if (has1) {
            const uint8_t* b1 = wr1 + (size_t)b * 176;
            uint8_t sc1, mn1;
            get_scale_min_k4(ib, b1 + 4, sc1, mn1);
            const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1))) * (float)sc1;
            const float m1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1 + 2))) * (float)mn1;
            const uint2 qh1 = __ldg(reinterpret_cast<const uint2*>(b1 + 16 + sub * 8));
            const uint2 qs1 = __ldg(reinterpret_cast<const uint2*>(b1 + 48 + grp64 * 32 + sub * 8));
            const uint32_t w1a = ((is_hi ? (qs1.x >> 4) : qs1.x) & 0x0f0f0f0fu) | (((qh1.x >> ib) & 0x01010101u) << 4);
            const uint32_t w1b = ((is_hi ? (qs1.y >> 4) : qs1.y) & 0x0f0f0f0fu) | (((qh1.y >> ib) & 0x01010101u) << 4);
            acc1 = fmaf(d1 * dx, (float)__dp4a((int)w1a, q8.x, __dp4a((int)w1b, q8.y, 0)), acc1);
            if (sub == 0) acc1 = fmaf(-m1, sy, acc1);
        }
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_q4_k_q8_1_m1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + warp * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 144;
    const uint8_t* wr0 = W + (size_t)n0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q8_1_qw* yb = xb + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float dx = __ldg(&yb->ds.x);
        const float sy = __ldg(&yb->ds.y);

        const uint8_t* b0 = wr0 + (size_t)b * 144;
        uint8_t sc0, mn0;
        get_scale_min_k4(ib, b0 + 4, sc0, mn0);
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0))) * (float)sc0;
        const float m0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0 + 2))) * (float)mn0;
        const uint2 q0 = __ldg(reinterpret_cast<const uint2*>(b0 + 16 + grp64 * 32 + sub * 8));
        const int w0a = (int)((is_hi ? (q0.x >> 4) : q0.x) & 0x0f0f0f0fu);
        const int w0b = (int)((is_hi ? (q0.y >> 4) : q0.y) & 0x0f0f0f0fu);
        acc0 = fmaf(d0 * dx, (float)__dp4a(w0a, q8.x, __dp4a(w0b, q8.y, 0)), acc0);
        if (sub == 0) acc0 = fmaf(-m0, sy, acc0);

        if (has1) {
            const uint8_t* b1 = wr1 + (size_t)b * 144;
            uint8_t sc1, mn1;
            get_scale_min_k4(ib, b1 + 4, sc1, mn1);
            const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1))) * (float)sc1;
            const float m1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1 + 2))) * (float)mn1;
            const uint2 q1 = __ldg(reinterpret_cast<const uint2*>(b1 + 16 + grp64 * 32 + sub * 8));
            const int w1a = (int)((is_hi ? (q1.x >> 4) : q1.x) & 0x0f0f0f0fu);
            const int w1b = (int)((is_hi ? (q1.y >> 4) : q1.y) & 0x0f0f0f0fu);
            acc1 = fmaf(d1 * dx, (float)__dp4a(w1a, q8.x, __dp4a(w1b, q8.y, 0)), acc1);
            if (sub == 0) acc1 = fmaf(-m1, sy, acc1);
        }
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq4_xs_q8_1_m1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + warp * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 136;
    const uint8_t* wr0 = W + (size_t)n0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q8_1_qw* yb = xb + b * 8 + ib;
        const int* q8 = reinterpret_cast<const int*>(yb->qs);
        const int qa = __ldg(q8 + sub);
        const int qb = __ldg(q8 + 4 + sub);
        const float dx = __ldg(&yb->ds.x);

        const uint8_t* b0 = wr0 + (size_t)b * 136;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0)));
        const uint16_t sh0 = __ldg(reinterpret_cast<const uint16_t*>(b0 + 2));
        const uint8_t sl0 = __ldg(b0 + 4 + (ib >> 1));
        const int ls0 = (int)(((ib & 1) ? (sl0 >> 4) : (sl0 & 0x0fu)) | (((sh0 >> (2 * ib)) & 3u) << 4)) - 32;
        const uint32_t q40 = __ldg(reinterpret_cast<const uint32_t*>(b0 + 8 + ib * 16 + sub * 4));
        const int w0_lo = pack_iq4nl_4(q40 & 0x0fu, (q40 >> 8) & 0x0fu, (q40 >> 16) & 0x0fu, (q40 >> 24) & 0x0fu);
        const int w0_hi = pack_iq4nl_4((q40 >> 4) & 0x0fu, (q40 >> 12) & 0x0fu, (q40 >> 20) & 0x0fu, (q40 >> 28) & 0x0fu);
        acc0 = fmaf(dw0 * (float)ls0 * dx, (float)__dp4a(w0_lo, qa, __dp4a(w0_hi, qb, 0)), acc0);

        if (has1) {
            const uint8_t* b1 = wr1 + (size_t)b * 136;
            const float dw1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1)));
            const uint16_t sh1 = __ldg(reinterpret_cast<const uint16_t*>(b1 + 2));
            const uint8_t sl1 = __ldg(b1 + 4 + (ib >> 1));
            const int ls1 = (int)(((ib & 1) ? (sl1 >> 4) : (sl1 & 0x0fu)) | (((sh1 >> (2 * ib)) & 3u) << 4)) - 32;
            const uint32_t q41 = __ldg(reinterpret_cast<const uint32_t*>(b1 + 8 + ib * 16 + sub * 4));
            const int w1_lo = pack_iq4nl_4(q41 & 0x0fu, (q41 >> 8) & 0x0fu, (q41 >> 16) & 0x0fu, (q41 >> 24) & 0x0fu);
            const int w1_hi = pack_iq4nl_4((q41 >> 4) & 0x0fu, (q41 >> 12) & 0x0fu, (q41 >> 20) & 0x0fu, (q41 >> 28) & 0x0fu);
            acc1 = fmaf(dw1 * (float)ls1 * dx, (float)__dp4a(w1_lo, qa, __dp4a(w1_hi, qb, 0)), acc1);
        }
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void k_gemv_q8_0_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q8_0_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q8_0_soa_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q8_0_soa_q8_1_impl, W, X, Y, n, N, K);
}

}

__device__ __forceinline__ float e8m0_to_f32_half_dev(uint8_t e) {
    uint32_t bits = (e < 2u) ? (0x00200000u << e) : (((uint32_t)e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int mxfp4_unpack4_i8_dev(uint32_t nibs4) {
    const uint32_t mag = nibs4 & 0x7777u;
    const uint32_t sel = (nibs4 >> 3) & 0x1111u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0c080604u, mag);
    const uint32_t neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, mag);
    const uint32_t msk = __byte_perm(0x0000ff00u, 0u, sel);
    return (int)((pos & ~msk) | (neg & msk));
}

__device__ __forceinline__ int unpack_q3_k_scale_i8_dev(const uint8_t* sc, int idx) {
    const uint32_t a0 = (uint32_t)__ldg(sc + 0)
                      | ((uint32_t)__ldg(sc + 1) << 8)
                      | ((uint32_t)__ldg(sc + 2) << 16)
                      | ((uint32_t)__ldg(sc + 3) << 24);
    const uint32_t a1 = (uint32_t)__ldg(sc + 4)
                      | ((uint32_t)__ldg(sc + 5) << 8)
                      | ((uint32_t)__ldg(sc + 6) << 16)
                      | ((uint32_t)__ldg(sc + 7) << 24);
    const uint32_t a2 = (uint32_t)__ldg(sc + 8)
                      | ((uint32_t)__ldg(sc + 9) << 8)
                      | ((uint32_t)__ldg(sc + 10) << 16)
                      | ((uint32_t)__ldg(sc + 11) << 24);
    const uint32_t km1 = 0x03030303u;
    const uint32_t km2 = 0x0f0f0f0fu;
    const int grp = idx >> 2;
    const int sh = (idx & 3) * 8;
    uint32_t u = 0u;
    if (grp == 0) {
        u = (a0 & km2) | ((a2 & km1) << 4);
    } else if (grp == 1) {
        u = (a1 & km2) | (((a2 >> 2) & km1) << 4);
    } else if (grp == 2) {
        u = ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4);
    } else {
        u = ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4);
    }
    return (int)((u >> sh) & 0xffu) - 32;
}

template<int MT>
__device__ __forceinline__ void gemv_mxfp4_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 17;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 17;
        const float dw = e8m0_to_f32_half_dev(__ldg(blk));
        int wlo[4];
        int whi[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint8_t b0 = __ldg(blk + 1 + g * 4 + 0);
            const uint8_t b1 = __ldg(blk + 1 + g * 4 + 1);
            const uint8_t b2 = __ldg(blk + 1 + g * 4 + 2);
            const uint8_t b3 = __ldg(blk + 1 + g * 4 + 3);
            const uint32_t lo4 = (uint32_t)(b0 & 0x0fu)
                               | ((uint32_t)(b1 & 0x0fu) << 4)
                               | ((uint32_t)(b2 & 0x0fu) << 8)
                               | ((uint32_t)(b3 & 0x0fu) << 12);
            const uint32_t hi4 = (uint32_t)(b0 >> 4)
                               | ((uint32_t)(b1 >> 4) << 4)
                               | ((uint32_t)(b2 >> 4) << 8)
                               | ((uint32_t)(b3 >> 4) << 12);
            wlo[g] = mxfp4_unpack4_i8_dev(lo4);
            whi[g] = mxfp4_unpack4_i8_dev(hi4);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb + b;
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            int dp = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                dp = __dp4a(wlo[g], __ldg(qp + g), dp);
                dp = __dp4a(whi[g], __ldg(qp + 4 + g), dp);
            }
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q3_k_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 110;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    const int sub16 = lane >> 1;
    const int half8 = lane & 1;
    const int half = sub16 >> 3;
    const int sh_idx = (sub16 >> 1) & 3;
    const int shift = sh_idx * 2;
    const int hi16 = sub16 & 1;
    const uint8_t hm = (uint8_t)(1u << (half * 4 + sh_idx));
    const int l0 = hi16 * 16 + half8 * 8;
    const int qb_idx = sub16 >> 1;
    const int q8_off = (sub16 & 1) * 4 + half8 * 2;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 110;
        const float d_all = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 108)));
        const int sc = unpack_q3_k_scale_i8_dev(blk + 96, sub16);
        const float dl = d_all * (float)sc;
        int w0 = 0;
        int w1 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int l = l0 + j;
            const int q2 = (int)((__ldg(blk + 32 + half * 32 + l) >> shift) & 3u);
            const int q3 = q2 - ((__ldg(blk + l) & hm) ? 0 : 4);
            w0 |= ((int)(uint8_t)(int8_t)q3) << (j * 8);
            const int l2 = l0 + 4 + j;
            const int q2b = (int)((__ldg(blk + 32 + half * 32 + l2) >> shift) & 3u);
            const int q3b = q2b - ((__ldg(blk + l2) & hm) ? 0 : 4);
            w1 |= ((int)(uint8_t)(int8_t)q3b) << (j * 8);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb * 8 + (size_t)b * 8 + qb_idx;
            const int* qp = reinterpret_cast<const int*>(yb->qs) + q8_off;
            int dp = __dp4a(w0, __ldg(qp + 0), 0);
            dp = __dp4a(w1, __ldg(qp + 1), dp);
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q2_k_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 84;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    const int sub16 = lane >> 1;
    const int half8 = lane & 1;
    const int half = sub16 >> 3;
    const int sh_idx = (sub16 >> 1) & 3;
    const int shift = sh_idx * 2;
    const int hi16 = sub16 & 1;
    const int l0 = hi16 * 16 + half8 * 8;
    const int qb_idx = sub16 >> 1;
    const int q8_off = (sub16 & 1) * 4 + half8 * 2;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 84;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 80)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 82)));
        const uint8_t scb = __ldg(blk + sub16);
        const float dl = d * (float)(scb & 0x0fu);
        const float ml = dmin * (float)(scb >> 4);
        int w0 = 0;
        int w1 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t q2a = (__ldg(blk + 16 + half * 32 + l0 + j) >> shift) & 3u;
            w0 |= ((int)q2a) << (j * 8);
            const uint8_t q2b = (__ldg(blk + 16 + half * 32 + l0 + 4 + j) >> shift) & 3u;
            w1 |= ((int)q2b) << (j * 8);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb * 8 + (size_t)b * 8 + qb_idx;
            const int* qp = reinterpret_cast<const int*>(yb->qs) + q8_off;
            const int x0 = __ldg(qp + 0);
            const int x1 = __ldg(qp + 1);
            int dp = __dp4a(w0, x0, 0);
            dp = __dp4a(w1, x1, dp);
            int xs = __dp4a(0x01010101, x0, 0);
            xs = __dp4a(0x01010101, x1, xs);
            const float dx = __ldg(&yb->ds.x);
            acc[m] = fmaf(dl * dx, (float)dp, fmaf(-ml * dx, (float)xs, acc[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

extern "C" {

__global__ void k_gemv_mxfp4_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_mxfp4_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q3_k_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q3_k_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q2_k_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q2_k_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q4_k_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q4_k_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q5_k_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q5_k_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q6_k_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q6_k_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_iq4_nl_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq4_nl_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q2_0_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q2_0_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_iq4_xs_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq4_xs_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_iq3_s_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint32_t* __restrict__ iq3s_grid, int M, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq3_s_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_gemv_iq3_xxs_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint32_t* __restrict__ iq3xxs_grid, int M, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq3_xxs_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_gemv_iq2_s_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint64_t* __restrict__ iq2s_grid, int M, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq2_s_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_gemv_iq2_xs_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xs_grid, int M, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq2_xs_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_gemv_iq2_xxs_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xxs_grid, int M, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq2_xxs_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void __launch_bounds__(512, 2) k_gemv_iq1_m_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid, int M, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n = blockIdx.x * 16 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq1_m_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_dequant_bf16_f16(const uint16_t* __restrict__ W, __half* __restrict__ dst, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half_rn(bf16_to_f32(__ldg(W + idx)));
}

__global__ void k_dequant_q8_0_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 5;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 34;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
    dst[(size_t)blk_idx * 32 + lane] = __float2half_rn(d * (float)(int8_t)__ldg(blk + 2 + lane));
}

__global__ void k_dequant_q8_0_soa_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int total = N * (K >> 5);
    if (blk_idx >= total) return;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(W + (size_t)total * 32) + blk_idx));
    dst[(size_t)blk_idx * 32 + lane] = __float2half_rn(d * (float)(int8_t)__ldg(W + (size_t)blk_idx * 32 + lane));
}

__global__ void k_dequant_mxfp4_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 5;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 17;
    const float d = e8m0_to_f32_half_dev(__ldg(blk));
    const uint8_t qb = __ldg(blk + 1 + (lane & 15));
    const uint32_t nib = (lane < 16) ? (uint32_t)(qb & 0x0fu) : (uint32_t)(qb >> 4);
    const int8_t kv = (int8_t)(mxfp4_unpack4_i8_dev(nib) & 0xff);
    dst[(size_t)blk_idx * 32 + lane] = __float2half_rn(d * (float)kv);
}

__global__ void k_dequant_q3_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 110;
    const float d_all = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 108)));
    const int sub16 = lane >> 1;
    const int half8 = lane & 1;
    const int half = sub16 >> 3;
    const int sh_idx = (sub16 >> 1) & 3;
    const int shift = sh_idx * 2;
    const int hi16 = sub16 & 1;
    const uint8_t hm = (uint8_t)(1u << (half * 4 + sh_idx));
    const int l0 = hi16 * 16 + half8 * 8;
    const float dl = d_all * (float)unpack_q3_k_scale_i8_dev(blk + 96, sub16);
    __half* out = dst + (size_t)blk_idx * 256 + sub16 * 16 + half8 * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int l = l0 + j;
        const int q2 = (int)((__ldg(blk + 32 + half * 32 + l) >> shift) & 3u);
        const int q3 = q2 - ((__ldg(blk + l) & hm) ? 0 : 4);
        out[j] = __float2half_rn(dl * (float)q3);
    }
}

__global__ void k_dequant_q2_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 84;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 80)));
    const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 82)));
    const int sub16 = lane >> 1;
    const int half8 = lane & 1;
    const int half = sub16 >> 3;
    const int sh_idx = (sub16 >> 1) & 3;
    const int shift = sh_idx * 2;
    const int hi16 = sub16 & 1;
    const int l0 = hi16 * 16 + half8 * 8;
    const uint8_t scb = __ldg(blk + sub16);
    const float dl = d * (float)(scb & 0x0fu);
    const float ml = dmin * (float)(scb >> 4);
    __half* out = dst + (size_t)blk_idx * 256 + sub16 * 16 + half8 * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q2 = (int)((__ldg(blk + 16 + half * 32 + l0 + j) >> shift) & 3u);
        out[j] = __float2half_rn(dl * (float)q2 - ml);
    }
}

__global__ void k_dequant_q4_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 144;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
    const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    uint8_t sc, mn;
    get_scale_min_k4(ib, blk + 4, sc, mn);
    const float dl = d * (float)sc;
    const float ml = dmin * (float)mn;
    const uint8_t* qp = blk + 16 + grp64 * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256 + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = __ldg(qp + j);
        const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu));
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

__global__ void k_dequant_q5_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 176;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
    const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    const uint8_t hm = (uint8_t)(1u << ib);
    uint8_t sc, mn;
    get_scale_min_k4(ib, blk + 4, sc, mn);
    const float dl = d * (float)sc;
    const float ml = dmin * (float)mn;
    const uint8_t* qh = blk + 16 + sub * 8;
    const uint8_t* qs = blk + 48 + grp64 * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256 + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = __ldg(qs + j);
        const int h = (__ldg(qh + j) & hm) ? 16 : 0;
        const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu)) | h;
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

__global__ void k_dequant_q6_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 210;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);
    const float dl = d * (float)(int8_t)__ldg(blk + 192 + sc_idx);
    const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
    const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256 + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t l = __ldg(ql + j);
        const uint8_t h = (__ldg(qh + j) >> qh_sh) & 3u;
        const int q = (int)((is_hi ? (l >> 4) : (l & 0x0fu)) | (h << 4)) - 32;
        out[j] = __float2half_rn(dl * (float)q);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq4_nl_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int total = N * nb;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 18;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t qb = __ldg(blk + 2 + (lane & 15));
        const int8_t kv = s_lut[(lane < 16) ? (qb & 0x0fu) : (qb >> 4)];
        dst[(size_t)blk_idx * 32 + lane] = __float2half_rn(d * (float)kv);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_q2_0_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 6;
    const int total = N * nb;
    const int idx0 = lane * 2;
    const int sh = (idx0 & 3) << 1;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 18;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t qb = __ldg(blk + 2 + (idx0 >> 2));
        const int q0 = (int)((qb >> sh) & 3u) - 1;
        const int q1 = (int)((qb >> (sh + 2)) & 3u) - 1;
        __half* out = dst + (size_t)blk_idx * 64 + idx0;
        out[0] = __float2half_rn(d * (float)q0);
        out[1] = __float2half_rn(d * (float)q1);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq4_xs_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 136;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t sl_b = __ldg(blk + 4 + (ib >> 1));
        const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = dw * (float)ls;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk + 8 + ib * 16 + sub * 4));
        __half* out = dst + (size_t)blk_idx * 256 + ib * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = (qw >> (8 * j)) & 0xffu;
            out[sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb & 0x0fu]);
            out[16 + sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb >> 4]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_s_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3s_grid, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 110;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t q01 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + ib * 8 + l * 2));
        const uint8_t qh = __ldg(blk + 66 + ib);
        const uint32_t i0 = (uint32_t)(q01 & 0xffu) | ((((uint32_t)qh >> (2 * l)) & 1u) << 8);
        const uint32_t i1 = (uint32_t)(q01 >> 8) | ((((uint32_t)qh >> (2 * l + 1)) & 1u) << 8);
        const uint32_t sg = __ldg(blk + 74 + ib * 4 + l);
        const uint8_t sc_b = __ldg(blk + 106 + (ib >> 1));
        const float dl = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
        store_dequant8_f16_s8(dst + (size_t)blk_idx * 256 + lane * 8, make_uint2(s_grid[i0], s_grid[i1]), sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_xxs_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3xxs_grid, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 98;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * 0.25f;
        const uint16_t g01 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + ib * 8 + l * 2));
        const uint32_t aux = load_u32_ldg_aligned2(blk + 66 + ib * 4);
        const float dl = dw * (float)(2u * (aux >> 28) + 1u);
        store_dequant8_f16_s7(dst + (size_t)blk_idx * 256 + lane * 8, make_uint2(s_grid[g01 & 0xffu], s_grid[g01 >> 8]), (aux >> (7 * l)) & 127u, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_s_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2s_grid, int N, int K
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
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 82;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * 0.125f;
        const uint32_t ql = __ldg(blk + 2 + lane);
        const uint32_t sg = __ldg(blk + 34 + lane);
        const uint32_t qh = __ldg(blk + 66 + ib);
        const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
        const uint8_t sc_b = __ldg(blk + 74 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        store_dequant8_f16_s8(dst + (size_t)blk_idx * 256 + lane * 8, s_grid[idx], sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xs_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xs_grid, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 74;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * 0.125f;
        const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + lane * 2));
        const uint8_t sc_b = __ldg(blk + 66 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        store_dequant8_f16_s7(dst + (size_t)blk_idx * 256 + lane * 8, s_grid[qs & 511u], qs >> 9, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xxs_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xxs_grid, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 66;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * 0.125f;
        const uint8_t gidx = __ldg(blk + 2 + ib * 8 + l);
        const uint32_t aux1 = load_u32_ldg_aligned2(blk + 2 + ib * 8 + 4);
        const float dl = dw * (float)(2u * (aux1 >> 28) + 1u);
        store_dequant8_f16_s7(dst + (size_t)blk_idx * 256 + lane * 8, s_grid[gidx], (aux1 >> (7 * l)) & 127u, dl);
    }
}

__global__ void __launch_bounds__(512, 2) k_dequant_iq1_m_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq1s_grid, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int sc_pos = (ib >> 1) * 2;
    const int half_b = ib & 1;
    for (int blk_idx = blockIdx.x * 16 + warp; blk_idx < total; blk_idx += gridDim.x * 16) {
        const uint8_t* blk = W + (size_t)blk_idx * 56;
        const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t*>(blk + 48));
        const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t*>(blk + 50));
        const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(blk + 52));
        const uint16_t s3 = __ldg(reinterpret_cast<const uint16_t*>(blk + 54));
        const uint16_t d_bits = ((s0 >> 12) & 0x000fu) | (((s1 >> 12) & 0x000fu) << 4)
                              | (((s2 >> 12) & 0x000fu) << 8) | (((s3 >> 12) & 0x000fu) << 12);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint16_t sc_word = (sc_pos == 0) ? s0 : (sc_pos == 2) ? s1 : (sc_pos == 4) ? s2 : s3;
        const float dl = dw * (float)(2u * ((sc_word >> (half_b * 6 + ((l >= 2) ? 3 : 0))) & 7u) + 1u);
        const uint8_t ql = __ldg(blk + lane);
        const uint8_t qh_b = __ldg(blk + 32 + (lane >> 1));
        const uint8_t qh = (lane & 1) ? (qh_b >> 4) : (qh_b & 0x0fu);
        const uint2 gv = s_grid[(uint32_t)ql | ((uint32_t)(qh & 7u) << 8)];
        const float delta = (qh & 8u) ? -0.125f : 0.125f;
        __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j] = __float2half_rn(dl * ((float)(int8_t)((gv.x >> (8 * j)) & 0xffu) + delta));
            out[4 + j] = __float2half_rn(dl * ((float)(int8_t)((gv.y >> (8 * j)) & 0xffu) + delta));
        }
    }
}

__global__ void k_embed_gather_rows_f32(
    const uint8_t* __restrict__ W, const int* __restrict__ tok_ids, float* __restrict__ out,
    int M, int D, int ggml_ty
) {
    const int t = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M || tid >= D) return;
    const int tok = tok_ids[t];
    float val = 0.0f;
    if (ggml_ty == 0) {
        val = __ldg(reinterpret_cast<const float*>(W) + (size_t)tok * D + tid);
    } else if (ggml_ty == 1) {
        val = __half2float(__ldg(reinterpret_cast<const __half*>(W) + (size_t)tok * D + tid));
    } else if (ggml_ty == 30) {
        val = bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(W) + (size_t)tok * D + tid));
    } else if (ggml_ty == 8) {
        const int nb = D >> 5;
        const int b = tid >> 5;
        const int l = tid & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 34;
        val = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * (float)(int8_t)__ldg(blk + 2 + l);
    } else if (ggml_ty == 20) {
        const int nb = D >> 5;
        const int b = tid >> 5;
        const int l = tid & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 18;
        const uint8_t qb = __ldg(blk + 2 + (l & 15));
        val = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * (float)c_kvalues_iq4nl[(l < 16) ? (qb & 0x0fu) : (qb >> 4)];
    } else if (ggml_ty == 12) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int ib = off >> 5;
        const int grp64 = ib >> 1;
        const int is_hi = ib & 1;
        const int l = off & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 144;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
        uint8_t sc, mn;
        get_scale_min_k4(ib, blk + 4, sc, mn);
        const uint8_t qb = __ldg(blk + 16 + grp64 * 32 + l);
        val = d * (float)sc * (float)(is_hi ? (qb >> 4) : (qb & 0x0fu)) - dmin * (float)mn;
    } else if (ggml_ty == 13) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int ib = off >> 5;
        const int grp64 = ib >> 1;
        const int is_hi = ib & 1;
        const int l = off & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 176;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
        uint8_t sc, mn;
        get_scale_min_k4(ib, blk + 4, sc, mn);
        const uint8_t qb = __ldg(blk + 48 + grp64 * 32 + l);
        const int h = (__ldg(blk + 16 + l) & (1u << ib)) ? 16 : 0;
        val = d * (float)sc * (float)((int)(is_hi ? (qb >> 4) : (qb & 0x0fu)) | h) - dmin * (float)mn;
    } else if (ggml_ty == 14) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int ib = off >> 5;
        const int half_idx = ib >> 2;
        const int q_part = ib & 3;
        const int is_hi = q_part >> 1;
        const int ql_off = (q_part & 1) * 32;
        const int l = off & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 210;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
        const int sc_idx = half_idx * 8 + q_part * 2 + (l >> 4);
        const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
        const uint8_t ql = __ldg(blk + half_idx * 64 + ql_off + l);
        const uint8_t qh = (__ldg(blk + 128 + half_idx * 32 + l) >> (q_part * 2)) & 3u;
        const int q = (int)((is_hi ? (ql >> 4) : (ql & 0x0fu)) | (qh << 4)) - 32;
        val = d * (float)sc * (float)q;
    } else if (ggml_ty == 23) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int ib = off >> 5;
        const int l = off & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 136;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t sl_b = __ldg(blk + 4 + (ib >> 1));
        const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const uint8_t qb = __ldg(blk + 8 + ib * 16 + (l & 15));
        val = d * (float)ls * (float)c_kvalues_iq4nl[(l < 16) ? (qb & 0x0fu) : (qb >> 4)];
    } else if (ggml_ty == 42) {
        const int nb = D >> 6;
        const int b = tid >> 6;
        const int l = tid & 63;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 18;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t qb = __ldg(blk + 2 + (l >> 2));
        const int q = (int)((qb >> ((l & 3) << 1)) & 3u) - 1;
        val = d * (float)q;
    } else if (ggml_ty == 39) {
        const int nb = D >> 5;
        const int b = tid >> 5;
        const int l = tid & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 17;
        const float d = e8m0_to_f32_half_dev(__ldg(blk));
        const uint8_t qb = __ldg(blk + 1 + (l & 15));
        const uint32_t nib = (l < 16) ? (uint32_t)(qb & 0x0fu) : (uint32_t)(qb >> 4);
        const int8_t kv = (int8_t)(mxfp4_unpack4_i8_dev(nib) & 0xff);
        val = d * (float)kv;
    } else if (ggml_ty == 11) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int sub16 = off >> 4;
        const int half = sub16 >> 3;
        const int sh_idx = (sub16 >> 1) & 3;
        const int hi16 = sub16 & 1;
        const int l = hi16 * 16 + (off & 15);
        const uint8_t hm = (uint8_t)(1u << (half * 4 + sh_idx));
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 110;
        const float d_all = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 108)));
        const float dl = d_all * (float)unpack_q3_k_scale_i8_dev(blk + 96, sub16);
        const int q2 = (int)((__ldg(blk + 32 + half * 32 + l) >> (sh_idx * 2)) & 3u);
        const int q3 = q2 - ((__ldg(blk + l) & hm) ? 0 : 4);
        val = dl * (float)q3;
    } else if (ggml_ty == 10) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int sub16 = off >> 4;
        const int half = sub16 >> 3;
        const int sh_idx = (sub16 >> 1) & 3;
        const int hi16 = sub16 & 1;
        const int l = hi16 * 16 + (off & 15);
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 84;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 80)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 82)));
        const uint8_t scb = __ldg(blk + sub16);
        const int q2 = (int)((__ldg(blk + 16 + half * 32 + l) >> (sh_idx * 2)) & 3u);
        val = d * (float)(scb & 0x0fu) * (float)q2 - dmin * (float)(scb >> 4);
    }
    out[(size_t)t * D + tid] = val;
}

}
