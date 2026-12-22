template<int MT>
__device__ __forceinline__ void muse_gemv_q4_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 144u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int b = b0 + half;
        if (b < nb) {
            const uint8_t* blk = wr + (size_t)b * 144u;
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + h_lane * 8));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
            muse_get_scale_min_k4_u32(ib_lo, hdr.y, hdr.z, hdr.w, sc_lo, mn_lo);
            muse_get_scale_min_k4_u32(ib_hi, hdr.y, hdr.z, hdr.w, sc_hi, mn_hi);
            const float d_sc_lo = dd.x * (float)sc_lo;
            const float dm_mn_lo = dd.y * (float)mn_lo;
            const float d_sc_hi = dd.x * (float)sc_hi;
            const float dm_mn_hi = dd.y * (float)mn_hi;
            const int w_lo0 = (int)(qv.x & 0x0f0f0f0fu);
            const int w_lo1 = (int)(qv.y & 0x0f0f0f0fu);
            const int w_hi0 = (int)((qv.x >> 4) & 0x0f0f0f0fu);
            const int w_hi1 = (int)((qv.y >> 4) & 0x0f0f0f0fu);

            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const muse_block_q8_1* yb_lo = xb + (size_t)m * (size_t)nb32 + (size_t)b * 8u + ib_lo;
                const muse_block_q8_1* yb_hi = yb_lo + 1;
                const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(yb_lo->qs) + sub);
                const float2 ds_lo = __ldg(&yb_lo->ds);
                const int dp_lo = __dp4a(w_lo0, q8_lo.x, __dp4a(w_lo1, q8_lo.y, 0));
                acc[m] = fmaf(d_sc_lo * ds_lo.x, (float)dp_lo, acc[m]);
                const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(yb_hi->qs) + sub);
                const float2 ds_hi = __ldg(&yb_hi->ds);
                const int dp_hi = __dp4a(w_hi0, q8_hi.x, __dp4a(w_hi1, q8_hi.y, 0));
                acc[m] = fmaf(d_sc_hi * ds_hi.x, (float)dp_hi, acc[m]);
                if (sub == 0) {
                    acc[m] = fmaf(-dm_mn_lo, ds_lo.y, acc[m]);
                    acc[m] = fmaf(-dm_mn_hi, ds_hi.y, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void muse_gemv_q4_k_small_n_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K,
    float s_warp[8][8]
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 144u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b0 = wid * 2; b0 < nb; b0 += 16) {
        const int b = b0 + half;
        if (b < nb) {
            const uint8_t* blk = wr + (size_t)b * 144u;
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + h_lane * 8));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
            muse_get_scale_min_k4_u32(ib_lo, hdr.y, hdr.z, hdr.w, sc_lo, mn_lo);
            muse_get_scale_min_k4_u32(ib_hi, hdr.y, hdr.z, hdr.w, sc_hi, mn_hi);
            const float d_sc_lo = dd.x * (float)sc_lo;
            const float dm_mn_lo = dd.y * (float)mn_lo;
            const float d_sc_hi = dd.x * (float)sc_hi;
            const float dm_mn_hi = dd.y * (float)mn_hi;
            const int w_lo0 = (int)(qv.x & 0x0f0f0f0fu);
            const int w_lo1 = (int)(qv.y & 0x0f0f0f0fu);
            const int w_hi0 = (int)((qv.x >> 4) & 0x0f0f0f0fu);
            const int w_hi1 = (int)((qv.y >> 4) & 0x0f0f0f0fu);

            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const muse_block_q8_1* yb_lo = xb + (size_t)m * (size_t)nb32 + (size_t)b * 8u + ib_lo;
                const muse_block_q8_1* yb_hi = yb_lo + 1;
                const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(yb_lo->qs) + sub);
                const float2 ds_lo = __ldg(&yb_lo->ds);
                const int dp_lo = __dp4a(w_lo0, q8_lo.x, __dp4a(w_lo1, q8_lo.y, 0));
                acc[m] = fmaf(d_sc_lo * ds_lo.x, (float)dp_lo, acc[m]);
                const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(yb_hi->qs) + sub);
                const float2 ds_hi = __ldg(&yb_hi->ds);
                const int dp_hi = __dp4a(w_hi0, q8_hi.x, __dp4a(w_hi1, q8_hi.y, 0));
                acc[m] = fmaf(d_sc_hi * ds_hi.x, (float)dp_hi, acc[m]);
                if (sub == 0) {
                    acc[m] = fmaf(-dm_mn_lo, ds_lo.y, acc[m]);
                    acc[m] = fmaf(-dm_mn_hi, ds_hi.y, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            s_warp[m][wid] = v;
        }
    }
    __syncthreads();

    if (wid < MT) {
        float tot = (lane < 8) ? s_warp[wid][lane] : 0.0f;
        tot = muse_warp_reduce_sum(tot);
        if (lane == 0) {
            Y[(size_t)wid * (size_t)N + n] = tot;
        }
    }
}

template<int MT>
__device__ __forceinline__ void muse_gemv_q4_0_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 18u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 18u;
        const uint16_t dh = __ldcs(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t q0 = muse_load_u32_ldcs_aligned2(blk + 2);
        const uint32_t q1 = muse_load_u32_ldcs_aligned2(blk + 6);
        const uint32_t q2 = muse_load_u32_ldcs_aligned2(blk + 10);
        const uint32_t q3 = muse_load_u32_ldcs_aligned2(blk + 14);
        const int lo0 = (int)(q0 & 0x0f0f0f0fu);
        const int hi0 = (int)((q0 >> 4) & 0x0f0f0f0fu);
        const int lo1 = (int)(q1 & 0x0f0f0f0fu);
        const int hi1 = (int)((q1 >> 4) & 0x0f0f0f0fu);
        const int lo2 = (int)(q2 & 0x0f0f0f0fu);
        const int hi2 = (int)((q2 >> 4) & 0x0f0f0f0fu);
        const int lo3 = (int)(q3 & 0x0f0f0f0fu);
        const int hi3 = (int)((q3 >> 4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
            const float2 ds = __ldg(&yb->ds);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            int dp = __dp4a(lo0, x0.x, 0);
            dp = __dp4a(lo1, x0.y, dp);
            dp = __dp4a(lo2, x1.x, dp);
            dp = __dp4a(lo3, x1.y, dp);
            dp = __dp4a(hi0, x2.x, dp);
            dp = __dp4a(hi1, x2.y, dp);
            dp = __dp4a(hi2, x3.x, dp);
            dp = __dp4a(hi3, x3.y, dp);
            acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -8.0f * ds.y), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void muse_gemv_q4_0_small_n_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K,
    float s_warp[8][8]
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 18u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = tid; b < nb; b += 256) {
        const uint8_t* blk = wr + (size_t)b * 18u;
        const uint16_t dh = __ldcs(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint32_t q0 = muse_load_u32_ldcs_aligned2(blk + 2);
        const uint32_t q1 = muse_load_u32_ldcs_aligned2(blk + 6);
        const uint32_t q2 = muse_load_u32_ldcs_aligned2(blk + 10);
        const uint32_t q3 = muse_load_u32_ldcs_aligned2(blk + 14);
        const int lo0 = (int)(q0 & 0x0f0f0f0fu);
        const int hi0 = (int)((q0 >> 4) & 0x0f0f0f0fu);
        const int lo1 = (int)(q1 & 0x0f0f0f0fu);
        const int hi1 = (int)((q1 >> 4) & 0x0f0f0f0fu);
        const int lo2 = (int)(q2 & 0x0f0f0f0fu);
        const int hi2 = (int)((q2 >> 4) & 0x0f0f0f0fu);
        const int lo3 = (int)(q3 & 0x0f0f0f0fu);
        const int hi3 = (int)((q3 >> 4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
            const float2 ds = __ldg(&yb->ds);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            int dp = __dp4a(lo0, x0.x, 0);
            dp = __dp4a(lo1, x0.y, dp);
            dp = __dp4a(lo2, x1.x, dp);
            dp = __dp4a(lo3, x1.y, dp);
            dp = __dp4a(hi0, x2.x, dp);
            dp = __dp4a(hi1, x2.y, dp);
            dp = __dp4a(hi2, x3.x, dp);
            dp = __dp4a(hi3, x3.y, dp);
            acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -8.0f * ds.y), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            s_warp[m][wid] = v;
        }
    }
    __syncthreads();

    if (wid < MT) {
        float tot = (lane < 8) ? s_warp[wid][lane] : 0.0f;
        tot = muse_warp_reduce_sum(tot);
        if (lane == 0) {
            Y[(size_t)wid * (size_t)N + n] = tot;
        }
    }
}

template<int MT>
__device__ __forceinline__ void muse_gemv_q4_0_soa_q8_1_impl(
    const uint8_t* __restrict__ W_soa,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const uint4* qs_all = reinterpret_cast<const uint4*>(W_soa);
    const uint16_t* d_all = reinterpret_cast<const uint16_t*>(W_soa + total_blks * 16u);
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = lane; b < nb; b += 32) {
        const size_t bi = (size_t)n * (size_t)nb + (size_t)b;
        const uint4 q4 = __ldcs(qs_all + bi);
        const uint16_t dh = __ldcs(d_all + bi);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const int lo0 = (int)(q4.x & 0x0f0f0f0fu);
        const int hi0 = (int)((q4.x >> 4) & 0x0f0f0f0fu);
        const int lo1 = (int)(q4.y & 0x0f0f0f0fu);
        const int hi1 = (int)((q4.y >> 4) & 0x0f0f0f0fu);
        const int lo2 = (int)(q4.z & 0x0f0f0f0fu);
        const int hi2 = (int)((q4.z >> 4) & 0x0f0f0f0fu);
        const int lo3 = (int)(q4.w & 0x0f0f0f0fu);
        const int hi3 = (int)((q4.w >> 4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
            const float2 ds = __ldg(&yb->ds);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            int dp = __dp4a(lo0, x0.x, 0);
            dp = __dp4a(lo1, x0.y, dp);
            dp = __dp4a(lo2, x1.x, dp);
            dp = __dp4a(lo3, x1.y, dp);
            dp = __dp4a(hi0, x2.x, dp);
            dp = __dp4a(hi1, x2.y, dp);
            dp = __dp4a(hi2, x3.x, dp);
            dp = __dp4a(hi3, x3.y, dp);
            acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -8.0f * ds.y), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void muse_gemv_q8_0_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 34u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int grp = lane >> 3;
    const int sub = lane & 7;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = grp; b < nb; b += 4) {
        const uint8_t* blk = wr + (size_t)b * 34u;
        const uint16_t dh = __ldcs(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const int w4 = (int)muse_load_u32_ldcs_aligned2(blk + 2 + sub * 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
            const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
            const int dp = __dp4a(w4, q4, 0);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void muse_gemv_q8_0_small_n_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K,
    float s_warp[8][8]
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 34u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int grp = wid * 4 + (lane >> 3);
    const int sub = lane & 7;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = grp; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 34u;
        const uint16_t dh = __ldcs(reinterpret_cast<const uint16_t*>(blk));
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
        const int w4 = (int)muse_load_u32_ldcs_aligned2(blk + 2 + sub * 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
            const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
            const int dp = __dp4a(w4, q4, 0);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            s_warp[m][wid] = v;
        }
    }
    __syncthreads();

    if (wid < MT) {
        float tot = (lane < 8) ? s_warp[wid][lane] : 0.0f;
        tot = muse_warp_reduce_sum(tot);
        if (lane == 0) {
            Y[(size_t)wid * (size_t)N + n] = tot;
        }
    }
}

template<int MT>
__device__ __forceinline__ void muse_gemv_q5_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 176u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 176u;
        uint4 hdr = make_uint4(0u, 0u, 0u, 0u);
        if (lane == 0) {
            hdr = __ldcs(reinterpret_cast<const uint4*>(blk));
        }
        const uint32_t dd_bits = __shfl_sync(0xffffffffu, hdr.x, 0);
        const uint32_t sc0 = __shfl_sync(0xffffffffu, hdr.y, 0);
        const uint32_t sc1 = __shfl_sync(0xffffffffu, hdr.z, 0);
        const uint32_t sc2 = __shfl_sync(0xffffffffu, hdr.w, 0);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dd_bits));
        uint8_t sc, mn;
        muse_get_scale_min_k4_u32(ib, sc0, sc1, sc2, sc, mn);
        const float d_sc = dd.x * (float)sc;
        const float dm_mn = dd.y * (float)mn;
        const uint2 qh_v = __ldg(reinterpret_cast<const uint2*>(blk + 16 + sub * 8));
        const uint2 qs_v = __ldg(reinterpret_cast<const uint2*>(blk + 48 + grp64 * 32 + sub * 8));
        const uint32_t hb0 = ((qh_v.x >> ib) & 0x01010101u) << 4;
        const uint32_t hb1 = ((qh_v.y >> ib) & 0x01010101u) << 4;
        const uint32_t w0 = ((is_hi ? (qs_v.x >> 4) : qs_v.x) & 0x0f0f0f0fu) | hb0;
        const uint32_t w1 = ((is_hi ? (qs_v.y >> 4) : qs_v.y) & 0x0f0f0f0fu) | hb1;

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb32 + (size_t)b * 8u + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a((int)w0, q8.x, __dp4a((int)w1, q8.y, 0));
            const float2 ds = __ldg(&yb->ds);
            acc[m] = fmaf(d_sc * ds.x, (float)dp, acc[m]);
            if (sub == 0) {
                acc[m] = fmaf(-dm_mn, ds.y, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void muse_gemv_q6_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 210u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);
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
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 210u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
        const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
        const float d_sc = d * (float)sc;
        const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
        const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
        const uint32_t ql0 = muse_load_u32_ldg_aligned2(ql);
        const uint32_t ql1 = muse_load_u32_ldg_aligned2(ql + 4);
        const uint32_t qh0 = muse_load_u32_ldg_aligned2(qh);
        const uint32_t qh1 = muse_load_u32_ldg_aligned2(qh + 4);
        const uint32_t u0 = ((is_hi_nib ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu)
            | (((qh0 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u1 = ((is_hi_nib ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu)
            | (((qh1 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t w0 = (u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u);
        const uint32_t w1 = (u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb32 + (size_t)b * 8u + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a((int)w0, q8.x, __dp4a((int)w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void muse_gemv_f32_impl(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const float* wr = W + (size_t)n * (size_t)K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    const bool aligned16 = ((K & 3) == 0)
        && ((((uintptr_t)wr | (uintptr_t)X) & 15u) == 0u)
        && (((size_t)K * sizeof(float) & 15u) == 0u);
    if (aligned16) {
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = __ldcs(reinterpret_cast<const float4*>(wr + k));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * (size_t)K + k));
                acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wv = __ldcs(wr + k);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)m * (size_t)K + k), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = muse_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = v;
        }
    }
}

union MuseSwigluTcSmem {
    struct {
        int8_t x[2][32][36];
        int8_t w[2][32][36];
        float xd[2][32];
        float xs[2][32];
        float wd[8][32];
        float wb[8][32];
    } mm;
    float mid[32][32];
};

extern "C" {

__global__ void __launch_bounds__(128, 8) k_muse_gemv_q4_k_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    if (n0 >= N || K <= 0 || (K & 255) != 0) {
        return;
    }

    const int lane = (int)threadIdx.x & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;

    const int nb = K >> 8;
    const int nb_even = nb & ~1;
    const size_t row_bytes = (size_t)nb * 144u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    const bool v1 = (n0 + 1 < N);
    const uint8_t* w0_row = W + (size_t)n0 * row_bytes;
    const uint8_t* w1_row = v1 ? (w0_row + row_bytes) : w0_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const uint8_t* blk0 = w0_row + (size_t)half * 144u;
    const uint8_t* blk1 = w1_row + (size_t)half * 144u;
    const muse_block_q8_1* yb_lo = xb + (size_t)half * 8u + ib_lo;

    if (v1) {
        #pragma unroll 1
        for (int b0 = 0; b0 < nb_even; b0 += 2) {
            const muse_block_q8_1* yb_hi = yb_lo + 1;
            const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
            const uint2 qv0 = __ldg(reinterpret_cast<const uint2*>(blk0 + 16 + h_lane * 8));
            const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
            const uint2 qv1 = __ldg(reinterpret_cast<const uint2*>(blk1 + 16 + h_lane * 8));
            const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(yb_lo->qs) + sub);
            const float2 ds_lo = __ldg(&yb_lo->ds);
            const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(yb_hi->qs) + sub);
            const float2 ds_hi = __ldg(&yb_hi->ds);

            {
                const int dp_lo = __dp4a((int)(qv0.x & 0x0f0f0f0fu), q8_lo.x, __dp4a((int)(qv0.y & 0x0f0f0f0fu), q8_lo.y, 0));
                const int dp_hi = __dp4a((int)((qv0.x >> 4) & 0x0f0f0f0fu), q8_hi.x, __dp4a((int)((qv0.y >> 4) & 0x0f0f0f0fu), q8_hi.y, 0));
                const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr0.x));
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                muse_get_scale_min_k4_u32(ib_lo, hdr0.y, hdr0.z, hdr0.w, sc_lo, mn_lo);
                muse_get_scale_min_k4_u32(ib_hi, hdr0.y, hdr0.z, hdr0.w, sc_hi, mn_hi);
                acc0 = fmaf((dd.x * (float)sc_lo) * ds_lo.x, (float)dp_lo, acc0);
                acc0 = fmaf((dd.x * (float)sc_hi) * ds_hi.x, (float)dp_hi, acc0);
                if (sub == 0) {
                    acc0 = fmaf(-(dd.y * (float)mn_lo), ds_lo.y, acc0);
                    acc0 = fmaf(-(dd.y * (float)mn_hi), ds_hi.y, acc0);
                }
            }
            {
                const int dp_lo = __dp4a((int)(qv1.x & 0x0f0f0f0fu), q8_lo.x, __dp4a((int)(qv1.y & 0x0f0f0f0fu), q8_lo.y, 0));
                const int dp_hi = __dp4a((int)((qv1.x >> 4) & 0x0f0f0f0fu), q8_hi.x, __dp4a((int)((qv1.y >> 4) & 0x0f0f0f0fu), q8_hi.y, 0));
                const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr1.x));
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                muse_get_scale_min_k4_u32(ib_lo, hdr1.y, hdr1.z, hdr1.w, sc_lo, mn_lo);
                muse_get_scale_min_k4_u32(ib_hi, hdr1.y, hdr1.z, hdr1.w, sc_hi, mn_hi);
                acc1 = fmaf((dd.x * (float)sc_lo) * ds_lo.x, (float)dp_lo, acc1);
                acc1 = fmaf((dd.x * (float)sc_hi) * ds_hi.x, (float)dp_hi, acc1);
                if (sub == 0) {
                    acc1 = fmaf(-(dd.y * (float)mn_lo), ds_lo.y, acc1);
                    acc1 = fmaf(-(dd.y * (float)mn_hi), ds_hi.y, acc1);
                }
            }

            blk0 += 288u;
            blk1 += 288u;
            yb_lo += 16;
        }
        if ((nb & 1) != 0 && half == 0) {
            const muse_block_q8_1* yb_hi = yb_lo + 1;
            const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
            const uint2 qv0 = __ldg(reinterpret_cast<const uint2*>(blk0 + 16 + h_lane * 8));
            const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
            const uint2 qv1 = __ldg(reinterpret_cast<const uint2*>(blk1 + 16 + h_lane * 8));
            const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(yb_lo->qs) + sub);
            const float2 ds_lo = __ldg(&yb_lo->ds);
            const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(yb_hi->qs) + sub);
            const float2 ds_hi = __ldg(&yb_hi->ds);
            {
                const int dp_lo = __dp4a((int)(qv0.x & 0x0f0f0f0fu), q8_lo.x, __dp4a((int)(qv0.y & 0x0f0f0f0fu), q8_lo.y, 0));
                const int dp_hi = __dp4a((int)((qv0.x >> 4) & 0x0f0f0f0fu), q8_hi.x, __dp4a((int)((qv0.y >> 4) & 0x0f0f0f0fu), q8_hi.y, 0));
                const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr0.x));
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                muse_get_scale_min_k4_u32(ib_lo, hdr0.y, hdr0.z, hdr0.w, sc_lo, mn_lo);
                muse_get_scale_min_k4_u32(ib_hi, hdr0.y, hdr0.z, hdr0.w, sc_hi, mn_hi);
                acc0 = fmaf((dd.x * (float)sc_lo) * ds_lo.x, (float)dp_lo, acc0);
                acc0 = fmaf((dd.x * (float)sc_hi) * ds_hi.x, (float)dp_hi, acc0);
                if (sub == 0) {
                    acc0 = fmaf(-(dd.y * (float)mn_lo), ds_lo.y, acc0);
                    acc0 = fmaf(-(dd.y * (float)mn_hi), ds_hi.y, acc0);
                }
            }
            {
                const int dp_lo = __dp4a((int)(qv1.x & 0x0f0f0f0fu), q8_lo.x, __dp4a((int)(qv1.y & 0x0f0f0f0fu), q8_lo.y, 0));
                const int dp_hi = __dp4a((int)((qv1.x >> 4) & 0x0f0f0f0fu), q8_hi.x, __dp4a((int)((qv1.y >> 4) & 0x0f0f0f0fu), q8_hi.y, 0));
                const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr1.x));
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                muse_get_scale_min_k4_u32(ib_lo, hdr1.y, hdr1.z, hdr1.w, sc_lo, mn_lo);
                muse_get_scale_min_k4_u32(ib_hi, hdr1.y, hdr1.z, hdr1.w, sc_hi, mn_hi);
                acc1 = fmaf((dd.x * (float)sc_lo) * ds_lo.x, (float)dp_lo, acc1);
                acc1 = fmaf((dd.x * (float)sc_hi) * ds_hi.x, (float)dp_hi, acc1);
                if (sub == 0) {
                    acc1 = fmaf(-(dd.y * (float)mn_lo), ds_lo.y, acc1);
                    acc1 = fmaf(-(dd.y * (float)mn_hi), ds_hi.y, acc1);
                }
            }
        }
    } else {
        for (int b0 = 0; b0 < nb; b0 += 2) {
            if (b0 + half < nb) {
                const muse_block_q8_1* yb_hi = yb_lo + 1;
                const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
                const uint2 qv0 = __ldg(reinterpret_cast<const uint2*>(blk0 + 16 + h_lane * 8));
                const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(yb_lo->qs) + sub);
                const float2 ds_lo = __ldg(&yb_lo->ds);
                const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(yb_hi->qs) + sub);
                const float2 ds_hi = __ldg(&yb_hi->ds);
                const int dp_lo = __dp4a((int)(qv0.x & 0x0f0f0f0fu), q8_lo.x, __dp4a((int)(qv0.y & 0x0f0f0f0fu), q8_lo.y, 0));
                const int dp_hi = __dp4a((int)((qv0.x >> 4) & 0x0f0f0f0fu), q8_hi.x, __dp4a((int)((qv0.y >> 4) & 0x0f0f0f0fu), q8_hi.y, 0));
                const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr0.x));
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                muse_get_scale_min_k4_u32(ib_lo, hdr0.y, hdr0.z, hdr0.w, sc_lo, mn_lo);
                muse_get_scale_min_k4_u32(ib_hi, hdr0.y, hdr0.z, hdr0.w, sc_hi, mn_hi);
                acc0 = fmaf((dd.x * (float)sc_lo) * ds_lo.x, (float)dp_lo, acc0);
                acc0 = fmaf((dd.x * (float)sc_hi) * ds_hi.x, (float)dp_hi, acc0);
                if (sub == 0) {
                    acc0 = fmaf(-(dd.y * (float)mn_lo), ds_lo.y, acc0);
                    acc0 = fmaf(-(dd.y * (float)mn_hi), ds_hi.y, acc0);
                }
            }
            blk0 += 288u;
            yb_lo += 16;
        }
    }

    const float r0 = muse_warp_reduce_sum(acc0);
    const float r1 = muse_warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = r0;
        if (v1) {
            Y[n0 + 1] = r1;
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_gemv_q4_k_q8_1_mt2(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    if (n0 >= N || K <= 0 || (K & 255) != 0) {
        return;
    }

    const int lane = (int)threadIdx.x & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;

    const int nb = K >> 8;
    const size_t nb32 = (size_t)(K >> 5);
    const size_t row_bytes = (size_t)nb * 144u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    const bool v1 = (n0 + 1 < N);
    const uint8_t* blk0 = W + (size_t)n0 * row_bytes + (size_t)half * 144u;
    const uint8_t* blk1 = (v1 ? (W + (size_t)(n0 + 1) * row_bytes) : (W + (size_t)n0 * row_bytes)) + (size_t)half * 144u;
    const muse_block_q8_1* yb0 = xb + (size_t)half * 8u + ib_lo;

    float a00 = 0.0f, a01 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 2) {
        if (b0 + half < nb) {
            const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
            const uint2 qv0 = __ldg(reinterpret_cast<const uint2*>(blk0 + 16 + h_lane * 8));
            const uint4 hdr1 = v1 ? __ldg(reinterpret_cast<const uint4*>(blk1)) : make_uint4(0u, 0u, 0u, 0u);
            const uint2 qv1 = v1 ? __ldg(reinterpret_cast<const uint2*>(blk1 + 16 + h_lane * 8)) : make_uint2(0u, 0u);

            const float2 dd0 = __half22float2(*reinterpret_cast<const __half2*>(&hdr0.x));
            uint8_t s0_lo, m0_lo, s0_hi, m0_hi;
            muse_get_scale_min_k4_u32(ib_lo, hdr0.y, hdr0.z, hdr0.w, s0_lo, m0_lo);
            muse_get_scale_min_k4_u32(ib_hi, hdr0.y, hdr0.z, hdr0.w, s0_hi, m0_hi);
            const float d0_lo = dd0.x * (float)s0_lo;
            const float b0_lo = dd0.y * (float)m0_lo;
            const float d0_hi = dd0.x * (float)s0_hi;
            const float b0_hi = dd0.y * (float)m0_hi;
            const int w0_lo0 = (int)(qv0.x & 0x0f0f0f0fu);
            const int w0_lo1 = (int)(qv0.y & 0x0f0f0f0fu);
            const int w0_hi0 = (int)((qv0.x >> 4) & 0x0f0f0f0fu);
            const int w0_hi1 = (int)((qv0.y >> 4) & 0x0f0f0f0fu);

            float d1_lo = 0.0f, b1_lo = 0.0f, d1_hi = 0.0f, b1_hi = 0.0f;
            int w1_lo0 = 0, w1_lo1 = 0, w1_hi0 = 0, w1_hi1 = 0;
            if (v1) {
                const float2 dd1 = __half22float2(*reinterpret_cast<const __half2*>(&hdr1.x));
                uint8_t s1_lo, m1_lo, s1_hi, m1_hi;
                muse_get_scale_min_k4_u32(ib_lo, hdr1.y, hdr1.z, hdr1.w, s1_lo, m1_lo);
                muse_get_scale_min_k4_u32(ib_hi, hdr1.y, hdr1.z, hdr1.w, s1_hi, m1_hi);
                d1_lo = dd1.x * (float)s1_lo;
                b1_lo = dd1.y * (float)m1_lo;
                d1_hi = dd1.x * (float)s1_hi;
                b1_hi = dd1.y * (float)m1_hi;
                w1_lo0 = (int)(qv1.x & 0x0f0f0f0fu);
                w1_lo1 = (int)(qv1.y & 0x0f0f0f0fu);
                w1_hi0 = (int)((qv1.x >> 4) & 0x0f0f0f0fu);
                w1_hi1 = (int)((qv1.y >> 4) & 0x0f0f0f0fu);
            }

            {
                const muse_block_q8_1* ym_lo = yb0;
                const muse_block_q8_1* ym_hi = ym_lo + 1;
                const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(ym_lo->qs) + sub);
                const float2 ds_lo = __ldg(&ym_lo->ds);
                const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(ym_hi->qs) + sub);
                const float2 ds_hi = __ldg(&ym_hi->ds);
                a00 = fmaf(d0_lo * ds_lo.x, (float)__dp4a(w0_lo0, q8_lo.x, __dp4a(w0_lo1, q8_lo.y, 0)), a00);
                a00 = fmaf(d0_hi * ds_hi.x, (float)__dp4a(w0_hi0, q8_hi.x, __dp4a(w0_hi1, q8_hi.y, 0)), a00);
                if (sub == 0) {
                    a00 = fmaf(-b0_lo, ds_lo.y, a00);
                    a00 = fmaf(-b0_hi, ds_hi.y, a00);
                }
                if (v1) {
                    a10 = fmaf(d1_lo * ds_lo.x, (float)__dp4a(w1_lo0, q8_lo.x, __dp4a(w1_lo1, q8_lo.y, 0)), a10);
                    a10 = fmaf(d1_hi * ds_hi.x, (float)__dp4a(w1_hi0, q8_hi.x, __dp4a(w1_hi1, q8_hi.y, 0)), a10);
                    if (sub == 0) {
                        a10 = fmaf(-b1_lo, ds_lo.y, a10);
                        a10 = fmaf(-b1_hi, ds_hi.y, a10);
                    }
                }
            }
            {
                const muse_block_q8_1* ym_lo = yb0 + nb32;
                const muse_block_q8_1* ym_hi = ym_lo + 1;
                const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(ym_lo->qs) + sub);
                const float2 ds_lo = __ldg(&ym_lo->ds);
                const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(ym_hi->qs) + sub);
                const float2 ds_hi = __ldg(&ym_hi->ds);
                a01 = fmaf(d0_lo * ds_lo.x, (float)__dp4a(w0_lo0, q8_lo.x, __dp4a(w0_lo1, q8_lo.y, 0)), a01);
                a01 = fmaf(d0_hi * ds_hi.x, (float)__dp4a(w0_hi0, q8_hi.x, __dp4a(w0_hi1, q8_hi.y, 0)), a01);
                if (sub == 0) {
                    a01 = fmaf(-b0_lo, ds_lo.y, a01);
                    a01 = fmaf(-b0_hi, ds_hi.y, a01);
                }
                if (v1) {
                    a11 = fmaf(d1_lo * ds_lo.x, (float)__dp4a(w1_lo0, q8_lo.x, __dp4a(w1_lo1, q8_lo.y, 0)), a11);
                    a11 = fmaf(d1_hi * ds_hi.x, (float)__dp4a(w1_hi0, q8_hi.x, __dp4a(w1_hi1, q8_hi.y, 0)), a11);
                    if (sub == 0) {
                        a11 = fmaf(-b1_lo, ds_lo.y, a11);
                        a11 = fmaf(-b1_hi, ds_hi.y, a11);
                    }
                }
            }
        }
        blk0 += 288u;
        blk1 += 288u;
        yb0 += 16;
    }

    const float r00 = muse_warp_reduce_sum(a00);
    const float r01 = muse_warp_reduce_sum(a01);
    const float r10 = muse_warp_reduce_sum(a10);
    const float r11 = muse_warp_reduce_sum(a11);
    if (lane == 0) {
        Y[n0] = r00;
        Y[(size_t)N + n0] = r01;
        if (v1) {
            Y[n0 + 1] = r10;
            Y[(size_t)N + n0 + 1] = r11;
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_gemv_q4_k_q8_1_mt4(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n0 = ((int)blockIdx.x * 4 + wid) * 2;
    if (n0 >= N || M <= 0 || M > 4 || K <= 0 || (K & 255) != 0) {
        return;
    }

    const int lane = (int)threadIdx.x & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;

    const int nb = K >> 8;
    const size_t nb32 = (size_t)(K >> 5);
    const size_t row_bytes = (size_t)nb * 144u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    const bool v1 = (n0 + 1 < N);
    const uint8_t* blk0 = W + (size_t)n0 * row_bytes + (size_t)half * 144u;
    const uint8_t* blk1 = (v1 ? (W + (size_t)(n0 + 1) * row_bytes) : (W + (size_t)n0 * row_bytes)) + (size_t)half * 144u;
    const muse_block_q8_1* yb0 = xb + (size_t)half * 8u + ib_lo;

    float acc0[4];
    float acc1[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b0 = 0; b0 < nb; b0 += 2) {
        if (b0 + half < nb) {
            const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
            const uint2 qv0 = __ldg(reinterpret_cast<const uint2*>(blk0 + 16 + h_lane * 8));
            const uint4 hdr1 = v1 ? __ldg(reinterpret_cast<const uint4*>(blk1)) : make_uint4(0u, 0u, 0u, 0u);
            const uint2 qv1 = v1 ? __ldg(reinterpret_cast<const uint2*>(blk1 + 16 + h_lane * 8)) : make_uint2(0u, 0u);

            const float2 dd0 = __half22float2(*reinterpret_cast<const __half2*>(&hdr0.x));
            uint8_t s0_lo, m0_lo, s0_hi, m0_hi;
            muse_get_scale_min_k4_u32(ib_lo, hdr0.y, hdr0.z, hdr0.w, s0_lo, m0_lo);
            muse_get_scale_min_k4_u32(ib_hi, hdr0.y, hdr0.z, hdr0.w, s0_hi, m0_hi);
            const float d0_lo = dd0.x * (float)s0_lo;
            const float b0_lo = dd0.y * (float)m0_lo;
            const float d0_hi = dd0.x * (float)s0_hi;
            const float b0_hi = dd0.y * (float)m0_hi;
            const int w0_lo0 = (int)(qv0.x & 0x0f0f0f0fu);
            const int w0_lo1 = (int)(qv0.y & 0x0f0f0f0fu);
            const int w0_hi0 = (int)((qv0.x >> 4) & 0x0f0f0f0fu);
            const int w0_hi1 = (int)((qv0.y >> 4) & 0x0f0f0f0fu);

            float d1_lo = 0.0f, b1_lo = 0.0f, d1_hi = 0.0f, b1_hi = 0.0f;
            int w1_lo0 = 0, w1_lo1 = 0, w1_hi0 = 0, w1_hi1 = 0;
            if (v1) {
                const float2 dd1 = __half22float2(*reinterpret_cast<const __half2*>(&hdr1.x));
                uint8_t s1_lo, m1_lo, s1_hi, m1_hi;
                muse_get_scale_min_k4_u32(ib_lo, hdr1.y, hdr1.z, hdr1.w, s1_lo, m1_lo);
                muse_get_scale_min_k4_u32(ib_hi, hdr1.y, hdr1.z, hdr1.w, s1_hi, m1_hi);
                d1_lo = dd1.x * (float)s1_lo;
                b1_lo = dd1.y * (float)m1_lo;
                d1_hi = dd1.x * (float)s1_hi;
                b1_hi = dd1.y * (float)m1_hi;
                w1_lo0 = (int)(qv1.x & 0x0f0f0f0fu);
                w1_lo1 = (int)(qv1.y & 0x0f0f0f0fu);
                w1_hi0 = (int)((qv1.x >> 4) & 0x0f0f0f0fu);
                w1_hi1 = (int)((qv1.y >> 4) & 0x0f0f0f0fu);
            }

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < M) {
                    const muse_block_q8_1* ym_lo = yb0 + (size_t)m * nb32;
                    const muse_block_q8_1* ym_hi = ym_lo + 1;
                    const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(ym_lo->qs) + sub);
                    const float2 ds_lo = __ldg(&ym_lo->ds);
                    const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(ym_hi->qs) + sub);
                    const float2 ds_hi = __ldg(&ym_hi->ds);
                    acc0[m] = fmaf(d0_lo * ds_lo.x, (float)__dp4a(w0_lo0, q8_lo.x, __dp4a(w0_lo1, q8_lo.y, 0)), acc0[m]);
                    acc0[m] = fmaf(d0_hi * ds_hi.x, (float)__dp4a(w0_hi0, q8_hi.x, __dp4a(w0_hi1, q8_hi.y, 0)), acc0[m]);
                    if (sub == 0) {
                        acc0[m] = fmaf(-b0_lo, ds_lo.y, acc0[m]);
                        acc0[m] = fmaf(-b0_hi, ds_hi.y, acc0[m]);
                    }
                    if (v1) {
                        acc1[m] = fmaf(d1_lo * ds_lo.x, (float)__dp4a(w1_lo0, q8_lo.x, __dp4a(w1_lo1, q8_lo.y, 0)), acc1[m]);
                        acc1[m] = fmaf(d1_hi * ds_hi.x, (float)__dp4a(w1_hi0, q8_hi.x, __dp4a(w1_hi1, q8_hi.y, 0)), acc1[m]);
                        if (sub == 0) {
                            acc1[m] = fmaf(-b1_lo, ds_lo.y, acc1[m]);
                            acc1[m] = fmaf(-b1_hi, ds_hi.y, acc1[m]);
                        }
                    }
                }
            }
        }
        blk0 += 288u;
        blk1 += 288u;
        yb0 += 16;
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            const float r0 = muse_warp_reduce_sum(acc0[m]);
            const float r1 = muse_warp_reduce_sum(acc1[m]);
            if (lane == 0) {
                Y[(size_t)m * (size_t)N + n0] = r0;
                if (v1) {
                    Y[(size_t)m * (size_t)N + n0 + 1] = r1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_k_q8_1_mt8(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || M > 8 || K <= 0 || (K & 255) != 0) {
        return;
    }

    const int lane = (int)threadIdx.x & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;

    const int nb = K >> 8;
    const size_t nb32 = (size_t)(K >> 5);
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 144u + (size_t)half * 144u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)half * 8u + ib_lo;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
    }

    for (int b0 = 0; b0 < nb; b0 += 2) {
        if (b0 + half < nb) {
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + h_lane * 8));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
            muse_get_scale_min_k4_u32(ib_lo, hdr.y, hdr.z, hdr.w, sc_lo, mn_lo);
            muse_get_scale_min_k4_u32(ib_hi, hdr.y, hdr.z, hdr.w, sc_hi, mn_hi);
            const float d_sc_lo = dd.x * (float)sc_lo;
            const float dm_mn_lo = dd.y * (float)mn_lo;
            const float d_sc_hi = dd.x * (float)sc_hi;
            const float dm_mn_hi = dd.y * (float)mn_hi;
            const int w_lo0 = (int)(qv.x & 0x0f0f0f0fu);
            const int w_lo1 = (int)(qv.y & 0x0f0f0f0fu);
            const int w_hi0 = (int)((qv.x >> 4) & 0x0f0f0f0fu);
            const int w_hi1 = (int)((qv.y >> 4) & 0x0f0f0f0fu);

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const muse_block_q8_1* ym_lo = yb0 + (size_t)m * nb32;
                    const muse_block_q8_1* ym_hi = ym_lo + 1;
                    const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(ym_lo->qs) + sub);
                    const float2 ds_lo = __ldg(&ym_lo->ds);
                    const int dp_lo = __dp4a(w_lo0, q8_lo.x, __dp4a(w_lo1, q8_lo.y, 0));
                    acc[m] = fmaf(d_sc_lo * ds_lo.x, (float)dp_lo, acc[m]);
                    const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(ym_hi->qs) + sub);
                    const float2 ds_hi = __ldg(&ym_hi->ds);
                    const int dp_hi = __dp4a(w_hi0, q8_hi.x, __dp4a(w_hi1, q8_hi.y, 0));
                    acc[m] = fmaf(d_sc_hi * ds_hi.x, (float)dp_hi, acc[m]);
                    if (sub == 0) {
                        acc[m] = fmaf(-dm_mn_lo, ds_lo.y, acc[m]);
                        acc[m] = fmaf(-dm_mn_hi, ds_hi.y, acc[m]);
                    }
                }
            }
        }
        blk += 288u;
        yb0 += 16;
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)m * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_k_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || M > 16 || K <= 0 || (K & 255) != 0) {
        return;
    }

    const int lane = (int)threadIdx.x & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;

    const int nb = K >> 8;
    const size_t nb32 = (size_t)(K >> 5);
    const uint8_t* blk = W + (size_t)n * (size_t)nb * 144u + (size_t)half * 144u;
    const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8) + (size_t)half * 8u + ib_lo;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }

    for (int b0 = 0; b0 < nb; b0 += 2) {
        if (b0 + half < nb) {
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + h_lane * 8));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
            muse_get_scale_min_k4_u32(ib_lo, hdr.y, hdr.z, hdr.w, sc_lo, mn_lo);
            muse_get_scale_min_k4_u32(ib_hi, hdr.y, hdr.z, hdr.w, sc_hi, mn_hi);
            const float d_sc_lo = dd.x * (float)sc_lo;
            const float dm_mn_lo = dd.y * (float)mn_lo;
            const float d_sc_hi = dd.x * (float)sc_hi;
            const float dm_mn_hi = dd.y * (float)mn_hi;
            const int w_lo0 = (int)(qv.x & 0x0f0f0f0fu);
            const int w_lo1 = (int)(qv.y & 0x0f0f0f0fu);
            const int w_hi0 = (int)((qv.x >> 4) & 0x0f0f0f0fu);
            const int w_hi1 = (int)((qv.y >> 4) & 0x0f0f0f0fu);

            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < M) {
                    const muse_block_q8_1* ym_lo = yb0 + (size_t)m * nb32;
                    const muse_block_q8_1* ym_hi = ym_lo + 1;
                    const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(ym_lo->qs) + sub);
                    const float2 ds_lo = __ldg(&ym_lo->ds);
                    const int dp_lo = __dp4a(w_lo0, q8_lo.x, __dp4a(w_lo1, q8_lo.y, 0));
                    acc[m] = fmaf(d_sc_lo * ds_lo.x, (float)dp_lo, acc[m]);
                    const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(ym_hi->qs) + sub);
                    const float2 ds_hi = __ldg(&ym_hi->ds);
                    const int dp_hi = __dp4a(w_hi0, q8_hi.x, __dp4a(w_hi1, q8_hi.y, 0));
                    acc[m] = fmaf(d_sc_hi * ds_hi.x, (float)dp_hi, acc[m]);
                    if (sub == 0) {
                        acc[m] = fmaf(-dm_mn_lo, ds_lo.y, acc[m]);
                        acc[m] = fmaf(-dm_mn_hi, ds_hi.y, acc[m]);
                    }
                }
            }
        }
        blk += 288u;
        yb0 += 16;
    }

    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < M) {
            const float v = muse_warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(size_t)m * (size_t)N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_gemv_q4_k_swiglu_q8_1_m1(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int N,
    int K
) {
    __shared__ float s_mid[32];

    const int n0 = (int)blockIdx.x * 32;
    if (n0 >= N || K <= 0 || (K & 255) != 0 || (N & 31) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;

    const int nb = K >> 8;
    const int nb_even = nb & ~1;
    const size_t row_bytes = (size_t)nb * 144u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int ch = r * 8 + wid;
        const int gn = n0 + ch;
        const uint8_t* bg = W_gate + (size_t)gn * row_bytes + (size_t)half * 144u;
        const uint8_t* bu = W_up + (size_t)gn * row_bytes + (size_t)half * 144u;
        const muse_block_q8_1* yb_lo = xb + (size_t)half * 8u + ib_lo;

        float acc_g = 0.0f;
        float acc_u = 0.0f;

        #pragma unroll 1
        for (int b0 = 0; b0 < nb_even; b0 += 2) {
            const muse_block_q8_1* yb_hi = yb_lo + 1;
            const uint4 hg = __ldg(reinterpret_cast<const uint4*>(bg));
            const uint2 qg = __ldg(reinterpret_cast<const uint2*>(bg + 16 + h_lane * 8));
            const uint4 hu = __ldg(reinterpret_cast<const uint4*>(bu));
            const uint2 qu = __ldg(reinterpret_cast<const uint2*>(bu + 16 + h_lane * 8));
            const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(yb_lo->qs) + sub);
            const float2 ds_lo = __ldg(&yb_lo->ds);
            const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(yb_hi->qs) + sub);
            const float2 ds_hi = __ldg(&yb_hi->ds);

            {
                const int dp_lo = __dp4a((int)(qg.x & 0x0f0f0f0fu), q8_lo.x, __dp4a((int)(qg.y & 0x0f0f0f0fu), q8_lo.y, 0));
                const int dp_hi = __dp4a((int)((qg.x >> 4) & 0x0f0f0f0fu), q8_hi.x, __dp4a((int)((qg.y >> 4) & 0x0f0f0f0fu), q8_hi.y, 0));
                const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hg.x));
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                muse_get_scale_min_k4_u32(ib_lo, hg.y, hg.z, hg.w, sc_lo, mn_lo);
                muse_get_scale_min_k4_u32(ib_hi, hg.y, hg.z, hg.w, sc_hi, mn_hi);
                acc_g = fmaf((dd.x * (float)sc_lo) * ds_lo.x, (float)dp_lo, acc_g);
                acc_g = fmaf((dd.x * (float)sc_hi) * ds_hi.x, (float)dp_hi, acc_g);
                if (sub == 0) {
                    acc_g = fmaf(-(dd.y * (float)mn_lo), ds_lo.y, acc_g);
                    acc_g = fmaf(-(dd.y * (float)mn_hi), ds_hi.y, acc_g);
                }
            }
            {
                const int dp_lo = __dp4a((int)(qu.x & 0x0f0f0f0fu), q8_lo.x, __dp4a((int)(qu.y & 0x0f0f0f0fu), q8_lo.y, 0));
                const int dp_hi = __dp4a((int)((qu.x >> 4) & 0x0f0f0f0fu), q8_hi.x, __dp4a((int)((qu.y >> 4) & 0x0f0f0f0fu), q8_hi.y, 0));
                const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                muse_get_scale_min_k4_u32(ib_lo, hu.y, hu.z, hu.w, sc_lo, mn_lo);
                muse_get_scale_min_k4_u32(ib_hi, hu.y, hu.z, hu.w, sc_hi, mn_hi);
                acc_u = fmaf((dd.x * (float)sc_lo) * ds_lo.x, (float)dp_lo, acc_u);
                acc_u = fmaf((dd.x * (float)sc_hi) * ds_hi.x, (float)dp_hi, acc_u);
                if (sub == 0) {
                    acc_u = fmaf(-(dd.y * (float)mn_lo), ds_lo.y, acc_u);
                    acc_u = fmaf(-(dd.y * (float)mn_hi), ds_hi.y, acc_u);
                }
            }
            bg += 288u;
            bu += 288u;
            yb_lo += 16;
        }
        if ((nb & 1) != 0 && half == 0) {
            const muse_block_q8_1* yb_hi = yb_lo + 1;
            const uint4 hg = __ldg(reinterpret_cast<const uint4*>(bg));
            const uint2 qg = __ldg(reinterpret_cast<const uint2*>(bg + 16 + h_lane * 8));
            const uint4 hu = __ldg(reinterpret_cast<const uint4*>(bu));
            const uint2 qu = __ldg(reinterpret_cast<const uint2*>(bu + 16 + h_lane * 8));
            const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(yb_lo->qs) + sub);
            const float2 ds_lo = __ldg(&yb_lo->ds);
            const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(yb_hi->qs) + sub);
            const float2 ds_hi = __ldg(&yb_hi->ds);
            {
                const int dp_lo = __dp4a((int)(qg.x & 0x0f0f0f0fu), q8_lo.x, __dp4a((int)(qg.y & 0x0f0f0f0fu), q8_lo.y, 0));
                const int dp_hi = __dp4a((int)((qg.x >> 4) & 0x0f0f0f0fu), q8_hi.x, __dp4a((int)((qg.y >> 4) & 0x0f0f0f0fu), q8_hi.y, 0));
                const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hg.x));
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                muse_get_scale_min_k4_u32(ib_lo, hg.y, hg.z, hg.w, sc_lo, mn_lo);
                muse_get_scale_min_k4_u32(ib_hi, hg.y, hg.z, hg.w, sc_hi, mn_hi);
                acc_g = fmaf((dd.x * (float)sc_lo) * ds_lo.x, (float)dp_lo, acc_g);
                acc_g = fmaf((dd.x * (float)sc_hi) * ds_hi.x, (float)dp_hi, acc_g);
                if (sub == 0) {
                    acc_g = fmaf(-(dd.y * (float)mn_lo), ds_lo.y, acc_g);
                    acc_g = fmaf(-(dd.y * (float)mn_hi), ds_hi.y, acc_g);
                }
            }
            {
                const int dp_lo = __dp4a((int)(qu.x & 0x0f0f0f0fu), q8_lo.x, __dp4a((int)(qu.y & 0x0f0f0f0fu), q8_lo.y, 0));
                const int dp_hi = __dp4a((int)((qu.x >> 4) & 0x0f0f0f0fu), q8_hi.x, __dp4a((int)((qu.y >> 4) & 0x0f0f0f0fu), q8_hi.y, 0));
                const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                muse_get_scale_min_k4_u32(ib_lo, hu.y, hu.z, hu.w, sc_lo, mn_lo);
                muse_get_scale_min_k4_u32(ib_hi, hu.y, hu.z, hu.w, sc_hi, mn_hi);
                acc_u = fmaf((dd.x * (float)sc_lo) * ds_lo.x, (float)dp_lo, acc_u);
                acc_u = fmaf((dd.x * (float)sc_hi) * ds_hi.x, (float)dp_hi, acc_u);
                if (sub == 0) {
                    acc_u = fmaf(-(dd.y * (float)mn_lo), ds_lo.y, acc_u);
                    acc_u = fmaf(-(dd.y * (float)mn_hi), ds_hi.y, acc_u);
                }
            }
        }

        const float rg = muse_warp_reduce_sum(acc_g);
        const float ru = muse_warp_reduce_sum(acc_u);
        if (lane == 0) {
            s_mid[ch] = muse_siluf(rg) * ru;
        }
    }
    __syncthreads();

    if (wid == 0) {
        const float v = s_mid[lane];
        if (out_f32 != nullptr) {
            out_f32[n0 + lane] = v;
        }
        if (out_q8_1 != nullptr) {
            const float amax = muse_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sq = muse_warp_reduce_sum((float)q);
            muse_block_q8_1* dst = reinterpret_cast<muse_block_q8_1*>(out_q8_1) + (size_t)blockIdx.x;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sq);
            }
        }
    }
}

}

template<int MT_CAP>
__device__ __forceinline__ void muse_gemv_q4_k_swiglu_q8_1_mt_impl(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int N,
    int K,
    float s_mid[MT_CAP][32]
) {
    const int n0 = (int)blockIdx.x * 32;
    if (n0 >= N || M <= 0 || M > MT_CAP || K <= 0 || (K & 255) != 0 || (N & 31) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;

    const int nb = K >> 8;
    const size_t nb32 = (size_t)(K >> 5);
    const size_t row_bytes = (size_t)nb * 144u;
    const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int ch = r * 8 + wid;
        const int gn = n0 + ch;
        const uint8_t* bg = W_gate + (size_t)gn * row_bytes + (size_t)half * 144u;
        const uint8_t* bu = W_up + (size_t)gn * row_bytes + (size_t)half * 144u;
        const muse_block_q8_1* yb0 = xb + (size_t)half * 8u + ib_lo;

        float acc_g[MT_CAP];
        float acc_u[MT_CAP];
        #pragma unroll
        for (int m = 0; m < MT_CAP; ++m) {
            acc_g[m] = 0.0f;
            acc_u[m] = 0.0f;
        }

        #pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 2) {
            if (b0 + half < nb) {
                {
                    const uint4 hg = __ldg(reinterpret_cast<const uint4*>(bg));
                    const uint2 qg = __ldg(reinterpret_cast<const uint2*>(bg + 16 + h_lane * 8));
                    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hg.x));
                    uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                    muse_get_scale_min_k4_u32(ib_lo, hg.y, hg.z, hg.w, sc_lo, mn_lo);
                    muse_get_scale_min_k4_u32(ib_hi, hg.y, hg.z, hg.w, sc_hi, mn_hi);
                    const float d_sc_lo = dd.x * (float)sc_lo;
                    const float dm_mn_lo = dd.y * (float)mn_lo;
                    const float d_sc_hi = dd.x * (float)sc_hi;
                    const float dm_mn_hi = dd.y * (float)mn_hi;
                    const int w_lo0 = (int)(qg.x & 0x0f0f0f0fu);
                    const int w_lo1 = (int)(qg.y & 0x0f0f0f0fu);
                    const int w_hi0 = (int)((qg.x >> 4) & 0x0f0f0f0fu);
                    const int w_hi1 = (int)((qg.y >> 4) & 0x0f0f0f0fu);

                    #pragma unroll
                    for (int m = 0; m < MT_CAP; ++m) {
                        if (m < M) {
                            const muse_block_q8_1* ym_lo = yb0 + (size_t)m * nb32;
                            const muse_block_q8_1* ym_hi = ym_lo + 1;
                            const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(ym_lo->qs) + sub);
                            const float2 ds_lo = __ldg(&ym_lo->ds);
                            const int dp_lo = __dp4a(w_lo0, q8_lo.x, __dp4a(w_lo1, q8_lo.y, 0));
                            acc_g[m] = fmaf(d_sc_lo * ds_lo.x, (float)dp_lo, acc_g[m]);
                            const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(ym_hi->qs) + sub);
                            const float2 ds_hi = __ldg(&ym_hi->ds);
                            const int dp_hi = __dp4a(w_hi0, q8_hi.x, __dp4a(w_hi1, q8_hi.y, 0));
                            acc_g[m] = fmaf(d_sc_hi * ds_hi.x, (float)dp_hi, acc_g[m]);
                            if (sub == 0) {
                                acc_g[m] = fmaf(-dm_mn_lo, ds_lo.y, acc_g[m]);
                                acc_g[m] = fmaf(-dm_mn_hi, ds_hi.y, acc_g[m]);
                            }
                        }
                    }
                }
                {
                    const uint4 hu = __ldg(reinterpret_cast<const uint4*>(bu));
                    const uint2 qu = __ldg(reinterpret_cast<const uint2*>(bu + 16 + h_lane * 8));
                    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
                    uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                    muse_get_scale_min_k4_u32(ib_lo, hu.y, hu.z, hu.w, sc_lo, mn_lo);
                    muse_get_scale_min_k4_u32(ib_hi, hu.y, hu.z, hu.w, sc_hi, mn_hi);
                    const float d_sc_lo = dd.x * (float)sc_lo;
                    const float dm_mn_lo = dd.y * (float)mn_lo;
                    const float d_sc_hi = dd.x * (float)sc_hi;
                    const float dm_mn_hi = dd.y * (float)mn_hi;
                    const int w_lo0 = (int)(qu.x & 0x0f0f0f0fu);
                    const int w_lo1 = (int)(qu.y & 0x0f0f0f0fu);
                    const int w_hi0 = (int)((qu.x >> 4) & 0x0f0f0f0fu);
                    const int w_hi1 = (int)((qu.y >> 4) & 0x0f0f0f0fu);

                    #pragma unroll
                    for (int m = 0; m < MT_CAP; ++m) {
                        if (m < M) {
                            const muse_block_q8_1* ym_lo = yb0 + (size_t)m * nb32;
                            const muse_block_q8_1* ym_hi = ym_lo + 1;
                            const int2 q8_lo = __ldg(reinterpret_cast<const int2*>(ym_lo->qs) + sub);
                            const float2 ds_lo = __ldg(&ym_lo->ds);
                            const int dp_lo = __dp4a(w_lo0, q8_lo.x, __dp4a(w_lo1, q8_lo.y, 0));
                            acc_u[m] = fmaf(d_sc_lo * ds_lo.x, (float)dp_lo, acc_u[m]);
                            const int2 q8_hi = __ldg(reinterpret_cast<const int2*>(ym_hi->qs) + sub);
                            const float2 ds_hi = __ldg(&ym_hi->ds);
                            const int dp_hi = __dp4a(w_hi0, q8_hi.x, __dp4a(w_hi1, q8_hi.y, 0));
                            acc_u[m] = fmaf(d_sc_hi * ds_hi.x, (float)dp_hi, acc_u[m]);
                            if (sub == 0) {
                                acc_u[m] = fmaf(-dm_mn_lo, ds_lo.y, acc_u[m]);
                                acc_u[m] = fmaf(-dm_mn_hi, ds_hi.y, acc_u[m]);
                            }
                        }
                    }
                }
            }
            bg += 288u;
            bu += 288u;
            yb0 += 16;
        }

        #pragma unroll
        for (int m = 0; m < MT_CAP; ++m) {
            if (m < M) {
                const float rg = muse_warp_reduce_sum(acc_g[m]);
                const float ru = muse_warp_reduce_sum(acc_u[m]);
                if (lane == 0) {
                    s_mid[m][ch] = muse_siluf(rg) * ru;
                }
            }
        }
    }
    __syncthreads();

    const size_t nb_out = (size_t)(N >> 5);
    muse_block_q8_1* q_out = (out_q8_1 != nullptr)
        ? reinterpret_cast<muse_block_q8_1*>(out_q8_1)
        : nullptr;
    for (int m = wid; m < M; m += 8) {
        const float v = s_mid[m][lane];
        if (out_f32 != nullptr) {
            out_f32[(size_t)m * (size_t)N + n0 + lane] = v;
        }
        if (q_out != nullptr) {
            const float amax = muse_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sq = muse_warp_reduce_sum((float)q);
            muse_block_q8_1* dst = q_out + (size_t)m * nb_out + (size_t)blockIdx.x;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sq);
            }
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 4) k_muse_gemv_q4_k_swiglu_q8_1_mt4(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int N,
    int K
) {
    __shared__ float s_mid[4][32];
    muse_gemv_q4_k_swiglu_q8_1_mt_impl<4>(W_gate, W_up, X_q8, out_f32, out_q8_1, M, N, K, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_k_swiglu_q8_1_mt8(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int N,
    int K
) {
    __shared__ float s_mid[8][32];
    muse_gemv_q4_k_swiglu_q8_1_mt_impl<8>(W_gate, W_up, X_q8, out_f32, out_q8_1, M, N, K, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_k_swiglu_q8_1_mt16(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int N,
    int K
) {
    __shared__ float s_mid[16][32];
    muse_gemv_q4_k_swiglu_q8_1_mt_impl<16>(W_gate, W_up, X_q8, out_f32, out_q8_1, M, N, K, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const size_t x_stride = (size_t)(K >> 5) * sizeof(muse_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_q4_k_q8_1_impl<1>(W, xm, ym, n, N, K); break;
            case 2: muse_gemv_q4_k_q8_1_impl<2>(W, xm, ym, n, N, K); break;
            case 3: muse_gemv_q4_k_q8_1_impl<3>(W, xm, ym, n, N, K); break;
            case 4: muse_gemv_q4_k_q8_1_impl<4>(W, xm, ym, n, N, K); break;
            case 5: muse_gemv_q4_k_q8_1_impl<5>(W, xm, ym, n, N, K); break;
            case 6: muse_gemv_q4_k_q8_1_impl<6>(W, xm, ym, n, N, K); break;
            case 7: muse_gemv_q4_k_q8_1_impl<7>(W, xm, ym, n, N, K); break;
            default: muse_gemv_q4_k_q8_1_impl<8>(W, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_k_small_n_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ float s_warp[8][8];
    const int n = (int)blockIdx.x;
    if (n >= N || M <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const size_t x_stride = (size_t)(K >> 5) * sizeof(muse_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_q4_k_small_n_impl<1>(W, xm, ym, n, N, K, s_warp); break;
            case 2: muse_gemv_q4_k_small_n_impl<2>(W, xm, ym, n, N, K, s_warp); break;
            case 3: muse_gemv_q4_k_small_n_impl<3>(W, xm, ym, n, N, K, s_warp); break;
            case 4: muse_gemv_q4_k_small_n_impl<4>(W, xm, ym, n, N, K, s_warp); break;
            case 5: muse_gemv_q4_k_small_n_impl<5>(W, xm, ym, n, N, K, s_warp); break;
            case 6: muse_gemv_q4_k_small_n_impl<6>(W, xm, ym, n, N, K, s_warp); break;
            case 7: muse_gemv_q4_k_small_n_impl<7>(W, xm, ym, n, N, K, s_warp); break;
            default: muse_gemv_q4_k_small_n_impl<8>(W, xm, ym, n, N, K, s_warp); break;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_0_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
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
    const size_t x_stride = (size_t)(K >> 5) * sizeof(muse_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_q4_0_q8_1_impl<1>(W, xm, ym, n, N, K); break;
            case 2: muse_gemv_q4_0_q8_1_impl<2>(W, xm, ym, n, N, K); break;
            case 3: muse_gemv_q4_0_q8_1_impl<3>(W, xm, ym, n, N, K); break;
            case 4: muse_gemv_q4_0_q8_1_impl<4>(W, xm, ym, n, N, K); break;
            case 5: muse_gemv_q4_0_q8_1_impl<5>(W, xm, ym, n, N, K); break;
            case 6: muse_gemv_q4_0_q8_1_impl<6>(W, xm, ym, n, N, K); break;
            case 7: muse_gemv_q4_0_q8_1_impl<7>(W, xm, ym, n, N, K); break;
            default: muse_gemv_q4_0_q8_1_impl<8>(W, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_0_small_n_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ float s_warp[8][8];
    const int n = (int)blockIdx.x;
    if (n >= N || M <= 0 || K <= 0 || (K & 31) != 0) {
        return;
    }
    const size_t x_stride = (size_t)(K >> 5) * sizeof(muse_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_q4_0_small_n_impl<1>(W, xm, ym, n, N, K, s_warp); break;
            case 2: muse_gemv_q4_0_small_n_impl<2>(W, xm, ym, n, N, K, s_warp); break;
            case 3: muse_gemv_q4_0_small_n_impl<3>(W, xm, ym, n, N, K, s_warp); break;
            case 4: muse_gemv_q4_0_small_n_impl<4>(W, xm, ym, n, N, K, s_warp); break;
            case 5: muse_gemv_q4_0_small_n_impl<5>(W, xm, ym, n, N, K, s_warp); break;
            case 6: muse_gemv_q4_0_small_n_impl<6>(W, xm, ym, n, N, K, s_warp); break;
            case 7: muse_gemv_q4_0_small_n_impl<7>(W, xm, ym, n, N, K, s_warp); break;
            default: muse_gemv_q4_0_small_n_impl<8>(W, xm, ym, n, N, K, s_warp); break;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_repack_q4_0_to_soa(
    const uint8_t* __restrict__ W_raw,
    uint8_t* __restrict__ W_soa,
    uint64_t total_blks
) {
    const uint64_t bi = (uint64_t)blockIdx.x * 256u + (uint64_t)threadIdx.x;
    if (bi >= total_blks) {
        return;
    }
    const uint8_t* blk = W_raw + bi * 18u;
    uint4* qs_out = reinterpret_cast<uint4*>(W_soa);
    uint16_t* d_out = reinterpret_cast<uint16_t*>(W_soa + total_blks * 16u);
    d_out[bi] = __ldg(reinterpret_cast<const uint16_t*>(blk));
    uint4 q4;
    q4.x = muse_load_u32_ldg_aligned2(blk + 2);
    q4.y = muse_load_u32_ldg_aligned2(blk + 6);
    q4.z = muse_load_u32_ldg_aligned2(blk + 10);
    q4.w = muse_load_u32_ldg_aligned2(blk + 14);
    qs_out[bi] = q4;
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_0_soa_q8_1(
    const uint8_t* __restrict__ W_soa,
    const uint8_t* __restrict__ X_q8,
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
    const size_t x_stride = (size_t)(K >> 5) * sizeof(muse_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_q4_0_soa_q8_1_impl<1>(W_soa, xm, ym, n, N, K); break;
            case 2: muse_gemv_q4_0_soa_q8_1_impl<2>(W_soa, xm, ym, n, N, K); break;
            case 3: muse_gemv_q4_0_soa_q8_1_impl<3>(W_soa, xm, ym, n, N, K); break;
            case 4: muse_gemv_q4_0_soa_q8_1_impl<4>(W_soa, xm, ym, n, N, K); break;
            case 5: muse_gemv_q4_0_soa_q8_1_impl<5>(W_soa, xm, ym, n, N, K); break;
            case 6: muse_gemv_q4_0_soa_q8_1_impl<6>(W_soa, xm, ym, n, N, K); break;
            case 7: muse_gemv_q4_0_soa_q8_1_impl<7>(W_soa, xm, ym, n, N, K); break;
            default: muse_gemv_q4_0_soa_q8_1_impl<8>(W_soa, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q8_0_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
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
    const size_t x_stride = (size_t)(K >> 5) * sizeof(muse_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_q8_0_q8_1_impl<1>(W, xm, ym, n, N, K); break;
            case 2: muse_gemv_q8_0_q8_1_impl<2>(W, xm, ym, n, N, K); break;
            case 3: muse_gemv_q8_0_q8_1_impl<3>(W, xm, ym, n, N, K); break;
            case 4: muse_gemv_q8_0_q8_1_impl<4>(W, xm, ym, n, N, K); break;
            case 5: muse_gemv_q8_0_q8_1_impl<5>(W, xm, ym, n, N, K); break;
            case 6: muse_gemv_q8_0_q8_1_impl<6>(W, xm, ym, n, N, K); break;
            case 7: muse_gemv_q8_0_q8_1_impl<7>(W, xm, ym, n, N, K); break;
            default: muse_gemv_q8_0_q8_1_impl<8>(W, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q8_0_small_n_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ float s_warp[8][8];
    const int n = (int)blockIdx.x;
    if (n >= N || M <= 0 || K <= 0 || (K & 31) != 0) {
        return;
    }
    const size_t x_stride = (size_t)(K >> 5) * sizeof(muse_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_q8_0_small_n_impl<1>(W, xm, ym, n, N, K, s_warp); break;
            case 2: muse_gemv_q8_0_small_n_impl<2>(W, xm, ym, n, N, K, s_warp); break;
            case 3: muse_gemv_q8_0_small_n_impl<3>(W, xm, ym, n, N, K, s_warp); break;
            case 4: muse_gemv_q8_0_small_n_impl<4>(W, xm, ym, n, N, K, s_warp); break;
            case 5: muse_gemv_q8_0_small_n_impl<5>(W, xm, ym, n, N, K, s_warp); break;
            case 6: muse_gemv_q8_0_small_n_impl<6>(W, xm, ym, n, N, K, s_warp); break;
            case 7: muse_gemv_q8_0_small_n_impl<7>(W, xm, ym, n, N, K, s_warp); break;
            default: muse_gemv_q8_0_small_n_impl<8>(W, xm, ym, n, N, K, s_warp); break;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q5_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const size_t x_stride = (size_t)(K >> 5) * sizeof(muse_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_q5_k_q8_1_impl<1>(W, xm, ym, n, N, K); break;
            case 2: muse_gemv_q5_k_q8_1_impl<2>(W, xm, ym, n, N, K); break;
            case 3: muse_gemv_q5_k_q8_1_impl<3>(W, xm, ym, n, N, K); break;
            case 4: muse_gemv_q5_k_q8_1_impl<4>(W, xm, ym, n, N, K); break;
            case 5: muse_gemv_q5_k_q8_1_impl<5>(W, xm, ym, n, N, K); break;
            case 6: muse_gemv_q5_k_q8_1_impl<6>(W, xm, ym, n, N, K); break;
            case 7: muse_gemv_q5_k_q8_1_impl<7>(W, xm, ym, n, N, K); break;
            default: muse_gemv_q5_k_q8_1_impl<8>(W, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q6_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const size_t x_stride = (size_t)(K >> 5) * sizeof(muse_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_q6_k_q8_1_impl<1>(W, xm, ym, n, N, K); break;
            case 2: muse_gemv_q6_k_q8_1_impl<2>(W, xm, ym, n, N, K); break;
            case 3: muse_gemv_q6_k_q8_1_impl<3>(W, xm, ym, n, N, K); break;
            case 4: muse_gemv_q6_k_q8_1_impl<4>(W, xm, ym, n, N, K); break;
            case 5: muse_gemv_q6_k_q8_1_impl<5>(W, xm, ym, n, N, K); break;
            case 6: muse_gemv_q6_k_q8_1_impl<6>(W, xm, ym, n, N, K); break;
            case 7: muse_gemv_q6_k_q8_1_impl<7>(W, xm, ym, n, N, K); break;
            default: muse_gemv_q6_k_q8_1_impl<8>(W, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_0_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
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
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 18u;
    const muse_block_q8_1* x_all = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    for (int m0 = (int)blockIdx.y * 16; m0 < M; m0 += (int)gridDim.y * 16) {
        const int mc = min(16, M - m0);
        const muse_block_q8_1* xb = x_all + (size_t)m0 * (size_t)nb;
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc[m] = 0.0f;
        }
        for (int b = lane; b < nb; b += 32) {
            const uint8_t* blk = wr + (size_t)b * 18u;
            const uint16_t dh = __ldcs(reinterpret_cast<const uint16_t*>(blk));
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t q0 = muse_load_u32_ldcs_aligned2(blk + 2);
            const uint32_t q1 = muse_load_u32_ldcs_aligned2(blk + 6);
            const uint32_t q2 = muse_load_u32_ldcs_aligned2(blk + 10);
            const uint32_t q3 = muse_load_u32_ldcs_aligned2(blk + 14);
            const int lo0 = (int)(q0 & 0x0f0f0f0fu);
            const int hi0 = (int)((q0 >> 4) & 0x0f0f0f0fu);
            const int lo1 = (int)(q1 & 0x0f0f0f0fu);
            const int hi1 = (int)((q1 >> 4) & 0x0f0f0f0fu);
            const int lo2 = (int)(q2 & 0x0f0f0f0fu);
            const int hi2 = (int)((q2 >> 4) & 0x0f0f0f0fu);
            const int lo3 = (int)(q3 & 0x0f0f0f0fu);
            const int hi3 = (int)((q3 >> 4) & 0x0f0f0f0fu);
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < mc) {
                    const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
                    const float2 ds = __ldg(&yb->ds);
                    const int2* qp = reinterpret_cast<const int2*>(yb->qs);
                    const int2 x0 = __ldg(qp + 0);
                    const int2 x1 = __ldg(qp + 1);
                    const int2 x2 = __ldg(qp + 2);
                    const int2 x3 = __ldg(qp + 3);
                    int dp = __dp4a(lo0, x0.x, 0);
                    dp = __dp4a(lo1, x0.y, dp);
                    dp = __dp4a(lo2, x1.x, dp);
                    dp = __dp4a(lo3, x1.y, dp);
                    dp = __dp4a(hi0, x2.x, dp);
                    dp = __dp4a(hi1, x2.y, dp);
                    dp = __dp4a(hi2, x3.x, dp);
                    dp = __dp4a(hi3, x3.y, dp);
                    acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -8.0f * ds.y), acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const float v = muse_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    Y[(size_t)(m0 + m) * (size_t)N + n] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q4_0_soa_q8_1_mt16(
    const uint8_t* __restrict__ W_soa,
    const uint8_t* __restrict__ X_q8,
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
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const uint4* qs_all = reinterpret_cast<const uint4*>(W_soa);
    const uint16_t* d_all = reinterpret_cast<const uint16_t*>(W_soa + total_blks * 16u);
    const muse_block_q8_1* x_all = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    for (int m0 = (int)blockIdx.y * 16; m0 < M; m0 += (int)gridDim.y * 16) {
        const int mc = min(16, M - m0);
        const muse_block_q8_1* xb = x_all + (size_t)m0 * (size_t)nb;
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc[m] = 0.0f;
        }
        for (int b = lane; b < nb; b += 32) {
            const size_t bi = (size_t)n * (size_t)nb + (size_t)b;
            const uint4 q4 = __ldcs(qs_all + bi);
            const uint16_t dh = __ldcs(d_all + bi);
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const int lo0 = (int)(q4.x & 0x0f0f0f0fu);
            const int hi0 = (int)((q4.x >> 4) & 0x0f0f0f0fu);
            const int lo1 = (int)(q4.y & 0x0f0f0f0fu);
            const int hi1 = (int)((q4.y >> 4) & 0x0f0f0f0fu);
            const int lo2 = (int)(q4.z & 0x0f0f0f0fu);
            const int hi2 = (int)((q4.z >> 4) & 0x0f0f0f0fu);
            const int lo3 = (int)(q4.w & 0x0f0f0f0fu);
            const int hi3 = (int)((q4.w >> 4) & 0x0f0f0f0fu);
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < mc) {
                    const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
                    const float2 ds = __ldg(&yb->ds);
                    const int2* qp = reinterpret_cast<const int2*>(yb->qs);
                    const int2 x0 = __ldg(qp + 0);
                    const int2 x1 = __ldg(qp + 1);
                    const int2 x2 = __ldg(qp + 2);
                    const int2 x3 = __ldg(qp + 3);
                    int dp = __dp4a(lo0, x0.x, 0);
                    dp = __dp4a(lo1, x0.y, dp);
                    dp = __dp4a(lo2, x1.x, dp);
                    dp = __dp4a(lo3, x1.y, dp);
                    dp = __dp4a(hi0, x2.x, dp);
                    dp = __dp4a(hi1, x2.y, dp);
                    dp = __dp4a(hi2, x3.x, dp);
                    dp = __dp4a(hi3, x3.y, dp);
                    acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -8.0f * ds.y), acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const float v = muse_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    Y[(size_t)(m0 + m) * (size_t)N + n] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q8_0_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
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
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 34u;
    const muse_block_q8_1* x_all = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int grp = lane >> 3;
    const int sub = lane & 7;
    for (int m0 = (int)blockIdx.y * 16; m0 < M; m0 += (int)gridDim.y * 16) {
        const int mc = min(16, M - m0);
        const muse_block_q8_1* xb = x_all + (size_t)m0 * (size_t)nb;
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc[m] = 0.0f;
        }
        for (int b = grp; b < nb; b += 4) {
            const uint8_t* blk = wr + (size_t)b * 34u;
            const uint16_t dh = __ldcs(reinterpret_cast<const uint16_t*>(blk));
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const int w4 = (int)muse_load_u32_ldcs_aligned2(blk + 2 + sub * 4);
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < mc) {
                    const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
                    const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
                    const int dp = __dp4a(w4, q4, 0);
                    acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const float v = muse_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    Y[(size_t)(m0 + m) * (size_t)N + n] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q5_k_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 176u;
    const muse_block_q8_1* x_all = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    for (int m0 = (int)blockIdx.y * 16; m0 < M; m0 += (int)gridDim.y * 16) {
        const int mc = min(16, M - m0);
        const muse_block_q8_1* xb = x_all + (size_t)m0 * (size_t)nb32;
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc[m] = 0.0f;
        }
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wr + (size_t)b * 176u;
            uint4 hdr = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) {
                hdr = __ldcs(reinterpret_cast<const uint4*>(blk));
            }
            const uint32_t dd_bits = __shfl_sync(0xffffffffu, hdr.x, 0);
            const uint32_t sc0 = __shfl_sync(0xffffffffu, hdr.y, 0);
            const uint32_t sc1 = __shfl_sync(0xffffffffu, hdr.z, 0);
            const uint32_t sc2 = __shfl_sync(0xffffffffu, hdr.w, 0);
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dd_bits));
            uint8_t sc, mn;
            muse_get_scale_min_k4_u32(ib, sc0, sc1, sc2, sc, mn);
            const float d_sc = dd.x * (float)sc;
            const float dm_mn = dd.y * (float)mn;
            const uint2 qh_v = __ldg(reinterpret_cast<const uint2*>(blk + 16 + sub * 8));
            const uint2 qs_v = __ldg(reinterpret_cast<const uint2*>(blk + 48 + grp64 * 32 + sub * 8));
            const uint32_t hb0 = ((qh_v.x >> ib) & 0x01010101u) << 4;
            const uint32_t hb1 = ((qh_v.y >> ib) & 0x01010101u) << 4;
            const uint32_t w0 = ((is_hi ? (qs_v.x >> 4) : qs_v.x) & 0x0f0f0f0fu) | hb0;
            const uint32_t w1 = ((is_hi ? (qs_v.y >> 4) : qs_v.y) & 0x0f0f0f0fu) | hb1;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < mc) {
                    const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb32 + (size_t)b * 8u + ib;
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
                    const int dp = __dp4a((int)w0, q8.x, __dp4a((int)w1, q8.y, 0));
                    const float2 ds = __ldg(&yb->ds);
                    acc[m] = fmaf(d_sc * ds.x, (float)dp, acc[m]);
                    if (sub == 0) {
                        acc[m] = fmaf(-dm_mn, ds.y, acc[m]);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const float v = muse_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    Y[(size_t)(m0 + m) * (size_t)N + n] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_q6_k_q8_1_mt16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 210u;
    const muse_block_q8_1* x_all = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi_nib = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);
    for (int m0 = (int)blockIdx.y * 16; m0 < M; m0 += (int)gridDim.y * 16) {
        const int mc = min(16, M - m0);
        const muse_block_q8_1* xb = x_all + (size_t)m0 * (size_t)nb32;
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc[m] = 0.0f;
        }
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wr + (size_t)b * 210u;
            const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
            const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
            const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
            const float d_sc = d * (float)sc;
            const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
            const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
            const uint32_t ql0 = muse_load_u32_ldg_aligned2(ql);
            const uint32_t ql1 = muse_load_u32_ldg_aligned2(ql + 4);
            const uint32_t qh0 = muse_load_u32_ldg_aligned2(qh);
            const uint32_t qh1 = muse_load_u32_ldg_aligned2(qh + 4);
            const uint32_t u0 = ((is_hi_nib ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu)
                | (((qh0 >> qh_sh) & 0x03030303u) << 4);
            const uint32_t u1 = ((is_hi_nib ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu)
                | (((qh1 >> qh_sh) & 0x03030303u) << 4);
            const uint32_t w0 = (u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u);
            const uint32_t w1 = (u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u);
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < mc) {
                    const muse_block_q8_1* yb = xb + (size_t)m * (size_t)nb32 + (size_t)b * 8u + ib;
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
                    const int dp = __dp4a((int)w0, q8.x, __dp4a((int)w1, q8.y, 0));
                    acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < mc) {
                const float v = muse_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    Y[(size_t)(m0 + m) * (size_t)N + n] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemv_f32_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || K <= 0) {
        return;
    }
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const float* xm = X + (size_t)m0 * (size_t)K;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: muse_gemv_f32_impl<1>(W, xm, ym, n, N, K); break;
            case 2: muse_gemv_f32_impl<2>(W, xm, ym, n, N, K); break;
            case 3: muse_gemv_f32_impl<3>(W, xm, ym, n, N, K); break;
            case 4: muse_gemv_f32_impl<4>(W, xm, ym, n, N, K); break;
            case 5: muse_gemv_f32_impl<5>(W, xm, ym, n, N, K); break;
            case 6: muse_gemv_f32_impl<6>(W, xm, ym, n, N, K); break;
            case 7: muse_gemv_f32_impl<7>(W, xm, ym, n, N, K); break;
            default: muse_gemv_f32_impl<8>(W, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemm_q4_k_q8_1_i8tc(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ int8_t s_x[2][64][36];
    __shared__ int8_t s_w[2][64][36];
    __shared__ float s_xd[2][64];
    __shared__ float s_xs[2][64];
    __shared__ float s_wd[8][64];
    __shared__ float s_wb[8][64];

    const int m0 = (int)blockIdx.x * 64;
    const int n0 = (int)blockIdx.y * 64;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int rr = tid >> 2;
    const int cc = tid & 3;

    const int nb256 = K >> 8;
    const int nb32 = K >> 5;
    const muse_block_q8_1* x_base = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int gm = m0 + rr;
    const int gn = n0 + rr;
    const uint8_t* w_row = (gn < N) ? (W + (size_t)gn * (size_t)nb256 * 144u) : nullptr;

    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int c_base = wn * 32;

    for (int b = 0; b < nb256; ++b) {
        const uint8_t* blk = (w_row != nullptr) ? (w_row + (size_t)b * 144u) : nullptr;
        const int ib_a = cc * 2;
        const int ib_b = ib_a + 1;
        if (blk != nullptr) {
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            uint8_t s_a, m_a, s_b, m_b;
            muse_get_scale_min_k4_u32(ib_a, hdr.y, hdr.z, hdr.w, s_a, m_a);
            muse_get_scale_min_k4_u32(ib_b, hdr.y, hdr.z, hdr.w, s_b, m_b);
            const float d_sc_a = dd.x * (float)s_a;
            const float d_sc_b = dd.x * (float)s_b;
            s_wd[ib_a][rr] = d_sc_a;
            s_wb[ib_a][rr] = fmaf(8.0f, d_sc_a, -(dd.y * (float)m_a));
            s_wd[ib_b][rr] = d_sc_b;
            s_wb[ib_b][rr] = fmaf(8.0f, d_sc_b, -(dd.y * (float)m_b));
        } else {
            s_wd[ib_a][rr] = 0.0f;
            s_wb[ib_a][rr] = 0.0f;
            s_wd[ib_b][rr] = 0.0f;
            s_wb[ib_b][rr] = 0.0f;
        }

        #pragma unroll
        for (int grp64 = 0; grp64 < 4; ++grp64) {
            const int bk0 = b * 8 + grp64 * 2;
            uint32_t* sx0 = reinterpret_cast<uint32_t*>(s_x[0][rr]);
            uint32_t* sx1 = reinterpret_cast<uint32_t*>(s_x[1][rr]);
            if (gm < M) {
                const muse_block_q8_1* xb0 = x_base + (size_t)gm * (size_t)nb32 + (size_t)bk0;
                const muse_block_q8_1* xb1 = xb0 + 1;
                const uint2 xv0 = __ldg(reinterpret_cast<const uint2*>(xb0->qs) + cc);
                const uint2 xv1 = __ldg(reinterpret_cast<const uint2*>(xb1->qs) + cc);
                sx0[cc * 2 + 0] = xv0.x;
                sx0[cc * 2 + 1] = xv0.y;
                sx1[cc * 2 + 0] = xv1.x;
                sx1[cc * 2 + 1] = xv1.y;
                if (cc == 0) {
                    const float2 ds0 = __ldg(&xb0->ds);
                    const float2 ds1 = __ldg(&xb1->ds);
                    s_xd[0][rr] = ds0.x;
                    s_xs[0][rr] = ds0.y;
                    s_xd[1][rr] = ds1.x;
                    s_xs[1][rr] = ds1.y;
                }
            } else {
                sx0[cc * 2 + 0] = 0u;
                sx0[cc * 2 + 1] = 0u;
                sx1[cc * 2 + 0] = 0u;
                sx1[cc * 2 + 1] = 0u;
                if (cc == 0) {
                    s_xd[0][rr] = 0.0f;
                    s_xs[0][rr] = 0.0f;
                    s_xd[1][rr] = 0.0f;
                    s_xs[1][rr] = 0.0f;
                }
            }

            uint32_t* sw0 = reinterpret_cast<uint32_t*>(s_w[0][rr]);
            uint32_t* sw1 = reinterpret_cast<uint32_t*>(s_w[1][rr]);
            if (blk != nullptr) {
                const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + grp64 * 32 + cc * 8));
                sw0[cc * 2 + 0] = muse_nibbles4_to_s8_minus8(qv.x & 0x0f0f0f0fu);
                sw0[cc * 2 + 1] = muse_nibbles4_to_s8_minus8(qv.y & 0x0f0f0f0fu);
                sw1[cc * 2 + 0] = muse_nibbles4_to_s8_minus8((qv.x >> 4) & 0x0f0f0f0fu);
                sw1[cc * 2 + 1] = muse_nibbles4_to_s8_minus8((qv.y >> 4) & 0x0f0f0f0fu);
            } else {
                sw0[cc * 2 + 0] = 0u;
                sw0[cc * 2 + 1] = 0u;
                sw1[cc * 2 + 0] = 0u;
                sw1[cc * 2 + 1] = 0u;
            }
            __syncthreads();

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int ib = grp64 * 2 + sub;
                const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r0][4 * tig]);
                const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r0][16 + 4 * tig]);
                const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r1][4 * tig]);
                const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r1][16 + 4 * tig]);
                const float xd0 = s_xd[sub][r0];
                const float xs0 = s_xs[sub][r0];
                const float xd1 = s_xd[sub][r1];
                const float xs1 = s_xs[sub][r1];

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cj = c_base + j * 8;
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[sub][cj + gid][4 * tig]);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[sub][cj + gid][16 + 4 * tig]);
                    int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
                    muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
                    muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
                    muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
                    muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
                    const float wd0 = s_wd[ib][cj + 2 * tig];
                    const float wd1 = s_wd[ib][cj + 2 * tig + 1];
                    const float wb0 = s_wb[ib][cj + 2 * tig];
                    const float wb1 = s_wb[ib][cj + 2 * tig + 1];
                    acc0[j * 2 + 0] = fmaf((float)p00, xd0 * wd0, fmaf(xs0, wb0, acc0[j * 2 + 0]));
                    acc0[j * 2 + 1] = fmaf((float)p01, xd0 * wd1, fmaf(xs0, wb1, acc0[j * 2 + 1]));
                    acc1[j * 2 + 0] = fmaf((float)p10, xd1 * wd0, fmaf(xs1, wb0, acc1[j * 2 + 0]));
                    acc1[j * 2 + 1] = fmaf((float)p11, xd1 * wd1, fmaf(xs1, wb1, acc1[j * 2 + 1]));
                }
            }
            __syncthreads();
        }
    }

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gn0 = n0 + c_base + j * 8 + 2 * tig;
        if (gm0 < M) {
            if (gn0 < N) {
                Y[(size_t)gm0 * (size_t)N + gn0] = acc0[j * 2 + 0];
            }
            if (gn0 + 1 < N) {
                Y[(size_t)gm0 * (size_t)N + gn0 + 1] = acc0[j * 2 + 1];
            }
        }
        if (gm1 < M) {
            if (gn0 < N) {
                Y[(size_t)gm1 * (size_t)N + gn0] = acc1[j * 2 + 0];
            }
            if (gn0 + 1 < N) {
                Y[(size_t)gm1 * (size_t)N + gn0 + 1] = acc1[j * 2 + 1];
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_gemm_q4_k_q8_1_i8tc_m16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ int8_t s_x[2][16][36];
    __shared__ int8_t s_w[2][64][36];
    __shared__ float s_xd[2][16];
    __shared__ float s_xs[2][16];
    __shared__ float s_wd[8][64];
    __shared__ float s_wb[8][64];

    const int m0 = (int)blockIdx.x * 16;
    const int n0 = (int)blockIdx.y * 64;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int xr = tid >> 3;
    const int xc = tid & 7;
    const int wr = tid >> 1;
    const int wc = tid & 1;

    const int nb256 = K >> 8;
    const int nb32 = K >> 5;
    const muse_block_q8_1* x_base = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int gm = m0 + xr;
    const int gn = n0 + wr;
    const uint8_t* w_row = (gn < N) ? (W + (size_t)gn * (size_t)nb256 * 144u) : nullptr;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    const int r0 = gid;
    const int r1 = gid + 8;
    const int c0_base = warp * 16;
    const int c1_base = c0_base + 8;

    for (int b = 0; b < nb256; ++b) {
        const uint8_t* blk = (w_row != nullptr) ? (w_row + (size_t)b * 144u) : nullptr;
        if (blk != nullptr) {
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ib = wc * 4 + ks;
                uint8_t s_k, m_k;
                muse_get_scale_min_k4_u32(ib, hdr.y, hdr.z, hdr.w, s_k, m_k);
                const float d_sc = dd.x * (float)s_k;
                s_wd[ib][wr] = d_sc;
                s_wb[ib][wr] = fmaf(8.0f, d_sc, -(dd.y * (float)m_k));
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ib = wc * 4 + ks;
                s_wd[ib][wr] = 0.0f;
                s_wb[ib][wr] = 0.0f;
            }
        }

        #pragma unroll
        for (int grp64 = 0; grp64 < 4; ++grp64) {
            const int bk0 = b * 8 + grp64 * 2;
            if (gm < M) {
                const muse_block_q8_1* xb0 = x_base + (size_t)gm * (size_t)nb32 + (size_t)bk0;
                const muse_block_q8_1* xb1 = xb0 + 1;
                reinterpret_cast<uint32_t*>(s_x[0][xr])[xc] = __ldg(reinterpret_cast<const uint32_t*>(xb0->qs) + xc);
                reinterpret_cast<uint32_t*>(s_x[1][xr])[xc] = __ldg(reinterpret_cast<const uint32_t*>(xb1->qs) + xc);
                if (xc == 0) {
                    const float2 ds0 = __ldg(&xb0->ds);
                    const float2 ds1 = __ldg(&xb1->ds);
                    s_xd[0][xr] = ds0.x;
                    s_xs[0][xr] = ds0.y;
                    s_xd[1][xr] = ds1.x;
                    s_xs[1][xr] = ds1.y;
                }
            } else {
                reinterpret_cast<uint32_t*>(s_x[0][xr])[xc] = 0u;
                reinterpret_cast<uint32_t*>(s_x[1][xr])[xc] = 0u;
                if (xc == 0) {
                    s_xd[0][xr] = 0.0f;
                    s_xs[0][xr] = 0.0f;
                    s_xd[1][xr] = 0.0f;
                    s_xs[1][xr] = 0.0f;
                }
            }

            uint32_t* sw0 = reinterpret_cast<uint32_t*>(s_w[0][wr]) + wc * 4;
            uint32_t* sw1 = reinterpret_cast<uint32_t*>(s_w[1][wr]) + wc * 4;
            if (blk != nullptr) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(blk + 16 + grp64 * 32 + wc * 16));
                sw0[0] = muse_nibbles4_to_s8_minus8(qv.x & 0x0f0f0f0fu);
                sw0[1] = muse_nibbles4_to_s8_minus8(qv.y & 0x0f0f0f0fu);
                sw0[2] = muse_nibbles4_to_s8_minus8(qv.z & 0x0f0f0f0fu);
                sw0[3] = muse_nibbles4_to_s8_minus8(qv.w & 0x0f0f0f0fu);
                sw1[0] = muse_nibbles4_to_s8_minus8((qv.x >> 4) & 0x0f0f0f0fu);
                sw1[1] = muse_nibbles4_to_s8_minus8((qv.y >> 4) & 0x0f0f0f0fu);
                sw1[2] = muse_nibbles4_to_s8_minus8((qv.z >> 4) & 0x0f0f0f0fu);
                sw1[3] = muse_nibbles4_to_s8_minus8((qv.w >> 4) & 0x0f0f0f0fu);
            } else {
                sw0[0] = 0u; sw0[1] = 0u; sw0[2] = 0u; sw0[3] = 0u;
                sw1[0] = 0u; sw1[1] = 0u; sw1[2] = 0u; sw1[3] = 0u;
            }
            __syncthreads();

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int ib = grp64 * 2 + sub;
                const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r0][4 * tig]);
                const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r0][16 + 4 * tig]);
                const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r1][4 * tig]);
                const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r1][16 + 4 * tig]);
                const float xd0 = s_xd[sub][r0];
                const float xs0 = s_xs[sub][r0];
                const float xd1 = s_xd[sub][r1];
                const float xs1 = s_xs[sub][r1];

                {
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[sub][c0_base + gid][4 * tig]);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[sub][c0_base + gid][16 + 4 * tig]);
                    int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
                    muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
                    muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
                    muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
                    muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
                    const float wd0 = s_wd[ib][c0_base + 2 * tig];
                    const float wd1 = s_wd[ib][c0_base + 2 * tig + 1];
                    const float wb0 = s_wb[ib][c0_base + 2 * tig];
                    const float wb1 = s_wb[ib][c0_base + 2 * tig + 1];
                    a00 = fmaf((float)p00, xd0 * wd0, fmaf(xs0, wb0, a00));
                    a01 = fmaf((float)p01, xd0 * wd1, fmaf(xs0, wb1, a01));
                    a10 = fmaf((float)p10, xd1 * wd0, fmaf(xs1, wb0, a10));
                    a11 = fmaf((float)p11, xd1 * wd1, fmaf(xs1, wb1, a11));
                }
                {
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[sub][c1_base + gid][4 * tig]);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[sub][c1_base + gid][16 + 4 * tig]);
                    int q00 = 0, q01 = 0, q10 = 0, q11 = 0;
                    muse_mma8816_s32_s8_sm75(q00, q01, x00, w0);
                    muse_mma8816_s32_s8_sm75(q00, q01, x01, w1);
                    muse_mma8816_s32_s8_sm75(q10, q11, x10, w0);
                    muse_mma8816_s32_s8_sm75(q10, q11, x11, w1);
                    const float wd2 = s_wd[ib][c1_base + 2 * tig];
                    const float wd3 = s_wd[ib][c1_base + 2 * tig + 1];
                    const float wb2 = s_wb[ib][c1_base + 2 * tig];
                    const float wb3 = s_wb[ib][c1_base + 2 * tig + 1];
                    a02 = fmaf((float)q00, xd0 * wd2, fmaf(xs0, wb2, a02));
                    a03 = fmaf((float)q01, xd0 * wd3, fmaf(xs0, wb3, a03));
                    a12 = fmaf((float)q10, xd1 * wd2, fmaf(xs1, wb2, a12));
                    a13 = fmaf((float)q11, xd1 * wd3, fmaf(xs1, wb3, a13));
                }
            }
            __syncthreads();
        }
    }

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    const int gn0 = n0 + c0_base + 2 * tig;
    const int gn2 = n0 + c1_base + 2 * tig;
    if (gm0 < M) {
        if (gn0 < N) Y[(size_t)gm0 * (size_t)N + gn0] = a00;
        if (gn0 + 1 < N) Y[(size_t)gm0 * (size_t)N + gn0 + 1] = a01;
        if (gn2 < N) Y[(size_t)gm0 * (size_t)N + gn2] = a02;
        if (gn2 + 1 < N) Y[(size_t)gm0 * (size_t)N + gn2 + 1] = a03;
    }
    if (gm1 < M) {
        if (gn0 < N) Y[(size_t)gm1 * (size_t)N + gn0] = a10;
        if (gn0 + 1 < N) Y[(size_t)gm1 * (size_t)N + gn0 + 1] = a11;
        if (gn2 < N) Y[(size_t)gm1 * (size_t)N + gn2] = a12;
        if (gn2 + 1 < N) Y[(size_t)gm1 * (size_t)N + gn2 + 1] = a13;
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_gemm_q4_k_q8_1_reg_m16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ int8_t s_x[4][16][36];
    __shared__ float s_xd[4][16];
    __shared__ float s_xs[4][16];

    const int m0 = (int)blockIdx.x * 16;
    const int n0 = (int)blockIdx.y * 32;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int xr = tid >> 3;
    const int xc = tid & 7;

    const int nb256 = K >> 8;
    const int nb32 = K >> 5;
    const muse_block_q8_1* x_base = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int gm = m0 + xr;
    const int w_base = n0 + warp * 8;
    const int gn = w_base + gid;
    const uint8_t* w_row = (gn < N) ? (W + (size_t)gn * (size_t)nb256 * 144u) : nullptr;

    const bool has_hi_m = (m0 + 8 < M);
    const int r0 = gid;
    const int r1 = gid + 8;

    float a00 = 0.0f, a01 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f;

    for (int b = 0; b < nb256; ++b) {
        const uint8_t* blk = (w_row != nullptr) ? (w_row + (size_t)b * 144u) : nullptr;
        const uint4 hdr = (blk != nullptr)
            ? __ldg(reinterpret_cast<const uint4*>(blk))
            : make_uint4(0u, 0u, 0u, 0u);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));

        #pragma unroll 1
        for (int half256 = 0; half256 < 2; ++half256) {
            const int bk0 = b * 8 + half256 * 4;
            if (gm < M) {
                const muse_block_q8_1* xb = x_base + (size_t)gm * (size_t)nb32 + (size_t)bk0;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    reinterpret_cast<uint32_t*>(s_x[s][xr])[xc] =
                        __ldg(reinterpret_cast<const uint32_t*>(xb[s].qs) + xc);
                    if (xc == 0) {
                        const float2 ds = __ldg(&xb[s].ds);
                        s_xd[s][xr] = ds.x;
                        s_xs[s][xr] = ds.y;
                    }
                }
            } else {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    reinterpret_cast<uint32_t*>(s_x[s][xr])[xc] = 0u;
                    if (xc == 0) {
                        s_xd[s][xr] = 0.0f;
                        s_xs[s][xr] = 0.0f;
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int grp64 = half256 * 2 + g;
                const int ib_lo = grp64 * 2;
                const int ib_hi = ib_lo + 1;
                uint32_t qa = 0u;
                uint32_t qb = 0u;
                if (blk != nullptr) {
                    const uint8_t* qp = blk + 16 + grp64 * 32 + tig * 4;
                    qa = __ldg(reinterpret_cast<const uint32_t*>(qp));
                    qb = __ldg(reinterpret_cast<const uint32_t*>(qp + 16));
                }

                {
                    const int sub = g * 2;
                    uint8_t sc, mn;
                    muse_get_scale_min_k4_u32(ib_lo, hdr.y, hdr.z, hdr.w, sc, mn);
                    const float my_wd = (blk != nullptr) ? (dd.x * (float)sc) : 0.0f;
                    const float my_wb = (blk != nullptr) ? fmaf(8.0f, my_wd, -(dd.y * (float)mn)) : 0.0f;
                    const float wd0 = __shfl_sync(0xffffffffu, my_wd, tig * 8);
                    const float wd1 = __shfl_sync(0xffffffffu, my_wd, tig * 8 + 4);
                    const float wb0 = __shfl_sync(0xffffffffu, my_wb, tig * 8);
                    const float wb1 = __shfl_sync(0xffffffffu, my_wb, tig * 8 + 4);
                    const uint32_t w0 = (blk != nullptr) ? muse_nibbles4_to_s8_minus8(qa & 0x0f0f0f0fu) : 0u;
                    const uint32_t w1 = (blk != nullptr) ? muse_nibbles4_to_s8_minus8(qb & 0x0f0f0f0fu) : 0u;

                    const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r0][4 * tig]);
                    const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r0][16 + 4 * tig]);
                    const float xd0 = s_xd[sub][r0];
                    const float xs0 = s_xs[sub][r0];
                    int p00 = 0, p01 = 0;
                    muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
                    muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
                    a00 = fmaf((float)p00, xd0 * wd0, fmaf(xs0, wb0, a00));
                    a01 = fmaf((float)p01, xd0 * wd1, fmaf(xs0, wb1, a01));
                    if (has_hi_m) {
                        const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r1][4 * tig]);
                        const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r1][16 + 4 * tig]);
                        const float xd1 = s_xd[sub][r1];
                        const float xs1 = s_xs[sub][r1];
                        int p10 = 0, p11 = 0;
                        muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
                        muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
                        a10 = fmaf((float)p10, xd1 * wd0, fmaf(xs1, wb0, a10));
                        a11 = fmaf((float)p11, xd1 * wd1, fmaf(xs1, wb1, a11));
                    }
                }

                {
                    const int sub = g * 2 + 1;
                    uint8_t sc, mn;
                    muse_get_scale_min_k4_u32(ib_hi, hdr.y, hdr.z, hdr.w, sc, mn);
                    const float my_wd = (blk != nullptr) ? (dd.x * (float)sc) : 0.0f;
                    const float my_wb = (blk != nullptr) ? fmaf(8.0f, my_wd, -(dd.y * (float)mn)) : 0.0f;
                    const float wd0 = __shfl_sync(0xffffffffu, my_wd, tig * 8);
                    const float wd1 = __shfl_sync(0xffffffffu, my_wd, tig * 8 + 4);
                    const float wb0 = __shfl_sync(0xffffffffu, my_wb, tig * 8);
                    const float wb1 = __shfl_sync(0xffffffffu, my_wb, tig * 8 + 4);
                    const uint32_t w0 = (blk != nullptr) ? muse_nibbles4_to_s8_minus8((qa >> 4) & 0x0f0f0f0fu) : 0u;
                    const uint32_t w1 = (blk != nullptr) ? muse_nibbles4_to_s8_minus8((qb >> 4) & 0x0f0f0f0fu) : 0u;

                    const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r0][4 * tig]);
                    const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r0][16 + 4 * tig]);
                    const float xd0 = s_xd[sub][r0];
                    const float xs0 = s_xs[sub][r0];
                    int p00 = 0, p01 = 0;
                    muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
                    muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
                    a00 = fmaf((float)p00, xd0 * wd0, fmaf(xs0, wb0, a00));
                    a01 = fmaf((float)p01, xd0 * wd1, fmaf(xs0, wb1, a01));
                    if (has_hi_m) {
                        const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r1][4 * tig]);
                        const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[sub][r1][16 + 4 * tig]);
                        const float xd1 = s_xd[sub][r1];
                        const float xs1 = s_xs[sub][r1];
                        int p10 = 0, p11 = 0;
                        muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
                        muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
                        a10 = fmaf((float)p10, xd1 * wd0, fmaf(xs1, wb0, a10));
                        a11 = fmaf((float)p11, xd1 * wd1, fmaf(xs1, wb1, a11));
                    }
                }
            }
            __syncthreads();
        }
    }

    const int gm0 = m0 + gid;
    const int gm1 = gm0 + 8;
    const int gn0 = w_base + 2 * tig;
    if (gm0 < M) {
        if (gn0 < N) {
            Y[(size_t)gm0 * (size_t)N + gn0] = a00;
        }
        if (gn0 + 1 < N) {
            Y[(size_t)gm0 * (size_t)N + gn0 + 1] = a01;
        }
    }
    if (has_hi_m && gm1 < M) {
        if (gn0 < N) {
            Y[(size_t)gm1 * (size_t)N + gn0] = a10;
        }
        if (gn0 + 1 < N) {
            Y[(size_t)gm1 * (size_t)N + gn0 + 1] = a11;
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_gemm_q4_k_swiglu_q8_1_i8tc(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int N,
    int K
) {
    __shared__ MuseSwigluTcSmem s;
    const int m0 = (int)blockIdx.x * 32;
    const int n0 = (int)blockIdx.y * 32;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 255) != 0 || (N & 31) != 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int rr = tid >> 2;
    const int cc = tid & 3;

    const int nb256 = K >> 8;
    const int nb32 = K >> 5;
    const muse_block_q8_1* x_base = reinterpret_cast<const muse_block_q8_1*>(X_q8);
    const int gm = m0 + rr;
    const int gn = n0 + rr;
    const uint8_t* wg_row = W_gate + (size_t)gn * (size_t)nb256 * 144u;
    const uint8_t* wu_row = W_up + (size_t)gn * (size_t)nb256 * 144u;

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
    float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
    float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int c0_base = wn * 16;
    const int c1_base = c0_base + 8;
    const int ib_a = cc * 2;
    const int ib_b = ib_a + 1;

    for (int b = 0; b < nb256; ++b) {
        const uint8_t* blk_g = wg_row + (size_t)b * 144u;
        {
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk_g));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            uint8_t s_a, m_a, s_b, m_b;
            muse_get_scale_min_k4_u32(ib_a, hdr.y, hdr.z, hdr.w, s_a, m_a);
            muse_get_scale_min_k4_u32(ib_b, hdr.y, hdr.z, hdr.w, s_b, m_b);
            const float d_sc_a = dd.x * (float)s_a;
            const float d_sc_b = dd.x * (float)s_b;
            s.mm.wd[ib_a][rr] = d_sc_a;
            s.mm.wb[ib_a][rr] = fmaf(8.0f, d_sc_a, -(dd.y * (float)m_a));
            s.mm.wd[ib_b][rr] = d_sc_b;
            s.mm.wb[ib_b][rr] = fmaf(8.0f, d_sc_b, -(dd.y * (float)m_b));
        }

        #pragma unroll
        for (int grp64 = 0; grp64 < 4; ++grp64) {
            const int bk0 = b * 8 + grp64 * 2;
            uint32_t* sx0 = reinterpret_cast<uint32_t*>(s.mm.x[0][rr]);
            uint32_t* sx1 = reinterpret_cast<uint32_t*>(s.mm.x[1][rr]);
            if (gm < M) {
                const muse_block_q8_1* xb0 = x_base + (size_t)gm * (size_t)nb32 + (size_t)bk0;
                const muse_block_q8_1* xb1 = xb0 + 1;
                const uint2 xv0 = __ldg(reinterpret_cast<const uint2*>(xb0->qs) + cc);
                const uint2 xv1 = __ldg(reinterpret_cast<const uint2*>(xb1->qs) + cc);
                sx0[cc * 2 + 0] = xv0.x;
                sx0[cc * 2 + 1] = xv0.y;
                sx1[cc * 2 + 0] = xv1.x;
                sx1[cc * 2 + 1] = xv1.y;
                if (cc == 0) {
                    const float2 ds0 = __ldg(&xb0->ds);
                    const float2 ds1 = __ldg(&xb1->ds);
                    s.mm.xd[0][rr] = ds0.x;
                    s.mm.xs[0][rr] = ds0.y;
                    s.mm.xd[1][rr] = ds1.x;
                    s.mm.xs[1][rr] = ds1.y;
                }
            } else {
                sx0[cc * 2 + 0] = 0u;
                sx0[cc * 2 + 1] = 0u;
                sx1[cc * 2 + 0] = 0u;
                sx1[cc * 2 + 1] = 0u;
                if (cc == 0) {
                    s.mm.xd[0][rr] = 0.0f;
                    s.mm.xs[0][rr] = 0.0f;
                    s.mm.xd[1][rr] = 0.0f;
                    s.mm.xs[1][rr] = 0.0f;
                }
            }

            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk_g + 16 + grp64 * 32 + cc * 8));
            uint32_t* sw0 = reinterpret_cast<uint32_t*>(s.mm.w[0][rr]);
            uint32_t* sw1 = reinterpret_cast<uint32_t*>(s.mm.w[1][rr]);
            sw0[cc * 2 + 0] = muse_nibbles4_to_s8_minus8(qv.x & 0x0f0f0f0fu);
            sw0[cc * 2 + 1] = muse_nibbles4_to_s8_minus8(qv.y & 0x0f0f0f0fu);
            sw1[cc * 2 + 0] = muse_nibbles4_to_s8_minus8((qv.x >> 4) & 0x0f0f0f0fu);
            sw1[cc * 2 + 1] = muse_nibbles4_to_s8_minus8((qv.y >> 4) & 0x0f0f0f0fu);
            __syncthreads();

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int ib = grp64 * 2 + sub;
                const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s.mm.x[sub][r0][4 * tig]);
                const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s.mm.x[sub][r0][16 + 4 * tig]);
                const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s.mm.x[sub][r1][4 * tig]);
                const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s.mm.x[sub][r1][16 + 4 * tig]);
                const float xd0 = s.mm.xd[sub][r0];
                const float xs0 = s.mm.xs[sub][r0];
                const float xd1 = s.mm.xd[sub][r1];
                const float xs1 = s.mm.xs[sub][r1];

                {
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s.mm.w[sub][c0_base + gid][4 * tig]);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s.mm.w[sub][c0_base + gid][16 + 4 * tig]);
                    int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
                    muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
                    muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
                    muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
                    muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
                    const float wd0 = s.mm.wd[ib][c0_base + 2 * tig];
                    const float wd1 = s.mm.wd[ib][c0_base + 2 * tig + 1];
                    const float wb0 = s.mm.wb[ib][c0_base + 2 * tig];
                    const float wb1 = s.mm.wb[ib][c0_base + 2 * tig + 1];
                    g00 = fmaf((float)p00, xd0 * wd0, fmaf(xs0, wb0, g00));
                    g01 = fmaf((float)p01, xd0 * wd1, fmaf(xs0, wb1, g01));
                    g10 = fmaf((float)p10, xd1 * wd0, fmaf(xs1, wb0, g10));
                    g11 = fmaf((float)p11, xd1 * wd1, fmaf(xs1, wb1, g11));
                }
                {
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s.mm.w[sub][c1_base + gid][4 * tig]);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s.mm.w[sub][c1_base + gid][16 + 4 * tig]);
                    int q00 = 0, q01 = 0, q10 = 0, q11 = 0;
                    muse_mma8816_s32_s8_sm75(q00, q01, x00, w0);
                    muse_mma8816_s32_s8_sm75(q00, q01, x01, w1);
                    muse_mma8816_s32_s8_sm75(q10, q11, x10, w0);
                    muse_mma8816_s32_s8_sm75(q10, q11, x11, w1);
                    const float wd2 = s.mm.wd[ib][c1_base + 2 * tig];
                    const float wd3 = s.mm.wd[ib][c1_base + 2 * tig + 1];
                    const float wb2 = s.mm.wb[ib][c1_base + 2 * tig];
                    const float wb3 = s.mm.wb[ib][c1_base + 2 * tig + 1];
                    g02 = fmaf((float)q00, xd0 * wd2, fmaf(xs0, wb2, g02));
                    g03 = fmaf((float)q01, xd0 * wd3, fmaf(xs0, wb3, g03));
                    g12 = fmaf((float)q10, xd1 * wd2, fmaf(xs1, wb2, g12));
                    g13 = fmaf((float)q11, xd1 * wd3, fmaf(xs1, wb3, g13));
                }
            }
            __syncthreads();
        }

        const uint8_t* blk_u = wu_row + (size_t)b * 144u;
        {
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk_u));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            uint8_t s_a, m_a, s_b, m_b;
            muse_get_scale_min_k4_u32(ib_a, hdr.y, hdr.z, hdr.w, s_a, m_a);
            muse_get_scale_min_k4_u32(ib_b, hdr.y, hdr.z, hdr.w, s_b, m_b);
            const float d_sc_a = dd.x * (float)s_a;
            const float d_sc_b = dd.x * (float)s_b;
            s.mm.wd[ib_a][rr] = d_sc_a;
            s.mm.wb[ib_a][rr] = fmaf(8.0f, d_sc_a, -(dd.y * (float)m_a));
            s.mm.wd[ib_b][rr] = d_sc_b;
            s.mm.wb[ib_b][rr] = fmaf(8.0f, d_sc_b, -(dd.y * (float)m_b));
        }

        #pragma unroll
        for (int grp64 = 0; grp64 < 4; ++grp64) {
            const int bk0 = b * 8 + grp64 * 2;
            uint32_t* sx0 = reinterpret_cast<uint32_t*>(s.mm.x[0][rr]);
            uint32_t* sx1 = reinterpret_cast<uint32_t*>(s.mm.x[1][rr]);
            if (gm < M) {
                const muse_block_q8_1* xb0 = x_base + (size_t)gm * (size_t)nb32 + (size_t)bk0;
                const muse_block_q8_1* xb1 = xb0 + 1;
                const uint2 xv0 = __ldg(reinterpret_cast<const uint2*>(xb0->qs) + cc);
                const uint2 xv1 = __ldg(reinterpret_cast<const uint2*>(xb1->qs) + cc);
                sx0[cc * 2 + 0] = xv0.x;
                sx0[cc * 2 + 1] = xv0.y;
                sx1[cc * 2 + 0] = xv1.x;
                sx1[cc * 2 + 1] = xv1.y;
                if (cc == 0) {
                    const float2 ds0 = __ldg(&xb0->ds);
                    const float2 ds1 = __ldg(&xb1->ds);
                    s.mm.xd[0][rr] = ds0.x;
                    s.mm.xs[0][rr] = ds0.y;
                    s.mm.xd[1][rr] = ds1.x;
                    s.mm.xs[1][rr] = ds1.y;
                }
            } else {
                sx0[cc * 2 + 0] = 0u;
                sx0[cc * 2 + 1] = 0u;
                sx1[cc * 2 + 0] = 0u;
                sx1[cc * 2 + 1] = 0u;
                if (cc == 0) {
                    s.mm.xd[0][rr] = 0.0f;
                    s.mm.xs[0][rr] = 0.0f;
                    s.mm.xd[1][rr] = 0.0f;
                    s.mm.xs[1][rr] = 0.0f;
                }
            }

            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk_u + 16 + grp64 * 32 + cc * 8));
            uint32_t* sw0 = reinterpret_cast<uint32_t*>(s.mm.w[0][rr]);
            uint32_t* sw1 = reinterpret_cast<uint32_t*>(s.mm.w[1][rr]);
            sw0[cc * 2 + 0] = muse_nibbles4_to_s8_minus8(qv.x & 0x0f0f0f0fu);
            sw0[cc * 2 + 1] = muse_nibbles4_to_s8_minus8(qv.y & 0x0f0f0f0fu);
            sw1[cc * 2 + 0] = muse_nibbles4_to_s8_minus8((qv.x >> 4) & 0x0f0f0f0fu);
            sw1[cc * 2 + 1] = muse_nibbles4_to_s8_minus8((qv.y >> 4) & 0x0f0f0f0fu);
            __syncthreads();

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int ib = grp64 * 2 + sub;
                const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s.mm.x[sub][r0][4 * tig]);
                const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s.mm.x[sub][r0][16 + 4 * tig]);
                const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s.mm.x[sub][r1][4 * tig]);
                const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s.mm.x[sub][r1][16 + 4 * tig]);
                const float xd0 = s.mm.xd[sub][r0];
                const float xs0 = s.mm.xs[sub][r0];
                const float xd1 = s.mm.xd[sub][r1];
                const float xs1 = s.mm.xs[sub][r1];

                {
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s.mm.w[sub][c0_base + gid][4 * tig]);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s.mm.w[sub][c0_base + gid][16 + 4 * tig]);
                    int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
                    muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
                    muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
                    muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
                    muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
                    const float wd0 = s.mm.wd[ib][c0_base + 2 * tig];
                    const float wd1 = s.mm.wd[ib][c0_base + 2 * tig + 1];
                    const float wb0 = s.mm.wb[ib][c0_base + 2 * tig];
                    const float wb1 = s.mm.wb[ib][c0_base + 2 * tig + 1];
                    u00 = fmaf((float)p00, xd0 * wd0, fmaf(xs0, wb0, u00));
                    u01 = fmaf((float)p01, xd0 * wd1, fmaf(xs0, wb1, u01));
                    u10 = fmaf((float)p10, xd1 * wd0, fmaf(xs1, wb0, u10));
                    u11 = fmaf((float)p11, xd1 * wd1, fmaf(xs1, wb1, u11));
                }
                {
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s.mm.w[sub][c1_base + gid][4 * tig]);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s.mm.w[sub][c1_base + gid][16 + 4 * tig]);
                    int q00 = 0, q01 = 0, q10 = 0, q11 = 0;
                    muse_mma8816_s32_s8_sm75(q00, q01, x00, w0);
                    muse_mma8816_s32_s8_sm75(q00, q01, x01, w1);
                    muse_mma8816_s32_s8_sm75(q10, q11, x10, w0);
                    muse_mma8816_s32_s8_sm75(q10, q11, x11, w1);
                    const float wd2 = s.mm.wd[ib][c1_base + 2 * tig];
                    const float wd3 = s.mm.wd[ib][c1_base + 2 * tig + 1];
                    const float wb2 = s.mm.wb[ib][c1_base + 2 * tig];
                    const float wb3 = s.mm.wb[ib][c1_base + 2 * tig + 1];
                    u02 = fmaf((float)q00, xd0 * wd2, fmaf(xs0, wb2, u02));
                    u03 = fmaf((float)q01, xd0 * wd3, fmaf(xs0, wb3, u03));
                    u12 = fmaf((float)q10, xd1 * wd2, fmaf(xs1, wb2, u12));
                    u13 = fmaf((float)q11, xd1 * wd3, fmaf(xs1, wb3, u13));
                }
            }
            __syncthreads();
        }
    }

    const int c0 = c0_base + 2 * tig;
    const int c2 = c1_base + 2 * tig;
    s.mid[r0][c0] = muse_siluf(g00) * u00;
    s.mid[r0][c0 + 1] = muse_siluf(g01) * u01;
    s.mid[r0][c2] = muse_siluf(g02) * u02;
    s.mid[r0][c2 + 1] = muse_siluf(g03) * u03;
    s.mid[r1][c0] = muse_siluf(g10) * u10;
    s.mid[r1][c0 + 1] = muse_siluf(g11) * u11;
    s.mid[r1][c2] = muse_siluf(g12) * u12;
    s.mid[r1][c2 + 1] = muse_siluf(g13) * u13;
    __syncthreads();

    const int m_rem = min(32, M - m0);
    const int nb_out = N >> 5;
    muse_block_q8_1* q_out = (out_q8_1 != nullptr)
        ? reinterpret_cast<muse_block_q8_1*>(out_q8_1)
        : nullptr;
    for (int r = warp; r < m_rem; r += 4) {
        const float v = s.mid[r][lane];
        if (out_f32 != nullptr) {
            out_f32[(size_t)(m0 + r) * (size_t)N + n0 + lane] = v;
        }
        if (q_out != nullptr) {
            const float amax = muse_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sq = muse_warp_reduce_sum((float)q);
            muse_block_q8_1* dst = q_out + (size_t)(m0 + r) * (size_t)nb_out + (size_t)blockIdx.y;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sq);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemm_q4_0_q8_1_i8tc(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ int8_t s_x[64][36];
    __shared__ int8_t s_w[64][36];
    __shared__ float s_xd[64];
    __shared__ float s_wd[64];

    const int m0 = (int)blockIdx.x * 64;
    const int n0 = (int)blockIdx.y * 64;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 31) != 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int rr = tid >> 2;
    const int cc = tid & 3;

    const int nb = K >> 5;
    const muse_block_q8_1* x_base = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int c_base = wn * 32;

    for (int b = 0; b < nb; ++b) {
        const int gm = m0 + rr;
        uint32_t* sx = reinterpret_cast<uint32_t*>(s_x[rr]);
        if (gm < M) {
            const muse_block_q8_1* xb = x_base + (size_t)gm * (size_t)nb + (size_t)b;
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(xb->qs) + cc);
            sx[cc * 2 + 0] = xv.x;
            sx[cc * 2 + 1] = xv.y;
            if (cc == 0) {
                s_xd[rr] = __ldg(&xb->ds.x);
            }
        } else {
            sx[cc * 2 + 0] = 0u;
            sx[cc * 2 + 1] = 0u;
            if (cc == 0) {
                s_xd[rr] = 0.0f;
            }
        }

        const int gn = n0 + rr;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[rr]);
        if (gn < N) {
            const uint8_t* blk = W + ((size_t)gn * (size_t)nb + (size_t)b) * 18u;
            const uint32_t q32 = muse_load_u32_ldg_aligned2(blk + 2 + cc * 4);
            sw[cc] = muse_nibbles4_to_s8_minus8(q32 & 0x0f0f0f0fu);
            sw[4 + cc] = muse_nibbles4_to_s8_minus8((q32 >> 4) & 0x0f0f0f0fu);
            if (cc == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                s_wd[rr] = __half2float(*reinterpret_cast<const __half*>(&dh));
            }
        } else {
            sw[cc] = 0u;
            sw[4 + cc] = 0u;
            if (cc == 0) {
                s_wd[rr] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[r0][4 * tig]);
        const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[r0][16 + 4 * tig]);
        const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[r1][4 * tig]);
        const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[r1][16 + 4 * tig]);
        const float xd0 = s_xd[r0];
        const float xd1 = s_xd[r1];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int cj = c_base + j * 8;
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[cj + gid][4 * tig]);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[cj + gid][16 + 4 * tig]);
            int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
            muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
            muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
            muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
            const float wd0 = s_wd[cj + 2 * tig];
            const float wd1 = s_wd[cj + 2 * tig + 1];
            acc0[j * 2 + 0] = fmaf((float)p00, xd0 * wd0, acc0[j * 2 + 0]);
            acc0[j * 2 + 1] = fmaf((float)p01, xd0 * wd1, acc0[j * 2 + 1]);
            acc1[j * 2 + 0] = fmaf((float)p10, xd1 * wd0, acc1[j * 2 + 0]);
            acc1[j * 2 + 1] = fmaf((float)p11, xd1 * wd1, acc1[j * 2 + 1]);
        }
        __syncthreads();
    }

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gn0 = n0 + c_base + j * 8 + 2 * tig;
        if (gm0 < M) {
            if (gn0 < N) Y[(size_t)gm0 * (size_t)N + gn0] = acc0[j * 2 + 0];
            if (gn0 + 1 < N) Y[(size_t)gm0 * (size_t)N + gn0 + 1] = acc0[j * 2 + 1];
        }
        if (gm1 < M) {
            if (gn0 < N) Y[(size_t)gm1 * (size_t)N + gn0] = acc1[j * 2 + 0];
            if (gn0 + 1 < N) Y[(size_t)gm1 * (size_t)N + gn0 + 1] = acc1[j * 2 + 1];
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_gemm_q4_0_q8_1_i8tc_m16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ int8_t s_x[16][36];
    __shared__ int8_t s_w[64][36];
    __shared__ float s_xd[16];
    __shared__ float s_wd[64];

    const int m0 = (int)blockIdx.x * 16;
    const int n0 = (int)blockIdx.y * 64;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 31) != 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int xr = tid >> 3;
    const int xc = tid & 7;
    const int wr = tid >> 1;
    const int wc = tid & 1;

    const int nb = K >> 5;
    const muse_block_q8_1* x_base = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    const int r0 = gid;
    const int r1 = gid + 8;
    const int c0_base = warp * 16;
    const int c1_base = c0_base + 8;

    for (int b = 0; b < nb; ++b) {
        const int gm = m0 + xr;
        if (gm < M) {
            const muse_block_q8_1* xb = x_base + (size_t)gm * (size_t)nb + (size_t)b;
            reinterpret_cast<uint32_t*>(s_x[xr])[xc] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + xc);
            if (xc == 0) {
                s_xd[xr] = __ldg(&xb->ds.x);
            }
        } else {
            reinterpret_cast<uint32_t*>(s_x[xr])[xc] = 0u;
            if (xc == 0) {
                s_xd[xr] = 0.0f;
            }
        }

        const int gn = n0 + wr;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[wr]);
        if (gn < N) {
            const uint8_t* blk = W + ((size_t)gn * (size_t)nb + (size_t)b) * 18u;
            const uint32_t qa = muse_load_u32_ldg_aligned2(blk + 2 + wc * 8);
            const uint32_t qb = muse_load_u32_ldg_aligned2(blk + 6 + wc * 8);
            sw[wc * 2 + 0] = muse_nibbles4_to_s8_minus8(qa & 0x0f0f0f0fu);
            sw[wc * 2 + 1] = muse_nibbles4_to_s8_minus8(qb & 0x0f0f0f0fu);
            sw[4 + wc * 2 + 0] = muse_nibbles4_to_s8_minus8((qa >> 4) & 0x0f0f0f0fu);
            sw[4 + wc * 2 + 1] = muse_nibbles4_to_s8_minus8((qb >> 4) & 0x0f0f0f0fu);
            if (wc == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                s_wd[wr] = __half2float(*reinterpret_cast<const __half*>(&dh));
            }
        } else {
            sw[wc * 2 + 0] = 0u;
            sw[wc * 2 + 1] = 0u;
            sw[4 + wc * 2 + 0] = 0u;
            sw[4 + wc * 2 + 1] = 0u;
            if (wc == 0) {
                s_wd[wr] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[r0][4 * tig]);
        const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[r0][16 + 4 * tig]);
        const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[r1][4 * tig]);
        const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[r1][16 + 4 * tig]);
        const float xd0 = s_xd[r0];
        const float xd1 = s_xd[r1];

        {
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[c0_base + gid][4 * tig]);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[c0_base + gid][16 + 4 * tig]);
            int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
            muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
            muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
            muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
            const float wd0 = s_wd[c0_base + 2 * tig];
            const float wd1 = s_wd[c0_base + 2 * tig + 1];
            a00 = fmaf((float)p00, xd0 * wd0, a00);
            a01 = fmaf((float)p01, xd0 * wd1, a01);
            a10 = fmaf((float)p10, xd1 * wd0, a10);
            a11 = fmaf((float)p11, xd1 * wd1, a11);
        }
        {
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[c1_base + gid][4 * tig]);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[c1_base + gid][16 + 4 * tig]);
            int q00 = 0, q01 = 0, q10 = 0, q11 = 0;
            muse_mma8816_s32_s8_sm75(q00, q01, x00, w0);
            muse_mma8816_s32_s8_sm75(q00, q01, x01, w1);
            muse_mma8816_s32_s8_sm75(q10, q11, x10, w0);
            muse_mma8816_s32_s8_sm75(q10, q11, x11, w1);
            const float wd2 = s_wd[c1_base + 2 * tig];
            const float wd3 = s_wd[c1_base + 2 * tig + 1];
            a02 = fmaf((float)q00, xd0 * wd2, a02);
            a03 = fmaf((float)q01, xd0 * wd3, a03);
            a12 = fmaf((float)q10, xd1 * wd2, a12);
            a13 = fmaf((float)q11, xd1 * wd3, a13);
        }
        __syncthreads();
    }

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    const int gn0 = n0 + c0_base + 2 * tig;
    const int gn2 = n0 + c1_base + 2 * tig;
    if (gm0 < M) {
        if (gn0 < N) Y[(size_t)gm0 * (size_t)N + gn0] = a00;
        if (gn0 + 1 < N) Y[(size_t)gm0 * (size_t)N + gn0 + 1] = a01;
        if (gn2 < N) Y[(size_t)gm0 * (size_t)N + gn2] = a02;
        if (gn2 + 1 < N) Y[(size_t)gm0 * (size_t)N + gn2 + 1] = a03;
    }
    if (gm1 < M) {
        if (gn0 < N) Y[(size_t)gm1 * (size_t)N + gn0] = a10;
        if (gn0 + 1 < N) Y[(size_t)gm1 * (size_t)N + gn0 + 1] = a11;
        if (gn2 < N) Y[(size_t)gm1 * (size_t)N + gn2] = a12;
        if (gn2 + 1 < N) Y[(size_t)gm1 * (size_t)N + gn2 + 1] = a13;
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gemm_q4_0_soa_q8_1_i8tc(
    const uint8_t* __restrict__ W_soa,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ int8_t s_x[64][36];
    __shared__ int8_t s_w[64][36];
    __shared__ float s_xd[64];
    __shared__ float s_wd[64];

    const int m0 = (int)blockIdx.x * 64;
    const int n0 = (int)blockIdx.y * 64;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 31) != 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int rr = tid >> 2;
    const int cc = tid & 3;

    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const uint32_t* qs_all = reinterpret_cast<const uint32_t*>(W_soa);
    const uint16_t* d_all = reinterpret_cast<const uint16_t*>(W_soa + total_blks * 16u);
    const muse_block_q8_1* x_base = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int c_base = wn * 32;

    for (int b = 0; b < nb; ++b) {
        const int gm = m0 + rr;
        uint32_t* sx = reinterpret_cast<uint32_t*>(s_x[rr]);
        if (gm < M) {
            const muse_block_q8_1* xb = x_base + (size_t)gm * (size_t)nb + (size_t)b;
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(xb->qs) + cc);
            sx[cc * 2 + 0] = xv.x;
            sx[cc * 2 + 1] = xv.y;
            if (cc == 0) {
                s_xd[rr] = __ldg(&xb->ds.x);
            }
        } else {
            sx[cc * 2 + 0] = 0u;
            sx[cc * 2 + 1] = 0u;
            if (cc == 0) {
                s_xd[rr] = 0.0f;
            }
        }

        const int gn = n0 + rr;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[rr]);
        if (gn < N) {
            const size_t bi = (size_t)gn * (size_t)nb + (size_t)b;
            const uint32_t q32 = __ldg(qs_all + bi * 4u + cc);
            sw[cc] = muse_nibbles4_to_s8_minus8(q32 & 0x0f0f0f0fu);
            sw[4 + cc] = muse_nibbles4_to_s8_minus8((q32 >> 4) & 0x0f0f0f0fu);
            if (cc == 0) {
                const uint16_t dh = __ldg(d_all + bi);
                s_wd[rr] = __half2float(*reinterpret_cast<const __half*>(&dh));
            }
        } else {
            sw[cc] = 0u;
            sw[4 + cc] = 0u;
            if (cc == 0) {
                s_wd[rr] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[r0][4 * tig]);
        const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[r0][16 + 4 * tig]);
        const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[r1][4 * tig]);
        const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[r1][16 + 4 * tig]);
        const float xd0 = s_xd[r0];
        const float xd1 = s_xd[r1];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int cj = c_base + j * 8;
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[cj + gid][4 * tig]);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[cj + gid][16 + 4 * tig]);
            int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
            muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
            muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
            muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
            const float wd0 = s_wd[cj + 2 * tig];
            const float wd1 = s_wd[cj + 2 * tig + 1];
            acc0[j * 2 + 0] = fmaf((float)p00, xd0 * wd0, acc0[j * 2 + 0]);
            acc0[j * 2 + 1] = fmaf((float)p01, xd0 * wd1, acc0[j * 2 + 1]);
            acc1[j * 2 + 0] = fmaf((float)p10, xd1 * wd0, acc1[j * 2 + 0]);
            acc1[j * 2 + 1] = fmaf((float)p11, xd1 * wd1, acc1[j * 2 + 1]);
        }
        __syncthreads();
    }

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gn0 = n0 + c_base + j * 8 + 2 * tig;
        if (gm0 < M) {
            if (gn0 < N) Y[(size_t)gm0 * (size_t)N + gn0] = acc0[j * 2 + 0];
            if (gn0 + 1 < N) Y[(size_t)gm0 * (size_t)N + gn0 + 1] = acc0[j * 2 + 1];
        }
        if (gm1 < M) {
            if (gn0 < N) Y[(size_t)gm1 * (size_t)N + gn0] = acc1[j * 2 + 0];
            if (gn0 + 1 < N) Y[(size_t)gm1 * (size_t)N + gn0 + 1] = acc1[j * 2 + 1];
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_gemm_q4_0_soa_q8_1_i8tc_m16(
    const uint8_t* __restrict__ W_soa,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ int8_t s_x[16][36];
    __shared__ int8_t s_w[64][36];
    __shared__ float s_xd[16];
    __shared__ float s_wd[64];

    const int m0 = (int)blockIdx.x * 16;
    const int n0 = (int)blockIdx.y * 64;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 31) != 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int xr = tid >> 3;
    const int xc = tid & 7;
    const int wr = tid >> 1;
    const int wc = tid & 1;

    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const uint2* qs_all = reinterpret_cast<const uint2*>(W_soa);
    const uint16_t* d_all = reinterpret_cast<const uint16_t*>(W_soa + total_blks * 16u);
    const muse_block_q8_1* x_base = reinterpret_cast<const muse_block_q8_1*>(X_q8);

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    const int r0 = gid;
    const int r1 = gid + 8;
    const int c0_base = warp * 16;
    const int c1_base = c0_base + 8;

    for (int b = 0; b < nb; ++b) {
        const int gm = m0 + xr;
        if (gm < M) {
            const muse_block_q8_1* xb = x_base + (size_t)gm * (size_t)nb + (size_t)b;
            reinterpret_cast<uint32_t*>(s_x[xr])[xc] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + xc);
            if (xc == 0) {
                s_xd[xr] = __ldg(&xb->ds.x);
            }
        } else {
            reinterpret_cast<uint32_t*>(s_x[xr])[xc] = 0u;
            if (xc == 0) {
                s_xd[xr] = 0.0f;
            }
        }

        const int gn = n0 + wr;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[wr]);
        if (gn < N) {
            const size_t bi = (size_t)gn * (size_t)nb + (size_t)b;
            const uint2 qv = __ldg(qs_all + bi * 2u + wc);
            sw[wc * 2 + 0] = muse_nibbles4_to_s8_minus8(qv.x & 0x0f0f0f0fu);
            sw[wc * 2 + 1] = muse_nibbles4_to_s8_minus8(qv.y & 0x0f0f0f0fu);
            sw[4 + wc * 2 + 0] = muse_nibbles4_to_s8_minus8((qv.x >> 4) & 0x0f0f0f0fu);
            sw[4 + wc * 2 + 1] = muse_nibbles4_to_s8_minus8((qv.y >> 4) & 0x0f0f0f0fu);
            if (wc == 0) {
                const uint16_t dh = __ldg(d_all + bi);
                s_wd[wr] = __half2float(*reinterpret_cast<const __half*>(&dh));
            }
        } else {
            sw[wc * 2 + 0] = 0u;
            sw[wc * 2 + 1] = 0u;
            sw[4 + wc * 2 + 0] = 0u;
            sw[4 + wc * 2 + 1] = 0u;
            if (wc == 0) {
                s_wd[wr] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[r0][4 * tig]);
        const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[r0][16 + 4 * tig]);
        const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[r1][4 * tig]);
        const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[r1][16 + 4 * tig]);
        const float xd0 = s_xd[r0];
        const float xd1 = s_xd[r1];

        {
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[c0_base + gid][4 * tig]);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[c0_base + gid][16 + 4 * tig]);
            int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            muse_mma8816_s32_s8_sm75(p00, p01, x00, w0);
            muse_mma8816_s32_s8_sm75(p00, p01, x01, w1);
            muse_mma8816_s32_s8_sm75(p10, p11, x10, w0);
            muse_mma8816_s32_s8_sm75(p10, p11, x11, w1);
            const float wd0 = s_wd[c0_base + 2 * tig];
            const float wd1 = s_wd[c0_base + 2 * tig + 1];
            a00 = fmaf((float)p00, xd0 * wd0, a00);
            a01 = fmaf((float)p01, xd0 * wd1, a01);
            a10 = fmaf((float)p10, xd1 * wd0, a10);
            a11 = fmaf((float)p11, xd1 * wd1, a11);
        }
        {
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[c1_base + gid][4 * tig]);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[c1_base + gid][16 + 4 * tig]);
            int q00 = 0, q01 = 0, q10 = 0, q11 = 0;
            muse_mma8816_s32_s8_sm75(q00, q01, x00, w0);
            muse_mma8816_s32_s8_sm75(q00, q01, x01, w1);
            muse_mma8816_s32_s8_sm75(q10, q11, x10, w0);
            muse_mma8816_s32_s8_sm75(q10, q11, x11, w1);
            const float wd2 = s_wd[c1_base + 2 * tig];
            const float wd3 = s_wd[c1_base + 2 * tig + 1];
            a02 = fmaf((float)q00, xd0 * wd2, a02);
            a03 = fmaf((float)q01, xd0 * wd3, a03);
            a12 = fmaf((float)q10, xd1 * wd2, a12);
            a13 = fmaf((float)q11, xd1 * wd3, a13);
        }
        __syncthreads();
    }

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    const int gn0 = n0 + c0_base + 2 * tig;
    const int gn2 = n0 + c1_base + 2 * tig;
    if (gm0 < M) {
        if (gn0 < N) Y[(size_t)gm0 * (size_t)N + gn0] = a00;
        if (gn0 + 1 < N) Y[(size_t)gm0 * (size_t)N + gn0 + 1] = a01;
        if (gn2 < N) Y[(size_t)gm0 * (size_t)N + gn2] = a02;
        if (gn2 + 1 < N) Y[(size_t)gm0 * (size_t)N + gn2 + 1] = a03;
    }
    if (gm1 < M) {
        if (gn0 < N) Y[(size_t)gm1 * (size_t)N + gn0] = a10;
        if (gn0 + 1 < N) Y[(size_t)gm1 * (size_t)N + gn0 + 1] = a11;
        if (gn2 < N) Y[(size_t)gm1 * (size_t)N + gn2] = a12;
        if (gn2 + 1 < N) Y[(size_t)gm1 * (size_t)N + gn2 + 1] = a13;
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_q4_k_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int half = lane >> 4;
    const int h_lane = lane & 15;
    const int grp64 = h_lane >> 2;
    const int sub = h_lane & 3;
    const int ib_lo = grp64 * 2;
    const int ib_hi = ib_lo + 1;
    const int nb = K >> 8;
    const int total = N * nb;

    for (int base = (int)blockIdx.x * 16 + warp * 2; base < total; base += (int)gridDim.x * 16) {
        const int blk_idx = base + half;
        if (blk_idx < total) {
            const uint8_t* blk = W + (size_t)blk_idx * 144u;
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + h_lane * 8));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
            muse_get_scale_min_k4_u32(ib_lo, hdr.y, hdr.z, hdr.w, sc_lo, mn_lo);
            muse_get_scale_min_k4_u32(ib_hi, hdr.y, hdr.z, hdr.w, sc_hi, mn_hi);
            const float dl_lo = dd.x * (float)sc_lo;
            const float ml_lo = dd.y * (float)mn_lo;
            const float dl_hi = dd.x * (float)sc_hi;
            const float ml_hi = dd.y * (float)mn_hi;
            const uint32_t lo0 = qv.x & 0x0f0f0f0fu;
            const uint32_t lo1 = qv.y & 0x0f0f0f0fu;
            const uint32_t hi0 = (qv.x >> 4) & 0x0f0f0f0fu;
            const uint32_t hi1 = (qv.y >> 4) & 0x0f0f0f0fu;
            uint4 out_lo;
            out_lo.x = muse_pack_f32x2_to_h2_u32(
                fmaf(dl_lo, (float)(lo0 & 0xffu), -ml_lo),
                fmaf(dl_lo, (float)((lo0 >> 8) & 0xffu), -ml_lo)
            );
            out_lo.y = muse_pack_f32x2_to_h2_u32(
                fmaf(dl_lo, (float)((lo0 >> 16) & 0xffu), -ml_lo),
                fmaf(dl_lo, (float)((lo0 >> 24) & 0xffu), -ml_lo)
            );
            out_lo.z = muse_pack_f32x2_to_h2_u32(
                fmaf(dl_lo, (float)(lo1 & 0xffu), -ml_lo),
                fmaf(dl_lo, (float)((lo1 >> 8) & 0xffu), -ml_lo)
            );
            out_lo.w = muse_pack_f32x2_to_h2_u32(
                fmaf(dl_lo, (float)((lo1 >> 16) & 0xffu), -ml_lo),
                fmaf(dl_lo, (float)((lo1 >> 24) & 0xffu), -ml_lo)
            );
            *reinterpret_cast<uint4*>(dst + (size_t)blk_idx * 256u + ib_lo * 32 + sub * 8) = out_lo;

            uint4 out_hi;
            out_hi.x = muse_pack_f32x2_to_h2_u32(
                fmaf(dl_hi, (float)(hi0 & 0xffu), -ml_hi),
                fmaf(dl_hi, (float)((hi0 >> 8) & 0xffu), -ml_hi)
            );
            out_hi.y = muse_pack_f32x2_to_h2_u32(
                fmaf(dl_hi, (float)((hi0 >> 16) & 0xffu), -ml_hi),
                fmaf(dl_hi, (float)((hi0 >> 24) & 0xffu), -ml_hi)
            );
            out_hi.z = muse_pack_f32x2_to_h2_u32(
                fmaf(dl_hi, (float)(hi1 & 0xffu), -ml_hi),
                fmaf(dl_hi, (float)((hi1 >> 8) & 0xffu), -ml_hi)
            );
            out_hi.w = muse_pack_f32x2_to_h2_u32(
                fmaf(dl_hi, (float)((hi1 >> 16) & 0xffu), -ml_hi),
                fmaf(dl_hi, (float)((hi1 >> 24) & 0xffu), -ml_hi)
            );
            *reinterpret_cast<uint4*>(dst + (size_t)blk_idx * 256u + ib_hi * 32 + sub * 8) = out_hi;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_q4_0_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 5;
    const int total = N * nb;

    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 18u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint8_t qb = __ldg(blk + 2 + (lane & 15));
        const int q = (lane < 16) ? (int)(qb & 0x0fu) : (int)(qb >> 4);
        dst[(size_t)blk_idx * 32u + lane] = __float2half_rn(muse_clamp_f16_range(d * (float)(q - 8)));
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_q8_0_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 5;
    const int total = N * nb;
    const int sub = lane & 7;
    const int grp = lane >> 3;

    for (int base = (int)blockIdx.x * 32 + warp * 4; base < total; base += (int)gridDim.x * 32) {
        const int blk_idx = base + grp;
        if (blk_idx < total) {
            const uint8_t* blk = W + (size_t)blk_idx * 34u;
            const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
            const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
            const uint32_t q4 = muse_load_u32_ldg_aligned2(blk + 2 + sub * 4);
            const __half2 h0 = __floats2half2_rn(
                muse_clamp_f16_range(d * (float)(int8_t)(q4 & 0xffu)),
                muse_clamp_f16_range(d * (float)(int8_t)((q4 >> 8) & 0xffu))
            );
            const __half2 h1 = __floats2half2_rn(
                muse_clamp_f16_range(d * (float)(int8_t)((q4 >> 16) & 0xffu)),
                muse_clamp_f16_range(d * (float)(int8_t)((q4 >> 24) & 0xffu))
            );
            uint2 pack;
            pack.x = *reinterpret_cast<const uint32_t*>(&h0);
            pack.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(dst + (size_t)blk_idx * 32u + sub * 4) = pack;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_q5_k_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    const uint8_t hm = (uint8_t)(1u << ib);

    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 176u;
        const uint32_t dd_bits = __ldg(reinterpret_cast<const uint32_t*>(blk));
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dd_bits));
        const uint32_t sc0 = __ldg(reinterpret_cast<const uint32_t*>(blk + 4));
        const uint32_t sc1 = __ldg(reinterpret_cast<const uint32_t*>(blk + 8));
        const uint32_t sc2 = __ldg(reinterpret_cast<const uint32_t*>(blk + 12));
        uint8_t sc, mn;
        muse_get_scale_min_k4_u32(ib, sc0, sc1, sc2, sc, mn);
        const float dl = dd.x * (float)sc;
        const float ml = dd.y * (float)mn;
        const uint8_t* qh = blk + 16 + sub * 8;
        const uint8_t* qs = blk + 48 + grp64 * 32 + sub * 8;
        __half* out = dst + (size_t)blk_idx * 256u + ib * 32 + sub * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t qb = __ldg(qs + j);
            const int h = (__ldg(qh + j) & hm) ? 16 : 0;
            const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu)) | h;
            out[j] = __float2half_rn(muse_clamp_f16_range(fmaf(dl, (float)q, -ml)));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_q6_k_to_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    for (int blk_idx = (int)blockIdx.x * 8 + warp; blk_idx < total; blk_idx += (int)gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 210u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
        const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        const float dl = d * (float)(int8_t)__ldg(blk + 192 + sc_idx);
        const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
        const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
        __half* out = dst + (size_t)blk_idx * 256u + ib * 32 + sub * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t l = __ldg(ql + j);
            const uint8_t h = (__ldg(qh + j) >> qh_sh) & 3u;
            const int q = (int)((is_hi ? (l >> 4) : (l & 0x0fu)) | (h << 4)) - 32;
            out[j] = __float2half_rn(muse_clamp_f16_range(dl * (float)q));
        }
    }
}

}
