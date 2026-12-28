__device__ __forceinline__ float nc_load_f16_as_f32_ldg(const void* p) {
    return __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(p))));
}

template<int MT, bool ACT_RELU2>
__device__ __forceinline__ void nc_gemv_bf16_impl(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n,
    int N,
    int K,
    float clamp
) {
    const int lane = (int)threadIdx.x & 31;
    const uint16_t* wr = W + (size_t)n * (size_t)K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    const bool aligned16 = ((K & 7) == 0)
        && ((((uintptr_t)wr | (uintptr_t)X) & 15u) == 0u)
        && (((size_t)K * sizeof(float) & 15u) == 0u);
    if (aligned16) {
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const float w0 = nc_bf16_to_f32((uint16_t)(wv.x & 0xffffu));
            const float w1 = nc_bf16_to_f32((uint16_t)(wv.x >> 16));
            const float w2 = nc_bf16_to_f32((uint16_t)(wv.y & 0xffffu));
            const float w3 = nc_bf16_to_f32((uint16_t)(wv.y >> 16));
            const float w4 = nc_bf16_to_f32((uint16_t)(wv.z & 0xffffu));
            const float w5 = nc_bf16_to_f32((uint16_t)(wv.z >> 16));
            const float w6 = nc_bf16_to_f32((uint16_t)(wv.w & 0xffffu));
            const float w7 = nc_bf16_to_f32((uint16_t)(wv.w >> 16));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float* xm = X + (size_t)m * (size_t)K + k;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xm));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + 4));
                float s = fmaf(w0, x0.x, fmaf(w1, x0.y, acc[m]));
                s = fmaf(w2, x0.z, fmaf(w3, x0.w, s));
                s = fmaf(w4, x1.x, fmaf(w5, x1.y, s));
                acc[m] = fmaf(w6, x1.z, fmaf(w7, x1.w, s));
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wv = nc_bf16_to_f32(__ldg(wr + k));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)m * (size_t)K + k), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = ACT_RELU2 ? nc_relu2_tanh16(v, clamp) : v;
        }
    }
}

template<int MT, bool ACT_RELU2>
__device__ __forceinline__ void nc_gemv_q8_0_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n,
    int N,
    int K,
    float clamp
) {
    const int lane = (int)threadIdx.x & 31;
    const int sub_b = lane >> 3;
    const int j = lane & 7;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 34u;
    const nc_block_q8_1* xb = reinterpret_cast<const nc_block_q8_1*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = sub_b; b < nb; b += 4) {
        const uint8_t* blk = wr + (size_t)b * 34u;
        const float dw = nc_load_f16_as_f32_ldg(blk);
        const int wq = (int)nc_load_u32_aligned2_ldg(blk + 2 + j * 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const nc_block_q8_1* yb = xb + (size_t)m * (size_t)nb + b;
            const int xq = __ldg(reinterpret_cast<const int*>(yb->qs) + j);
            const int dp = __dp4a(wq, xq, 0);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)N + n] = ACT_RELU2 ? nc_relu2_tanh16(v, clamp) : v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void nc_gemv_q8_0_small_n_impl(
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
    const int sub_b = tid >> 3;
    const int j = tid & 7;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 34u;
    const nc_block_q8_1* xb = reinterpret_cast<const nc_block_q8_1*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = sub_b; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 34u;
        const float dw = nc_load_f16_as_f32_ldg(blk);
        const int wq = (int)nc_load_u32_aligned2_ldg(blk + 2 + j * 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const nc_block_q8_1* yb = xb + (size_t)m * (size_t)nb + b;
            const int xq = __ldg(reinterpret_cast<const int*>(yb->qs) + j);
            const int dp = __dp4a(wq, xq, 0);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            s_warp[m][wid] = v;
        }
    }
    __syncthreads();

    if (wid < MT) {
        float tot = (lane < 8) ? s_warp[wid][lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            Y[(size_t)wid * (size_t)N + n] = tot;
        }
    }
}

template<int MT>
__device__ __forceinline__ void nc_gemv_f32_impl(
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
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + k));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * (size_t)K + k));
                acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wv = __ldg(wr + k);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)m * (size_t)K + k), acc[m]);
            }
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

template<int MT>
__device__ __forceinline__ void nc_gemv_bf16_small_n_batched_impl(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n,
    int N,
    int K,
    float s_warp[8][8]
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* wr = W + (size_t)n * (size_t)K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    const bool aligned16 = ((K & 7) == 0)
        && ((((uintptr_t)wr | (uintptr_t)X) & 15u) == 0u)
        && (((size_t)K * sizeof(float) & 15u) == 0u);
    if (aligned16) {
        for (int k = tid * 8; k < K; k += (int)blockDim.x * 8) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const float w0 = nc_bf16_to_f32((uint16_t)(wv.x & 0xffffu));
            const float w1 = nc_bf16_to_f32((uint16_t)(wv.x >> 16));
            const float w2 = nc_bf16_to_f32((uint16_t)(wv.y & 0xffffu));
            const float w3 = nc_bf16_to_f32((uint16_t)(wv.y >> 16));
            const float w4 = nc_bf16_to_f32((uint16_t)(wv.z & 0xffffu));
            const float w5 = nc_bf16_to_f32((uint16_t)(wv.z >> 16));
            const float w6 = nc_bf16_to_f32((uint16_t)(wv.w & 0xffffu));
            const float w7 = nc_bf16_to_f32((uint16_t)(wv.w >> 16));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float* xm = X + (size_t)m * (size_t)K + k;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xm));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + 4));
                acc[m] = fmaf(w0, x0.x, acc[m]);
                acc[m] = fmaf(w1, x0.y, acc[m]);
                acc[m] = fmaf(w2, x0.z, acc[m]);
                acc[m] = fmaf(w3, x0.w, acc[m]);
                acc[m] = fmaf(w4, x1.x, acc[m]);
                acc[m] = fmaf(w5, x1.y, acc[m]);
                acc[m] = fmaf(w6, x1.z, acc[m]);
                acc[m] = fmaf(w7, x1.w, acc[m]);
            }
        }
    } else {
        for (int k = tid; k < K; k += (int)blockDim.x) {
            const float wv = nc_bf16_to_f32(__ldg(wr + k));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)m * (size_t)K + k), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            s_warp[m][wid] = v;
        }
    }
    __syncthreads();

    if (wid < MT) {
        float tot = (lane < 8) ? s_warp[wid][lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            Y[(size_t)wid * (size_t)N + n] = tot;
        }
    }
}

template<int MT>
__device__ __forceinline__ void nc_gemv_f32_small_n_batched_impl(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n,
    int N,
    int K,
    float s_warp[8][8]
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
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
        for (int k = tid * 4; k < K; k += (int)blockDim.x * 4) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + k));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * (size_t)K + k));
                acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
        }
    } else {
        for (int k = tid; k < K; k += (int)blockDim.x) {
            const float wv = __ldg(wr + k);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)m * (size_t)K + k), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            s_warp[m][wid] = v;
        }
    }
    __syncthreads();

    if (wid < MT) {
        float tot = (lane < 8) ? s_warp[wid][lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            Y[(size_t)wid * (size_t)N + n] = tot;
        }
    }
}

__device__ __forceinline__ void nc_q4k_get_scale_min(
    int j,
    const uint8_t* __restrict__ q,
    uint8_t& sc,
    uint8_t& mn
) {
    if (j < 4) {
        sc = (uint8_t)(__ldg(q + j) & 63u);
        mn = (uint8_t)(__ldg(q + j + 4) & 63u);
    } else {
        const uint8_t b_lo = __ldg(q + j + 4);
        const uint8_t b_hi_d = __ldg(q + j - 4);
        const uint8_t b_hi_m = __ldg(q + j);
        sc = (uint8_t)((b_lo & 0x0fu) | ((b_hi_d >> 6) << 4));
        mn = (uint8_t)((b_lo >> 4) | ((b_hi_m >> 6) << 4));
    }
}

template<int MT, bool ACT_RELU2>
__device__ __forceinline__ void nc_gemv_q4_k_q8_1_row_impl(
    const uint8_t* __restrict__ wr,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int out_col,
    int out_stride,
    int K,
    float clamp
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const nc_block_q8_1* xb = reinterpret_cast<const nc_block_q8_1*>(X_q8);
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
        const uint8_t* blk = wr + (size_t)b * 144u;
        const float d = nc_load_f16_as_f32_ldg(blk);
        const float dmin = nc_load_f16_as_f32_ldg(blk + 2);
        uint8_t sc, mn;
        nc_q4k_get_scale_min(ib, blk + 4, sc, mn);
        const float d_sc = d * (float)sc;
        const float dm_mn = dmin * (float)mn;
        const uint8_t* qp = blk + 16 + grp64 * 32 + sub * 8;
        const uint32_t q_lo_4 = __ldg(reinterpret_cast<const uint32_t*>(qp));
        const uint32_t q_hi_4 = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
        const int w0 = (int)((is_hi ? (q_lo_4 >> 4) : q_lo_4) & 0x0f0f0f0fu);
        const int w1 = (int)((is_hi ? (q_hi_4 >> 4) : q_hi_4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const nc_block_q8_1* yb = xb + (size_t)m * (size_t)nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
            if (sub == 0) {
                acc[m] = fmaf(-dm_mn, __ldg(&yb->ds.y), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)out_stride + out_col] = ACT_RELU2 ? nc_relu2_tanh16(v, clamp) : v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void nc_gemv_q4_k_small_n_impl(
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
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 144u;
    const nc_block_q8_1* xb = reinterpret_cast<const nc_block_q8_1*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = wid; b < nb; b += 8) {
        const uint8_t* blk = wr + (size_t)b * 144u;
        const float d = nc_load_f16_as_f32_ldg(blk);
        const float dmin = nc_load_f16_as_f32_ldg(blk + 2);
        uint8_t sc, mn;
        nc_q4k_get_scale_min(ib, blk + 4, sc, mn);
        const float d_sc = d * (float)sc;
        const float dm_mn = dmin * (float)mn;
        const uint8_t* qp = blk + 16 + grp64 * 32 + sub * 8;
        const uint32_t q_lo_4 = __ldg(reinterpret_cast<const uint32_t*>(qp));
        const uint32_t q_hi_4 = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
        const int w0 = (int)((is_hi ? (q_lo_4 >> 4) : q_lo_4) & 0x0f0f0f0fu);
        const int w1 = (int)((is_hi ? (q_hi_4 >> 4) : q_hi_4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const nc_block_q8_1* yb = xb + (size_t)m * (size_t)nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
            if (sub == 0) {
                acc[m] = fmaf(-dm_mn, __ldg(&yb->ds.y), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            s_warp[m][wid] = v;
        }
    }
    __syncthreads();

    if (wid < MT) {
        float tot = (lane < 8) ? s_warp[wid][lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            Y[(size_t)wid * (size_t)N + n] = tot;
        }
    }
}

template<int MT>
__device__ __forceinline__ void nc_gemv_q8_0_q8_1_row_impl(
    const uint8_t* __restrict__ wr,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int out_col,
    int out_stride,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int sub_b = lane >> 3;
    const int j = lane & 7;
    const int nb = K >> 5;
    const nc_block_q8_1* xb = reinterpret_cast<const nc_block_q8_1*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = sub_b; b < nb; b += 4) {
        const uint8_t* blk = wr + (size_t)b * 34u;
        const float dw = nc_load_f16_as_f32_ldg(blk);
        const int wq = (int)nc_load_u32_aligned2_ldg(blk + 2 + j * 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const nc_block_q8_1* yb = xb + (size_t)m * (size_t)nb + b;
            const int xq = __ldg(reinterpret_cast<const int*>(yb->qs) + j);
            const int dp = __dp4a(wq, xq, 0);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)out_stride + out_col] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void nc_gemv_bf16_row_impl(
    const uint16_t* __restrict__ wr,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int out_col,
    int out_stride,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    const bool aligned16 = ((K & 7) == 0)
        && ((((uintptr_t)wr | (uintptr_t)X) & 15u) == 0u)
        && (((size_t)K * sizeof(float) & 15u) == 0u);
    if (aligned16) {
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const float w0 = nc_bf16_to_f32((uint16_t)(wv.x & 0xffffu));
            const float w1 = nc_bf16_to_f32((uint16_t)(wv.x >> 16));
            const float w2 = nc_bf16_to_f32((uint16_t)(wv.y & 0xffffu));
            const float w3 = nc_bf16_to_f32((uint16_t)(wv.y >> 16));
            const float w4 = nc_bf16_to_f32((uint16_t)(wv.z & 0xffffu));
            const float w5 = nc_bf16_to_f32((uint16_t)(wv.z >> 16));
            const float w6 = nc_bf16_to_f32((uint16_t)(wv.w & 0xffffu));
            const float w7 = nc_bf16_to_f32((uint16_t)(wv.w >> 16));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float* xm = X + (size_t)m * (size_t)K + k;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xm));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + 4));
                float s = fmaf(w0, x0.x, fmaf(w1, x0.y, acc[m]));
                s = fmaf(w2, x0.z, fmaf(w3, x0.w, s));
                s = fmaf(w4, x1.x, fmaf(w5, x1.y, s));
                acc[m] = fmaf(w6, x1.z, fmaf(w7, x1.w, s));
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wv = nc_bf16_to_f32(__ldg(wr + k));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)m * (size_t)K + k), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)out_stride + out_col] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void nc_gemv_f32_row_impl(
    const float* __restrict__ wr,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int out_col,
    int out_stride,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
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
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + k));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * (size_t)K + k));
                acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wv = __ldg(wr + k);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(wv, __ldg(X + (size_t)m * (size_t)K + k), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * (size_t)out_stride + out_col] = v;
        }
    }
}

__device__ __forceinline__ void nc_q4k_scale_min_u32(
    int j,
    uint32_t sc0,
    uint32_t sc1,
    uint32_t sc2,
    uint8_t& sc,
    uint8_t& mn
) {
    if (j < 4) {
        const int sh = j << 3;
        sc = (uint8_t)((sc0 >> sh) & 63u);
        mn = (uint8_t)((sc1 >> sh) & 63u);
    } else {
        const int sh = (j - 4) << 3;
        const uint8_t b_lo = (uint8_t)((sc2 >> sh) & 0xffu);
        const uint8_t b_hi_d = (uint8_t)((sc0 >> sh) & 0xffu);
        const uint8_t b_hi_m = (uint8_t)((sc1 >> sh) & 0xffu);
        sc = (uint8_t)((b_lo & 0x0fu) | ((b_hi_d >> 6) << 4));
        mn = (uint8_t)((b_lo >> 4) | ((b_hi_m >> 6) << 4));
    }
}

template<int MC>
__device__ __forceinline__ void nc_gemv_col_q8_0_sparse_impl(
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ X,
    const uint32_t* __restrict__ union_mask,
    float* __restrict__ Y,
    int r,
    int N,
    int K
) {
    const int nb_cols = K >> 5;
    const size_t group_bytes = (size_t)N * 34u;
    const size_t scale_bytes = (size_t)N * 2u;
    float tot[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        tot[m] = 0.0f;
    }

    for (int bg = 0; bg < nb_cols; ++bg) {
        uint32_t um = __ldg(union_mask + bg);
        if (um == 0u) {
            continue;
        }
        const uint8_t* grp = W_col + (size_t)bg * group_bytes;
        const float dw = nc_load_f16_as_f32_ldg(grp + (size_t)r * 2u);
        const int8_t* cols_data = reinterpret_cast<const int8_t*>(grp + scale_bytes);
        float grp_acc[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            grp_acc[m] = 0.0f;
        }
        const int k_base = bg << 5;
        while (um != 0u) {
            const int c = __ffs((int)um) - 1;
            um &= (um - 1u);
            const float wv = (float)__ldg(cols_data + (size_t)c * (size_t)N + r);
            const int k = k_base + c;
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float xv = __ldg(X + (size_t)m * (size_t)K + k);
                grp_acc[m] = fmaf(wv, xv, grp_acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            tot[m] = fmaf(dw, grp_acc[m], tot[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        Y[(size_t)m * (size_t)N + r] = tot[m];
    }
}

template<int MC>
__device__ __forceinline__ void nc_gemv_col_q4_k_sparse_impl(
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ X,
    const uint32_t* __restrict__ union_mask,
    const float* __restrict__ sum_y_sub,
    float* __restrict__ Y,
    int row_lo,
    int row_hi,
    bool has_hi,
    size_t byte_off,
    size_t col_nb,
    int N,
    int K
) {
    const int nsb = K >> 8;
    const int nb32 = K >> 5;
    const size_t hdr_bytes = (size_t)N * 16u;
    const size_t sb_bytes = hdr_bytes + 256u * col_nb;

    float tot_lo[MC];
    float tot_hi[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        tot_lo[m] = 0.0f;
        tot_hi[m] = 0.0f;
    }

    for (int sb = 0; sb < nsb; ++sb) {
        const int bg0 = sb << 3;
        uint32_t sb_any = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_any |= __ldg(union_mask + bg0 + j);
        }
        if (sb_any == 0u) {
            continue;
        }
        const uint8_t* grp = W_col + (size_t)sb * sb_bytes;
        const uint32_t* p_ddmin = reinterpret_cast<const uint32_t*>(grp);
        const uint32_t* p_sc0 = p_ddmin + (size_t)N;
        const uint32_t* p_sc1 = p_sc0 + (size_t)N;
        const uint32_t* p_sc2 = p_sc1 + (size_t)N;

        const uint32_t dd_lo = __ldg(p_ddmin + row_lo);
        const float d_lo = __half2float(__ushort_as_half((uint16_t)(dd_lo & 0xffffu)));
        const float dmin_lo = __half2float(__ushort_as_half((uint16_t)(dd_lo >> 16)));
        const uint32_t sc0_lo = __ldg(p_sc0 + row_lo);
        const uint32_t sc1_lo = __ldg(p_sc1 + row_lo);
        const uint32_t sc2_lo = __ldg(p_sc2 + row_lo);

        float d_hi = 0.0f;
        float dmin_hi = 0.0f;
        uint32_t sc0_hi = 0u;
        uint32_t sc1_hi = 0u;
        uint32_t sc2_hi = 0u;
        if (has_hi) {
            const uint32_t dd_hi = __ldg(p_ddmin + row_hi);
            d_hi = __half2float(__ushort_as_half((uint16_t)(dd_hi & 0xffffu)));
            dmin_hi = __half2float(__ushort_as_half((uint16_t)(dd_hi >> 16)));
            sc0_hi = __ldg(p_sc0 + row_hi);
            sc1_hi = __ldg(p_sc1 + row_hi);
            sc2_hi = __ldg(p_sc2 + row_hi);
        }
        const uint8_t* cols_data = grp + hdr_bytes;

        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            uint32_t um = __ldg(union_mask + bg0 + j);
            if (um == 0u) {
                continue;
            }
            float grp_lo[MC];
            float grp_hi[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                grp_lo[m] = 0.0f;
                grp_hi[m] = 0.0f;
            }
            const int c_sub_base = j << 5;
            const int k_sub_base = (bg0 + j) << 5;
            while (um != 0u) {
                const int l = __ffs((int)um) - 1;
                um &= (um - 1u);
                const uint8_t packed = __ldg(cols_data + (size_t)(c_sub_base + l) * col_nb + byte_off);
                const float w_lo = (float)(packed & 0x0fu);
                const float w_hi = (float)(packed >> 4);
                const int k = k_sub_base + l;
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const float xv = __ldg(X + (size_t)m * (size_t)K + k);
                    grp_lo[m] = fmaf(w_lo, xv, grp_lo[m]);
                    grp_hi[m] = fmaf(w_hi, xv, grp_hi[m]);
                }
            }
            uint8_t s_lo, m_lo;
            nc_q4k_scale_min_u32(j, sc0_lo, sc1_lo, sc2_lo, s_lo, m_lo);
            const float dl_lo = d_lo * (float)s_lo;
            const float ml_lo = dmin_lo * (float)m_lo;
            uint8_t s_hi = 0u, m_hi = 0u;
            if (has_hi) {
                nc_q4k_scale_min_u32(j, sc0_hi, sc1_hi, sc2_hi, s_hi, m_hi);
            }
            const float dl_hi = d_hi * (float)s_hi;
            const float ml_hi = dmin_hi * (float)m_hi;
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float sy = __ldg(sum_y_sub + (size_t)m * (size_t)nb32 + bg0 + j);
                tot_lo[m] = fmaf(dl_lo, grp_lo[m], fmaf(-ml_lo, sy, tot_lo[m]));
                tot_hi[m] = fmaf(dl_hi, grp_hi[m], fmaf(-ml_hi, sy, tot_hi[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        Y[(size_t)m * (size_t)N + row_lo] = tot_lo[m];
        if (has_hi) {
            Y[(size_t)m * (size_t)N + row_hi] = tot_hi[m];
        }
    }
}

template<int MC>
__device__ __forceinline__ void nc_gemv_col_bf16_sparse_impl(
    const uint16_t* __restrict__ W_col,
    const float* __restrict__ X,
    const uint32_t* __restrict__ union_mask,
    float* __restrict__ Y,
    int r,
    int N,
    int K
) {
    const int nb_cols = K >> 5;
    float tot[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        tot[m] = 0.0f;
    }

    for (int bg = 0; bg < nb_cols; ++bg) {
        uint32_t um = __ldg(union_mask + bg);
        if (um == 0u) {
            continue;
        }
        const int k_base = bg << 5;
        while (um != 0u) {
            const int c = __ffs((int)um) - 1;
            um &= (um - 1u);
            const int k = k_base + c;
            const float wv = nc_bf16_to_f32(__ldg(W_col + (size_t)k * (size_t)N + r));
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float xv = __ldg(X + (size_t)m * (size_t)K + k);
                tot[m] = fmaf(wv, xv, tot[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        Y[(size_t)m * (size_t)N + r] = tot[m];
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 2) k_nc_gemv_bf16_f32(
    const uint16_t* __restrict__ W,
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
            case 1: nc_gemv_bf16_impl<1, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 2: nc_gemv_bf16_impl<2, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 3: nc_gemv_bf16_impl<3, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 4: nc_gemv_bf16_impl<4, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 5: nc_gemv_bf16_impl<5, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 6: nc_gemv_bf16_impl<6, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 7: nc_gemv_bf16_impl<7, false>(W, xm, ym, n, N, K, 0.0f); break;
            default: nc_gemv_bf16_impl<8, false>(W, xm, ym, n, N, K, 0.0f); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_bf16_relu2_f32(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int N,
    int K,
    float clamp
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
            case 1: nc_gemv_bf16_impl<1, true>(W, xm, ym, n, N, K, clamp); break;
            case 2: nc_gemv_bf16_impl<2, true>(W, xm, ym, n, N, K, clamp); break;
            case 3: nc_gemv_bf16_impl<3, true>(W, xm, ym, n, N, K, clamp); break;
            case 4: nc_gemv_bf16_impl<4, true>(W, xm, ym, n, N, K, clamp); break;
            case 5: nc_gemv_bf16_impl<5, true>(W, xm, ym, n, N, K, clamp); break;
            case 6: nc_gemv_bf16_impl<6, true>(W, xm, ym, n, N, K, clamp); break;
            case 7: nc_gemv_bf16_impl<7, true>(W, xm, ym, n, N, K, clamp); break;
            default: nc_gemv_bf16_impl<8, true>(W, xm, ym, n, N, K, clamp); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_bf16_small_n_batched_f32(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ float s_warp[8][8];
    const int n = (int)blockIdx.x;
    if (n >= N || M <= 0 || K <= 0) {
        return;
    }
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const float* xm = X + (size_t)m0 * (size_t)K;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_bf16_small_n_batched_impl<1>(W, xm, ym, n, N, K, s_warp); break;
            case 2: nc_gemv_bf16_small_n_batched_impl<2>(W, xm, ym, n, N, K, s_warp); break;
            case 3: nc_gemv_bf16_small_n_batched_impl<3>(W, xm, ym, n, N, K, s_warp); break;
            case 4: nc_gemv_bf16_small_n_batched_impl<4>(W, xm, ym, n, N, K, s_warp); break;
            case 5: nc_gemv_bf16_small_n_batched_impl<5>(W, xm, ym, n, N, K, s_warp); break;
            case 6: nc_gemv_bf16_small_n_batched_impl<6>(W, xm, ym, n, N, K, s_warp); break;
            case 7: nc_gemv_bf16_small_n_batched_impl<7>(W, xm, ym, n, N, K, s_warp); break;
            default: nc_gemv_bf16_small_n_batched_impl<8>(W, xm, ym, n, N, K, s_warp); break;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_gemv_bf16_small_n_f32(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K
) {
    __shared__ float s_warp[8];
    const int n = (int)blockIdx.x;
    if (n >= N || K <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* wr = W + (size_t)n * (size_t)K;

    float acc = 0.0f;
    const bool aligned16 = ((K & 7) == 0) && ((((uintptr_t)wr | (uintptr_t)X) & 15u) == 0u);
    if (aligned16) {
        for (int k = tid * 8; k < K; k += (int)blockDim.x * 8) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(X + k));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(X + k + 4));
            acc = fmaf(nc_bf16_to_f32((uint16_t)(wv.x & 0xffffu)), x0.x, acc);
            acc = fmaf(nc_bf16_to_f32((uint16_t)(wv.x >> 16)), x0.y, acc);
            acc = fmaf(nc_bf16_to_f32((uint16_t)(wv.y & 0xffffu)), x0.z, acc);
            acc = fmaf(nc_bf16_to_f32((uint16_t)(wv.y >> 16)), x0.w, acc);
            acc = fmaf(nc_bf16_to_f32((uint16_t)(wv.z & 0xffffu)), x1.x, acc);
            acc = fmaf(nc_bf16_to_f32((uint16_t)(wv.z >> 16)), x1.y, acc);
            acc = fmaf(nc_bf16_to_f32((uint16_t)(wv.w & 0xffffu)), x1.z, acc);
            acc = fmaf(nc_bf16_to_f32((uint16_t)(wv.w >> 16)), x1.w, acc);
        }
    } else {
        for (int k = tid; k < K; k += (int)blockDim.x) {
            acc = fmaf(nc_bf16_to_f32(__ldg(wr + k)), __ldg(X + k), acc);
        }
    }
    acc = nc_warp_reduce_sum(acc);
    if (lane == 0) {
        s_warp[wid] = acc;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            Y[n] = tot;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_q8_0_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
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
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_q8_0_q8_1_impl<1, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 2: nc_gemv_q8_0_q8_1_impl<2, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 3: nc_gemv_q8_0_q8_1_impl<3, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 4: nc_gemv_q8_0_q8_1_impl<4, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 5: nc_gemv_q8_0_q8_1_impl<5, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 6: nc_gemv_q8_0_q8_1_impl<6, false>(W, xm, ym, n, N, K, 0.0f); break;
            case 7: nc_gemv_q8_0_q8_1_impl<7, false>(W, xm, ym, n, N, K, 0.0f); break;
            default: nc_gemv_q8_0_q8_1_impl<8, false>(W, xm, ym, n, N, K, 0.0f); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_q8_0_relu2_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K,
    float clamp
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || K <= 0) {
        return;
    }
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_q8_0_q8_1_impl<1, true>(W, xm, ym, n, N, K, clamp); break;
            case 2: nc_gemv_q8_0_q8_1_impl<2, true>(W, xm, ym, n, N, K, clamp); break;
            case 3: nc_gemv_q8_0_q8_1_impl<3, true>(W, xm, ym, n, N, K, clamp); break;
            case 4: nc_gemv_q8_0_q8_1_impl<4, true>(W, xm, ym, n, N, K, clamp); break;
            case 5: nc_gemv_q8_0_q8_1_impl<5, true>(W, xm, ym, n, N, K, clamp); break;
            case 6: nc_gemv_q8_0_q8_1_impl<6, true>(W, xm, ym, n, N, K, clamp); break;
            case 7: nc_gemv_q8_0_q8_1_impl<7, true>(W, xm, ym, n, N, K, clamp); break;
            default: nc_gemv_q8_0_q8_1_impl<8, true>(W, xm, ym, n, N, K, clamp); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_q8_0_small_n_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ float s_warp[8][8];
    const int n = (int)blockIdx.x;
    if (n >= N || M <= 0 || K <= 0) {
        return;
    }
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_q8_0_small_n_impl<1>(W, xm, ym, n, N, K, s_warp); break;
            case 2: nc_gemv_q8_0_small_n_impl<2>(W, xm, ym, n, N, K, s_warp); break;
            case 3: nc_gemv_q8_0_small_n_impl<3>(W, xm, ym, n, N, K, s_warp); break;
            case 4: nc_gemv_q8_0_small_n_impl<4>(W, xm, ym, n, N, K, s_warp); break;
            case 5: nc_gemv_q8_0_small_n_impl<5>(W, xm, ym, n, N, K, s_warp); break;
            case 6: nc_gemv_q8_0_small_n_impl<6>(W, xm, ym, n, N, K, s_warp); break;
            case 7: nc_gemv_q8_0_small_n_impl<7>(W, xm, ym, n, N, K, s_warp); break;
            default: nc_gemv_q8_0_small_n_impl<8>(W, xm, ym, n, N, K, s_warp); break;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_f32_f32(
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
            case 1: nc_gemv_f32_impl<1>(W, xm, ym, n, N, K); break;
            case 2: nc_gemv_f32_impl<2>(W, xm, ym, n, N, K); break;
            case 3: nc_gemv_f32_impl<3>(W, xm, ym, n, N, K); break;
            case 4: nc_gemv_f32_impl<4>(W, xm, ym, n, N, K); break;
            case 5: nc_gemv_f32_impl<5>(W, xm, ym, n, N, K); break;
            case 6: nc_gemv_f32_impl<6>(W, xm, ym, n, N, K); break;
            case 7: nc_gemv_f32_impl<7>(W, xm, ym, n, N, K); break;
            default: nc_gemv_f32_impl<8>(W, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_f32_small_n_batched_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ float s_warp[8][8];
    const int n = (int)blockIdx.x;
    if (n >= N || M <= 0 || K <= 0) {
        return;
    }
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const float* xm = X + (size_t)m0 * (size_t)K;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_f32_small_n_batched_impl<1>(W, xm, ym, n, N, K, s_warp); break;
            case 2: nc_gemv_f32_small_n_batched_impl<2>(W, xm, ym, n, N, K, s_warp); break;
            case 3: nc_gemv_f32_small_n_batched_impl<3>(W, xm, ym, n, N, K, s_warp); break;
            case 4: nc_gemv_f32_small_n_batched_impl<4>(W, xm, ym, n, N, K, s_warp); break;
            case 5: nc_gemv_f32_small_n_batched_impl<5>(W, xm, ym, n, N, K, s_warp); break;
            case 6: nc_gemv_f32_small_n_batched_impl<6>(W, xm, ym, n, N, K, s_warp); break;
            case 7: nc_gemv_f32_small_n_batched_impl<7>(W, xm, ym, n, N, K, s_warp); break;
            default: nc_gemv_f32_small_n_batched_impl<8>(W, xm, ym, n, N, K, s_warp); break;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_gemv_f32_small_n_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K
) {
    __shared__ float s_warp[8];
    const int n = (int)blockIdx.x;
    if (n >= N || K <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* wr = W + (size_t)n * (size_t)K;

    float acc = 0.0f;
    const bool aligned16 = ((K & 3) == 0) && ((((uintptr_t)wr | (uintptr_t)X) & 15u) == 0u);
    if (aligned16) {
        for (int k = tid * 4; k < K; k += (int)blockDim.x * 4) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + k));
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + k));
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
    } else {
        for (int k = tid; k < K; k += (int)blockDim.x) {
            acc = fmaf(__ldg(wr + k), __ldg(X + k), acc);
        }
    }
    acc = nc_warp_reduce_sum(acc);
    if (lane == 0) {
        s_warp[wid] = acc;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            Y[n] = tot;
        }
    }
}

__global__ void k_nc_bf16_to_f16(
    const uint16_t* __restrict__ src_bf16,
    __half* __restrict__ dst_f16,
    uint64_t n_elems
) {
    const uint64_t idx = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) * 8u;
    if (idx + 7u < n_elems && ((((uintptr_t)src_bf16 | (uintptr_t)dst_f16) & 15u) == 0u)) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(src_bf16 + idx));
        __align__(16) __half2 p[4];
        p[0] = __floats2half2_rn(
            nc_clamp_f16_range(nc_bf16_to_f32((uint16_t)(wv.x & 0xffffu))),
            nc_clamp_f16_range(nc_bf16_to_f32((uint16_t)(wv.x >> 16)))
        );
        p[1] = __floats2half2_rn(
            nc_clamp_f16_range(nc_bf16_to_f32((uint16_t)(wv.y & 0xffffu))),
            nc_clamp_f16_range(nc_bf16_to_f32((uint16_t)(wv.y >> 16)))
        );
        p[2] = __floats2half2_rn(
            nc_clamp_f16_range(nc_bf16_to_f32((uint16_t)(wv.z & 0xffffu))),
            nc_clamp_f16_range(nc_bf16_to_f32((uint16_t)(wv.z >> 16)))
        );
        p[3] = __floats2half2_rn(
            nc_clamp_f16_range(nc_bf16_to_f32((uint16_t)(wv.w & 0xffffu))),
            nc_clamp_f16_range(nc_bf16_to_f32((uint16_t)(wv.w >> 16)))
        );
        *reinterpret_cast<uint4*>(dst_f16 + idx) = *reinterpret_cast<const uint4*>(p);
    } else {
        for (uint64_t i = idx; i < n_elems && i < idx + 8u; ++i) {
            dst_f16[i] = __float2half_rn(nc_clamp_f16_range(nc_bf16_to_f32(__ldg(src_bf16 + i))));
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_q8_0_to_f16(
    const uint8_t* __restrict__ src_q8_0,
    __half* __restrict__ dst_f16,
    int N,
    int K
) {
    const int tid = (int)threadIdx.x;
    const int sub_b = tid >> 3;
    const int j = tid & 7;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const size_t blk_idx = (size_t)blockIdx.x * 32u + (size_t)sub_b;
    if (blk_idx >= total_blks) {
        return;
    }
    const uint8_t* blk = src_q8_0 + blk_idx * 34u;
    const float dw = nc_load_f16_as_f32_ldg(blk);
    const uint32_t q4 = nc_load_u32_aligned2_ldg(blk + 2 + j * 4);
    const float v0 = nc_clamp_f16_range(dw * (float)(int8_t)(q4 & 0xffu));
    const float v1 = nc_clamp_f16_range(dw * (float)(int8_t)((q4 >> 8) & 0xffu));
    const float v2 = nc_clamp_f16_range(dw * (float)(int8_t)((q4 >> 16) & 0xffu));
    const float v3 = nc_clamp_f16_range(dw * (float)(int8_t)((q4 >> 24) & 0xffu));
    __align__(8) __half2 p[2];
    p[0] = __floats2half2_rn(v0, v1);
    p[1] = __floats2half2_rn(v2, v3);
    *reinterpret_cast<uint2*>(dst_f16 + blk_idx * 32u + j * 4) = *reinterpret_cast<const uint2*>(p);
}

__device__ __forceinline__ void nc_lora_r8_epilogue(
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

        const float w0 = nc_warp_reduce_sum_all(acc0);
        if (lane == 0) {
            s_warp[r0][wid] = w0;
        }
        if (h1) {
            const float w1 = nc_warp_reduce_sum_all(acc1);
            if (lane == 0) {
                s_warp[r0 + 1][wid] = w1;
            }
        }
        if (h2) {
            const float w2 = nc_warp_reduce_sum_all(acc2);
            if (lane == 0) {
                s_warp[r0 + 2][wid] = w2;
            }
        }
        if (h3) {
            const float w3 = nc_warp_reduce_sum_all(acc3);
            if (lane == 0) {
                s_warp[r0 + 3][wid] = w3;
            }
        }
    }

    nc_lora_r8_epilogue(B_T, y, sc, t, out_dim, rank, s_warp, s_h);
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
                const float xv = nc_load_f16_as_f32_ldg(x_row + k);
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

        const float w0 = nc_warp_reduce_sum_all(acc0);
        if (lane == 0) {
            s_warp[r0][wid] = w0;
        }
        if (h1) {
            const float w1 = nc_warp_reduce_sum_all(acc1);
            if (lane == 0) {
                s_warp[r0 + 1][wid] = w1;
            }
        }
        if (h2) {
            const float w2 = nc_warp_reduce_sum_all(acc2);
            if (lane == 0) {
                s_warp[r0 + 2][wid] = w2;
            }
        }
        if (h3) {
            const float w3 = nc_warp_reduce_sum_all(acc3);
            if (lane == 0) {
                s_warp[r0 + 3][wid] = w3;
            }
        }
    }

    nc_lora_r8_epilogue(B_T, y, sc, t, out_dim, rank, s_warp, s_h);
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
    const nc_block_q8_1* xb_row = reinterpret_cast<const nc_block_q8_1*>(x) + (size_t)t * (size_t)nb32;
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
                const nc_block_q8_1* blk = xb_row + b;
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
                const nc_block_q8_1* blk = xb_row + b;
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

        const float w0 = nc_warp_reduce_sum_all(acc0);
        if (lane == 0) {
            s_warp[r0][wid] = w0;
        }
        if (h1) {
            const float w1 = nc_warp_reduce_sum_all(acc1);
            if (lane == 0) {
                s_warp[r0 + 1][wid] = w1;
            }
        }
        if (h2) {
            const float w2 = nc_warp_reduce_sum_all(acc2);
            if (lane == 0) {
                s_warp[r0 + 2][wid] = w2;
            }
        }
        if (h3) {
            const float w3 = nc_warp_reduce_sum_all(acc3);
            if (lane == 0) {
                s_warp[r0 + 3][wid] = w3;
            }
        }
    }

    nc_lora_r8_epilogue(B_T, y, sc, t, out_dim, rank, s_warp, s_h);
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_q4_k_q8_1(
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
    const size_t row_bytes = (size_t)(K >> 8) * 144u;
    const uint8_t* wr = W + (size_t)n * row_bytes;
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_q4_k_q8_1_row_impl<1, false>(wr, xm, ym, n, N, K, 0.0f); break;
            case 2: nc_gemv_q4_k_q8_1_row_impl<2, false>(wr, xm, ym, n, N, K, 0.0f); break;
            case 3: nc_gemv_q4_k_q8_1_row_impl<3, false>(wr, xm, ym, n, N, K, 0.0f); break;
            case 4: nc_gemv_q4_k_q8_1_row_impl<4, false>(wr, xm, ym, n, N, K, 0.0f); break;
            case 5: nc_gemv_q4_k_q8_1_row_impl<5, false>(wr, xm, ym, n, N, K, 0.0f); break;
            case 6: nc_gemv_q4_k_q8_1_row_impl<6, false>(wr, xm, ym, n, N, K, 0.0f); break;
            case 7: nc_gemv_q4_k_q8_1_row_impl<7, false>(wr, xm, ym, n, N, K, 0.0f); break;
            default: nc_gemv_q4_k_q8_1_row_impl<8, false>(wr, xm, ym, n, N, K, 0.0f); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_q4_k_relu2_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int N,
    int K,
    float clamp
) {
    const int wid = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * 8 + wid;
    if (n >= N || M <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 144u;
    const uint8_t* wr = W + (size_t)n * row_bytes;
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_q4_k_q8_1_row_impl<1, true>(wr, xm, ym, n, N, K, clamp); break;
            case 2: nc_gemv_q4_k_q8_1_row_impl<2, true>(wr, xm, ym, n, N, K, clamp); break;
            case 3: nc_gemv_q4_k_q8_1_row_impl<3, true>(wr, xm, ym, n, N, K, clamp); break;
            case 4: nc_gemv_q4_k_q8_1_row_impl<4, true>(wr, xm, ym, n, N, K, clamp); break;
            case 5: nc_gemv_q4_k_q8_1_row_impl<5, true>(wr, xm, ym, n, N, K, clamp); break;
            case 6: nc_gemv_q4_k_q8_1_row_impl<6, true>(wr, xm, ym, n, N, K, clamp); break;
            case 7: nc_gemv_q4_k_q8_1_row_impl<7, true>(wr, xm, ym, n, N, K, clamp); break;
            default: nc_gemv_q4_k_q8_1_row_impl<8, true>(wr, xm, ym, n, N, K, clamp); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_q4_k_small_n_q8_1(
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
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_q4_k_small_n_impl<1>(W, xm, ym, n, N, K, s_warp); break;
            case 2: nc_gemv_q4_k_small_n_impl<2>(W, xm, ym, n, N, K, s_warp); break;
            case 3: nc_gemv_q4_k_small_n_impl<3>(W, xm, ym, n, N, K, s_warp); break;
            case 4: nc_gemv_q4_k_small_n_impl<4>(W, xm, ym, n, N, K, s_warp); break;
            case 5: nc_gemv_q4_k_small_n_impl<5>(W, xm, ym, n, N, K, s_warp); break;
            case 6: nc_gemv_q4_k_small_n_impl<6>(W, xm, ym, n, N, K, s_warp); break;
            case 7: nc_gemv_q4_k_small_n_impl<7>(W, xm, ym, n, N, K, s_warp); break;
            default: nc_gemv_q4_k_small_n_impl<8>(W, xm, ym, n, N, K, s_warp); break;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_dequant_q4_k_f16(
    const uint8_t* __restrict__ src_q4_k,
    __half* __restrict__ dst_f16,
    int N,
    int K
) {
    if (N <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t nb = (size_t)(K >> 8);
    const size_t total_blks = (size_t)N * nb;
    const size_t blk_idx = (size_t)blockIdx.x * 8u + (size_t)wid;
    if (blk_idx >= total_blks) {
        return;
    }
    const uint8_t* blk = src_q4_k + blk_idx * 144u;
    const float d = nc_load_f16_as_f32_ldg(blk);
    const float dmin = nc_load_f16_as_f32_ldg(blk + 2);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    uint8_t sc, mn;
    nc_q4k_get_scale_min(ib, blk + 4, sc, mn);
    const float dl = d * (float)sc;
    const float ml = dmin * (float)mn;
    const uint8_t* qp = blk + 16 + grp64 * 32 + sub * 8;
    const uint32_t q_lo_4 = __ldg(reinterpret_cast<const uint32_t*>(qp));
    const uint32_t q_hi_4 = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
    const uint32_t w0 = (is_hi ? (q_lo_4 >> 4) : q_lo_4) & 0x0f0f0f0fu;
    const uint32_t w1 = (is_hi ? (q_hi_4 >> 4) : q_hi_4) & 0x0f0f0f0fu;
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(
        nc_clamp_f16_range(fmaf(dl, (float)(w0 & 0xffu), -ml)),
        nc_clamp_f16_range(fmaf(dl, (float)((w0 >> 8) & 0xffu), -ml))
    );
    p[1] = __floats2half2_rn(
        nc_clamp_f16_range(fmaf(dl, (float)((w0 >> 16) & 0xffu), -ml)),
        nc_clamp_f16_range(fmaf(dl, (float)((w0 >> 24) & 0xffu), -ml))
    );
    p[2] = __floats2half2_rn(
        nc_clamp_f16_range(fmaf(dl, (float)(w1 & 0xffu), -ml)),
        nc_clamp_f16_range(fmaf(dl, (float)((w1 >> 8) & 0xffu), -ml))
    );
    p[3] = __floats2half2_rn(
        nc_clamp_f16_range(fmaf(dl, (float)((w1 >> 16) & 0xffu), -ml)),
        nc_clamp_f16_range(fmaf(dl, (float)((w1 >> 24) & 0xffu), -ml))
    );
    __half* out = dst_f16 + blk_idx * 256u + (size_t)(ib * 32 + sub * 8);
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void __launch_bounds__(256, 2) k_nc_lm_head_shortlist_q8_0(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    const int32_t* __restrict__ shortlist_ids,
    float* __restrict__ Y,
    int M,
    int shortlist_n,
    int vocab_full,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int idx = (int)blockIdx.x * 8 + wid;
    if (idx >= shortlist_n || M <= 0 || K <= 0 || vocab_full <= 0 || (K & 31) != 0) {
        return;
    }
    const int32_t w_row = __ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
            const int mc = min(8, M - m0);
            if (lane == 0) {
                for (int m = 0; m < mc; ++m) {
                    Y[(size_t)(m0 + m) * (size_t)shortlist_n + idx] = -INFINITY;
                }
            }
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 5) * 34u;
    const uint8_t* wr = W + (size_t)w_row * row_bytes;
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)shortlist_n;
        switch (mc) {
            case 1: nc_gemv_q8_0_q8_1_row_impl<1>(wr, xm, ym, idx, shortlist_n, K); break;
            case 2: nc_gemv_q8_0_q8_1_row_impl<2>(wr, xm, ym, idx, shortlist_n, K); break;
            case 3: nc_gemv_q8_0_q8_1_row_impl<3>(wr, xm, ym, idx, shortlist_n, K); break;
            case 4: nc_gemv_q8_0_q8_1_row_impl<4>(wr, xm, ym, idx, shortlist_n, K); break;
            case 5: nc_gemv_q8_0_q8_1_row_impl<5>(wr, xm, ym, idx, shortlist_n, K); break;
            case 6: nc_gemv_q8_0_q8_1_row_impl<6>(wr, xm, ym, idx, shortlist_n, K); break;
            case 7: nc_gemv_q8_0_q8_1_row_impl<7>(wr, xm, ym, idx, shortlist_n, K); break;
            default: nc_gemv_q8_0_q8_1_row_impl<8>(wr, xm, ym, idx, shortlist_n, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_lm_head_shortlist_q4_k(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    const int32_t* __restrict__ shortlist_ids,
    float* __restrict__ Y,
    int M,
    int shortlist_n,
    int vocab_full,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int idx = (int)blockIdx.x * 8 + wid;
    if (idx >= shortlist_n || M <= 0 || K <= 0 || vocab_full <= 0 || (K & 255) != 0) {
        return;
    }
    const int32_t w_row = __ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
            const int mc = min(8, M - m0);
            if (lane == 0) {
                for (int m = 0; m < mc; ++m) {
                    Y[(size_t)(m0 + m) * (size_t)shortlist_n + idx] = -INFINITY;
                }
            }
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 144u;
    const uint8_t* wr = W + (size_t)w_row * row_bytes;
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)shortlist_n;
        switch (mc) {
            case 1: nc_gemv_q4_k_q8_1_row_impl<1, false>(wr, xm, ym, idx, shortlist_n, K, 0.0f); break;
            case 2: nc_gemv_q4_k_q8_1_row_impl<2, false>(wr, xm, ym, idx, shortlist_n, K, 0.0f); break;
            case 3: nc_gemv_q4_k_q8_1_row_impl<3, false>(wr, xm, ym, idx, shortlist_n, K, 0.0f); break;
            case 4: nc_gemv_q4_k_q8_1_row_impl<4, false>(wr, xm, ym, idx, shortlist_n, K, 0.0f); break;
            case 5: nc_gemv_q4_k_q8_1_row_impl<5, false>(wr, xm, ym, idx, shortlist_n, K, 0.0f); break;
            case 6: nc_gemv_q4_k_q8_1_row_impl<6, false>(wr, xm, ym, idx, shortlist_n, K, 0.0f); break;
            case 7: nc_gemv_q4_k_q8_1_row_impl<7, false>(wr, xm, ym, idx, shortlist_n, K, 0.0f); break;
            default: nc_gemv_q4_k_q8_1_row_impl<8, false>(wr, xm, ym, idx, shortlist_n, K, 0.0f); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_lm_head_shortlist_bf16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    const int32_t* __restrict__ shortlist_ids,
    float* __restrict__ Y,
    int M,
    int shortlist_n,
    int vocab_full,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int idx = (int)blockIdx.x * 8 + wid;
    if (idx >= shortlist_n || M <= 0 || K <= 0 || vocab_full <= 0) {
        return;
    }
    const int32_t w_row = __ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
            const int mc = min(8, M - m0);
            if (lane == 0) {
                for (int m = 0; m < mc; ++m) {
                    Y[(size_t)(m0 + m) * (size_t)shortlist_n + idx] = -INFINITY;
                }
            }
        }
        return;
    }
    const uint16_t* wr = W + (size_t)w_row * (size_t)K;
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const float* xm = X + (size_t)m0 * (size_t)K;
        float* ym = Y + (size_t)m0 * (size_t)shortlist_n;
        switch (mc) {
            case 1: nc_gemv_bf16_row_impl<1>(wr, xm, ym, idx, shortlist_n, K); break;
            case 2: nc_gemv_bf16_row_impl<2>(wr, xm, ym, idx, shortlist_n, K); break;
            case 3: nc_gemv_bf16_row_impl<3>(wr, xm, ym, idx, shortlist_n, K); break;
            case 4: nc_gemv_bf16_row_impl<4>(wr, xm, ym, idx, shortlist_n, K); break;
            case 5: nc_gemv_bf16_row_impl<5>(wr, xm, ym, idx, shortlist_n, K); break;
            case 6: nc_gemv_bf16_row_impl<6>(wr, xm, ym, idx, shortlist_n, K); break;
            case 7: nc_gemv_bf16_row_impl<7>(wr, xm, ym, idx, shortlist_n, K); break;
            default: nc_gemv_bf16_row_impl<8>(wr, xm, ym, idx, shortlist_n, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_lm_head_shortlist_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    const int32_t* __restrict__ shortlist_ids,
    float* __restrict__ Y,
    int M,
    int shortlist_n,
    int vocab_full,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int idx = (int)blockIdx.x * 8 + wid;
    if (idx >= shortlist_n || M <= 0 || K <= 0 || vocab_full <= 0) {
        return;
    }
    const int32_t w_row = __ldg(shortlist_ids + idx);
    if (w_row < 0 || w_row >= vocab_full) {
        for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
            const int mc = min(8, M - m0);
            if (lane == 0) {
                for (int m = 0; m < mc; ++m) {
                    Y[(size_t)(m0 + m) * (size_t)shortlist_n + idx] = -INFINITY;
                }
            }
        }
        return;
    }
    const float* wr = W + (size_t)w_row * (size_t)K;
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const float* xm = X + (size_t)m0 * (size_t)K;
        float* ym = Y + (size_t)m0 * (size_t)shortlist_n;
        switch (mc) {
            case 1: nc_gemv_f32_row_impl<1>(wr, xm, ym, idx, shortlist_n, K); break;
            case 2: nc_gemv_f32_row_impl<2>(wr, xm, ym, idx, shortlist_n, K); break;
            case 3: nc_gemv_f32_row_impl<3>(wr, xm, ym, idx, shortlist_n, K); break;
            case 4: nc_gemv_f32_row_impl<4>(wr, xm, ym, idx, shortlist_n, K); break;
            case 5: nc_gemv_f32_row_impl<5>(wr, xm, ym, idx, shortlist_n, K); break;
            case 6: nc_gemv_f32_row_impl<6>(wr, xm, ym, idx, shortlist_n, K); break;
            case 7: nc_gemv_f32_row_impl<7>(wr, xm, ym, idx, shortlist_n, K); break;
            default: nc_gemv_f32_row_impl<8>(wr, xm, ym, idx, shortlist_n, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_relu2_build_mask_f32(
    const float* __restrict__ X,
    uint32_t* __restrict__ mid_mask,
    uint32_t* __restrict__ union_mask,
    float* __restrict__ sum_y_sub,
    int M,
    int K
) {
    if (M <= 0 || K <= 0 || (K & 31) != 0) {
        return;
    }
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 5;
    const int bg = (int)blockIdx.x * 8 + wid;
    if (bg >= nb) {
        return;
    }
    uint32_t um = 0u;
    const bool want_sum = (sum_y_sub != nullptr);
    const int k_col = (bg << 5) + lane;
    for (int t = 0; t < M; ++t) {
        const float v = __ldg(X + (size_t)t * (size_t)K + k_col);
        const uint32_t mask = __ballot_sync(0xffffffffu, v != 0.0f);
        if (lane == 0 && mid_mask != nullptr) {
            mid_mask[(size_t)t * (size_t)nb + bg] = mask;
        }
        um |= mask;
        if (want_sum) {
            const float s = nc_warp_reduce_sum(v);
            if (lane == 0) {
                sum_y_sub[(size_t)t * (size_t)nb + bg] = s;
            }
        }
    }
    if (lane == 0) {
        union_mask[bg] = um;
    }
}

__global__ void __launch_bounds__(32, 8) k_nc_gemv_col_q8_0_sparse_f32(
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ X,
    const uint32_t* __restrict__ union_mask,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int r = (int)blockIdx.x * 32 + (int)threadIdx.x;
    if (r >= N || M <= 0 || M > 4 || K <= 0 || (K & 31) != 0) {
        return;
    }
    switch (M) {
        case 1: nc_gemv_col_q8_0_sparse_impl<1>(W_col, X, union_mask, Y, r, N, K); break;
        case 2: nc_gemv_col_q8_0_sparse_impl<2>(W_col, X, union_mask, Y, r, N, K); break;
        case 3: nc_gemv_col_q8_0_sparse_impl<3>(W_col, X, union_mask, Y, r, N, K); break;
        default: nc_gemv_col_q8_0_sparse_impl<4>(W_col, X, union_mask, Y, r, N, K); break;
    }
}

__global__ void __launch_bounds__(32, 4) k_nc_gemv_col_q8_0_sparse_m8_f32(
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ X,
    const uint32_t* __restrict__ union_mask,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int r = (int)blockIdx.x * 32 + (int)threadIdx.x;
    if (r >= N || M <= 0 || M > 8 || K <= 0 || (K & 31) != 0) {
        return;
    }
    switch (M) {
        case 5: nc_gemv_col_q8_0_sparse_impl<5>(W_col, X, union_mask, Y, r, N, K); break;
        case 6: nc_gemv_col_q8_0_sparse_impl<6>(W_col, X, union_mask, Y, r, N, K); break;
        case 7: nc_gemv_col_q8_0_sparse_impl<7>(W_col, X, union_mask, Y, r, N, K); break;
        case 8: nc_gemv_col_q8_0_sparse_impl<8>(W_col, X, union_mask, Y, r, N, K); break;
        case 1: nc_gemv_col_q8_0_sparse_impl<1>(W_col, X, union_mask, Y, r, N, K); break;
        case 2: nc_gemv_col_q8_0_sparse_impl<2>(W_col, X, union_mask, Y, r, N, K); break;
        case 3: nc_gemv_col_q8_0_sparse_impl<3>(W_col, X, union_mask, Y, r, N, K); break;
        default: nc_gemv_col_q8_0_sparse_impl<4>(W_col, X, union_mask, Y, r, N, K); break;
    }
}

__global__ void __launch_bounds__(32, 8) k_nc_gemv_col_q4_k_sparse_f32(
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ X,
    const uint32_t* __restrict__ union_mask,
    const float* __restrict__ sum_y_sub,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    if (M <= 0 || M > 4 || N <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int local_rblk = tid >> 4;
    const int i = tid & 15;
    const int r_blk = (int)blockIdx.x * 2 + local_rblk;
    const int n_full_r32 = N >> 5;
    const int rem_r = N & 31;
    const int full_rows = n_full_r32 << 5;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);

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
            has_hi = (row_hi < N);
        }
    }
    if (!has_lo) {
        return;
    }

    switch (M) {
        case 1:
            nc_gemv_col_q4_k_sparse_impl<1>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        case 2:
            nc_gemv_col_q4_k_sparse_impl<2>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        case 3:
            nc_gemv_col_q4_k_sparse_impl<3>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        default:
            nc_gemv_col_q4_k_sparse_impl<4>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
    }
}

__global__ void __launch_bounds__(32, 4) k_nc_gemv_col_q4_k_sparse_m8_f32(
    const uint8_t* __restrict__ W_col,
    const float* __restrict__ X,
    const uint32_t* __restrict__ union_mask,
    const float* __restrict__ sum_y_sub,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int local_rblk = tid >> 4;
    const int i = tid & 15;
    const int r_blk = (int)blockIdx.x * 2 + local_rblk;
    const int n_full_r32 = N >> 5;
    const int rem_r = N & 31;
    const int full_rows = n_full_r32 << 5;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);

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
            has_hi = (row_hi < N);
        }
    }
    if (!has_lo) {
        return;
    }

    switch (M) {
        case 5:
            nc_gemv_col_q4_k_sparse_impl<5>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        case 6:
            nc_gemv_col_q4_k_sparse_impl<6>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        case 7:
            nc_gemv_col_q4_k_sparse_impl<7>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        case 8:
            nc_gemv_col_q4_k_sparse_impl<8>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        case 1:
            nc_gemv_col_q4_k_sparse_impl<1>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        case 2:
            nc_gemv_col_q4_k_sparse_impl<2>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        case 3:
            nc_gemv_col_q4_k_sparse_impl<3>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
        default:
            nc_gemv_col_q4_k_sparse_impl<4>(W_col, X, union_mask, sum_y_sub, Y, row_lo, row_hi, has_hi, byte_off, col_nb, N, K);
            break;
    }
}

__global__ void __launch_bounds__(64, 8) k_nc_gemv_col_bf16_sparse_f32(
    const uint16_t* __restrict__ W_col,
    const float* __restrict__ X,
    const uint32_t* __restrict__ union_mask,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int r = (int)blockIdx.x * 64 + (int)threadIdx.x;
    if (r >= N || M <= 0 || M > 4 || K <= 0 || (K & 31) != 0) {
        return;
    }
    switch (M) {
        case 1: nc_gemv_col_bf16_sparse_impl<1>(W_col, X, union_mask, Y, r, N, K); break;
        case 2: nc_gemv_col_bf16_sparse_impl<2>(W_col, X, union_mask, Y, r, N, K); break;
        case 3: nc_gemv_col_bf16_sparse_impl<3>(W_col, X, union_mask, Y, r, N, K); break;
        default: nc_gemv_col_bf16_sparse_impl<4>(W_col, X, union_mask, Y, r, N, K); break;
    }
}

__global__ void __launch_bounds__(64, 4) k_nc_gemv_col_bf16_sparse_m8_f32(
    const uint16_t* __restrict__ W_col,
    const float* __restrict__ X,
    const uint32_t* __restrict__ union_mask,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int r = (int)blockIdx.x * 64 + (int)threadIdx.x;
    if (r >= N || M <= 0 || M > 8 || K <= 0 || (K & 31) != 0) {
        return;
    }
    switch (M) {
        case 5: nc_gemv_col_bf16_sparse_impl<5>(W_col, X, union_mask, Y, r, N, K); break;
        case 6: nc_gemv_col_bf16_sparse_impl<6>(W_col, X, union_mask, Y, r, N, K); break;
        case 7: nc_gemv_col_bf16_sparse_impl<7>(W_col, X, union_mask, Y, r, N, K); break;
        case 8: nc_gemv_col_bf16_sparse_impl<8>(W_col, X, union_mask, Y, r, N, K); break;
        case 1: nc_gemv_col_bf16_sparse_impl<1>(W_col, X, union_mask, Y, r, N, K); break;
        case 2: nc_gemv_col_bf16_sparse_impl<2>(W_col, X, union_mask, Y, r, N, K); break;
        case 3: nc_gemv_col_bf16_sparse_impl<3>(W_col, X, union_mask, Y, r, N, K); break;
        default: nc_gemv_col_bf16_sparse_impl<4>(W_col, X, union_mask, Y, r, N, K); break;
    }
}

__global__ void __launch_bounds__(128, 4) k_nc_dequant_q8_0_col_f16(
    const uint8_t* __restrict__ W_col,
    __half* __restrict__ dst_f16,
    int row_start,
    int tn,
    int total_n,
    int K
) {
    __shared__ int8_t s_q[32][33];
    __shared__ float s_scale[32];

    const int nb_cols = K >> 5;
    const int bg = (int)blockIdx.y;
    const int r_tile = (int)blockIdx.x;
    const int r_loc_base = r_tile * 32;
    if (tn <= 0 || total_n <= 0 || nb_cols <= 0 || (K & 31) != 0 || bg >= nb_cols || r_loc_base >= tn) {
        return;
    }
    const int r_abs_base = row_start + r_loc_base;
    const size_t group_bytes = (size_t)total_n * 34u;
    const uint8_t* g = W_col + (size_t)bg * group_bytes;
    const uint8_t* scales = g;
    const int8_t* cols_data = reinterpret_cast<const int8_t*>(g + (size_t)total_n * 2u);

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int r_off = tid & 31;

    if (tid < 32) {
        const int rl = r_loc_base + tid;
        s_scale[tid] = (rl < tn && r_abs_base + tid < total_n)
            ? nc_load_f16_as_f32_ldg(scales + (size_t)(r_abs_base + tid) * 2u)
            : 0.0f;
    }
    if (r_loc_base + r_off < tn && r_abs_base + r_off < total_n) {
        const size_t r_abs = (size_t)(r_abs_base + r_off);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c = wid + u * 4;
            s_q[r_off][c] = __ldg(cols_data + (size_t)c * (size_t)total_n + r_abs);
        }
    }
    __syncthreads();

    const int r_loc = tid >> 2;
    const int seg = tid & 3;
    if (r_loc_base + r_loc >= tn || r_abs_base + r_loc >= total_n) {
        return;
    }
    const float dw = s_scale[r_loc];
    const int8_t* qr = &s_q[r_loc][seg * 8];
    __align__(8) __half2 p0[2];
    p0[0] = __floats2half2_rn(
        nc_clamp_f16_range(dw * (float)qr[0]),
        nc_clamp_f16_range(dw * (float)qr[1])
    );
    p0[1] = __floats2half2_rn(
        nc_clamp_f16_range(dw * (float)qr[2]),
        nc_clamp_f16_range(dw * (float)qr[3])
    );
    __align__(8) __half2 p1[2];
    p1[0] = __floats2half2_rn(
        nc_clamp_f16_range(dw * (float)qr[4]),
        nc_clamp_f16_range(dw * (float)qr[5])
    );
    p1[1] = __floats2half2_rn(
        nc_clamp_f16_range(dw * (float)qr[6]),
        nc_clamp_f16_range(dw * (float)qr[7])
    );
    __half* out = dst_f16 + (size_t)(r_loc_base + r_loc) * (size_t)K + (size_t)bg * 32u + (size_t)seg * 8u;
    *reinterpret_cast<uint2*>(out) = *reinterpret_cast<const uint2*>(p0);
    *reinterpret_cast<uint2*>(out + 4) = *reinterpret_cast<const uint2*>(p1);
}

__global__ void __launch_bounds__(128, 4) k_nc_dequant_q4_k_col_f16(
    const uint8_t* __restrict__ W_col,
    __half* __restrict__ dst_f16,
    int row_start,
    int tn,
    int total_n,
    int K
) {
    __shared__ uint8_t s_q[32][33];
    __shared__ float s_dl[32];
    __shared__ float s_ml[32];

    const int nb32 = K >> 5;
    const int bg = (int)blockIdx.y;
    const int r_tile = (int)blockIdx.x;
    const int r_loc_base = r_tile * 32;
    if (tn <= 0 || total_n <= 0 || nb32 <= 0 || (K & 255) != 0 || bg >= nb32 || r_loc_base >= tn) {
        return;
    }
    const int sb = bg >> 3;
    const int j = bg & 7;
    const int r_abs_base = row_start + r_loc_base;
    const int n_full_r32 = total_n >> 5;
    const int rem_r = total_n & 31;
    const int full_rows = n_full_r32 << 5;
    const size_t col_nb = (size_t)n_full_r32 * 16u + (size_t)((rem_r + 1) >> 1);
    const size_t hdr_bytes = (size_t)total_n * 16u;
    const size_t sb_bytes = hdr_bytes + 256u * col_nb;
    const uint8_t* g = W_col + (size_t)sb * sb_bytes;
    const uint32_t* p_ddmin = reinterpret_cast<const uint32_t*>(g);
    const uint32_t* p_sc0 = p_ddmin + (size_t)total_n;
    const uint32_t* p_sc1 = p_sc0 + (size_t)total_n;
    const uint32_t* p_sc2 = p_sc1 + (size_t)total_n;
    const uint8_t* cols_data = g + hdr_bytes;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int r_off = tid & 31;

    if (tid < 32) {
        const int rl = r_loc_base + tid;
        const int r_abs = r_abs_base + tid;
        if (rl < tn && r_abs < total_n) {
            const uint32_t dd = __ldg(p_ddmin + r_abs);
            const float d = __half2float(__ushort_as_half((uint16_t)(dd & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(dd >> 16)));
            const uint32_t sc0 = __ldg(p_sc0 + r_abs);
            const uint32_t sc1 = __ldg(p_sc1 + r_abs);
            const uint32_t sc2 = __ldg(p_sc2 + r_abs);
            uint8_t sc_j, mn_j;
            nc_q4k_scale_min_u32(j, sc0, sc1, sc2, sc_j, mn_j);
            s_dl[tid] = d * (float)sc_j;
            s_ml[tid] = dmin * (float)mn_j;
        } else {
            s_dl[tid] = 0.0f;
            s_ml[tid] = 0.0f;
        }
    }
    if (r_loc_base + r_off < tn && r_abs_base + r_off < total_n) {
        const int r_abs = r_abs_base + r_off;
        size_t byte_off;
        bool is_hi;
        if (r_abs < full_rows) {
            const int r_blk = r_abs >> 5;
            const int r_in = r_abs & 31;
            byte_off = (size_t)r_blk * 16u + (size_t)(r_in & 15);
            is_hi = (r_in >= 16);
        } else {
            const int rem_i = r_abs - full_rows;
            byte_off = (size_t)n_full_r32 * 16u + (size_t)(rem_i >> 1);
            is_hi = ((rem_i & 1) != 0);
        }
        const int c_sub_base = j << 5;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c_loc = wid + u * 4;
            const uint8_t packed = __ldg(cols_data + (size_t)(c_sub_base + c_loc) * col_nb + byte_off);
            s_q[r_off][c_loc] = is_hi ? (uint8_t)(packed >> 4) : (uint8_t)(packed & 0x0fu);
        }
    }
    __syncthreads();

    const int r_loc = tid >> 2;
    const int seg = tid & 3;
    if (r_loc_base + r_loc >= tn || r_abs_base + r_loc >= total_n) {
        return;
    }
    const float dl = s_dl[r_loc];
    const float ml = s_ml[r_loc];
    const uint8_t* qr = &s_q[r_loc][seg * 8];
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(
        nc_clamp_f16_range(fmaf(dl, (float)qr[0], -ml)),
        nc_clamp_f16_range(fmaf(dl, (float)qr[1], -ml))
    );
    p[1] = __floats2half2_rn(
        nc_clamp_f16_range(fmaf(dl, (float)qr[2], -ml)),
        nc_clamp_f16_range(fmaf(dl, (float)qr[3], -ml))
    );
    p[2] = __floats2half2_rn(
        nc_clamp_f16_range(fmaf(dl, (float)qr[4], -ml)),
        nc_clamp_f16_range(fmaf(dl, (float)qr[5], -ml))
    );
    p[3] = __floats2half2_rn(
        nc_clamp_f16_range(fmaf(dl, (float)qr[6], -ml)),
        nc_clamp_f16_range(fmaf(dl, (float)qr[7], -ml))
    );
    __half* out = dst_f16 + (size_t)(r_loc_base + r_loc) * (size_t)K + (size_t)bg * 32u + (size_t)seg * 8u;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void __launch_bounds__(256, 4) k_nc_dequant_bf16_col_f16(
    const uint16_t* __restrict__ W_col,
    __half* __restrict__ dst_f16_kn,
    int row_start,
    int tn,
    int total_n,
    int K
) {
    const int r_loc = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (r_loc >= tn || row_start + r_loc >= total_n || K <= 0) {
        return;
    }
    const int r_abs = row_start + r_loc;
    for (int k = (int)blockIdx.y; k < K; k += (int)gridDim.y) {
        const float v = nc_clamp_f16_range(nc_bf16_to_f32(__ldg(W_col + (size_t)k * (size_t)total_n + r_abs)));
        dst_f16_kn[(size_t)k * (size_t)tn + r_loc] = __float2half_rn(v);
    }
}

}
