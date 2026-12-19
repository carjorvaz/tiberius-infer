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
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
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
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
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
    const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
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

}
