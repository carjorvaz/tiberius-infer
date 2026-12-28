
struct __align__(16) Dflash2StepParams {
    int tok_ids[8];
    int start_pos;
    int c_lo;
    int c_len;
    int anchor_tok;
    int pad[4];
};

__device__ __forceinline__ bool dflash2_better(float va, int ta, float vb, int tb) {
    return (va > vb) || (va == vb && ta < tb);
}

__device__ __forceinline__ float dflash2_read_cb_elem(
    const uint8_t* __restrict__ cb, int row, int col, int rank, int cb_dtype
) {
    if (cb_dtype == 3) {
        const int nb = rank >> 5;
        const int b = col >> 5;
        const int sub = col & 31;
        const uint8_t* blk = cb + ((size_t)row * (size_t)nb + (size_t)b) * 18;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t qb = __ldg(blk + 2 + (sub & 15));
        const int nib = (sub < 16) ? (int)(qb & 0x0fu) : (int)(qb >> 4);
        return d * (float)(nib - 8);
    }
    if (cb_dtype == 2) {
        const int nb = rank >> 5;
        const int b = col >> 5;
        const int sub = col & 31;
        const uint8_t* blk = cb + ((size_t)row * (size_t)nb + (size_t)b) * 34;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const int8_t q = (int8_t)__ldg(blk + 2 + sub);
        return d * (float)q;
    }
    if (cb_dtype == 1) {
        const uint16_t u = __ldg(reinterpret_cast<const uint16_t*>(cb) + (size_t)row * rank + col);
        return __uint_as_float((uint32_t)u << 16);
    }
    return __ldg(reinterpret_cast<const float*>(cb) + (size_t)row * rank + col);
}

template<int MT>
__device__ __forceinline__ void dflash2_gemv_q4_0_soa_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int n_u = ti_u32_uniform(n);
    const int N_u = ti_u32_uniform(N);
    const int nb = ti_u32_uniform(K >> 5);
    const size_t total_blks = (size_t)N_u * (size_t)nb;
    const uint4* qs_all = reinterpret_cast<const uint4*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 16);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        const size_t bi = (size_t)n_u * (size_t)nb + (size_t)b;
        const uint4 q4 = __ldg(qs_all + bi);
        const float dw = __half2float(__ldg(d_all + bi));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
            const float2 ds = __ldg(&yb->ds);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            int dp = __dp4a((int)(q4.x & 0x0f0f0f0fu), x0.x, 0);
            dp = __dp4a((int)(q4.y & 0x0f0f0f0fu), x0.y, dp);
            dp = __dp4a((int)(q4.z & 0x0f0f0f0fu), x1.x, dp);
            dp = __dp4a((int)(q4.w & 0x0f0f0f0fu), x1.y, dp);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            dp = __dp4a((int)((q4.x >> 4) & 0x0f0f0f0fu), x2.x, dp);
            dp = __dp4a((int)((q4.y >> 4) & 0x0f0f0f0fu), x2.y, dp);
            dp = __dp4a((int)((q4.z >> 4) & 0x0f0f0f0fu), x3.x, dp);
            dp = __dp4a((int)((q4.w >> 4) & 0x0f0f0f0fu), x3.y, dp);
            acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -8.0f * ds.y), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N_u + n_u] = v;
    }
}

template<int MT>
__device__ __forceinline__ void dflash2_fc_part_q4_0_soa_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int lane = threadIdx.x & 31;
    const int nb_tot = K_total >> 5;
    const int b0 = k0 >> 5;
    const int nb_sub = k_len >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb_tot;
    const uint4* qs_all = reinterpret_cast<const uint4*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 16);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb_sub; b += 32) {
        const size_t bi = (size_t)n * (size_t)nb_tot + (size_t)(b0 + b);
        const uint4 q4 = __ldg(qs_all + bi);
        const float dw = __half2float(__ldg(d_all + bi));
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
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb_sub + (size_t)b;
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
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (add_flag) Y[(size_t)m * N + n] += v;
            else Y[(size_t)m * N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void dflash2_fc_part_q8_0_soa_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int lane = threadIdx.x & 31;
    const int nb_tot = K_total >> 5;
    const int b0 = k0 >> 5;
    const int nb_sub = k_len >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb_tot;
    const int8_t* qs_all = reinterpret_cast<const int8_t*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 32);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int grp = lane >> 3;
    const int sub = lane & 7;
    for (int b = grp; b < nb_sub; b += 4) {
        const size_t bi = (size_t)n * (size_t)nb_tot + (size_t)(b0 + b);
        const float dw = __half2float(__ldg(d_all + bi));
        const int w4 = __ldg(reinterpret_cast<const int*>(qs_all + bi * 32) + sub);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb_sub + (size_t)b;
            const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)__dp4a(w4, q4, 0), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (add_flag) Y[(size_t)m * N + n] += v;
            else Y[(size_t)m * N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void dflash2_fc_part_f32_impl(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int lane = threadIdx.x & 31;
    const float* wr = W + (size_t)n * (size_t)K_total + (size_t)k0;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int k = lane; k < k_len; k += 32) {
        const float wv = __ldg(wr + k);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc[m] = fmaf(wv, __ldg(X + (size_t)m * k_len + k), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (add_flag) Y[(size_t)m * N + n] += v;
            else Y[(size_t)m * N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void dflash2_head_subset_q8_0_soa_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int w_row, int out_idx, int n_sub, int vocab_full, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)vocab_full * (size_t)nb;
    const int8_t* qs_all = reinterpret_cast<const int8_t*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 32);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int grp = lane >> 3;
    const int sub = lane & 7;
    for (int b = grp; b < nb; b += 4) {
        const size_t bi = (size_t)w_row * (size_t)nb + (size_t)b;
        const float dw = __half2float(__ldg(d_all + bi));
        const int w4 = __ldg(reinterpret_cast<const int*>(qs_all + bi * 32) + sub);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
            const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)__dp4a(w4, q4, 0), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * n_sub + out_idx] = v;
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 4) k_dflash2_gemv_q4_0_soa_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(dflash2_gemv_q4_0_soa_impl, W, X_q8, Y, n, N, K);
}

__global__ void __launch_bounds__(256, 4) k_dflash2_fc_part_q4_0_soa(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int cur_m = min(8, M - m0);
    const int nb_sub = k_len >> 5;
    const uint8_t* x_sub = X_q8 + (size_t)m0 * (size_t)nb_sub * sizeof(block_q8_1_qw);
    float* y_sub = Y + (size_t)m0 * (size_t)N;
    switch (cur_m) {
        case 1: dflash2_fc_part_q4_0_soa_impl<1>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 2: dflash2_fc_part_q4_0_soa_impl<2>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 3: dflash2_fc_part_q4_0_soa_impl<3>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 4: dflash2_fc_part_q4_0_soa_impl<4>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 5: dflash2_fc_part_q4_0_soa_impl<5>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 6: dflash2_fc_part_q4_0_soa_impl<6>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 7: dflash2_fc_part_q4_0_soa_impl<7>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 8: dflash2_fc_part_q4_0_soa_impl<8>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_fc_part_q8_0_soa(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int cur_m = min(8, M - m0);
    const int nb_sub = k_len >> 5;
    const uint8_t* x_sub = X_q8 + (size_t)m0 * (size_t)nb_sub * sizeof(block_q8_1_qw);
    float* y_sub = Y + (size_t)m0 * (size_t)N;
    switch (cur_m) {
        case 1: dflash2_fc_part_q8_0_soa_impl<1>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 2: dflash2_fc_part_q8_0_soa_impl<2>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 3: dflash2_fc_part_q8_0_soa_impl<3>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 4: dflash2_fc_part_q8_0_soa_impl<4>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 5: dflash2_fc_part_q8_0_soa_impl<5>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 6: dflash2_fc_part_q8_0_soa_impl<6>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 7: dflash2_fc_part_q8_0_soa_impl<7>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 8: dflash2_fc_part_q8_0_soa_impl<8>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_fc_part_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int cur_m = min(8, M - m0);
    const float* x_sub = X + (size_t)m0 * (size_t)k_len;
    float* y_sub = Y + (size_t)m0 * (size_t)N;
    switch (cur_m) {
        case 1: dflash2_fc_part_f32_impl<1>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 2: dflash2_fc_part_f32_impl<2>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 3: dflash2_fc_part_f32_impl<3>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 4: dflash2_fc_part_f32_impl<4>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 5: dflash2_fc_part_f32_impl<5>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 6: dflash2_fc_part_f32_impl<6>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 7: dflash2_fc_part_f32_impl<7>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 8: dflash2_fc_part_f32_impl<8>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_rmsnorm_q8_1(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y_f32,
    uint8_t* __restrict__ Y_q8,
    int M, int dim, float eps
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = X + (size_t)row * dim;
    float* yr = Y_f32 + (size_t)row * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = __ldg(xr + i);
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_w[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) s_w[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_w[0];

    const int nb = dim >> 5;
    block_q8_1_qw* qb_base = (Y_q8 != nullptr) ? (reinterpret_cast<block_q8_1_qw*>(Y_q8) + (size_t)row * nb) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int col = b * 32 + lane;
        const float v = __ldg(xr + col) * inv * __ldg(W + col);
        yr[col] = v;
        if (qb_base != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sq = warp_reduce_sum((float)q);
            block_q8_1_qw* out = qb_base + b;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sq);
        }
    }
}

__global__ void __launch_bounds__(32, 16) k_dflash2_conv_prep_q8_1(
    const float* __restrict__ X,
    const float* __restrict__ dyn_all,
    const float* __restrict__ base_k,
    float* __restrict__ Y_f32,
    uint8_t* __restrict__ Y_q8,
    int B, int hidden, int ks, int gs
) {
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int nb = hidden >> 5;
    if (blk >= nb || t >= B) return;
    const int lane = threadIdx.x;
    const int col = blk * 32 + lane;
    const int groups = hidden / gs;
    const int g = col / gs;
    const float* dyn_t = dyn_all + (size_t)t * (size_t)(2 * ks * groups);
    float acc = 0.0f;
    for (int o = 0; o < ks; ++o) {
        if (o <= t) {
            const float w = __ldg(base_k + (size_t)o * hidden + col) + __ldg(dyn_t + o * groups + g);
            acc = fmaf(w, __ldg(X + (size_t)(t - o) * hidden + col), acc);
        }
    }
    if (Y_f32 != nullptr) Y_f32[(size_t)t * hidden + col] = acc;
    if (Y_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(acc));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(acc * id)));
        const float sq = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(Y_q8) + (size_t)t * nb + blk;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sq);
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_conv_finish_add(
    const float* __restrict__ X,
    const float* __restrict__ dyn_all,
    const float* __restrict__ base_k,
    float* __restrict__ H_inout,
    int B, int hidden, int ks, int gs
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (col >= hidden || t >= B) return;
    const int groups = hidden / gs;
    const int g = col / gs;
    const float* dyn_t = dyn_all + (size_t)t * (size_t)(2 * ks * groups) + (size_t)(ks * groups);
    const float* base1 = base_k + (size_t)ks * hidden;
    float acc = 0.0f;
    for (int o = 0; o < ks; ++o) {
        if (o <= t) {
            const float w = __ldg(base1 + (size_t)o * hidden + col) + __ldg(dyn_t + o * groups + g);
            acc = fmaf(w, __ldg(X + (size_t)(t - o) * hidden + col), acc);
        }
    }
    H_inout[(size_t)t * hidden + col] += acc;
}

__global__ void __launch_bounds__(128, 8) k_dflash2_ctx_kv_write_f16(
    const float* __restrict__ K_raw,
    const float* __restrict__ V_raw,
    const float* __restrict__ k_norm,
    const int* __restrict__ positions,
    int pos0,
    __half* __restrict__ ring_k_l,
    __half* __restrict__ ring_v_l,
    int M, int nkv, int hd, int ring_slots, float eps, float rope_theta
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= nkv || t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = hd >> 1;
    const int pos = (positions != nullptr) ? __ldg(positions + t) : (pos0 + t);
    const int slot = pos % ring_slots;
    const size_t src_off = ((size_t)t * nkv + (size_t)h) * (size_t)hd;
    const size_t dst_off = ((size_t)slot * nkv + (size_t)h) * (size_t)hd;

    __shared__ float s_x[128];
    __shared__ float s_w[4];
    float kv = (tid < hd) ? __ldg(K_raw + src_off + tid) : 0.0f;
    float ss = warp_reduce_sum(kv * kv);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 4) ? s_w[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) s_w[0] = rsqrtf(sum / (float)hd + eps);
    }
    __syncthreads();
    if (tid < hd) {
        s_x[tid] = kv * s_w[0] * __ldg(k_norm + tid);
        ring_v_l[dst_off + tid] = __float2half_rn(__ldg(V_raw + src_off + tid));
    }
    __syncthreads();
    if (tid < half) {
        float c, s;
        qwen4_rope_cs(pos, tid, hd, rope_theta, c, s);
        const float x0 = s_x[tid];
        const float x1 = s_x[tid + half];
        ring_k_l[dst_off + tid] = __float2half_rn(x0 * c - x1 * s);
        ring_k_l[dst_off + tid + half] = __float2half_rn(x1 * c + x0 * s);
    }
}

__global__ void __launch_bounds__(128, 8) k_dflash2_ctx_kv_write_f16_batch(
    const float* __restrict__ K_raw,
    const float* __restrict__ V_raw,
    const float* __restrict__ k_norm,
    const int* __restrict__ positions,
    const int* __restrict__ rslots,
    const uint64_t* __restrict__ ring_k_ptrs,
    const uint64_t* __restrict__ ring_v_ptrs,
    int M, int nkv, int hd, int ring_slots, float eps, float rope_theta
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= nkv || t >= M) return;
    const int rslot = __ldg(rslots + t);
    if (rslot < 0) return;
    __half* ring_k_l = reinterpret_cast<__half*>(__ldg(ring_k_ptrs + rslot));
    __half* ring_v_l = reinterpret_cast<__half*>(__ldg(ring_v_ptrs + rslot));
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = hd >> 1;
    const int pos = __ldg(positions + t);
    const int slot = pos % ring_slots;
    const size_t src_off = ((size_t)t * nkv + (size_t)h) * (size_t)hd;
    const size_t dst_off = ((size_t)slot * nkv + (size_t)h) * (size_t)hd;

    __shared__ float s_x[128];
    __shared__ float s_w[4];
    float kv = (tid < hd) ? __ldg(K_raw + src_off + tid) : 0.0f;
    float ss = warp_reduce_sum(kv * kv);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 4) ? s_w[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) s_w[0] = rsqrtf(sum / (float)hd + eps);
    }
    __syncthreads();
    if (tid < hd) {
        s_x[tid] = kv * s_w[0] * __ldg(k_norm + tid);
        ring_v_l[dst_off + tid] = __float2half_rn(__ldg(V_raw + src_off + tid));
    }
    __syncthreads();
    if (tid < half) {
        float c, s;
        qwen4_rope_cs(pos, tid, hd, rope_theta, c, s);
        const float x0 = s_x[tid];
        const float x1 = s_x[tid + half];
        ring_k_l[dst_off + tid] = __float2half_rn(x0 * c - x1 * s);
        ring_k_l[dst_off + tid + half] = __float2half_rn(x1 * c + x0 * s);
    }
}

__global__ void __launch_bounds__(128, 8) k_dflash2_qk_norm_rope(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const Dflash2StepParams* __restrict__ params,
    int B, int nh, int nkv, int hd, float eps, float rope_theta
) {
    const int hi = blockIdx.x;
    const int t = blockIdx.y;
    if (hi >= nh + nkv || t >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = hd >> 1;
    const bool is_q = (hi < nh);
    float* vec = is_q
        ? (Q + ((size_t)t * nh + (size_t)hi) * (size_t)hd)
        : (K + ((size_t)t * nkv + (size_t)(hi - nh)) * (size_t)hd);
    const float* nw = is_q ? q_norm : k_norm;
    const int pos = __ldg(&params->start_pos) + t;

    __shared__ float s_x[128];
    __shared__ float s_w[4];
    float v = (tid < hd) ? vec[tid] : 0.0f;
    float ss = warp_reduce_sum(v * v);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 4) ? s_w[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) s_w[0] = rsqrtf(sum / (float)hd + eps);
    }
    __syncthreads();
    if (tid < hd) s_x[tid] = v * s_w[0] * __ldg(nw + tid);
    __syncthreads();
    if (tid < half) {
        float c, s;
        qwen4_rope_cs(pos, tid, hd, rope_theta, c, s);
        const float x0 = s_x[tid];
        const float x1 = s_x[tid + half];
        vec[tid] = x0 * c - x1 * s;
        vec[tid + half] = x1 * c + x0 * s;
    }
}

__global__ void __launch_bounds__(128, 4) k_dflash2_sw_gqa_attn(
    const float* __restrict__ Q,
    const float* __restrict__ K_blk,
    const float* __restrict__ V_blk,
    const __half* __restrict__ ring_k_l,
    const __half* __restrict__ ring_v_l,
    const Dflash2StepParams* __restrict__ params,
    float* __restrict__ out,
    int B, int nh, int nkv, int hd, int ring_slots, int window
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= nh || t >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rep = nh / nkv;
    const int kvh = h / rep;
    const int start_pos = __ldg(&params->start_pos);
    const int c_lo = __ldg(&params->c_lo);
    const int c_len = __ldg(&params->c_len);
    const int qp_t = start_pos + t;
    const int total_k = c_len + B;
    const float scale = rsqrtf((float)hd);

    const float* q_ptr = Q + ((size_t)t * nh + (size_t)h) * (size_t)hd;
    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;
    const float q0 = (d0 < hd) ? __ldg(q_ptr + d0) : 0.0f;
    const float q1 = (d1 < hd) ? __ldg(q_ptr + d1) : 0.0f;
    const float q2 = (d2 < hd) ? __ldg(q_ptr + d2) : 0.0f;
    const float q3 = (d3 < hd) ? __ldg(q_ptr + d3) : 0.0f;

    float m_w = __int_as_float(0xff800000u);
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int causal = __ldg(&params->pad[1]);
    for (int ki = warp; ki < total_k; ki += 4) {
        const int kp = (ki < c_len) ? (c_lo + ki) : (start_pos + (ki - c_len));
        if (causal != 0 && kp > qp_t) continue;
        const int diff = (qp_t >= kp) ? (qp_t - kp) : (kp - qp_t);
        if (diff >= window) continue;

        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (ki < c_len) {
            const int slot = kp % ring_slots;
            const size_t kv_off = ((size_t)slot * nkv + (size_t)kvh) * (size_t)hd;
            const __half* kr = ring_k_l + kv_off;
            const __half* vr = ring_v_l + kv_off;
            if (d0 < hd) { k0 = __half2float(__ldg(kr + d0)); v0 = __half2float(__ldg(vr + d0)); }
            if (d1 < hd) { k1 = __half2float(__ldg(kr + d1)); v1 = __half2float(__ldg(vr + d1)); }
            if (d2 < hd) { k2 = __half2float(__ldg(kr + d2)); v2 = __half2float(__ldg(vr + d2)); }
            if (d3 < hd) { k3 = __half2float(__ldg(kr + d3)); v3 = __half2float(__ldg(vr + d3)); }
        } else {
            const int bt = ki - c_len;
            const size_t kv_off = ((size_t)bt * nkv + (size_t)kvh) * (size_t)hd;
            const float* kb = K_blk + kv_off;
            const float* vb = V_blk + kv_off;
            if (d0 < hd) { k0 = __ldg(kb + d0); v0 = __ldg(vb + d0); }
            if (d1 < hd) { k1 = __ldg(kb + d1); v1 = __ldg(vb + d1); }
            if (d2 < hd) { k2 = __ldg(kb + d2); v2 = __ldg(vb + d2); }
            if (d3 < hd) { k3 = __ldg(kb + d3); v3 = __ldg(vb + d3); }
        }

        const float dot = __shfl_sync(0xffffffffu, warp_reduce_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))), 0) * scale;
        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_w = fmaf(l_w, alpha, p);
        o0 = fmaf(o0, alpha, p * v0);
        o1 = fmaf(o1, alpha, p * v1);
        o2 = fmaf(o2, alpha, p * v2);
        o3 = fmaf(o3, alpha, p * v3);
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    if (d0 < hd) s_o[warp][d0] = o0;
    if (d1 < hd) s_o[warp][d1] = o1;
    if (d2 < hd) s_o[warp][d2] = o2;
    if (d3 < hd) s_o[warp][d3] = o3;
    __syncthreads();

    if (tid < hd) {
        float m_all = __int_as_float(0xff800000u);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                const float c = expf(s_m[w] - m_all);
                l_all = fmaf(s_l[w], c, l_all);
                acc = fmaf(s_o[w][tid], c, acc);
            }
        }
        const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        out[((size_t)t * nh + (size_t)h) * (size_t)hd + tid] = acc * inv;
    }
}

__global__ void __launch_bounds__(128, 4) k_dflash2_sw_gqa_attn_indexed(
    const float* __restrict__ Q,
    const float* __restrict__ K_blk,
    const float* __restrict__ V_blk,
    const uint64_t* __restrict__ ring_k_ptrs,
    const uint64_t* __restrict__ ring_v_ptrs,
    const Dflash2StepParams* __restrict__ params,
    float* __restrict__ out,
    int B, int nh, int nkv, int hd, int ring_slots, int window
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= nh || t >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rep = nh / nkv;
    const int kvh = h / rep;
    const int rslot = __ldg(&params->pad[0]);
    const __half* ring_k_l = reinterpret_cast<const __half*>(__ldg(ring_k_ptrs + rslot));
    const __half* ring_v_l = reinterpret_cast<const __half*>(__ldg(ring_v_ptrs + rslot));
    const int start_pos = __ldg(&params->start_pos);
    const int c_lo = __ldg(&params->c_lo);
    const int c_len = __ldg(&params->c_len);
    const int qp_t = start_pos + t;
    const int total_k = c_len + B;
    const float scale = rsqrtf((float)hd);

    const float* q_ptr = Q + ((size_t)t * nh + (size_t)h) * (size_t)hd;
    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;
    const float q0 = (d0 < hd) ? __ldg(q_ptr + d0) : 0.0f;
    const float q1 = (d1 < hd) ? __ldg(q_ptr + d1) : 0.0f;
    const float q2 = (d2 < hd) ? __ldg(q_ptr + d2) : 0.0f;
    const float q3 = (d3 < hd) ? __ldg(q_ptr + d3) : 0.0f;

    float m_w = __int_as_float(0xff800000u);
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int causal = __ldg(&params->pad[1]);
    for (int ki = warp; ki < total_k; ki += 4) {
        const int kp = (ki < c_len) ? (c_lo + ki) : (start_pos + (ki - c_len));
        if (causal != 0 && kp > qp_t) continue;
        const int diff = (qp_t >= kp) ? (qp_t - kp) : (kp - qp_t);
        if (diff >= window) continue;

        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (ki < c_len) {
            const int slot = kp % ring_slots;
            const size_t kv_off = ((size_t)slot * nkv + (size_t)kvh) * (size_t)hd;
            const __half* kr = ring_k_l + kv_off;
            const __half* vr = ring_v_l + kv_off;
            if (d0 < hd) { k0 = __half2float(__ldg(kr + d0)); v0 = __half2float(__ldg(vr + d0)); }
            if (d1 < hd) { k1 = __half2float(__ldg(kr + d1)); v1 = __half2float(__ldg(vr + d1)); }
            if (d2 < hd) { k2 = __half2float(__ldg(kr + d2)); v2 = __half2float(__ldg(vr + d2)); }
            if (d3 < hd) { k3 = __half2float(__ldg(kr + d3)); v3 = __half2float(__ldg(vr + d3)); }
        } else {
            const int bt = ki - c_len;
            const size_t kv_off = ((size_t)bt * nkv + (size_t)kvh) * (size_t)hd;
            const float* kb = K_blk + kv_off;
            const float* vb = V_blk + kv_off;
            if (d0 < hd) { k0 = __ldg(kb + d0); v0 = __ldg(vb + d0); }
            if (d1 < hd) { k1 = __ldg(kb + d1); v1 = __ldg(vb + d1); }
            if (d2 < hd) { k2 = __ldg(kb + d2); v2 = __ldg(vb + d2); }
            if (d3 < hd) { k3 = __ldg(kb + d3); v3 = __ldg(vb + d3); }
        }

        const float dot = __shfl_sync(0xffffffffu, warp_reduce_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))), 0) * scale;
        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_w = fmaf(l_w, alpha, p);
        o0 = fmaf(o0, alpha, p * v0);
        o1 = fmaf(o1, alpha, p * v1);
        o2 = fmaf(o2, alpha, p * v2);
        o3 = fmaf(o3, alpha, p * v3);
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    if (d0 < hd) s_o[warp][d0] = o0;
    if (d1 < hd) s_o[warp][d1] = o1;
    if (d2 < hd) s_o[warp][d2] = o2;
    if (d3 < hd) s_o[warp][d3] = o3;
    __syncthreads();

    if (tid < hd) {
        float m_all = __int_as_float(0xff800000u);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                const float c = expf(s_m[w] - m_all);
                l_all = fmaf(s_l[w], c, l_all);
                acc = fmaf(s_o[w][tid], c, acc);
            }
        }
        const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        out[((size_t)t * nh + (size_t)h) * (size_t)hd + tid] = acc * inv;
    }
}

__global__ void __launch_bounds__(128, 8) k_dflash2_pack_log_q8_0(
    const float* __restrict__ H_f32,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_d,
    int M, int hidden
) {
    const int nb = hidden >> 5;
    const int gblk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (gblk >= M * nb) return;
    const int lane = threadIdx.x & 31;
    const float v = __ldg(H_f32 + (size_t)gblk * 32 + lane);
    const float amax = warp_reduce_max(fabsf(v));
    const float dq = amax / 127.0f;
    const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    out_q[(size_t)gblk * 32 + lane] = (int8_t)q;
    if (lane == 0) out_d[gblk] = dq;
}

__global__ void __launch_bounds__(128, 8) k_dflash2_unpack_log_q8_0(
    const int8_t* __restrict__ in_q,
    const float* __restrict__ in_d,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int M, int hidden
) {
    const int nb = hidden >> 5;
    const int gblk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (gblk >= M * nb) return;
    const int lane = threadIdx.x & 31;
    const int8_t q = __ldg(in_q + (size_t)gblk * 32 + lane);
    const float dq = __ldg(in_d + gblk);
    if (out_f32 != nullptr) out_f32[(size_t)gblk * 32 + lane] = dq * (float)q;
    if (out_q8_1 != nullptr) {
        const float sq = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(out_q8_1) + gblk;
        out->qs[lane] = q;
        if (lane == 0) out->ds = make_float2(dq, dq * sq);
    }
}

__global__ void k_dflash2_head_subset_f32(
    const float* __restrict__ W, const int* __restrict__ vocab_ids,
    const float* __restrict__ X, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    DISPATCH_MT(gemv_f32_impl, W + (size_t)w_row * K, X, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_f16(
    const __half* __restrict__ W, const int* __restrict__ vocab_ids,
    const float* __restrict__ X, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    DISPATCH_MT(gemv_f16_impl, W + (size_t)w_row * K, X, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_bf16(
    const uint16_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const float* __restrict__ X, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    DISPATCH_MT(gemv_bf16_impl, W + (size_t)w_row * K, X, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_q8_0(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 5) * 34;
    DISPATCH_MT(gemv_q8_0_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_q8_0_soa(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int vocab_full, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    DISPATCH_MT(dflash2_head_subset_q8_0_soa_impl, W, X_q8, Y, w_row, idx, n_sub, vocab_full, K);
}

__global__ void k_dflash2_head_subset_q4_k(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 144;
    DISPATCH_MT(gemv_q4_k_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_q5_k(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 176;
    DISPATCH_MT(gemv_q5_k_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_q6_k(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 210;
    DISPATCH_MT(gemv_q6_k_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_iq4_nl(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 5) * 18;
    DISPATCH_MT(gemv_iq4_nl_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_iq4_xs(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 136;
    DISPATCH_MT(gemv_iq4_xs_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void __launch_bounds__(256, 4) k_dflash2_topk_s1(
    const float* __restrict__ logits,
    const int* __restrict__ vocab_ids,
    int* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int n_rows, int n_vocab, int k_sel
) {
    const int part = blockIdx.x;
    const int row = blockIdx.y;
    const int n_parts = gridDim.x;
    if (row >= n_rows || part >= n_parts) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

    __shared__ float s_top_v[32];
    __shared__ int s_top_i[32];
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win_thr;

    if (tid < k_sel) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();

    const int chunk_sz = (n_vocab + n_parts - 1) / n_parts;
    const int c0 = part * chunk_sz;
    const int c1 = min(n_vocab, c0 + chunk_sz);
    const float* row_l = logits + (size_t)row * (size_t)n_vocab;

    for (int base = c0; base < c1; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < c1) {
            my_tok = (vocab_ids != nullptr) ? __ldg(vocab_ids + pos) : pos;
            if (my_tok >= 0) {
                my_v = __ldg(row_l + pos);
                active = dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1]);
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
                if (othr < 256 && (cthr >= 256 || dflash2_better(ov, ot, cv, ct))) {
                    cv = ov; ct = ot; cthr = othr;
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
                    if (s_wt[w] < 256 && (bthr >= 256 || dflash2_better(s_wv[w], s_wi[w], bv, bt))) {
                        bv = s_wv[w]; bt = s_wi[w]; bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dflash2_better(bv, bt, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                    int ins = k_sel - 1;
                    while (ins > 0 && dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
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
            } else if (active && !dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                active = false;
            }
        }
    }

    if (tid < k_sel) {
        const size_t out_off = ((size_t)row * (size_t)n_parts + (size_t)part) * (size_t)k_sel + (size_t)tid;
        part_ids[out_off] = s_top_i[tid];
        part_vals[out_off] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_topk_s2(
    const int* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int n_rows, int n_parts, int k_sel
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

    __shared__ float s_top_v[32];
    __shared__ int s_top_i[32];
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win_thr;

    if (tid < k_sel) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();

    const int total = n_parts * k_sel;
    const int* row_ids = part_ids + (size_t)row * (size_t)total;
    const float* row_vals = part_vals + (size_t)row * (size_t)total;

    for (int base = 0; base < total; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < total) {
            my_tok = __ldg(row_ids + pos);
            if (my_tok != 0x7fffffff) {
                my_v = __ldg(row_vals + pos);
                active = dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1]);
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
                if (othr < 256 && (cthr >= 256 || dflash2_better(ov, ot, cv, ct))) {
                    cv = ov; ct = ot; cthr = othr;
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
                    if (s_wt[w] < 256 && (bthr >= 256 || dflash2_better(s_wv[w], s_wi[w], bv, bt))) {
                        bv = s_wv[w]; bt = s_wi[w]; bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dflash2_better(bv, bt, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                    int ins = k_sel - 1;
                    while (ins > 0 && dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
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
            } else if (active && !dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                active = false;
            }
        }
    }

    if (tid < k_sel) {
        out_ids[(size_t)row * (size_t)k_sel + tid] = s_top_i[tid];
        out_vals[(size_t)row * (size_t)k_sel + tid] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_1bit_row_stats(
    const float* __restrict__ x,
    float* __restrict__ out_sum,
    float* __restrict__ out_norm,
    int M, int D
) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + (size_t)r * (size_t)D;
    float ls = 0.0f;
    float lq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __ldg(xr + i);
        ls += v;
        lq = fmaf(v, v, lq);
    }
    ls = warp_reduce_sum(ls);
    lq = warp_reduce_sum(lq);
    if (lane == 0) {
        s_sum[warp] = ls;
        s_sq[warp] = lq;
    }
    __syncthreads();
    if (warp == 0) {
        float ts = (lane < 8) ? s_sum[lane] : 0.0f;
        float tq = (lane < 8) ? s_sq[lane] : 0.0f;
        ts = warp_reduce_sum(ts);
        tq = warp_reduce_sum(tq);
        if (lane == 0) {
            out_sum[r] = ts;
            out_norm[r] = sqrtf(tq) * 1.00002f;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_dflash2_1bit_screen_blocks(
    const uint32_t* __restrict__ sign_bits,
    const float* __restrict__ row_mu,
    const float* __restrict__ row_scale,
    const float* __restrict__ row_err_w,
    const float* __restrict__ x,
    const float* __restrict__ x_sum,
    const float* __restrict__ x_norm,
    float* __restrict__ row_lb,
    float* __restrict__ row_ub,
    float* __restrict__ blk_max_ub,
    int M, int V, int D
) {
    __shared__ float s_x[4096];
    __shared__ float s_wub[8];
    const int blk = blockIdx.x;
    const int r = blockIdx.y;
    const int n_blocks = (V + 127) >> 7;
    if (blk >= n_blocks || r >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = blk * 128;
    const int r1 = min(r0 + 128, V);
    const int words_per_row = (D + 31) >> 5;
    const float sx = __ldg(x_sum + r);
    const float nx = __ldg(x_norm + r);
    const float eps_slack = 1e-4f * (nx + 1.0f) + 1e-5f;
    const float* xr = x + (size_t)r * (size_t)D;
    const size_t row_off = (size_t)r * (size_t)V;

    float w_max_ub = __int_as_float(0xff800000u);

    for (int k0 = 0; k0 < D; k0 += 4096) {
        const int klen = min(4096, D - k0);
        const bool is_first = (k0 == 0);
        const bool is_last = (k0 + 4096 >= D);
        for (int i = tid; i < klen; i += 256) {
            s_x[i] = __ldg(xr + k0 + i);
        }
        __syncthreads();
        const int w0 = k0 >> 5;
        const int wlen = (klen + 31) >> 5;
        for (int ri = 0; ri < 16; ++ri) {
            const int vrow = r0 + warp * 16 + ri;
            if (vrow >= r1) break;
            const uint32_t* srow = sign_bits + (size_t)vrow * (size_t)words_per_row + w0;
            float a = 0.0f;
            for (int wi = lane; wi < wlen; wi += 32) {
                uint32_t bits = __ldg(srow + wi);
                const int j0 = wi << 5;
                const int jlim = min(32, klen - j0);
                for (int b = 0; b < jlim; ++b) {
                    const uint32_t xb = __float_as_uint(s_x[j0 + b]);
                    const uint32_t flip = ((~bits) & 1u) << 31;
                    a += __uint_as_float(xb ^ flip);
                    bits >>= 1;
                }
            }
            const float ds_tile = warp_reduce_sum(a);
            if (lane == 0) {
                const float ds = is_first ? ds_tile : (row_lb[row_off + vrow] + ds_tile);
                if (is_last) {
                    const float hat = fmaf(__ldg(row_scale + vrow), ds, __ldg(row_mu + vrow) * sx);
                    const float rad = fmaf(__ldg(row_err_w + vrow), nx, eps_slack);
                    const float lb = hat - rad;
                    const float ub = hat + rad;
                    row_lb[row_off + vrow] = lb;
                    row_ub[row_off + vrow] = ub;
                    w_max_ub = fmaxf(w_max_ub, ub);
                } else {
                    row_lb[row_off + vrow] = ds;
                }
            }
        }
        __syncthreads();
    }

    if (lane == 0) s_wub[warp] = w_max_ub;
    __syncthreads();
    if (tid == 0) {
        float bmax = s_wub[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmax = fmaxf(bmax, s_wub[w]);
        blk_max_ub[(size_t)r * (size_t)n_blocks + blk] = bmax;
    }
}

__global__ void __launch_bounds__(256, 2) k_dflash2_1bit_collect_cands(
    const float* __restrict__ row_lb,
    const float* __restrict__ row_ub,
    const float* __restrict__ blk_max_ub,
    int* __restrict__ out_cand_ids,
    int* __restrict__ out_cand_count,
    int M, int V, int n_blocks, int k_sel, int cand_cap
) {
    __shared__ float s_thresh[16];
    __shared__ float s_top_lb[32];
    __shared__ float s_wv[8];
    __shared__ int s_wt[8];
    __shared__ int s_win;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);
    const int m_clamped = min(M, 16);
    const int k_clamped = min(k_sel, 32);

    if (tid == 0) *out_cand_count = 0;

    for (int r = 0; r < m_clamped; ++r) {
        if (tid < k_clamped) s_top_lb[tid] = neg_inf;
        __syncthreads();
        const float* lb_r = row_lb + (size_t)r * (size_t)V;
        for (int base = 0; base < V; base += 256) {
            const int pos = base + tid;
            float my_v = (pos < V) ? __ldg(lb_r + pos) : neg_inf;
            bool active = (pos < V) && (my_v > s_top_lb[k_clamped - 1]);
            while (__syncthreads_or(active)) {
                float cv = active ? my_v : neg_inf;
                int cthr = active ? tid : 256;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                    const int othr = __shfl_down_sync(0xffffffffu, cthr, off);
                    if (othr < 256 && (cthr >= 256 || ov > cv)) {
                        cv = ov; cthr = othr;
                    }
                }
                if (lane == 0) {
                    s_wv[warp] = cv;
                    s_wt[warp] = cthr;
                }
                __syncthreads();
                if (tid == 0) {
                    float bv = neg_inf;
                    int bthr = 256;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (s_wt[w] < 256 && (bthr >= 256 || s_wv[w] > bv)) {
                            bv = s_wv[w]; bthr = s_wt[w];
                        }
                    }
                    if (bthr < 256 && bv > s_top_lb[k_clamped - 1]) {
                        int ins = k_clamped - 1;
                        while (ins > 0 && bv > s_top_lb[ins - 1]) {
                            s_top_lb[ins] = s_top_lb[ins - 1];
                            --ins;
                        }
                        s_top_lb[ins] = bv;
                    }
                    s_win = bthr;
                }
                __syncthreads();
                if (tid == s_win) {
                    active = false;
                } else if (active && my_v <= s_top_lb[k_clamped - 1]) {
                    active = false;
                }
            }
        }
        if (tid == 0) s_thresh[r] = s_top_lb[k_clamped - 1];
        __syncthreads();
    }

    for (int blk = 0; blk < n_blocks; ++blk) {
        bool blk_keep = false;
        for (int r = 0; r < m_clamped; ++r) {
            if (__ldg(blk_max_ub + (size_t)r * (size_t)n_blocks + blk) >= s_thresh[r]) {
                blk_keep = true;
                break;
            }
        }
        if (!blk_keep) continue;
        const int r0 = blk * 128;
        if (tid < 128) {
            const int vrow = r0 + tid;
            if (vrow < V) {
                bool keep = false;
                for (int r = 0; r < m_clamped; ++r) {
                    if (__ldg(row_ub + (size_t)r * (size_t)V + vrow) >= s_thresh[r]) {
                        keep = true;
                        break;
                    }
                }
                if (keep) {
                    const int slot = atomicAdd(out_cand_count, 1);
                    if (slot < cand_cap) {
                        out_cand_ids[slot] = vrow;
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_dflash2_select_path(
    const Dflash2StepParams* __restrict__ params,
    const uint8_t* __restrict__ pred_cb,
    const uint8_t* __restrict__ succ_cb,
    const float* __restrict__ sel_hp,
    const int* __restrict__ top_ids,
    const float* __restrict__ top_vals,
    int* __restrict__ out_path,
    int* __restrict__ out_top1,
    float* __restrict__ out_probs,
    int draft_rows, int rank, int k_sel, int cb_dtype
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_qsel[512];
    __shared__ float s_scores[32];
    __shared__ int s_pred;
    if (tid == 0) s_pred = __ldg(&params->anchor_tok);
    __syncthreads();

    for (int i = 0; i < draft_rows; ++i) {
        const int pred = s_pred;
        const float* hp_i = sel_hp + (size_t)i * (size_t)rank;
        for (int c = tid; c < rank; c += 256) {
            s_qsel[c] = dflash2_read_cb_elem(pred_cb, pred, c, rank, cb_dtype) * __ldg(hp_i + c);
        }
        __syncthreads();

        for (int j = warp; j < k_sel; j += 8) {
            const int sr = __ldg(top_ids + (size_t)i * (size_t)k_sel + j);
            float dot = 0.0f;
            for (int c = lane; c < rank; c += 32) {
                dot = fmaf(dflash2_read_cb_elem(succ_cb, sr, c, rank, cb_dtype), s_qsel[c], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                s_scores[j] = __ldg(top_vals + (size_t)i * (size_t)k_sel + j) + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_j = 0;
            float best_s = __int_as_float(0xff800000u);
            for (int j = 0; j < k_sel; ++j) {
                const float sc = s_scores[j];
                if (sc > best_s) {
                    best_s = sc;
                    best_j = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < k_sel; ++j) {
                z += expf(s_scores[j] - best_s);
            }
            const int chosen = top_ids[(size_t)i * (size_t)k_sel + best_j];
            out_path[i] = chosen;
            out_top1[i] = top_ids[(size_t)i * (size_t)k_sel];
            out_probs[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            s_pred = chosen;
        }
        __syncthreads();
    }
}

}
