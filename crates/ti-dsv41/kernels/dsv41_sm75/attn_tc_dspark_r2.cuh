
template <int MT>
__device__ __forceinline__ void gemv_q8_0_soa_q8_1_mt_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int4* qs_row4 = reinterpret_cast<const int4*>(W + (size_t)n * (size_t)nb * 32);
    const __half* d_row = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n * nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 16) {
        const int4 w16 = __ldg(qs_row4 + b * 2 + half_b);
        const float dw = __half2float(__ldg(d_row + b));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp = __dp4a(w16.x, y_lo.x, __dp4a(w16.y, y_lo.y, __dp4a(w16.z, y_hi.x, __dp4a(w16.w, y_hi.y, 0))));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

extern "C" {

__global__ void k_gemv_q8_0_soa_q8_1_mt(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q8_0_soa_q8_1_mt_impl<1>(W, X_q8_1, Y, n, N, K); break;
        case 2: gemv_q8_0_soa_q8_1_mt_impl<2>(W, X_q8_1, Y, n, N, K); break;
        case 3: gemv_q8_0_soa_q8_1_mt_impl<3>(W, X_q8_1, Y, n, N, K); break;
        case 4: gemv_q8_0_soa_q8_1_mt_impl<4>(W, X_q8_1, Y, n, N, K); break;
        case 5: gemv_q8_0_soa_q8_1_mt_impl<5>(W, X_q8_1, Y, n, N, K); break;
        case 6: gemv_q8_0_soa_q8_1_mt_impl<6>(W, X_q8_1, Y, n, N, K); break;
        case 7: gemv_q8_0_soa_q8_1_mt_impl<7>(W, X_q8_1, Y, n, N, K); break;
        case 8: gemv_q8_0_soa_q8_1_mt_impl<8>(W, X_q8_1, Y, n, N, K); break;
        default: break;
    }
}

}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q8_0_soa_q8_1_mt_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out_idx, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out_idx / out_per_group;
    const int row_in_g = out_idx - g * out_per_group;
    const int nb = in_per_group >> 5;
    const size_t n_blks_g = (size_t)out_per_group * (size_t)nb;
    const size_t grp_bytes = n_blks_g * 34;
    const uint8_t* wg = W + (size_t)g * grp_bytes;
    const int4* qs_row4 = reinterpret_cast<const int4*>(wg) + (size_t)row_in_g * (size_t)(nb << 1);
    const __half* d_row = reinterpret_cast<const __half*>(wg + n_blks_g * 32) + (size_t)row_in_g * (size_t)nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 16) {
        const int4 w16 = __ldg(qs_row4 + b * 2 + half_b);
        const float dw = __half2float(__ldg(d_row + b));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + ((size_t)m * n_groups + g) * nb + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp = __dp4a(w16.x, y_lo.x, __dp4a(w16.y, y_lo.y, __dp4a(w16.z, y_hi.x, __dp4a(w16.w, y_hi.y, 0))));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * total_out + out_idx] = v;
    }
}

extern "C" {

__global__ void k_grouped_gemv_q8_0_soa_q8_1_mt(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int out_idx = blockIdx.x * 4 + warp;
    const int total_out = n_groups * out_per_group;
    if (out_idx >= total_out) return;
    switch (M) {
        case 1: grouped_gemv_q8_0_soa_q8_1_mt_impl<1>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 2: grouped_gemv_q8_0_soa_q8_1_mt_impl<2>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q8_0_soa_q8_1_mt_impl<3>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q8_0_soa_q8_1_mt_impl<4>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q8_0_soa_q8_1_mt_impl<5>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 6: grouped_gemv_q8_0_soa_q8_1_mt_impl<6>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 7: grouped_gemv_q8_0_soa_q8_1_mt_impl<7>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 8: grouped_gemv_q8_0_soa_q8_1_mt_impl<8>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

__device__ __forceinline__ float q5k_dp_block_fast(
    uint4 hdr, uint32_t qs, uint32_t qh, int j, int q8_off,
    float2 ds_lo, float2 ds_hi, int q8_lo, int q8_hi
) {
    const float2 dm = __half22float2(__halves2half2(
        __ushort_as_half((uint16_t)(hdr.x & 0xffffu)),
        __ushort_as_half((uint16_t)(hdr.x >> 16))
    ));
    uint32_t sc0, m0, sc1, m1;
    if (j < 2) {
        const int sh = j << 4;
        const uint32_t y_s = hdr.y >> sh;
        const uint32_t z_s = hdr.z >> sh;
        sc0 = y_s & 63u;
        sc1 = (y_s >> 8) & 63u;
        m0  = z_s & 63u;
        m1  = (z_s >> 8) & 63u;
    } else {
        const int sh = (j - 2) << 4;
        const uint32_t y_s = hdr.y >> sh;
        const uint32_t z_s = hdr.z >> sh;
        const uint32_t w_s = hdr.w >> sh;
        const uint32_t b0 = w_s & 0xffu;
        const uint32_t b1 = (w_s >> 8) & 0xffu;
        sc0 = (b0 & 0x0fu) | ((y_s & 0xc0u) >> 2);
        m0  = (b0 >> 4)    | ((z_s & 0xc0u) >> 2);
        sc1 = (b1 & 0x0fu) | (((y_s >> 8) & 0xc0u) >> 2);
        m1  = (b1 >> 4)    | (((z_s >> 8) & 0xc0u) >> 2);
    }
    const int q5_lo = (int)((qs & 0x0f0f0f0fu) | (((qh >> (2 * j))     & 0x01010101u) << 4));
    const int q5_hi = (int)(((qs >> 4) & 0x0f0f0f0fu) | (((qh >> (2 * j + 1)) & 0x01010101u) << 4));
    const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
    const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
    float res = dm.x * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
    if (q8_off == 0) {
        res -= dm.y * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
    }
    return res;
}

__global__ void __launch_bounds__(160, 6) k_q5_k_gate_up_swiglu_m1_sk5(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ out,
    int N, int K, float clamp
) {
    __shared__ float smem[5][2];
    const int n = blockIdx.x;
    if (n >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int nb = K >> 8;
    const int b_per_w = nb / 5;
    const int b_start = warp * b_per_w;
    const int b_end = b_start + b_per_w;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* wg_row = Wg + (size_t)n * row_bytes;
    const uint8_t* wu_row = Wu + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blkg = wg_row + (size_t)b * 176;
        const uint8_t* blku = wu_row + (size_t)b * 176;
        const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

        const uint4 hdrg = __ldg(reinterpret_cast<const uint4*>(blkg));
        const uint32_t qsg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 48) + lane);
        const uint32_t qhg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 16) + q8_off);

        const uint4 hdru = __ldg(reinterpret_cast<const uint4*>(blku));
        const uint32_t qsu = __ldg(reinterpret_cast<const uint32_t*>(blku + 48) + lane);
        const uint32_t qhu = __ldg(reinterpret_cast<const uint32_t*>(blku + 16) + q8_off);

        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        acc_g += q5k_dp_block_fast(hdrg, qsg, qhg, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
        acc_u += q5k_dp_block_fast(hdru, qsu, qhu, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        smem[warp][0] = acc_g;
        smem[warp][1] = acc_u;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        const float g = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0] + smem[4][0];
        const float u = smem[0][1] + smem[1][1] + smem[2][1] + smem[3][1] + smem[4][1];
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        out[n] = silu * uc;
    }
}

__global__ void __launch_bounds__(192, 5) k_gemv_q5_k_q8_1_m1_2rows_sk3(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][3][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair_in_blk = (warp >= 3) ? 1 : 0;
    const int w_in_pair = warp - pair_in_blk * 3;
    const int n0 = (blockIdx.x * 2 + pair_in_blk) * 2;
    const bool has0 = n0 < N;
    const bool has1 = (n0 + 1) < N;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (has0) {
        const int nb = K >> 8;
        const int b_per_w = nb / 3;
        const int b_start = w_in_pair * b_per_w;
        const int b_end = b_start + b_per_w;
        const size_t row_bytes = (size_t)nb * 176;
        const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
        const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

        const int j = lane >> 3;
        const int q8_off = lane & 7;
        const int sb_lo = 2 * j;
        const int sb_hi = 2 * j + 1;

        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w_row0 + (size_t)b * 176;
            const uint8_t* blk1 = w_row1 + (size_t)b * 176;
            const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

            const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
            const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
            const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);

            const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
            const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
            const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);

            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            acc0 += q5k_dp_block_fast(hdr0, qs0, qh0, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
            acc1 += q5k_dp_block_fast(hdr1, qs1, qh1, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
    }
    if (lane == 0) {
        smem[pair_in_blk][w_in_pair][0] = acc0;
        smem[pair_in_blk][w_in_pair][1] = acc1;
    }
    __syncthreads();
    if (w_in_pair == 0 && lane == 0 && has0) {
        Y[n0] = smem[pair_in_blk][0][0] + smem[pair_in_blk][1][0] + smem[pair_in_blk][2][0];
        if (has1) Y[n0 + 1] = smem[pair_in_blk][0][1] + smem[pair_in_blk][1][1] + smem[pair_in_blk][2][1];
    }
}

__global__ void __launch_bounds__(128, 8) k_gemv_q5_k_q8_1_m1_2rows_sk4(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[4][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int b_per_w = nb >> 2;
    const int b_start = warp * b_per_w;
    const int b_end = b_start + b_per_w;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);

        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);

        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        acc0 += q5k_dp_block_fast(hdr0, qs0, qh0, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
        acc1 += q5k_dp_block_fast(hdr1, qs1, qh1, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        smem[warp][0] = acc0;
        smem[warp][1] = acc1;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        Y[n0] = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0];
        if (has1) Y[n0 + 1] = smem[0][1] + smem[1][1] + smem[2][1] + smem[3][1];
    }
}

__global__ void __launch_bounds__(512, 2) k_grouped_gemv_q5_k_q8_1_m1_q8out(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ Y_q8_1,
    int n_groups, int out_per_group, int in_per_group
) {
    __shared__ float s_out[32];

    const int blk32 = blockIdx.x;
    const int blk32_per_g = out_per_group >> 5;
    if (blk32 >= n_groups * blk32_per_g) return;
    const int g = blk32 / blk32_per_g;
    const int row_base = (blk32 - g * blk32_per_g) << 5;
    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx0 = g * out_per_group + row_base + warp * 2;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)out_idx0 * row_bytes;
    const uint8_t* w_row1 = w_row0 + row_bytes;
    const block_q8_1_dsv* y_g = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1) + (size_t)g * nb32;

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);

        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);

        const block_q8_1_dsv* y_lo = y_g + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_g + b * 8 + sb_hi;
        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        acc0 += q5k_dp_block_fast(hdr0, qs0, qh0, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
        acc1 += q5k_dp_block_fast(hdr1, qs1, qh1, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        s_out[warp * 2] = acc0;
        s_out[warp * 2 + 1] = acc1;
    }
    __syncthreads();

    if (warp == 0) {
        const float v = s_out[lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(Y_q8_1) + blk32;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
    }
}

__global__ void k_hc_post_inplace_pre_rms_norm_q8_1(
    const float* __restrict__ cur,
    float* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    const float* __restrict__ pre_attn,
    const float* __restrict__ norm_w,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8_1,
    int nt, int dim, float eps
) {
    __shared__ float s_sum[16];
    __shared__ float s_scale;
    const int t = blockIdx.x;
    if (t >= nt) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb32 = dim >> 5;

    const float* c_row = cur + (size_t)t * dim;
    float* r0_row = residual + ((size_t)t * 4 + 0) * dim;
    float* r1_row = r0_row + dim;
    float* r2_row = r1_row + dim;
    float* r3_row = r2_row + dim;

    const float* p = post + (size_t)t * 4;
    const float* cb = comb + (size_t)t * 16;
    const float* pr = pre_attn + (size_t)t * 4;

    const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    const float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];

    float vals[10];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int blk = warp + k * 16;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            const float cv = __ldg(c_row + d);
            const float r0 = r0_row[d];
            const float r1 = r1_row[d];
            const float r2 = r2_row[d];
            const float r3 = r3_row[d];

            const float o0 = p0 * cv + cb[0] * r0 + cb[4] * r1 + cb[8]  * r2 + cb[12] * r3;
            const float o1 = p1 * cv + cb[1] * r0 + cb[5] * r1 + cb[9]  * r2 + cb[13] * r3;
            const float o2 = p2 * cv + cb[2] * r0 + cb[6] * r1 + cb[10] * r2 + cb[14] * r3;
            const float o3 = p3 * cv + cb[3] * r0 + cb[7] * r1 + cb[11] * r2 + cb[15] * r3;

            r0_row[d] = o0;
            r1_row[d] = o1;
            r2_row[d] = o2;
            r3_row[d] = o3;

            const float v = pr0 * o0 + pr1 * o1 + pr2 * o2 + pr3 * o3;
            vals[k] = v;
            ss += v * v;
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_scale = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float scale = s_scale;

    float* yf_row = (y_f32 != nullptr) ? (y_f32 + (size_t)t * dim) : nullptr;
    block_q8_1_dsv* yq_row = (y_q8_1 != nullptr) ? (reinterpret_cast<block_q8_1_dsv*>(y_q8_1) + (size_t)t * nb32) : nullptr;

    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int blk = warp + k * 16;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            const float yv = vals[k] * scale * __ldg(norm_w + d);
            if (yf_row != nullptr) yf_row[d] = yv;
            if (yq_row != nullptr) {
                const float amax = warp_reduce_max(fabsf(yv));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(yv * id);
                q = max(-127, min(127, q));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_dsv* out = yq_row + blk;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
        }
    }
}

__global__ void k_gemv_bf16_f32_m1_3rows(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[3][8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 3;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const bool has2 = (n0 + 2) < N;

    const int k8 = K >> 3;
    const uint4* w0 = reinterpret_cast<const uint4*>(W + (size_t)n0 * K);
    const uint4* w1 = has1 ? (w0 + k8) : w0;
    const uint4* w2 = has2 ? (w0 + 2 * (size_t)k8) : w0;
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int idx = threadIdx.x; idx < k8; idx += 256) {
        const float4 xa = __ldg(x4 + (idx << 1));
        const float4 xb = __ldg(x4 + (idx << 1) + 1);
        const uint4 v0 = __ldg(w0 + idx);
        const uint4 v1 = __ldg(w1 + idx);
        const uint4 v2 = __ldg(w2 + idx);
        a0 += __uint_as_float(v0.x << 16) * xa.x + __uint_as_float(v0.x & 0xffff0000u) * xa.y
            + __uint_as_float(v0.y << 16) * xa.z + __uint_as_float(v0.y & 0xffff0000u) * xa.w
            + __uint_as_float(v0.z << 16) * xb.x + __uint_as_float(v0.z & 0xffff0000u) * xb.y
            + __uint_as_float(v0.w << 16) * xb.z + __uint_as_float(v0.w & 0xffff0000u) * xb.w;
        a1 += __uint_as_float(v1.x << 16) * xa.x + __uint_as_float(v1.x & 0xffff0000u) * xa.y
            + __uint_as_float(v1.y << 16) * xa.z + __uint_as_float(v1.y & 0xffff0000u) * xa.w
            + __uint_as_float(v1.z << 16) * xb.x + __uint_as_float(v1.z & 0xffff0000u) * xb.y
            + __uint_as_float(v1.w << 16) * xb.z + __uint_as_float(v1.w & 0xffff0000u) * xb.w;
        a2 += __uint_as_float(v2.x << 16) * xa.x + __uint_as_float(v2.x & 0xffff0000u) * xa.y
            + __uint_as_float(v2.y << 16) * xa.z + __uint_as_float(v2.y & 0xffff0000u) * xa.w
            + __uint_as_float(v2.z << 16) * xb.x + __uint_as_float(v2.z & 0xffff0000u) * xb.y
            + __uint_as_float(v2.w << 16) * xb.z + __uint_as_float(v2.w & 0xffff0000u) * xb.w;
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    if (lane == 0) {
        smem[0][warp] = a0;
        smem[1][warp] = a1;
        smem[2][warp] = a2;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (n0 + r < N) {
                float v = (lane < 8) ? smem[r][lane] : 0.0f;
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) Y[n0 + r] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_dsv41_attn_mqa_tc_f16(
    const float* __restrict__ q,
    const __half* __restrict__ raw_ring,
    const __half* __restrict__ comp_cache,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    const float* __restrict__ attn_sinks,
    __half* __restrict__ part_acc_f16,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int nt, int n_head, int head_dim, int swa_window, int raw_ring_size,
    int comp_stride, int k_sel, float kq_scale, int split_kv, int raw_valid_start
) {
    __shared__ __half s_kv[8][520];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= nt) return;

    const int cur_pos = pos[t];
    const int raw_start = min(cur_pos + 1, max(raw_valid_start, max(0, cur_pos - swa_window + 1)));
    const int n_raw = max(0, cur_pos - raw_start + 1);
    const int n_comp = (comp_cache != nullptr && topk_ids != nullptr && n_visible != nullptr)
        ? min(n_visible[t], k_sel)
        : 0;
    const int n_total = n_raw + n_comp;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);
    const int32_t* row_ids = (n_comp > 0) ? (topk_ids + (size_t)t * k_sel) : nullptr;

    const int d_base = warp * 64;
    uint32_t q_frag[8][2];
    float acc[8][4];
    const float* q_t = q + (size_t)t * n_head * head_dim;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < n_head) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_t + (size_t)h0 * head_dim + col));
            q_frag[u][0] = pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < n_head) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_t + (size_t)h1 * head_dim + col));
            q_frag[u][1] = pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }

    float m0 = (split_id == 0 && h0 < n_head) ? attn_sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < n_head) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < n_head) ? attn_sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < n_head) ? 1.0f : 0.0f;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int k_idx = k0 + warp;
            const __half* src = nullptr;
            if (k_idx < n_raw) {
                src = raw_ring + (size_t)((raw_start + k_idx) % raw_ring_size) * head_dim;
            } else {
                const int row = row_ids[k_idx - n_raw];
                if (row >= 0) src = comp_cache + (size_t)row * comp_stride;
            }
            if (lane == 0) s_valid[warp] = (src != nullptr) ? 1u : 0u;
            uint4* d4 = reinterpret_cast<uint4*>(&s_kv[warp][0]);
            if (src != nullptr) {
                const uint4* s4 = reinterpret_cast<const uint4*>(src);
                d4[lane]      = __ldg(s4 + lane);
                d4[lane + 32] = __ldg(s4 + lane + 32);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                d4[lane] = z;
                d4[lane + 32] = z;
            }
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            uint4* d4 = reinterpret_cast<uint4*>(&s_kv[warp][0]);
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            d4[lane] = z;
            d4[lane + 32] = z;
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[groupID][d_base + u * 8 + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(q_frag[u][0]), "r"(q_frag[u][1]), "r"(b0)
            );
        }

        s_scores[warp][groupID][tid * 2]     = s0;
        s_scores[warp][groupID][tid * 2 + 1] = s1;
        s_scores[warp][groupID + 8][tid * 2]     = s2;
        s_scores[warp][groupID + 8][tid * 2 + 1] = s3;
        __syncthreads();

        float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f, ts3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ts0 += s_scores[w][groupID][tid * 2];
            ts1 += s_scores[w][groupID][tid * 2 + 1];
            ts2 += s_scores[w][groupID + 8][tid * 2];
            ts3 += s_scores[w][groupID + 8][tid * 2 + 1];
        }
        const bool v_even = (tid * 2 < k_cnt) && (s_valid[tid * 2] != 0);
        const bool v_odd  = (tid * 2 + 1 < k_cnt) && (s_valid[tid * 2 + 1] != 0);
        ts0 = v_even ? (ts0 * kq_scale) : -INFINITY;
        ts1 = v_odd  ? (ts1 * kq_scale) : -INFINITY;
        ts2 = v_even ? (ts2 * kq_scale) : -INFINITY;
        ts3 = v_odd  ? (ts3 * kq_scale) : -INFINITY;

        float tm0 = fmaxf(ts0, ts1);
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        const float m0_new = fmaxf(m0, tm0);
        const float exp_m0 = (l0 > 0.0f && m0_new > -1e30f) ? expf(m0 - m0_new) : 0.0f;
        const float p0 = (v_even && m0_new > -1e30f) ? expf(ts0 - m0_new) : 0.0f;
        const float p1 = (v_odd  && m0_new > -1e30f) ? expf(ts1 - m0_new) : 0.0f;
        float tl0 = p0 + p1;
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        l0 = l0 * exp_m0 + tl0;
        m0 = m0_new;

        float tm1 = fmaxf(ts2, ts3);
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        const float m1_new = fmaxf(m1, tm1);
        const float exp_m1 = (l1 > 0.0f && m1_new > -1e30f) ? expf(m1 - m1_new) : 0.0f;
        const float p2 = (v_even && m1_new > -1e30f) ? expf(ts2 - m1_new) : 0.0f;
        const float p3 = (v_odd  && m1_new > -1e30f) ? expf(ts3 - m1_new) : 0.0f;
        float tl1 = p2 + p3;
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l1 = l1 * exp_m1 + tl1;
        m1 = m1_new;

        const uint32_t a0 = pack_f32x2_to_h2_u32(p0, p1);
        const uint32_t a1 = pack_f32x2_to_h2_u32(p2, p3);

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            acc[u][0] *= exp_m0;
            acc[u][1] *= exp_m0;
            acc[u][2] *= exp_m1;
            acc[u][3] *= exp_m1;
            const int col_v = d_base + u * 8 + groupID;
            const uint32_t b0 = pack_h16x2_to_u32(s_kv[tid * 2][col_v], s_kv[tid * 2 + 1][col_v]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(acc[u][0]), "+f"(acc[u][1]), "+f"(acc[u][2]), "+f"(acc[u][3])
                : "r"(a0), "r"(a1), "r"(b0)
            );
        }
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (h0 < n_head) {
        const size_t slot0 = ((size_t)t * n_head + h0) * (size_t)split_kv + (size_t)split_id;
        if (warp == 0 && tid == 0) {
            part_m[slot0] = m0;
            part_l[slot0] = l0;
        }
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        __half* dst0 = part_acc_f16 + slot0 * head_dim;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            *reinterpret_cast<__half2*>(dst0 + col) = __floats2half2_rn(acc[u][0] * inv_l0, acc[u][1] * inv_l0);
        }
    }
    if (h1 < n_head) {
        const size_t slot1 = ((size_t)t * n_head + h1) * (size_t)split_kv + (size_t)split_id;
        if (warp == 0 && tid == 0) {
            part_m[slot1] = m1;
            part_l[slot1] = l1;
        }
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __half* dst1 = part_acc_f16 + slot1 * head_dim;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            *reinterpret_cast<__half2*>(dst1 + col) = __floats2half2_rn(acc[u][2] * inv_l1, acc[u][3] * inv_l1);
        }
    }
}

__global__ void k_dsv41_attn_split_reduce_f16(
    const __half* __restrict__ part_acc_f16,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const int32_t* __restrict__ pos,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int nt, int n_head, int head_dim, int split_kv,
    int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow
) {
    __shared__ float s_w[16];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_head || t >= nt) return;

    const size_t base_slot = ((size_t)t * n_head + h) * (size_t)split_kv;
    if (threadIdx.x == 0) {
        float m_g = part_m[base_slot];
        for (int s = 1; s < split_kv; ++s) {
            m_g = fmaxf(m_g, part_m[base_slot + s]);
        }
        float l_tot = 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            const float ls = part_l[base_slot + s];
            const float w = (ls > 0.0f) ? (expf(part_m[base_slot + s] - m_g) * ls) : 0.0f;
            s_w[s] = w;
            l_tot += w;
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            s_w[s] *= inv_l;
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nope_blks = n_nope >> 5;
    const int blks_per_head = head_dim >> 5;
    const int pos_t = (out_q8_1 != nullptr) ? pos[t] : 0;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int b_in_head = warp * 2 + p;
        const int d = b_in_head * 32 + lane;
        float v = 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            const float w = s_w[s];
            if (w != 0.0f) {
                v += w * __half2float(__ldg(part_acc_f16 + (base_slot + (size_t)s) * head_dim + d));
            }
        }

        if (out_q8_1 != nullptr) {
            if (b_in_head >= nope_blks) {
                const int pair = ((b_in_head - nope_blks) << 4) + (lane >> 1);
                const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
                if (pair < (n_rot >> 1)) {
                    float c, s_val;
                    dsv41_rope_cs(
                        pair, pos_t, n_rot,
                        freq_base, freq_scale, ext_factor, attn_factor,
                        n_ctx_orig, beta_fast, beta_slow, -1.0f,
                        &c, &s_val
                    );
                    v = ((lane & 1) == 0) ? (v * c - partner * s_val) : (partner * s_val + v * c);
                }
            }
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(out_q8_1)
                + ((size_t)t * n_head + h) * blks_per_head + b_in_head;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        } else {
            out_f32[((size_t)t * n_head + h) * head_dim + d] = v;
        }
    }
}

#define PICK6(h, p0, p1, p2, p3, p4, p5) \
    ((h) == 0 ? (p0) : (h) == 1 ? (p1) : (h) == 2 ? (p2) : (h) == 3 ? (p3) : (h) == 4 ? (p4) : (p5))

__device__ __forceinline__ float2 iq1m_dp8_pair_direct(
    uint2 sc0, uint8_t qs0, uint8_t qh0,
    uint2 sc1, uint8_t qs1, uint8_t qh1,
    const uint32_t* __restrict__ s_lo, const uint32_t* __restrict__ s_hi,
    bool sc_hi, int shift_sc, int qh_shift, uint32_t delta_mask,
    int2 q8, int sq, float dy
) {
    const uint16_t su0 = (uint16_t)(((sc0.x >> 12) & 0x000fu) | ((sc0.x >> 24) & 0x00f0u) | ((sc0.y >> 4) & 0x0f00u) | ((sc0.y >> 16) & 0xf000u));
    const uint16_t su1 = (uint16_t)(((sc1.x >> 12) & 0x000fu) | ((sc1.x >> 24) & 0x00f0u) | ((sc1.y >> 4) & 0x0f00u) | ((sc1.y >> 16) & 0xf000u));
    const float2 dw = __half22float2(__halves2half2(__ushort_as_half(su0), __ushort_as_half(su1)));
    const uint32_t i0 = (uint32_t)qs0 | (((uint32_t)qh0 << qh_shift) & 0x700u);
    const uint32_t i1 = (uint32_t)qs1 | (((uint32_t)qh1 << qh_shift) & 0x700u);
    const int ls0 = (int)(2u * (((sc_hi ? sc0.y : sc0.x) >> shift_sc) & 7u) + 1u);
    const int ls1 = (int)(2u * (((sc_hi ? sc1.y : sc1.x) >> shift_sc) & 7u) + 1u);
    const int dt0 = (qh0 & delta_mask) ? -sq : sq;
    const int dt1 = (qh1 & delta_mask) ? -sq : sq;
    const int dp0 = __dp4a((int)s_lo[i0], q8.x, __dp4a((int)s_hi[i0], q8.y, dt0));
    const int dp1 = __dp4a((int)s_lo[i1], q8.x, __dp4a((int)s_hi[i1], q8.y, dt1));
    return make_float2((dw.x * dy) * (float)(ls0 * dp0), (dw.y * dy) * (float)(ls1 * dp1));
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_gate_up_swiglu_q8_r2(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t saved_lo = (warp == 0) ? s_lo[lane] : 0u;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk32 = tile - h * n_tiles_h;
        const int n0 = blk32 * 32 + warp * 2;
        const bool has0 = n0 < ff_exp;
        const bool has1 = (n0 + 1) < ff_exp;

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        if (has0) {
            const uint8_t* wg0 = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n0 * row_bytes;
            const uint8_t* wu0 = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n0 * row_bytes;
            const uint8_t* wg1 = has1 ? (wg0 + row_bytes) : wg0;
            const uint8_t* wu1 = has1 ? (wu0 + row_bytes) : wu0;

            for (int b = 0; b < nb; ++b) {
                const size_t boff = (size_t)b * 56;
                const uint8_t* bg0 = wg0 + boff;
                const uint8_t* bu0 = wu0 + boff;
                const uint8_t* bg1 = wg1 + boff;
                const uint8_t* bu1 = wu1 + boff;

                const block_q8_1_dsv* yb = y_row + b * 8 + ib;
                const float dy = __ldg(&yb->ds.x);
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));

                const uint2 scg0 = __ldg(reinterpret_cast<const uint2*>(bg0 + 48));
                const uint8_t qsg0 = __ldg(bg0 + lane), qhg0 = __ldg(bg0 + qh_off);
                const uint2 scg1 = __ldg(reinterpret_cast<const uint2*>(bg1 + 48));
                const uint8_t qsg1 = __ldg(bg1 + lane), qhg1 = __ldg(bg1 + qh_off);
                const uint2 scu0 = __ldg(reinterpret_cast<const uint2*>(bu0 + 48));
                const uint8_t qsu0 = __ldg(bu0 + lane), qhu0 = __ldg(bu0 + qh_off);
                const uint2 scu1 = __ldg(reinterpret_cast<const uint2*>(bu1 + 48));
                const uint8_t qsu1 = __ldg(bu1 + lane), qhu1 = __ldg(bu1 + qh_off);

                const float2 tg = iq1m_dp8_pair_direct(
                    scg0, qsg0, qhg0, scg1, qsg1, qhg1,
                    s_lo, s_hi, sc_hi, shift_sc, qh_shift, delta_mask, q8, sq, dy
                );
                const float2 tu = iq1m_dp8_pair_direct(
                    scu0, qsu0, qhu0, scu1, qsu1, qhu1,
                    s_lo, s_hi, sc_hi, shift_sc, qh_shift, delta_mask, q8, sq, dy
                );
                ag0 += tg.x;
                ag1 += tg.y;
                au0 += tu.x;
                au1 += tu.y;
            }
        }

        const float g0v = warp_reduce_sum(ag0) * 0.125f;
        const float u0v = warp_reduce_sum(au0) * 0.125f;
        const float g1v = warp_reduce_sum(ag1) * 0.125f;
        const float u1v = warp_reduce_sum(au1) * 0.125f;

        __syncthreads();
        if (lane == 0) {
            const float silu0 = fminf(g0v / (1.0f + expf(-g0v)), clamp);
            const float uc0 = fminf(fmaxf(u0v, -clamp), clamp);
            s_lo[warp * 2] = __float_as_uint(has0 ? (silu0 * uc0) : 0.0f);
            const float silu1 = fminf(g1v / (1.0f + expf(-g1v)), clamp);
            const float uc1 = fminf(fmaxf(u1v, -clamp), clamp);
            s_lo[warp * 2 + 1] = __float_as_uint(has1 ? (silu1 * uc1) : 0.0f);
        }
        __syncthreads();
        if (warp == 0) {
            const float v = __uint_as_float(s_lo[lane]);
            s_lo[lane] = saved_lo;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1) + (size_t)h * n_tiles_h + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_down_p4_r2(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_n = (N + 63) >> 6;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int blk_n = tile - h * n_tiles_n;
        const int n0 = (blk_n * 16 + warp) * 4;
        if (n0 >= N) continue;
        const bool has1 = (n0 + 1) < N;
        const bool has2 = (n0 + 2) < N;
        const bool has3 = (n0 + 3) < N;

        const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
        const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
        const uint8_t* wd2 = has2 ? (wd0 + 2 * row_bytes) : wd0;
        const uint8_t* wd3 = has3 ? (wd0 + 3 * row_bytes) : wd0;
        const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 56;
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));

            {
                const uint8_t* q0 = wd0 + boff;
                const uint8_t* q1 = wd1 + boff;
                const uint2 sc0 = __ldg(reinterpret_cast<const uint2*>(q0 + 48));
                const uint8_t qs0 = __ldg(q0 + lane), qh0 = __ldg(q0 + qh_off);
                const uint2 sc1 = __ldg(reinterpret_cast<const uint2*>(q1 + 48));
                const uint8_t qs1 = __ldg(q1 + lane), qh1 = __ldg(q1 + qh_off);
                const float2 t01 = iq1m_dp8_pair_direct(
                    sc0, qs0, qh0, sc1, qs1, qh1,
                    s_lo, s_hi, sc_hi, shift_sc, qh_shift, delta_mask, q8, sq, dy
                );
                a0 += t01.x;
                a1 += t01.y;
            }
            {
                const uint8_t* q2 = wd2 + boff;
                const uint8_t* q3 = wd3 + boff;
                const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(q2 + 48));
                const uint8_t qs2 = __ldg(q2 + lane), qh2 = __ldg(q2 + qh_off);
                const uint2 sc3 = __ldg(reinterpret_cast<const uint2*>(q3 + 48));
                const uint8_t qs3 = __ldg(q3 + lane), qh3 = __ldg(q3 + qh_off);
                const float2 t23 = iq1m_dp8_pair_direct(
                    sc2, qs2, qh2, sc3, qs3, qh3,
                    s_lo, s_hi, sc_hi, shift_sc, qh_shift, delta_mask, q8, sq, dy
                );
                a2 += t23.x;
                a3 += t23.y;
            }
        }

        const float t0 = warp_reduce_sum(a0) * wt;
        const float t1 = warp_reduce_sum(a1) * wt;
        const float t2 = warp_reduce_sum(a2) * wt;
        const float t3 = warp_reduce_sum(a3) * wt;
        if (lane == 0) {
            float* out_h = tmp_down + (size_t)h * N;
            if (has3 && ((N & 3) == 0)) {
                *reinterpret_cast<float4*>(out_h + n0) = make_float4(t0, t1, t2, t3);
            } else {
                out_h[n0] = t0;
                if (has1) out_h[n0 + 1] = t1;
                if (has2) out_h[n0 + 2] = t2;
                if (has3) out_h[n0 + 3] = t3;
            }
        }
    }
}

__device__ __forceinline__ float2 iq2xxs_dp_pair_direct(
    __half d0, uint8_t g0, uint32_t a1_0,
    __half d1, uint8_t g1, uint32_t a1_1,
    const uint32_t* __restrict__ s_lo, const uint32_t* __restrict__ s_hi,
    int sign_shift, int2 q8, float dy
) {
    const float2 dw = __half22float2(__halves2half2(d0, d1));
    return make_float2(
        iq2xxs_dp_term(dw.x, s_lo[g0], s_hi[g0], a1_0, sign_shift, q8, dy),
        iq2xxs_dp_term(dw.y, s_lo[g1], s_hi[g1], a1_1, sign_shift, q8, dy)
    );
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xxs_down_p4_r2(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 66;
    const int n_tiles_n = (N + 31) >> 5;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int blk_n = tile - h * n_tiles_n;
        const int n0 = (blk_n * 8 + warp) * 4;
        if (n0 >= N) continue;
        const bool has1 = (n0 + 1) < N;
        const bool has2 = (n0 + 2) < N;
        const bool has3 = (n0 + 3) < N;

        const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
        const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
        const uint8_t* wd2 = has2 ? (wd0 + 2 * row_bytes) : wd0;
        const uint8_t* wd3 = has3 ? (wd0 + 3 * row_bytes) : wd0;
        const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 66;
            const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
            const float dy = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);

            {
                const uint8_t* q0 = wd0 + boff;
                const uint8_t* q1 = wd1 + boff;
                const __half dh0 = __ldg(reinterpret_cast<const __half*>(q0));
                const __half dh1 = __ldg(reinterpret_cast<const __half*>(q1));
                const uint8_t gi0 = __ldg(q0 + g_off), gi1 = __ldg(q1 + g_off);
                const uint32_t au0 = load_u32_ldg_aligned2(q0 + a1_off);
                const uint32_t au1 = load_u32_ldg_aligned2(q1 + a1_off);
                const float2 t01 = iq2xxs_dp_pair_direct(
                    dh0, gi0, au0, dh1, gi1, au1, s_lo, s_hi, sign_shift, q8, dy
                );
                a0 += t01.x;
                a1 += t01.y;
            }
            {
                const uint8_t* q2 = wd2 + boff;
                const uint8_t* q3 = wd3 + boff;
                const __half dh2 = __ldg(reinterpret_cast<const __half*>(q2));
                const __half dh3 = __ldg(reinterpret_cast<const __half*>(q3));
                const uint8_t gi2 = __ldg(q2 + g_off), gi3 = __ldg(q3 + g_off);
                const uint32_t au2 = load_u32_ldg_aligned2(q2 + a1_off);
                const uint32_t au3 = load_u32_ldg_aligned2(q3 + a1_off);
                const float2 t23 = iq2xxs_dp_pair_direct(
                    dh2, gi2, au2, dh3, gi3, au3, s_lo, s_hi, sign_shift, q8, dy
                );
                a2 += t23.x;
                a3 += t23.y;
            }
        }

        const float t0 = warp_reduce_sum(a0) * wt;
        const float t1 = warp_reduce_sum(a1) * wt;
        const float t2 = warp_reduce_sum(a2) * wt;
        const float t3 = warp_reduce_sum(a3) * wt;
        if (lane == 0) {
            float* out_h = tmp_down + (size_t)h * N;
            if (has3 && ((N & 3) == 0)) {
                *reinterpret_cast<float4*>(out_h + n0) = make_float4(t0, t1, t2, t3);
            } else {
                out_h[n0] = t0;
                if (has1) out_h[n0 + 1] = t1;
                if (has2) out_h[n0 + 2] = t2;
                if (has3) out_h[n0 + 3] = t3;
            }
        }
    }
}

__device__ __forceinline__ float2 iq2xs_dp_pair_direct(
    __half d0, uint16_t q0, uint8_t sc0,
    __half d1, uint16_t q1, uint8_t sc1,
    const uint32_t* __restrict__ s_lo, const uint32_t* __restrict__ s_hi,
    int l, int2 q8, float dy
) {
    const float2 dw = __half22float2(__halves2half2(d0, d1));
    const uint32_t i0 = q0 & 511u, i1 = q1 & 511u;
    return make_float2(
        iq2xs_dp_term(dw.x, s_lo[i0], s_hi[i0], q0, sc0, l, q8, dy),
        iq2xs_dp_term(dw.y, s_lo[i1], s_hi[i1], q1, sc1, l, q8, dy)
    );
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xs_down_p4_r2(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 74;
    const int n_tiles_n = (N + 31) >> 5;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int blk_n = tile - h * n_tiles_n;
        const int n0 = (blk_n * 8 + warp) * 4;
        if (n0 >= N) continue;
        const bool has1 = (n0 + 1) < N;
        const bool has2 = (n0 + 2) < N;
        const bool has3 = (n0 + 3) < N;

        const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
        const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
        const uint8_t* wd2 = has2 ? (wd0 + 2 * row_bytes) : wd0;
        const uint8_t* wd3 = has3 ? (wd0 + 3 * row_bytes) : wd0;
        const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 74;
            const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
            const float dy = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);

            {
                const uint8_t* q0 = wd0 + boff;
                const uint8_t* q1 = wd1 + boff;
                const __half dh0 = __ldg(reinterpret_cast<const __half*>(q0));
                const __half dh1 = __ldg(reinterpret_cast<const __half*>(q1));
                const uint16_t qi0 = __ldg(reinterpret_cast<const uint16_t*>(q0 + 2) + lane);
                const uint16_t qi1 = __ldg(reinterpret_cast<const uint16_t*>(q1 + 2) + lane);
                const uint8_t sc0 = __ldg(q0 + 66 + ib32), sc1 = __ldg(q1 + 66 + ib32);
                const float2 t01 = iq2xs_dp_pair_direct(
                    dh0, qi0, sc0, dh1, qi1, sc1, s_lo, s_hi, l, q8, dy
                );
                a0 += t01.x;
                a1 += t01.y;
            }
            {
                const uint8_t* q2 = wd2 + boff;
                const uint8_t* q3 = wd3 + boff;
                const __half dh2 = __ldg(reinterpret_cast<const __half*>(q2));
                const __half dh3 = __ldg(reinterpret_cast<const __half*>(q3));
                const uint16_t qi2 = __ldg(reinterpret_cast<const uint16_t*>(q2 + 2) + lane);
                const uint16_t qi3 = __ldg(reinterpret_cast<const uint16_t*>(q3 + 2) + lane);
                const uint8_t sc2 = __ldg(q2 + 66 + ib32), sc3 = __ldg(q3 + 66 + ib32);
                const float2 t23 = iq2xs_dp_pair_direct(
                    dh2, qi2, sc2, dh3, qi3, sc3, s_lo, s_hi, l, q8, dy
                );
                a2 += t23.x;
                a3 += t23.y;
            }
        }

        const float t0 = warp_reduce_sum(a0) * wt;
        const float t1 = warp_reduce_sum(a1) * wt;
        const float t2 = warp_reduce_sum(a2) * wt;
        const float t3 = warp_reduce_sum(a3) * wt;
        if (lane == 0) {
            float* out_h = tmp_down + (size_t)h * N;
            if (has3 && ((N & 3) == 0)) {
                *reinterpret_cast<float4*>(out_h + n0) = make_float4(t0, t1, t2, t3);
            } else {
                out_h[n0] = t0;
                if (has1) out_h[n0 + 1] = t1;
                if (has2) out_h[n0 + 2] = t2;
                if (has3) out_h[n0 + 3] = t3;
            }
        }
    }
}

#undef PICK6

__global__ void k_pool_mhc_mean(
    const float* __restrict__ inp,
    float* __restrict__ dst,
    int nt, int dim, int slot_idx
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)nt * (size_t)dim4;
    if (idx >= total) return;
    const int t = (int)(idx / (size_t)dim4);
    const int d4 = (int)(idx - (size_t)t * (size_t)dim4);

    const float4* s4 = reinterpret_cast<const float4*>(inp) + ((size_t)t * 4) * dim4 + d4;
    const float4 v0 = __ldg(s4 + 0 * dim4);
    const float4 v1 = __ldg(s4 + 1 * dim4);
    const float4 v2 = __ldg(s4 + 2 * dim4);
    const float4 v3 = __ldg(s4 + 3 * dim4);

    float4* dst4 = reinterpret_cast<float4*>(dst) + ((size_t)t * 3 + (size_t)slot_idx) * dim4 + d4;
    *dst4 = make_float4(
        0.25f * (v0.x + v1.x + v2.x + v3.x),
        0.25f * (v0.y + v1.y + v2.y + v3.y),
        0.25f * (v0.z + v1.z + v2.z + v3.z),
        0.25f * (v0.w + v1.w + v2.w + v3.w)
    );
}

__global__ void k_dspark_attn_bidir_swa(
    const float* __restrict__ q,
    const __half* __restrict__ mtp_ring,
    const float* __restrict__ kv_blk_f32,
    const float* __restrict__ attn_sinks,
    float* __restrict__ out,
    int nt, int n_head, int head_dim, int swa_window, int committed_len, float kq_scale
) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_ew[8];
    __shared__ float s_inv_l;
    __shared__ float s_acc[8][512];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int n_warps = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_head || t >= nt) return;

    const float2* q2 = reinterpret_cast<const float2*>(q + ((size_t)t * n_head + h) * head_dim);
    float q_r[16];
    float acc[16];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const float2 qv = __ldg(q2 + u * 32 + lane);
        q_r[2 * u]     = qv.x;
        q_r[2 * u + 1] = qv.y;
        acc[2 * u]     = 0.0f;
        acc[2 * u + 1] = 0.0f;
    }

    float m = (warp == 0) ? attn_sinks[h] : -INFINITY;
    float l = (warp == 0) ? 1.0f : 0.0f;

    const int ring_start = max(0, committed_len - swa_window);
    const int n_ring = committed_len - ring_start;
    const int n_total = n_ring + nt;

    for (int j = warp; j < n_total; j += n_warps) {
        float k_r[16];
        float dp = 0.0f;
        if (j < n_ring) {
            const int slot = (ring_start + j) % swa_window;
            const __half2* k2 = reinterpret_cast<const __half2*>(mtp_ring + (size_t)slot * head_dim);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 kf = __half22float2(__ldg(k2 + u * 32 + lane));
                k_r[2 * u]     = kf.x;
                k_r[2 * u + 1] = kf.y;
                dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
            }
        } else {
            const int bj = j - n_ring;
            const float2* k2 = reinterpret_cast<const float2*>(kv_blk_f32 + (size_t)bj * head_dim);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 kf = __ldg(k2 + u * 32 + lane);
                k_r[2 * u]     = kf.x;
                k_r[2 * u + 1] = kf.y;
                dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
            }
        }
        const float score = warp_reduce_sum(dp) * kq_scale;
        const float m_new = fmaxf(m, score);
        const float exp_m = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float exp_s = expf(score - m_new);
        l = l * exp_m + exp_s;
        m = m_new;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc[d] = acc[d] * exp_m + k_r[d] * exp_s;
        }
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int d = (u * 32 + lane) * 2;
        s_acc[warp][d]     = acc[2 * u];
        s_acc[warp][d + 1] = acc[2 * u + 1];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float m_g = s_m[0];
        for (int w = 1; w < n_warps; ++w) m_g = fmaxf(m_g, s_m[w]);
        float l_tot = 0.0f;
        for (int w = 0; w < 8; ++w) {
            const float e = (w < n_warps && s_l[w] > 0.0f) ? expf(s_m[w] - m_g) : 0.0f;
            s_ew[w] = e;
            l_tot += (w < n_warps) ? (e * s_l[w]) : 0.0f;
        }
        s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();
    const float inv_l = s_inv_l;

    float* out_ptr = out + ((size_t)t * n_head + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = 0.0f;
        for (int w = 0; w < n_warps; ++w) v += s_ew[w] * s_acc[w][d];
        out_ptr[d] = v * inv_l;
    }
}

__device__ __forceinline__ float warp_reduce_sum8(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ int apply_sign4_i8_v2(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 255u;
    return (int)((g ^ mask) + ones);
}

__device__ __forceinline__ int dp8_iq2_s7(uint2 gv, uint32_t s7, int2 q8, int acc) {
    const uint32_t s_lo = s7 & 0x0fu;
    const uint32_t s_hi = (s7 >> 4) | ((0x34cb0u >> ((s7 ^ (s7 >> 4)) & 15u)) & 8u);
    return __dp4a(apply_sign4_i8_v2(gv.x, s_lo), q8.x,
           __dp4a(apply_sign4_i8_v2(gv.y, s_hi), q8.y, acc));
}

__device__ __forceinline__ void iq1m_soa16_v2_dp32_row(
    int R,
    const uint4 qs4, const uint2 qh4, const uint32_t sc24,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const int sq0, const int sq1, const int sq2, const int sq3,
    const float dw, const float dy, float& acc
) {
    const int qs_sh  = R * 8;
    const int qh_sh0 = R * 4;
    const int qh_sh1 = 16 + R * 4;
    const uint32_t sgn0 = 8u << qh_sh0;
    const uint32_t sgn1 = 8u << qh_sh1;

    int dp_lo = ((qh4.x & sgn0) ? -sq0 : sq0) + ((qh4.x & sgn1) ? -sq1 : sq1);
    {
        const uint32_t i0 = ((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8);
        const uint2 g0 = s_grid[i0];
        dp_lo = __dp4a((int)g0.x, q8_0.x, __dp4a((int)g0.y, q8_0.y, dp_lo));
    }
    {
        const uint32_t i1 = ((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8);
        const uint2 g1 = s_grid[i1];
        dp_lo = __dp4a((int)g1.x, q8_1.x, __dp4a((int)g1.y, q8_1.y, dp_lo));
    }
    int dp_hi = ((qh4.y & sgn0) ? -sq2 : sq2) + ((qh4.y & sgn1) ? -sq3 : sq3);
    {
        const uint32_t i2 = ((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8);
        const uint2 g2 = s_grid[i2];
        dp_hi = __dp4a((int)g2.x, q8_2.x, __dp4a((int)g2.y, q8_2.y, dp_hi));
    }
    {
        const uint32_t i3 = ((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8);
        const uint2 g3 = s_grid[i3];
        dp_hi = __dp4a((int)g3.x, q8_3.x, __dp4a((int)g3.y, q8_3.y, dp_hi));
    }
    const int ls_lo = (int)((((sc24 >> (R * 6)) & 7u) << 1) | 1u);
    const int ls_hi = (int)((((sc24 >> (R * 6 + 3)) & 7u) << 1) | 1u);
    const float dwy = dw * dy;
    acc = fmaf(dwy, (float)(ls_lo * dp_lo), acc);
    acc = fmaf(dwy, (float)(ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq1m_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g, int sc_w0, int sc_w1, int sc_bsh,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const int sq0, const int sq1, const int sq2, const int sq3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(blk_base + 512) + lane);
    const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(blk_base + 768) + g);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(blk_base + 800 + g * 24);
    const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq1m_soa16_v2_dp32_row(0, qs4, qh4, sc24, s_grid, q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dw01.x, dy, a0);
    iq1m_soa16_v2_dp32_row(1, qs4, qh4, sc24, s_grid, q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dw01.y, dy, a1);
    iq1m_soa16_v2_dp32_row(2, qs4, qh4, sc24, s_grid, q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dw23.x, dy, a2);
    iq1m_soa16_v2_dp32_row(3, qs4, qh4, sc24, s_grid, q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq2xxs_soa16_v2_dp32_row(
    int R,
    const uint4 qs4, const uint32_t a1,
    cudaTextureObject_t tex_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int qs_sh = R * 8;
    int dp = dp8_iq2_s7(tex1Dfetch<uint2>(tex_grid, (int)((qs4.x >> qs_sh) & 0xffu)), a1 & 127u, q8_0, 0);
    dp = dp8_iq2_s7(tex1Dfetch<uint2>(tex_grid, (int)((qs4.y >> qs_sh) & 0xffu)), (a1 >> 7) & 127u, q8_1, dp);
    dp = dp8_iq2_s7(tex1Dfetch<uint2>(tex_grid, (int)((qs4.z >> qs_sh) & 0xffu)), (a1 >> 14) & 127u, q8_2, dp);
    dp = dp8_iq2_s7(tex1Dfetch<uint2>(tex_grid, (int)((qs4.w >> qs_sh) & 0xffu)), (a1 >> 21) & 127u, q8_3, dp);
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq2xxs_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g,
    cudaTextureObject_t tex_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(blk_base + 512) + lane);
    const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(blk_base + 1024) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq2xxs_soa16_v2_dp32_row(0, qs4, a4.x, tex_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq2xxs_soa16_v2_dp32_row(1, qs4, a4.y, tex_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq2xxs_soa16_v2_dp32_row(2, qs4, a4.z, tex_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq2xxs_soa16_v2_dp32_row(3, qs4, a4.w, tex_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq2xs_soa16_v2_dp32_row(
    int R,
    const uint4 qs_lo, const uint4 qs_hi, const uint32_t sc4,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int q_sh = (R & 1) * 16;
    const uint32_t q0 = (((R < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
    const uint32_t q1 = (((R < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
    const uint32_t q2 = (((R < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
    const uint32_t q3 = (((R < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
    int dp_lo = dp8_iq2_s7(s_grid[q0 & 511u], q0 >> 9, q8_0, 0);
    dp_lo = dp8_iq2_s7(s_grid[q1 & 511u], q1 >> 9, q8_1, dp_lo);
    int dp_hi = dp8_iq2_s7(s_grid[q2 & 511u], q2 >> 9, q8_2, 0);
    dp_hi = dp8_iq2_s7(s_grid[q3 & 511u], q3 >> 9, q8_3, dp_hi);
    const uint32_t sc_b = (sc4 >> (R * 8)) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);
    const float dwy = dw * dy;
    acc = fmaf(dwy, (float)(ls_lo * dp_lo), acc);
    acc = fmaf(dwy, (float)(ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq2xs_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(blk_base + 512) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(blk_base + 1024) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(blk_base + 1152) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq2xs_soa16_v2_dp32_row(0, qs_lo, qs_hi, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq2xs_soa16_v2_dp32_row(1, qs_lo, qs_hi, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq2xs_soa16_v2_dp32_row(2, qs_lo, qs_hi, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq2xs_soa16_v2_dp32_row(3, qs_lo, qs_hi, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}


}
