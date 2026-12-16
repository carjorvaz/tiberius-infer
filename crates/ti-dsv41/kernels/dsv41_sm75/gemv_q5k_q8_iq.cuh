
template <int MT>
__device__ __forceinline__ void gemv_q5_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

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
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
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
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__global__ void k_gemv_q5_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q5_k_q8_1_impl<1>(W, X_q8_1, Y, n, N, K); break;
        case 2: gemv_q5_k_q8_1_impl<2>(W, X_q8_1, Y, n, N, K); break;
        case 3: gemv_q5_k_q8_1_impl<3>(W, X_q8_1, Y, n, N, K); break;
        case 4: gemv_q5_k_q8_1_impl<4>(W, X_q8_1, Y, n, N, K); break;
        case 5: gemv_q5_k_q8_1_impl<5>(W, X_q8_1, Y, n, N, K); break;
        case 6: gemv_q5_k_q8_1_impl<6>(W, X_q8_1, Y, n, N, K); break;
        case 7: gemv_q5_k_q8_1_impl<7>(W, X_q8_1, Y, n, N, K); break;
        case 8: gemv_q5_k_q8_1_impl<8>(W, X_q8_1, Y, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_q5_k_q8_1_m1_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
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

        {
            const float d = __half2float(__ushort_as_half((uint16_t)(hdr0.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr0.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr0.y, hdr0.z, hdr0.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr0.y, hdr0.z, hdr0.w, &sc1, &m1);
            const int q5_lo = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc0 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) acc0 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
        {
            const float d = __half2float(__ushort_as_half((uint16_t)(hdr1.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr1.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr1.y, hdr1.z, hdr1.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr1.y, hdr1.z, hdr1.w, &sc1, &m1);
            const int q5_lo = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc1 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) acc1 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = acc0;
        if (has1) Y[n0 + 1] = acc1;
    }
}

__global__ void k_gemv_q5_k_q8_1_m1_2rows_halfk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][2][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair_in_blk = warp >> 1;
    const int w_in_pair = warp & 1;
    const int n0 = (blockIdx.x * 2 + pair_in_blk) * 2;
    const bool has0 = n0 < N;
    const bool has1 = (n0 + 1) < N;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (has0) {
        const int nb = K >> 8;
        const int half_nb = nb >> 1;
        const int b_start = (w_in_pair == 0) ? 0 : half_nb;
        const int b_end   = (w_in_pair == 0) ? half_nb : nb;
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

            {
                const float d = __half2float(__ushort_as_half((uint16_t)(hdr0.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr0.x >> 16)));
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_u32(sb_lo, hdr0.y, hdr0.z, hdr0.w, &sc0, &m0);
                get_scale_min_k4_u32(sb_hi, hdr0.y, hdr0.z, hdr0.w, &sc1, &m1);
                const int q5_lo = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j))     & 0x01010101u) << 4));
                const int q5_hi = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));
                const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
                const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
                acc0 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
                if (q8_off == 0) acc0 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
            {
                const float d = __half2float(__ushort_as_half((uint16_t)(hdr1.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr1.x >> 16)));
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_u32(sb_lo, hdr1.y, hdr1.z, hdr1.w, &sc0, &m0);
                get_scale_min_k4_u32(sb_hi, hdr1.y, hdr1.z, hdr1.w, &sc1, &m1);
                const int q5_lo = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j))     & 0x01010101u) << 4));
                const int q5_hi = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));
                const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
                const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
                acc1 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
                if (q8_off == 0) acc1 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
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
        Y[n0] = smem[pair_in_blk][0][0] + smem[pair_in_blk][1][0];
        if (has1) Y[n0 + 1] = smem[pair_in_blk][0][1] + smem[pair_in_blk][1][1];
    }
}

__global__ void k_q5_k_gate_up_swiglu_m1(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ out,
    int N, int K, float clamp
) {
    __shared__ float smem[2][2][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 1;
    const int w_in_row = warp & 1;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (n < N) {
        const int nb = K >> 8;
        const int half_nb = nb >> 1;
        const int b_start = (w_in_row == 0) ? 0 : half_nb;
        const int b_end   = (w_in_row == 0) ? half_nb : nb;
        const size_t row_bytes = (size_t)nb * 176;
        const uint8_t* wg_row = Wg + (size_t)n * row_bytes;
        const uint8_t* wu_row = Wu + (size_t)n * row_bytes;
        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

        const int j = lane >> 3;
        const int q8_off = lane & 7;
        const int sb_lo = 2 * j;
        const int sb_hi = 2 * j + 1;

        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blkg = wg_row + (size_t)b * 176;
            const uint8_t* blku = wu_row + (size_t)b * 176;
            const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

            const uint4 hdrg = __ldg(reinterpret_cast<const uint4*>(blkg));
            const uint32_t qsg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 48) + lane);
            const uint32_t qhg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 16) + q8_off);

            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            {
                const float d = __half2float(__ushort_as_half((uint16_t)(hdrg.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdrg.x >> 16)));
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_u32(sb_lo, hdrg.y, hdrg.z, hdrg.w, &sc0, &m0);
                get_scale_min_k4_u32(sb_hi, hdrg.y, hdrg.z, hdrg.w, &sc1, &m1);
                const int q5_lo = (int)((qsg & 0x0f0f0f0fu) | (((qhg >> (2 * j))     & 0x01010101u) << 4));
                const int q5_hi = (int)(((qsg >> 4) & 0x0f0f0f0fu) | (((qhg >> (2 * j + 1)) & 0x01010101u) << 4));
                const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
                const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
                acc_g += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
                if (q8_off == 0) acc_g -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
            const uint4 hdru = __ldg(reinterpret_cast<const uint4*>(blku));
            const uint32_t qsu = __ldg(reinterpret_cast<const uint32_t*>(blku + 48) + lane);
            const uint32_t qhu = __ldg(reinterpret_cast<const uint32_t*>(blku + 16) + q8_off);
            {
                const float d = __half2float(__ushort_as_half((uint16_t)(hdru.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdru.x >> 16)));
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_u32(sb_lo, hdru.y, hdru.z, hdru.w, &sc0, &m0);
                get_scale_min_k4_u32(sb_hi, hdru.y, hdru.z, hdru.w, &sc1, &m1);
                const int q5_lo = (int)((qsu & 0x0f0f0f0fu) | (((qhu >> (2 * j))     & 0x01010101u) << 4));
                const int q5_hi = (int)(((qsu >> 4) & 0x0f0f0f0fu) | (((qhu >> (2 * j + 1)) & 0x01010101u) << 4));
                const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
                const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
                acc_u += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
                if (q8_off == 0) acc_u -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
    }
    if (lane == 0) {
        smem[row_in_blk][w_in_row][0] = acc_g;
        smem[row_in_blk][w_in_row][1] = acc_u;
    }
    __syncthreads();
    if (w_in_row == 0 && lane == 0 && n < N) {
        const float g = smem[row_in_blk][0][0] + smem[row_in_blk][1][0];
        const float u = smem[row_in_blk][0][1] + smem[row_in_blk][1][1];
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        out[n] = silu * uc;
    }
}

__global__ void k_q5_k_gate_up_swiglu_q8_mt(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int M, int N, int K, float clamp
) {
    __shared__ float s_mid[4][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk32 = blockIdx.x;
    const int m0 = blockIdx.y * 4;
    const int m_cnt = min(4, M - m0);
    if (m_cnt <= 0) return;

    const int n0 = blk32 * 32 + warp * 2;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const int nb32_out = N >> 5;
    const size_t row_bytes = (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1) + (size_t)m0 * nb32;

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int n = n0 + r;
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (n < N) {
            const uint8_t* wg_row = Wg + (size_t)n * row_bytes;
            const uint8_t* wu_row = Wu + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blkg = wg_row + (size_t)b * 176;
                const uint8_t* blku = wu_row + (size_t)b * 176;

                const uint4 hdrg = __ldg(reinterpret_cast<const uint4*>(blkg));
                const uint32_t qsg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 48) + lane);
                const uint32_t qhg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 16) + q8_off);
                const float dg = __half2float(__ushort_as_half((uint16_t)(hdrg.x & 0xffffu)));
                const float dmg = __half2float(__ushort_as_half((uint16_t)(hdrg.x >> 16)));
                uint8_t scg0, mg0, scg1, mg1;
                get_scale_min_k4_u32(sb_lo, hdrg.y, hdrg.z, hdrg.w, &scg0, &mg0);
                get_scale_min_k4_u32(sb_hi, hdrg.y, hdrg.z, hdrg.w, &scg1, &mg1);
                const int q5g_lo = (int)((qsg & 0x0f0f0f0fu) | (((qhg >> (2 * j))     & 0x01010101u) << 4));
                const int q5g_hi = (int)(((qsg >> 4) & 0x0f0f0f0fu) | (((qhg >> (2 * j + 1)) & 0x01010101u) << 4));

                const uint4 hdru = __ldg(reinterpret_cast<const uint4*>(blku));
                const uint32_t qsu = __ldg(reinterpret_cast<const uint32_t*>(blku + 48) + lane);
                const uint32_t qhu = __ldg(reinterpret_cast<const uint32_t*>(blku + 16) + q8_off);
                const float du = __half2float(__ushort_as_half((uint16_t)(hdru.x & 0xffffu)));
                const float dmu = __half2float(__ushort_as_half((uint16_t)(hdru.x >> 16)));
                uint8_t scu0, mu0, scu1, mu1;
                get_scale_min_k4_u32(sb_lo, hdru.y, hdru.z, hdru.w, &scu0, &mu0);
                get_scale_min_k4_u32(sb_hi, hdru.y, hdru.z, hdru.w, &scu1, &mu1);
                const int q5u_lo = (int)((qsu & 0x0f0f0f0fu) | (((qhu >> (2 * j))     & 0x01010101u) << 4));
                const int q5u_hi = (int)(((qsu >> 4) & 0x0f0f0f0fu) | (((qhu >> (2 * j + 1)) & 0x01010101u) << 4));

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
                        const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
                        const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
                        const float2 ds_lo = __ldg(&y_lo->ds);
                        const float2 ds_hi = __ldg(&y_hi->ds);
                        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
                        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

                        ag[m] += dg * ((float)scg0 * ds_lo.x * (float)__dp4a(q5g_lo, q8_lo, 0)
                                     + (float)scg1 * ds_hi.x * (float)__dp4a(q5g_hi, q8_hi, 0));
                        au[m] += du * ((float)scu0 * ds_lo.x * (float)__dp4a(q5u_lo, q8_lo, 0)
                                     + (float)scu1 * ds_hi.x * (float)__dp4a(q5u_hi, q8_hi, 0));
                        if (q8_off == 0) {
                            ag[m] -= dmg * ((float)mg0 * ds_lo.y + (float)mg1 * ds_hi.y);
                            au[m] -= dmu * ((float)mu0 * ds_lo.y + (float)mu1 * ds_hi.y);
                        }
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
                    s_mid[m][warp * 2 + r] = (n < N) ? (silu * uc) : 0.0f;
                }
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
            + (size_t)(m0 + warp) * nb32_out + blk32;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
    }
}

__global__ void k_gemv_q5_k_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int nb = K >> 8;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc = 0.0f;
    #pragma unroll 2
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

        const uint4 hdr = (lane == 0) ? __ldg(reinterpret_cast<const uint4*>(blk)) : make_uint4(0, 0, 0, 0);
        const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + lane);
        const uint32_t qh_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + q8_off);
        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        const uint32_t h0 = __shfl_sync(0xffffffffu, hdr.x, 0);
        const uint32_t s0 = __shfl_sync(0xffffffffu, hdr.y, 0);
        const uint32_t s1 = __shfl_sync(0xffffffffu, hdr.z, 0);
        const uint32_t s2 = __shfl_sync(0xffffffffu, hdr.w, 0);
        const float d = __half2float(__ushort_as_half((uint16_t)(h0 & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t)(h0 >> 16)));
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_u32(sb_lo, s0, s1, s2, &sc0, &m0);
        get_scale_min_k4_u32(sb_hi, s0, s1, s2, &sc1, &m1);

        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));
        const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
        const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
        acc += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
        if (q8_off == 0) {
            acc -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[n] = acc;
    }
}

__global__ void k_gemv_q5_k_q8_1_m1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 1;
    const int w_in_row = warp & 1;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc = 0.0f;
    if (n < N) {
        const int nb = K >> 8;
        const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

        const int j = lane >> 3;
        const int q8_off = lane & 7;
        const int sb_lo = 2 * j;
        const int sb_hi = 2 * j + 1;

        #pragma unroll 2
        for (int b = w_in_row; b < nb; b += 2) {
            const uint8_t* blk = w_row + (size_t)b * 176;
            const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + lane);
            const uint32_t qh_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + q8_off);
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const float d = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr.y, hdr.z, hdr.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr.y, hdr.z, hdr.w, &sc1, &m1);

            const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) {
                acc -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
        }
        acc = warp_reduce_sum(acc);
    }
    if (lane == 0) {
        smem[row_in_blk][w_in_row] = acc;
    }
    __syncthreads();
    if (w_in_row == 0 && lane == 0 && n < N) {
        Y[n] = smem[row_in_blk][0] + smem[row_in_blk][1];
    }
}

}

template <int MT>
__device__ __forceinline__ void gemv_q5_k_q8_1_splitk_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    float (&smem)[8][4],
    int n, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = warp; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        float d_sc0, d_sc1, dm_m0, dm_m1;
        q5k_unpack_scales_fast(hdr, j, &d_sc0, &d_sc1, &dm_m0, &dm_m1);

        const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + lane);
        const uint32_t qh_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + q8_off);
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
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
        if (lane == 0) smem[m][warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (lane < 4) ? smem[m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q5_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out_idx, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out_idx / out_per_group;
    const int row_in_g = out_idx - g * out_per_group;
    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row = W + ((size_t)g * out_per_group + row_in_g) * row_bytes;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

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
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + ((size_t)m * n_groups + g) * nb32;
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
            Y[(size_t)m * total_out + out_idx] = v;
        }
    }
}

extern "C" {

__global__ void k_gemv_q5_k_q8_1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[8][4];
    const int n = blockIdx.x;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q5_k_q8_1_splitk_impl<1>(W, X_q8_1, Y, smem, n, N, K); break;
        case 2: gemv_q5_k_q8_1_splitk_impl<2>(W, X_q8_1, Y, smem, n, N, K); break;
        case 3: gemv_q5_k_q8_1_splitk_impl<3>(W, X_q8_1, Y, smem, n, N, K); break;
        case 4: gemv_q5_k_q8_1_splitk_impl<4>(W, X_q8_1, Y, smem, n, N, K); break;
        case 5: gemv_q5_k_q8_1_splitk_impl<5>(W, X_q8_1, Y, smem, n, N, K); break;
        case 6: gemv_q5_k_q8_1_splitk_impl<6>(W, X_q8_1, Y, smem, n, N, K); break;
        case 7: gemv_q5_k_q8_1_splitk_impl<7>(W, X_q8_1, Y, smem, n, N, K); break;
        case 8: gemv_q5_k_q8_1_splitk_impl<8>(W, X_q8_1, Y, smem, n, N, K); break;
        default: break;
    }
}

__global__ void k_grouped_gemv_q5_k_q8_1(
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
        case 1: grouped_gemv_q5_k_q8_1_impl<1>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 2: grouped_gemv_q5_k_q8_1_impl<2>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q5_k_q8_1_impl<3>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q5_k_q8_1_impl<4>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q5_k_q8_1_impl<5>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 6: grouped_gemv_q5_k_q8_1_impl<6>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 7: grouped_gemv_q5_k_q8_1_impl<7>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 8: grouped_gemv_q5_k_q8_1_impl<8>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

__global__ void k_grouped_gemv_q5_k_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pairs_per_group = (out_per_group + 1) >> 1;
    const int pair_idx = blockIdx.x * 4 + warp;
    if (pair_idx >= n_groups * pairs_per_group) return;

    const int g = pair_idx / pairs_per_group;
    const int row0_in_g = (pair_idx - g * pairs_per_group) * 2;
    const bool has1 = (row0_in_g + 1) < out_per_group;
    const int out_idx0 = g * out_per_group + row0_in_g;

    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)out_idx0 * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1) + (size_t)g * nb32;

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const block_q8_1_dsv* y_lo = y_row + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_row + b * 8 + sb_hi;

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

        {
            const float d = __half2float(__ushort_as_half((uint16_t)(hdr0.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr0.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr0.y, hdr0.z, hdr0.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr0.y, hdr0.z, hdr0.w, &sc1, &m1);
            const int q5_lo = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc0 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) acc0 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
        {
            const float d = __half2float(__ushort_as_half((uint16_t)(hdr1.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr1.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr1.y, hdr1.z, hdr1.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr1.y, hdr1.z, hdr1.w, &sc1, &m1);
            const int q5_lo = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc1 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) acc1 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[out_idx0] = acc0;
        if (has1) Y[out_idx0 + 1] = acc1;
    }
}

}

template <int MT>
__device__ __forceinline__ void gemv_q8_0_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t w_lo = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + q_off * 4));
        const uint16_t w_hi = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + q_off * 4));
        const int w4 = (int)(((uint32_t)w_lo) | (((uint32_t)w_hi) << 16));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float d_y = __ldg(&yb->ds.x);
            const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
            acc[m] = fmaf(d_w * d_y, (float)__dp4a(w4, y4, 0), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__global__ void k_gemv_q8_0_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q8_0_q8_1_impl<1>(W, X_q8_1, Y, n, N, K); break;
        case 2: gemv_q8_0_q8_1_impl<2>(W, X_q8_1, Y, n, N, K); break;
        case 3: gemv_q8_0_q8_1_impl<3>(W, X_q8_1, Y, n, N, K); break;
        case 4: gemv_q8_0_q8_1_impl<4>(W, X_q8_1, Y, n, N, K); break;
        case 5: gemv_q8_0_q8_1_impl<5>(W, X_q8_1, Y, n, N, K); break;
        case 6: gemv_q8_0_q8_1_impl<6>(W, X_q8_1, Y, n, N, K); break;
        case 7: gemv_q8_0_q8_1_impl<7>(W, X_q8_1, Y, n, N, K); break;
        case 8: gemv_q8_0_q8_1_impl<8>(W, X_q8_1, Y, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_q8_0_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc = 0.0f;
    #pragma unroll 2
    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t w_lo = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + q_off * 4));
        const uint16_t w_hi = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + q_off * 4));
        const int w4 = (int)(((uint32_t)w_lo) | (((uint32_t)w_hi) << 16));
        const block_q8_1_dsv* yb = y_base + b;
        const float d_y = __ldg(&yb->ds.x);
        const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
        acc += d_w * d_y * (float)__dp4a(w4, y4, 0);
    }
    const float v = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[n] = v;
    }
}

__global__ void k_gemv_q8_0_q8_1_m1_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 34;
    const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 34;
        const uint8_t* blk1 = w_row1 + (size_t)b * 34;
        const block_q8_1_dsv* yb = y_base + b;
        const float d_y = __ldg(&yb->ds.x);
        const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);

        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(blk0)));
        const uint16_t lo0 = __ldg(reinterpret_cast<const uint16_t*>(blk0 + 2 + q_off * 4));
        const uint16_t hi0 = __ldg(reinterpret_cast<const uint16_t*>(blk0 + 4 + q_off * 4));
        const int w4_0 = (int)(((uint32_t)lo0) | (((uint32_t)hi0) << 16));
        acc0 += dw0 * d_y * (float)__dp4a(w4_0, y4, 0);

        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(blk1)));
        const uint16_t lo1 = __ldg(reinterpret_cast<const uint16_t*>(blk1 + 2 + q_off * 4));
        const uint16_t hi1 = __ldg(reinterpret_cast<const uint16_t*>(blk1 + 4 + q_off * 4));
        const int w4_1 = (int)(((uint32_t)lo1) | (((uint32_t)hi1) << 16));
        acc1 += dw1 * d_y * (float)__dp4a(w4_1, y4, 0);
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void k_gemv_q8_0_q8_1_m1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    if (n >= N) return;

    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc = 0.0f;
    for (int b = warp * 4 + b_off; b < nb; b += 16) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t w_lo = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + q_off * 4));
        const uint16_t w_hi = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + q_off * 4));
        const int w4 = (int)(((uint32_t)w_lo) | (((uint32_t)w_hi) << 16));
        const block_q8_1_dsv* yb = y_base + b;
        const float d_y = __ldg(&yb->ds.x);
        const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
        acc += d_w * d_y * (float)__dp4a(w4, y4, 0);
    }
    const float v = warp_reduce_sum(acc);
    if (lane == 0) smem[warp] = v;
    __syncthreads();

    if (warp == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (lane == 0) Y[n] = s;
    }
}

}

template <int MT>
__device__ __forceinline__ void gemv_q8_0_q8_1_splitk_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    float (&smem)[8][4],
    int n, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = warp * 4 + b_off; b < nb; b += 16) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t w_lo = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + q_off * 4));
        const uint16_t w_hi = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + q_off * 4));
        const int w4 = (int)(((uint32_t)w_lo) | (((uint32_t)w_hi) << 16));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float d_y = __ldg(&yb->ds.x);
            const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
            acc[m] = fmaf(d_w * d_y, (float)__dp4a(w4, y4, 0), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (lane < 4) ? smem[m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

template <int MT>
__device__ __forceinline__ void gemv_iq2_xxs_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_lo,
    const uint32_t* s_hi,
    const uint8_t* s_ksigns,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 66;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 66;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint8_t gidx = __ldg(blk + g_off);
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + a1_off);
        const uint32_t aux1 = ((uint32_t)__ldg(p16)) | (((uint32_t)__ldg(p16 + 1)) << 16);
        const uint8_t signs = s_ksigns[(aux1 >> sign_shift) & 127u];
        const float d_w_ls = d_w * (float)(int)(2u * (aux1 >> 28) + 1u);

        const int w_lo = apply_sign4_i8(s_lo[gidx], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_hi[gidx], (signs >> 4) & 0x0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(d_w_ls * d_y, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void gemv_iq2_xs_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_lo,
    const uint32_t* s_hi,
    const uint8_t* s_ksigns,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 74;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 74;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t q = __ldg(reinterpret_cast<const uint16_t*>(blk + 2) + lane);
        const uint32_t gidx = q & 511u;
        const uint8_t signs = s_ksigns[q >> 9];
        const uint8_t sc_b = __ldg(blk + 66 + ib32);
        const float d_w_ls = d_w * (float)(int)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);

        const int w_lo = apply_sign4_i8(s_lo[gidx], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_hi[gidx], (signs >> 4) & 0x0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(d_w_ls * d_y, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__global__ void k_gemv_q8_0_q8_1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[8][4];
    const int n = blockIdx.x;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q8_0_q8_1_splitk_impl<1>(W, X_q8_1, Y, smem, n, N, K); break;
        case 2: gemv_q8_0_q8_1_splitk_impl<2>(W, X_q8_1, Y, smem, n, N, K); break;
        case 3: gemv_q8_0_q8_1_splitk_impl<3>(W, X_q8_1, Y, smem, n, N, K); break;
        case 4: gemv_q8_0_q8_1_splitk_impl<4>(W, X_q8_1, Y, smem, n, N, K); break;
        case 5: gemv_q8_0_q8_1_splitk_impl<5>(W, X_q8_1, Y, smem, n, N, K); break;
        case 6: gemv_q8_0_q8_1_splitk_impl<6>(W, X_q8_1, Y, smem, n, N, K); break;
        case 7: gemv_q8_0_q8_1_splitk_impl<7>(W, X_q8_1, Y, smem, n, N, K); break;
        case 8: gemv_q8_0_q8_1_splitk_impl<8>(W, X_q8_1, Y, smem, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_iq2_xxs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xxs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int M, int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    __shared__ uint8_t s_ksigns[128];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq2_xxs_q8_1_impl<1>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 2: gemv_iq2_xxs_q8_1_impl<2>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 3: gemv_iq2_xxs_q8_1_impl<3>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 4: gemv_iq2_xxs_q8_1_impl<4>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 5: gemv_iq2_xxs_q8_1_impl<5>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 6: gemv_iq2_xxs_q8_1_impl<6>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 7: gemv_iq2_xxs_q8_1_impl<7>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 8: gemv_iq2_xxs_q8_1_impl<8>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_iq2_xs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int M, int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    __shared__ uint8_t s_ksigns[128];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq2_xs_q8_1_impl<1>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 2: gemv_iq2_xs_q8_1_impl<2>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 3: gemv_iq2_xs_q8_1_impl<3>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 4: gemv_iq2_xs_q8_1_impl<4>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 5: gemv_iq2_xs_q8_1_impl<5>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 6: gemv_iq2_xs_q8_1_impl<6>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 7: gemv_iq2_xs_q8_1_impl<7>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 8: gemv_iq2_xs_q8_1_impl<8>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        default: break;
    }
}

__device__ __forceinline__ uint32_t iq1m_scale8_u32(uint32_t g) {
    return (g << 3) & 0xf8f8f8f8u;
}

__device__ __forceinline__ int iq1m_g8_apply_delta(uint32_t g8, bool neg_delta) {
    const uint32_t pos = g8 | 0x01010101u;
    const uint32_t neg = (g8 ^ 0x0f0f0f0fu) + (((~g8) & 0x08080808u) * 30u);
    return (int)(neg_delta ? neg : pos);
}

__device__ __forceinline__ uint32_t q6k_load_u32_aligned2(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void q6k_load_w01(
    const uint8_t* blk,
    int half_idx, int ql_off, int sub, int is_hi_nib, int qh_sh,
    int* w0_out, int* w1_out
) {
    const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
    const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
    uint32_t ql0, ql1, qh0, qh1;
    if ((reinterpret_cast<uintptr_t>(blk) & 3u) == 0u) {
        ql0 = __ldg(reinterpret_cast<const uint32_t*>(ql));
        ql1 = __ldg(reinterpret_cast<const uint32_t*>(ql + 4));
        qh0 = __ldg(reinterpret_cast<const uint32_t*>(qh));
        qh1 = __ldg(reinterpret_cast<const uint32_t*>(qh + 4));
    } else {
        ql0 = q6k_load_u32_aligned2(ql);
        ql1 = q6k_load_u32_aligned2(ql + 4);
        qh0 = q6k_load_u32_aligned2(qh);
        qh1 = q6k_load_u32_aligned2(qh + 4);
    }
    const uint32_t u0 = ((is_hi_nib ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu)
        | (((qh0 >> qh_sh) & 0x03030303u) << 4);
    const uint32_t u1 = ((is_hi_nib ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu)
        | (((qh1 >> qh_sh) & 0x03030303u) << 4);
    *w0_out = (int)((u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u));
    *w1_out = (int)((u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u));
}

}

template <int MT>
__device__ __forceinline__ void gemv_q6_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 210;
    const block_q8_1_dsv* xb = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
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
        const uint32_t ql0 = q6k_load_u32_aligned2(ql);
        const uint32_t ql1 = q6k_load_u32_aligned2(ql + 4);
        const uint32_t qh0 = q6k_load_u32_aligned2(qh);
        const uint32_t qh1 = q6k_load_u32_aligned2(qh + 4);
        const uint32_t u0 = ((is_hi_nib ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu)
            | (((qh0 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u1 = ((is_hi_nib ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu)
            | (((qh1 >> qh_sh) & 0x03030303u) << 4);
        const int w0 = (int)((u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u));
        const int w1 = (int)((u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q6_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out_idx, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out_idx / out_per_group;
    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;
    const uint8_t* wr = W + (size_t)out_idx * (size_t)nb * 210;
    const block_q8_1_dsv* xb = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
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
        const uint32_t ql0 = q6k_load_u32_aligned2(ql);
        const uint32_t ql1 = q6k_load_u32_aligned2(ql + 4);
        const uint32_t qh0 = q6k_load_u32_aligned2(qh);
        const uint32_t qh1 = q6k_load_u32_aligned2(qh + 4);
        const uint32_t u0 = ((is_hi_nib ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu)
            | (((qh0 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u1 = ((is_hi_nib ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu)
            | (((qh1 >> qh_sh) & 0x03030303u) << 4);
        const int w0 = (int)((u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u));
        const int w1 = (int)((u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = xb + ((size_t)m * n_groups + g) * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * total_out + out_idx] = v;
    }
}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q8_0_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out_idx, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out_idx / out_per_group;
    const int nb = in_per_group >> 5;
    const uint8_t* w_row = W + (size_t)out_idx * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const int w4 = (int)q6k_load_u32_aligned2(blk + 2 + q_off * 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + ((size_t)m * n_groups + g) * nb + b;
            const float d_y = __ldg(&yb->ds.x);
            const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
            acc[m] = fmaf(d_w * d_y, (float)__dp4a(w4, y4, 0), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * total_out + out_idx] = v;
    }
}

template <int MT>
__device__ __forceinline__ void gemv_q6_k_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n0, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 210;
    const uint8_t* wr0 = W + (size_t)n0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_dsv* xb = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi_nib = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = wr0 + (size_t)b * 210;
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0 + 208)))
            * (float)(int8_t)__ldg(b0 + 192 + sc_idx);
        int w0a, w0b;
        q6k_load_w01(b0, half_idx, ql_off, sub, is_hi_nib, qh_sh, &w0a, &w0b);

        const uint8_t* b1 = wr1 + (size_t)b * 210;
        const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1 + 208)))
            * (float)(int8_t)__ldg(b1 + 192 + sc_idx);
        int w1a, w1b;
        q6k_load_w01(b1, half_idx, ql_off, sub, is_hi_nib, qh_sh, &w1a, &w1b);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const float dx = __ldg(&yb->ds.x);
            acc0[m] = fmaf(d0 * dx, (float)__dp4a(w0a, q8.x, __dp4a(w0b, q8.y, 0)), acc0[m]);
            acc1[m] = fmaf(d1 * dx, (float)__dp4a(w1a, q8.x, __dp4a(w1b, q8.y, 0)), acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n0] = v0;
            if (has1) Y[(size_t)m * N + n0 + 1] = v1;
        }
    }
}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q6_k_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int g, int out_idx0, bool has1, int total_out, int n_groups, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;
    const size_t row_bytes = (size_t)nb * 210;
    const uint8_t* wr0 = W + (size_t)out_idx0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_dsv* xb = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi_nib = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = wr0 + (size_t)b * 210;
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0 + 208)))
            * (float)(int8_t)__ldg(b0 + 192 + sc_idx);
        int w0a, w0b;
        q6k_load_w01(b0, half_idx, ql_off, sub, is_hi_nib, qh_sh, &w0a, &w0b);

        const uint8_t* b1 = wr1 + (size_t)b * 210;
        const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1 + 208)))
            * (float)(int8_t)__ldg(b1 + 192 + sc_idx);
        int w1a, w1b;
        q6k_load_w01(b1, half_idx, ql_off, sub, is_hi_nib, qh_sh, &w1a, &w1b);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = xb + ((size_t)m * n_groups + g) * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const float dx = __ldg(&yb->ds.x);
            acc0[m] = fmaf(d0 * dx, (float)__dp4a(w0a, q8.x, __dp4a(w0b, q8.y, 0)), acc0[m]);
            acc1[m] = fmaf(d1 * dx, (float)__dp4a(w1a, q8.x, __dp4a(w1b, q8.y, 0)), acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * total_out + out_idx0] = v0;
            if (has1) Y[(size_t)m * total_out + out_idx0 + 1] = v1;
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 4) k_gemv_q6_k_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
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
    const block_q8_1_dsv* xb = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi_nib = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q8_1_dsv* yb = xb + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float dx = __ldg(&yb->ds.x);

        const uint8_t* b0 = wr0 + (size_t)b * 210;
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0 + 208)))
            * (float)(int8_t)__ldg(b0 + 192 + sc_idx);
        const uint8_t* ql0p = b0 + half_idx * 64 + ql_off + sub * 8;
        const uint8_t* qh0p = b0 + 128 + half_idx * 32 + sub * 8;
        const uint32_t ql0a = q6k_load_u32_aligned2(ql0p);
        const uint32_t ql0b = q6k_load_u32_aligned2(ql0p + 4);
        const uint32_t qh0a = q6k_load_u32_aligned2(qh0p);
        const uint32_t qh0b = q6k_load_u32_aligned2(qh0p + 4);
        const uint32_t u0a = ((is_hi_nib ? (ql0a >> 4) : ql0a) & 0x0f0f0f0fu)
            | (((qh0a >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u0b = ((is_hi_nib ? (ql0b >> 4) : ql0b) & 0x0f0f0f0fu)
            | (((qh0b >> qh_sh) & 0x03030303u) << 4);
        const int w0a = (int)((u0a & 0x1f1f1f1fu) | (((~u0a & 0x20202020u) >> 5) * 0xe0u));
        const int w0b = (int)((u0b & 0x1f1f1f1fu) | (((~u0b & 0x20202020u) >> 5) * 0xe0u));
        acc0 = fmaf(d0 * dx, (float)__dp4a(w0a, q8.x, __dp4a(w0b, q8.y, 0)), acc0);

        if (has1) {
            const uint8_t* b1 = wr1 + (size_t)b * 210;
            const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1 + 208)))
                * (float)(int8_t)__ldg(b1 + 192 + sc_idx);
            const uint8_t* ql1p = b1 + half_idx * 64 + ql_off + sub * 8;
            const uint8_t* qh1p = b1 + 128 + half_idx * 32 + sub * 8;
            const uint32_t ql1a = q6k_load_u32_aligned2(ql1p);
            const uint32_t ql1b = q6k_load_u32_aligned2(ql1p + 4);
            const uint32_t qh1a = q6k_load_u32_aligned2(qh1p);
            const uint32_t qh1b = q6k_load_u32_aligned2(qh1p + 4);
            const uint32_t u1a = ((is_hi_nib ? (ql1a >> 4) : ql1a) & 0x0f0f0f0fu)
                | (((qh1a >> qh_sh) & 0x03030303u) << 4);
            const uint32_t u1b = ((is_hi_nib ? (ql1b >> 4) : ql1b) & 0x0f0f0f0fu)
                | (((qh1b >> qh_sh) & 0x03030303u) << 4);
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

__global__ void k_gemv_q6_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q6_k_q8_1_impl<1>(W, X_q8_1, Y, n, N, K); break;
        case 2: gemv_q6_k_q8_1_impl<2>(W, X_q8_1, Y, n, N, K); break;
        case 3: gemv_q6_k_q8_1_impl<3>(W, X_q8_1, Y, n, N, K); break;
        case 4: gemv_q6_k_q8_1_impl<4>(W, X_q8_1, Y, n, N, K); break;
        case 5: gemv_q6_k_q8_1_impl<5>(W, X_q8_1, Y, n, N, K); break;
        case 6: gemv_q6_k_q8_1_impl<6>(W, X_q8_1, Y, n, N, K); break;
        case 7: gemv_q6_k_q8_1_impl<7>(W, X_q8_1, Y, n, N, K); break;
        case 8: gemv_q6_k_q8_1_impl<8>(W, X_q8_1, Y, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_q6_k_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const int nb = K >> 8;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 210;
    const float* x_row = X + (size_t)m * K;
    const int is = lane >> 4;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const uint8_t* sc = blk + 192 + half * 8;
            const float* xb = x_row + b * 256 + half * 128;
            const uint8_t l0 = __ldg(ql + lane);
            const uint8_t l1 = __ldg(ql + lane + 32);
            const uint8_t hv = __ldg(qh + lane);
            const int q1 = (int)((l0 & 0x0fu) | (((hv >> 0) & 3u) << 4)) - 32;
            const int q2 = (int)((l1 & 0x0fu) | (((hv >> 2) & 3u) << 4)) - 32;
            const int q3 = (int)((l0 >> 4) | (((hv >> 4) & 3u) << 4)) - 32;
            const int q4 = (int)((l1 >> 4) | (((hv >> 6) & 3u) << 4)) - 32;
            const float s0 = (float)(int8_t)__ldg(sc + is);
            const float s1 = (float)(int8_t)__ldg(sc + is + 2);
            const float s2 = (float)(int8_t)__ldg(sc + is + 4);
            const float s3 = (float)(int8_t)__ldg(sc + is + 6);
            acc += d * (s0 * (float)q1 * __ldg(xb + lane)
                      + s1 * (float)q2 * __ldg(xb + lane + 32)
                      + s2 * (float)q3 * __ldg(xb + lane + 64)
                      + s3 * (float)q4 * __ldg(xb + lane + 96));
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_dequant_q6_k_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N, int K
) {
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

__global__ void k_grouped_gemv_q6_k_q8_1(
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
        case 1: grouped_gemv_q6_k_q8_1_impl<1>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 2: grouped_gemv_q6_k_q8_1_impl<2>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q6_k_q8_1_impl<3>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q6_k_q8_1_impl<4>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q6_k_q8_1_impl<5>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 6: grouped_gemv_q6_k_q8_1_impl<6>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 7: grouped_gemv_q6_k_q8_1_impl<7>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 8: grouped_gemv_q6_k_q8_1_impl<8>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

__global__ void k_grouped_gemv_q6_k_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx = blockIdx.x * 4 + warp;
    const int total_out = n_groups * out_per_group;
    const int m = blockIdx.y;
    if (out_idx >= total_out || m >= M) return;

    const int g = out_idx / out_per_group;
    const int nb = in_per_group >> 8;
    const uint8_t* w_row = W + (size_t)out_idx * (size_t)nb * 210;
    const float* x_row = X + ((size_t)m * n_groups + g) * in_per_group;
    const int is = lane >> 4;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const uint8_t* sc = blk + 192 + half * 8;
            const float* xb = x_row + b * 256 + half * 128;
            const uint8_t l0 = __ldg(ql + lane);
            const uint8_t l1 = __ldg(ql + lane + 32);
            const uint8_t hv = __ldg(qh + lane);
            const int q1 = (int)((l0 & 0x0fu) | (((hv >> 0) & 3u) << 4)) - 32;
            const int q2 = (int)((l1 & 0x0fu) | (((hv >> 2) & 3u) << 4)) - 32;
            const int q3 = (int)((l0 >> 4) | (((hv >> 4) & 3u) << 4)) - 32;
            const int q4 = (int)((l1 >> 4) | (((hv >> 6) & 3u) << 4)) - 32;
            const float s0 = (float)(int8_t)__ldg(sc + is);
            const float s1 = (float)(int8_t)__ldg(sc + is + 2);
            const float s2 = (float)(int8_t)__ldg(sc + is + 4);
            const float s3 = (float)(int8_t)__ldg(sc + is + 6);
            acc += d * (s0 * (float)q1 * __ldg(xb + lane)
                      + s1 * (float)q2 * __ldg(xb + lane + 32)
                      + s2 * (float)q3 * __ldg(xb + lane + 64)
                      + s3 * (float)q4 * __ldg(xb + lane + 96));
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * total_out + out_idx] = acc;
    }
}

__global__ void k_grouped_gemv_q8_0_q8_1(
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
        case 1: grouped_gemv_q8_0_q8_1_impl<1>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 2: grouped_gemv_q8_0_q8_1_impl<2>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q8_0_q8_1_impl<3>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q8_0_q8_1_impl<4>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q8_0_q8_1_impl<5>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 6: grouped_gemv_q8_0_q8_1_impl<6>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 7: grouped_gemv_q8_0_q8_1_impl<7>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 8: grouped_gemv_q8_0_q8_1_impl<8>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

__global__ void k_grouped_gemv_q8_0_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx = blockIdx.x * 4 + warp;
    const int total_out = n_groups * out_per_group;
    const int m = blockIdx.y;
    if (out_idx >= total_out || m >= M) return;

    const int g = out_idx / out_per_group;
    const int nb = in_per_group >> 5;
    const uint8_t* w_row = W + (size_t)out_idx * (size_t)nb * 34;
    const float* x_row = X + ((size_t)m * n_groups + g) * in_per_group;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const int8_t q = __ldg(reinterpret_cast<const int8_t*>(blk + 2 + lane));
        acc += (d * (float)q) * __ldg(x_row + b * 32 + lane);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * total_out + out_idx] = acc;
    }
}

__global__ void k_grouped_gemv_q8_0_soa_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx = blockIdx.x * 4 + warp;
    const int total_out = n_groups * out_per_group;
    const int m = blockIdx.y;
    if (out_idx >= total_out || m >= M) return;

    const int g = out_idx / out_per_group;
    const int row_in_g = out_idx - g * out_per_group;
    const int nb = in_per_group >> 5;
    const size_t n_blks_g = (size_t)out_per_group * (size_t)nb;
    const size_t grp_bytes = n_blks_g * 34;
    const uint8_t* wg = W + (size_t)g * grp_bytes;
    const int8_t* qs_row = reinterpret_cast<const int8_t*>(wg) + (size_t)row_in_g * (size_t)nb * 32;
    const __half* d_row = reinterpret_cast<const __half*>(wg + n_blks_g * 32) + (size_t)row_in_g * (size_t)nb;
    const float* x_row = X + ((size_t)m * n_groups + g) * in_per_group;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = __half2float(__ldg(d_row + b));
        const int8_t q = __ldg(qs_row + (size_t)b * 32 + lane);
        acc += (d * (float)q) * __ldg(x_row + b * 32 + lane);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * total_out + out_idx] = acc;
    }
}

__global__ void k_gemv_q6_k_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    switch (M) {
        case 1: gemv_q6_k_q8_1_mt_2rows_impl<1>(W, X_q8_1, Y, n0, N, K); break;
        case 2: gemv_q6_k_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, n0, N, K); break;
        case 3: gemv_q6_k_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, n0, N, K); break;
        case 4: gemv_q6_k_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, n0, N, K); break;
        case 5: gemv_q6_k_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, n0, N, K); break;
        case 6: gemv_q6_k_q8_1_mt_2rows_impl<6>(W, X_q8_1, Y, n0, N, K); break;
        case 7: gemv_q6_k_q8_1_mt_2rows_impl<7>(W, X_q8_1, Y, n0, N, K); break;
        case 8: gemv_q6_k_q8_1_mt_2rows_impl<8>(W, X_q8_1, Y, n0, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_q6_k_q8_1_m1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    if (n >= N) return;

    const int nb = K >> 8;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 210;
    const block_q8_1_dsv* xb = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi_nib = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    float acc = 0.0f;
    for (int b = warp; b < nb; b += 4) {
        const uint8_t* blk = wr + (size_t)b * 210;
        const float d_sc = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)))
            * (float)(int8_t)__ldg(blk + 192 + sc_idx);
        int w0, w1;
        q6k_load_w01(blk, half_idx, ql_off, sub, is_hi_nib, qh_sh, &w0, &w1);
        const block_q8_1_dsv* yb = xb + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        acc = fmaf(d_sc * __ldg(&yb->ds.x), (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc);
    }
    const float v = warp_reduce_sum(acc);
    if (lane == 0) smem[warp] = v;
    __syncthreads();

    if (warp == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (lane == 0) Y[n] = s;
    }
}

__global__ void k_grouped_gemv_q6_k_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int pairs_per_group = (out_per_group + 1) >> 1;
    const int pair_idx = blockIdx.x * 4 + warp;
    if (pair_idx >= n_groups * pairs_per_group) return;

    const int g = pair_idx / pairs_per_group;
    const int row0_in_g = (pair_idx - g * pairs_per_group) * 2;
    const bool has1 = (row0_in_g + 1) < out_per_group;
    const int out_idx0 = g * out_per_group + row0_in_g;
    const int total_out = n_groups * out_per_group;

    switch (M) {
        case 1: grouped_gemv_q6_k_q8_1_mt_2rows_impl<1>(W, X_q8_1, Y, g, out_idx0, has1, total_out, n_groups, in_per_group); break;
        case 2: grouped_gemv_q6_k_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, g, out_idx0, has1, total_out, n_groups, in_per_group); break;
        case 3: grouped_gemv_q6_k_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, g, out_idx0, has1, total_out, n_groups, in_per_group); break;
        case 4: grouped_gemv_q6_k_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, g, out_idx0, has1, total_out, n_groups, in_per_group); break;
        case 5: grouped_gemv_q6_k_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, g, out_idx0, has1, total_out, n_groups, in_per_group); break;
        case 6: grouped_gemv_q6_k_q8_1_mt_2rows_impl<6>(W, X_q8_1, Y, g, out_idx0, has1, total_out, n_groups, in_per_group); break;
        case 7: grouped_gemv_q6_k_q8_1_mt_2rows_impl<7>(W, X_q8_1, Y, g, out_idx0, has1, total_out, n_groups, in_per_group); break;
        case 8: grouped_gemv_q6_k_q8_1_mt_2rows_impl<8>(W, X_q8_1, Y, g, out_idx0, has1, total_out, n_groups, in_per_group); break;
        default: break;
    }
}

}
