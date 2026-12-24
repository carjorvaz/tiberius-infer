extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_f32_row_4w_r2(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int M
) {
    __shared__ float sh[4][2][8];
    const int row0 = (int)blockIdx.x * 2;
    if (row0 + 1 >= N) return;

    const float* wr0 = W + (size_t)row0 * K;
    const float* wr1 = wr0 + K;
    if (M == 4) {
        f32_row_gemv_4w_r2_spec<4, 4>(sh, wr0, wr1, X, Y, N, K, 4, row0);
    } else if (M == 8) {
        f32_row_gemv_4w_r2_spec<8, 8>(sh, wr0, wr1, X, Y, N, K, 8, row0);
    } else if (M == 2) {
        f32_row_gemv_4w_r2_spec<2, 2>(sh, wr0, wr1, X, Y, N, K, 2, row0);
    } else if (M == 3) {
        f32_row_gemv_4w_r2_spec<3, 3>(sh, wr0, wr1, X, Y, N, K, 3, row0);
    } else if (M == 5) {
        f32_row_gemv_4w_r2_spec<5, 5>(sh, wr0, wr1, X, Y, N, K, 5, row0);
    } else if (M <= 4) {
        f32_row_gemv_4w_r2_spec<0, 4>(sh, wr0, wr1, X, Y, N, K, M, row0);
    } else {
        f32_row_gemv_4w_r2_spec<0, 8>(sh, wr0, wr1, X, Y, N, K, M, row0);
    }
}

template <int CODE, bool ALIGNED>
__device__ __forceinline__ void sk_load_row_sb_aligned(
    const uint8_t* __restrict__ blk,
    int g,
    int lane,
    int &w_lo,
    int &w_hi,
    float &eff
) {
    uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
    eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
    load_sk_sb_weights_aligned<CODE, ALIGNED>(blk + 6, lane, w_lo, w_hi);
}

template <int CODE>
__device__ __forceinline__ void sk_load_row_sb_dyn(
    const uint8_t* __restrict__ blk,
    int g,
    int lane,
    bool aligned,
    int &w_lo,
    int &w_hi,
    float &eff
) {
    if (CODE == 3 || aligned) {
        sk_load_row_sb_aligned<CODE, true>(blk, g, lane, w_lo, w_hi, eff);
    } else {
        sk_load_row_sb_aligned<CODE, false>(blk, g, lane, w_lo, w_hi, eff);
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_accum_2row_p(
    int w0_lo,
    int w0_hi,
    float eff0,
    int w1_lo,
    int w1_hi,
    float eff1,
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
    float half_bias
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            if (CODE != 8 && l == 0) {
                acc0[m] = fmaf(-eff0 * half_bias, ds.z, acc0[m]);
                acc1[m] = fmaf(-eff1 * half_bias, ds.z, acc1[m]);
            }
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            float t0, t1;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                int a1 = dp4a_s32(w0_lo, x12.x, dp4a_s32(w0_hi, x12.y, 0));
                int a2 = dp4a_s32(w0_lo, x12.z, dp4a_s32(w0_hi, x12.w, 0));
                t0 = fmaf(ds.y, (float)a2, ds.x * (float)a1);
                int b1 = dp4a_s32(w1_lo, x12.x, dp4a_s32(w1_hi, x12.y, 0));
                int b2 = dp4a_s32(w1_lo, x12.z, dp4a_s32(w1_hi, x12.w, 0));
                t1 = fmaf(ds.y, (float)b2, ds.x * (float)b1);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                int a1 = dp4a_s32(w0_lo, x1.x, dp4a_s32(w0_hi, x1.y, 0));
                t0 = ds.x * (float)a1;
                int b1 = dp4a_s32(w1_lo, x1.x, dp4a_s32(w1_hi, x1.y, 0));
                t1 = ds.x * (float)b1;
            }
            acc0[m] = fmaf(eff0, t0, acc0[m]);
            acc1[m] = fmaf(eff1, t1, acc1[m]);
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_accum_4row_p(
    int w0_lo,
    int w0_hi,
    float eff0,
    int w1_lo,
    int w1_hi,
    float eff1,
    int w2_lo,
    int w2_hi,
    float eff2,
    int w3_lo,
    int w3_hi,
    float eff3,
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
    float half_bias
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            if (CODE != 8 && l == 0) {
                acc0[m] = fmaf(-eff0 * half_bias, ds.z, acc0[m]);
                acc1[m] = fmaf(-eff1 * half_bias, ds.z, acc1[m]);
                acc2[m] = fmaf(-eff2 * half_bias, ds.z, acc2[m]);
                acc3[m] = fmaf(-eff3 * half_bias, ds.z, acc3[m]);
            }
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            float t0, t1, t2, t3;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                int a1 = dp4a_s32(w0_lo, x12.x, dp4a_s32(w0_hi, x12.y, 0));
                int a2 = dp4a_s32(w0_lo, x12.z, dp4a_s32(w0_hi, x12.w, 0));
                t0 = fmaf(ds.y, (float)a2, ds.x * (float)a1);
                int b1 = dp4a_s32(w1_lo, x12.x, dp4a_s32(w1_hi, x12.y, 0));
                int b2 = dp4a_s32(w1_lo, x12.z, dp4a_s32(w1_hi, x12.w, 0));
                t1 = fmaf(ds.y, (float)b2, ds.x * (float)b1);
                int c1 = dp4a_s32(w2_lo, x12.x, dp4a_s32(w2_hi, x12.y, 0));
                int c2 = dp4a_s32(w2_lo, x12.z, dp4a_s32(w2_hi, x12.w, 0));
                t2 = fmaf(ds.y, (float)c2, ds.x * (float)c1);
                int d1 = dp4a_s32(w3_lo, x12.x, dp4a_s32(w3_hi, x12.y, 0));
                int d2 = dp4a_s32(w3_lo, x12.z, dp4a_s32(w3_hi, x12.w, 0));
                t3 = fmaf(ds.y, (float)d2, ds.x * (float)d1);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                t0 = ds.x * (float)dp4a_s32(w0_lo, x1.x, dp4a_s32(w0_hi, x1.y, 0));
                t1 = ds.x * (float)dp4a_s32(w1_lo, x1.x, dp4a_s32(w1_hi, x1.y, 0));
                t2 = ds.x * (float)dp4a_s32(w2_lo, x1.x, dp4a_s32(w2_hi, x1.y, 0));
                t3 = ds.x * (float)dp4a_s32(w3_lo, x1.x, dp4a_s32(w3_hi, x1.y, 0));
            }
            acc0[m] = fmaf(eff0, t0, acc0[m]);
            acc1[m] = fmaf(eff1, t1, acc1[m]);
            acc2[m] = fmaf(eff2, t2, acc2[m]);
            acc3[m] = fmaf(eff3, t3, acc3[m]);
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_2row_warp_core_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb_bytes = (CODE == 3) ? 102
                       : (CODE == 4) ? 134
                       : (CODE == 5) ? 166
                       : (CODE == 6) ? 198
                       : 262;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const uint8_t* rp0 = W + (size_t)row0 * row_bytes;
    const uint8_t* rp1 = rp0 + row_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP];
    float acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int start_unaligned0 = ((reinterpret_cast<uintptr_t>(rp0 + 6) & 2u) != 0u) ? 1 : 0;
    const bool same_parity = ((row_bytes & 2u) == 0u);
    for (int s = 0; s < n_sb; ++s) {
        const size_t soff = (size_t)s * sb_bytes;
        const bool al0 = (((s ^ start_unaligned0) & 1) == 0);
        const bool al1 = same_parity ? al0 : !al0;
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_load_row_sb_dyn<CODE>(rp0 + soff, g, lane, al0, w0_lo, w0_hi, eff0);
        sk_load_row_sb_dyn<CODE>(rp1 + soff, g, lane, al1, w1_lo, w1_hi, eff1);
        sk_gemv_accum_2row_p<CODE, M_EXACT, M_CAP, HI>(
            w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                Y[(size_t)m * N + row0] = v0;
                Y[(size_t)m * N + row0 + 1] = v1;
            }
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_2row_warp_dispatch_m_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    if (M == 1) {
        sk_gemv_2row_warp_core_p<CODE, 1, 1, HI>(W, q12, ds4, Y, N, K, 1, row0);
    } else if (M == 4) {
        sk_gemv_2row_warp_core_p<CODE, 4, 4, HI>(W, q12, ds4, Y, N, K, 4, row0);
    } else if (M == 8) {
        sk_gemv_2row_warp_core_p<CODE, 8, 8, HI>(W, q12, ds4, Y, N, K, 8, row0);
    } else if (M == 5) {
        sk_gemv_2row_warp_core_p<CODE, 5, 5, HI>(W, q12, ds4, Y, N, K, 5, row0);
    } else if (M == 2) {
        sk_gemv_2row_warp_core_p<CODE, 2, 2, HI>(W, q12, ds4, Y, N, K, 2, row0);
    } else if (M == 3) {
        sk_gemv_2row_warp_core_p<CODE, 3, 3, HI>(W, q12, ds4, Y, N, K, 3, row0);
    } else {
        sk_gemv_2row_warp_core_p<CODE, 0, 8, HI>(W, q12, ds4, Y, N, K, M, row0);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_2row_warp_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = threadIdx.x >> 5;
    const int row0 = ((int)blockIdx.x * 4 + warp) * 2;
    if (row0 + 1 >= N) return;

    if (hi) {
        sk_gemv_2row_warp_dispatch_m_p<CODE, true>(W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_2row_warp_dispatch_m_p<CODE, false>(W, q12, ds4, Y, N, K, M, row0);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s3k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s4k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s5k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s6k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s8k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_4row_warp_core_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb_bytes = (CODE == 3) ? 102
                       : (CODE == 4) ? 134
                       : (CODE == 5) ? 166
                       : (CODE == 6) ? 198
                       : 262;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const uint8_t* rp0 = W + (size_t)row0 * row_bytes;
    const uint8_t* rp1 = rp0 + row_bytes;
    const uint8_t* rp2 = rp1 + row_bytes;
    const uint8_t* rp3 = rp2 + row_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP];
    float acc1[M_CAP];
    float acc2[M_CAP];
    float acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    const int start_unaligned0 = ((reinterpret_cast<uintptr_t>(rp0 + 6) & 2u) != 0u) ? 1 : 0;
    const bool same_parity = ((row_bytes & 2u) == 0u);
    for (int s = 0; s < n_sb; ++s) {
        const size_t soff = (size_t)s * sb_bytes;
        const bool al0 = (((s ^ start_unaligned0) & 1) == 0);
        const bool al1 = same_parity ? al0 : !al0;
        int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
        float eff0, eff1, eff2, eff3;
        sk_load_row_sb_dyn<CODE>(rp0 + soff, g, lane, al0, w0_lo, w0_hi, eff0);
        sk_load_row_sb_dyn<CODE>(rp1 + soff, g, lane, al1, w1_lo, w1_hi, eff1);
        sk_load_row_sb_dyn<CODE>(rp2 + soff, g, lane, al0, w2_lo, w2_hi, eff2);
        sk_load_row_sb_dyn<CODE>(rp3 + soff, g, lane, al1, w3_lo, w3_hi, eff3);
        sk_gemv_accum_4row_p<CODE, M_EXACT, M_CAP, HI>(
            w0_lo, w0_hi, eff0,
            w1_lo, w1_hi, eff1,
            w2_lo, w2_hi, eff2,
            w3_lo, w3_hi, eff3,
            q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
            float v2 = acc2[m];
            float v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                float* ym = Y + (size_t)m * N + row0;
                ym[0] = v0;
                ym[1] = v1;
                ym[2] = v2;
                ym[3] = v3;
            }
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_4row_warp_dispatch_m_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    if (M == 4) {
        sk_gemv_4row_warp_core_p<CODE, 4, 4, HI>(W, q12, ds4, Y, N, K, 4, row0);
    } else if (M == 8) {
        sk_gemv_4row_warp_core_p<CODE, 8, 8, HI>(W, q12, ds4, Y, N, K, 8, row0);
    } else if (M == 2) {
        sk_gemv_4row_warp_core_p<CODE, 2, 2, HI>(W, q12, ds4, Y, N, K, 2, row0);
    } else if (M == 3) {
        sk_gemv_4row_warp_core_p<CODE, 3, 3, HI>(W, q12, ds4, Y, N, K, 3, row0);
    } else if (M == 5) {
        sk_gemv_4row_warp_core_p<CODE, 5, 5, HI>(W, q12, ds4, Y, N, K, 5, row0);
    } else if (M <= 4) {
        sk_gemv_4row_warp_core_p<CODE, 0, 4, HI>(W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_4row_warp_core_p<CODE, 0, 8, HI>(W, q12, ds4, Y, N, K, M, row0);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_4row_warp_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = threadIdx.x >> 5;
    const int row0 = ((int)blockIdx.x * 4 + warp) * 4;
    if (row0 + 3 >= N) return;

    if (hi) {
        sk_gemv_4row_warp_dispatch_m_p<CODE, true>(W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_4row_warp_dispatch_m_p<CODE, false>(W, q12, ds4, Y, N, K, M, row0);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_2row_4w_core_p(
    float sh[4][2][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb_bytes = (CODE == 3) ? 102
                       : (CODE == 4) ? 134
                       : (CODE == 5) ? 166
                       : (CODE == 6) ? 198
                       : 262;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const uint8_t* rp0 = W + (size_t)row0 * row_bytes;
    const uint8_t* rp1 = rp0 + row_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP];
    float acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const bool al0 = (CODE == 3)
        || ((reinterpret_cast<uintptr_t>(rp0 + (size_t)warp * sb_bytes + 6) & 2u) == 0u);
    const bool al1 = (CODE == 3)
        || ((reinterpret_cast<uintptr_t>(rp1 + (size_t)warp * sb_bytes + 6) & 2u) == 0u);
    if (al0 && al1) {
        for (int s = warp; s < n_sb; s += 4) {
            const size_t soff = (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi;
            float eff0, eff1;
            sk_load_row_sb_aligned<CODE, true>(rp0 + soff, g, lane, w0_lo, w0_hi, eff0);
            sk_load_row_sb_aligned<CODE, true>(rp1 + soff, g, lane, w1_lo, w1_hi, eff1);
            sk_gemv_accum_2row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
                q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
            );
        }
    } else if (!al0 && !al1) {
        for (int s = warp; s < n_sb; s += 4) {
            const size_t soff = (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi;
            float eff0, eff1;
            sk_load_row_sb_aligned<CODE, false>(rp0 + soff, g, lane, w0_lo, w0_hi, eff0);
            sk_load_row_sb_aligned<CODE, false>(rp1 + soff, g, lane, w1_lo, w1_hi, eff1);
            sk_gemv_accum_2row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
                q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
            );
        }
    } else {
        for (int s = warp; s < n_sb; s += 4) {
            const size_t soff = (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi;
            float eff0, eff1;
            sk_load_row_sb_dyn<CODE>(rp0 + soff, g, lane, al0, w0_lo, w0_hi, eff0);
            sk_load_row_sb_dyn<CODE>(rp1 + soff, g, lane, al1, w1_lo, w1_hi, eff1);
            sk_gemv_accum_2row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
                q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
            );
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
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
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_2row_4w_dispatch_m_p(
    float sh[4][2][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    if (M == 1) {
        sk_gemv_2row_4w_core_p<CODE, 1, 1, HI>(sh, W, q12, ds4, Y, N, K, 1, row0);
    } else if (M == 4) {
        sk_gemv_2row_4w_core_p<CODE, 4, 4, HI>(sh, W, q12, ds4, Y, N, K, 4, row0);
    } else if (M == 8) {
        sk_gemv_2row_4w_core_p<CODE, 8, 8, HI>(sh, W, q12, ds4, Y, N, K, 8, row0);
    } else if (M == 5) {
        sk_gemv_2row_4w_core_p<CODE, 5, 5, HI>(sh, W, q12, ds4, Y, N, K, 5, row0);
    } else if (M == 2) {
        sk_gemv_2row_4w_core_p<CODE, 2, 2, HI>(sh, W, q12, ds4, Y, N, K, 2, row0);
    } else if (M == 3) {
        sk_gemv_2row_4w_core_p<CODE, 3, 3, HI>(sh, W, q12, ds4, Y, N, K, 3, row0);
    } else {
        sk_gemv_2row_4w_core_p<CODE, 0, 8, HI>(sh, W, q12, ds4, Y, N, K, M, row0);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_2row_4w_p(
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
    const int row0 = (int)blockIdx.x * 2;
    if (row0 + 1 >= N) return;

    if (hi) {
        sk_gemv_2row_4w_dispatch_m_p<CODE, true>(sh, W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_2row_4w_dispatch_m_p<CODE, false>(sh, W, q12, ds4, Y, N, K, M, row0);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s3k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s4k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s5k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s6k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s8k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_4row_4w_core_p(
    float sh[4][4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0_u = ti_u32_uniform(row0);
    const int m_u = ti_u32_uniform(M);
    const int n_sb = ti_u32_uniform(K >> 8);
    const int nb = ti_u32_uniform(K >> 6);
    const int k8_stride = ti_u32_uniform(K >> 3);
    const int sb_bytes = (CODE == 3) ? 102
                       : (CODE == 4) ? 134
                       : (CODE == 5) ? 166
                       : (CODE == 6) ? 198
                       : 262;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const size_t row_bytes = (size_t)ti_u64_uniform((uint64_t)((size_t)n_sb * (size_t)sb_bytes));
    const uint8_t* rp0 = reinterpret_cast<const uint8_t*>(
        ti_u64_uniform((uint64_t)(W + (size_t)row0_u * row_bytes))
    );
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP];
    float acc1[M_CAP];
    float acc2[M_CAP];
    float acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    const bool al0 = (CODE == 3)
        || ((reinterpret_cast<uintptr_t>(rp0 + (size_t)warp * sb_bytes + 6) & 2u) == 0u);
    const bool al1 = (CODE == 3)
        || ((reinterpret_cast<uintptr_t>(rp0 + row_bytes + (size_t)warp * sb_bytes + 6) & 2u) == 0u);
    if (al0 && al1) {
#pragma unroll 1
        for (int s = warp; s < n_sb; s += 4) {
            const uint8_t* p0 = rp0 + (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
            float eff0, eff1, eff2, eff3;
            sk_load_row_sb_aligned<CODE, true>(p0, g, lane, w0_lo, w0_hi, eff0);
            sk_load_row_sb_aligned<CODE, true>(p0 + row_bytes, g, lane, w1_lo, w1_hi, eff1);
            sk_load_row_sb_aligned<CODE, true>(p0 + row_bytes * 2, g, lane, w2_lo, w2_hi, eff2);
            sk_load_row_sb_aligned<CODE, true>(p0 + row_bytes * 3, g, lane, w3_lo, w3_hi, eff3);
            sk_gemv_accum_4row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0,
                w1_lo, w1_hi, eff1,
                w2_lo, w2_hi, eff2,
                w3_lo, w3_hi, eff3,
                q12, ds4, acc0, acc1, acc2, acc3,
                s, g, l, nb, k8_stride, m_u, half_bias
            );
        }
    } else if (!al0 && !al1) {
#pragma unroll 1
        for (int s = warp; s < n_sb; s += 4) {
            const uint8_t* p0 = rp0 + (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
            float eff0, eff1, eff2, eff3;
            sk_load_row_sb_aligned<CODE, false>(p0, g, lane, w0_lo, w0_hi, eff0);
            sk_load_row_sb_aligned<CODE, false>(p0 + row_bytes, g, lane, w1_lo, w1_hi, eff1);
            sk_load_row_sb_aligned<CODE, false>(p0 + row_bytes * 2, g, lane, w2_lo, w2_hi, eff2);
            sk_load_row_sb_aligned<CODE, false>(p0 + row_bytes * 3, g, lane, w3_lo, w3_hi, eff3);
            sk_gemv_accum_4row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0,
                w1_lo, w1_hi, eff1,
                w2_lo, w2_hi, eff2,
                w3_lo, w3_hi, eff3,
                q12, ds4, acc0, acc1, acc2, acc3,
                s, g, l, nb, k8_stride, m_u, half_bias
            );
        }
    } else {
#pragma unroll 1
        for (int s = warp; s < n_sb; s += 4) {
            const uint8_t* p0 = rp0 + (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
            float eff0, eff1, eff2, eff3;
            sk_load_row_sb_dyn<CODE>(p0, g, lane, al0, w0_lo, w0_hi, eff0);
            sk_load_row_sb_dyn<CODE>(p0 + row_bytes, g, lane, al1, w1_lo, w1_hi, eff1);
            sk_load_row_sb_dyn<CODE>(p0 + row_bytes * 2, g, lane, al0, w2_lo, w2_hi, eff2);
            sk_load_row_sb_dyn<CODE>(p0 + row_bytes * 3, g, lane, al1, w3_lo, w3_hi, eff3);
            sk_gemv_accum_4row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0,
                w1_lo, w1_hi, eff1,
                w2_lo, w2_hi, eff2,
                w3_lo, w3_hi, eff3,
                q12, ds4, acc0, acc1, acc2, acc3,
                s, g, l, nb, k8_stride, m_u, half_bias
            );
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
            float v2 = acc2[m];
            float v3 = acc3[m];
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
    if (warp == 0) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_4row_4w_dispatch_m_p(
    float sh[4][4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    if (M == 4) {
        sk_gemv_4row_4w_core_p<CODE, 4, 4, HI>(sh, W, q12, ds4, Y, N, K, 4, row0);
    } else if (M == 8) {
        sk_gemv_4row_4w_core_p<CODE, 8, 8, HI>(sh, W, q12, ds4, Y, N, K, 8, row0);
    } else if (M == 2) {
        sk_gemv_4row_4w_core_p<CODE, 2, 2, HI>(sh, W, q12, ds4, Y, N, K, 2, row0);
    } else if (M == 3) {
        sk_gemv_4row_4w_core_p<CODE, 3, 3, HI>(sh, W, q12, ds4, Y, N, K, 3, row0);
    } else if (M == 5) {
        sk_gemv_4row_4w_core_p<CODE, 5, 5, HI>(sh, W, q12, ds4, Y, N, K, 5, row0);
    } else if (M <= 4) {
        sk_gemv_4row_4w_core_p<CODE, 0, 4, HI>(sh, W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_4row_4w_core_p<CODE, 0, 8, HI>(sh, W, q12, ds4, Y, N, K, M, row0);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_4row_4w_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][8];
    const int row0 = (int)blockIdx.x * 4;
    if (row0 + 3 >= N) return;

    if (hi) {
        sk_gemv_4row_4w_dispatch_m_p<CODE, true>(sh, W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_4row_4w_dispatch_m_p<CODE, false>(sh, W, q12, ds4, Y, N, K, M, row0);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_p_4w_r4_dp4a(
    const uint8_t* __restrict__ W, const int4* __restrict__ q12, const float4* __restrict__ ds4,
    float* __restrict__ Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_p_4w_r4_dp4a(
    const uint8_t* __restrict__ W, const int4* __restrict__ q12, const float4* __restrict__ ds4,
    float* __restrict__ Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_p_4w_r4_dp4a(
    const uint8_t* __restrict__ W, const int4* __restrict__ q12, const float4* __restrict__ ds4,
    float* __restrict__ Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_p_4w_r4_dp4a(
    const uint8_t* __restrict__ W, const int4* __restrict__ q12, const float4* __restrict__ ds4,
    float* __restrict__ Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_p_4w_r4_dp4a(
    const uint8_t* __restrict__ W, const int4* __restrict__ q12, const float4* __restrict__ ds4,
    float* __restrict__ Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

