#ifndef TI_SM75_UNIFORM_HELPERS_DEFINED
#define TI_SM75_UNIFORM_HELPERS_DEFINED
__device__ __forceinline__ int ti_u32_uniform(int v) {
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ uint64_t ti_u64_uniform(uint64_t v) {
    const uint32_t lo = __shfl_sync(0xffffffffu, (uint32_t)v, 0);
    const uint32_t hi = __shfl_sync(0xffffffffu, (uint32_t)(v >> 32), 0);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}
#endif

extern "C" __global__ __launch_bounds__(128, 8) void k_quantize_q8_1_g64_p(
    const float* __restrict__ X,
    int4* __restrict__ q12,
    float4* __restrict__ ds4,
    int K,
    int M,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int b = (int)blockIdx.x * 4 + warp;
    const int m = (int)blockIdx.y;
    if (m >= M || b * 64 >= K) return;

    const int nb = K >> 6;
    const float* xb = X + (size_t)m * K + b * 64;
    const float2 v = __ldg(reinterpret_cast<const float2*>(xb) + lane);
    const size_t qoff = (size_t)m * (K >> 3) + b * 8;
    const size_t doff = (size_t)m * nb + b;

    quantize_q8_1_warp_p(v.x, v.y, q12 + qoff, ds4 + doff, lane, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_gemv_accum_weights_p(
    int w_lo,
    int w_hi,
    float eff,
    float sb_neg,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
    const int n_m = (M_EXACT > 0) ? M_EXACT : M;
#pragma unroll 4
    for (int m = 0; m < n_m; ++m) {
        const int x_row = INDIRECT
            ? (int)((m < 4) ? ((tok_lo >> (m * 8)) & 0xFFu) : ((tok_hi >> ((m - 4) * 8)) & 0xFFu))
            : (m + (int)tok_lo);
        const size_t d_idx = (size_t)x_row * nb + b;
        const float4 ds = __ldg(ds4 + d_idx);
        if (CODE != 8) {
            acc[m] = fmaf(sb_neg, ds.z, acc[m]);
        }
        const size_t x_idx = (size_t)x_row * k8_stride + x_off;
        float term;
        if (HI) {
            const int4 x12 = __ldg(q12 + x_idx);
            int isum1 = dp4a_s32(w_lo, x12.x, dp4a_s32(w_hi, x12.y, 0));
            int isum2 = dp4a_s32(w_lo, x12.z, dp4a_s32(w_hi, x12.w, 0));
            term = fmaf(ds.y, (float)isum2, ds.x * (float)isum1);
        } else {
            const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
            int isum1 = dp4a_s32(w_lo, x1.x, dp4a_s32(w_hi, x1.y, 0));
            term = ds.x * (float)isum1;
        }
        acc[m] = fmaf(eff, term, acc[m]);
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool ALIGNED, bool INDIRECT>
__device__ __forceinline__ void sk_gemv_accum_sb_p(
    const uint8_t* __restrict__ blk,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc[M_CAP],
    int s,
    int g,
    int l,
    int lane,
    int nb,
    int k8_stride,
    int M,
    float half_bias,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
    float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
    float sb_neg = (CODE != 8 && l == 0) ? (-eff * half_bias) : 0.0f;

    int w_lo, w_hi;
    load_sk_sb_weights_aligned<CODE, ALIGNED>(blk + 6, lane, w_lo, w_hi);
    sk_gemv_accum_weights_p<CODE, M_EXACT, M_CAP, HI, INDIRECT>(
        w_lo, w_hi, eff, sb_neg,
        q12, ds4, acc,
        s, g, l, nb, k8_stride, M, tok_lo, tok_hi
    );
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_gemv_row_warp_core_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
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

    const uint8_t* row_ptr = W + (size_t)row * n_sb * sb_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    const int start_unaligned = ((reinterpret_cast<uintptr_t>(row_ptr + 6) & 2u) != 0u) ? 1 : 0;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + (size_t)s * sb_bytes;
        uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        float sb_neg = (CODE != 8 && l == 0) ? (-eff * half_bias) : 0.0f;

        int w_lo, w_hi;
        if (CODE == 3 || (((s ^ start_unaligned) & 1) == 0)) {
            load_sk_sb_weights_aligned<CODE, true>(blk + 6, lane, w_lo, w_hi);
        } else {
            load_sk_sb_weights_aligned<CODE, false>(blk + 6, lane, w_lo, w_hi);
        }
        sk_gemv_accum_weights_p<CODE, M_EXACT, M_CAP, HI, INDIRECT>(
            w_lo, w_hi, eff, sb_neg,
            q12, ds4, acc,
            s, g, l, nb, k8_stride, M, tok_lo, tok_hi
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                Y[(size_t)m * N + row] = v;
            }
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_row_warp_dispatch_m_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row
) {
    if (M == 1) {
        sk_gemv_row_warp_core_p<CODE, 1, 1, HI, false>(W, q12, ds4, Y, N, K, 1, row, 0u, 0u);
    } else if (M == 4) {
        sk_gemv_row_warp_core_p<CODE, 4, 4, HI, false>(W, q12, ds4, Y, N, K, 4, row, 0u, 0u);
    } else if (M == 8) {
        sk_gemv_row_warp_core_p<CODE, 8, 8, HI, false>(W, q12, ds4, Y, N, K, 8, row, 0u, 0u);
    } else if (M == 5) {
        sk_gemv_row_warp_core_p<CODE, 5, 5, HI, false>(W, q12, ds4, Y, N, K, 5, row, 0u, 0u);
    } else if (M == 2) {
        sk_gemv_row_warp_core_p<CODE, 2, 2, HI, false>(W, q12, ds4, Y, N, K, 2, row, 0u, 0u);
    } else if (M == 3) {
        sk_gemv_row_warp_core_p<CODE, 3, 3, HI, false>(W, q12, ds4, Y, N, K, 3, row, 0u, 0u);
    } else {
        sk_gemv_row_warp_core_p<CODE, 0, 8, HI, false>(W, q12, ds4, Y, N, K, M, row, 0u, 0u);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_row_warp_p(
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
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    if (hi) {
        sk_gemv_row_warp_dispatch_m_p<CODE, true>(W, q12, ds4, Y, N, K, M, row);
    } else {
        sk_gemv_row_warp_dispatch_m_p<CODE, false>(W, q12, ds4, Y, N, K, M, row);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s3k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s4k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s5k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s6k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s8k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_row_4w_core_p(
    float sh[4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row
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

    const uint8_t* row_ptr = W + (size_t)row * n_sb * sb_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    if (CODE == 3 || (reinterpret_cast<uintptr_t>(row_ptr + (size_t)warp * sb_bytes + 6) & 2u) == 0u) {
        for (int s = warp; s < n_sb; s += 4) {
            sk_gemv_accum_sb_p<CODE, M_EXACT, M_CAP, HI, true, false>(
                row_ptr + (size_t)s * sb_bytes,
                q12, ds4, acc,
                s, g, l, lane, nb, k8_stride, M, half_bias, 0u, 0u
            );
        }
    } else {
        for (int s = warp; s < n_sb; s += 4) {
            sk_gemv_accum_sb_p<CODE, M_EXACT, M_CAP, HI, false, false>(
                row_ptr + (size_t)s * sb_bytes,
                q12, ds4, acc,
                s, g, l, lane, nb, k8_stride, M, half_bias, 0u, 0u
            );
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                sh[warp][m] = v;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < M_CAP) {
        if (M_EXACT > 0 || lane < M) {
            Y[(size_t)lane * N + row] = sh[0][lane] + sh[1][lane] + sh[2][lane] + sh[3][lane];
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_row_4w_dispatch_m_p(
    float sh[4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row
) {
    if (M == 1) {
        sk_gemv_row_4w_core_p<CODE, 1, 1, HI>(sh, W, q12, ds4, Y, N, K, 1, row);
    } else if (M == 4) {
        sk_gemv_row_4w_core_p<CODE, 4, 4, HI>(sh, W, q12, ds4, Y, N, K, 4, row);
    } else if (M == 8) {
        sk_gemv_row_4w_core_p<CODE, 8, 8, HI>(sh, W, q12, ds4, Y, N, K, 8, row);
    } else if (M == 5) {
        sk_gemv_row_4w_core_p<CODE, 5, 5, HI>(sh, W, q12, ds4, Y, N, K, 5, row);
    } else if (M == 2) {
        sk_gemv_row_4w_core_p<CODE, 2, 2, HI>(sh, W, q12, ds4, Y, N, K, 2, row);
    } else if (M == 3) {
        sk_gemv_row_4w_core_p<CODE, 3, 3, HI>(sh, W, q12, ds4, Y, N, K, 3, row);
    } else {
        sk_gemv_row_4w_core_p<CODE, 0, 8, HI>(sh, W, q12, ds4, Y, N, K, M, row);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_row_4w_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][8];
    const int row = (int)blockIdx.x;
    if (row >= N) return;

    if (hi) {
        sk_gemv_row_4w_dispatch_m_p<CODE, true>(sh, W, q12, ds4, Y, N, K, M, row);
    } else {
        sk_gemv_row_4w_dispatch_m_p<CODE, false>(sh, W, q12, ds4, Y, N, K, M, row);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s3k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s4k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s5k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s6k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s8k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void q8row_gemv_p_spec(
    const int32_t* __restrict__ q_base4,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    float sc_w,
    int N,
    int k8,
    int nb,
    int M,
    int row
) {
    const int lane = threadIdx.x & 31;
    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int k8_idx = lane; k8_idx < k8; k8_idx += 32) {
        int w0 = __ldg(q_base4 + k8_idx * 2);
        int w1 = __ldg(q_base4 + k8_idx * 2 + 1);
        int b = k8_idx >> 3;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
                if (HI) {
                    const int4 x12 = __ldg(q12 + (size_t)m * k8 + k8_idx);
                    int p1 = dp4a_s32(w0, x12.x, dp4a_s32(w1, x12.y, 0));
                    int p2 = dp4a_s32(w0, x12.z, dp4a_s32(w1, x12.w, 0));
                    acc[m] += fmaf(ds.y, (float)p2, ds.x * (float)p1);
                } else {
                    const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + (size_t)m * k8 + k8_idx));
                    int p1 = dp4a_s32(w0, x1.x, dp4a_s32(w1, x1.y, 0));
                    acc[m] += ds.x * (float)p1;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                Y[(size_t)m * N + row] = v * sc_w;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_q8row_p_dp4a(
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
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float* scales = reinterpret_cast<const float*>(W);
    const int32_t* q_base4 = reinterpret_cast<const int32_t*>(W + (size_t)N * 4 + (size_t)row * K);
    const float sc_w = __ldg(scales + row);
    const int k8 = K >> 3;
    const int nb = K >> 6;

    if (hi) {
        if (M == 1) {
            q8row_gemv_p_spec<1, 1, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 1, row);
        } else if (M == 4) {
            q8row_gemv_p_spec<4, 4, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 4, row);
        } else if (M == 8) {
            q8row_gemv_p_spec<8, 8, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 8, row);
        } else if (M <= 4) {
            q8row_gemv_p_spec<0, 4, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, M, row);
        } else {
            q8row_gemv_p_spec<0, 8, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, M, row);
        }
    } else {
        if (M == 1) {
            q8row_gemv_p_spec<1, 1, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 1, row);
        } else if (M == 4) {
            q8row_gemv_p_spec<4, 4, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 4, row);
        } else if (M == 8) {
            q8row_gemv_p_spec<8, 8, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 8, row);
        } else if (M <= 4) {
            q8row_gemv_p_spec<0, 4, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, M, row);
        } else {
            q8row_gemv_p_spec<0, 8, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, M, row);
        }
    }
}

template <int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_moe_dyn_core_p(
    int code,
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb_bytes = (code == 3) ? 102
                       : (code == 4) ? 134
                       : (code == 5) ? 166
                       : (code == 6) ? 198
                       : 262;
    const float half_bias = (code == 3) ? 3.5f
                          : (code == 4) ? 7.5f
                          : (code == 5) ? 15.5f
                          : (code == 6) ? 31.5f
                          : 0.0f;

    const uint8_t* row_ptr = W + (size_t)row * n_sb * sb_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    const int start_unaligned = ((reinterpret_cast<uintptr_t>(row_ptr + 6) & 2u) != 0u) ? 1 : 0;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + (size_t)s * sb_bytes;
        uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        float sb_neg = (code != 8 && l == 0) ? (-eff * half_bias) : 0.0f;

        int w_lo, w_hi;
        const bool al = (((s ^ start_unaligned) & 1) == 0);
        if (code == 4) {
            if (al) load_sk_sb_weights_aligned<4, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<4, false>(blk + 6, lane, w_lo, w_hi);
        } else if (code == 5) {
            if (al) load_sk_sb_weights_aligned<5, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<5, false>(blk + 6, lane, w_lo, w_hi);
        } else if (code == 6) {
            if (al) load_sk_sb_weights_aligned<6, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<6, false>(blk + 6, lane, w_lo, w_hi);
        } else if (code == 3) {
            load_sk_sb_weights_aligned<3, true>(blk + 6, lane, w_lo, w_hi);
        } else {
            if (al) load_sk_sb_weights_aligned<8, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<8, false>(blk + 6, lane, w_lo, w_hi);
        }

        const int b = s * 4 + g;
        const int x_off = b * 8 + l;
        const int n_m = (M_EXACT > 0) ? M_EXACT : M;
#pragma unroll 1
        for (int m = 0; m < n_m; ++m) {
            const int x_row = INDIRECT
                ? (int)((((m < 4) ? tok_lo : tok_hi) >> ((m & 3) * 8)) & 0xFFu)
                : (m + (int)tok_lo);
            const size_t d_idx = (size_t)x_row * nb + b;
            const float4 ds = __ldg(ds4 + d_idx);
            if (code != 8) {
                acc[m] = fmaf(sb_neg, ds.z, acc[m]);
            }
            const size_t x_idx = (size_t)x_row * k8_stride + x_off;
            float term;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                int isum1 = dp4a_s32(w_lo, x12.x, dp4a_s32(w_hi, x12.y, 0));
                int isum2 = dp4a_s32(w_lo, x12.z, dp4a_s32(w_hi, x12.w, 0));
                term = fmaf(ds.y, (float)isum2, ds.x * (float)isum1);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                int isum1 = dp4a_s32(w_lo, x1.x, dp4a_s32(w_hi, x1.y, 0));
                term = ds.x * (float)isum1;
            }
            acc[m] = fmaf(eff, term, acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                Y[(size_t)m * N + row] = v;
            }
        }
    }
}

template <int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_moe_dispatch_code_p(
    int code,
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    if (code == 4) {
        sk_gemv_row_warp_core_p<4, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else if (code == 5) {
        sk_gemv_row_warp_core_p<5, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else if (code == 6) {
        sk_gemv_row_warp_core_p<6, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else if (code == 3) {
        sk_gemv_row_warp_core_p<3, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else {
        sk_gemv_row_warp_core_p<8, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    }
}

template <bool INDIRECT>
__device__ __forceinline__ void sk_moe_dispatch_p(
    int code,
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    if (hi) {
        if (M == 1) {
            sk_moe_dispatch_code_p<1, 1, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 1, row, tok_lo, tok_hi);
        } else if (M == 2) {
            sk_moe_dispatch_code_p<2, 2, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 2, row, tok_lo, tok_hi);
        } else if (M == 3) {
            sk_moe_dispatch_code_p<3, 3, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 3, row, tok_lo, tok_hi);
        } else if (M == 4) {
            sk_moe_dispatch_code_p<4, 4, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 4, row, tok_lo, tok_hi);
        } else if (M == 8) {
            sk_moe_dispatch_code_p<8, 8, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 8, row, tok_lo, tok_hi);
        } else {
            sk_moe_dispatch_code_p<0, 8, true, INDIRECT>(code, W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
        }
    } else if (M == 1) {
        sk_moe_dispatch_code_p<1, 1, false, INDIRECT>(code, W, q12, ds4, Y, N, K, 1, row, tok_lo, tok_hi);
    } else if (M <= 4) {
        sk_moe_dispatch_code_p<0, 4, false, INDIRECT>(code, W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else {
        sk_moe_dispatch_code_p<0, 8, false, INDIRECT>(code, W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void k_moe_batched_gu_p(
    const GpuMoeTask* __restrict__ tasks,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ y_gu,
    int D,
    int n_tasks,
    int hi
) {
    const int ti = (int)blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 4 + warp;
    if (ti >= n_tasks || row >= 2 * D) return;
    const GpuMoeTask t = tasks[ti];
    const uint8_t* W = reinterpret_cast<const uint8_t*>(t.w_gu);
    float* Y = y_gu + (size_t)t.p_off * (2 * D);
    sk_moe_dispatch_p<true>(t.gu_code, W, q12, ds4, Y, 2 * D, D, t.mg, hi, row, t.tok_lo, t.tok_hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_moe_batched_swiglu_q8_p(
    const float* __restrict__ y_gu,
    const int32_t* __restrict__ pair_task_idx,
    const GpuMoeTask* __restrict__ tasks,
    int4* __restrict__ q12,
    float4* __restrict__ ds4,
    int D,
    int total_pairs,
    float limit,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int b = (int)blockIdx.x * 4 + warp;
    const int p = (int)blockIdx.y;
    if (p >= total_pairs || b * 64 >= D) return;

    const int ti = pair_task_idx[p];
    const uint16_t* sq = reinterpret_cast<const uint16_t*>(tasks[ti].sq_fp16);
    const float* g_row = y_gu + (size_t)p * (2 * D) + b * 64;
    const float* u_row = g_row + D;

    const float2 gv = __ldg(reinterpret_cast<const float2*>(g_row) + lane);
    const float2 uv = __ldg(reinterpret_cast<const float2*>(u_row) + lane);
    const uint32_t sq2 = __ldg(reinterpret_cast<const uint32_t*>(sq + b * 64) + lane);
    const float sq0 = fp16_bits_to_f32((uint16_t)(sq2 & 0xFFFFu));
    const float sq1 = fp16_bits_to_f32((uint16_t)(sq2 >> 16));

    float si0 = fminf(__fdiv_rn(gv.x, 1.0f + expf_poly_cpu(-gv.x)), limit);
    float si1 = fminf(__fdiv_rn(gv.y, 1.0f + expf_poly_cpu(-gv.y)), limit);
    float uc0 = fmaxf(-limit, fminf(limit, uv.x));
    float uc1 = fmaxf(-limit, fminf(limit, uv.y));
    float v0 = __fdiv_rn(si0 * uc0, sq0);
    float v1 = __fdiv_rn(si1 * uc1, sq1);

    const int nb = D >> 6;
    const size_t qoff = (size_t)p * (D >> 3) + b * 8;
    const size_t doff = (size_t)p * nb + b;
    quantize_q8_1_warp_p(v0, v1, q12 + qoff, ds4 + doff, lane, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_moe_batched_dn_p(
    const GpuMoeTask* __restrict__ tasks,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ y_pairs,
    int D,
    int n_tasks,
    int hi
) {
    const int ti = ti_u32_uniform((int)blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int row = ti_u32_uniform((int)blockIdx.x * 4 + warp);
    const int d_u = ti_u32_uniform(D);
    const int hi_u = ti_u32_uniform(hi);
    if (ti >= n_tasks || row >= d_u) return;
    const GpuMoeTask t = tasks[ti];
    const uint8_t* W = reinterpret_cast<const uint8_t*>(ti_u64_uniform(t.w_dn));
    float* Y = y_pairs + (size_t)ti_u32_uniform(t.p_off) * (size_t)d_u;
    sk_moe_dispatch_p<false>(ti_u32_uniform(t.dn_code), W, q12, ds4, Y, d_u, d_u, ti_u32_uniform(t.mg), hi_u, row, (uint32_t)ti_u32_uniform(t.p_off), 0u);
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void f32_row_gemv_4w_r2_spec(
    float sh[4][2][8],
    const float* __restrict__ wr0,
    const float* __restrict__ wr1,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k4 = K >> 2;
    const float4* w0_4 = reinterpret_cast<const float4*>(wr0);
    const float4* w1_4 = reinterpret_cast<const float4*>(wr1);
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float acc0[M_CAP];
    float acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

#pragma unroll 1
    for (int i = tid; i < k4; i += 128) {
        const float4 w0 = __ldg(w0_4 + i);
        const float4 w1 = __ldg(w1_4 + i);
        const float4* xi = x4 + i;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                const float4 x = __ldg(xi + (size_t)m * k4);
                acc0[m] += w0.x * x.x + w0.y * x.y + w0.z * x.z + w0.w * x.w;
                acc1[m] += w1.x * x.x + w1.y * x.y + w1.z * x.z + w1.w * x.w;
            }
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

