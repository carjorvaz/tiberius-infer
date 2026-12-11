__device__ __forceinline__ float sk_soa8_half_bias_dyn(int code) {
    if (code == 3) return 3.5f;
    if (code == 4) return 7.5f;
    if (code == 5) return 15.5f;
    if (code == 6) return 31.5f;
    return 0.0f;
}

__device__ __forceinline__ void sk_soa8_load_4rows_dyn(
    int code,
    const uint8_t* __restrict__ sb,
    int q,
    int g,
    int lane,
    int w_lo[4],
    int w_hi[4],
    float eff[4]
) {
    if (code == 4) sk_soa8_load_4rows<4>(sb, q, g, lane, w_lo, w_hi, eff);
    else if (code == 3) sk_soa8_load_4rows<3>(sb, q, g, lane, w_lo, w_hi, eff);
    else if (code == 6) sk_soa8_load_4rows<6>(sb, q, g, lane, w_lo, w_hi, eff);
    else if (code == 5) sk_soa8_load_4rows<5>(sb, q, g, lane, w_lo, w_hi, eff);
    else sk_soa8_load_4rows<8>(sb, q, g, lane, w_lo, w_hi, eff);
}

__device__ __forceinline__ void sk_soa8_load_2rows_dyn(
    int code,
    const uint8_t* __restrict__ sb,
    int q,
    int half,
    int g,
    int lane,
    int& w0_lo,
    int& w0_hi,
    int& w1_lo,
    int& w1_hi,
    float& eff0,
    float& eff1
) {
    if (code == 4) sk_soa8_load_2rows<4>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
    else if (code == 3) sk_soa8_load_2rows<3>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
    else if (code == 6) sk_soa8_load_2rows<6>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
    else if (code == 5) sk_soa8_load_2rows<5>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
    else sk_soa8_load_2rows<8>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
}

__device__ __forceinline__ void sk_soa8_accum_4rows_dyn4(
    int code,
    int hi,
    const int w_lo[4],
    const int w_hi[4],
    const float eff[4],
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[4],
    float acc1[4],
    float acc2[4],
    float acc3[4],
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
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            if (hi) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w_lo[0], x12.z, dp4a_s32(w_hi[0], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[0], x12.x, dp4a_s32(w_hi[0], x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w_lo[1], x12.z, dp4a_s32(w_hi[1], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[1], x12.x, dp4a_s32(w_hi[1], x12.y, 0)));
                const float t2 = fmaf(ds.y, (float)dp4a_s32(w_lo[2], x12.z, dp4a_s32(w_hi[2], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[2], x12.x, dp4a_s32(w_hi[2], x12.y, 0)));
                const float t3 = fmaf(ds.y, (float)dp4a_s32(w_lo[3], x12.z, dp4a_s32(w_hi[3], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[3], x12.x, dp4a_s32(w_hi[3], x12.y, 0)));
                acc0[m] = fmaf(eff[0], t0, acc0[m]);
                acc1[m] = fmaf(eff[1], t1, acc1[m]);
                acc2[m] = fmaf(eff[2], t2, acc2[m]);
                acc3[m] = fmaf(eff[3], t3, acc3[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w_lo[0], x1.x, dp4a_s32(w_hi[0], x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w_lo[1], x1.x, dp4a_s32(w_hi[1], x1.y, 0));
                const float d2 = ds.x * (float)dp4a_s32(w_lo[2], x1.x, dp4a_s32(w_hi[2], x1.y, 0));
                const float d3 = ds.x * (float)dp4a_s32(w_lo[3], x1.x, dp4a_s32(w_hi[3], x1.y, 0));
                acc0[m] = fmaf(eff[0], d0, acc0[m]);
                acc1[m] = fmaf(eff[1], d1, acc1[m]);
                acc2[m] = fmaf(eff[2], d2, acc2[m]);
                acc3[m] = fmaf(eff[3], d3, acc3[m]);
            }
            if (code != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff[0], neg_s, acc0[m]);
                acc1[m] = fmaf(eff[1], neg_s, acc1[m]);
                acc2[m] = fmaf(eff[2], neg_s, acc2[m]);
                acc3[m] = fmaf(eff[3], neg_s, acc3[m]);
            }
        }
    }
}

template <int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_accum_4rows_dyn_m(
    int code,
    const int w_lo[4],
    const int w_hi[4],
    const float eff[4],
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
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            if constexpr (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w_lo[0], x12.z, dp4a_s32(w_hi[0], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[0], x12.x, dp4a_s32(w_hi[0], x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w_lo[1], x12.z, dp4a_s32(w_hi[1], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[1], x12.x, dp4a_s32(w_hi[1], x12.y, 0)));
                const float t2 = fmaf(ds.y, (float)dp4a_s32(w_lo[2], x12.z, dp4a_s32(w_hi[2], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[2], x12.x, dp4a_s32(w_hi[2], x12.y, 0)));
                const float t3 = fmaf(ds.y, (float)dp4a_s32(w_lo[3], x12.z, dp4a_s32(w_hi[3], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[3], x12.x, dp4a_s32(w_hi[3], x12.y, 0)));
                acc0[m] = fmaf(eff[0], t0, acc0[m]);
                acc1[m] = fmaf(eff[1], t1, acc1[m]);
                acc2[m] = fmaf(eff[2], t2, acc2[m]);
                acc3[m] = fmaf(eff[3], t3, acc3[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w_lo[0], x1.x, dp4a_s32(w_hi[0], x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w_lo[1], x1.x, dp4a_s32(w_hi[1], x1.y, 0));
                const float d2 = ds.x * (float)dp4a_s32(w_lo[2], x1.x, dp4a_s32(w_hi[2], x1.y, 0));
                const float d3 = ds.x * (float)dp4a_s32(w_lo[3], x1.x, dp4a_s32(w_hi[3], x1.y, 0));
                acc0[m] = fmaf(eff[0], d0, acc0[m]);
                acc1[m] = fmaf(eff[1], d1, acc1[m]);
                acc2[m] = fmaf(eff[2], d2, acc2[m]);
                acc3[m] = fmaf(eff[3], d3, acc3[m]);
            }
            if (code != 8 && l == 0) {
                const float dz = -half_bias * ds.z;
                acc0[m] = fmaf(eff[0], dz, acc0[m]);
                acc1[m] = fmaf(eff[1], dz, acc1[m]);
                acc2[m] = fmaf(eff[2], dz, acc2[m]);
                acc3[m] = fmaf(eff[3], dz, acc3[m]);
            }
        }
    }
}

__device__ __forceinline__ void sk_soa8_accum_4rows_dyn8(
    int code,
    int hi,
    const int w_lo[4],
    const int w_hi[4],
    const float eff[4],
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[8],
    float acc1[8],
    float acc2[8],
    float acc3[8],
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
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            if (hi) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w_lo[0], x12.z, dp4a_s32(w_hi[0], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[0], x12.x, dp4a_s32(w_hi[0], x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w_lo[1], x12.z, dp4a_s32(w_hi[1], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[1], x12.x, dp4a_s32(w_hi[1], x12.y, 0)));
                const float t2 = fmaf(ds.y, (float)dp4a_s32(w_lo[2], x12.z, dp4a_s32(w_hi[2], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[2], x12.x, dp4a_s32(w_hi[2], x12.y, 0)));
                const float t3 = fmaf(ds.y, (float)dp4a_s32(w_lo[3], x12.z, dp4a_s32(w_hi[3], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[3], x12.x, dp4a_s32(w_hi[3], x12.y, 0)));
                acc0[m] = fmaf(eff[0], t0, acc0[m]);
                acc1[m] = fmaf(eff[1], t1, acc1[m]);
                acc2[m] = fmaf(eff[2], t2, acc2[m]);
                acc3[m] = fmaf(eff[3], t3, acc3[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w_lo[0], x1.x, dp4a_s32(w_hi[0], x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w_lo[1], x1.x, dp4a_s32(w_hi[1], x1.y, 0));
                const float d2 = ds.x * (float)dp4a_s32(w_lo[2], x1.x, dp4a_s32(w_hi[2], x1.y, 0));
                const float d3 = ds.x * (float)dp4a_s32(w_lo[3], x1.x, dp4a_s32(w_hi[3], x1.y, 0));
                acc0[m] = fmaf(eff[0], d0, acc0[m]);
                acc1[m] = fmaf(eff[1], d1, acc1[m]);
                acc2[m] = fmaf(eff[2], d2, acc2[m]);
                acc3[m] = fmaf(eff[3], d3, acc3[m]);
            }
            if (code != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff[0], neg_s, acc0[m]);
                acc1[m] = fmaf(eff[1], neg_s, acc1[m]);
                acc2[m] = fmaf(eff[2], neg_s, acc2[m]);
                acc3[m] = fmaf(eff[3], neg_s, acc3[m]);
            }
        }
    }
}

__device__ __forceinline__ void sk_soa8_accum_2rows_dyn8(
    int code,
    int hi,
    int w0_lo,
    int w0_hi,
    float eff0,
    int w1_lo,
    int w1_hi,
    float eff1,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[8],
    float acc1[8],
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
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            if (hi) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w0_lo, x12.z, dp4a_s32(w0_hi, x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w0_lo, x12.x, dp4a_s32(w0_hi, x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w1_lo, x12.z, dp4a_s32(w1_hi, x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w1_lo, x12.x, dp4a_s32(w1_hi, x12.y, 0)));
                acc0[m] = fmaf(eff0, t0, acc0[m]);
                acc1[m] = fmaf(eff1, t1, acc1[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w0_lo, x1.x, dp4a_s32(w0_hi, x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w1_lo, x1.x, dp4a_s32(w1_hi, x1.y, 0));
                acc0[m] = fmaf(eff0, d0, acc0[m]);
                acc1[m] = fmaf(eff1, d1, acc1[m]);
            }
            if (code != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff0, neg_s, acc0[m]);
                acc1[m] = fmaf(eff1, neg_s, acc1[m]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_attn_qkvg_soa8_m4(
    const uint8_t* __restrict__ W_qa,
    float* __restrict__ Y_qa,
    int N_qa,
    int c_qa,
    const uint8_t* __restrict__ W_kva,
    float* __restrict__ Y_kva,
    int N_kva,
    int c_kva,
    const uint8_t* __restrict__ W_g,
    float* __restrict__ Y_g,
    int N_g,
    int c_g,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi_qkv
) {
    __shared__ float sh[4][4][4];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_qa = N_qa >> 2;
    const int b_kva = N_kva >> 2;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int g = lane >> 3;
    const int l = lane & 7;

    const bool is_gate = (bx >= b_qa + b_kva);
    const uint8_t* W = is_gate ? W_g : ((bx < b_qa) ? W_qa : W_kva);
    float* Y = is_gate ? Y_g : ((bx < b_qa) ? Y_qa : Y_kva);
    const int N = is_gate ? N_g : ((bx < b_qa) ? N_qa : N_kva);
    const int code = is_gate ? c_g : ((bx < b_qa) ? c_qa : c_kva);
    const int hi = is_gate ? 0 : hi_qkv;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);

    const int g_half = is_gate
        ? ((bx - b_qa - b_kva) * 4 + warp)
        : ((bx < b_qa) ? bx : (bx - b_qa));
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;

    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    float acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    const int s0 = is_gate ? 0 : warp;
    const int s_step = is_gate ? 1 : 4;
    for (int s = s0; s < n_sb; s += s_step) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_dyn4(
            code, hi, w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                if (is_gate) {
                    *reinterpret_cast<float4*>(Y + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                } else {
                    sh[warp][0][m] = v0;
                    sh[warp][1][m] = v1;
                    sh[warp][2][m] = v2;
                    sh[warp][3][m] = v3;
                }
            }
        }
    }
    if (!is_gate) {
        __syncthreads();
        if (warp == 0 && lane < 16) {
            const int r = lane >> 2;
            const int m = lane & 3;
            if (m < M) {
                Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_attn_qkvg_soa8_m8(
    const uint8_t* __restrict__ W_qa,
    float* __restrict__ Y_qa,
    int N_qa,
    int c_qa,
    const uint8_t* __restrict__ W_kva,
    float* __restrict__ Y_kva,
    int N_kva,
    int c_kva,
    const uint8_t* __restrict__ W_g,
    float* __restrict__ Y_g,
    int N_g,
    int c_g,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi_qkv
) {
    __shared__ float sh[4][2][8];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_qa = N_qa >> 1;
    const int b_kva = N_kva >> 1;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int g = lane >> 3;
    const int l = lane & 7;

    const bool is_gate = (bx >= b_qa + b_kva);
    const uint8_t* W = is_gate ? W_g : ((bx < b_qa) ? W_qa : W_kva);
    float* Y = is_gate ? Y_g : ((bx < b_qa) ? Y_qa : Y_kva);
    const int N = is_gate ? N_g : ((bx < b_qa) ? N_qa : N_kva);
    const int code = is_gate ? c_g : ((bx < b_qa) ? c_qa : c_kva);
    const int hi = is_gate ? 0 : hi_qkv;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);

    const int g_pair = is_gate
        ? ((bx - b_qa - b_kva) * 4 + warp)
        : ((bx < b_qa) ? bx : (bx - b_qa));
    const int tile = g_pair >> 2;
    const int q = (g_pair >> 1) & 1;
    const int half = g_pair & 1;
    if (g_pair * 2 + 1 >= N) return;

    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    float acc0[8], acc1[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f;
    }

    const int s0 = is_gate ? 0 : warp;
    const int s_step = is_gate ? 1 : 4;
    for (int s = s0; s < n_sb; s += s_step) {
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_soa8_load_2rows_dyn(
            code, tile_ptr + (size_t)s * sb8_bytes, q, half, g, lane,
            w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1
        );
        sk_soa8_accum_2rows_dyn8(
            code, hi, w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4 + half * 2;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            float v0 = acc0[m], v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                if (is_gate) {
                    *reinterpret_cast<float2*>(Y + (size_t)m * N + row0) = make_float2(v0, v1);
                } else {
                    sh[warp][0][m] = v0;
                    sh[warp][1][m] = v1;
                }
            }
        }
    }
    if (!is_gate) {
        __syncthreads();
        if (warp == 0 && lane < 16) {
            const int r = lane >> 3;
            const int m = lane & 7;
            if (m < M) {
                Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_mlp_rg_rd_soa8_m4(
    const uint8_t* __restrict__ W_rg,
    float* __restrict__ Y_rg,
    int N_rg,
    int c_rg,
    const uint8_t* __restrict__ W_rd,
    float* __restrict__ Y_rd,
    int N_rd,
    int c_rd,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][4];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_rg = N_rg >> 2;
    const bool is_rd = (bx >= b_rg);
    const uint8_t* W = is_rd ? W_rd : W_rg;
    float* Y = is_rd ? Y_rd : Y_rg;
    const int N = is_rd ? N_rd : N_rg;
    const int code = is_rd ? c_rd : c_rg;
    const int g_half = is_rd ? (bx - b_rg) : bx;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_dyn4(
            code, hi, w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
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
    if (warp == 0 && lane < 16) {
        const int r = lane >> 2;
        const int m = lane & 3;
        if (m < M) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_mlp_rg_rd_soa8_m8(
    const uint8_t* __restrict__ W_rg,
    float* __restrict__ Y_rg,
    int N_rg,
    int c_rg,
    const uint8_t* __restrict__ W_rd,
    float* __restrict__ Y_rd,
    int N_rd,
    int c_rd,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][2][8];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_rg = N_rg >> 1;
    const bool is_rd = (bx >= b_rg);
    const uint8_t* W = is_rd ? W_rd : W_rg;
    float* Y = is_rd ? Y_rd : Y_rg;
    const int N = is_rd ? N_rd : N_rg;
    const int code = is_rd ? c_rd : c_rg;
    const int g_pair = is_rd ? (bx - b_rg) : bx;
    const int tile = g_pair >> 2;
    const int q = (g_pair >> 1) & 1;
    const int half = g_pair & 1;
    if (g_pair * 2 + 1 >= N) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[8], acc1[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_soa8_load_2rows_dyn(
            code, tile_ptr + (size_t)s * sb8_bytes, q, half, g, lane,
            w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1
        );
        sk_soa8_accum_2rows_dyn8(
            code, hi, w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4 + half * 2;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            float v0 = acc0[m], v1 = acc1[m];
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
        if (m < M) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_soa8_tile8_to_smem(
    const uint8_t* __restrict__ tile_ptr,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float s_out[8][64],
    int warp,
    int K,
    int M,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const int g = lane >> 3;
    const int l = lane & 7;

    for (int q = 0; q < 2; ++q) {
        float a0[M_CAP], a1[M_CAP], a2[M_CAP], a3[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
        }
        for (int s = 0; s < n_sb; ++s) {
            int w_lo[4], w_hi[4];
            float eff[4];
            sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
            sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, INDIRECT>(
                w_lo, w_hi, eff, q12, ds4, a0, a1, a2, a3,
                s, g, l, nb, k8_stride, M, half_bias, tok_lo, tok_hi
            );
        }
        const int rbase = warp * 8 + q * 4;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                    v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                    v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                }
                if (lane == 0) {
                    s_out[m][rbase + 0] = v0;
                    s_out[m][rbase + 1] = v1;
                    s_out[m][rbase + 2] = v2;
                    s_out[m][rbase + 3] = v3;
                }
            }
        }
    }
}

template <bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_soa8_tile8_dispatch(
    int code,
    const uint8_t* __restrict__ tile_ptr,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float s_out[8][64],
    int warp,
    int K,
    int M,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    if (M == 1) {
        if (code == 4) sk_soa8_tile8_to_smem<4, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
        else if (code == 5) sk_soa8_tile8_to_smem<5, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
        else if (code == 6) sk_soa8_tile8_to_smem<6, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
        else if (code == 3) sk_soa8_tile8_to_smem<3, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
        else sk_soa8_tile8_to_smem<8, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
    } else if (M <= 4) {
        if (code == 4) sk_soa8_tile8_to_smem<4, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 5) sk_soa8_tile8_to_smem<5, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 6) sk_soa8_tile8_to_smem<6, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 3) sk_soa8_tile8_to_smem<3, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else sk_soa8_tile8_to_smem<8, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
    } else {
        if (code == 4) sk_soa8_tile8_to_smem<4, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 5) sk_soa8_tile8_to_smem<5, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 6) sk_soa8_tile8_to_smem<6, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 3) sk_soa8_tile8_to_smem<3, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else sk_soa8_tile8_to_smem<8, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_moe_batched_gu_swiglu_q8_soa8(
    const GpuMoeTask* __restrict__ tasks,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    int4* __restrict__ q12_mid,
    float4* __restrict__ ds4_mid,
    int D,
    int n_tasks,
    float limit,
    int hi
) {
    __shared__ float s_g[8][64];
    __shared__ float s_u[8][64];
    const int blk64 = (int)blockIdx.x;
    const int ti = (int)blockIdx.y;
    if (ti >= n_tasks || blk64 * 64 >= D) return;

    const GpuMoeTask t = tasks[ti];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = D >> 8;
    const size_t tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(t.gu_code);
    const int tile_g = blk64 * 8 + warp;
    const int tile_u = tile_g + (D >> 3);
    const uint8_t* W = reinterpret_cast<const uint8_t*>(t.w_gu);

    if (hi) {
        sk_soa8_tile8_dispatch<true, true>(
            t.gu_code, W + (size_t)tile_g * tile_bytes, q12_in, ds4_in, s_g,
            warp, D, t.mg, t.tok_lo, t.tok_hi
        );
        sk_soa8_tile8_dispatch<true, true>(
            t.gu_code, W + (size_t)tile_u * tile_bytes, q12_in, ds4_in, s_u,
            warp, D, t.mg, t.tok_lo, t.tok_hi
        );
    } else {
        sk_soa8_tile8_dispatch<false, true>(
            t.gu_code, W + (size_t)tile_g * tile_bytes, q12_in, ds4_in, s_g,
            warp, D, t.mg, t.tok_lo, t.tok_hi
        );
        sk_soa8_tile8_dispatch<false, true>(
            t.gu_code, W + (size_t)tile_u * tile_bytes, q12_in, ds4_in, s_u,
            warp, D, t.mg, t.tok_lo, t.tok_hi
        );
    }
    __syncthreads();

    if (warp < t.mg) {
        const uint16_t* sq = reinterpret_cast<const uint16_t*>(t.sq_fp16);
        const uint32_t sq2 = __ldg(reinterpret_cast<const uint32_t*>(sq + blk64 * 64) + lane);
        const float sq0 = fp16_bits_to_f32((uint16_t)(sq2 & 0xFFFFu));
        const float sq1 = fp16_bits_to_f32((uint16_t)(sq2 >> 16));
        const float g0 = s_g[warp][lane * 2];
        const float g1 = s_g[warp][lane * 2 + 1];
        const float u0 = s_u[warp][lane * 2];
        const float u1 = s_u[warp][lane * 2 + 1];

        const float si0 = fminf(__fdiv_rn(g0, 1.0f + expf_poly_cpu(-g0)), limit);
        const float si1 = fminf(__fdiv_rn(g1, 1.0f + expf_poly_cpu(-g1)), limit);
        const float uc0 = fmaxf(-limit, fminf(limit, u0));
        const float uc1 = fmaxf(-limit, fminf(limit, u1));
        const float v0 = __fdiv_rn(si0 * uc0, sq0);
        const float v1 = __fdiv_rn(si1 * uc1, sq1);

        const int p = t.p_off + warp;
        const int nb = D >> 6;
        const size_t qoff = (size_t)p * (D >> 3) + (size_t)blk64 * 8;
        const size_t doff = (size_t)p * nb + blk64;
        quantize_q8_1_warp_p(v0, v1, q12_mid + qoff, ds4_mid + doff, lane, hi);
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_moe_dn_soa8_core(
    const uint8_t* __restrict__ tile_ptr,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int D,
    int M,
    int q,
    int row0,
    uint32_t p_off
) {
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = D >> 8;
    const int nb = D >> 6;
    const int k8_stride = D >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const int g = lane >> 3;
    const int l = lane & 7;

    float a0[M_CAP], a1[M_CAP], a2[M_CAP], a3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
    }
    for (int s = 0; s < n_sb; ++s) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w_lo, w_hi, eff, q12, ds4, a0, a1, a2, a3,
            s, g, l, nb, k8_stride, M, half_bias, p_off, 0u
        );
    }
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                *reinterpret_cast<float4*>(Y + (size_t)m * D + row0) = make_float4(v0, v1, v2, v3);
            }
        }
    }
}

template <bool HI>
__device__ __forceinline__ void sk_moe_dn_soa8_dispatch(
    int code,
    const uint8_t* __restrict__ tile_ptr,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int D,
    int M,
    int q,
    int row0,
    uint32_t p_off
) {
    if (M == 1) {
        if (code == 4) sk_moe_dn_soa8_core<4, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
        else if (code == 5) sk_moe_dn_soa8_core<5, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
        else if (code == 6) sk_moe_dn_soa8_core<6, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
        else if (code == 3) sk_moe_dn_soa8_core<3, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
        else sk_moe_dn_soa8_core<8, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
    } else if (M <= 4) {
        if (code == 4) sk_moe_dn_soa8_core<4, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 5) sk_moe_dn_soa8_core<5, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 6) sk_moe_dn_soa8_core<6, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 3) sk_moe_dn_soa8_core<3, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else sk_moe_dn_soa8_core<8, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
    } else {
        if (code == 4) sk_moe_dn_soa8_core<4, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 5) sk_moe_dn_soa8_core<5, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 6) sk_moe_dn_soa8_core<6, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 3) sk_moe_dn_soa8_core<3, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else sk_moe_dn_soa8_core<8, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_moe_batched_dn_soa8(
    const GpuMoeTask* __restrict__ tasks,
    const int4* __restrict__ q12_mid,
    const float4* __restrict__ ds4_mid,
    float* __restrict__ y_pairs,
    int D,
    int n_tasks,
    int hi
) {
    const int ti = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int g_half = (int)blockIdx.x * 4 + warp;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    const int row0 = tile * 8 + q * 4;
    if (ti >= n_tasks || row0 + 3 >= D) return;

    const GpuMoeTask t = tasks[ti];
    const int n_sb = D >> 8;
    const size_t tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(t.dn_code);
    const uint8_t* tile_ptr = reinterpret_cast<const uint8_t*>(t.w_dn) + (size_t)tile * tile_bytes;
    float* Y = y_pairs + (size_t)t.p_off * D;
    if (hi) {
        sk_moe_dn_soa8_dispatch<true>(t.dn_code, tile_ptr, q12_mid, ds4_mid, Y, D, t.mg, q, row0, (uint32_t)t.p_off);
    } else {
        sk_moe_dn_soa8_dispatch<false>(t.dn_code, tile_ptr, q12_mid, ds4_mid, Y, D, t.mg, q, row0, (uint32_t)t.p_off);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_sh_gate_up_swiglu_q8_soa8(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int N,
    int K,
    int M,
    int g_code,
    int u_code,
    int hi
) {
    __shared__ float s_g[8][64];
    __shared__ float s_u[8][64];
    const int blk64 = (int)blockIdx.x;
    if (blk64 * 64 >= N || M <= 0 || M > 8) return;

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const size_t g_tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(g_code);
    const size_t u_tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(u_code);
    const int tile = blk64 * 8 + warp;

    if (hi) {
        sk_soa8_tile8_dispatch<true, false>(
            g_code, Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, M, 0u, 0u
        );
        sk_soa8_tile8_dispatch<true, false>(
            u_code, Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, M, 0u, 0u
        );
    } else {
        sk_soa8_tile8_dispatch<false, false>(
            g_code, Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, M, 0u, 0u
        );
        sk_soa8_tile8_dispatch<false, false>(
            u_code, Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, M, 0u, 0u
        );
    }
    __syncthreads();

    if (warp < M) {
        const float g0 = s_g[warp][lane * 2];
        const float g1 = s_g[warp][lane * 2 + 1];
        const float u0 = s_u[warp][lane * 2];
        const float u1 = s_u[warp][lane * 2 + 1];
        const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
        const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
        const int nb_out = N >> 6;
        const size_t qoff = (size_t)warp * (N >> 3) + (size_t)blk64 * 8;
        const size_t doff = (size_t)warp * nb_out + blk64;
        quantize_q8_1_warp_p(v0, v1, q12_out + qoff, ds4_out + doff, lane, hi);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_expert_accum_q8(
    const float* __restrict__ y_pairs,
    const int32_t* __restrict__ pos_of,
    const float* __restrict__ weights,
    const float* __restrict__ cpu_add_opt,
    const int32_t* __restrict__ has_cpu_flag_opt,
    float* __restrict__ z_out_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int M,
    int top_k,
    int D,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int b = (int)blockIdx.x * 4 + warp;
    const int m = (int)blockIdx.y;
    if (m >= M || b * 64 >= D) return;

    const int d2 = b * 32 + lane;
    const int d_half = D >> 1;
    const bool use_cpu = (cpu_add_opt != nullptr)
        && (has_cpu_flag_opt == nullptr || __ldg(has_cpu_flag_opt) != 0);
    float2 acc = use_cpu
        ? __ldg(reinterpret_cast<const float2*>(cpu_add_opt) + (size_t)m * d_half + d2)
        : make_float2(0.0f, 0.0f);

    const int32_t* pos_m = pos_of + (size_t)m * top_k;
    const float* w_m = weights + (size_t)m * top_k;
    const float2* yp2 = reinterpret_cast<const float2*>(y_pairs);
    for (int s = 0; s < top_k; ++s) {
        const int p = __ldg(pos_m + s);
        if (p >= 0) {
            const float w = __ldg(w_m + s);
            const float2 yv = __ldg(yp2 + (size_t)p * d_half + d2);
            acc.x = fmaf(w, yv.x, acc.x);
            acc.y = fmaf(w, yv.y, acc.y);
        }
    }
    if (z_out_opt != nullptr) {
        reinterpret_cast<float2*>(z_out_opt)[(size_t)m * d_half + d2] = acc;
    }
    const int nb = D >> 6;
    const size_t qoff = (size_t)m * (D >> 3) + (size_t)b * 8;
    const size_t doff = (size_t)m * nb + b;
    quantize_q8_1_warp_p(acc.x, acc.y, q12_out + qoff, ds4_out + doff, lane, hi);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_sh_gate_up_sk4_part_soa8(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    float* __restrict__ part_buf,
    int N,
    int K,
    int M,
    int g_code,
    int u_code,
    int hi
) {
    const int blk64 = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    if (blk64 * 64 >= N || sp >= 4 || M <= 0 || M > 8) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int tile = blk64 * 8 + warp;
    const int g = lane >> 3;
    const int l = lane & 7;

    for (int is_up = 0; is_up < 2; ++is_up) {
        const uint8_t* W = is_up ? Wu : Wg;
        const int code = is_up ? u_code : g_code;
        const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
        const float half_bias = sk_soa8_half_bias_dyn(code);
        const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
        float* dst_sp = part_buf + (size_t)(is_up * 4 + sp) * (size_t)M * (size_t)N;

        if (M <= 4) {
            for (int q = 0; q < 2; ++q) {
                float a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
                }
                for (int s = sp; s < n_sb; s += 4) {
                    int w_lo[4], w_hi[4];
                    float eff[4];
                    sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
                    sk_soa8_accum_4rows_dyn4(
                        code, hi, w_lo, w_hi, eff, q12_in, ds4_in, a0, a1, a2, a3,
                        s, g, l, nb, k8_stride, M, half_bias
                    );
                }
                const int row0 = tile * 8 + q * 4;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < M) {
                        float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                        }
                        if (lane == 0) {
                            *reinterpret_cast<float4*>(dst_sp + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                        }
                    }
                }
            }
        } else {
            for (int q = 0; q < 2; ++q) {
                float a0[8], a1[8], a2[8], a3[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
                }
                for (int s = sp; s < n_sb; s += 4) {
                    int w_lo[4], w_hi[4];
                    float eff[4];
                    sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
                    sk_soa8_accum_4rows_dyn8(
                        code, hi, w_lo, w_hi, eff, q12_in, ds4_in, a0, a1, a2, a3,
                        s, g, l, nb, k8_stride, M, half_bias
                    );
                }
                const int row0 = tile * 8 + q * 4;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) {
                        float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                        }
                        if (lane == 0) {
                            *reinterpret_cast<float4*>(dst_sp + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 8) void k_sh_gate_up_sk4_finish_q8(
    const float* __restrict__ part_buf,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int N,
    int M,
    int hi
) {
    const int blk64 = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (blk64 * 64 >= N || m >= M) return;

    const size_t stride_sp = (size_t)M * (size_t)N;
    const size_t row_off = (size_t)m * (size_t)N + (size_t)blk64 * 64;
    const float2* g0p = reinterpret_cast<const float2*>(part_buf + 0 * stride_sp + row_off);
    const float2* g1p = reinterpret_cast<const float2*>(part_buf + 1 * stride_sp + row_off);
    const float2* g2p = reinterpret_cast<const float2*>(part_buf + 2 * stride_sp + row_off);
    const float2* g3p = reinterpret_cast<const float2*>(part_buf + 3 * stride_sp + row_off);
    const float2* u0p = reinterpret_cast<const float2*>(part_buf + 4 * stride_sp + row_off);
    const float2* u1p = reinterpret_cast<const float2*>(part_buf + 5 * stride_sp + row_off);
    const float2* u2p = reinterpret_cast<const float2*>(part_buf + 6 * stride_sp + row_off);
    const float2* u3p = reinterpret_cast<const float2*>(part_buf + 7 * stride_sp + row_off);

    const float2 ga = __ldg(g0p + lane);
    const float2 gb = __ldg(g1p + lane);
    const float2 gc = __ldg(g2p + lane);
    const float2 gd = __ldg(g3p + lane);
    const float g0 = ((ga.x + gb.x) + gc.x) + gd.x;
    const float g1 = ((ga.y + gb.y) + gc.y) + gd.y;

    const float2 ua = __ldg(u0p + lane);
    const float2 ub = __ldg(u1p + lane);
    const float2 uc = __ldg(u2p + lane);
    const float2 ud = __ldg(u3p + lane);
    const float u0 = ((ua.x + ub.x) + uc.x) + ud.x;
    const float u1 = ((ua.y + ub.y) + uc.y) + ud.y;

    const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
    const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
    const int nb_out = N >> 6;
    const size_t qoff = (size_t)m * (N >> 3) + (size_t)blk64 * 8;
    const size_t doff = (size_t)m * nb_out + blk64;
    quantize_q8_1_warp_p(v0, v1, q12_out + qoff, ds4_out + doff, lane, hi);
}

