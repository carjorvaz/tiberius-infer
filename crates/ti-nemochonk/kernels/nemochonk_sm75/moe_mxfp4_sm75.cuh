__device__ __forceinline__ uint32_t nc_soa16_extract_row_u32(uint4 qb4, int R) {
    const uint32_t sel = (uint32_t)(R | ((R + 4) << 4));
    const uint32_t lo2 = __byte_perm(qb4.x, qb4.y, sel);
    const uint32_t hi2 = __byte_perm(qb4.z, qb4.w, sel);
    return __byte_perm(lo2, hi2, 0x5410u);
}

__device__ __forceinline__ void nc_mxfp4_soa16_dp32_row(
    int R,
    const uint4 q0,
    const uint4 q1,
    const uint4 q2,
    const uint4 q3,
    const uint32_t e4,
    const int2 q8_0,
    const int2 q8_1,
    const int2 q8_2,
    const int2 q8_3,
    const float dy,
    float& acc
) {
    const float dw = nc_e8m0_to_fp32_half((uint8_t)((e4 >> (R * 8)) & 0xffu));
    int dp = nc_mxfp4_word_dp4a(nc_soa16_extract_row_u32(q0, R), q8_0.x, q8_2.x, 0);
    dp = nc_mxfp4_word_dp4a(nc_soa16_extract_row_u32(q1, R), q8_0.y, q8_2.y, dp);
    dp = nc_mxfp4_word_dp4a(nc_soa16_extract_row_u32(q2, R), q8_1.x, q8_3.x, dp);
    dp = nc_mxfp4_word_dp4a(nc_soa16_extract_row_u32(q3, R), q8_1.y, q8_3.y, dp);
    acc = fmaf(dw * dy, (float)dp, acc);
}

__device__ __forceinline__ void nc_mxfp4_soa16_dp32_4rows(
    const uint8_t* __restrict__ bp,
    int lane,
    const int2 q8_0,
    const int2 q8_1,
    const int2 q8_2,
    const int2 q8_3,
    const float dy,
    float& a0,
    float& a1,
    float& a2,
    float& a3
) {
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
    nc_mxfp4_soa16_dp32_row(0, q0, q1, q2, q3, e4, q8_0, q8_1, q8_2, q8_3, dy, a0);
    nc_mxfp4_soa16_dp32_row(1, q0, q1, q2, q3, e4, q8_0, q8_1, q8_2, q8_3, dy, a1);
    nc_mxfp4_soa16_dp32_row(2, q0, q1, q2, q3, e4, q8_0, q8_1, q8_2, q8_3, dy, a2);
    nc_mxfp4_soa16_dp32_row(3, q0, q1, q2, q3, e4, q8_0, q8_1, q8_2, q8_3, dy, a3);
}

__device__ __forceinline__ void nc_mxfp4_soa16_grouped_row(
    int R,
    const uint4 q0,
    const uint4 q1,
    const uint4 q2,
    const uint4 q3,
    const uint32_t e4,
    const nc_block_q8_1* __restrict__ x_base,
    int nb32,
    int b_ib,
    int m_cnt,
    int t0,
    int t1,
    int t2,
    int t3,
    float acc[4]
) {
    const float dw = nc_e8m0_to_fp32_half((uint8_t)((e4 >> (R * 8)) & 0xffu));
    const uint32_t r0 = nc_soa16_extract_row_u32(q0, R);
    const uint32_t r1 = nc_soa16_extract_row_u32(q1, R);
    const uint32_t r2 = nc_soa16_extract_row_u32(q2, R);
    const uint32_t r3 = nc_soa16_extract_row_u32(q3, R);
    const int w0_lo = nc_mxfp4_nibbles4_to_i8x4(r0 & 0x0f0f0f0fu);
    const int w0_hi = nc_mxfp4_nibbles4_to_i8x4((r0 >> 4) & 0x0f0f0f0fu);
    const int w1_lo = nc_mxfp4_nibbles4_to_i8x4(r1 & 0x0f0f0f0fu);
    const int w1_hi = nc_mxfp4_nibbles4_to_i8x4((r1 >> 4) & 0x0f0f0f0fu);
    const int w2_lo = nc_mxfp4_nibbles4_to_i8x4(r2 & 0x0f0f0f0fu);
    const int w2_hi = nc_mxfp4_nibbles4_to_i8x4((r2 >> 4) & 0x0f0f0f0fu);
    const int w3_lo = nc_mxfp4_nibbles4_to_i8x4(r3 & 0x0f0f0f0fu);
    const int w3_hi = nc_mxfp4_nibbles4_to_i8x4((r3 >> 4) & 0x0f0f0f0fu);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            int dp = __dp4a(w0_lo, x0.x, __dp4a(w0_hi, x2.x, 0));
            dp = __dp4a(w1_lo, x0.y, __dp4a(w1_hi, x2.y, dp));
            dp = __dp4a(w2_lo, x1.x, __dp4a(w2_hi, x3.x, dp));
            dp = __dp4a(w3_lo, x1.y, __dp4a(w3_hi, x3.y, dp));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }
}

__device__ __forceinline__ void nc_mxfp4_soa16_grouped8_row(
    int R,
    const uint4 q0,
    const uint4 q1,
    const uint4 q2,
    const uint4 q3,
    const uint32_t e4,
    const nc_block_q8_1* __restrict__ x_base,
    int nb32,
    int b_ib,
    int m_cnt,
    int t0,
    int t1,
    int t2,
    int t3,
    int t4,
    int t5,
    int t6,
    int t7,
    float acc[8]
) {
    const float dw = nc_e8m0_to_fp32_half((uint8_t)((e4 >> (R * 8)) & 0xffu));
    const uint32_t r0 = nc_soa16_extract_row_u32(q0, R);
    const uint32_t r1 = nc_soa16_extract_row_u32(q1, R);
    const uint32_t r2 = nc_soa16_extract_row_u32(q2, R);
    const uint32_t r3 = nc_soa16_extract_row_u32(q3, R);
    const int w0_lo = nc_mxfp4_nibbles4_to_i8x4(r0 & 0x0f0f0f0fu);
    const int w0_hi = nc_mxfp4_nibbles4_to_i8x4((r0 >> 4) & 0x0f0f0f0fu);
    const int w1_lo = nc_mxfp4_nibbles4_to_i8x4(r1 & 0x0f0f0f0fu);
    const int w1_hi = nc_mxfp4_nibbles4_to_i8x4((r1 >> 4) & 0x0f0f0f0fu);
    const int w2_lo = nc_mxfp4_nibbles4_to_i8x4(r2 & 0x0f0f0f0fu);
    const int w2_hi = nc_mxfp4_nibbles4_to_i8x4((r2 >> 4) & 0x0f0f0f0fu);
    const int w3_lo = nc_mxfp4_nibbles4_to_i8x4(r3 & 0x0f0f0f0fu);
    const int w3_hi = nc_mxfp4_nibbles4_to_i8x4((r3 >> 4) & 0x0f0f0f0fu);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : (m == 3) ? t3
                : (m == 4) ? t4 : (m == 5) ? t5 : (m == 6) ? t6 : t7;
            const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            int dp = __dp4a(w0_lo, x0.x, __dp4a(w0_hi, x2.x, 0));
            dp = __dp4a(w1_lo, x0.y, __dp4a(w1_hi, x2.y, dp));
            dp = __dp4a(w2_lo, x1.x, __dp4a(w2_hi, x3.x, dp));
            dp = __dp4a(w3_lo, x1.y, __dp4a(w3_hi, x3.y, dp));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }
}

template<int MT>
__device__ __forceinline__ void nc_gemv_mxfp4_raw_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb32 * 17u;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = sub_b; b < nb32; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 17u;
        const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
        const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
        const int w_lo = nc_mxfp4_nibbles4_to_i8x4(q4 & 0x0f0f0f0fu);
        const int w_hi = nc_mxfp4_nibbles4_to_i8x4((q4 >> 4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const nc_block_q8_1* yb = x_base + (size_t)m * (size_t)nb32 + b;
            const float dy = __ldg(&yb->ds.x);
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            const int dp = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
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

extern "C" {

__global__ void __launch_bounds__(256, 2) k_nc_moe_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M,
    int n_expert,
    int top_k,
    int bias_in_logit_space,
    int norm_topk_prob,
    float routed_scale
) {
    __shared__ float s_probs[512];
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_picked[16];
    __shared__ int32_t s_best;

    const int t = (int)blockIdx.x;
    if (t >= M || n_expert <= 0 || n_expert > 512 || top_k <= 0 || top_k > 16 || top_k > n_expert) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* lt = logits + (size_t)t * (size_t)n_expert;

    const int e0 = tid;
    const int e1 = tid + 256;
    int valid0 = (e0 < n_expert) ? 1 : 0;
    int valid1 = (e1 < n_expert) ? 1 : 0;
    float sel0 = -INFINITY;
    float sel1 = -INFINITY;

    if (valid0) {
        const float l = __ldg(lt + e0);
        const float p = nc_sigmoid_f32(l);
        const float b = (bias != nullptr) ? __ldg(bias + e0) : 0.0f;
        s_probs[e0] = p;
        sel0 = (bias_in_logit_space != 0) ? (l + b) : (p + b);
    }
    if (valid1) {
        const float l = __ldg(lt + e1);
        const float p = nc_sigmoid_f32(l);
        const float b = (bias != nullptr) ? __ldg(bias + e1) : 0.0f;
        s_probs[e1] = p;
        sel1 = (bias_in_logit_space != 0) ? (l + b) : (p + b);
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float v = -INFINITY;
        int32_t idx = -1;
        if (valid0) {
            v = sel0;
            idx = e0;
        }
        if (valid1 && (idx < 0 || sel1 > v || (sel1 == v && e1 < idx))) {
            v = sel1;
            idx = e1;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int32_t oidx = __shfl_down_sync(0xffffffffu, idx, off);
            if (oidx >= 0 && (idx < 0 || ov > v || (ov == v && oidx < idx))) {
                v = ov;
                idx = oidx;
            }
        }
        if (lane == 0) {
            s_wval[wid] = v;
            s_widx[wid] = idx;
        }
        __syncthreads();

        if (wid == 0) {
            float bv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t bidx = (lane < 8) ? s_widx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
                if (oidx >= 0 && (bidx < 0 || ov > bv || (ov == bv && oidx < bidx))) {
                    bv = ov;
                    bidx = oidx;
                }
            }
            if (lane == 0) {
                const int32_t best = (bidx >= 0) ? bidx : 0;
                s_picked[k] = best;
                s_best = best;
            }
        }
        __syncthreads();

        const int32_t chosen = s_best;
        if (e0 == chosen) {
            valid0 = 0;
        }
        if (e1 == chosen) {
            valid1 = 0;
        }
        __syncthreads();
    }

    if (tid == 0) {
        double prob_sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            prob_sum += (double)s_probs[s_picked[k]];
        }
        const double denom = (norm_topk_prob != 0)
            ? fmax(prob_sum, 6.103515625e-5)
            : 1.0;
        const double inv_denom = (double)routed_scale / denom;
        int32_t* dst_ids = out_ids + (size_t)t * (size_t)top_k;
        float* dst_w = out_weights + (size_t)t * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = s_picked[k];
            dst_ids[k] = id;
            dst_w[k] = (float)((double)s_probs[id] * inv_denom);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_router_gemv_topk(
    const float* __restrict__ w_gate_inp,
    const float* __restrict__ x_routed,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M,
    int D,
    int n_expert,
    int top_k,
    int bias_in_logit_space,
    int norm_topk_prob,
    float routed_scale
) {
    __shared__ float s_probs[512];
    __shared__ float s_sel[512];
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_picked[16];
    __shared__ int32_t s_best;

    const int t = (int)blockIdx.x;
    if (t >= M || D <= 0 || n_expert <= 0 || n_expert > 512 || top_k <= 0 || top_k > 16 || top_k > n_expert) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xt = x_routed + (size_t)t * (size_t)D;
    const bool vec4 = ((D & 3) == 0) && ((((uintptr_t)w_gate_inp | (uintptr_t)xt) & 15u) == 0u);

    for (int e = wid; e < n_expert; e += 8) {
        const float* wr = w_gate_inp + (size_t)e * (size_t)D;
        float acc = 0.0f;
        if (vec4) {
            for (int k = lane * 4; k < D; k += 128) {
                const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + k));
                const float4 xv = __ldg(reinterpret_cast<const float4*>(xt + k));
                acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
            }
        } else {
            for (int k = lane; k < D; k += 32) {
                acc = fmaf(__ldg(wr + k), __ldg(xt + k), acc);
            }
        }
        const float l = nc_warp_reduce_sum(acc);
        if (lane == 0) {
            const float p = nc_sigmoid_f32(l);
            const float b = (bias != nullptr) ? __ldg(bias + e) : 0.0f;
            s_probs[e] = p;
            s_sel[e] = (bias_in_logit_space != 0) ? (l + b) : (p + b);
        }
    }
    __syncthreads();

    const int e0 = tid;
    const int e1 = tid + 256;
    int valid0 = (e0 < n_expert) ? 1 : 0;
    int valid1 = (e1 < n_expert) ? 1 : 0;
    const float sel0 = valid0 ? s_sel[e0] : -INFINITY;
    const float sel1 = valid1 ? s_sel[e1] : -INFINITY;

    for (int k = 0; k < top_k; ++k) {
        float v = -INFINITY;
        int32_t idx = -1;
        if (valid0) {
            v = sel0;
            idx = e0;
        }
        if (valid1 && (idx < 0 || sel1 > v || (sel1 == v && e1 < idx))) {
            v = sel1;
            idx = e1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int32_t oidx = __shfl_down_sync(0xffffffffu, idx, off);
            if (oidx >= 0 && (idx < 0 || ov > v || (ov == v && oidx < idx))) {
                v = ov;
                idx = oidx;
            }
        }
        if (lane == 0) {
            s_wval[wid] = v;
            s_widx[wid] = idx;
        }
        __syncthreads();

        if (wid == 0) {
            float bv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t bidx = (lane < 8) ? s_widx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
                if (oidx >= 0 && (bidx < 0 || ov > bv || (ov == bv && oidx < bidx))) {
                    bv = ov;
                    bidx = oidx;
                }
            }
            if (lane == 0) {
                const int32_t best = (bidx >= 0) ? bidx : 0;
                s_picked[k] = best;
                s_best = best;
            }
        }
        __syncthreads();

        const int32_t chosen = s_best;
        if (e0 == chosen) {
            valid0 = 0;
        }
        if (e1 == chosen) {
            valid1 = 0;
        }
        __syncthreads();
    }

    if (tid == 0) {
        double prob_sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            prob_sum += (double)s_probs[s_picked[k]];
        }
        const double denom = (norm_topk_prob != 0)
            ? fmax(prob_sum, 6.103515625e-5)
            : 1.0;
        const double inv_denom = (double)routed_scale / denom;
        int32_t* dst_ids = out_ids + (size_t)t * (size_t)top_k;
        float* dst_w = out_weights + (size_t)t * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = s_picked[k];
            dst_ids[k] = id;
            dst_w[k] = (float)((double)s_probs[id] * inv_denom);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gemv_mxfp4_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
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
    const size_t x_stride = (size_t)(K >> 5) * sizeof(nc_block_q8_1);
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const uint8_t* xm = X_q8_1 + (size_t)m0 * x_stride;
        float* ym = Y + (size_t)m0 * (size_t)N;
        switch (mc) {
            case 1: nc_gemv_mxfp4_raw_impl<1>(W, xm, ym, n, N, K); break;
            case 2: nc_gemv_mxfp4_raw_impl<2>(W, xm, ym, n, N, K); break;
            case 3: nc_gemv_mxfp4_raw_impl<3>(W, xm, ym, n, N, K); break;
            case 4: nc_gemv_mxfp4_raw_impl<4>(W, xm, ym, n, N, K); break;
            case 5: nc_gemv_mxfp4_raw_impl<5>(W, xm, ym, n, N, K); break;
            case 6: nc_gemv_mxfp4_raw_impl<6>(W, xm, ym, n, N, K); break;
            case 7: nc_gemv_mxfp4_raw_impl<7>(W, xm, ym, n, N, K); break;
            default: nc_gemv_mxfp4_raw_impl<8>(W, xm, ym, n, N, K); break;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_dequant_mxfp4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int tid = (int)threadIdx.x;
    const int local_blk = tid >> 2;
    const int l = tid & 3;
    const int nb32 = K >> 5;
    const int blk_idx = (int)blockIdx.x * 64 + local_blk;
    if (blk_idx >= N * nb32 || nb32 <= 0) {
        return;
    }
    const uint8_t* blk = W + (size_t)blk_idx * 17u;
    const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
    const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
    const int w_lo = nc_mxfp4_nibbles4_to_i8x4(q4 & 0x0f0f0f0fu);
    const int w_hi = nc_mxfp4_nibbles4_to_i8x4((q4 >> 4) & 0x0f0f0f0fu);
    __half* out = dst + (size_t)blk_idx * 32u;
    nc_store_dequant4_f16_i8x4(out + l * 4, w_lo, dw);
    nc_store_dequant4_f16_i8x4(out + 16 + l * 4, w_hi, dw);
}

__global__ void __launch_bounds__(256, 4) k_nc_dequant_mxfp4_r4_f16(
    const uint8_t* __restrict__ W_r4,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int nb = K >> 5;
    if (N <= 0 || nb <= 0 || (K & 31) != 0) {
        return;
    }
    const int n_groups = (N + 3) >> 2;
    const int tid = (int)threadIdx.x;
    const int local_blk = tid >> 4;
    const int lane16 = tid & 15;
    const int sub_r = lane16 >> 2;
    const int w = lane16 & 3;
    const int blk_idx = (int)blockIdx.x * 16 + local_blk;
    if (blk_idx >= n_groups * nb) {
        return;
    }
    const int rg = blk_idx / nb;
    const int b = blk_idx - rg * nb;
    const int row = rg * 4 + sub_r;
    if (row >= N) {
        return;
    }
    const uint8_t* blk = W_r4 + (size_t)blk_idx * 68u;
    const uint32_t q4 = (((uintptr_t)W_r4 & 3u) == 0u)
        ? __ldg(reinterpret_cast<const uint32_t*>(blk + sub_r * 16 + w * 4))
        : nc_load_u32_unaligned_ldg(blk + sub_r * 16 + w * 4);
    const float dw = nc_e8m0_to_fp32_half(__ldg(blk + 64 + sub_r));
    const int w_lo = nc_mxfp4_nibbles4_to_i8x4(q4 & 0x0f0f0f0fu);
    const int w_hi = nc_mxfp4_nibbles4_to_i8x4((q4 >> 4) & 0x0f0f0f0fu);
    __half* out = dst + (size_t)row * (size_t)K + (size_t)b * 32u;
    nc_store_dequant4_f16_i8x4(out + w * 4, w_lo, dw);
    nc_store_dequant4_f16_i8x4(out + 16 + w * 4, w_hi, dw);
}

__global__ void __launch_bounds__(128, 4) k_nc_dequant_mxfp4_col_f16(
    const uint8_t* __restrict__ W_col,
    __half* __restrict__ dst,
    int N,
    int K
) {
    __shared__ int8_t s_q[32][33];
    __shared__ float s_scale[32];

    const int nb_cols = K >> 5;
    const int bg = (int)blockIdx.y;
    const int r_blk = (int)blockIdx.x;
    if (N <= 0 || nb_cols <= 0 || (K & 31) != 0 || bg >= nb_cols) {
        return;
    }
    const int n_full_r32 = N >> 5;
    const int rem_r = N & 31;
    const int n_r_tiles = n_full_r32 + ((rem_r > 0) ? 1 : 0);
    if (r_blk >= n_r_tiles) {
        return;
    }

    const int col_nb = n_full_r32 * 16 + ((rem_r + 1) >> 1);
    const size_t group_bytes = (size_t)N + 32u * (size_t)col_nb;
    const uint8_t* g = W_col + (size_t)bg * group_bytes;
    const uint8_t* scales = g;
    const uint8_t* cols_data = g + (size_t)N;

    const int tid = (int)threadIdx.x;
    const int c = tid >> 2;
    const int w = tid & 3;
    const int r_base = r_blk * 32;

    if (r_blk < n_full_r32) {
        if (tid < 32) {
            s_scale[tid] = nc_e8m0_to_fp32_half(__ldg(scales + r_base + tid));
        }
        const uint8_t* cp = cols_data + (size_t)c * (size_t)col_nb + (size_t)r_blk * 16u + w * 4;
        const uint32_t q4 = nc_load_u32_unaligned_ldg(cp);
        const uint32_t w_lo = (uint32_t)nc_mxfp4_nibbles4_to_i8x4(q4 & 0x0f0f0f0fu);
        const uint32_t w_hi = (uint32_t)nc_mxfp4_nibbles4_to_i8x4((q4 >> 4) & 0x0f0f0f0fu);
        const int r0 = w * 4;
        s_q[r0 + 0][c] = (int8_t)(w_lo & 0xffu);
        s_q[r0 + 1][c] = (int8_t)((w_lo >> 8) & 0xffu);
        s_q[r0 + 2][c] = (int8_t)((w_lo >> 16) & 0xffu);
        s_q[r0 + 3][c] = (int8_t)((w_lo >> 24) & 0xffu);
        s_q[16 + r0 + 0][c] = (int8_t)(w_hi & 0xffu);
        s_q[16 + r0 + 1][c] = (int8_t)((w_hi >> 8) & 0xffu);
        s_q[16 + r0 + 2][c] = (int8_t)((w_hi >> 16) & 0xffu);
        s_q[16 + r0 + 3][c] = (int8_t)((w_hi >> 24) & 0xffu);
    } else {
        if (tid < rem_r) {
            s_scale[tid] = nc_e8m0_to_fp32_half(__ldg(scales + r_base + tid));
        }
        const int n_pairs = (rem_r + 1) >> 1;
        const uint8_t* cp = cols_data + (size_t)c * (size_t)col_nb + (size_t)n_full_r32 * 16u;
        #pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const int pair = w * 4 + j;
            if (pair < n_pairs) {
                const uint32_t bval = (uint32_t)__ldg(cp + pair);
                const uint32_t w_lo = (uint32_t)nc_mxfp4_nibbles4_to_i8x4(bval & 0x0fu);
                const uint32_t w_hi = (uint32_t)nc_mxfp4_nibbles4_to_i8x4((bval >> 4) & 0x0fu);
                s_q[pair * 2][c] = (int8_t)(w_lo & 0xffu);
                if (pair * 2 + 1 < rem_r) {
                    s_q[pair * 2 + 1][c] = (int8_t)(w_hi & 0xffu);
                }
            }
        }
    }
    __syncthreads();

    const int r_loc = tid >> 2;
    const int seg = tid & 3;
    const int row = r_base + r_loc;
    if (row >= N) {
        return;
    }
    const float dw = s_scale[r_loc];
    const int8_t* qr = &s_q[r_loc][seg * 8];
    __align__(8) __half2 p0[2];
    p0[0] = __floats2half2_rn(dw * (float)qr[0], dw * (float)qr[1]);
    p0[1] = __floats2half2_rn(dw * (float)qr[2], dw * (float)qr[3]);
    __align__(8) __half2 p1[2];
    p1[0] = __floats2half2_rn(dw * (float)qr[4], dw * (float)qr[5]);
    p1[1] = __floats2half2_rn(dw * (float)qr[6], dw * (float)qr[7]);
    __half* out = dst + (size_t)row * (size_t)K + (size_t)bg * 32u + (size_t)seg * 8u;
    *reinterpret_cast<uint2*>(out) = *reinterpret_cast<const uint2*>(p0);
    *reinterpret_cast<uint2*>(out + 4) = *reinterpret_cast<const uint2*>(p1);
}

__global__ void k_nc_repack_mxfp4_soa16(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    if (tile >= (N >> 4) || (K & 255) != 0) {
        return;
    }
    const int nb = K >> 8;
    const int row_bytes = nb * 136;
    const size_t tile_bytes = (size_t)16 * (size_t)row_bytes;
    const uint8_t* src_tile = src + (size_t)tile * tile_bytes;
    uint8_t* dst_tile = dst + (size_t)tile * tile_bytes;

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int b_off = ib * 17;

    for (int b = wid; b < nb; b += 8) {
        uint8_t* bp = dst_tile + (size_t)b * 2176u;
        const uint8_t* r0 = src_tile + (size_t)(g * 4 + 0) * (size_t)row_bytes + (size_t)b * 136u + b_off;
        const uint8_t* r1 = src_tile + (size_t)(g * 4 + 1) * (size_t)row_bytes + (size_t)b * 136u + b_off;
        const uint8_t* r2 = src_tile + (size_t)(g * 4 + 2) * (size_t)row_bytes + (size_t)b * 136u + b_off;
        const uint8_t* r3 = src_tile + (size_t)(g * 4 + 3) * (size_t)row_bytes + (size_t)b * 136u + b_off;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = 1 + c * 4 + l;
                qw[l] = (uint32_t)__ldg(r0 + o)
                    | ((uint32_t)__ldg(r1 + o) << 8)
                    | ((uint32_t)__ldg(r2 + o) << 16)
                    | ((uint32_t)__ldg(r3 + o) << 24);
            }
            reinterpret_cast<uint4*>(bp + (size_t)c * 512u)[lane] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        const uint32_t e4 = (uint32_t)__ldg(r0)
            | ((uint32_t)__ldg(r1) << 8)
            | ((uint32_t)__ldg(r2) << 16)
            | ((uint32_t)__ldg(r3) << 24);
        reinterpret_cast<uint32_t*>(bp + 2048)[lane] = e4;
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_dequant_mxfp4_soa16_f16(
    const uint8_t* __restrict__ W_soa,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = (int)blockIdx.x * 8 + wid;
    if (tile_blk >= (N >> 4) * nb || nb <= 0) {
        return;
    }

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W_soa + ((size_t)tile * (size_t)nb + (size_t)b) * 2176u;
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256u + (size_t)ib * 32u;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float dw = nc_e8m0_to_fp32_half((uint8_t)((e4 >> (r * 8)) & 0xffu));
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        const uint32_t w0 = nc_soa16_extract_row_u32(q0, r);
        const uint32_t w1 = nc_soa16_extract_row_u32(q1, r);
        const uint32_t w2 = nc_soa16_extract_row_u32(q2, r);
        const uint32_t w3 = nc_soa16_extract_row_u32(q3, r);
        nc_store_dequant4_f16_i8x4(out + 0, nc_mxfp4_nibbles4_to_i8x4(w0 & 0x0f0f0f0fu), dw);
        nc_store_dequant4_f16_i8x4(out + 16, nc_mxfp4_nibbles4_to_i8x4((w0 >> 4) & 0x0f0f0f0fu), dw);
        nc_store_dequant4_f16_i8x4(out + 4, nc_mxfp4_nibbles4_to_i8x4(w1 & 0x0f0f0f0fu), dw);
        nc_store_dequant4_f16_i8x4(out + 20, nc_mxfp4_nibbles4_to_i8x4((w1 >> 4) & 0x0f0f0f0fu), dw);
        nc_store_dequant4_f16_i8x4(out + 8, nc_mxfp4_nibbles4_to_i8x4(w2 & 0x0f0f0f0fu), dw);
        nc_store_dequant4_f16_i8x4(out + 24, nc_mxfp4_nibbles4_to_i8x4((w2 >> 4) & 0x0f0f0f0fu), dw);
        nc_store_dequant4_f16_i8x4(out + 12, nc_mxfp4_nibbles4_to_i8x4(w3 & 0x0f0f0f0fu), dw);
        nc_store_dequant4_f16_i8x4(out + 28, nc_mxfp4_nibbles4_to_i8x4((w3 >> 4) & 0x0f0f0f0fu), dw);
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_up_relu2_q8(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[32];
    const int n_hits = __ldg(&desc->n_hits);
    const int h = (int)blockIdx.y;
    const int blk32 = (int)blockIdx.x;
    const int n_q8 = fe >> 5;
    if (h >= n_hits || blk32 >= n_q8 || (K & 31) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(__ldg(&desc->up_ptrs[h]));
    const nc_block_q8_1* x_row = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;
    const int row0 = blk32 * 32 + wid * 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint8_t* r0 = w_base + (size_t)row0 * row_bytes;
    const uint8_t* r1 = r0 + row_bytes;
    const uint8_t* r2 = r1 + row_bytes;
    const uint8_t* r3 = r2 + row_bytes;

    for (int b = sub_b; b < nb32; b += 8) {
        const nc_block_q8_1* yb = x_row + b;
        const float dy = __ldg(&yb->ds.x);
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        const int q_lo = __ldg(qp + l);
        const int q_hi = __ldg(qp + 4 + l);
        const size_t bo = (size_t)b * 17u;

        {
            const uint8_t* blk = r0 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_lo, q_hi, 0);
            a0 = fmaf(dw * dy, (float)dp, a0);
        }
        {
            const uint8_t* blk = r1 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_lo, q_hi, 0);
            a1 = fmaf(dw * dy, (float)dp, a1);
        }
        {
            const uint8_t* blk = r2 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_lo, q_hi, 0);
            a2 = fmaf(dw * dy, (float)dp, a2);
        }
        {
            const uint8_t* blk = r3 + bo;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const int dp = nc_mxfp4_word_dp4a(nc_load_u32_unaligned_ldg(blk + 1 + l * 4), q_lo, q_hi, 0);
            a3 = fmaf(dw * dy, (float)dp, a3);
        }
    }

    const float v0 = nc_warp_reduce_sum(a0);
    const float v1 = nc_warp_reduce_sum(a1);
    const float v2 = nc_warp_reduce_sum(a2);
    const float v3 = nc_warp_reduce_sum(a3);
    if (lane == 0) {
        s_mid[wid * 4 + 0] = nc_relu2_tanh16(v0, clamp);
        s_mid[wid * 4 + 1] = nc_relu2_tanh16(v1, clamp);
        s_mid[wid * 4 + 2] = nc_relu2_tanh16(v2, clamp);
        s_mid[wid * 4 + 3] = nc_relu2_tanh16(v3, clamp);
    }
    __syncthreads();

    if (wid == 0) {
        const float v = s_mid[lane];
        const float amax = nc_warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = nc_warp_reduce_sum((float)q);
        nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
            + (size_t)h * (size_t)n_q8 + blk32;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = make_float2(dq, dq * sum_q);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_down_p4(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int dl,
    int fe
) {
    const int n_hits = __ldg(&desc->n_hits);
    const int h = (int)blockIdx.y;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n0 = ((int)blockIdx.x * 8 + wid) * 2;
    if (h >= n_hits || n0 >= dl || (fe & 31) != 0) {
        return;
    }
    const bool has1 = (n0 + 1) < dl;
    const int nb32 = fe >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(__ldg(&desc->down_ptrs[h])) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = __ldg(&desc->weights[h]);
    const nc_block_q8_1* y_row = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1) + (size_t)h * (size_t)nb32;

    const int sub_b = lane >> 2;
    const int l = lane & 3;
    float a0 = 0.0f;
    float a1 = 0.0f;

    for (int b = sub_b; b < nb32; b += 8) {
        const nc_block_q8_1* yb = y_row + b;
        const float dy = __ldg(&yb->ds.x);
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        const int q_lo = __ldg(qp + l);
        const int q_hi = __ldg(qp + 4 + l);
        const size_t bo = (size_t)b * 17u;

        const uint8_t* b0 = wd0 + bo;
        const float dw0 = nc_e8m0_to_fp32_half(__ldg(b0));
        const int dp0 = nc_mxfp4_word_dp4a(nc_load_u32_unaligned_ldg(b0 + 1 + l * 4), q_lo, q_hi, 0);
        a0 = fmaf(dw0 * dy, (float)dp0, a0);

        if (has1) {
            const uint8_t* b1 = wd1 + bo;
            const float dw1 = nc_e8m0_to_fp32_half(__ldg(b1));
            const int dp1 = nc_mxfp4_word_dp4a(nc_load_u32_unaligned_ldg(b1 + 1 + l * 4), q_lo, q_hi, 0);
            a1 = fmaf(dw1 * dy, (float)dp1, a1);
        }
    }

    const float t0 = nc_warp_reduce_sum(a0) * wt;
    const float t1 = nc_warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        tmp_down[(size_t)h * (size_t)dl + n0] = t0;
        if (has1) {
            tmp_down[(size_t)h * (size_t)dl + n0 + 1] = t1;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped_mxfp4_up_relu2_q8(
    const NcMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][32];
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const int n_q8 = fe >> 5;
    const int total_tiles = n_descs * n_q8;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_q8;
        const int blk32 = tile - di * n_q8;
        const NcMoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr));

        for (int sub_r = 0; sub_r < 4; ++sub_r) {
            const int r_loc = wid * 4 + sub_r;
            const int n = blk32 * 32 + r_loc;
            const uint8_t* w_row = w_base + (size_t)n * row_bytes;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = sub_b; b < nb32; b += 8) {
                const uint8_t* blk = w_row + (size_t)b * 17u;
                const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
                const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
                const int w_lo = nc_mxfp4_nibbles4_to_i8x4(q4 & 0x0f0f0f0fu);
                const int w_hi = nc_mxfp4_nibbles4_to_i8x4((q4 >> 4) & 0x0f0f0f0fu);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b;
                        const float dy = __ldg(&yb->ds.x);
                        const int* qp = reinterpret_cast<const int*>(yb->qs);
                        const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                        acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const float v = nc_warp_reduce_sum(acc[m]);
                    if (lane == 0) {
                        s_mid[m][r_loc] = nc_relu2_tanh16(v, clamp);
                    }
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            const float v = s_mid[wid][lane];
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                + (size_t)(mid_base + wid) * (size_t)n_q8 + blk32;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sum_q);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped_mxfp4_down_scatter_add(
    const NcMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_lat,
    int n_descs,
    int dl,
    int fe
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = fe >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const int n_tiles_n = (dl + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + wid;
        if (n >= dl) {
            continue;
        }
        const NcMoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = sub_b; b < nb32; b += 8) {
            const uint8_t* blk = wd + (size_t)b * 17u;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
            const int w_lo = nc_mxfp4_nibbles4_to_i8x4(q4 & 0x0f0f0f0fu);
            const int w_hi = nc_mxfp4_nibbles4_to_i8x4((q4 >> 4) & 0x0f0f0f0fu);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const nc_block_q8_1* yb = mid_base + (size_t)(mid_base_i + m) * (size_t)nb32 + b;
                    const float dy = __ldg(&yb->ds.x);
                    const int* qp = reinterpret_cast<const int*>(yb->qs);
                    const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                    acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = nc_warp_reduce_sum(acc[m]) * __ldg(&dp->weights[m]);
                if (lane == 0) {
                    atomicAdd(&dst_lat[(size_t)__ldg(&dp->tok_ids[m]) * (size_t)dl + n], v);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_soa16_up_relu2_q8(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[128];
    const int n_hits = __ldg(&desc->n_hits);
    if (n_hits <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_h = fe >> 7;
    const int n_q8_h = fe >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const nc_block_q8_1* x_row = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk128 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&desc->up_ptrs[h]))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const nc_block_q8_1* yb = x_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            nc_mxfp4_soa16_dp32_4rows(
                w_tile + (size_t)b * 2176u,
                lane,
                __ldg(qp + 0),
                __ldg(qp + 1),
                __ldg(qp + 2),
                __ldg(qp + 3),
                dy,
                a0,
                a1,
                a2,
                a3
            );
        }

        const float v0 = nc_warp_reduce_sum8(a0);
        const float v1 = nc_warp_reduce_sum8(a1);
        const float v2 = nc_warp_reduce_sum8(a2);
        const float v3 = nc_warp_reduce_sum8(a3);
        if (ib == 0) {
            const int base = wid * 16 + g * 4;
            s_mid[base + 0] = nc_relu2_tanh16(v0, clamp);
            s_mid[base + 1] = nc_relu2_tanh16(v1, clamp);
            s_mid[base + 2] = nc_relu2_tanh16(v2, clamp);
            s_mid[base + 3] = nc_relu2_tanh16(v3, clamp);
        }
        __syncthreads();

        if (wid < 4) {
            const float v = s_mid[wid * 32 + lane];
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                + (size_t)h * (size_t)n_q8_h + blk128 * 4 + wid;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sum_q);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_topk_mxfp4_soa16_down_p4(
    const NcMoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int dl,
    int fe
) {
    const int n_hits = __ldg(&desc->n_hits);
    if (n_hits <= 0 || (fe & 255) != 0 || (dl & 15) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = fe >> 8;
    const int nb32 = fe >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + wid * 16;
        if (row_base >= dl) {
            continue;
        }
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&desc->down_ptrs[h]))
            + (size_t)(t_n * 8 + wid) * tile_bytes;
        const float wt = __ldg(&desc->weights[h]);
        const nc_block_q8_1* y_row = mid_base + (size_t)h * (size_t)nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const nc_block_q8_1* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            nc_mxfp4_soa16_dp32_4rows(
                w_tile + (size_t)b * 2176u,
                lane,
                __ldg(qp + 0),
                __ldg(qp + 1),
                __ldg(qp + 2),
                __ldg(qp + 3),
                dy,
                a0,
                a1,
                a2,
                a3
            );
        }

        const float v0 = nc_warp_reduce_sum8(a0) * wt;
        const float v1 = nc_warp_reduce_sum8(a1) * wt;
        const float v2 = nc_warp_reduce_sum8(a2) * wt;
        const float v3 = nc_warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * (size_t)dl + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped_mxfp4_soa16_up_relu2_q8(
    const NcMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[4][128];
    if (n_descs <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_d = fe >> 7;
    const int n_q8_d = fe >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk128 = tile - di * n_tiles_d;
        const NcMoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176u;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            nc_mxfp4_soa16_grouped_row(0, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, acc0);
            nc_mxfp4_soa16_grouped_row(1, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, acc1);
            nc_mxfp4_soa16_grouped_row(2, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, acc2);
            nc_mxfp4_soa16_grouped_row(3, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = nc_warp_reduce_sum8(acc0[m]);
                const float v1 = nc_warp_reduce_sum8(acc1[m]);
                const float v2 = nc_warp_reduce_sum8(acc2[m]);
                const float v3 = nc_warp_reduce_sum8(acc3[m]);
                if (ib == 0) {
                    const int base = wid * 16 + g * 4;
                    s_mid[m][base + 0] = nc_relu2_tanh16(v0, clamp);
                    s_mid[m][base + 1] = nc_relu2_tanh16(v1, clamp);
                    s_mid[m][base + 2] = nc_relu2_tanh16(v2, clamp);
                    s_mid[m][base + 3] = nc_relu2_tanh16(v3, clamp);
                }
            }
        }
        __syncthreads();

        const int m_q = wid >> 1;
        const int half_q = wid & 1;
        if (m_q < m_cnt) {
            #pragma unroll
            for (int sub_q = 0; sub_q < 2; ++sub_q) {
                const int q_idx = half_q * 2 + sub_q;
                const float v = s_mid[m_q][q_idx * 32 + lane];
                const float amax = nc_warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                q = max(-127, min(127, q));
                const float sum_q = nc_warp_reduce_sum((float)q);
                nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                    + (size_t)(mid_base + m_q) * (size_t)n_q8_d + blk128 * 4 + q_idx;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) {
                    dst->ds = make_float2(dq, dq * sum_q);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped_mxfp4_soa16_down_scatter_add(
    const NcMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_lat,
    int n_descs,
    int dl,
    int fe
) {
    if (n_descs <= 0 || (fe & 255) != 0 || (dl & 15) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = fe >> 8;
    const int nb32 = fe >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + wid * 16;
        if (row_base >= dl) {
            continue;
        }
        const NcMoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mb = __ldg(&dp->mid_base);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr))
            + (size_t)(t_n * 8 + wid) * tile_bytes;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176u;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            nc_mxfp4_soa16_grouped_row(0, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc0);
            nc_mxfp4_soa16_grouped_row(1, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc1);
            nc_mxfp4_soa16_grouped_row(2, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc2);
            nc_mxfp4_soa16_grouped_row(3, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = __ldg(&dp->weights[m]);
                const float v0 = nc_warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = nc_warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = nc_warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = nc_warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_lat + (size_t)__ldg(&dp->tok_ids[m]) * (size_t)dl + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void k_nc_moe_reduce_routed_norm_f32(
    const float* __restrict__ tmp_down,
    const float* __restrict__ cpu_miss_lat,
    const float* __restrict__ ffn_routed_norm,
    float* __restrict__ y_lat_out,
    int n_hits,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    if (dl <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cpu_miss_lat != nullptr) ? __ldg(cpu_miss_lat + d) : 0.0f;
        for (int h = 0; h < n_hits; ++h) {
            acc += __ldg(tmp_down + (size_t)h * (size_t)dl + d);
        }
        y_lat_out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        const float wi = (ffn_routed_norm != nullptr) ? __ldg(ffn_routed_norm + d) : 1.0f;
        y_lat_out[d] = y_lat_out[d] * inv * wi;
    }
}

__global__ void k_nc_moe_reduce_routed_norm_from_desc_f32(
    const float* __restrict__ tmp_down,
    const NcMoeTopKDesc* __restrict__ desc,
    const float* __restrict__ cpu_miss_lat,
    const float* __restrict__ ffn_routed_norm,
    float* __restrict__ y_lat_out,
    uint8_t* __restrict__ y_lat_q8_1,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    if (dl <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int n_hits = (desc != nullptr) ? __ldg(&desc->n_hits) : 0;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cpu_miss_lat != nullptr) ? __ldg(cpu_miss_lat + d) : 0.0f;
        for (int h = 0; h < n_hits; ++h) {
            acc += __ldg(tmp_down + (size_t)h * (size_t)dl + d);
        }
        y_lat_out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if (y_lat_q8_1 == nullptr || (dl & 31) != 0) {
        for (int d = tid; d < dl; d += (int)blockDim.x) {
            const float wi = (ffn_routed_norm != nullptr) ? __ldg(ffn_routed_norm + d) : 1.0f;
            y_lat_out[d] = y_lat_out[d] * inv * wi;
        }
        return;
    }

    const int nb32 = dl >> 5;
    nc_block_q8_1* qr = reinterpret_cast<nc_block_q8_1*>(y_lat_q8_1);
    for (int blk = wid; blk < nb32; blk += n_warps) {
        const int d = blk * 32 + lane;
        const float wi = (ffn_routed_norm != nullptr) ? __ldg(ffn_routed_norm + d) : 1.0f;
        const float v = y_lat_out[d] * inv * wi;
        y_lat_out[d] = v;
        const float amax = nc_warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = nc_warp_reduce_sum((float)q);
        nc_block_q8_1* dst = qr + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = make_float2(dq, dq * sum_q);
        }
    }
}

__global__ void k_nc_add_from_mapped_f32(
    float* __restrict__ dst,
    const volatile float* __restrict__ mapped_src,
    int n
) {
    const int idx = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 4;
    if (idx + 3 < n && ((((uintptr_t)dst | (uintptr_t)mapped_src) & 15u) == 0u)) {
        const float4 sv = nc_ld_volatile_f32x4(mapped_src + idx);
        float4* d4 = reinterpret_cast<float4*>(dst + idx);
        float4 dv = *d4;
        dv.x += sv.x;
        dv.y += sv.y;
        dv.z += sv.z;
        dv.w += sv.w;
        *d4 = dv;
    } else {
        for (int i = idx; i < n && i < idx + 4; ++i) {
            dst[i] += nc_ld_volatile_f32(mapped_src + i);
        }
    }
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_up_relu2_q8_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[8][32]
) {
    if (n_descs <= 0 || (K & 31) != 0 || (fe & 31) != 0) {
        return;
    }
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const int n_q8 = fe >> 5;
    const int total_tiles = n_descs * n_q8;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_q8;
        const int blk32 = tile - di * n_q8;
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int t4 = __ldg(&dp->tok_ids[4]);
        const int t5 = __ldg(&dp->tok_ids[5]);
        const int t6 = __ldg(&dp->tok_ids[6]);
        const int t7 = __ldg(&dp->tok_ids[7]);
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr));

        for (int sub_r = 0; sub_r < 4; ++sub_r) {
            const int r_loc = wid * 4 + sub_r;
            const int n = blk32 * 32 + r_loc;
            const uint8_t* w_row = w_base + (size_t)n * row_bytes;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = sub_b; b < nb32; b += 8) {
                const uint8_t* blk = w_row + (size_t)b * 17u;
                const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
                const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
                const int w_lo = nc_mxfp4_nibbles4_to_i8x4(q4 & 0x0f0f0f0fu);
                const int w_hi = nc_mxfp4_nibbles4_to_i8x4((q4 >> 4) & 0x0f0f0f0fu);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : (m == 3) ? t3
                            : (m == 4) ? t4 : (m == 5) ? t5 : (m == 6) ? t6 : t7;
                        const nc_block_q8_1* yb = x_base + (size_t)tid_m * (size_t)nb32 + b;
                        const float dy = __ldg(&yb->ds.x);
                        const int* qp = reinterpret_cast<const int*>(yb->qs);
                        const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                        acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cnt) {
                    const float v = nc_warp_reduce_sum(acc[m]);
                    if (lane == 0) {
                        s_mid[m][r_loc] = nc_relu2_tanh16(v, clamp);
                    }
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            const float v = s_mid[wid][lane];
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                + (size_t)(mid_base + wid) * (size_t)n_q8 + blk32;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(dq, dq * sum_q);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_up_relu2_q8(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][32];
    nc_moe_grouped8_mxfp4_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_up_relu2_q8_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][32];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_down_det_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    if (n_descs <= 0 || (fe & 31) != 0) {
        return;
    }
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb32 = fe >> 5;
    const size_t row_bytes = (size_t)nb32 * 17u;
    const int n_tiles_n = (dl + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);
    const int sub_b = lane >> 2;
    const int l = lane & 3;

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + wid;
        if (n >= dl) {
            continue;
        }
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = sub_b; b < nb32; b += 8) {
            const uint8_t* blk = wd + (size_t)b * 17u;
            const float dw = nc_e8m0_to_fp32_half(__ldg(blk));
            const uint32_t q4 = nc_load_u32_unaligned_ldg(blk + 1 + l * 4);
            const int w_lo = nc_mxfp4_nibbles4_to_i8x4(q4 & 0x0f0f0f0fu);
            const int w_hi = nc_mxfp4_nibbles4_to_i8x4((q4 >> 4) & 0x0f0f0f0fu);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cnt) {
                    const nc_block_q8_1* yb = mid_base + (size_t)(mid_base_i + m) * (size_t)nb32 + b;
                    const float dy = __ldg(&yb->ds.x);
                    const int* qp = reinterpret_cast<const int*>(yb->qs);
                    const int dp_i = __dp4a(w_lo, __ldg(qp + l), __dp4a(w_hi, __ldg(qp + 4 + l), 0));
                    acc[m] = fmaf(dw * dy, (float)dp_i, acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                const float v = nc_warp_reduce_sum(acc[m]) * __ldg(&dp->weights[m]);
                if (lane == 0) {
                    const int tok = __ldg(&dp->tok_ids[m]);
                    const int sl = __ldg(&dp->slot_ids[m]);
                    tmp_down[((size_t)tok * (size_t)top_k + (size_t)sl) * (size_t)dl + n] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_down_det(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    nc_moe_grouped8_mxfp4_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_down_det_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const int32_t* __restrict__ d_n_descs,
    int top_k,
    int dl,
    int fe
) {
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp,
    float s_mid[8][128]
) {
    if (n_descs <= 0 || (K & 255) != 0 || (fe & 127) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_d = fe >> 7;
    const int n_q8_d = fe >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const nc_block_q8_1* x_base = reinterpret_cast<const nc_block_q8_1*>(X_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk128 = tile - di * n_tiles_d;
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int t4 = __ldg(&dp->tok_ids[4]);
        const int t5 = __ldg(&dp->tok_ids[5]);
        const int t6 = __ldg(&dp->tok_ids[6]);
        const int t7 = __ldg(&dp->tok_ids[7]);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr))
            + (size_t)(blk128 * 8 + wid) * tile_bytes;

        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176u;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            nc_mxfp4_soa16_grouped8_row(0, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc0);
            nc_mxfp4_soa16_grouped8_row(1, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc1);
            nc_mxfp4_soa16_grouped8_row(2, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc2);
            nc_mxfp4_soa16_grouped8_row(3, q0, q1, q2, q3, e4, x_base, nb32_x, b_ib, m_cnt, t0, t1, t2, t3, t4, t5, t6, t7, acc3);
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                const float v0 = nc_warp_reduce_sum8(acc0[m]);
                const float v1 = nc_warp_reduce_sum8(acc1[m]);
                const float v2 = nc_warp_reduce_sum8(acc2[m]);
                const float v3 = nc_warp_reduce_sum8(acc3[m]);
                if (ib == 0) {
                    const int base = wid * 16 + g * 4;
                    s_mid[m][base + 0] = nc_relu2_tanh16(v0, clamp);
                    s_mid[m][base + 1] = nc_relu2_tanh16(v1, clamp);
                    s_mid[m][base + 2] = nc_relu2_tanh16(v2, clamp);
                    s_mid[m][base + 3] = nc_relu2_tanh16(v3, clamp);
                }
            }
        }
        __syncthreads();

        if (wid < m_cnt) {
            #pragma unroll
            for (int sub_q = 0; sub_q < 4; ++sub_q) {
                const float v = s_mid[wid][sub_q * 32 + lane];
                const float amax = nc_warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                q = max(-127, min(127, q));
                const float sum_q = nc_warp_reduce_sum((float)q);
                nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(mid_q8_1)
                    + (size_t)(mid_base + wid) * (size_t)n_q8_d + blk128 * 4 + sub_q;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) {
                    dst->ds = make_float2(dq, dq * sum_q);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_up_relu2_q8(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][128];
    nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const int32_t* __restrict__ d_n_descs,
    int fe,
    int K,
    float clamp
) {
    __shared__ float s_mid[8][128];
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_body(descs, X_q8_1, mid_q8_1, n_descs, fe, K, clamp, s_mid);
}

__device__ __forceinline__ void nc_moe_grouped8_mxfp4_soa16_down_det_body(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    if (n_descs <= 0 || (fe & 255) != 0 || (dl & 15) != 0) {
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = fe >> 8;
    const int nb32 = fe >> 5;
    const size_t tile_bytes = (size_t)nb * 2176u;
    const int n_tiles_n = (dl + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const nc_block_q8_1* mid_base = reinterpret_cast<const nc_block_q8_1*>(mid_q8_1);

    for (int tile = (int)blockIdx.x; tile < total_tiles; tile += (int)gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + wid * 16;
        if (row_base >= dl) {
            continue;
        }
        const NcMoeGroup8Desc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mb = __ldg(&dp->mid_base);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr))
            + (size_t)(t_n * 8 + wid) * tile_bytes;

        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176u;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t e4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + lane);
            const int b_ib = b * 8 + ib;
            nc_mxfp4_soa16_grouped8_row(0, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, mb + 4, mb + 5, mb + 6, mb + 7, acc0);
            nc_mxfp4_soa16_grouped8_row(1, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, mb + 4, mb + 5, mb + 6, mb + 7, acc1);
            nc_mxfp4_soa16_grouped8_row(2, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, mb + 4, mb + 5, mb + 6, mb + 7, acc2);
            nc_mxfp4_soa16_grouped8_row(3, q0, q1, q2, q3, e4, mid_base, nb32, b_ib, m_cnt, mb, mb + 1, mb + 2, mb + 3, mb + 4, mb + 5, mb + 6, mb + 7, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                const float wt = __ldg(&dp->weights[m]);
                const float v0 = nc_warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = nc_warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = nc_warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = nc_warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    const int tok = __ldg(&dp->tok_ids[m]);
                    const int sl = __ldg(&dp->slot_ids[m]);
                    float* dst = tmp_down + ((size_t)tok * (size_t)top_k + (size_t)sl) * (size_t)dl + r0;
                    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_down_det(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    int n_descs,
    int top_k,
    int dl,
    int fe
) {
    nc_moe_grouped8_mxfp4_soa16_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_grouped8_mxfp4_soa16_down_det_devcount(
    const NcMoeGroup8Desc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const int32_t* __restrict__ d_n_descs,
    int top_k,
    int dl,
    int fe
) {
    const int n_descs = __ldg(d_n_descs);
    nc_moe_grouped8_mxfp4_soa16_down_det_body(descs, mid_q8_1, tmp_down, n_descs, top_k, dl, fe);
}

__global__ void k_nc_moe_reduce_routed_norm_batched_f32(
    const float* __restrict__ tmp_down,
    const uint32_t* __restrict__ hit_masks,
    const float* __restrict__ cpu_miss_lat,
    const float* __restrict__ ffn_routed_norm,
    float* __restrict__ y_lat_out,
    int M,
    int top_k,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int t = (int)blockIdx.x;
    if (t >= M || dl <= 0 || top_k < 0 || top_k > 32) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const uint32_t mask = (hit_masks != nullptr)
        ? __ldg(hit_masks + t)
        : ((top_k == 32) ? 0xffffffffu : ((1u << top_k) - 1u));
    const float* td_t = tmp_down + (size_t)t * (size_t)top_k * (size_t)dl;
    const float* cm_t = (cpu_miss_lat != nullptr) ? (cpu_miss_lat + (size_t)t * (size_t)dl) : nullptr;
    float* out_t = y_lat_out + (size_t)t * (size_t)dl;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cm_t != nullptr) ? __ldg(cm_t + d) : 0.0f;
        if (mask != 0u && tmp_down != nullptr) {
            for (int s = 0; s < top_k; ++s) {
                if ((mask >> s) & 1u) {
                    acc += __ldg(td_t + (size_t)s * (size_t)dl + d);
                }
            }
        }
        out_t[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        const float wi = (ffn_routed_norm != nullptr) ? __ldg(ffn_routed_norm + d) : 1.0f;
        out_t[d] = out_t[d] * inv * wi;
    }
}

__global__ void k_nc_moe_reduce_routed_norm_from_mapped_f32(
    const volatile float* tmp_down,
    const volatile uint32_t* hit_masks,
    const volatile float* mapped_cpu_miss_lat,
    const volatile float* ffn_routed_norm,
    float* y_lat_out,
    int M,
    int top_k,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int t = (int)blockIdx.x;
    if (t >= M || dl <= 0 || top_k < 0 || top_k > 32) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const uint32_t mask = (hit_masks != nullptr)
        ? nc_ld_volatile_u32(hit_masks + t)
        : ((top_k == 32) ? 0xffffffffu : ((1u << top_k) - 1u));
    const volatile float* td_t = tmp_down + (size_t)t * (size_t)top_k * (size_t)dl;
    const volatile float* cm_t = (mapped_cpu_miss_lat != nullptr)
        ? (mapped_cpu_miss_lat + (size_t)t * (size_t)dl)
        : nullptr;
    float* out_t = y_lat_out + (size_t)t * (size_t)dl;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cm_t != nullptr) ? nc_ld_volatile_f32(cm_t + d) : 0.0f;
        if (mask != 0u && tmp_down != nullptr) {
            for (int s = 0; s < top_k; ++s) {
                if ((mask >> s) & 1u) {
                    acc += nc_ld_volatile_f32(td_t + (size_t)s * (size_t)dl + d);
                }
            }
        }
        out_t[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        const float wi = (ffn_routed_norm != nullptr) ? nc_ld_volatile_f32(ffn_routed_norm + d) : 1.0f;
        out_t[d] = out_t[d] * inv * wi;
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_moe_plan_and_publish(
    const int32_t* __restrict__ d_moe_ids,
    const float* __restrict__ d_moe_weights,
    const float* __restrict__ d_z_lat,
    const uint64_t* __restrict__ d_vram_layer_table,
    NcMoeTopKDesc* __restrict__ d_moe_desc,
    int32_t* __restrict__ d_has_cpu,
    float* __restrict__ io_z_lat,
    int32_t* __restrict__ io_miss_eids,
    int32_t* __restrict__ io_miss_toks,
    float* __restrict__ io_miss_weights,
    volatile int32_t* io_n_misses,
    volatile uint64_t* io_ready,
    volatile uint64_t* io_done,
    uint64_t up_bytes,
    uint64_t task_tag,
    int top_k,
    int n_expert,
    int dl
) {
    __shared__ int32_t s_n_misses;
    if (top_k <= 0 || top_k > 16 || n_expert <= 0 || dl <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    if (tid < 32) {
        const bool active = (tid < top_k);
        const int32_t eid = active ? __ldg(d_moe_ids + tid) : -1;
        const float wt = active ? __ldg(d_moe_weights + tid) : 0.0f;
        const uint64_t up_ptr = (active && eid >= 0 && eid < n_expert)
            ? __ldg(d_vram_layer_table + eid)
            : 0ull;
        const bool is_hit = active && (up_ptr != 0ull);
        const bool is_miss = active && (up_ptr == 0ull);
        const uint32_t hit_mask = __ballot_sync(0xffffffffu, is_hit);
        const uint32_t miss_mask = __ballot_sync(0xffffffffu, is_miss);
        const uint32_t below = (1u << tid) - 1u;
        const int hit_pos = __popc(hit_mask & below);
        const int miss_pos = __popc(miss_mask & below);
        const int n_hits = __popc(hit_mask);
        const int n_misses = __popc(miss_mask);
        if (is_hit) {
            d_moe_desc->up_ptrs[hit_pos] = up_ptr;
            d_moe_desc->down_ptrs[hit_pos] = up_ptr + up_bytes;
            d_moe_desc->weights[hit_pos] = wt;
        }
        if (is_miss) {
            io_miss_eids[miss_pos] = eid;
            io_miss_toks[miss_pos] = 0;
            io_miss_weights[miss_pos] = wt;
        }
        if (tid == 0) {
            d_moe_desc->n_hits = n_hits;
            s_n_misses = n_misses;
        }
    }
    __syncthreads();

    const int n_misses = s_n_misses;
    if (n_misses == 0) {
        if (tid == 0) {
            *d_has_cpu = 0;
            nc_st_volatile_i32(io_n_misses, 0);
            nc_st_volatile_u64(io_done, 1ull);
            __threadfence_system();
        }
        return;
    }

    const bool vec4_ok = ((dl & 3) == 0)
        && ((((uintptr_t)d_z_lat | (uintptr_t)io_z_lat) & 15u) == 0u);
    if (vec4_ok) {
        const int d4 = dl >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(d_z_lat);
        float4* dst4 = reinterpret_cast<float4*>(io_z_lat);
        #pragma unroll 1
        for (int i = tid; i < d4; i += 256) {
            dst4[i] = __ldg(s4 + i);
        }
    } else {
        #pragma unroll 1
        for (int i = tid; i < dl; i += 256) {
            io_z_lat[i] = __ldg(d_z_lat + i);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        *d_has_cpu = 1;
        nc_st_volatile_i32(io_n_misses, n_misses);
        nc_st_volatile_u64(io_done, 0ull);
        __threadfence_system();
        const uint64_t tw = task_tag | (uint64_t)(uint32_t)n_misses;
        nc_st_volatile_u64(io_ready, (tw != 0ull) ? tw : (uint64_t)(uint32_t)n_misses);
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_moe_plan_and_publish_grouped8(
    const int32_t* __restrict__ d_moe_ids,
    const float* __restrict__ d_moe_weights,
    const float* __restrict__ d_z_lat,
    const uint64_t* __restrict__ d_vram_layer_table,
    NcMoeGroup8Desc* __restrict__ d_group8_descs,
    int32_t* __restrict__ d_n_descs,
    uint32_t* __restrict__ d_hit_masks,
    int32_t* __restrict__ d_has_cpu,
    float* __restrict__ io_z_lat,
    int32_t* __restrict__ io_miss_eids,
    int32_t* __restrict__ io_miss_toks,
    float* __restrict__ io_miss_weights,
    volatile int32_t* io_n_misses,
    volatile uint64_t* io_ready,
    volatile uint64_t* io_done,
    uint64_t up_bytes,
    uint64_t task_tag,
    int m,
    int top_k,
    int n_expert,
    int dl
) {
    __shared__ int32_t s_hit_cnt[8];
    __shared__ int32_t s_miss_cnt[8];
    __shared__ int32_t s_hit_off[8];
    __shared__ int32_t s_miss_off[8];
    __shared__ int32_t s_hit_eid[128];
    __shared__ int32_t s_hit_tok[128];
    __shared__ int32_t s_hit_slot[128];
    __shared__ float s_hit_wt[128];
    __shared__ uint64_t s_hit_up[128];
    __shared__ int16_t s_order[128];
    __shared__ int32_t s_n_hits;
    __shared__ int32_t s_n_misses;

    if (m <= 0 || m > 8 || top_k <= 0 || top_k > 16 || n_expert <= 0 || dl <= 0) {
        return;
    }
    const int total_slots = m * top_k;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const bool active = (tid < total_slots);
    const int tok = active ? (tid / top_k) : 0;
    const int slot = active ? (tid - tok * top_k) : 0;
    const int32_t eid = active ? __ldg(d_moe_ids + tid) : -1;
    const float wt = active ? __ldg(d_moe_weights + tid) : 0.0f;
    const uint64_t up_ptr = (active && eid >= 0 && eid < n_expert)
        ? __ldg(d_vram_layer_table + eid)
        : 0ull;
    const bool is_hit = active && (up_ptr != 0ull);
    const bool is_miss = active && (up_ptr == 0ull);
    const uint32_t hit_mask = __ballot_sync(0xffffffffu, is_hit);
    const uint32_t miss_mask = __ballot_sync(0xffffffffu, is_miss);
    const uint32_t below = (1u << lane) - 1u;
    const int hit_pos_w = __popc(hit_mask & below);
    const int miss_pos_w = __popc(miss_mask & below);
    if (lane == 0) {
        s_hit_cnt[wid] = __popc(hit_mask);
        s_miss_cnt[wid] = __popc(miss_mask);
    }
    __syncthreads();

    if (tid == 0) {
        int h_sum = 0;
        int m_sum = 0;
        #pragma unroll 1
        for (int w = 0; w < 8; ++w) {
            s_hit_off[w] = h_sum;
            s_miss_off[w] = m_sum;
            h_sum += s_hit_cnt[w];
            m_sum += s_miss_cnt[w];
        }
        s_n_hits = h_sum;
        s_n_misses = m_sum;
    }
    __syncthreads();

    if (is_hit) {
        const int pos = s_hit_off[wid] + hit_pos_w;
        s_hit_eid[pos] = eid;
        s_hit_tok[pos] = tok;
        s_hit_slot[pos] = slot;
        s_hit_wt[pos] = wt;
        s_hit_up[pos] = up_ptr;
    }
    if (is_miss) {
        const int pos = s_miss_off[wid] + miss_pos_w;
        io_miss_eids[pos] = eid;
        io_miss_toks[pos] = tok;
        io_miss_weights[pos] = wt;
    }
    if (tid < m) {
        uint32_t mask = 0u;
        const int base = tid * top_k;
        #pragma unroll 1
        for (int j = 0; j < top_k; ++j) {
            const int32_t ej = __ldg(d_moe_ids + base + j);
            if (ej >= 0 && ej < n_expert && __ldg(d_vram_layer_table + ej) != 0ull) {
                mask |= (1u << j);
            }
        }
        d_hit_masks[tid] = mask;
    }
    __syncthreads();

    if (tid == 0) {
        const int n_hits = s_n_hits;
        #pragma unroll 1
        for (int i = 0; i < n_hits; ++i) {
            const int32_t eid_i = s_hit_eid[i];
            int j = i;
            #pragma unroll 1
            while (j > 0 && s_hit_eid[s_order[j - 1]] > eid_i) {
                s_order[j] = s_order[j - 1];
                --j;
            }
            s_order[j] = (int16_t)i;
        }
        int n_descs = 0;
        int mid_base = 0;
        int idx = 0;
        #pragma unroll 1
        while (idx < n_hits) {
            const int first_i = (int)s_order[idx];
            const int32_t cur_eid = s_hit_eid[first_i];
            const uint64_t cur_up = s_hit_up[first_i];
            NcMoeGroup8Desc* gd = d_group8_descs + n_descs;
            gd->up_ptr = cur_up;
            gd->down_ptr = cur_up + up_bytes;
            gd->mid_base = mid_base;
            int cnt = 0;
            #pragma unroll 1
            while (idx < n_hits && cnt < 8) {
                const int cur_i = (int)s_order[idx];
                if (s_hit_eid[cur_i] != cur_eid) {
                    break;
                }
                gd->tok_ids[cnt] = s_hit_tok[cur_i];
                gd->slot_ids[cnt] = s_hit_slot[cur_i];
                gd->weights[cnt] = s_hit_wt[cur_i];
                ++cnt;
                ++idx;
            }
            gd->m_cnt = cnt;
            mid_base += cnt;
            ++n_descs;
        }
        *d_n_descs = n_descs;
    }
    __syncthreads();

    const int n_misses = s_n_misses;
    if (n_misses == 0) {
        if (tid == 0) {
            *d_has_cpu = 0;
            nc_st_volatile_i32(io_n_misses, 0);
            nc_st_volatile_u64(io_done, 1ull);
            __threadfence_system();
        }
        return;
    }

    const int total_z = m * dl;
    const bool vec4_ok = ((total_z & 3) == 0)
        && ((((uintptr_t)d_z_lat | (uintptr_t)io_z_lat) & 15u) == 0u);
    if (vec4_ok) {
        const int z4 = total_z >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(d_z_lat);
        float4* dst4 = reinterpret_cast<float4*>(io_z_lat);
        #pragma unroll 1
        for (int i = tid; i < z4; i += 256) {
            dst4[i] = __ldg(s4 + i);
        }
    } else {
        #pragma unroll 1
        for (int i = tid; i < total_z; i += 256) {
            io_z_lat[i] = __ldg(d_z_lat + i);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        *d_has_cpu = 1;
        nc_st_volatile_i32(io_n_misses, n_misses);
        nc_st_volatile_u64(io_done, 0ull);
        __threadfence_system();
        const uint64_t tw = task_tag | (uint64_t)(uint32_t)n_misses;
        nc_st_volatile_u64(io_ready, (tw != 0ull) ? tw : (uint64_t)(uint32_t)n_misses);
        __threadfence_system();
    }
}

__global__ void k_nc_moe_reduce_routed_norm_from_mapped_desc_guarded_f32(
    const volatile float* tmp_down,
    const volatile NcMoeTopKDesc* desc,
    const volatile float* mapped_cpu_miss_lat,
    const volatile int32_t* d_has_cpu,
    const volatile float* ffn_routed_norm,
    float* y_lat_out,
    uint8_t* y_lat_q8_1,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    if (dl <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int n_hits = (desc != nullptr) ? nc_ld_volatile_i32(&desc->n_hits) : 0;
    const int has_cpu = (d_has_cpu != nullptr) ? nc_ld_volatile_i32(d_has_cpu) : 1;
    const bool read_cpu = (has_cpu != 0) && (mapped_cpu_miss_lat != nullptr);

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = read_cpu ? nc_ld_volatile_f32(mapped_cpu_miss_lat + d) : 0.0f;
        for (int h = 0; h < n_hits; ++h) {
            acc += nc_ld_volatile_f32(tmp_down + (size_t)h * (size_t)dl + d);
        }
        y_lat_out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if (y_lat_q8_1 == nullptr || (dl & 31) != 0) {
        for (int d = tid; d < dl; d += (int)blockDim.x) {
            const float wi = (ffn_routed_norm != nullptr) ? nc_ld_volatile_f32(ffn_routed_norm + d) : 1.0f;
            y_lat_out[d] = y_lat_out[d] * inv * wi;
        }
        return;
    }

    const int nb32 = dl >> 5;
    nc_block_q8_1* qr = reinterpret_cast<nc_block_q8_1*>(y_lat_q8_1);
    for (int blk = wid; blk < nb32; blk += n_warps) {
        const int d = blk * 32 + lane;
        const float wi = (ffn_routed_norm != nullptr) ? nc_ld_volatile_f32(ffn_routed_norm + d) : 1.0f;
        const float v = y_lat_out[d] * inv * wi;
        y_lat_out[d] = v;
        const float amax = nc_warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = nc_warp_reduce_sum((float)q);
        nc_block_q8_1* dst = qr + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = make_float2(dq, dq * sum_q);
        }
    }
}

__global__ void k_nc_moe_reduce_routed_norm_from_mapped_guarded_f32(
    const volatile float* tmp_down,
    const volatile uint32_t* hit_masks,
    const volatile float* mapped_cpu_miss_lat,
    const volatile int32_t* d_has_cpu,
    const volatile float* ffn_routed_norm,
    float* y_lat_out,
    int M,
    int top_k,
    int dl,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int t = (int)blockIdx.x;
    if (t >= M || dl <= 0 || top_k < 0 || top_k > 32) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int has_cpu = (d_has_cpu != nullptr) ? nc_ld_volatile_i32(d_has_cpu) : 1;
    const uint32_t mask = (hit_masks != nullptr)
        ? nc_ld_volatile_u32(hit_masks + t)
        : ((top_k == 32) ? 0xffffffffu : ((1u << top_k) - 1u));
    const volatile float* td_t = tmp_down + (size_t)t * (size_t)top_k * (size_t)dl;
    const volatile float* cm_t = (has_cpu != 0 && mapped_cpu_miss_lat != nullptr)
        ? (mapped_cpu_miss_lat + (size_t)t * (size_t)dl)
        : nullptr;
    float* out_t = y_lat_out + (size_t)t * (size_t)dl;

    float ss = 0.0f;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        float acc = (cm_t != nullptr) ? nc_ld_volatile_f32(cm_t + d) : 0.0f;
        if (mask != 0u && tmp_down != nullptr) {
            for (int s = 0; s < top_k; ++s) {
                if ((mask >> s) & 1u) {
                    acc += nc_ld_volatile_f32(td_t + (size_t)s * (size_t)dl + d);
                }
            }
        }
        out_t[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dl) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int d = tid; d < dl; d += (int)blockDim.x) {
        const float wi = (ffn_routed_norm != nullptr) ? nc_ld_volatile_f32(ffn_routed_norm + d) : 1.0f;
        out_t[d] = out_t[d] * inv * wi;
    }
}

}
