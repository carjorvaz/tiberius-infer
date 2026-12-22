__device__ __forceinline__ bool muse_dflash2_better(float va, int ta, float vb, int tb) {
    return (va > vb) || (va == vb && ta < tb);
}

__device__ __forceinline__ float muse_dflash2_read_cb_elem(
    const uint8_t* __restrict__ cb,
    int row,
    int col,
    int rank,
    int cb_dtype
) {
    if (cb_dtype == 3) {
        const int nb = rank >> 5;
        const int b = col >> 5;
        const int sub = col & 31;
        const uint8_t* blk = cb + ((size_t)row * (size_t)nb + (size_t)b) * 18u;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t qb = __ldg(blk + 2 + (sub & 15));
        const int nib = (sub < 16) ? (int)(qb & 0x0fu) : (int)(qb >> 4);
        return d * (float)(nib - 8);
    }
    if (cb_dtype == 2) {
        const int nb = rank >> 5;
        const int b = col >> 5;
        const int sub = col & 31;
        const uint8_t* blk = cb + ((size_t)row * (size_t)nb + (size_t)b) * 34u;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const int8_t q = (int8_t)__ldg(blk + 2 + sub);
        return d * (float)q;
    }
    if (cb_dtype == 1) {
        const uint16_t u = __ldg(reinterpret_cast<const uint16_t*>(cb) + (size_t)row * (size_t)rank + col);
        return muse_bf16_to_f32(u);
    }
    return __ldg(reinterpret_cast<const float*>(cb) + (size_t)row * (size_t)rank + col);
}

extern "C" {

__global__ void __launch_bounds__(32, 1) k_muse_dflash2_prepare_step_from_argmax(
    const int32_t* __restrict__ d_anchor_tok,
    MuseDflash2StepParams* __restrict__ params,
    int anchor_fallback,
    int mask_tok_id,
    int block_size,
    int start_pos,
    int window,
    int rslot,
    int causal
) {
    const int tid = (int)threadIdx.x;
    const int anchor = (d_anchor_tok != nullptr) ? __ldg(d_anchor_tok) : anchor_fallback;
    const int bs = min(16, max(1, block_size));
    if (tid < 16) {
        params->tok_ids[tid] = (tid == 0) ? anchor : ((tid < bs) ? mask_tok_id : 0);
    }
    if (tid == 0) {
        const int c_lo = (window > 0 && start_pos > window) ? (start_pos - window) : 0;
        const int c_len = max(0, start_pos - c_lo);
        params->start_pos = start_pos;
        params->c_lo = c_lo;
        params->c_len = c_len;
        params->anchor_tok = anchor;
        params->rslot = rslot;
        params->causal = causal;
        params->pad0 = 0;
        params->pad1 = 0;
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_dflash2_tap_copy_f32(
    const float* __restrict__ src_h,
    float* __restrict__ dst_taps,
    int M,
    int hidden,
    int n_taps,
    int tap_idx
) {
    const int t = (int)blockIdx.y;
    const int col = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (t >= M || col >= hidden || tap_idx < 0 || tap_idx >= n_taps) {
        return;
    }
    const size_t src_off = (size_t)t * (size_t)hidden + (size_t)col;
    const size_t dst_off = ((size_t)t * (size_t)n_taps + (size_t)tap_idx) * (size_t)hidden + (size_t)col;
    dst_taps[dst_off] = __ldg(src_h + src_off);
}

__global__ void __launch_bounds__(32, 16) k_muse_dflash2_conv_prep_q8_1(
    const float* __restrict__ X,
    const float* __restrict__ dyn_all,
    const float* __restrict__ base_k,
    float* __restrict__ Y_f32,
    uint8_t* __restrict__ Y_q8,
    int B,
    int hidden,
    int ks,
    int gs
) {
    const int blk = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int nb = hidden >> 5;
    if (blk >= nb || t >= B || gs <= 0 || ks <= 0) {
        return;
    }
    const int lane = (int)threadIdx.x;
    const int col = blk * 32 + lane;
    const int groups = hidden / gs;
    const int g = col / gs;
    const float* dyn_t = dyn_all + (size_t)t * (size_t)(2 * ks * groups);
    float acc = 0.0f;
    for (int o = 0; o < ks; ++o) {
        if (o <= t) {
            const float w = __ldg(base_k + (size_t)o * (size_t)hidden + col) + __ldg(dyn_t + o * groups + g);
            acc = fmaf(w, __ldg(X + (size_t)(t - o) * (size_t)hidden + col), acc);
        }
    }
    if (Y_f32 != nullptr) {
        Y_f32[(size_t)t * (size_t)hidden + col] = acc;
    }
    if (Y_q8 != nullptr) {
        const float amax = muse_warp_reduce_max(fabsf(acc));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(acc * id)));
        const float sq = muse_warp_reduce_sum((float)q);
        muse_block_q8_1* out = reinterpret_cast<muse_block_q8_1*>(Y_q8) + (size_t)t * (size_t)nb + blk;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) {
            out->ds = make_float2(dq, dq * sq);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_dflash2_conv_finish_add(
    const float* __restrict__ X,
    const float* __restrict__ dyn_all,
    const float* __restrict__ base_k,
    float* __restrict__ H_inout,
    int B,
    int hidden,
    int ks,
    int gs
) {
    const int col = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    if (col >= hidden || t >= B || gs <= 0 || ks <= 0) {
        return;
    }
    const int groups = hidden / gs;
    const int g = col / gs;
    const float* dyn_t = dyn_all + (size_t)t * (size_t)(2 * ks * groups) + (size_t)(ks * groups);
    const float* base1 = base_k + (size_t)ks * (size_t)hidden;
    float acc = 0.0f;
    for (int o = 0; o < ks; ++o) {
        if (o <= t) {
            const float w = __ldg(base1 + (size_t)o * (size_t)hidden + col) + __ldg(dyn_t + o * groups + g);
            acc = fmaf(w, __ldg(X + (size_t)(t - o) * (size_t)hidden + col), acc);
        }
    }
    H_inout[(size_t)t * (size_t)hidden + col] += acc;
}

__global__ void __launch_bounds__(128, 8) k_muse_dflash2_ctx_kv_write_f16(
    const float* __restrict__ K_raw,
    const float* __restrict__ V_raw,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ positions,
    int pos0,
    __half* __restrict__ ring_k_l,
    __half* __restrict__ ring_v_l,
    int M,
    int nkv,
    int hd,
    int ring_slots,
    float eps,
    float rope_theta
) {
    __shared__ float s_x[128];
    __shared__ float s_w[4];

    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    if (h >= nkv || t >= M || hd <= 0 || hd > 128 || (hd & 1) != 0 || ring_slots <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = hd >> 1;
    const int pos = (positions != nullptr) ? __ldg(positions + t) : (pos0 + t);
    if (pos < 0) {
        return;
    }
    const int slot = pos % ring_slots;
    const size_t src_off = ((size_t)t * (size_t)nkv + (size_t)h) * (size_t)hd;
    const size_t dst_off = ((size_t)slot * (size_t)nkv + (size_t)h) * (size_t)hd;

    const float kv = (tid < hd) ? __ldg(K_raw + src_off + tid) : 0.0f;
    const float ss = muse_warp_reduce_sum(kv * kv);
    if (lane == 0) {
        s_w[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 4) ? s_w[lane] : 0.0f;
        sum = muse_warp_reduce_sum(sum);
        if (lane == 0) {
            s_w[0] = rsqrtf(sum / (float)hd + eps);
        }
    }
    __syncthreads();
    const float inv = s_w[0];
    if (tid < hd) {
        const float wi = (k_norm != nullptr) ? __ldg(k_norm + tid) : 1.0f;
        s_x[tid] = kv * inv * wi;
        ring_v_l[dst_off + tid] = __float2half_rn(muse_clamp_f16_range(__ldg(V_raw + src_off + tid)));
    }
    __syncthreads();
    if (tid < half) {
        float c, s;
        muse_rope_cs(pos, tid, hd, rope_theta, c, s);
        const float x0 = s_x[tid];
        const float x1 = s_x[tid + half];
        ring_k_l[dst_off + tid] = __float2half_rn(muse_clamp_f16_range(x0 * c - x1 * s));
        ring_k_l[dst_off + tid + half] = __float2half_rn(muse_clamp_f16_range(x1 * c + x0 * s));
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_dflash2_sw_gqa_attn_f16(
    const float* __restrict__ Q,
    const float* __restrict__ K_blk,
    const float* __restrict__ V_blk,
    const __half* __restrict__ ring_k_l,
    const __half* __restrict__ ring_v_l,
    const MuseDflash2StepParams* __restrict__ params,
    float* __restrict__ out,
    int B,
    int nh,
    int nkv,
    int hd,
    int ring_slots,
    int window
) {
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    if (h >= nh || t >= B || nkv <= 0 || hd <= 0 || hd > 128 || ring_slots <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rep = nh / nkv;
    const int kvh = h / rep;
    const int start_pos = __ldg(&params->start_pos);
    const int c_lo = __ldg(&params->c_lo);
    const int c_len = __ldg(&params->c_len);
    const int causal = __ldg(&params->causal);
    const int qp_t = start_pos + t;
    const int total_k = c_len + B;
    const float scale = rsqrtf((float)hd);

    const float* q_ptr = Q + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)hd;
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

    for (int ki = warp; ki < total_k; ki += 4) {
        const int kp = (ki < c_len) ? (c_lo + ki) : (start_pos + (ki - c_len));
        if (causal != 0 && kp > qp_t) {
            continue;
        }
        if (window > 0) {
            const int diff = (qp_t >= kp) ? (qp_t - kp) : (kp - qp_t);
            if (diff >= window) {
                continue;
            }
        }

        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (ki < c_len) {
            const int slot = kp % ring_slots;
            const size_t kv_off = ((size_t)slot * (size_t)nkv + (size_t)kvh) * (size_t)hd;
            const __half* kr = ring_k_l + kv_off;
            const __half* vr = ring_v_l + kv_off;
            if (d0 < hd) { k0 = __half2float(__ldg(kr + d0)); v0 = __half2float(__ldg(vr + d0)); }
            if (d1 < hd) { k1 = __half2float(__ldg(kr + d1)); v1 = __half2float(__ldg(vr + d1)); }
            if (d2 < hd) { k2 = __half2float(__ldg(kr + d2)); v2 = __half2float(__ldg(vr + d2)); }
            if (d3 < hd) { k3 = __half2float(__ldg(kr + d3)); v3 = __half2float(__ldg(vr + d3)); }
        } else {
            const int bt = ki - c_len;
            const size_t kv_off = ((size_t)bt * (size_t)nkv + (size_t)kvh) * (size_t)hd;
            const float* kb = K_blk + kv_off;
            const float* vb = V_blk + kv_off;
            if (d0 < hd) { k0 = __ldg(kb + d0); v0 = __ldg(vb + d0); }
            if (d1 < hd) { k1 = __ldg(kb + d1); v1 = __ldg(vb + d1); }
            if (d2 < hd) { k2 = __ldg(kb + d2); v2 = __ldg(vb + d2); }
            if (d3 < hd) { k3 = __ldg(kb + d3); v3 = __ldg(vb + d3); }
        }

        const float dot = muse_warp_reduce_sum_all(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))) * scale;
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
            if (s_l[w] > 0.0f) {
                m_all = fmaxf(m_all, s_m[w]);
            }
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
        out[((size_t)t * (size_t)nh + (size_t)h) * (size_t)hd + tid] = acc * inv;
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_dflash2_head_subset_q4_k_q8_1(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int n_sub,
    int K
) {
    const int idx = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub || M <= 0 || K <= 0 || (K & 255) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if (lane == 0) {
            for (int m = 0; m < M; ++m) {
                Y[(size_t)m * (size_t)n_sub + idx] = __int_as_float(0xff800000u);
            }
        }
        return;
    }
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int grp64 = ib >> 1;
    const int is_hi = ib & 1;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 144u;
    const size_t x_stride = (size_t)nb32 * sizeof(muse_block_q8_1);
    const uint8_t* wr = W + (size_t)w_row * row_bytes;
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const muse_block_q8_1* yb0 = reinterpret_cast<const muse_block_q8_1*>(X_q8 + (size_t)m0 * x_stride) + ib;
        float* ym_out = Y + (size_t)m0 * (size_t)n_sub + idx;
        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            acc[m] = 0.0f;
        }
        const uint8_t* blk = wr;
        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            uint4 hdr = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) {
                hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            }
            const uint32_t hx = __shfl_sync(0xffffffffu, hdr.x, 0);
            const uint32_t hy = __shfl_sync(0xffffffffu, hdr.y, 0);
            const uint32_t hz = __shfl_sync(0xffffffffu, hdr.z, 0);
            const uint32_t hw = __shfl_sync(0xffffffffu, hdr.w, 0);
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hx));
            uint8_t sc, mn;
            muse_get_scale_min_k4_u32(ib, hy, hz, hw, sc, mn);
            const float d0 = dd.x * (float)sc;
            const float bm0 = (sub == 0) ? -(dd.y * (float)mn) : 0.0f;
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + grp64 * 32 + sub * 8));
            const int w0 = (int)((is_hi ? (qv.x >> 4) : qv.x) & 0x0f0f0f0fu);
            const int w1 = (int)((is_hi ? (qv.y >> 4) : qv.y) & 0x0f0f0f0fu);
            const muse_block_q8_1* ym = yb0;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < mc) {
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(ym->qs) + sub);
                    const float2 ds = __ldg(&ym->ds);
                    acc[m] = fmaf(bm0, ds.y, fmaf(d0 * ds.x, (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc[m]));
                }
                ym += nb32;
            }
            blk += 144u;
            yb0 += 8;
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const float r = muse_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    ym_out[(size_t)m * (size_t)n_sub] = r;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_dflash2_head_subset_q8_0_q8_1(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M,
    int n_sub,
    int K
) {
    const int idx = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub || M <= 0 || K <= 0 || (K & 31) != 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if (lane == 0) {
            for (int m = 0; m < M; ++m) {
                Y[(size_t)m * (size_t)n_sub + idx] = __int_as_float(0xff800000u);
            }
        }
        return;
    }
    const int grp = lane >> 3;
    const int sub = lane & 7;
    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const size_t x_stride = (size_t)nb * sizeof(muse_block_q8_1);
    const uint8_t* wr = W + (size_t)w_row * row_bytes;
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const muse_block_q8_1* xb = reinterpret_cast<const muse_block_q8_1*>(X_q8 + (size_t)m0 * x_stride);
        float* ym_out = Y + (size_t)m0 * (size_t)n_sub + idx;
        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            acc[m] = 0.0f;
        }
        #pragma unroll 1
        for (int b = grp; b < nb; b += 4) {
            const uint8_t* blk = wr + (size_t)b * 34u;
            const uint16_t dh = __ldcs(reinterpret_cast<const uint16_t*>(blk));
            const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
            const int w4 = (int)muse_load_u32_ldcs_aligned2(blk + 2 + sub * 4);
            const muse_block_q8_1* ym = xb + b;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < mc) {
                    const int q4 = __ldg(reinterpret_cast<const int*>(ym->qs) + sub);
                    acc[m] = fmaf(dw * __ldg(&ym->ds.x), (float)__dp4a(w4, q4, 0), acc[m]);
                }
                ym += nb;
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const float r = muse_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    ym_out[(size_t)m * (size_t)n_sub] = r;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_dflash2_head_subset_f32(
    const float* __restrict__ W,
    const int32_t* __restrict__ vocab_ids,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int n_sub,
    int K
) {
    const int idx = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
    if (idx >= n_sub || M <= 0 || K <= 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if (lane == 0) {
            for (int m = 0; m < M; ++m) {
                Y[(size_t)m * (size_t)n_sub + idx] = __int_as_float(0xff800000u);
            }
        }
        return;
    }
    const float* wr = W + (size_t)w_row * (size_t)K;
    for (int m0 = (int)blockIdx.y * 8; m0 < M; m0 += (int)gridDim.y * 8) {
        const int mc = min(8, M - m0);
        const float* xm = X + (size_t)m0 * (size_t)K;
        float* ym_out = Y + (size_t)m0 * (size_t)n_sub + idx;
        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            acc[m] = 0.0f;
        }
        #pragma unroll 1
        for (int k = lane; k < K; k += 32) {
            const float wv = __ldcs(wr + k);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < mc) {
                    acc[m] = fmaf(wv, __ldg(xm + (size_t)m * (size_t)K + k), acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mc) {
                const float r = muse_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    ym_out[(size_t)m * (size_t)n_sub] = r;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_dflash2_topk_s1(
    const float* __restrict__ logits,
    const int32_t* __restrict__ vocab_ids,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int n_rows,
    int n_vocab,
    int k_sel
) {
    __shared__ float s_top_v[32];
    __shared__ int32_t s_top_i[32];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wt[8];
    __shared__ int32_t s_win_thr;

    const int part = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int n_parts = (int)gridDim.x;
    if (row >= n_rows || part >= n_parts || k_sel <= 0 || k_sel > 32) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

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
        int32_t my_tok = 0x7fffffff;
        bool active = false;
        if (pos < c1) {
            my_tok = (vocab_ids != nullptr) ? __ldg(vocab_ids + pos) : pos;
            if (my_tok >= 0) {
                my_v = __ldg(row_l + pos);
                active = muse_dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1]);
            }
        }
        __syncthreads();
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int32_t ct = active ? my_tok : 0x7fffffff;
            int32_t cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int32_t ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int32_t othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || muse_dflash2_better(ov, ot, cv, ct))) {
                    cv = ov;
                    ct = ot;
                    cthr = othr;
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
                int32_t bt = 0x7fffffff;
                int32_t bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || muse_dflash2_better(s_wv[w], s_wi[w], bv, bt))) {
                        bv = s_wv[w];
                        bt = s_wi[w];
                        bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && muse_dflash2_better(bv, bt, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                    int ins = k_sel - 1;
                    while (ins > 0 && muse_dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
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
            } else if (active && !muse_dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                active = false;
            }
            __syncthreads();
        }
    }

    if (tid < k_sel) {
        const size_t out_off = ((size_t)row * (size_t)n_parts + (size_t)part) * (size_t)k_sel + (size_t)tid;
        part_ids[out_off] = s_top_i[tid];
        part_vals[out_off] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_dflash2_topk_s2(
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int n_rows,
    int n_parts,
    int k_sel
) {
    __shared__ float s_top_v[32];
    __shared__ int32_t s_top_i[32];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wt[8];
    __shared__ int32_t s_win_thr;

    const int row = (int)blockIdx.x;
    if (row >= n_rows || k_sel <= 0 || k_sel > 32) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

    if (tid < k_sel) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();

    const int total = n_parts * k_sel;
    const int32_t* row_ids = part_ids + (size_t)row * (size_t)total;
    const float* row_vals = part_vals + (size_t)row * (size_t)total;

    for (int base = 0; base < total; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int32_t my_tok = 0x7fffffff;
        bool active = false;
        if (pos < total) {
            my_tok = __ldg(row_ids + pos);
            if (my_tok != 0x7fffffff) {
                my_v = __ldg(row_vals + pos);
                active = muse_dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1]);
            }
        }
        __syncthreads();
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int32_t ct = active ? my_tok : 0x7fffffff;
            int32_t cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int32_t ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int32_t othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || muse_dflash2_better(ov, ot, cv, ct))) {
                    cv = ov;
                    ct = ot;
                    cthr = othr;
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
                int32_t bt = 0x7fffffff;
                int32_t bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || muse_dflash2_better(s_wv[w], s_wi[w], bv, bt))) {
                        bv = s_wv[w];
                        bt = s_wi[w];
                        bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && muse_dflash2_better(bv, bt, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                    int ins = k_sel - 1;
                    while (ins > 0 && muse_dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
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
            } else if (active && !muse_dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                active = false;
            }
            __syncthreads();
        }
    }

    if (tid < k_sel) {
        out_ids[(size_t)row * (size_t)k_sel + tid] = s_top_i[tid];
        out_vals[(size_t)row * (size_t)k_sel + tid] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_dflash2_select_path(
    const MuseDflash2StepParams* __restrict__ params,
    const uint8_t* __restrict__ pred_cb,
    const uint8_t* __restrict__ succ_cb,
    const float* __restrict__ sel_hp,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_vals,
    int32_t* __restrict__ out_path,
    int32_t* __restrict__ out_top1,
    float* __restrict__ out_probs,
    int draft_rows,
    int rank,
    int k_sel,
    int cb_dtype
) {
    __shared__ float s_qsel[512];
    __shared__ float s_scores[32];
    __shared__ int32_t s_pred;

    if (draft_rows <= 0 || rank <= 0 || rank > 512 || k_sel <= 0 || k_sel > 32) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        s_pred = __ldg(&params->anchor_tok);
    }
    __syncthreads();

    for (int i = 0; i < draft_rows; ++i) {
        const int pred = s_pred;
        const float* hp_i = sel_hp + (size_t)i * (size_t)rank;
        for (int c = tid; c < rank; c += 256) {
            const float pv = (pred >= 0 && pred != 0x7fffffff)
                ? muse_dflash2_read_cb_elem(pred_cb, pred, c, rank, cb_dtype)
                : 0.0f;
            s_qsel[c] = pv * __ldg(hp_i + c);
        }
        __syncthreads();

        for (int j = warp; j < k_sel; j += 8) {
            const int sr = __ldg(top_ids + (size_t)i * (size_t)k_sel + j);
            float dot = 0.0f;
            if (sr >= 0 && sr != 0x7fffffff) {
                for (int c = lane; c < rank; c += 32) {
                    dot = fmaf(muse_dflash2_read_cb_elem(succ_cb, sr, c, rank, cb_dtype), s_qsel[c], dot);
                }
            }
            dot = muse_warp_reduce_sum(dot);
            if (lane == 0) {
                s_scores[j] = __ldg(top_vals + (size_t)i * (size_t)k_sel + j) + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_j = 0;
            float best_s = __int_as_float(0xff800000u);
            int32_t best_id = 0x7fffffff;
            for (int j = 0; j < k_sel; ++j) {
                const float sc = s_scores[j];
                const int32_t id = top_ids[(size_t)i * (size_t)k_sel + j];
                if (muse_dflash2_better(sc, id, best_s, best_id)) {
                    best_s = sc;
                    best_id = id;
                    best_j = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < k_sel; ++j) {
                z += expf(s_scores[j] - best_s);
            }
            const int32_t chosen = top_ids[(size_t)i * (size_t)k_sel + best_j];
            out_path[i] = chosen;
            if (out_top1 != nullptr) {
                out_top1[i] = top_ids[(size_t)i * (size_t)k_sel];
            }
            if (out_probs != nullptr) {
                out_probs[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            }
            s_pred = chosen;
        }
        __syncthreads();
    }
}

}
