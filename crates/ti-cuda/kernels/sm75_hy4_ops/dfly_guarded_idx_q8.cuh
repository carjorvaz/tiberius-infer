struct DflyLoopCtrl {
    float u_draws[8];
    float inv_temp;
    float top_p;
    int32_t top_k;
    float cont_thr;
};

struct DflyLoopOut {
    int32_t stop_flag;
    int32_t draft_n;
    int32_t toks[7];
    float confs[7];
    int32_t q_counts[7];
    int32_t _pad;
    int32_t q_ids[7][64];
    float q_probs[7][64];
};

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_rms_resid_norm_q8(
    float* __restrict__ x,
    const float* __restrict__ o,
    const float* __restrict__ post_proj_norm,
    const float* __restrict__ post_attn_norm,
    float* __restrict__ out_f32_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int D,
    int M,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = D >> 6;
    const int k8 = D >> 3;
    float2* x2 = reinterpret_cast<float2*>(x + (size_t)m * D);
    const float2* o2 = reinterpret_cast<const float2*>(o + (size_t)m * D);
    const float2* wp2 = reinterpret_cast<const float2*>(post_proj_norm);
    const float2* wa2 = post_attn_norm ? reinterpret_cast<const float2*>(post_attn_norm) : nullptr;
    float2* y2 = out_f32_opt ? reinterpret_cast<float2*>(out_f32_opt + (size_t)m * D) : nullptr;

    float ss_o = 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const float2 ov = __ldg(o2 + b * 32 + lane);
        ss_o += ov.x * ov.x + ov.y * ov.y;
    }
    ss_o = block_sum_256(ss_o, sh);
    const float inv_o = rsqrtf(ss_o / (float)D + eps);

    float ss_x = 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        const float2 ov = __ldg(o2 + idx);
        const float2 wp = __ldg(wp2 + idx);
        float rx = ov.x * inv_o * wp.x;
        float ry = ov.y * inv_o * wp.y;
        if (fp16_round) {
            rx = round_f16_f32(rx);
            ry = round_f16_f32(ry);
        }
        float2 xv = x2[idx];
        xv.x += rx;
        xv.y += ry;
        x2[idx] = xv;
        ss_x += xv.x * xv.x + xv.y * xv.y;
    }
    ss_x = block_sum_256(ss_x, sh);
    const float inv_x = rsqrtf(ss_x / (float)D + eps);

    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = x2[idx];
        if (wa2) {
            const float2 w = __ldg(wa2 + idx);
            v.x = v.x * inv_x * w.x;
            v.y = v.y * inv_x * w.y;
        } else {
            v.x *= inv_x;
            v.y *= inv_x;
        }
        if (fp16_round) {
            v.x = round_f16_f32(v.x);
            v.y = round_f16_f32(v.y);
        }
        if (y2) y2[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8 + (size_t)b * 8,
            ds4_out + (size_t)m * nb + b,
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_add_norm_q8(
    float* __restrict__ x,
    const float* __restrict__ add,
    const float* __restrict__ norm_w_opt,
    float* __restrict__ out_f32_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int D,
    int M,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = D >> 6;
    const int k8 = D >> 3;
    float2* x2 = reinterpret_cast<float2*>(x + (size_t)m * D);
    const float2* a2 = reinterpret_cast<const float2*>(add + (size_t)m * D);
    const float2* w2 = norm_w_opt ? reinterpret_cast<const float2*>(norm_w_opt) : nullptr;
    float2* y2 = out_f32_opt ? reinterpret_cast<float2*>(out_f32_opt + (size_t)m * D) : nullptr;

    float ss = 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 xv = x2[idx];
        const float2 av = __ldg(a2 + idx);
        xv.x += av.x;
        xv.y += av.y;
        x2[idx] = xv;
        ss += xv.x * xv.x + xv.y * xv.y;
    }
    ss = block_sum_256(ss, sh);
    const float inv = rsqrtf(ss / (float)D + eps);

    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = x2[idx];
        if (w2) {
            const float2 w = __ldg(w2 + idx);
            v.x = v.x * inv * w.x;
            v.y = v.y * inv * w.y;
        } else {
            v.x *= inv;
            v.y *= inv;
        }
        if (fp16_round) {
            v.x = round_f16_f32(v.x);
            v.y = round_f16_f32(v.y);
        }
        if (y2) y2[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8 + (size_t)b * 8,
            ds4_out + (size_t)m * nb + b,
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_add_final_norm(
    float* __restrict__ x,
    const float* __restrict__ add,
    const float* __restrict__ norm_w_opt,
    float* __restrict__ out_f32,
    int D,
    int M,
    float eps,
    int fp16_round
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    float* xr = x + (size_t)m * D;
    const float* ar = add + (size_t)m * D;
    float* yr = out_f32 + (size_t)m * D;

    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        float4* x4 = reinterpret_cast<float4*>(xr);
        const float4* a4 = reinterpret_cast<const float4*>(ar);
        const float4* w4 = norm_w_opt ? reinterpret_cast<const float4*>(norm_w_opt) : nullptr;
        float4* y4 = reinterpret_cast<float4*>(yr);
        float ss = 0.0f;
        for (int d = tid; d < D4; d += 256) {
            float4 xv = x4[d];
            const float4 av = __ldg(a4 + d);
            xv.x += av.x;
            xv.y += av.y;
            xv.z += av.z;
            xv.w += av.w;
            x4[d] = xv;
            ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        ss = block_sum_256(ss, sh);
        const float inv = rsqrtf(ss / (float)D + eps);
        for (int d = tid; d < D4; d += 256) {
            float4 v = x4[d];
            if (w4) {
                const float4 w = __ldg(w4 + d);
                v.x = v.x * inv * w.x;
                v.y = v.y * inv * w.y;
                v.z = v.z * inv * w.z;
                v.w = v.w * inv * w.w;
            } else {
                v.x *= inv;
                v.y *= inv;
                v.z *= inv;
                v.w *= inv;
            }
            if (fp16_round) {
                v.x = round_f16_f32(v.x);
                v.y = round_f16_f32(v.y);
                v.z = round_f16_f32(v.z);
                v.w = round_f16_f32(v.w);
            }
            y4[d] = v;
        }
    } else {
        float ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const float v = xr[d] + ar[d];
            xr[d] = v;
            ss += v * v;
        }
        ss = block_sum_256(ss, sh);
        const float inv = rsqrtf(ss / (float)D + eps);
        for (int d = tid; d < D; d += 256) {
            const float v = xr[d] * inv * (norm_w_opt ? norm_w_opt[d] : 1.0f);
            yr[d] = fp16_round ? round_f16_f32(v) : v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_hc_prep_q8_guarded(
    const uint8_t* __restrict__ embed_w_s8k,
    const int32_t* __restrict__ ids,
    const float* __restrict__ hf_base,
    int hf_row_stride,
    int hf_row_off,
    const float* __restrict__ hc_hidden_norm,
    const float* __restrict__ hc_embed_norm,
    float* __restrict__ hcin_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    const int32_t* __restrict__ stop_flag_opt,
    int D,
    int M,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    __shared__ uint32_t s_erow_u32[786];
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = D >> 6;
    const int nb2 = nb * 2;
    const int k8_2 = (2 * D) >> 3;

    const float2* hf2 = reinterpret_cast<const float2*>(hf_base + (size_t)(m * hf_row_stride + hf_row_off) * D);
    const float2* hw2 = reinterpret_cast<const float2*>(hc_hidden_norm);
    float ss_h = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float2 v = __ldg(hf2 + i);
        ss_h += v.x * v.x + v.y * v.y;
    }
    ss_h = block_sum_256(ss_h, sh);
    const float inv_h = rsqrtf(ss_h / (float)D + eps);
    float2* hc0 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)m * (2 * D)) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(hf2 + idx);
        const float2 w = __ldg(hw2 + idx);
        v.x = v.x * inv_h * w.x;
        v.y = v.y * inv_h * w.y;
        if (fp16_round) { v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y); }
        if (hc0) hc0[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8_2 + (size_t)b * 8,
            ds4_out + (size_t)m * nb2 + b,
            lane, hi
        );
    }

    const int tok = ids[m];
    const int erow_bytes = (D >> 8) * 262;
    const uint8_t* erow_g = embed_w_s8k + (size_t)tok * (size_t)erow_bytes;
    const uint8_t* erow = erow_g;
    if (erow_bytes <= 3144) {
        uint8_t* s_bytes = reinterpret_cast<uint8_t*>(s_erow_u32);
        if (((reinterpret_cast<uintptr_t>(erow_g) & 3u) == 0u) && ((erow_bytes & 3) == 0)) {
            const int n_u32 = erow_bytes >> 2;
            const uint32_t* g32 = reinterpret_cast<const uint32_t*>(erow_g);
            for (int i = tid; i < n_u32; i += 256) {
                s_erow_u32[i] = g32[i];
            }
        } else {
            for (int i = tid; i < erow_bytes; i += 256) {
                s_bytes[i] = erow_g[i];
            }
        }
        __syncthreads();
        erow = s_bytes;
    }

    const float2* ew2 = reinterpret_cast<const float2*>(hc_embed_norm);
    float ss_e = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float vx = ops_decode_s8k_elem(erow, i * 2);
        const float vy = ops_decode_s8k_elem(erow, i * 2 + 1);
        ss_e += vx * vx + vy * vy;
    }
    ss_e = block_sum_256(ss_e, sh);
    const float inv_e = rsqrtf(ss_e / (float)D + eps);
    float2* hc1 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)m * (2 * D) + D) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float vx = ops_decode_s8k_elem(erow, idx * 2);
        float vy = ops_decode_s8k_elem(erow, idx * 2 + 1);
        const float2 w = __ldg(ew2 + idx);
        vx = vx * inv_e * w.x;
        vy = vy * inv_e * w.y;
        if (fp16_round) { vx = round_f16_f32(vx); vy = round_f16_f32(vy); }
        if (hc1) hc1[idx] = make_float2(vx, vy);
        ops_quantize_q8_1_warp_p(
            vx, vy,
            q12_out + (size_t)m * k8_2 + (size_t)(nb + b) * 8,
            ds4_out + (size_t)m * nb2 + (nb + b),
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_hcorr_conf_guarded(
    const float* __restrict__ hf_base,
    int hf_row_off,
    const float* __restrict__ delta,
    const float* __restrict__ conf_w,
    const float* __restrict__ conf_b,
    float* __restrict__ hcorr_out,
    const DflyLoopCtrl* __restrict__ ctrl,
    DflyLoopOut* __restrict__ loop_out,
    int D,
    int step_idx,
    int check_conf
) {
    __shared__ float sh[8];
    if (step_idx < 0 || step_idx >= 7) return;
    if (step_idx > 0 && loop_out->stop_flag != 0) return;
    const int tid = (int)threadIdx.x;
    const float* hf_row = hf_base + (size_t)(hf_row_off) * D;
    float dot = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = __ldg(hf_row + d) + __ldg(delta + d);
        hcorr_out[d] = v;
        if (check_conf) {
            dot = fmaf(v, __ldg(conf_w + d), dot);
        }
    }
    if (check_conf) {
        dot = block_sum_256(dot, sh);
        if (tid == 0) {
            const float c = sigmoidf_(dot + conf_b[0]);
            loop_out->confs[step_idx] = c;
            if (!isfinite(c) || c < ctrl->cont_thr) {
                loop_out->stop_flag = 1;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_cand_score_dp4a_guarded(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ x,
    float* __restrict__ out_scores,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int HID,
    int code_id,
    int is_soa8,
    int hi
) {
    __shared__ int4 s_q12[384];
    __shared__ float4 s_ds4[48];
    __shared__ float s_part[2][4];

    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = HID >> 6;
    if (HID <= 0 || HID > 3072 || (HID & 255) != 0) return;

    if (code_id != 0) {
        for (int b = warp; b < nb; b += 8) {
            const float2 v = __ldg(reinterpret_cast<const float2*>(x + (size_t)b * 64) + lane);
            ops_quantize_q8_1_warp_p(v.x, v.y, &s_q12[b * 8], &s_ds4[b], lane, hi);
        }
        __syncthreads();
    }

    const int cand_local = warp >> 2;
    const int w4 = warp & 3;
    const int c_idx = (int)blockIdx.x * 2 + cand_local;

    float acc = 0.0f;
    if (c_idx < N) {
        const int tok = cand_ids[c_idx];
        if (code_id == 0) {
            const float* row = reinterpret_cast<const float*>(W) + (size_t)tok * HID;
            for (int d = w4 * 32 + lane; d < HID; d += 128) {
                acc = fmaf(__ldg(row + d), __ldg(x + d), acc);
            }
        } else {
            const int n_sb = HID >> 8;
            const int sb_bytes = sk_sb_bytes(code_id);
            const float half_bias = sk_half_bias(code_id);
            const int g = lane >> 3;
            const int l = lane & 7;
            const int tile = tok >> 3;
            const int r_in_tile = tok & 7;
            const size_t soa8_sb_bytes = (size_t)sb_bytes * 8;

            for (int s = w4; s < n_sb; s += 4) {
                int w_lo, w_hi;
                float eff;
                if (is_soa8) {
                    const uint8_t* sb = W + ((size_t)tile * n_sb + (size_t)s) * soa8_sb_bytes;
                    ops_load_sk_soa8_single_row(sb, code_id, r_in_tile, g, lane, w_lo, w_hi, eff);
                } else {
                    const uint8_t* blk = W + ((size_t)tok * n_sb + (size_t)s) * (size_t)sb_bytes;
                    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                    eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                    ops_load_sk_aos_lane(blk, code_id, lane, w_lo, w_hi);
                }
                const int b = s * 4 + g;
                const float4 ds = s_ds4[b];
                const int4 x12 = s_q12[b * 8 + l];
                float term;
                if (hi) {
                    const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                    const int p2 = ops_dp4a_s32(w_lo, x12.z, ops_dp4a_s32(w_hi, x12.w, 0));
                    term = fmaf(ds.y, (float)p2, ds.x * (float)p1);
                } else {
                    const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                    term = ds.x * (float)p1;
                }
                acc = fmaf(eff, term, acc);
                if (code_id != 8 && l == 0) {
                    acc = fmaf(-eff * half_bias, ds.z, acc);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        }
    }
    if (lane == 0) {
        s_part[cand_local][w4] = acc;
    }
    __syncthreads();

    if (tid < 2) {
        const int c_out = (int)blockIdx.x * 2 + tid;
        if (c_out < N) {
            out_scores[c_out] = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void k_dfly_pick_cand_step(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_scores,
    const DflyLoopCtrl* __restrict__ ctrl,
    DflyLoopOut* __restrict__ loop_out,
    int N,
    int step_idx
) {
    __shared__ float s_val[64];
    __shared__ int32_t s_id[64];
    __shared__ float s_w[64];

    const int tid = (int)threadIdx.x;
    if (step_idx < 0 || step_idx >= 7 || N <= 0 || N > 64) return;
    if (step_idx == 0) {
        if (tid == 0) {
            loop_out->stop_flag = 0;
            loop_out->draft_n = 0;
        }
        __syncthreads();
    } else if (loop_out->stop_flag != 0) {
        return;
    }

    const bool valid = (tid < N);
    float v = valid ? cand_scores[tid] : -INFINITY;
    if (valid && !(v == v)) v = -INFINITY;
    s_val[tid] = v;
    s_id[tid] = valid ? cand_ids[tid] : 0x7FFFFFFF;
    __syncthreads();

    const float u_draw = ctrl->u_draws[step_idx];
    if (u_draw < 0.0f || ctrl->top_k == 1) {
        if (tid == 0) {
            int best_i = 0;
            float best_s = -INFINITY;
            for (int i = 0; i < N; ++i) {
                if (s_val[i] > best_s) {
                    best_s = s_val[i];
                    best_i = i;
                }
            }
            loop_out->toks[step_idx] = s_id[best_i];
            loop_out->q_counts[step_idx] = 0;
            loop_out->draft_n = step_idx + 1;
        }
        return;
    }

    for (int k = 2; k <= 64; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0);
                const float va = s_val[tid];
                const float vb = s_val[ixj];
                const int32_t ia = s_id[tid];
                const int32_t ib = s_id[ixj];
                const bool a_before_b = (va > vb) || (va == vb && ia < ib);
                const bool swap_ab = desc ? (!a_before_b) : a_before_b;
                if (swap_ab) {
                    s_val[tid] = vb;
                    s_val[ixj] = va;
                    s_id[tid] = ib;
                    s_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    const int k_lim = (ctrl->top_k > 0 && ctrl->top_k < N) ? ctrl->top_k : N;
    const float max_l = s_val[0];
    const float inv_t = ctrl->inv_temp;
    const float cutoff = max_l - ((inv_t > 0.0f) ? (25.0f / inv_t) : 0.0f);
    float w = 0.0f;
    if (tid < k_lim && (ctrl->top_k > 0 || tid == 0 || s_val[tid] >= cutoff)) {
        const float z = (s_val[tid] - max_l) * inv_t;
        w = (z > -80.0f) ? expf(z) : 0.0f;
    }
    s_w[tid] = w;
    __syncthreads();

    if (tid == 0) {
        double psum = 0.0;
        int active_n = 0;
        for (int i = 0; i < k_lim; ++i) {
            if (s_w[i] > 0.0f) {
                psum += (double)s_w[i];
                active_n = i + 1;
            }
        }
        if (psum <= 0.0 || active_n <= 0) {
            loop_out->q_ids[step_idx][0] = s_id[0];
            loop_out->q_probs[step_idx][0] = 1.0f;
            loop_out->q_counts[step_idx] = 1;
            loop_out->toks[step_idx] = s_id[0];
            loop_out->draft_n = step_idx + 1;
            return;
        }
        const double top_p = (double)fminf(1.0f, fmaxf(1e-6f, ctrl->top_p));
        double cum = 0.0;
        int keep = active_n;
        for (int i = 0; i < active_n; ++i) {
            cum += (double)s_w[i] / psum;
            if (cum >= top_p) {
                keep = i + 1;
                break;
            }
        }
        double sub_sum = 0.0;
        for (int i = 0; i < keep; ++i) {
            sub_sum += (double)s_w[i];
        }
        double f32_sum = 0.0;
        for (int i = 0; i < keep; ++i) {
            const float pf = (sub_sum > 0.0) ? (float)((double)s_w[i] / sub_sum) : ((i == 0) ? 1.0f : 0.0f);
            loop_out->q_ids[step_idx][i] = s_id[i];
            loop_out->q_probs[step_idx][i] = pf;
            f32_sum += (double)pf;
        }
        const double u_clamped = (double)fminf(0.99999994f, fmaxf(0.0f, u_draw));
        const double target = u_clamped * f32_sum;
        double acc = 0.0;
        int32_t picked = s_id[keep - 1];
        for (int i = 0; i < keep; ++i) {
            acc += (double)loop_out->q_probs[step_idx][i];
            if (acc >= target) {
                picked = s_id[i];
                break;
            }
        }
        loop_out->q_counts[step_idx] = keep;
        loop_out->toks[step_idx] = picked;
        loop_out->draft_n = step_idx + 1;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_compact_hcorr_rows(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ src_rows,
    int n_pass,
    int D
) {
    const int p = (int)blockIdx.x;
    if (p >= n_pass) return;
    const int r = src_rows[p];
    const int tid = (int)threadIdx.x;
    const float* srow = src + (size_t)r * D;
    float* drow = dst + (size_t)p * D;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(srow);
        float4* d4 = reinterpret_cast<float4*>(drow);
        for (int i = tid; i < D4; i += 256) {
            d4[i] = __ldg(s4 + i);
        }
    } else {
        for (int i = tid; i < D; i += 256) {
            drow[i] = __ldg(srow + i);
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void k_dfly_gather_topn_scores(
    const float* __restrict__ logits,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ out_scores,
    int V,
    int K,
    int N
) {
    const int k = (int)blockIdx.x;
    if (k >= K) return;
    const int tid = (int)threadIdx.x;
    const float* lrow = logits + (size_t)k * V;
    const int32_t* irow = cand_ids + (size_t)k * N;
    float* srow = out_scores + (size_t)k * N;
    for (int i = tid; i < N; i += 64) {
        const int id = irow[i];
        srow[i] = (id >= 0 && id < V) ? __ldg(lrow + id) : -INFINITY;
    }
}

extern "C" __global__ __launch_bounds__(32) void k_hy4_logits_max_finish_v2(
    const float* __restrict__ part_max,
    float* __restrict__ out_max,
    uint32_t* __restrict__ out_counts,
    float* __restrict__ out_sum_exp,
    int M,
    int n_parts
) {
    const int m = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    if (m >= M) return;
    const float* pm = part_max + (size_t)m * n_parts;
    float mx = -INFINITY;
    for (int p = lane; p < n_parts; p += 32) {
        mx = fmaxf(mx, pm[p]);
    }
    mx = ops_warp_max(mx);
    if (lane == 0) {
        out_max[m] = mx;
        out_counts[m] = 0u;
        if (out_sum_exp != nullptr) {
            out_sum_exp[m] = 0.0f;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4_logits_compact_filter_v2(
    const float* __restrict__ logits,
    const float* __restrict__ out_max,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_counts,
    float* __restrict__ out_sum_exp,
    const float* __restrict__ row_margins_opt,
    const float* __restrict__ row_inv_temps_opt,
    int V,
    int M,
    float margin,
    float inv_temp,
    int cap,
    int n_parts
) {
    __shared__ float sh[8];
    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (p >= n_parts || m >= M || V <= 0) return;

    const float max_m = out_max[m];
    const float marg_m = row_margins_opt ? row_margins_opt[m] : margin;
    const float inv_t = row_inv_temps_opt ? row_inv_temps_opt[m] : inv_temp;
    const float cutoff = max_m - marg_m;
    const bool do_sum = (out_sum_exp != nullptr) && (inv_t > 0.0f) && isfinite(max_m) && (max_m > -1e30f);
    const uint32_t cap_u = (uint32_t)max(0, cap);
    uint32_t* cnt_ptr = out_counts + m;
    int32_t* dst_ids = out_ids + (size_t)m * cap;
    float* dst_vals = out_vals + (size_t)m * cap;

    const float* row = logits + (size_t)m * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    float sum_e = 0.0f;
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            const int b = i4 * 4;
            if (do_sum) {
                const float zx = (v.x - max_m) * inv_t;
                const float zy = (v.y - max_m) * inv_t;
                const float zz = (v.z - max_m) * inv_t;
                const float zw = (v.w - max_m) * inv_t;
                if (zx > -80.0f) sum_e += expf(zx);
                if (zy > -80.0f) sum_e += expf(zy);
                if (zz > -80.0f) sum_e += expf(zz);
                if (zw > -80.0f) sum_e += expf(zw);
            }
            ops_logits_compact_emit(v.x, b, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.y, b + 1, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.z, b + 2, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.w, b + 3, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            const float val = __ldg(row + i);
            if (do_sum) {
                const float z = (val - max_m) * inv_t;
                if (z > -80.0f) sum_e += expf(z);
            }
            ops_logits_compact_emit(val, i, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
        }
    }
    if (do_sum) {
        sum_e = block_sum_256(sum_e, sh);
        if (tid == 0) {
            atomicAdd(&out_sum_exp[m], sum_e);
        }
    }
}

__device__ __forceinline__ uint32_t ops_r4_qh_byte(
    const uint8_t* __restrict__ qh_row,
    int lane
) {
    const int w = lane >> 4;
    const int sh = (lane & 15) * 2;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(qh_row);
    const uint32_t m0 = (__ldg(qp + 0 + w) >> sh) & 3u;
    const uint32_t m1 = (__ldg(qp + 2 + w) >> sh) & 3u;
    const uint32_t m2 = (__ldg(qp + 4 + w) >> sh) & 3u;
    const uint32_t m3 = (__ldg(qp + 6 + w) >> sh) & 3u;
    return (m0 & 1u)
         | ((m1 & 1u) << 1)
         | ((m2 & 1u) << 2)
         | ((m3 & 1u) << 3)
         | ((m0 & 2u) << 3)
         | ((m1 & 2u) << 4)
         | ((m2 & 2u) << 5)
         | ((m3 & 2u) << 6);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_sk_r4_f16(
    const uint8_t* __restrict__ W_r4,
    uint16_t* __restrict__ out_f16,
    int N,
    int K,
    int code_id
) {
    const int n_sb = K >> 8;
    const int blk_t = (int)blockIdx.x;
    const int tile = blk_t / n_sb;
    const int s = blk_t - tile * n_sb;
    if (tile >= (N >> 3)) return;
    const int r = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int q = r >> 2;
    const int k = r & 3;
    const int g = lane >> 3;
    const int sb_bytes = sk_sb_bytes(code_id);
    const int quad_bytes = sb_bytes * 4;
    const int sb8_bytes = sb_bytes * 8;
    const float half_bias = sk_half_bias(code_id);
    const uint8_t* quad = W_r4 + ((size_t)tile * (size_t)n_sb + (size_t)s) * (size_t)sb8_bytes
                        + (size_t)q * (size_t)quad_bytes;

    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(quad) + k);
    const uint8_t sc = __ldg(quad + 8 + g * 4 + k);
    const float eff = fp16_bits_to_f32(dh) * ((float)sc * (1.0f / 255.0f));
    const float neg_b = -half_bias * eff;

    uint4 out_u4;
    if (code_id == 8) {
        const uint32_t p0 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + (0 * 4 + k) * 64) + lane) ^ 0x8080u;
        const uint32_t p1 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + (1 * 4 + k) * 64) + lane) ^ 0x8080u;
        const uint32_t p2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + (2 * 4 + k) * 64) + lane) ^ 0x8080u;
        const uint32_t p3 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + (3 * 4 + k) * 64) + lane) ^ 0x8080u;
        const uint32_t p01 = __byte_perm(p0, p1, 0x5140u);
        const uint32_t p23 = __byte_perm(p2, p3, 0x5140u);
        const uint32_t w0 = __byte_perm(p01, p23, 0x5410u);
        const uint32_t w1 = __byte_perm(p01, p23, 0x7632u);
        out_u4 = ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(w0 & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w0 >> 24) * eff,
            (float)(int8_t)(w1 & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w1 >> 24) * eff
        );
    } else {
        uint32_t w_lo, w_hi;
        if (code_id == 3) {
            const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + k * 64) + lane);
            const uint32_t hm = ops_r4_qh_byte(quad + 280 + k * 32, lane);
            const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
            const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
            w_lo = __byte_perm(a, b, 0x6420u)
                 | ((hm << 2) & 0x00000004u)
                 | ((hm << 9) & 0x00000400u)
                 | ((hm << 16) & 0x00040000u)
                 | ((hm << 23) & 0x04000000u);
            w_hi = __byte_perm(a, b, 0x7531u)
                 | ((hm >> 2) & 0x00000004u)
                 | ((hm << 5) & 0x00000400u)
                 | ((hm << 12) & 0x00040000u)
                 | ((hm << 19) & 0x04000000u);
        } else {
            const uint32_t e = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + k * 128) + lane);
            const uint32_t o = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + k * 128 + 64) + lane);
            const uint32_t nib4 = __byte_perm(e, o, 0x5140u);
            const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
            const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
            w_lo = __byte_perm(lo_nib, hi_nib, 0x5140u);
            w_hi = __byte_perm(lo_nib, hi_nib, 0x7362u);
            if (code_id == 5) {
                const uint32_t hm = ops_r4_qh_byte(quad + 536 + k * 32, lane);
                w_lo |= ((hm << 4) & 0x00000010u)
                      | ((hm << 11) & 0x00001000u)
                      | ((hm << 18) & 0x00100000u)
                      | ((hm << 25) & 0x10000000u);
                w_hi |= (hm & 0x00000010u)
                      | ((hm << 7) & 0x00001000u)
                      | ((hm << 14) & 0x00100000u)
                      | ((hm << 21) & 0x10000000u);
            } else if (code_id == 6) {
                const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 536 + k * 64) + lane);
                const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
                const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
                w_lo |= __byte_perm(ha, hb, 0x6420u);
                w_hi |= __byte_perm(ha, hb, 0x7531u);
            }
        }
        out_u4 = ops_pack_8_f32_to_h2_u4(
            fmaf((float)(w_lo & 0xFFu), eff, neg_b),
            fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_b),
            fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_b),
            fmaf((float)(w_lo >> 24), eff, neg_b),
            fmaf((float)(w_hi & 0xFFu), eff, neg_b),
            fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_b),
            fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_b),
            fmaf((float)(w_hi >> 24), eff, neg_b)
        );
    }
    const size_t dst_row = (size_t)(tile * 8 + r) * (size_t)K + (size_t)s * 256 + (size_t)lane * 8;
    *reinterpret_cast<uint4*>(out_f16 + dst_row) = out_u4;
}

__device__ __forceinline__ void ops_idx_pool_norm_rope_write_q8(
    float wv,
    float* s_buf,
    float* s_red,
    const float* __restrict__ knw,
    uint8_t* __restrict__ kpool_dst,
    int grp_pos,
    float theta,
    float eps,
    int tid
) {
    const float ss = ops_block_sum_128(wv * wv, s_red);
    const float inv = rsqrtf(ss / 128.0f + eps);
    s_buf[tid] = wv * inv * __ldg(knw + tid);
    __syncthreads();
    if (tid < 32) {
        float sn, cs;
        ops_rope_sincos_f64(grp_pos, tid, theta, sn, cs);
        const int p0 = 64 + tid * 2;
        const float x0 = s_buf[p0];
        const float x1 = s_buf[p0 + 1];
        s_buf[p0] = x0 * cs - x1 * sn;
        s_buf[p0 + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    const float v = s_buf[tid];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_sc)));
    reinterpret_cast<int8_t*>(kpool_dst)[tid] = (int8_t)q;
    if ((tid & 31) == 0) {
        reinterpret_cast<uint16_t*>(kpool_dst + 128)[tid >> 5] = __half_as_ushort(__float2half(sc));
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_kvg_pool_write_q8(
    const float* __restrict__ ik_f,
    const float* __restrict__ tk_nw,
    const uint8_t* __restrict__ w_kv_q8row,
    const uint8_t* __restrict__ w_kg_q8row,
    const float* __restrict__ ape,
    const float* __restrict__ knw,
    const int32_t* __restrict__ phys_dsa,
    uint8_t* __restrict__ kpool_q8,
    int g_tok0,
    int n_grp,
    int p0,
    float theta,
    float eps
) {
    __shared__ float s_ikh[4][128];
    __shared__ float s_acc[128];
    __shared__ float s_red[4];

    const int g_idx = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (g_idx >= n_grp) return;

    const int tok0 = g_tok0 + g_idx * 4;
    const int pos0 = p0 + tok0;
    const int phys_grp = __ldg(phys_dsa + tok0) >> 2;
    const float tw = __ldg(tk_nw + tid);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = __ldg(ik_f + (size_t)(tok0 + j) * 128 + tid);
        const float ss = ops_block_sum_128(x * x, s_red);
        s_ikh[j][tid] = x * rsqrtf(ss / 128.0f + eps) * tw;
    }
    __syncthreads();

    const float sc_v = __ldg(reinterpret_cast<const float*>(w_kv_q8row) + tid);
    const float sc_g = __ldg(reinterpret_cast<const float*>(w_kg_q8row) + tid);
    const uint32_t* qv4 = reinterpret_cast<const uint32_t*>(w_kv_q8row + 512 + (size_t)tid * 128);
    const uint32_t* qg4 = reinterpret_cast<const uint32_t*>(w_kg_q8row + 512 + (size_t)tid * 128);
    float iv0 = 0.0f, iv1 = 0.0f, iv2 = 0.0f, iv3 = 0.0f;
    float ig0 = 0.0f, ig1 = 0.0f, ig2 = 0.0f, ig3 = 0.0f;

    for (int k4 = 0; k4 < 32; ++k4) {
        const uint32_t wv = __ldg(qv4 + k4);
        const uint32_t wg = __ldg(qg4 + k4);
        const int k = k4 << 2;
        const float v0 = (float)(int8_t)(wv & 0xFFu);
        const float v1 = (float)(int8_t)((wv >> 8) & 0xFFu);
        const float v2 = (float)(int8_t)((wv >> 16) & 0xFFu);
        const float v3 = (float)(int8_t)(wv >> 24);
        const float g0 = (float)(int8_t)(wg & 0xFFu);
        const float g1 = (float)(int8_t)((wg >> 8) & 0xFFu);
        const float g2 = (float)(int8_t)((wg >> 16) & 0xFFu);
        const float g3 = (float)(int8_t)(wg >> 24);

        const float4 x0 = *reinterpret_cast<const float4*>(&s_ikh[0][k]);
        iv0 = fmaf(v0, x0.x, fmaf(v1, x0.y, fmaf(v2, x0.z, fmaf(v3, x0.w, iv0))));
        ig0 = fmaf(g0, x0.x, fmaf(g1, x0.y, fmaf(g2, x0.z, fmaf(g3, x0.w, ig0))));
        const float4 x1 = *reinterpret_cast<const float4*>(&s_ikh[1][k]);
        iv1 = fmaf(v0, x1.x, fmaf(v1, x1.y, fmaf(v2, x1.z, fmaf(v3, x1.w, iv1))));
        ig1 = fmaf(g0, x1.x, fmaf(g1, x1.y, fmaf(g2, x1.z, fmaf(g3, x1.w, ig1))));
        const float4 x2 = *reinterpret_cast<const float4*>(&s_ikh[2][k]);
        iv2 = fmaf(v0, x2.x, fmaf(v1, x2.y, fmaf(v2, x2.z, fmaf(v3, x2.w, iv2))));
        ig2 = fmaf(g0, x2.x, fmaf(g1, x2.y, fmaf(g2, x2.z, fmaf(g3, x2.w, ig2))));
        const float4 x3 = *reinterpret_cast<const float4*>(&s_ikh[3][k]);
        iv3 = fmaf(v0, x3.x, fmaf(v1, x3.y, fmaf(v2, x3.z, fmaf(v3, x3.w, iv3))));
        ig3 = fmaf(g0, x3.x, fmaf(g1, x3.y, fmaf(g2, x3.z, fmaf(g3, x3.w, ig3))));
    }

    const float l0 = ig0 * sc_g + __ldg(ape + 0 * 128 + tid);
    const float l1 = ig1 * sc_g + __ldg(ape + 1 * 128 + tid);
    const float l2 = ig2 * sc_g + __ldg(ape + 2 * 128 + tid);
    const float l3 = ig3 * sc_g + __ldg(ape + 3 * 128 + tid);
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));
    const float wv_sum = (((e0 * iv0 + e1 * iv1) + (e2 * iv2 + e3 * iv3)) * sc_v) * inv_s;

    ops_idx_pool_norm_rope_write_q8(
        wv_sum, s_acc, s_red, knw, kpool_q8 + (size_t)phys_grp * 136, pos0, theta, eps, tid
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_pool_from_tail_q8(
    const float* __restrict__ ivg_tail,
    const float* __restrict__ ape,
    const float* __restrict__ knw,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ swa_rings,
    const int32_t* __restrict__ phys_dsa,
    uint8_t* __restrict__ kpool_q8,
    int M,
    float theta,
    float eps
) {
    __shared__ float s_acc[128];
    __shared__ float s_red[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;

    const int pos = __ldg(pos_arr + m);
    if ((pos & 3) != 3) return;

    const int ring = __ldg(swa_rings + m);
    const int slot_base = (pos & 15) & ~3;
    const int phys_grp = __ldg(phys_dsa + m) >> 2;
    const int grp_pos = pos - 3;
    const float* base = ivg_tail + ((size_t)ring * 16 + (size_t)slot_base) * 256;

    const float iv0 = __ldg(base + 0 * 256 + tid);
    const float iv1 = __ldg(base + 1 * 256 + tid);
    const float iv2 = __ldg(base + 2 * 256 + tid);
    const float iv3 = __ldg(base + 3 * 256 + tid);
    const float l0 = __ldg(base + 0 * 256 + 128 + tid) + __ldg(ape + 0 * 128 + tid);
    const float l1 = __ldg(base + 1 * 256 + 128 + tid) + __ldg(ape + 1 * 128 + tid);
    const float l2 = __ldg(base + 2 * 256 + 128 + tid) + __ldg(ape + 2 * 128 + tid);
    const float l3 = __ldg(base + 3 * 256 + 128 + tid) + __ldg(ape + 3 * 128 + tid);
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));
    const float wv_sum = ((e0 * iv0 + e1 * iv1) + (e2 * iv2 + e3 * iv3)) * inv_s;

    ops_idx_pool_norm_rope_write_q8(
        wv_sum, s_acc, s_red, knw, kpool_q8 + (size_t)phys_grp * 136, grp_pos, theta, eps, tid
    );
}

__device__ __forceinline__ uint2 ops_idx_load_kpool_q8_lane(
    const uint8_t* __restrict__ row,
    int lane
) {
    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(row) + lane);
    const float sc = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row + 128) + (lane >> 3)));
    const __half2 h0 = __floats2half2_rn(
        (float)(int8_t)(q4 & 0xFFu) * sc,
        (float)(int8_t)((q4 >> 8) & 0xFFu) * sc
    );
    const __half2 h1 = __floats2half2_rn(
        (float)(int8_t)((q4 >> 16) & 0xFFu) * sc,
        (float)(int8_t)(q4 >> 24) * sc
    );
    return make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_score_tc_q8(
    const uint16_t* __restrict__ iq_f16,
    const float* __restrict__ hw_f32,
    const uint8_t* __restrict__ kpool_q8,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ scores_out,
    int max_blocks,
    int bt_stride,
    int block_size,
    int max_g,
    int index_topk,
    int kpool,
    int M
) {
    __shared__ __half s_q[16][136];
    __shared__ __half s_k[32][136];
    __shared__ float s_hw[16];

    const int tid_all = (int)threadIdx.x;
    const int n_top = index_topk / kpool - 1;
    const float hscale = 0.02209708691207961f;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int grp_per_blk = block_size / kpool;
    const int gmask = grp_per_blk - 1;
    const bool gpow2 = (grp_per_blk > 0) && ((grp_per_blk & gmask) == 0);
    const int gshift = gpow2 ? (__ffs(grp_per_blk) - 1) : 0;
    const uint2 zero2 = make_uint2(0u, 0u);

    if (bt_stride == 0 && M >= 8) {
        const int m0 = (int)blockIdx.x * 16;
        const int q_cnt = min(16, M - m0);
        if (q_cnt <= 0) return;

        int grp_max = 0;
        for (int qi = 0; qi < q_cnt; ++qi) {
            const int gq = __ldg(pos_arr + m0 + qi) / kpool;
            if (gq > grp_max) grp_max = gq;
        }
        if (grp_max <= n_top) return;

        for (int g_base = (int)blockIdx.y * 32; g_base < grp_max; g_base += (int)gridDim.y * 32) {
            for (int j = 0; j < 8; ++j) {
                const int g_loc = warp * 8 + j;
                const int g = g_base + g_loc;
                uint2* dst2 = reinterpret_cast<uint2*>(&s_k[g_loc][0]);
                if (g < grp_max) {
                    const int blk_idx = gpow2 ? (g >> gshift) : (g / grp_per_blk);
                    const int blk_off = gpow2 ? (g & gmask) : (g % grp_per_blk);
                    const int phys_grp = (blk_idx < max_blocks)
                        ? ((__ldg(block_tables + blk_idx) * grp_per_blk) + blk_off)
                        : 0;
                    dst2[lane] = ops_idx_load_kpool_q8_lane(kpool_q8 + (size_t)phys_grp * 136, lane);
                } else {
                    dst2[lane] = zero2;
                }
            }
            __syncthreads();

            for (int qi = 0; qi < q_cnt; ++qi) {
                const int m_q = m0 + qi;
                const int grp_q = __ldg(pos_arr + m_q) / kpool;
                if (grp_q <= n_top || g_base >= grp_q) continue;

                if (tid_all < 16) {
                    s_hw[tid_all] = __ldg(hw_f32 + (size_t)m_q * 16 + tid_all) * hscale;
                }
                const uint4* q4_src = reinterpret_cast<const uint4*>(iq_f16 + (size_t)m_q * 2048);
                for (int idx = tid_all; idx < 256; idx += 128) {
                    const int r = idx >> 4;
                    const int c8 = (idx & 15) << 3;
                    *reinterpret_cast<uint4*>(&s_q[r][c8]) = __ldg(q4_src + idx);
                }
                __syncthreads();

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (int k = 0; k < 128; k += 8) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[groupID][k + tid * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[groupID + 8][k + tid * 2]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[warp * 8 + groupID][k + tid * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(b0)
                    );
                }

                const float w0 = s_hw[groupID];
                const float w1 = s_hw[groupID + 8];
                float v_even = fmaxf(0.0f, d0) * w0 + fmaxf(0.0f, d2) * w1;
                float v_odd  = fmaxf(0.0f, d1) * w0 + fmaxf(0.0f, d3) * w1;
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 4);
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 8);
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 16);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 4);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 8);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 16);

                if (groupID == 0) {
                    float* out_row = scores_out + (size_t)m_q * (size_t)max_g;
                    const int g0 = g_base + warp * 8 + tid * 2;
                    if (g0 < grp_q) out_row[g0] = v_even;
                    if (g0 + 1 < grp_q) out_row[g0 + 1] = v_odd;
                }
                __syncthreads();
            }
        }
        return;
    }

    const int m = (int)blockIdx.x;
    if (m >= M) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (grp <= n_top) return;

    if (tid_all < 16) {
        s_hw[tid_all] = __ldg(hw_f32 + (size_t)m * 16 + tid_all) * hscale;
    }
    const uint4* q4_src = reinterpret_cast<const uint4*>(iq_f16 + (size_t)m * 2048);
    for (int idx = tid_all; idx < 256; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&s_q[r][c8]) = __ldg(q4_src + idx);
    }

    const int32_t* bt_row = block_tables + (size_t)m * (size_t)bt_stride;
    float* out_row = scores_out + (size_t)m * (size_t)max_g;

    for (int g_base = (int)blockIdx.y * 32; g_base < grp; g_base += (int)gridDim.y * 32) {
        for (int j = 0; j < 8; ++j) {
            const int g_loc = warp * 8 + j;
            const int g = g_base + g_loc;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_k[g_loc][0]);
            if (g < grp) {
                const int blk_idx = gpow2 ? (g >> gshift) : (g / grp_per_blk);
                const int blk_off = gpow2 ? (g & gmask) : (g % grp_per_blk);
                const int phys_grp = (blk_idx < max_blocks)
                    ? ((__ldg(bt_row + blk_idx) * grp_per_blk) + blk_off)
                    : 0;
                dst2[lane] = ops_idx_load_kpool_q8_lane(kpool_q8 + (size_t)phys_grp * 136, lane);
            } else {
                dst2[lane] = zero2;
            }
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 128; k += 8) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[groupID][k + tid * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[groupID + 8][k + tid * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[warp * 8 + groupID][k + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(b0)
            );
        }

        const float hw0 = s_hw[groupID];
        const float hw1 = s_hw[groupID + 8];
        float ev = fmaxf(d0, 0.0f) * hw0 + fmaxf(d2, 0.0f) * hw1;
        float od = fmaxf(d1, 0.0f) * hw0 + fmaxf(d3, 0.0f) * hw1;
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 4);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 4);
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 8);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 8);
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 16);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 16);
        if (groupID == 0) {
            const int g_ev = g_base + warp * 8 + tid * 2;
            if (g_ev < grp) out_row[g_ev] = ev;
            if (g_ev + 1 < grp) out_row[g_ev + 1] = od;
        }
        if (g_base + (int)gridDim.y * 32 < grp) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_topk511_part(
    const float* __restrict__ scores,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ part_scores,
    int32_t* __restrict__ part_idx,
    int max_g,
    int n_top,
    int index_topk,
    int kpool,
    int M,
    int n_parts
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    __shared__ uint32_t s_meta[4];

    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (p >= n_parts || m >= M || n_top <= 0 || n_parts <= 0) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (pos < index_topk || grp <= n_top) return;

    const int chunk = (grp + n_parts - 1) / n_parts;
    const int g_begin = p * chunk;
    const int g_end = min(grp, g_begin + chunk);
    const int slice_len = max(0, g_end - g_begin);
    const float* row = scores + (size_t)m * (size_t)max_g;
    float* out_s = part_scores + ((size_t)m * (size_t)n_parts + (size_t)p) * (size_t)n_top;
    int32_t* out_i = part_idx + ((size_t)m * (size_t)n_parts + (size_t)p) * (size_t)n_top;

    if (slice_len <= n_top) {
        for (int i = tid; i < n_top; i += 256) {
            if (i < slice_len) {
                const int g = g_begin + i;
                out_s[i] = __ldg(row + g);
                out_i[i] = g;
            } else {
                out_s[i] = -INFINITY;
                out_i[i] = -1;
            }
        }
        return;
    }

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = g_begin + tid; g < g_end; g += 256) {
        atomicAdd(&s_hist[ops_f32_to_ord(__ldg(row + g)) >> 21], 1u);
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, (uint32_t)n_top, tid);
    const uint32_t b0 = s_meta[0];
    const uint32_t rem1 = s_meta[1];

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = g_begin + tid; g < g_end; g += 256) {
        const uint32_t ord = ops_f32_to_ord(__ldg(row + g));
        if ((ord >> 21) == b0) {
            atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem1, tid);
    const uint32_t b1 = s_meta[0];
    const uint32_t rem2 = s_meta[1];
    const uint32_t hi22 = (b0 << 11) | b1;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = g_begin + tid; g < g_end; g += 256) {
        const uint32_t ord = ops_f32_to_ord(__ldg(row + g));
        if ((ord >> 10) == hi22) {
            atomicAdd(&s_hist[1024u + (ord & 0x3FFu)], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem2, tid);
    const uint32_t b2 = s_meta[0] - 1024u;
    const uint32_t need_eq = s_meta[1];
    const uint32_t thresh = (hi22 << 10) | b2;
    const uint32_t gt_total = (uint32_t)n_top - need_eq;

    if (tid == 0) {
        s_meta[2] = 0u;
        s_meta[3] = 0u;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;

    for (int g0 = g_begin; g0 < g_end; g0 += 256) {
        const int g = g0 + tid;
        const float sc = (g < g_end) ? __ldg(row + g) : 0.0f;
        const uint32_t ord = (g < g_end) ? ops_f32_to_ord(sc) : 0u;
        const bool is_gt = (g < g_end) && (ord > thresh);
        const bool is_eq = (g < g_end) && (ord == thresh);
        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            s_gt[warp] = __popc(m_gt);
            s_eq[warp] = __popc(m_eq);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rg = s_meta[2];
            uint32_t re = s_meta[3];
            for (int w = 0; w < 8; ++w) {
                const uint32_t cg = s_gt[w];
                const uint32_t ce = s_eq[w];
                s_gt[w] = rg;
                s_eq[w] = re;
                rg += cg;
                re += ce;
            }
            s_meta[2] = rg;
            s_meta[3] = re;
        }
        __syncthreads();
        if (is_gt) {
            const uint32_t pos_gt = s_gt[warp] + (uint32_t)__popc(m_gt & lo_mask);
            if (pos_gt < gt_total) {
                out_s[pos_gt] = sc;
                out_i[pos_gt] = g;
            }
        }
        if (is_eq) {
            const uint32_t pos_eq = s_eq[warp] + (uint32_t)__popc(m_eq & lo_mask);
            if (pos_eq < need_eq) {
                out_s[gt_total + pos_eq] = sc;
                out_i[gt_total + pos_eq] = g;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_topk511_merge(
    const float* __restrict__ part_scores,
    const int32_t* __restrict__ part_idx,
    const int32_t* __restrict__ pos_arr,
    int32_t* __restrict__ top_g_out,
    int n_top,
    int index_topk,
    int kpool,
    int M,
    int n_parts
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    __shared__ uint32_t s_meta[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M || n_top <= 0 || n_parts <= 0) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (pos < index_topk || grp <= n_top) return;

    const int total = n_parts * n_top;
    const float* in_s = part_scores + (size_t)m * (size_t)total;
    const int32_t* in_i = part_idx + (size_t)m * (size_t)total;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (__ldg(in_i + i) >= 0) {
            atomicAdd(&s_hist[ops_f32_to_ord(__ldg(in_s + i)) >> 21], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, (uint32_t)n_top, tid);
    const uint32_t b0 = s_meta[0];
    const uint32_t rem1 = s_meta[1];

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (__ldg(in_i + i) >= 0) {
            const uint32_t ord = ops_f32_to_ord(__ldg(in_s + i));
            if ((ord >> 21) == b0) {
                atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
            }
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem1, tid);
    const uint32_t b1 = s_meta[0];
    const uint32_t rem2 = s_meta[1];
    const uint32_t hi22 = (b0 << 11) | b1;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (__ldg(in_i + i) >= 0) {
            const uint32_t ord = ops_f32_to_ord(__ldg(in_s + i));
            if ((ord >> 10) == hi22) {
                atomicAdd(&s_hist[1024u + (ord & 0x3FFu)], 1u);
            }
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem2, tid);
    const uint32_t b2 = s_meta[0] - 1024u;
    const uint32_t need_eq = s_meta[1];
    const uint32_t thresh = (hi22 << 10) | b2;
    const uint32_t gt_total = (uint32_t)n_top - need_eq;

    if (tid == 0) {
        s_meta[2] = 0u;
        s_meta[3] = 0u;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;
    int32_t* out_row = top_g_out + (size_t)m * (size_t)n_top;

    for (int i0 = 0; i0 < total; i0 += 256) {
        const int i = i0 + tid;
        const int g = (i < total) ? __ldg(in_i + i) : -1;
        const bool valid = (g >= 0);
        const uint32_t ord = valid ? ops_f32_to_ord(__ldg(in_s + i)) : 0u;
        const bool is_gt = valid && (ord > thresh);
        const bool is_eq = valid && (ord == thresh);
        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            s_gt[warp] = __popc(m_gt);
            s_eq[warp] = __popc(m_eq);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rg = s_meta[2];
            uint32_t re = s_meta[3];
            for (int w = 0; w < 8; ++w) {
                const uint32_t cg = s_gt[w];
                const uint32_t ce = s_eq[w];
                s_gt[w] = rg;
                s_eq[w] = re;
                rg += cg;
                re += ce;
            }
            s_meta[2] = rg;
            s_meta[3] = re;
        }
        __syncthreads();
        if (is_gt) {
            const uint32_t pos_gt = s_gt[warp] + (uint32_t)__popc(m_gt & lo_mask);
            if (pos_gt < gt_total) out_row[pos_gt] = g;
        }
        if (is_eq) {
            const uint32_t pos_eq = s_eq[warp] + (uint32_t)__popc(m_eq & lo_mask);
            if (pos_eq < need_eq) out_row[gt_total + pos_eq] = g;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_build_union_mask_v2(
    const int32_t* __restrict__ top_g,
    uint32_t* __restrict__ g_bits_ws,
    int32_t* __restrict__ u_groups,
    uint32_t* __restrict__ u_masks,
    int32_t* __restrict__ u_counts,
    int p0,
    int sub_m,
    int max_g,
    int u_stride,
    int n_top,
    int kpool,
    int blk_offset,
    int n_blks_pass
) {
    __shared__ uint32_t s_cnt[8];
    __shared__ uint32_t s_tot;

    const int b_loc = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (b_loc >= n_blks_pass) return;
    const int b = blk_offset + b_loc;

    const int q0 = b * 32;
    const int bq = min(32, sub_m - q0);
    if (bq <= 0) {
        if (tid == 0) u_counts[b] = 0;
        return;
    }

    const int pos_max_blk = p0 + q0 + bq - 1;
    const int n_grp_blk = min(max_g, (pos_max_blk / kpool) + 1);
    uint32_t* bits = g_bits_ws + (size_t)b_loc * (size_t)max_g;
    int32_t* ug_b = u_groups + (size_t)b * (size_t)u_stride;
    uint32_t* um_b = u_masks + (size_t)b * (size_t)u_stride;

    for (int g = tid; g < n_grp_blk; g += 256) bits[g] = 0u;
    __syncthreads();

    const int stride = n_top + 1;
    const int total_pairs = bq * stride;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        const int q = idx / stride;
        const int k = idx - q * stride;
        const int pos_q = p0 + q0 + q;
        const int grp_q = pos_q / kpool;
        if (grp_q <= n_top) {
            if (k <= grp_q && k < n_grp_blk) {
                atomicOr(&bits[k], 1u << q);
            }
        } else {
            const int g = (k < n_top) ? __ldg(top_g + (size_t)(q0 + q) * (size_t)n_top + k) : grp_q;
            if (g >= 0 && g < n_grp_blk) {
                atomicOr(&bits[g], 1u << q);
            }
        }
    }
    __syncthreads();

    if (tid == 0) s_tot = 0u;
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;
    for (int g0 = 0; g0 < n_grp_blk; g0 += 256) {
        const int g = g0 + tid;
        const uint32_t mask = (g < n_grp_blk) ? bits[g] : 0u;
        const bool nz = (mask != 0u);
        const uint32_t m_nz = __ballot_sync(0xFFFFFFFFu, nz);
        if (lane == 0) s_cnt[warp] = __popc(m_nz);
        __syncthreads();
        if (tid == 0) {
            uint32_t r = s_tot;
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = s_cnt[w];
                s_cnt[w] = r;
                r += c;
            }
            s_tot = r;
        }
        __syncthreads();
        if (nz) {
            const uint32_t out_u = s_cnt[warp] + (uint32_t)__popc(m_nz & lo_mask);
            if (out_u < (uint32_t)u_stride) {
                ug_b[out_u] = g;
                um_b[out_u] = mask;
            }
        }
        __syncthreads();
    }
    if (tid == 0) u_counts[b] = (int32_t)min(s_tot, (uint32_t)u_stride);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_paged_attn_sparse_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ top_g,
    const int32_t* __restrict__ top_g_pos_ptr,
    int block_size,
    const int32_t* __restrict__ anchor_pos_ptr,
    int n_top,
    int index_topk,
    int kpool,
    int kv_q8,
    int fp16_round,
    int NH,
    int B,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= B || h_base >= NH || split_id >= split_kv) return;

    const int anchor_pos = anchor_pos_ptr[0];
    const int pos = anchor_pos + m;
    const int idx_pos = (top_g != nullptr && top_g_pos_ptr != nullptr) ? top_g_pos_ptr[0] : -1;
    const int idx_grp = (idx_pos >= 0) ? (idx_pos / kpool) : 0;
    const int tail_start = idx_grp * kpool;
    const int n_target_tail = anchor_pos - tail_start;
    const bool use_sparse = (idx_pos >= index_topk)
        && (idx_pos < anchor_pos)
        && (idx_grp > n_top)
        && (n_target_tail > 0)
        && (n_target_tail <= 256);
    const int n_top_keys = n_top * kpool;
    const int n_draft = m + 1;
    const int n_total = use_sparse ? (n_top_keys + n_target_tail + n_draft) : (pos + 1);
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col));
            q_frag[u][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col));
            q_frag[u][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col_pe));
            q_frag[8][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col_pe));
            q_frag[8][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;
    const int target_end_idx = n_top_keys + n_target_tail;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int idx = k0 + warp;
            const uint8_t* row;
            if (use_sparse) {
                if (idx < target_end_idx) {
                    int kp;
                    if (idx < n_top_keys) {
                        const int gi = idx / kpool;
                        const int sub = idx - gi * kpool;
                        kp = __ldg(top_g + gi) * kpool + sub;
                    } else {
                        kp = tail_start + (idx - n_top_keys);
                    }
                    const int slot = bpow2
                        ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                        : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size));
                    row = target_cache + (size_t)slot * slot_bytes;
                } else {
                    row = draft_cache + (size_t)(idx - target_end_idx) * slot_bytes;
                }
            } else {
                if (idx < anchor_pos) {
                    const int slot = bpow2
                        ? ((__ldg(block_table + (idx >> bshift)) << bshift) + (idx & bmask))
                        : (__ldg(block_table + (idx / block_size)) * block_size + (idx % block_size));
                    row = target_cache + (size_t)slot * slot_bytes;
                } else {
                    row = draft_cache + (size_t)(idx - anchor_pos) * slot_bytes;
                }
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * NH + h0) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * NH + h1) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * NH + h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * NH + h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_batch_k1_attn_sparse_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ top_g,
    const int32_t* __restrict__ top_g_pos_arr,
    int max_blocks,
    int block_size,
    const int32_t* __restrict__ anchor_pos_arr,
    int n_top,
    int index_topk,
    int kpool,
    int kv_q8,
    int fp16_round,
    int NH,
    int B,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= B || h_base >= NH || split_id >= split_kv) return;

    const int req_i = m >> 1;
    const int anchor_pos = anchor_pos_arr[req_i];
    const int pos = anchor_pos + (m & 1);
    const int idx_pos = (top_g != nullptr && top_g_pos_arr != nullptr) ? top_g_pos_arr[req_i] : -1;
    const int idx_grp = (idx_pos >= 0) ? (idx_pos / kpool) : 0;
    const int tail_start = idx_grp * kpool;
    const int n_target_tail = anchor_pos - tail_start;
    const bool use_sparse = (idx_pos >= index_topk)
        && (idx_pos < anchor_pos)
        && (idx_grp > n_top)
        && (n_target_tail > 0)
        && (n_target_tail <= 256);
    const int n_top_keys = n_top * kpool;
    const int n_draft = (m & 1) + 1;
    const int n_total = use_sparse ? (n_top_keys + n_target_tail + n_draft) : (pos + 1);
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);
    const int32_t* bt_row = block_tables + (size_t)req_i * (size_t)max_blocks;
    const int32_t* top_row = (top_g != nullptr) ? (top_g + (size_t)req_i * (size_t)n_top) : nullptr;
    const int draft_base = req_i << 1;

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col));
            q_frag[u][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col));
            q_frag[u][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col_pe));
            q_frag[8][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col_pe));
            q_frag[8][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;
    const int target_end_idx = n_top_keys + n_target_tail;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int idx = k0 + warp;
            const uint8_t* row;
            if (use_sparse) {
                if (idx < target_end_idx) {
                    int kp;
                    if (idx < n_top_keys) {
                        const int gi = idx / kpool;
                        const int sub = idx - gi * kpool;
                        kp = __ldg(top_row + gi) * kpool + sub;
                    } else {
                        kp = tail_start + (idx - n_top_keys);
                    }
                    const int slot = bpow2
                        ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                        : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size));
                    row = target_cache + (size_t)slot * slot_bytes;
                } else {
                    row = draft_cache + (size_t)(draft_base + (idx - target_end_idx)) * slot_bytes;
                }
            } else {
                if (idx < anchor_pos) {
                    const int slot = bpow2
                        ? ((__ldg(bt_row + (idx >> bshift)) << bshift) + (idx & bmask))
                        : (__ldg(bt_row + (idx / block_size)) * block_size + (idx % block_size));
                    row = target_cache + (size_t)slot * slot_bytes;
                } else {
                    row = draft_cache + (size_t)(draft_base + (idx - anchor_pos)) * slot_bytes;
                }
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * NH + h0) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * NH + h1) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * NH + h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * NH + h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}
