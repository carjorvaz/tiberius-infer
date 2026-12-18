extern "C" {

__global__ void k_nc_gdp_conv1d_silu(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_out,
    const int32_t* __restrict__ slot_ids,
    int n_seqs,
    int tokens_per_seq,
    int q_dim,
    int k_dim,
    int v_dim
) {
    const int conv_ch = q_dim + k_dim + v_dim;
    const int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int seq_i = (int)blockIdx.y;
    if (ch >= conv_ch || seq_i >= n_seqs || tokens_per_seq <= 0) {
        return;
    }

    const int slot = (slot_ids != nullptr) ? slot_ids[seq_i] : seq_i;
    float* st = conv_state + (size_t)slot * 3u * (size_t)conv_ch;

    const float w0 = __ldg(conv_w + (size_t)ch * 4u + 0u);
    const float w1 = __ldg(conv_w + (size_t)ch * 4u + 1u);
    const float w2 = __ldg(conv_w + (size_t)ch * 4u + 2u);
    const float w3 = __ldg(conv_w + (size_t)ch * 4u + 3u);

    float s0 = st[(size_t)0 * (size_t)conv_ch + ch];
    float s1 = st[(size_t)1 * (size_t)conv_ch + ch];
    float s2 = st[(size_t)2 * (size_t)conv_ch + ch];

    const bool packed = (k_raw == nullptr && v_raw == nullptr);
    const int t_base = seq_i * tokens_per_seq;
    for (int step = 0; step < tokens_per_seq; ++step) {
        const int t = t_base + step;
        float x;
        if (packed) {
            x = __ldg(q_raw + (size_t)t * (size_t)conv_ch + ch);
        } else if (ch < q_dim) {
            x = __ldg(q_raw + (size_t)t * (size_t)q_dim + ch);
        } else if (ch < q_dim + k_dim) {
            x = __ldg(k_raw + (size_t)t * (size_t)k_dim + (ch - q_dim));
        } else {
            x = __ldg(v_raw + (size_t)t * (size_t)v_dim + (ch - q_dim - k_dim));
        }
        const float c = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
        qkv_out[(size_t)t * (size_t)conv_ch + ch] = nc_silu_f32(c);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    st[(size_t)0 * (size_t)conv_ch + ch] = s0;
    st[(size_t)1 * (size_t)conv_ch + ch] = s1;
    st[(size_t)2 * (size_t)conv_ch + ch] = s2;
}

__global__ void __launch_bounds__(256, 2) k_nc_gdp_step_fused(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ gate_raw,
    const float* __restrict__ ssm_norm,
    float* __restrict__ s_state,
    float* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int n_seqs,
    int tokens_per_seq,
    int H,
    float decay_min,
    float l2_eps,
    float rms_eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_u[64];
    __shared__ float s_warp[8];
    __shared__ float s_inv;

    const int h = (int)blockIdx.x;
    const int seq_i = (int)blockIdx.y;
    if (h >= H || seq_i >= n_seqs || tokens_per_seq <= 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j = tid >> 2;
    const int sub = tid & 3;
    const int slot = (slot_ids != nullptr) ? slot_ids[seq_i] : seq_i;
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int inner = H * 64;
    const int conv_ch = q_dim + k_dim + 3 * inner;

    float* S_h = s_state + ((size_t)slot * (size_t)H + (size_t)h) * 8192u;
    float4* S_row4 = reinterpret_cast<float4*>(S_h + (size_t)j * 128u);

    float4 s_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        s_reg[c] = S_row4[c * 4 + sub];
    }

    const float a_h = __ldg(ssm_a + h);
    const float dt_b = __ldg(dt_bias + h);
    const float* norm_h = ssm_norm + (size_t)h * 64u;
    const int t_base = seq_i * tokens_per_seq;

    for (int step = 0; step < tokens_per_seq; ++step) {
        const int t = t_base + step;
        const float* mix_t = qkv_mixed + (size_t)t * (size_t)conv_ch;

        if (wid < 4) {
            const float* src_vec = (wid == 0)
                ? (mix_t + (size_t)h * 128u)
                : (mix_t + (size_t)q_dim + (size_t)((wid - 1) * H + h) * 128u);
            const float4 v4 = __ldg(reinterpret_cast<const float4*>(src_vec) + lane);
            const float sq = fmaf(v4.x, v4.x, fmaf(v4.y, v4.y, fmaf(v4.z, v4.z, v4.w * v4.w)));
            const float tot = nc_warp_reduce_sum_all(sq);
            const float inv_l2 = rsqrtf(tot + l2_eps);
            float4* dst4 = (wid == 0)
                ? reinterpret_cast<float4*>(s_q)
                : reinterpret_cast<float4*>(s_k[wid - 1]);
            dst4[lane] = make_float4(v4.x * inv_l2, v4.y * inv_l2, v4.z * inv_l2, v4.w * inv_l2);
        } else {
            for (int vi = tid - 128; vi < 192; vi += 128) {
                const int p = vi >> 6;
                const int vj = vi & 63;
                s_v[p][vj] = __ldg(mix_t + (size_t)(q_dim + k_dim) + (size_t)(p * H + h) * 64u + vj);
            }
        }
        __syncthreads();

        const float a_in = __ldg(alpha_raw + (size_t)t * (size_t)H + h) + dt_b;
        float g_val = nc_softplus_f32(a_in) * a_h;
        if (decay_min < 0.0f) {
            g_val = fminf(0.0f, fmaxf(decay_min, g_val));
        }
        const float decay = expf(g_val);

        float beta[3];
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            beta[p] = nc_sigmoid_f32(__ldg(beta_raw + ((size_t)t * 3u + (size_t)p) * (size_t)H + h));
        }

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            s_reg[c].x *= decay;
            s_reg[c].y *= decay;
            s_reg[c].z *= decay;
            s_reg[c].w *= decay;
        }

        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float4* kp4 = reinterpret_cast<const float4*>(s_k[p]);
            float vh = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kv = kp4[c * 4 + sub];
                vh = fmaf(s_reg[c].x, kv.x, vh);
                vh = fmaf(s_reg[c].y, kv.y, vh);
                vh = fmaf(s_reg[c].z, kv.z, vh);
                vh = fmaf(s_reg[c].w, kv.w, vh);
            }
            vh += __shfl_xor_sync(0xffffffffu, vh, 1);
            vh += __shfl_xor_sync(0xffffffffu, vh, 2);
            const float delta = (s_v[p][j] - vh) * beta[p];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kv = kp4[c * 4 + sub];
                s_reg[c].x = fmaf(delta, kv.x, s_reg[c].x);
                s_reg[c].y = fmaf(delta, kv.y, s_reg[c].y);
                s_reg[c].z = fmaf(delta, kv.z, s_reg[c].z);
                s_reg[c].w = fmaf(delta, kv.w, s_reg[c].w);
            }
        }

        const float4* qp4 = reinterpret_cast<const float4*>(s_q);
        float ov = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 qv = qp4[c * 4 + sub];
            ov = fmaf(s_reg[c].x, qv.x, ov);
            ov = fmaf(s_reg[c].y, qv.y, ov);
            ov = fmaf(s_reg[c].z, qv.z, ov);
            ov = fmaf(s_reg[c].w, qv.w, ov);
        }
        ov += __shfl_xor_sync(0xffffffffu, ov, 1);
        ov += __shfl_xor_sync(0xffffffffu, ov, 2);
        ov *= 0.08838834764831845f;

        if (sub == 0) {
            const float gv = __ldg(gate_raw + (size_t)t * (size_t)inner + (size_t)h * 64u + j);
            s_u[j] = ov * nc_silu_f32(gv);
        }
        __syncthreads();

        if (wid < 2) {
            const float uv = s_u[tid];
            const float sq = nc_warp_reduce_sum(uv * uv);
            if (lane == 0) {
                s_warp[wid] = sq;
            }
        }
        __syncthreads();

        if (tid == 0) {
            const float tot = s_warp[0] + s_warp[1];
            s_inv = rsqrtf(tot * 0.015625f + rms_eps);
        }
        __syncthreads();

        if (tid < 64) {
            const float scaled = s_u[tid] * s_inv * __ldg(norm_h + tid);
            out[(size_t)t * (size_t)inner + (size_t)h * 64u + tid] = scaled;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        S_row4[c * 4 + sub] = s_reg[c];
    }
}

__global__ void __launch_bounds__(128, 2) k_nc_gdp_step_generic(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ gate_raw,
    const float* __restrict__ ssm_norm,
    float* __restrict__ s_state,
    float* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int n_seqs,
    int tokens_per_seq,
    int H,
    int dk,
    int dv,
    int r_steps,
    float decay_min,
    float l2_eps,
    float rms_eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[4][128];
    __shared__ float s_v[4][64];
    __shared__ float s_u[64];
    __shared__ float s_warp[4];
    __shared__ float s_bcast;

    const int h = (int)blockIdx.x;
    const int seq_i = (int)blockIdx.y;
    if (h >= H || seq_i >= n_seqs || tokens_per_seq <= 0 || dk <= 0 || dk > 128 || dv <= 0 || dv > 64 || r_steps <= 0 || r_steps > 4) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int slot = (slot_ids != nullptr) ? slot_ids[seq_i] : seq_i;
    const int q_dim = H * dk;
    const int k_dim = r_steps * H * dk;
    const int inner = H * dv;
    const int conv_ch = q_dim + k_dim + r_steps * inner;
    const float inv_sqrt_dk = rsqrtf((float)dk);
    const float inv_dv = 1.0f / (float)dv;

    float* S_h = s_state + ((size_t)slot * (size_t)H + (size_t)h) * (size_t)(dv * dk);
    const float a_h = __ldg(ssm_a + h);
    const float dt_b = __ldg(dt_bias + h);
    const float* norm_h = ssm_norm + (size_t)h * (size_t)dv;
    const int t_base = seq_i * tokens_per_seq;

    for (int step = 0; step < tokens_per_seq; ++step) {
        const int t = t_base + step;
        const float* mix_t = qkv_mixed + (size_t)t * (size_t)conv_ch;

        const float qv = (tid < dk) ? __ldg(mix_t + (size_t)h * (size_t)dk + tid) : 0.0f;
        const float qsq = nc_warp_reduce_sum(qv * qv);
        if (lane == 0) {
            s_warp[wid] = qsq;
        }
        __syncthreads();
        if (tid == 0) {
            s_bcast = rsqrtf(s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + l2_eps);
        }
        __syncthreads();
        if (tid < dk) {
            s_q[tid] = qv * s_bcast;
        }
        __syncthreads();

        for (int p = 0; p < r_steps; ++p) {
            const float kv = (tid < dk)
                ? __ldg(mix_t + (size_t)q_dim + (size_t)(p * H + h) * (size_t)dk + tid)
                : 0.0f;
            const float ksq = nc_warp_reduce_sum(kv * kv);
            if (lane == 0) {
                s_warp[wid] = ksq;
            }
            __syncthreads();
            if (tid == 0) {
                s_bcast = rsqrtf(s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + l2_eps);
            }
            __syncthreads();
            if (tid < dk) {
                s_k[p][tid] = kv * s_bcast;
            }
            if (tid < dv) {
                s_v[p][tid] = __ldg(mix_t + (size_t)(q_dim + k_dim) + (size_t)(p * H + h) * (size_t)dv + tid);
            }
            __syncthreads();
        }

        const float a_in = __ldg(alpha_raw + (size_t)t * (size_t)H + h) + dt_b;
        float g_val = nc_softplus_f32(a_in) * a_h;
        if (decay_min < 0.0f) {
            g_val = fminf(0.0f, fmaxf(decay_min, g_val));
        }
        const float decay = expf(g_val);

        if (tid < dv) {
            float* s_row = S_h + (size_t)tid * (size_t)dk;
            for (int i = 0; i < dk; ++i) {
                s_row[i] *= decay;
            }
            for (int p = 0; p < r_steps; ++p) {
                const float bp = nc_sigmoid_f32(
                    __ldg(beta_raw + ((size_t)t * (size_t)r_steps + (size_t)p) * (size_t)H + h)
                );
                float vh = 0.0f;
                for (int i = 0; i < dk; ++i) {
                    vh = fmaf(s_row[i], s_k[p][i], vh);
                }
                const float delta = (s_v[p][tid] - vh) * bp;
                for (int i = 0; i < dk; ++i) {
                    s_row[i] = fmaf(delta, s_k[p][i], s_row[i]);
                }
            }
            float ov = 0.0f;
            for (int i = 0; i < dk; ++i) {
                ov = fmaf(s_row[i], s_q[i], ov);
            }
            ov *= inv_sqrt_dk;
            const float gv = __ldg(gate_raw + (size_t)t * (size_t)inner + (size_t)h * (size_t)dv + tid);
            s_u[tid] = ov * nc_silu_f32(gv);
        }
        __syncthreads();

        const float uv = (tid < dv) ? s_u[tid] : 0.0f;
        const float usq = nc_warp_reduce_sum(uv * uv);
        if (lane == 0) {
            s_warp[wid] = usq;
        }
        __syncthreads();
        if (tid == 0) {
            s_bcast = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * inv_dv + rms_eps);
        }
        __syncthreads();

        if (tid < dv) {
            out[(size_t)t * (size_t)inner + (size_t)h * (size_t)dv + tid] =
                s_u[tid] * s_bcast * __ldg(norm_h + tid);
        }
        __syncthreads();
    }
}

__global__ void k_nc_copy_f32_bulk(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint64_t n_elems
) {
    const uint64_t idx = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) * 4u;
    if (idx + 3u < n_elems && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        *reinterpret_cast<float4*>(dst + idx) = *reinterpret_cast<const float4*>(src + idx);
    } else {
        for (uint64_t i = idx; i < n_elems && i < idx + 4u; ++i) {
            dst[i] = src[i];
        }
    }
}

__global__ void k_nc_gdp_checkpoint_layers(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    int n_layers,
    uint64_t elems_per_layer
) {
    const int il = (int)blockIdx.y;
    if (il >= n_layers) {
        return;
    }
    const float* src = reinterpret_cast<const float*>(src_ptrs[il]);
    float* dst = reinterpret_cast<float*>(dst_ptrs[il]);
    const uint64_t idx = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) * 4u;
    if (idx + 3u < elems_per_layer && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        *reinterpret_cast<float4*>(dst + idx) = *reinterpret_cast<const float4*>(src + idx);
    } else {
        for (uint64_t i = idx; i < elems_per_layer && i < idx + 4u; ++i) {
            dst[i] = src[i];
        }
    }
}

__global__ void k_nc_gdp_conv1d_silu_ragged(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ conv_w,
    const uint64_t* __restrict__ conv_state_ptrs,
    float* __restrict__ qkv_out,
    const int32_t* __restrict__ tok_offsets,
    const int32_t* __restrict__ tok_counts,
    const uint64_t* __restrict__ snap_conv_ptrs,
    int n_seqs,
    int n_snaps,
    int q_dim,
    int k_dim,
    int v_dim
) {
    const int conv_ch = q_dim + k_dim + v_dim;
    const int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int seq_i = (int)blockIdx.y;
    if (ch >= conv_ch || seq_i >= n_seqs) {
        return;
    }
    const int t_cnt = tok_counts[seq_i];
    if (t_cnt <= 0) {
        return;
    }
    const int t_base = tok_offsets[seq_i];
    float* st = reinterpret_cast<float*>(conv_state_ptrs[seq_i]);

    const float w0 = __ldg(conv_w + (size_t)ch * 4u + 0u);
    const float w1 = __ldg(conv_w + (size_t)ch * 4u + 1u);
    const float w2 = __ldg(conv_w + (size_t)ch * 4u + 2u);
    const float w3 = __ldg(conv_w + (size_t)ch * 4u + 3u);

    float s0 = st[(size_t)0 * (size_t)conv_ch + ch];
    float s1 = st[(size_t)1 * (size_t)conv_ch + ch];
    float s2 = st[(size_t)2 * (size_t)conv_ch + ch];

    const bool packed = (k_raw == nullptr && v_raw == nullptr);
    for (int step = 0; step < t_cnt; ++step) {
        const int t = t_base + step;
        float x;
        if (packed) {
            x = __ldg(q_raw + (size_t)t * (size_t)conv_ch + ch);
        } else if (ch < q_dim) {
            x = __ldg(q_raw + (size_t)t * (size_t)q_dim + ch);
        } else if (ch < q_dim + k_dim) {
            x = __ldg(k_raw + (size_t)t * (size_t)k_dim + (ch - q_dim));
        } else {
            x = __ldg(v_raw + (size_t)t * (size_t)v_dim + (ch - q_dim - k_dim));
        }
        const float c = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
        qkv_out[(size_t)t * (size_t)conv_ch + ch] = nc_silu_f32(c);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (snap_conv_ptrs != nullptr && step < n_snaps) {
            const uint64_t sp = snap_conv_ptrs[(size_t)seq_i * (size_t)n_snaps + step];
            if (sp != 0u) {
                float* sn = reinterpret_cast<float*>(sp);
                sn[(size_t)0 * (size_t)conv_ch + ch] = s0;
                sn[(size_t)1 * (size_t)conv_ch + ch] = s1;
                sn[(size_t)2 * (size_t)conv_ch + ch] = s2;
            }
        }
    }

    st[(size_t)0 * (size_t)conv_ch + ch] = s0;
    st[(size_t)1 * (size_t)conv_ch + ch] = s1;
    st[(size_t)2 * (size_t)conv_ch + ch] = s2;
}

__global__ void __launch_bounds__(256, 2) k_nc_gdp_step_fused_ragged(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ gate_raw,
    const float* __restrict__ ssm_norm,
    const uint64_t* __restrict__ s_state_ptrs,
    float* __restrict__ out,
    const int32_t* __restrict__ tok_offsets,
    const int32_t* __restrict__ tok_counts,
    const uint64_t* __restrict__ snap_s_ptrs,
    int n_seqs,
    int n_snaps,
    int H,
    float decay_min,
    float l2_eps,
    float rms_eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_u[64];
    __shared__ float s_warp[8];
    __shared__ float s_inv;

    const int h = (int)blockIdx.x;
    const int seq_i = (int)blockIdx.y;
    if (h >= H || seq_i >= n_seqs) {
        return;
    }
    const int t_cnt = tok_counts[seq_i];
    if (t_cnt <= 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j = tid >> 2;
    const int sub = tid & 3;
    const int t_base = tok_offsets[seq_i];
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int inner = H * 64;
    const int conv_ch = q_dim + k_dim + 3 * inner;

    float* S_h = reinterpret_cast<float*>(s_state_ptrs[seq_i]) + (size_t)h * 8192u;
    float4* S_row4 = reinterpret_cast<float4*>(S_h + (size_t)j * 128u);

    float4 s_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        s_reg[c] = S_row4[c * 4 + sub];
    }

    const float a_h = __ldg(ssm_a + h);
    const float dt_b = __ldg(dt_bias + h);
    const float* norm_h = ssm_norm + (size_t)h * 64u;

    for (int step = 0; step < t_cnt; ++step) {
        const int t = t_base + step;
        const float* mix_t = qkv_mixed + (size_t)t * (size_t)conv_ch;

        if (wid < 4) {
            const float* src_vec = (wid == 0)
                ? (mix_t + (size_t)h * 128u)
                : (mix_t + (size_t)q_dim + (size_t)((wid - 1) * H + h) * 128u);
            const float4 v4 = __ldg(reinterpret_cast<const float4*>(src_vec) + lane);
            const float sq = fmaf(v4.x, v4.x, fmaf(v4.y, v4.y, fmaf(v4.z, v4.z, v4.w * v4.w)));
            const float tot = nc_warp_reduce_sum_all(sq);
            const float inv_l2 = rsqrtf(tot + l2_eps);
            float4* dst4 = (wid == 0)
                ? reinterpret_cast<float4*>(s_q)
                : reinterpret_cast<float4*>(s_k[wid - 1]);
            dst4[lane] = make_float4(v4.x * inv_l2, v4.y * inv_l2, v4.z * inv_l2, v4.w * inv_l2);
        } else {
            for (int vi = tid - 128; vi < 192; vi += 128) {
                const int p = vi >> 6;
                const int vj = vi & 63;
                s_v[p][vj] = __ldg(mix_t + (size_t)(q_dim + k_dim) + (size_t)(p * H + h) * 64u + vj);
            }
        }
        __syncthreads();

        const float a_in = __ldg(alpha_raw + (size_t)t * (size_t)H + h) + dt_b;
        float g_val = nc_softplus_f32(a_in) * a_h;
        if (decay_min < 0.0f) {
            g_val = fminf(0.0f, fmaxf(decay_min, g_val));
        }
        const float decay = expf(g_val);

        float beta[3];
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            beta[p] = nc_sigmoid_f32(__ldg(beta_raw + ((size_t)t * 3u + (size_t)p) * (size_t)H + h));
        }

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            s_reg[c].x *= decay;
            s_reg[c].y *= decay;
            s_reg[c].z *= decay;
            s_reg[c].w *= decay;
        }

        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float4* kp4 = reinterpret_cast<const float4*>(s_k[p]);
            float vh = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kv = kp4[c * 4 + sub];
                vh = fmaf(s_reg[c].x, kv.x, vh);
                vh = fmaf(s_reg[c].y, kv.y, vh);
                vh = fmaf(s_reg[c].z, kv.z, vh);
                vh = fmaf(s_reg[c].w, kv.w, vh);
            }
            vh += __shfl_xor_sync(0xffffffffu, vh, 1);
            vh += __shfl_xor_sync(0xffffffffu, vh, 2);
            const float delta = (s_v[p][j] - vh) * beta[p];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kv = kp4[c * 4 + sub];
                s_reg[c].x = fmaf(delta, kv.x, s_reg[c].x);
                s_reg[c].y = fmaf(delta, kv.y, s_reg[c].y);
                s_reg[c].z = fmaf(delta, kv.z, s_reg[c].z);
                s_reg[c].w = fmaf(delta, kv.w, s_reg[c].w);
            }
        }

        if (snap_s_ptrs != nullptr && step < n_snaps) {
            const uint64_t sp = snap_s_ptrs[(size_t)seq_i * (size_t)n_snaps + step];
            if (sp != 0u) {
                float4* snap_row4 = reinterpret_cast<float4*>(
                    reinterpret_cast<float*>(sp) + (size_t)h * 8192u + (size_t)j * 128u
                );
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    snap_row4[c * 4 + sub] = s_reg[c];
                }
            }
        }

        const float4* qp4 = reinterpret_cast<const float4*>(s_q);
        float ov = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 qv = qp4[c * 4 + sub];
            ov = fmaf(s_reg[c].x, qv.x, ov);
            ov = fmaf(s_reg[c].y, qv.y, ov);
            ov = fmaf(s_reg[c].z, qv.z, ov);
            ov = fmaf(s_reg[c].w, qv.w, ov);
        }
        ov += __shfl_xor_sync(0xffffffffu, ov, 1);
        ov += __shfl_xor_sync(0xffffffffu, ov, 2);
        ov *= 0.08838834764831845f;

        if (sub == 0) {
            const float gv = __ldg(gate_raw + (size_t)t * (size_t)inner + (size_t)h * 64u + j);
            s_u[j] = ov * nc_silu_f32(gv);
        }
        __syncthreads();

        if (wid < 2) {
            const float uv = s_u[tid];
            const float sq = nc_warp_reduce_sum(uv * uv);
            if (lane == 0) {
                s_warp[wid] = sq;
            }
        }
        __syncthreads();

        if (tid == 0) {
            const float tot = s_warp[0] + s_warp[1];
            s_inv = rsqrtf(tot * 0.015625f + rms_eps);
        }
        __syncthreads();

        if (tid < 64) {
            const float scaled = s_u[tid] * s_inv * __ldg(norm_h + tid);
            out[(size_t)t * (size_t)inner + (size_t)h * 64u + tid] = scaled;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        S_row4[c * 4 + sub] = s_reg[c];
    }
}

__global__ void __launch_bounds__(128, 2) k_nc_gdp_step_generic_ragged(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ gate_raw,
    const float* __restrict__ ssm_norm,
    const uint64_t* __restrict__ s_state_ptrs,
    float* __restrict__ out,
    const int32_t* __restrict__ tok_offsets,
    const int32_t* __restrict__ tok_counts,
    const uint64_t* __restrict__ snap_s_ptrs,
    int n_seqs,
    int n_snaps,
    int H,
    int dk,
    int dv,
    int r_steps,
    float decay_min,
    float l2_eps,
    float rms_eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[4][128];
    __shared__ float s_v[4][64];
    __shared__ float s_u[64];
    __shared__ float s_warp[4];
    __shared__ float s_bcast;

    const int h = (int)blockIdx.x;
    const int seq_i = (int)blockIdx.y;
    if (h >= H || seq_i >= n_seqs || dk <= 0 || dk > 128 || dv <= 0 || dv > 64 || r_steps <= 0 || r_steps > 4) {
        return;
    }
    const int t_cnt = tok_counts[seq_i];
    if (t_cnt <= 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int t_base = tok_offsets[seq_i];
    const int q_dim = H * dk;
    const int k_dim = r_steps * H * dk;
    const int inner = H * dv;
    const int conv_ch = q_dim + k_dim + r_steps * inner;
    const float inv_sqrt_dk = rsqrtf((float)dk);
    const float inv_dv = 1.0f / (float)dv;

    float* S_h = reinterpret_cast<float*>(s_state_ptrs[seq_i]) + (size_t)h * (size_t)(dv * dk);
    const float a_h = __ldg(ssm_a + h);
    const float dt_b = __ldg(dt_bias + h);
    const float* norm_h = ssm_norm + (size_t)h * (size_t)dv;

    for (int step = 0; step < t_cnt; ++step) {
        const int t = t_base + step;
        const float* mix_t = qkv_mixed + (size_t)t * (size_t)conv_ch;

        const float qv = (tid < dk) ? __ldg(mix_t + (size_t)h * (size_t)dk + tid) : 0.0f;
        const float qsq = nc_warp_reduce_sum(qv * qv);
        if (lane == 0) {
            s_warp[wid] = qsq;
        }
        __syncthreads();
        if (tid == 0) {
            s_bcast = rsqrtf(s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + l2_eps);
        }
        __syncthreads();
        if (tid < dk) {
            s_q[tid] = qv * s_bcast;
        }
        __syncthreads();

        for (int p = 0; p < r_steps; ++p) {
            const float kv = (tid < dk)
                ? __ldg(mix_t + (size_t)q_dim + (size_t)(p * H + h) * (size_t)dk + tid)
                : 0.0f;
            const float ksq = nc_warp_reduce_sum(kv * kv);
            if (lane == 0) {
                s_warp[wid] = ksq;
            }
            __syncthreads();
            if (tid == 0) {
                s_bcast = rsqrtf(s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + l2_eps);
            }
            __syncthreads();
            if (tid < dk) {
                s_k[p][tid] = kv * s_bcast;
            }
            if (tid < dv) {
                s_v[p][tid] = __ldg(mix_t + (size_t)(q_dim + k_dim) + (size_t)(p * H + h) * (size_t)dv + tid);
            }
            __syncthreads();
        }

        const float a_in = __ldg(alpha_raw + (size_t)t * (size_t)H + h) + dt_b;
        float g_val = nc_softplus_f32(a_in) * a_h;
        if (decay_min < 0.0f) {
            g_val = fminf(0.0f, fmaxf(decay_min, g_val));
        }
        const float decay = expf(g_val);

        if (tid < dv) {
            float* s_row = S_h + (size_t)tid * (size_t)dk;
            for (int i = 0; i < dk; ++i) {
                s_row[i] *= decay;
            }
            for (int p = 0; p < r_steps; ++p) {
                const float bp = nc_sigmoid_f32(
                    __ldg(beta_raw + ((size_t)t * (size_t)r_steps + (size_t)p) * (size_t)H + h)
                );
                float vh = 0.0f;
                for (int i = 0; i < dk; ++i) {
                    vh = fmaf(s_row[i], s_k[p][i], vh);
                }
                const float delta = (s_v[p][tid] - vh) * bp;
                for (int i = 0; i < dk; ++i) {
                    s_row[i] = fmaf(delta, s_k[p][i], s_row[i]);
                }
            }
            if (snap_s_ptrs != nullptr && step < n_snaps) {
                const uint64_t sp = snap_s_ptrs[(size_t)seq_i * (size_t)n_snaps + step];
                if (sp != 0u) {
                    float* sn_row = reinterpret_cast<float*>(sp)
                        + (size_t)h * (size_t)(dv * dk) + (size_t)tid * (size_t)dk;
                    for (int i = 0; i < dk; ++i) {
                        sn_row[i] = s_row[i];
                    }
                }
            }
            float ov = 0.0f;
            for (int i = 0; i < dk; ++i) {
                ov = fmaf(s_row[i], s_q[i], ov);
            }
            ov *= inv_sqrt_dk;
            const float gv = __ldg(gate_raw + (size_t)t * (size_t)inner + (size_t)h * (size_t)dv + tid);
            s_u[tid] = ov * nc_silu_f32(gv);
        }
        __syncthreads();

        const float uv = (tid < dv) ? s_u[tid] : 0.0f;
        const float usq = nc_warp_reduce_sum(uv * uv);
        if (lane == 0) {
            s_warp[wid] = usq;
        }
        __syncthreads();
        if (tid == 0) {
            s_bcast = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * inv_dv + rms_eps);
        }
        __syncthreads();

        if (tid < dv) {
            out[(size_t)t * (size_t)inner + (size_t)h * (size_t)dv + tid] =
                s_u[tid] * s_bcast * __ldg(norm_h + tid);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gdp_conv_step_fused_ragged(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ conv_w,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ gate_raw,
    const float* __restrict__ ssm_norm,
    const uint64_t* __restrict__ conv_state_ptrs,
    const uint64_t* __restrict__ s_state_ptrs,
    float* __restrict__ out,
    const int32_t* __restrict__ tok_offsets,
    const int32_t* __restrict__ tok_counts,
    const uint64_t* __restrict__ snap_conv_ptrs,
    const uint64_t* __restrict__ snap_s_ptrs,
    int n_seqs,
    int n_snaps,
    int H,
    float decay_min,
    float l2_eps,
    float rms_eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_u[64];
    __shared__ float s_warp[8];
    __shared__ float s_inv;

    const int h = (int)blockIdx.x;
    const int seq_i = (int)blockIdx.y;
    if (h >= H || seq_i >= n_seqs) {
        return;
    }
    const int t_cnt = tok_counts[seq_i];
    if (t_cnt <= 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j = tid >> 2;
    const int sub = tid & 3;
    const int t_base = tok_offsets[seq_i];
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int inner = H * 64;
    const int v_dim = 3 * inner;
    const int conv_ch = q_dim + k_dim + v_dim;
    const bool packed = (k_raw == nullptr && v_raw == nullptr);

    float* conv_st = reinterpret_cast<float*>(conv_state_ptrs[seq_i]);
    const float4* conv_w4 = reinterpret_cast<const float4*>(conv_w);

    float4 cs0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 cs1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 cs2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    size_t qk_ch_base = 0u;
    if (wid < 4) {
        qk_ch_base = (wid == 0)
            ? ((size_t)h * 128u + (size_t)lane * 4u)
            : ((size_t)q_dim + (size_t)((wid - 1) * H + h) * 128u + (size_t)lane * 4u);
        cs0 = *reinterpret_cast<const float4*>(conv_st + (size_t)0 * (size_t)conv_ch + qk_ch_base);
        cs1 = *reinterpret_cast<const float4*>(conv_st + (size_t)1 * (size_t)conv_ch + qk_ch_base);
        cs2 = *reinterpret_cast<const float4*>(conv_st + (size_t)2 * (size_t)conv_ch + qk_ch_base);
    }

    float vs0_a = 0.0f, vs1_a = 0.0f, vs2_a = 0.0f;
    float vs0_b = 0.0f, vs1_b = 0.0f, vs2_b = 0.0f;
    const int lt = tid - 128;
    const int p0_v = (lt >= 0) ? (lt >> 6) : 0;
    const int vj0_v = (lt >= 0) ? (lt & 63) : 0;
    const size_t v_off_a = (size_t)(p0_v * H + h) * 64u + (size_t)vj0_v;
    const size_t v_ch_a = (size_t)(q_dim + k_dim) + v_off_a;
    const size_t v_off_b = (size_t)(2 * H + h) * 64u + (size_t)((lt >= 0 && lt < 64) ? lt : 0);
    const size_t v_ch_b = (size_t)(q_dim + k_dim) + v_off_b;
    if (wid >= 4) {
        vs0_a = conv_st[(size_t)0 * (size_t)conv_ch + v_ch_a];
        vs1_a = conv_st[(size_t)1 * (size_t)conv_ch + v_ch_a];
        vs2_a = conv_st[(size_t)2 * (size_t)conv_ch + v_ch_a];
        if (lt < 64) {
            vs0_b = conv_st[(size_t)0 * (size_t)conv_ch + v_ch_b];
            vs1_b = conv_st[(size_t)1 * (size_t)conv_ch + v_ch_b];
            vs2_b = conv_st[(size_t)2 * (size_t)conv_ch + v_ch_b];
        }
    }

    float* S_h = reinterpret_cast<float*>(s_state_ptrs[seq_i]) + (size_t)h * 8192u;
    float4* S_row4 = reinterpret_cast<float4*>(S_h + (size_t)j * 128u);

    float4 s_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        s_reg[c] = S_row4[c * 4 + sub];
    }

    const float a_h = __ldg(ssm_a + h);
    const float dt_b = __ldg(dt_bias + h);
    const float* norm_h = ssm_norm + (size_t)h * 64u;

    for (int step = 0; step < t_cnt; ++step) {
        const int t = t_base + step;
        uint64_t snap_conv_p = 0u;
        if (snap_conv_ptrs != nullptr && step < n_snaps) {
            snap_conv_p = snap_conv_ptrs[(size_t)seq_i * (size_t)n_snaps + step];
        }

        if (wid < 4) {
            const float* src_ptr;
            if (packed) {
                src_ptr = q_raw + (size_t)t * (size_t)conv_ch + qk_ch_base;
            } else if (wid == 0) {
                src_ptr = q_raw + (size_t)t * (size_t)q_dim + (size_t)h * 128u + (size_t)lane * 4u;
            } else {
                src_ptr = k_raw + (size_t)t * (size_t)k_dim
                    + (size_t)((wid - 1) * H + h) * 128u + (size_t)lane * 4u;
            }
            const float4 x4 = __ldg(reinterpret_cast<const float4*>(src_ptr));
            const float4 w0 = __ldg(conv_w4 + qk_ch_base + 0u);
            const float4 w1 = __ldg(conv_w4 + qk_ch_base + 1u);
            const float4 w2 = __ldg(conv_w4 + qk_ch_base + 2u);
            const float4 w3 = __ldg(conv_w4 + qk_ch_base + 3u);
            const float v0 = nc_silu_f32(fmaf(w0.x, cs0.x, fmaf(w0.y, cs1.x, fmaf(w0.z, cs2.x, w0.w * x4.x))));
            const float v1 = nc_silu_f32(fmaf(w1.x, cs0.y, fmaf(w1.y, cs1.y, fmaf(w1.z, cs2.y, w1.w * x4.y))));
            const float v2 = nc_silu_f32(fmaf(w2.x, cs0.z, fmaf(w2.y, cs1.z, fmaf(w2.z, cs2.z, w2.w * x4.z))));
            const float v3 = nc_silu_f32(fmaf(w3.x, cs0.w, fmaf(w3.y, cs1.w, fmaf(w3.z, cs2.w, w3.w * x4.w))));
            cs0 = cs1;
            cs1 = cs2;
            cs2 = x4;
            if (snap_conv_p != 0u) {
                float* sn = reinterpret_cast<float*>(snap_conv_p);
                *reinterpret_cast<float4*>(sn + (size_t)0 * (size_t)conv_ch + qk_ch_base) = cs0;
                *reinterpret_cast<float4*>(sn + (size_t)1 * (size_t)conv_ch + qk_ch_base) = cs1;
                *reinterpret_cast<float4*>(sn + (size_t)2 * (size_t)conv_ch + qk_ch_base) = cs2;
            }
            const float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
            const float tot = nc_warp_reduce_sum_all(sq);
            const float inv_l2 = rsqrtf(tot + l2_eps);
            float4* dst4 = (wid == 0)
                ? reinterpret_cast<float4*>(s_q)
                : reinterpret_cast<float4*>(s_k[wid - 1]);
            dst4[lane] = make_float4(v0 * inv_l2, v1 * inv_l2, v2 * inv_l2, v3 * inv_l2);
        } else {
            const float xa = packed
                ? __ldg(q_raw + (size_t)t * (size_t)conv_ch + v_ch_a)
                : __ldg(v_raw + (size_t)t * (size_t)v_dim + v_off_a);
            const float4 wa = __ldg(conv_w4 + v_ch_a);
            s_v[p0_v][vj0_v] = nc_silu_f32(fmaf(wa.x, vs0_a, fmaf(wa.y, vs1_a, fmaf(wa.z, vs2_a, wa.w * xa))));
            vs0_a = vs1_a;
            vs1_a = vs2_a;
            vs2_a = xa;
            if (snap_conv_p != 0u) {
                float* sn = reinterpret_cast<float*>(snap_conv_p);
                sn[(size_t)0 * (size_t)conv_ch + v_ch_a] = vs0_a;
                sn[(size_t)1 * (size_t)conv_ch + v_ch_a] = vs1_a;
                sn[(size_t)2 * (size_t)conv_ch + v_ch_a] = vs2_a;
            }
            if (lt < 64) {
                const float xb = packed
                    ? __ldg(q_raw + (size_t)t * (size_t)conv_ch + v_ch_b)
                    : __ldg(v_raw + (size_t)t * (size_t)v_dim + v_off_b);
                const float4 wb = __ldg(conv_w4 + v_ch_b);
                s_v[2][lt] = nc_silu_f32(fmaf(wb.x, vs0_b, fmaf(wb.y, vs1_b, fmaf(wb.z, vs2_b, wb.w * xb))));
                vs0_b = vs1_b;
                vs1_b = vs2_b;
                vs2_b = xb;
                if (snap_conv_p != 0u) {
                    float* sn = reinterpret_cast<float*>(snap_conv_p);
                    sn[(size_t)0 * (size_t)conv_ch + v_ch_b] = vs0_b;
                    sn[(size_t)1 * (size_t)conv_ch + v_ch_b] = vs1_b;
                    sn[(size_t)2 * (size_t)conv_ch + v_ch_b] = vs2_b;
                }
            }
        }
        __syncthreads();

        const float a_in = __ldg(alpha_raw + (size_t)t * (size_t)H + h) + dt_b;
        float g_val = nc_softplus_f32(a_in) * a_h;
        if (decay_min < 0.0f) {
            g_val = fminf(0.0f, fmaxf(decay_min, g_val));
        }
        const float decay = expf(g_val);

        float beta[3];
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            beta[p] = nc_sigmoid_f32(__ldg(beta_raw + ((size_t)t * 3u + (size_t)p) * (size_t)H + h));
        }

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            s_reg[c].x *= decay;
            s_reg[c].y *= decay;
            s_reg[c].z *= decay;
            s_reg[c].w *= decay;
        }

        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float4* kp4 = reinterpret_cast<const float4*>(s_k[p]);
            float vh = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kv = kp4[c * 4 + sub];
                vh = fmaf(s_reg[c].x, kv.x, vh);
                vh = fmaf(s_reg[c].y, kv.y, vh);
                vh = fmaf(s_reg[c].z, kv.z, vh);
                vh = fmaf(s_reg[c].w, kv.w, vh);
            }
            vh += __shfl_xor_sync(0xffffffffu, vh, 1);
            vh += __shfl_xor_sync(0xffffffffu, vh, 2);
            const float delta = (s_v[p][j] - vh) * beta[p];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kv = kp4[c * 4 + sub];
                s_reg[c].x = fmaf(delta, kv.x, s_reg[c].x);
                s_reg[c].y = fmaf(delta, kv.y, s_reg[c].y);
                s_reg[c].z = fmaf(delta, kv.z, s_reg[c].z);
                s_reg[c].w = fmaf(delta, kv.w, s_reg[c].w);
            }
        }

        if (snap_s_ptrs != nullptr && step < n_snaps) {
            const uint64_t sp = snap_s_ptrs[(size_t)seq_i * (size_t)n_snaps + step];
            if (sp != 0u) {
                float4* snap_row4 = reinterpret_cast<float4*>(
                    reinterpret_cast<float*>(sp) + (size_t)h * 8192u + (size_t)j * 128u
                );
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    snap_row4[c * 4 + sub] = s_reg[c];
                }
            }
        }

        const float4* qp4 = reinterpret_cast<const float4*>(s_q);
        float ov = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 qv = qp4[c * 4 + sub];
            ov = fmaf(s_reg[c].x, qv.x, ov);
            ov = fmaf(s_reg[c].y, qv.y, ov);
            ov = fmaf(s_reg[c].z, qv.z, ov);
            ov = fmaf(s_reg[c].w, qv.w, ov);
        }
        ov += __shfl_xor_sync(0xffffffffu, ov, 1);
        ov += __shfl_xor_sync(0xffffffffu, ov, 2);
        ov *= 0.08838834764831845f;

        if (sub == 0) {
            const float gv = __ldg(gate_raw + (size_t)t * (size_t)inner + (size_t)h * 64u + j);
            s_u[j] = ov * nc_silu_f32(gv);
        }
        __syncthreads();

        if (wid < 2) {
            const float uv = s_u[tid];
            const float sq = nc_warp_reduce_sum(uv * uv);
            if (lane == 0) {
                s_warp[wid] = sq;
            }
        }
        __syncthreads();

        if (tid == 0) {
            const float tot = s_warp[0] + s_warp[1];
            s_inv = rsqrtf(tot * 0.015625f + rms_eps);
        }
        __syncthreads();

        if (tid < 64) {
            const float scaled = s_u[tid] * s_inv * __ldg(norm_h + tid);
            out[(size_t)t * (size_t)inner + (size_t)h * 64u + tid] = scaled;
        }
        __syncthreads();
    }

    if (wid < 4) {
        *reinterpret_cast<float4*>(conv_st + (size_t)0 * (size_t)conv_ch + qk_ch_base) = cs0;
        *reinterpret_cast<float4*>(conv_st + (size_t)1 * (size_t)conv_ch + qk_ch_base) = cs1;
        *reinterpret_cast<float4*>(conv_st + (size_t)2 * (size_t)conv_ch + qk_ch_base) = cs2;
    } else {
        conv_st[(size_t)0 * (size_t)conv_ch + v_ch_a] = vs0_a;
        conv_st[(size_t)1 * (size_t)conv_ch + v_ch_a] = vs1_a;
        conv_st[(size_t)2 * (size_t)conv_ch + v_ch_a] = vs2_a;
        if (lt < 64) {
            conv_st[(size_t)0 * (size_t)conv_ch + v_ch_b] = vs0_b;
            conv_st[(size_t)1 * (size_t)conv_ch + v_ch_b] = vs1_b;
            conv_st[(size_t)2 * (size_t)conv_ch + v_ch_b] = vs2_b;
        }
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        S_row4[c * 4 + sub] = s_reg[c];
    }
}

__global__ void __launch_bounds__(128, 2) k_nc_gdp_conv_step_fused_split2_ragged(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ conv_w,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ gate_raw,
    const uint64_t* __restrict__ conv_state_ptrs,
    const uint64_t* __restrict__ s_state_ptrs,
    float* __restrict__ out,
    const int32_t* __restrict__ tok_offsets,
    const int32_t* __restrict__ tok_counts,
    const uint64_t* __restrict__ snap_conv_ptrs,
    const uint64_t* __restrict__ snap_s_ptrs,
    int n_seqs,
    int n_snaps,
    int H,
    float decay_min,
    float l2_eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][32];

    const int blk = (int)blockIdx.x;
    const int h = blk >> 1;
    const int v_half = blk & 1;
    const int seq_i = (int)blockIdx.y;
    if (h >= H || seq_i >= n_seqs) {
        return;
    }
    const int t_cnt = tok_counts[seq_i];
    if (t_cnt <= 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_loc = tid >> 2;
    const int j = v_half * 32 + j_loc;
    const int sub = tid & 3;
    const int t_base = tok_offsets[seq_i];
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int inner = H * 64;
    const int v_dim = 3 * inner;
    const int conv_ch = q_dim + k_dim + v_dim;
    const bool packed = (k_raw == nullptr && v_raw == nullptr);

    float* conv_st = reinterpret_cast<float*>(conv_state_ptrs[seq_i]);
    const float4* conv_w4 = reinterpret_cast<const float4*>(conv_w);

    const size_t qk_ch_base = (wid == 0)
        ? ((size_t)h * 128u + (size_t)lane * 4u)
        : ((size_t)q_dim + (size_t)((wid - 1) * H + h) * 128u + (size_t)lane * 4u);
    float4 cs0 = *reinterpret_cast<const float4*>(conv_st + (size_t)0 * (size_t)conv_ch + qk_ch_base);
    float4 cs1 = *reinterpret_cast<const float4*>(conv_st + (size_t)1 * (size_t)conv_ch + qk_ch_base);
    float4 cs2 = *reinterpret_cast<const float4*>(conv_st + (size_t)2 * (size_t)conv_ch + qk_ch_base);

    float vs0 = 0.0f;
    float vs1 = 0.0f;
    float vs2 = 0.0f;
    const size_t v_off = (size_t)(wid * H + h) * 64u + (size_t)(v_half * 32 + lane);
    const size_t v_ch = (size_t)(q_dim + k_dim) + v_off;
    if (wid < 3) {
        vs0 = conv_st[(size_t)0 * (size_t)conv_ch + v_ch];
        vs1 = conv_st[(size_t)1 * (size_t)conv_ch + v_ch];
        vs2 = conv_st[(size_t)2 * (size_t)conv_ch + v_ch];
    }

    float* S_h = reinterpret_cast<float*>(s_state_ptrs[seq_i]) + (size_t)h * 8192u;
    float4* S_row4 = reinterpret_cast<float4*>(S_h + (size_t)j * 128u);

    float4 s_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        s_reg[c] = S_row4[c * 4 + sub];
    }

    const float a_h = __ldg(ssm_a + h);
    const float dt_b = __ldg(dt_bias + h);

    for (int step = 0; step < t_cnt; ++step) {
        const int t = t_base + step;
        uint64_t snap_conv_p = 0u;
        if (snap_conv_ptrs != nullptr && step < n_snaps) {
            snap_conv_p = snap_conv_ptrs[(size_t)seq_i * (size_t)n_snaps + step];
        }

        const float* src_ptr;
        if (packed) {
            src_ptr = q_raw + (size_t)t * (size_t)conv_ch + qk_ch_base;
        } else if (wid == 0) {
            src_ptr = q_raw + (size_t)t * (size_t)q_dim + (size_t)h * 128u + (size_t)lane * 4u;
        } else {
            src_ptr = k_raw + (size_t)t * (size_t)k_dim
                + (size_t)((wid - 1) * H + h) * 128u + (size_t)lane * 4u;
        }
        const float4 x4 = __ldg(reinterpret_cast<const float4*>(src_ptr));
        const float4 w0 = __ldg(conv_w4 + qk_ch_base + 0u);
        const float4 w1 = __ldg(conv_w4 + qk_ch_base + 1u);
        const float4 w2 = __ldg(conv_w4 + qk_ch_base + 2u);
        const float4 w3 = __ldg(conv_w4 + qk_ch_base + 3u);
        const float v0 = nc_silu_f32(fmaf(w0.x, cs0.x, fmaf(w0.y, cs1.x, fmaf(w0.z, cs2.x, w0.w * x4.x))));
        const float v1 = nc_silu_f32(fmaf(w1.x, cs0.y, fmaf(w1.y, cs1.y, fmaf(w1.z, cs2.y, w1.w * x4.y))));
        const float v2 = nc_silu_f32(fmaf(w2.x, cs0.z, fmaf(w2.y, cs1.z, fmaf(w2.z, cs2.z, w2.w * x4.z))));
        const float v3 = nc_silu_f32(fmaf(w3.x, cs0.w, fmaf(w3.y, cs1.w, fmaf(w3.z, cs2.w, w3.w * x4.w))));
        cs0 = cs1;
        cs1 = cs2;
        cs2 = x4;
        if (v_half == 0 && snap_conv_p != 0u) {
            float* sn = reinterpret_cast<float*>(snap_conv_p);
            *reinterpret_cast<float4*>(sn + (size_t)0 * (size_t)conv_ch + qk_ch_base) = cs0;
            *reinterpret_cast<float4*>(sn + (size_t)1 * (size_t)conv_ch + qk_ch_base) = cs1;
            *reinterpret_cast<float4*>(sn + (size_t)2 * (size_t)conv_ch + qk_ch_base) = cs2;
        }
        const float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
        const float tot = nc_warp_reduce_sum_all(sq);
        const float inv_l2 = rsqrtf(tot + l2_eps);
        float4* dst4 = (wid == 0)
            ? reinterpret_cast<float4*>(s_q)
            : reinterpret_cast<float4*>(s_k[wid - 1]);
        dst4[lane] = make_float4(v0 * inv_l2, v1 * inv_l2, v2 * inv_l2, v3 * inv_l2);

        if (wid < 3) {
            const float xv = packed
                ? __ldg(q_raw + (size_t)t * (size_t)conv_ch + v_ch)
                : __ldg(v_raw + (size_t)t * (size_t)v_dim + v_off);
            const float4 wv = __ldg(conv_w4 + v_ch);
            s_v[wid][lane] = nc_silu_f32(fmaf(wv.x, vs0, fmaf(wv.y, vs1, fmaf(wv.z, vs2, wv.w * xv))));
            vs0 = vs1;
            vs1 = vs2;
            vs2 = xv;
            if (snap_conv_p != 0u) {
                float* sn = reinterpret_cast<float*>(snap_conv_p);
                sn[(size_t)0 * (size_t)conv_ch + v_ch] = vs0;
                sn[(size_t)1 * (size_t)conv_ch + v_ch] = vs1;
                sn[(size_t)2 * (size_t)conv_ch + v_ch] = vs2;
            }
        }
        __syncthreads();

        const float a_in = __ldg(alpha_raw + (size_t)t * (size_t)H + h) + dt_b;
        float g_val = nc_softplus_f32(a_in) * a_h;
        if (decay_min < 0.0f) {
            g_val = fminf(0.0f, fmaxf(decay_min, g_val));
        }
        const float decay = expf(g_val);

        float beta[3];
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            beta[p] = nc_sigmoid_f32(__ldg(beta_raw + ((size_t)t * 3u + (size_t)p) * (size_t)H + h));
        }

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            s_reg[c].x *= decay;
            s_reg[c].y *= decay;
            s_reg[c].z *= decay;
            s_reg[c].w *= decay;
        }

        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float4* kp4 = reinterpret_cast<const float4*>(s_k[p]);
            float vh = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kv = kp4[c * 4 + sub];
                vh = fmaf(s_reg[c].x, kv.x, vh);
                vh = fmaf(s_reg[c].y, kv.y, vh);
                vh = fmaf(s_reg[c].z, kv.z, vh);
                vh = fmaf(s_reg[c].w, kv.w, vh);
            }
            vh += __shfl_xor_sync(0xffffffffu, vh, 1);
            vh += __shfl_xor_sync(0xffffffffu, vh, 2);
            const float delta = (s_v[p][j_loc] - vh) * beta[p];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kv = kp4[c * 4 + sub];
                s_reg[c].x = fmaf(delta, kv.x, s_reg[c].x);
                s_reg[c].y = fmaf(delta, kv.y, s_reg[c].y);
                s_reg[c].z = fmaf(delta, kv.z, s_reg[c].z);
                s_reg[c].w = fmaf(delta, kv.w, s_reg[c].w);
            }
        }

        if (snap_s_ptrs != nullptr && step < n_snaps) {
            const uint64_t sp = snap_s_ptrs[(size_t)seq_i * (size_t)n_snaps + step];
            if (sp != 0u) {
                float4* snap_row4 = reinterpret_cast<float4*>(
                    reinterpret_cast<float*>(sp) + (size_t)h * 8192u + (size_t)j * 128u
                );
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    snap_row4[c * 4 + sub] = s_reg[c];
                }
            }
        }

        const float4* qp4 = reinterpret_cast<const float4*>(s_q);
        float ov = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 qv = qp4[c * 4 + sub];
            ov = fmaf(s_reg[c].x, qv.x, ov);
            ov = fmaf(s_reg[c].y, qv.y, ov);
            ov = fmaf(s_reg[c].z, qv.z, ov);
            ov = fmaf(s_reg[c].w, qv.w, ov);
        }
        ov += __shfl_xor_sync(0xffffffffu, ov, 1);
        ov += __shfl_xor_sync(0xffffffffu, ov, 2);
        ov *= 0.08838834764831845f;

        if (sub == 0) {
            const float gv = __ldg(gate_raw + (size_t)t * (size_t)inner + (size_t)h * 64u + j);
            out[(size_t)t * (size_t)inner + (size_t)h * 64u + j] = ov * nc_silu_f32(gv);
        }
        __syncthreads();
    }

    if (v_half == 0) {
        *reinterpret_cast<float4*>(conv_st + (size_t)0 * (size_t)conv_ch + qk_ch_base) = cs0;
        *reinterpret_cast<float4*>(conv_st + (size_t)1 * (size_t)conv_ch + qk_ch_base) = cs1;
        *reinterpret_cast<float4*>(conv_st + (size_t)2 * (size_t)conv_ch + qk_ch_base) = cs2;
    }
    if (wid < 3) {
        conv_st[(size_t)0 * (size_t)conv_ch + v_ch] = vs0;
        conv_st[(size_t)1 * (size_t)conv_ch + v_ch] = vs1;
        conv_st[(size_t)2 * (size_t)conv_ch + v_ch] = vs2;
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        S_row4[c * 4 + sub] = s_reg[c];
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_gdp_rmsnorm_heads_f32(
    float* __restrict__ out,
    const float* __restrict__ ssm_norm,
    int total_tokens,
    int H,
    float rms_eps
) {
    __shared__ float s_warp[4][2];
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int local_h = wid >> 1;
    const int half_w = wid & 1;
    const int total_heads = total_tokens * H;
    const int th = (int)blockIdx.x * 4 + local_h;
    const int j = half_w * 32 + lane;

    float uv = 0.0f;
    if (th < total_heads) {
        uv = out[(size_t)th * 64u + (size_t)j];
    }
    const float sq = nc_warp_reduce_sum(uv * uv);
    if (lane == 0) {
        s_warp[local_h][half_w] = sq;
    }
    __syncthreads();

    if (th < total_heads) {
        const float tot = s_warp[local_h][0] + s_warp[local_h][1];
        const float inv = rsqrtf(tot * 0.015625f + rms_eps);
        const int h = th % H;
        out[(size_t)th * 64u + (size_t)j] = uv * inv * __ldg(ssm_norm + (size_t)h * 64u + (size_t)j);
    }
}

}
