extern "C" {

__global__ void __launch_bounds__(128, 8) k_muse_kv_append_q8_0(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_cache_q8,
    uint8_t* __restrict__ v_cache_q8,
    const int32_t* __restrict__ positions,
    int pos0,
    int M,
    int n_kv_head,
    int head_dim,
    int ring_slots
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = head_dim >> 5;
    const int total_blks = M * n_kv_head * nb;
    const int blk_idx = (int)blockIdx.x * 4 + wid;
    if (blk_idx >= total_blks || nb <= 0 || n_kv_head <= 0) {
        return;
    }
    const int b = blk_idx % nb;
    const int th = blk_idx / nb;
    const int kvh = th % n_kv_head;
    const int t = th / n_kv_head;
    const int pos = (positions != nullptr) ? __ldg(positions + t) : (pos0 + t);
    if (pos < 0) {
        return;
    }
    const int slot = (ring_slots > 0) ? (pos % ring_slots) : pos;
    const size_t head_bytes = (size_t)nb * 34u;
    const size_t dst_head_off = ((size_t)slot * (size_t)n_kv_head + (size_t)kvh) * head_bytes;
    const size_t src_off = ((size_t)t * (size_t)n_kv_head + (size_t)kvh) * (size_t)head_dim
        + (size_t)b * 32u + (size_t)lane;

    {
        const float kv = __ldg(k_in + src_off);
        const float amax = muse_warp_reduce_max(fabsf(kv));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(kv * id)));
        uint8_t* dst = k_cache_q8 + dst_head_off + (size_t)b * 34u;
        if (lane == 0) {
            *reinterpret_cast<__half*>(dst) = __float2half_rn(d);
        }
        dst[2 + lane] = (uint8_t)(int8_t)q;
    }

    if (v_in != nullptr && v_cache_q8 != nullptr) {
        const float vv = __ldg(v_in + src_off);
        const float amax = muse_warp_reduce_max(fabsf(vv));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(vv * id)));
        uint8_t* dst = v_cache_q8 + dst_head_off + (size_t)b * 34u;
        if (lane == 0) {
            *reinterpret_cast<__half*>(dst) = __float2half_rn(d);
        }
        dst[2 + lane] = (uint8_t)(int8_t)q;
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_kv_append_f16(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ positions,
    int pos0,
    int M,
    int n_kv_head,
    int head_dim,
    int ring_slots
) {
    const size_t stride = (size_t)n_kv_head * (size_t)head_dim;
    const size_t total = (size_t)M * stride;
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (idx >= total || stride == 0u) {
        return;
    }
    const int t = (int)(idx / stride);
    const size_t rem = idx - (size_t)t * stride;
    const int pos = (positions != nullptr) ? __ldg(positions + t) : (pos0 + t);
    if (pos < 0) {
        return;
    }
    const int slot = (ring_slots > 0) ? (pos % ring_slots) : pos;
    const size_t dst_off = (size_t)slot * stride + rem;
    k_cache_f16[dst_off] = __float2half_rn(muse_clamp_f16_range(__ldg(k_in + idx)));
    if (v_in != nullptr && v_cache_f16 != nullptr) {
        v_cache_f16[dst_off] = __float2half_rn(muse_clamp_f16_range(__ldg(v_in + idx)));
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_kv_append_q8_0_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ k_cache_ptrs,
    const uint64_t* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ positions,
    int M,
    int n_kv_head,
    int head_dim,
    int ring_slots
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = head_dim >> 5;
    const int total_blks = M * n_kv_head * nb;
    const int blk_idx = (int)blockIdx.x * 4 + wid;
    if (blk_idx >= total_blks || nb <= 0 || n_kv_head <= 0) {
        return;
    }
    const int b = blk_idx % nb;
    const int th = blk_idx / nb;
    const int kvh = th % n_kv_head;
    const int t = th / n_kv_head;
    const int pos = __ldg(positions + t);
    if (pos < 0) {
        return;
    }
    const int slot = (ring_slots > 0) ? (pos % ring_slots) : pos;
    const size_t head_bytes = (size_t)nb * 34u;
    const size_t dst_head_off = ((size_t)slot * (size_t)n_kv_head + (size_t)kvh) * head_bytes;
    const size_t src_off = ((size_t)t * (size_t)n_kv_head + (size_t)kvh) * (size_t)head_dim
        + (size_t)b * 32u + (size_t)lane;

    {
        uint8_t* kc = reinterpret_cast<uint8_t*>(__ldg(k_cache_ptrs + t));
        const float kv = __ldg(k_in + src_off);
        const float amax = muse_warp_reduce_max(fabsf(kv));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(kv * id)));
        uint8_t* dst = kc + dst_head_off + (size_t)b * 34u;
        if (lane == 0) {
            *reinterpret_cast<__half*>(dst) = __float2half_rn(d);
        }
        dst[2 + lane] = (uint8_t)(int8_t)q;
    }

    if (v_in != nullptr && v_cache_ptrs != nullptr) {
        const uint64_t vp = __ldg(v_cache_ptrs + t);
        if (vp != 0u) {
            uint8_t* vc = reinterpret_cast<uint8_t*>(vp);
            const float vv = __ldg(v_in + src_off);
            const float amax = muse_warp_reduce_max(fabsf(vv));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(vv * id)));
            uint8_t* dst = vc + dst_head_off + (size_t)b * 34u;
            if (lane == 0) {
                *reinterpret_cast<__half*>(dst) = __float2half_rn(d);
            }
            dst[2 + lane] = (uint8_t)(int8_t)q;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_kv_append_f16_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ k_cache_ptrs,
    const uint64_t* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ positions,
    int M,
    int n_kv_head,
    int head_dim,
    int ring_slots
) {
    const size_t stride = (size_t)n_kv_head * (size_t)head_dim;
    const size_t total = (size_t)M * stride;
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (idx >= total || stride == 0u) {
        return;
    }
    const int t = (int)(idx / stride);
    const size_t rem = idx - (size_t)t * stride;
    const int pos = __ldg(positions + t);
    if (pos < 0) {
        return;
    }
    const int slot = (ring_slots > 0) ? (pos % ring_slots) : pos;
    const size_t dst_off = (size_t)slot * stride + rem;
    __half* kc = reinterpret_cast<__half*>(__ldg(k_cache_ptrs + t));
    kc[dst_off] = __float2half_rn(muse_clamp_f16_range(__ldg(k_in + idx)));
    if (v_in != nullptr && v_cache_ptrs != nullptr) {
        const uint64_t vp = __ldg(v_cache_ptrs + t);
        if (vp != 0u) {
            __half* vc = reinterpret_cast<__half*>(vp);
            vc[dst_off] = __float2half_rn(muse_clamp_f16_range(__ldg(v_in + idx)));
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gqa_attn_q8_0_mh8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    const uint64_t* __restrict__ k_cache_ptrs,
    const uint64_t* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ positions,
    int pos0,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M,
    int n_head,
    int n_kv_head,
    int head_dim,
    int window,
    int ring_slots,
    int n_splits
) {
    __shared__ float s_dk[16][4];
    __shared__ int8_t s_kq[16][128];
    __shared__ float s_dv[16][4];
    __shared__ int8_t s_vq[16][128];
    __shared__ int32_t s_valid[16];

    const int t = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    if (t >= M || sp >= n_splits || n_splits <= 0 || n_kv_head <= 0 || n_head <= 0
        || head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) {
        return;
    }

    const int rep = n_head / n_kv_head;
    const int groups_per_kv = (rep + 7) >> 3;
    const int kvh = (int)blockIdx.x / groups_per_kv;
    const int grp = (int)blockIdx.x - kvh * groups_per_kv;
    if (kvh >= n_kv_head) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int local_h = grp * 8 + wid;
    const bool h_valid = (local_h < rep);
    const int h = kvh * rep + local_h;
    const int nb = head_dim >> 5;

    const int q_pos = (positions != nullptr) ? __ldg(positions + t) : (pos0 + t);
    const int k_lo = (window > 0) ? max(0, q_pos - window + 1) : 0;
    const int k_hi = (q_pos >= 0) ? (q_pos + 1) : 0;
    const int total_kv = max(0, k_hi - k_lo);
    const int items_per_split = (total_kv + n_splits - 1) / n_splits;
    const int i_begin = k_lo + sp * items_per_split;
    const int i_end = min(k_hi, i_begin + items_per_split);

    const uint8_t* kc = (k_cache_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(__ldg(k_cache_ptrs + t))
        : k_cache_q8;
    const uint8_t* vc = (v_cache_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(__ldg(v_cache_ptrs + t))
        : v_cache_q8;

    float q_reg[4];
    float o_reg[4];
    const float* qh = q + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        q_reg[b] = (h_valid && b < nb) ? __ldg(qh + b * 32 + lane) : 0.0f;
        o_reg[b] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    const float scale = rsqrtf((float)head_dim);
    const size_t head_bytes = (size_t)nb * 34u;
    const size_t token_bytes = (size_t)n_kv_head * head_bytes;

    for (int base = i_begin; base < i_end; base += 16) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int u = p * 8 + wid;
            const int kp = base + u;
            const bool vld = (kp < i_end);
            if (lane == 0) {
                s_valid[u] = vld ? 1 : 0;
            }
            if (vld) {
                const int slot = (ring_slots > 0) ? (kp % ring_slots) : kp;
                const size_t off = (size_t)slot * token_bytes + (size_t)kvh * head_bytes;
                const uint8_t* kr = kc + off;
                const uint8_t* vr = vc + off;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < nb) {
                        const uint8_t* kb = kr + (size_t)b * 34u;
                        const uint8_t* vb = vr + (size_t)b * 34u;
                        if (lane == 0) {
                            s_dk[u][b] = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                            s_dv[u][b] = __half2float(__ldg(reinterpret_cast<const __half*>(vb)));
                        }
                        s_kq[u][b * 32 + lane] = (int8_t)__ldg(kb + 2 + lane);
                        s_vq[u][b * 32 + lane] = (int8_t)__ldg(vb + 2 + lane);
                    }
                }
            }
        }
        __syncthreads();

        if (h_valid) {
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                if (s_valid[u] != 0) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (b < nb) {
                            const float kv = s_dk[u][b] * (float)s_kq[u][b * 32 + lane];
                            dot = fmaf(q_reg[b], kv, dot);
                        }
                    }
                    const float score = muse_warp_reduce_sum_all(dot) * scale;
                    if (l_w == 0.0f) {
                        m_w = score;
                        l_w = 1.0f;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            if (b < nb) {
                                o_reg[b] = s_dv[u][b] * (float)s_vq[u][b * 32 + lane];
                            }
                        }
                    } else {
                        const float m_new = fmaxf(m_w, score);
                        const float alpha = expf(m_w - m_new);
                        const float pv = expf(score - m_new);
                        l_w = fmaf(l_w, alpha, pv);
                        m_w = m_new;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            if (b < nb) {
                                const float vv = s_dv[u][b] * (float)s_vq[u][b * 32 + lane];
                                o_reg[b] = fmaf(o_reg[b], alpha, pv * vv);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (h_valid) {
        const size_t th = (size_t)t * (size_t)n_head + (size_t)h;
        if (n_splits == 1) {
            const float inv = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
            float* dst = out + th * (size_t)head_dim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < nb) {
                    dst[b * 32 + lane] = o_reg[b] * inv;
                }
            }
        } else {
            const size_t p_idx = th * (size_t)n_splits + (size_t)sp;
            if (lane == 0) {
                part_m[p_idx] = m_w;
                part_l[p_idx] = l_w;
            }
            float* pdst = part_o + p_idx * (size_t)head_dim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < nb) {
                    pdst[b * 32 + lane] = o_reg[b];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gqa_attn_f16_mh8(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const uint64_t* __restrict__ k_cache_ptrs,
    const uint64_t* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ positions,
    int pos0,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M,
    int n_head,
    int n_kv_head,
    int head_dim,
    int window,
    int ring_slots,
    int n_splits
) {
    __shared__ uint2 s_k[16][32];
    __shared__ uint2 s_v[16][32];
    __shared__ int32_t s_valid[16];

    const int t = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    if (t >= M || sp >= n_splits || n_splits <= 0 || n_kv_head <= 0 || n_head <= 0
        || head_dim <= 0 || head_dim > 128 || (head_dim & 3) != 0) {
        return;
    }

    const int rep = n_head / n_kv_head;
    const int groups_per_kv = (rep + 7) >> 3;
    const int kvh = (int)blockIdx.x / groups_per_kv;
    const int grp = (int)blockIdx.x - kvh * groups_per_kv;
    if (kvh >= n_kv_head) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int local_h = grp * 8 + wid;
    const bool h_valid = (local_h < rep);
    const int h = kvh * rep + local_h;
    const int n_vec4 = head_dim >> 2;

    const int q_pos = (positions != nullptr) ? __ldg(positions + t) : (pos0 + t);
    const int k_lo = (window > 0) ? max(0, q_pos - window + 1) : 0;
    const int k_hi = (q_pos >= 0) ? (q_pos + 1) : 0;
    const int total_kv = max(0, k_hi - k_lo);
    const int items_per_split = (total_kv + n_splits - 1) / n_splits;
    const int i_begin = k_lo + sp * items_per_split;
    const int i_end = min(k_hi, i_begin + items_per_split);

    const __half* kc = (k_cache_ptrs != nullptr)
        ? reinterpret_cast<const __half*>(__ldg(k_cache_ptrs + t))
        : k_cache_f16;
    const __half* vc = (v_cache_ptrs != nullptr)
        ? reinterpret_cast<const __half*>(__ldg(v_cache_ptrs + t))
        : v_cache_f16;

    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h_valid && lane < n_vec4) {
        const float* qh = q + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
        q0 = __ldg(reinterpret_cast<const float4*>(qh) + lane);
    }

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_w = -INFINITY;
    float l_w = 0.0f;
    const float scale = rsqrtf((float)head_dim);
    const size_t token_elems = (size_t)n_kv_head * (size_t)head_dim;

    for (int base = i_begin; base < i_end; base += 16) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int u = p * 8 + wid;
            const int kp = base + u;
            const bool vld = (kp < i_end);
            if (lane == 0) {
                s_valid[u] = vld ? 1 : 0;
            }
            if (vld && lane < n_vec4) {
                const int slot = (ring_slots > 0) ? (kp % ring_slots) : kp;
                const size_t off = (size_t)slot * token_elems + (size_t)kvh * (size_t)head_dim;
                s_k[u][lane] = __ldg(reinterpret_cast<const uint2*>(kc + off) + lane);
                s_v[u][lane] = __ldg(reinterpret_cast<const uint2*>(vc + off) + lane);
            }
        }
        __syncthreads();

        if (h_valid) {
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                if (s_valid[u] != 0) {
                    float dot = 0.0f;
                    float2 v01 = make_float2(0.0f, 0.0f);
                    float2 v23 = make_float2(0.0f, 0.0f);
                    if (lane < n_vec4) {
                        const uint2 kpack = s_k[u][lane];
                        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.x));
                        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.y));
                        dot = fmaf(q0.x, k01.x, fmaf(q0.y, k01.y, fmaf(q0.z, k23.x, q0.w * k23.y)));
                        const uint2 vpack = s_v[u][lane];
                        v01 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.x));
                        v23 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.y));
                    }
                    const float score = muse_warp_reduce_sum_all(dot) * scale;
                    if (l_w == 0.0f) {
                        m_w = score;
                        l_w = 1.0f;
                        o0 = make_float4(v01.x, v01.y, v23.x, v23.y);
                    } else {
                        const float m_new = fmaxf(m_w, score);
                        const float alpha = expf(m_w - m_new);
                        const float pv = expf(score - m_new);
                        l_w = fmaf(l_w, alpha, pv);
                        m_w = m_new;
                        o0.x = fmaf(o0.x, alpha, pv * v01.x);
                        o0.y = fmaf(o0.y, alpha, pv * v01.y);
                        o0.z = fmaf(o0.z, alpha, pv * v23.x);
                        o0.w = fmaf(o0.w, alpha, pv * v23.y);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (h_valid) {
        const size_t th = (size_t)t * (size_t)n_head + (size_t)h;
        if (n_splits == 1) {
            if (lane < n_vec4) {
                const float inv = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
                float4* o_dst = reinterpret_cast<float4*>(out + th * (size_t)head_dim);
                o_dst[lane] = make_float4(o0.x * inv, o0.y * inv, o0.z * inv, o0.w * inv);
            }
        } else {
            const size_t p_idx = th * (size_t)n_splits + (size_t)sp;
            if (lane == 0) {
                part_m[p_idx] = m_w;
                part_l[p_idx] = l_w;
            }
            if (lane < n_vec4) {
                float4* po_dst = reinterpret_cast<float4*>(part_o + p_idx * (size_t)head_dim);
                po_dst[lane] = o0;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_gqa_splitk_combine(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ out,
    int M,
    int n_head,
    int head_dim,
    int n_splits
) {
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (h >= n_head || t >= M || d >= head_dim || n_splits <= 0) {
        return;
    }
    const size_t th = (size_t)t * (size_t)n_head + (size_t)h;
    const size_t base = th * (size_t)n_splits;

    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base + s] > 0.0f) {
            m_max = fmaxf(m_max, part_m[base + s]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float ws = expf(part_m[base + s] - m_max);
            l_tot = fmaf(ls, ws, l_tot);
            o_tot = fmaf(part_o[(base + s) * (size_t)head_dim + d], ws, o_tot);
        }
    }
    const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[th * (size_t)head_dim + d] = o_tot * inv;
}

__global__ void __launch_bounds__(256, 2) k_muse_gqa_verify_q8_0_mh8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    const int32_t* __restrict__ positions,
    int pos0,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M,
    int n_head,
    int n_kv_head,
    int head_dim,
    int window,
    int ring_slots,
    int n_splits
) {
    __shared__ float s_dk[16][4];
    __shared__ int8_t s_kq[16][128];
    __shared__ float s_dv[16][4];
    __shared__ int8_t s_vq[16][128];
    __shared__ int32_t s_kp[16];

    const int t0 = (int)blockIdx.y * 4;
    const int sp = (int)blockIdx.z;
    if (t0 >= M || sp >= n_splits || n_splits <= 0 || n_kv_head <= 0 || n_head <= 0
        || head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) {
        return;
    }

    const int rep = n_head / n_kv_head;
    const int groups_per_kv = (rep + 7) >> 3;
    const int kvh = (int)blockIdx.x / groups_per_kv;
    const int grp = (int)blockIdx.x - kvh * groups_per_kv;
    if (kvh >= n_kv_head) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int local_h = grp * 8 + wid;
    const bool h_valid = (local_h < rep);
    const int h = kvh * rep + local_h;
    const int nb = head_dim >> 5;
    const int mc = min(4, M - t0);

    int lo[4];
    int hi[4];
    int u_lo = 0x7fffffff;
    int u_hi = 0;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt < mc) {
            const int qp = (positions != nullptr) ? __ldg(positions + t0 + mt) : (pos0 + t0 + mt);
            const int k_lo = (window > 0) ? max(0, qp - window + 1) : 0;
            const int k_hi = (qp >= 0) ? (qp + 1) : 0;
            lo[mt] = k_lo;
            hi[mt] = k_hi;
            if (k_hi > k_lo) {
                u_lo = min(u_lo, k_lo);
                u_hi = max(u_hi, k_hi);
            }
        } else {
            lo[mt] = 0;
            hi[mt] = 0;
        }
    }
    if (u_lo == 0x7fffffff) {
        u_lo = 0;
    }
    const int total_kv = max(0, u_hi - u_lo);
    const int items_per_split = (total_kv + n_splits - 1) / n_splits;
    const int i_begin = u_lo + sp * items_per_split;
    const int i_end = min(u_hi, i_begin + items_per_split);

    float q_reg[4][4];
    float o_reg[4][4];
    float m_w[4];
    float l_w[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        m_w[mt] = -INFINITY;
        l_w[mt] = 0.0f;
        const bool tv = h_valid && (mt < mc);
        const float* qh = q + ((size_t)(t0 + mt) * (size_t)n_head + (size_t)h) * (size_t)head_dim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            q_reg[mt][b] = (tv && b < nb) ? __ldg(qh + b * 32 + lane) : 0.0f;
            o_reg[mt][b] = 0.0f;
        }
    }

    const float scale = rsqrtf((float)head_dim);
    const size_t head_bytes = (size_t)nb * 34u;
    const size_t token_bytes = (size_t)n_kv_head * head_bytes;

    for (int base = i_begin; base < i_end; base += 16) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int u = p * 8 + wid;
            const int kp = base + u;
            const bool vld = (kp < i_end);
            if (lane == 0) {
                s_kp[u] = vld ? kp : -1;
            }
            if (vld) {
                const int slot = (ring_slots > 0) ? (kp % ring_slots) : kp;
                const size_t off = (size_t)slot * token_bytes + (size_t)kvh * head_bytes;
                const uint8_t* kr = k_cache_q8 + off;
                const uint8_t* vr = v_cache_q8 + off;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < nb) {
                        const uint8_t* kb = kr + (size_t)b * 34u;
                        const uint8_t* vb = vr + (size_t)b * 34u;
                        if (lane == 0) {
                            s_dk[u][b] = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                            s_dv[u][b] = __half2float(__ldg(reinterpret_cast<const __half*>(vb)));
                        }
                        s_kq[u][b * 32 + lane] = (int8_t)__ldg(kb + 2 + lane);
                        s_vq[u][b * 32 + lane] = (int8_t)__ldg(vb + 2 + lane);
                    }
                }
            }
        }
        __syncthreads();

        if (h_valid) {
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                const int kp = s_kp[u];
                if (kp >= 0) {
                    float kv[4];
                    float vv[4];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (b < nb) {
                            kv[b] = s_dk[u][b] * (float)s_kq[u][b * 32 + lane];
                            vv[b] = s_dv[u][b] * (float)s_vq[u][b * 32 + lane];
                        } else {
                            kv[b] = 0.0f;
                            vv[b] = 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (kp >= lo[mt] && kp < hi[mt]) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                if (b < nb) {
                                    dot = fmaf(q_reg[mt][b], kv[b], dot);
                                }
                            }
                            const float score = muse_warp_reduce_sum_all(dot) * scale;
                            if (l_w[mt] == 0.0f) {
                                m_w[mt] = score;
                                l_w[mt] = 1.0f;
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    if (b < nb) {
                                        o_reg[mt][b] = vv[b];
                                    }
                                }
                            } else {
                                const float m_new = fmaxf(m_w[mt], score);
                                const float alpha = expf(m_w[mt] - m_new);
                                const float pv = expf(score - m_new);
                                l_w[mt] = fmaf(l_w[mt], alpha, pv);
                                m_w[mt] = m_new;
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    if (b < nb) {
                                        o_reg[mt][b] = fmaf(o_reg[mt][b], alpha, pv * vv[b]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (h_valid) {
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < mc) {
                const size_t th = (size_t)(t0 + mt) * (size_t)n_head + (size_t)h;
                if (n_splits == 1) {
                    const float inv = (l_w[mt] > 0.0f) ? (1.0f / l_w[mt]) : 0.0f;
                    float* dst = out + th * (size_t)head_dim;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (b < nb) {
                            dst[b * 32 + lane] = o_reg[mt][b] * inv;
                        }
                    }
                } else {
                    const size_t p_idx = th * (size_t)n_splits + (size_t)sp;
                    if (lane == 0) {
                        part_m[p_idx] = m_w[mt];
                        part_l[p_idx] = l_w[mt];
                    }
                    float* pdst = part_o + p_idx * (size_t)head_dim;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (b < nb) {
                            pdst[b * 32 + lane] = o_reg[mt][b];
                        }
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_gqa_verify_f16_mh8(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ positions,
    int pos0,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M,
    int n_head,
    int n_kv_head,
    int head_dim,
    int window,
    int ring_slots,
    int n_splits
) {
    __shared__ uint2 s_k[16][32];
    __shared__ uint2 s_v[16][32];
    __shared__ int32_t s_kp[16];

    const int t0 = (int)blockIdx.y * 4;
    const int sp = (int)blockIdx.z;
    if (t0 >= M || sp >= n_splits || n_splits <= 0 || n_kv_head <= 0 || n_head <= 0
        || head_dim <= 0 || head_dim > 128 || (head_dim & 3) != 0) {
        return;
    }

    const int rep = n_head / n_kv_head;
    const int groups_per_kv = (rep + 7) >> 3;
    const int kvh = (int)blockIdx.x / groups_per_kv;
    const int grp = (int)blockIdx.x - kvh * groups_per_kv;
    if (kvh >= n_kv_head) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int local_h = grp * 8 + wid;
    const bool h_valid = (local_h < rep);
    const int h = kvh * rep + local_h;
    const int n_vec4 = head_dim >> 2;
    const int mc = min(4, M - t0);

    int lo[4];
    int hi[4];
    int u_lo = 0x7fffffff;
    int u_hi = 0;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt < mc) {
            const int qp = (positions != nullptr) ? __ldg(positions + t0 + mt) : (pos0 + t0 + mt);
            const int k_lo = (window > 0) ? max(0, qp - window + 1) : 0;
            const int k_hi = (qp >= 0) ? (qp + 1) : 0;
            lo[mt] = k_lo;
            hi[mt] = k_hi;
            if (k_hi > k_lo) {
                u_lo = min(u_lo, k_lo);
                u_hi = max(u_hi, k_hi);
            }
        } else {
            lo[mt] = 0;
            hi[mt] = 0;
        }
    }
    if (u_lo == 0x7fffffff) {
        u_lo = 0;
    }
    const int total_kv = max(0, u_hi - u_lo);
    const int items_per_split = (total_kv + n_splits - 1) / n_splits;
    const int i_begin = u_lo + sp * items_per_split;
    const int i_end = min(u_hi, i_begin + items_per_split);

    float4 q_reg[4];
    float4 o_reg[4];
    float m_w[4];
    float l_w[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        m_w[mt] = -INFINITY;
        l_w[mt] = 0.0f;
        o_reg[mt] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (h_valid && mt < mc && lane < n_vec4) {
            const float* qh = q + ((size_t)(t0 + mt) * (size_t)n_head + (size_t)h) * (size_t)head_dim;
            q_reg[mt] = __ldg(reinterpret_cast<const float4*>(qh) + lane);
        } else {
            q_reg[mt] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const float scale = rsqrtf((float)head_dim);
    const size_t token_elems = (size_t)n_kv_head * (size_t)head_dim;

    for (int base = i_begin; base < i_end; base += 16) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int u = p * 8 + wid;
            const int kp = base + u;
            const bool vld = (kp < i_end);
            if (lane == 0) {
                s_kp[u] = vld ? kp : -1;
            }
            if (vld && lane < n_vec4) {
                const int slot = (ring_slots > 0) ? (kp % ring_slots) : kp;
                const size_t off = (size_t)slot * token_elems + (size_t)kvh * (size_t)head_dim;
                s_k[u][lane] = __ldg(reinterpret_cast<const uint2*>(k_cache_f16 + off) + lane);
                s_v[u][lane] = __ldg(reinterpret_cast<const uint2*>(v_cache_f16 + off) + lane);
            }
        }
        __syncthreads();

        if (h_valid) {
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                const int kp = s_kp[u];
                if (kp >= 0) {
                    float2 k01 = make_float2(0.0f, 0.0f);
                    float2 k23 = make_float2(0.0f, 0.0f);
                    float2 v01 = make_float2(0.0f, 0.0f);
                    float2 v23 = make_float2(0.0f, 0.0f);
                    if (lane < n_vec4) {
                        const uint2 kpack = s_k[u][lane];
                        k01 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.x));
                        k23 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.y));
                        const uint2 vpack = s_v[u][lane];
                        v01 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.x));
                        v23 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.y));
                    }
                    #pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (kp >= lo[mt] && kp < hi[mt]) {
                            const float dot = (lane < n_vec4)
                                ? fmaf(q_reg[mt].x, k01.x, fmaf(q_reg[mt].y, k01.y, fmaf(q_reg[mt].z, k23.x, q_reg[mt].w * k23.y)))
                                : 0.0f;
                            const float score = muse_warp_reduce_sum_all(dot) * scale;
                            if (l_w[mt] == 0.0f) {
                                m_w[mt] = score;
                                l_w[mt] = 1.0f;
                                o_reg[mt] = make_float4(v01.x, v01.y, v23.x, v23.y);
                            } else {
                                const float m_new = fmaxf(m_w[mt], score);
                                const float alpha = expf(m_w[mt] - m_new);
                                const float pv = expf(score - m_new);
                                l_w[mt] = fmaf(l_w[mt], alpha, pv);
                                m_w[mt] = m_new;
                                o_reg[mt].x = fmaf(o_reg[mt].x, alpha, pv * v01.x);
                                o_reg[mt].y = fmaf(o_reg[mt].y, alpha, pv * v01.y);
                                o_reg[mt].z = fmaf(o_reg[mt].z, alpha, pv * v23.x);
                                o_reg[mt].w = fmaf(o_reg[mt].w, alpha, pv * v23.y);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (h_valid) {
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < mc) {
                const size_t th = (size_t)(t0 + mt) * (size_t)n_head + (size_t)h;
                if (n_splits == 1) {
                    if (lane < n_vec4) {
                        const float inv = (l_w[mt] > 0.0f) ? (1.0f / l_w[mt]) : 0.0f;
                        float4* o_dst = reinterpret_cast<float4*>(out + th * (size_t)head_dim);
                        o_dst[lane] = make_float4(
                            o_reg[mt].x * inv,
                            o_reg[mt].y * inv,
                            o_reg[mt].z * inv,
                            o_reg[mt].w * inv
                        );
                    }
                } else {
                    const size_t p_idx = th * (size_t)n_splits + (size_t)sp;
                    if (lane == 0) {
                        part_m[p_idx] = m_w[mt];
                        part_l[p_idx] = l_w[mt];
                    }
                    if (lane < n_vec4) {
                        float4* po_dst = reinterpret_cast<float4*>(part_o + p_idx * (size_t)head_dim);
                        po_dst[lane] = o_reg[mt];
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 3) k_muse_gqa_prefill_q8_0(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    const int32_t* __restrict__ positions,
    int pos0,
    float* __restrict__ out,
    int M,
    int n_head,
    int n_kv_head,
    int head_dim,
    int window,
    int ring_slots
) {
    __shared__ __half s_k[8][136];
    __shared__ __half s_v[8][136];
    __shared__ float s_dk[8][4];
    __shared__ float s_dv[8][4];
    __shared__ int32_t s_qpos[64];
    __shared__ float s_qpost[64];

    const int kvh = (int)blockIdx.y;
    if (kvh >= n_kv_head || M <= 0 || n_head <= 0 || n_kv_head <= 0
        || head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) {
        return;
    }

    const int rep = n_head / n_kv_head;
    const int total_q = M * rep;
    const int q_base = (int)blockIdx.x * 64;
    if (q_base >= total_q) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = head_dim >> 5;

    const int q_end = min(total_q, q_base + 64);
    const int tok_first = q_base / rep;
    const int tok_last = (q_end - 1) / rep;
    int k_lo_min = 0x7fffffff;
    int k_hi_max = 0;
    for (int tt = tok_first; tt <= tok_last; ++tt) {
        const int qp = (positions != nullptr) ? __ldg(positions + tt) : (pos0 + tt);
        if (qp >= 0) {
            const int lo = (window > 0) ? max(0, qp - window + 1) : 0;
            k_lo_min = min(k_lo_min, lo);
            k_hi_max = max(k_hi_max, qp + 1);
        }
    }

    uint32_t q_hi[16][2];
    float acc[16][4];
    {
        const int gq0 = q_base + warp * 16 + gid;
        const int gq1 = gq0 + 8;
        const int qpos0 = (gq0 < total_q)
            ? ((positions != nullptr) ? __ldg(positions + (gq0 / rep)) : (pos0 + (gq0 / rep)))
            : -1;
        const int qpos1 = (gq1 < total_q)
            ? ((positions != nullptr) ? __ldg(positions + (gq1 / rep)) : (pos0 + (gq1 / rep)))
            : -1;
        const int tok0 = (qpos0 >= 0) ? (gq0 / rep) : 0;
        const int h0 = (qpos0 >= 0) ? (kvh * rep + (gq0 - tok0 * rep)) : 0;
        const int tok1 = (qpos1 >= 0) ? (gq1 / rep) : 0;
        const int h1 = (qpos1 >= 0) ? (kvh * rep + (gq1 - tok1 * rep)) : 0;
        const float* qp0 = q + ((size_t)tok0 * (size_t)n_head + (size_t)h0) * (size_t)head_dim;
        const float* qp1 = q + ((size_t)tok1 * (size_t)n_head + (size_t)h1) * (size_t)head_dim;

        float q0_amax = 0.0f;
        float q1_amax = 0.0f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = u * 8 + tig * 2;
            if (qpos0 >= 0 && d + 1 < head_dim) {
                const float2 qv = __ldg(reinterpret_cast<const float2*>(qp0 + d));
                q0_amax = fmaxf(q0_amax, fmaxf(fabsf(qv.x), fabsf(qv.y)));
            }
            if (qpos1 >= 0 && d + 1 < head_dim) {
                const float2 qv = __ldg(reinterpret_cast<const float2*>(qp1 + d));
                q1_amax = fmaxf(q1_amax, fmaxf(fabsf(qv.x), fabsf(qv.y)));
            }
        }
        q0_amax = fmaxf(q0_amax, __shfl_xor_sync(0xffffffffu, q0_amax, 1));
        q0_amax = fmaxf(q0_amax, __shfl_xor_sync(0xffffffffu, q0_amax, 2));
        q1_amax = fmaxf(q1_amax, __shfl_xor_sync(0xffffffffu, q1_amax, 1));
        q1_amax = fmaxf(q1_amax, __shfl_xor_sync(0xffffffffu, q1_amax, 2));
        const float scale = rsqrtf((float)head_dim);
        const float q0_s = (q0_amax > 0.0f) ? (128.0f / q0_amax) : 0.0f;
        const float q1_s = (q1_amax > 0.0f) ? (128.0f / q1_amax) : 0.0f;
        if (tig == 0) {
            s_qpos[warp * 16 + gid] = qpos0;
            s_qpos[warp * 16 + gid + 8] = qpos1;
            s_qpost[warp * 16 + gid] = (q0_amax * (1.0f / 128.0f)) * scale;
            s_qpost[warp * 16 + gid + 8] = (q1_amax * (1.0f / 128.0f)) * scale;
        }

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = u * 8 + tig * 2;
            if (qpos0 >= 0 && d + 1 < head_dim) {
                const float2 qv = __ldg(reinterpret_cast<const float2*>(qp0 + d));
                q_hi[u][0] = muse_pack_f32x2_to_h2_u32(qv.x * q0_s, qv.y * q0_s);
            } else {
                q_hi[u][0] = 0u;
            }
            if (qpos1 >= 0 && d + 1 < head_dim) {
                const float2 qv = __ldg(reinterpret_cast<const float2*>(qp1 + d));
                q_hi[u][1] = muse_pack_f32x2_to_h2_u32(qv.x * q1_s, qv.y * q1_s);
            } else {
                q_hi[u][1] = 0u;
            }
            acc[u][0] = 0.0f;
            acc[u][1] = 0.0f;
            acc[u][2] = 0.0f;
            acc[u][3] = 0.0f;
        }
    }
    __syncthreads();

    float m0_s = -INFINITY;
    float l0_s = 0.0f;
    float m1_s = -INFINITY;
    float l1_s = 0.0f;

    const float inv_2048 = 1.0f / 2048.0f;
    const uint32_t head_bytes = (uint32_t)nb * 34u;
    const uint32_t token_bytes = (uint32_t)n_kv_head * head_bytes;

    for (int k0 = k_lo_min; k0 < k_hi_max; k0 += 8) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int u = p * 4 + warp;
            const int kp = k0 + u;
            if (kp < k_hi_max) {
                const int slot = (ring_slots > 0) ? (kp % ring_slots) : kp;
                const size_t off = (size_t)slot * token_bytes + (size_t)kvh * head_bytes;
                const uint8_t* kr = k_cache_q8 + off;
                const uint8_t* vr = v_cache_q8 + off;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < nb) {
                        const uint8_t* kb = kr + (size_t)b * 34u;
                        const uint8_t* vb = vr + (size_t)b * 34u;
                        if (lane == 0) {
                            s_dk[u][b] = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                            s_dv[u][b] = __half2float(__ldg(reinterpret_cast<const __half*>(vb)));
                        }
                        s_k[u][b * 32 + lane] = __float2half_rn((float)(int8_t)__ldg(kb + 2 + lane));
                        s_v[u][b * 32 + lane] = __float2half_rn((float)(int8_t)__ldg(vb + 2 + lane));
                    } else {
                        if (lane == 0) {
                            s_dk[u][b] = 0.0f;
                            s_dv[u][b] = 0.0f;
                        }
                        s_k[u][b * 32 + lane] = __float2half_rn(0.0f);
                        s_v[u][b * 32 + lane] = __float2half_rn(0.0f);
                    }
                }
            } else {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (lane == 0) {
                        s_dk[u][b] = 0.0f;
                        s_dv[u][b] = 0.0f;
                    }
                    s_k[u][b * 32 + lane] = __float2half_rn(0.0f);
                    s_v[u][b * 32 + lane] = __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();

        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const float dka0 = s_dk[tig * 2][b];
                const float dka1 = s_dk[tig * 2 + 1][b];
                float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
                #pragma unroll
                for (int su = 0; su < 4; ++su) {
                    const int u = b * 4 + su;
                    const uint32_t ka = *reinterpret_cast<const uint32_t*>(&s_k[gid][u * 8 + tig * 2]);
                    muse_mma1688_f32_f16_sm75(da0, da1, da2, da3, q_hi[u][0], q_hi[u][1], ka);
                }
                sa0 = fmaf(da0, dka0, sa0);
                sa1 = fmaf(da1, dka1, sa1);
                sa2 = fmaf(da2, dka0, sa2);
                sa3 = fmaf(da3, dka1, sa3);
            }
        }

        const int kpa0 = k0 + tig * 2;
        const int kpa1 = kpa0 + 1;
        const int qpos0 = s_qpos[warp * 16 + gid];
        const int qpos1 = s_qpos[warp * 16 + gid + 8];
        const float q0_post = s_qpost[warp * 16 + gid];
        const float q1_post = s_qpost[warp * 16 + gid + 8];
        const int lo0 = (window > 0) ? max(0, qpos0 - window + 1) : 0;
        const int lo1 = (window > 0) ? max(0, qpos1 - window + 1) : 0;

        const bool m0_a0 = (qpos0 >= 0) && (kpa0 < k_hi_max) && (kpa0 >= lo0) && (kpa0 <= qpos0);
        const bool m0_a1 = (qpos0 >= 0) && (kpa1 < k_hi_max) && (kpa1 >= lo0) && (kpa1 <= qpos0);
        sa0 = m0_a0 ? (sa0 * q0_post) : -INFINITY;
        sa1 = m0_a1 ? (sa1 * q0_post) : -INFINITY;

        const bool m1_a0 = (qpos1 >= 0) && (kpa0 < k_hi_max) && (kpa0 >= lo1) && (kpa0 <= qpos1);
        const bool m1_a1 = (qpos1 >= 0) && (kpa1 < k_hi_max) && (kpa1 >= lo1) && (kpa1 <= qpos1);
        sa2 = m1_a0 ? (sa2 * q1_post) : -INFINITY;
        sa3 = m1_a1 ? (sa3 * q1_post) : -INFINITY;

        float tm0 = fmaxf(sa0, sa1);
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        const float m0_new = fmaxf(m0_s, tm0);
        const float exp_m0 = (l0_s > 0.0f && m0_new > -1e30f) ? expf(m0_s - m0_new) : 0.0f;
        const float p0a = (m0_a0 && m0_new > -1e30f) ? expf(sa0 - m0_new) : 0.0f;
        const float p1a = (m0_a1 && m0_new > -1e30f) ? expf(sa1 - m0_new) : 0.0f;
        float tl0 = p0a + p1a;
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        l0_s = fmaf(l0_s, exp_m0, tl0);
        m0_s = m0_new;

        float tm1 = fmaxf(sa2, sa3);
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        const float m1_new = fmaxf(m1_s, tm1);
        const float exp_m1 = (l1_s > 0.0f && m1_new > -1e30f) ? expf(m1_s - m1_new) : 0.0f;
        const float p2a = (m1_a0 && m1_new > -1e30f) ? expf(sa2 - m1_new) : 0.0f;
        const float p3a = (m1_a1 && m1_new > -1e30f) ? expf(sa3 - m1_new) : 0.0f;
        float tl1 = p2a + p3a;
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l1_s = fmaf(l1_s, exp_m1, tl1);
        m1_s = m1_new;

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const float dva0 = s_dv[tig * 2][b];
                const float dva1 = s_dv[tig * 2 + 1][b];

                const float w0a = p0a * dva0;
                const float w1a = p1a * dva1;
                float am0 = fmaxf(fabsf(w0a), fabsf(w1a));
                am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
                am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
                const float s0 = (am0 > 0.0f) ? (2048.0f / am0) : 0.0f;
                const float pv_inv0 = am0 * inv_2048;

                const float w2a = p2a * dva0;
                const float w3a = p3a * dva1;
                float am1 = fmaxf(fabsf(w2a), fabsf(w3a));
                am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
                am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
                const float s1 = (am1 > 0.0f) ? (2048.0f / am1) : 0.0f;
                const float pv_inv1 = am1 * inv_2048;

                const uint32_t pah0 = muse_pack_f32x2_to_h2_u32(w0a * s0, w1a * s0);
                const uint32_t pah1 = muse_pack_f32x2_to_h2_u32(w2a * s1, w3a * s1);

                #pragma unroll
                for (int su = 0; su < 4; ++su) {
                    const int u = b * 4 + su;
                    const int col_v = u * 8 + gid;
                    const uint32_t va = muse_pack_h16x2_to_u32(s_v[tig * 2][col_v], s_v[tig * 2 + 1][col_v]);
                    float th0 = 0.0f, th1 = 0.0f, th2 = 0.0f, th3 = 0.0f;
                    muse_mma1688_f32_f16_sm75(th0, th1, th2, th3, pah0, pah1, va);
                    acc[u][0] = fmaf(th0, pv_inv0, acc[u][0] * exp_m0);
                    acc[u][1] = fmaf(th1, pv_inv0, acc[u][1] * exp_m0);
                    acc[u][2] = fmaf(th2, pv_inv1, acc[u][2] * exp_m1);
                    acc[u][3] = fmaf(th3, pv_inv1, acc[u][3] * exp_m1);
                }
            }
        }
        __syncthreads();
    }

    const int gq0_out = q_base + warp * 16 + gid;
    const int gq1_out = gq0_out + 8;
    if (gq0_out < total_q) {
        const int tok0 = gq0_out / rep;
        const int h0 = kvh * rep + (gq0_out - tok0 * rep);
        const float inv0 = (l0_s > 0.0f) ? (1.0f / l0_s) : 0.0f;
        float* dst0 = out + ((size_t)tok0 * (size_t)n_head + (size_t)h0) * (size_t)head_dim;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = u * 8 + tig * 2;
            if (d + 1 < head_dim) {
                *reinterpret_cast<float2*>(dst0 + d) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
    }
    if (gq1_out < total_q) {
        const int tok1 = gq1_out / rep;
        const int h1 = kvh * rep + (gq1_out - tok1 * rep);
        const float inv1 = (l1_s > 0.0f) ? (1.0f / l1_s) : 0.0f;
        float* dst1 = out + ((size_t)tok1 * (size_t)n_head + (size_t)h1) * (size_t)head_dim;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = u * 8 + tig * 2;
            if (d + 1 < head_dim) {
                *reinterpret_cast<float2*>(dst1 + d) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}

__global__ void __launch_bounds__(128, 3) k_muse_gqa_prefill_f16(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ positions,
    int pos0,
    float* __restrict__ out,
    int M,
    int n_head,
    int n_kv_head,
    int head_dim,
    int window,
    int ring_slots
) {
    __shared__ __half s_k[8][136];
    __shared__ __half s_v[8][136];
    __shared__ int32_t s_qpos[64];
    __shared__ float s_qpost[64];

    const int kvh = (int)blockIdx.y;
    if (kvh >= n_kv_head || M <= 0 || n_head <= 0 || n_kv_head <= 0
        || head_dim <= 0 || head_dim > 128 || (head_dim & 3) != 0) {
        return;
    }

    const int rep = n_head / n_kv_head;
    const int total_q = M * rep;
    const int q_base = (int)blockIdx.x * 64;
    if (q_base >= total_q) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int n_vec4 = head_dim >> 2;

    const int q_end = min(total_q, q_base + 64);
    const int tok_first = q_base / rep;
    const int tok_last = (q_end - 1) / rep;
    int k_lo_min = 0x7fffffff;
    int k_hi_max = 0;
    for (int tt = tok_first; tt <= tok_last; ++tt) {
        const int qp = (positions != nullptr) ? __ldg(positions + tt) : (pos0 + tt);
        if (qp >= 0) {
            const int lo = (window > 0) ? max(0, qp - window + 1) : 0;
            k_lo_min = min(k_lo_min, lo);
            k_hi_max = max(k_hi_max, qp + 1);
        }
    }

    uint32_t q_hi[16][2];
    float acc[16][4];
    {
        const int gq0 = q_base + warp * 16 + gid;
        const int gq1 = gq0 + 8;
        const int qpos0 = (gq0 < total_q)
            ? ((positions != nullptr) ? __ldg(positions + (gq0 / rep)) : (pos0 + (gq0 / rep)))
            : -1;
        const int qpos1 = (gq1 < total_q)
            ? ((positions != nullptr) ? __ldg(positions + (gq1 / rep)) : (pos0 + (gq1 / rep)))
            : -1;
        const int tok0 = (qpos0 >= 0) ? (gq0 / rep) : 0;
        const int h0 = (qpos0 >= 0) ? (kvh * rep + (gq0 - tok0 * rep)) : 0;
        const int tok1 = (qpos1 >= 0) ? (gq1 / rep) : 0;
        const int h1 = (qpos1 >= 0) ? (kvh * rep + (gq1 - tok1 * rep)) : 0;
        const float* qp0 = q + ((size_t)tok0 * (size_t)n_head + (size_t)h0) * (size_t)head_dim;
        const float* qp1 = q + ((size_t)tok1 * (size_t)n_head + (size_t)h1) * (size_t)head_dim;

        float q0_amax = 0.0f;
        float q1_amax = 0.0f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = u * 8 + tig * 2;
            if (qpos0 >= 0 && d + 1 < head_dim) {
                const float2 qv = __ldg(reinterpret_cast<const float2*>(qp0 + d));
                q0_amax = fmaxf(q0_amax, fmaxf(fabsf(qv.x), fabsf(qv.y)));
            }
            if (qpos1 >= 0 && d + 1 < head_dim) {
                const float2 qv = __ldg(reinterpret_cast<const float2*>(qp1 + d));
                q1_amax = fmaxf(q1_amax, fmaxf(fabsf(qv.x), fabsf(qv.y)));
            }
        }
        q0_amax = fmaxf(q0_amax, __shfl_xor_sync(0xffffffffu, q0_amax, 1));
        q0_amax = fmaxf(q0_amax, __shfl_xor_sync(0xffffffffu, q0_amax, 2));
        q1_amax = fmaxf(q1_amax, __shfl_xor_sync(0xffffffffu, q1_amax, 1));
        q1_amax = fmaxf(q1_amax, __shfl_xor_sync(0xffffffffu, q1_amax, 2));
        const float scale = rsqrtf((float)head_dim);
        const float q0_s = (q0_amax > 0.0f) ? (128.0f / q0_amax) : 0.0f;
        const float q1_s = (q1_amax > 0.0f) ? (128.0f / q1_amax) : 0.0f;
        if (tig == 0) {
            s_qpos[warp * 16 + gid] = qpos0;
            s_qpos[warp * 16 + gid + 8] = qpos1;
            s_qpost[warp * 16 + gid] = (q0_amax * (1.0f / 128.0f)) * scale;
            s_qpost[warp * 16 + gid + 8] = (q1_amax * (1.0f / 128.0f)) * scale;
        }

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = u * 8 + tig * 2;
            if (qpos0 >= 0 && d + 1 < head_dim) {
                const float2 qv = __ldg(reinterpret_cast<const float2*>(qp0 + d));
                q_hi[u][0] = muse_pack_f32x2_to_h2_u32(qv.x * q0_s, qv.y * q0_s);
            } else {
                q_hi[u][0] = 0u;
            }
            if (qpos1 >= 0 && d + 1 < head_dim) {
                const float2 qv = __ldg(reinterpret_cast<const float2*>(qp1 + d));
                q_hi[u][1] = muse_pack_f32x2_to_h2_u32(qv.x * q1_s, qv.y * q1_s);
            } else {
                q_hi[u][1] = 0u;
            }
            acc[u][0] = 0.0f;
            acc[u][1] = 0.0f;
            acc[u][2] = 0.0f;
            acc[u][3] = 0.0f;
        }
    }
    __syncthreads();

    float m0_s = -INFINITY;
    float l0_s = 0.0f;
    float m1_s = -INFINITY;
    float l1_s = 0.0f;

    const float inv_2048 = 1.0f / 2048.0f;
    const uint32_t token_elems = (uint32_t)n_kv_head * (uint32_t)head_dim;

    for (int k0 = k_lo_min; k0 < k_hi_max; k0 += 8) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int u = p * 4 + warp;
            const int kp = k0 + u;
            uint32_t* sk_u = reinterpret_cast<uint32_t*>(s_k[u]);
            uint32_t* sv_u = reinterpret_cast<uint32_t*>(s_v[u]);
            if (kp < k_hi_max && lane < n_vec4) {
                const int slot = (ring_slots > 0) ? (kp % ring_slots) : kp;
                const size_t off = (size_t)slot * token_elems + (size_t)kvh * (size_t)head_dim;
                const uint2 kp_v = __ldg(reinterpret_cast<const uint2*>(k_cache_f16 + off) + lane);
                const uint2 vp_v = __ldg(reinterpret_cast<const uint2*>(v_cache_f16 + off) + lane);
                sk_u[lane * 2 + 0] = kp_v.x;
                sk_u[lane * 2 + 1] = kp_v.y;
                sv_u[lane * 2 + 0] = vp_v.x;
                sv_u[lane * 2 + 1] = vp_v.y;
            } else {
                sk_u[lane * 2 + 0] = 0u;
                sk_u[lane * 2 + 1] = 0u;
                sv_u[lane * 2 + 0] = 0u;
                sv_u[lane * 2 + 1] = 0u;
            }
        }
        __syncthreads();

        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const uint32_t ka = *reinterpret_cast<const uint32_t*>(&s_k[gid][u * 8 + tig * 2]);
            muse_mma1688_f32_f16_sm75(sa0, sa1, sa2, sa3, q_hi[u][0], q_hi[u][1], ka);
        }

        const int kpa0 = k0 + tig * 2;
        const int kpa1 = kpa0 + 1;
        const int qpos0 = s_qpos[warp * 16 + gid];
        const int qpos1 = s_qpos[warp * 16 + gid + 8];
        const float q0_post = s_qpost[warp * 16 + gid];
        const float q1_post = s_qpost[warp * 16 + gid + 8];
        const int lo0 = (window > 0) ? max(0, qpos0 - window + 1) : 0;
        const int lo1 = (window > 0) ? max(0, qpos1 - window + 1) : 0;

        const bool m0_a0 = (qpos0 >= 0) && (kpa0 < k_hi_max) && (kpa0 >= lo0) && (kpa0 <= qpos0);
        const bool m0_a1 = (qpos0 >= 0) && (kpa1 < k_hi_max) && (kpa1 >= lo0) && (kpa1 <= qpos0);
        sa0 = m0_a0 ? (sa0 * q0_post) : -INFINITY;
        sa1 = m0_a1 ? (sa1 * q0_post) : -INFINITY;

        const bool m1_a0 = (qpos1 >= 0) && (kpa0 < k_hi_max) && (kpa0 >= lo1) && (kpa0 <= qpos1);
        const bool m1_a1 = (qpos1 >= 0) && (kpa1 < k_hi_max) && (kpa1 >= lo1) && (kpa1 <= qpos1);
        sa2 = m1_a0 ? (sa2 * q1_post) : -INFINITY;
        sa3 = m1_a1 ? (sa3 * q1_post) : -INFINITY;

        float tm0 = fmaxf(sa0, sa1);
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        const float m0_new = fmaxf(m0_s, tm0);
        const float exp_m0 = (l0_s > 0.0f && m0_new > -1e30f) ? expf(m0_s - m0_new) : 0.0f;
        const float p0a = (m0_a0 && m0_new > -1e30f) ? expf(sa0 - m0_new) : 0.0f;
        const float p1a = (m0_a1 && m0_new > -1e30f) ? expf(sa1 - m0_new) : 0.0f;
        float tl0 = p0a + p1a;
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        l0_s = fmaf(l0_s, exp_m0, tl0);
        m0_s = m0_new;

        float tm1 = fmaxf(sa2, sa3);
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        const float m1_new = fmaxf(m1_s, tm1);
        const float exp_m1 = (l1_s > 0.0f && m1_new > -1e30f) ? expf(m1_s - m1_new) : 0.0f;
        const float p2a = (m1_a0 && m1_new > -1e30f) ? expf(sa2 - m1_new) : 0.0f;
        const float p3a = (m1_a1 && m1_new > -1e30f) ? expf(sa3 - m1_new) : 0.0f;
        float tl1 = p2a + p3a;
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l1_s = fmaf(l1_s, exp_m1, tl1);
        m1_s = m1_new;

        float am0 = fmaxf(p0a, p1a);
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        const float s0 = (am0 > 0.0f) ? (2048.0f / am0) : 0.0f;
        const float p_inv0 = am0 * inv_2048;

        float am1 = fmaxf(p2a, p3a);
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        const float s1 = (am1 > 0.0f) ? (2048.0f / am1) : 0.0f;
        const float p_inv1 = am1 * inv_2048;

        const uint32_t pah0 = muse_pack_f32x2_to_h2_u32(p0a * s0, p1a * s0);
        const uint32_t pah1 = muse_pack_f32x2_to_h2_u32(p2a * s1, p3a * s1);

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int col_v = u * 8 + gid;
            const uint32_t va = muse_pack_h16x2_to_u32(s_v[tig * 2][col_v], s_v[tig * 2 + 1][col_v]);
            float th0 = 0.0f, th1 = 0.0f, th2 = 0.0f, th3 = 0.0f;
            muse_mma1688_f32_f16_sm75(th0, th1, th2, th3, pah0, pah1, va);
            acc[u][0] = fmaf(th0, p_inv0, acc[u][0] * exp_m0);
            acc[u][1] = fmaf(th1, p_inv0, acc[u][1] * exp_m0);
            acc[u][2] = fmaf(th2, p_inv1, acc[u][2] * exp_m1);
            acc[u][3] = fmaf(th3, p_inv1, acc[u][3] * exp_m1);
        }
        __syncthreads();
    }

    const int gq0_out = q_base + warp * 16 + gid;
    const int gq1_out = gq0_out + 8;
    if (gq0_out < total_q) {
        const int tok0 = gq0_out / rep;
        const int h0 = kvh * rep + (gq0_out - tok0 * rep);
        const float inv0 = (l0_s > 0.0f) ? (1.0f / l0_s) : 0.0f;
        float* dst0 = out + ((size_t)tok0 * (size_t)n_head + (size_t)h0) * (size_t)head_dim;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = u * 8 + tig * 2;
            if (d + 1 < head_dim) {
                *reinterpret_cast<float2*>(dst0 + d) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
    }
    if (gq1_out < total_q) {
        const int tok1 = gq1_out / rep;
        const int h1 = kvh * rep + (gq1_out - tok1 * rep);
        const float inv1 = (l1_s > 0.0f) ? (1.0f / l1_s) : 0.0f;
        float* dst1 = out + ((size_t)tok1 * (size_t)n_head + (size_t)h1) * (size_t)head_dim;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = u * 8 + tig * 2;
            if (d + 1 < head_dim) {
                *reinterpret_cast<float2*>(dst1 + d) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}

}
