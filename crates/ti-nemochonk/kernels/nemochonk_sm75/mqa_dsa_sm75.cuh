extern "C" {

__global__ void k_nc_kv_append_f16(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ positions,
    int M,
    int head_dim
) {
    const size_t total = (size_t)M * (size_t)head_dim;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total || head_dim <= 0) {
        return;
    }
    const int t = (int)(idx / (size_t)head_dim);
    const int d = (int)(idx - (size_t)t * (size_t)head_dim);
    const int pos = positions[t];
    if (pos < 0) {
        return;
    }
    const size_t dst_off = (size_t)pos * (size_t)head_dim + (size_t)d;
    k_cache[dst_off] = __float2half_rn(__ldg(k_in + idx));
    if (v_in != nullptr && v_cache != nullptr) {
        v_cache[dst_off] = __float2half_rn(__ldg(v_in + idx));
    }
}

__global__ void k_nc_kv_append_q8_0(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_cache_q8,
    uint8_t* __restrict__ v_cache_q8,
    const int32_t* __restrict__ positions,
    int M,
    int head_dim
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = head_dim >> 5;
    const int blk_idx = (int)blockIdx.x * 4 + wid;
    if (blk_idx >= M * nb || nb <= 0) {
        return;
    }
    const int t = blk_idx / nb;
    const int b = blk_idx - t * nb;
    const int pos = positions[t];
    if (pos < 0) {
        return;
    }
    const size_t row_bytes = (size_t)nb * 34u;
    const size_t src_off = (size_t)t * (size_t)head_dim + (size_t)b * 32u + (size_t)lane;

    {
        const float kv = __ldg(k_in + src_off);
        const float amax = nc_warp_reduce_max(fabsf(kv));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(kv * id);
        q = max(-127, min(127, q));
        uint8_t* dst = k_cache_q8 + (size_t)pos * row_bytes + (size_t)b * 34u;
        if (lane == 0) {
            *reinterpret_cast<__half*>(dst) = __float2half_rn(d);
        }
        dst[2 + lane] = (uint8_t)(int8_t)q;
    }

    if (v_in != nullptr && v_cache_q8 != nullptr) {
        const float vv = __ldg(v_in + src_off);
        const float amax = nc_warp_reduce_max(fabsf(vv));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(vv * id);
        q = max(-127, min(127, q));
        uint8_t* dst = v_cache_q8 + (size_t)pos * row_bytes + (size_t)b * 34u;
        if (lane == 0) {
            *reinterpret_cast<__half*>(dst) = __float2half_rn(d);
        }
        dst[2 + lane] = (uint8_t)(int8_t)q;
    }
}

__global__ void __launch_bounds__(128, 4) k_nc_dsa_indexer_score_f16(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_idx_cache,
    const float* __restrict__ w_proj,
    const int32_t* __restrict__ max_pos,
    float* __restrict__ scores,
    int M,
    int max_n_kv,
    int idx_heads,
    int idx_dim
) {
    __shared__ float s_q[1024];
    __shared__ float s_w[16];

    const int t = (int)blockIdx.y;
    if (t >= M || idx_heads <= 0 || idx_heads > 16 || idx_dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_elems = idx_heads * idx_dim;
    const bool use_smem_q = (q_elems <= 1024);
    const float scale = rsqrtf((float)q_elems);

    if (tid < idx_heads) {
        s_w[tid] = __ldg(w_proj + (size_t)t * (size_t)idx_heads + tid) * scale;
    }
    if (use_smem_q) {
        const float* qt = q_idx + (size_t)t * (size_t)q_elems;
        for (int i = tid; i < q_elems; i += (int)blockDim.x) {
            s_q[i] = __ldg(qt + i);
        }
    }
    __syncthreads();

    const int ik = (int)blockIdx.x * 4 + wid;
    if (ik >= max_n_kv) {
        return;
    }
    if (ik > max_pos[t]) {
        if (lane == 0) {
            scores[(size_t)t * (size_t)max_n_kv + ik] = -INFINITY;
        }
        return;
    }

    const __half* ki = k_idx_cache + (size_t)ik * (size_t)idx_dim;
    float s = 0.0f;

    if (idx_dim == 128 && use_smem_q && ((((uintptr_t)ki) & 7u) == 0u)) {
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(ki) + lane);
        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        const float4* sq4 = reinterpret_cast<const float4*>(s_q);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 qv = sq4[h * 32 + lane];
            const float dp = nc_warp_reduce_sum(
                fmaf(qv.x, k01.x, fmaf(qv.y, k01.y, fmaf(qv.z, k23.x, qv.w * k23.y)))
            );
            if (lane == 0 && dp > 0.0f) {
                s = fmaf(dp, s_w[h], s);
            }
        }
    } else {
        const float* qt = q_idx + (size_t)t * (size_t)q_elems;
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
            for (int d = lane; d < idx_dim; d += 32) {
                const float qv = use_smem_q
                    ? s_q[h * idx_dim + d]
                    : __ldg(qt + (size_t)h * (size_t)idx_dim + d);
                dot = fmaf(qv, __half2float(__ldg(ki + d)), dot);
            }
            const float dp = nc_warp_reduce_sum(dot);
            if (lane == 0 && dp > 0.0f) {
                s = fmaf(dp, s_w[h], s);
            }
        }
    }

    if (lane == 0) {
        scores[(size_t)t * (size_t)max_n_kv + ik] = s;
    }
}

__global__ void __launch_bounds__(128, 4) k_nc_dsa_indexer_score_q8_0(
    const float* __restrict__ q_idx,
    const uint8_t* __restrict__ k_idx_cache_q8,
    const float* __restrict__ w_proj,
    const int32_t* __restrict__ max_pos,
    float* __restrict__ scores,
    int M,
    int max_n_kv,
    int idx_heads,
    int idx_dim
) {
    __shared__ float s_q[1024];
    __shared__ float s_w[16];

    const int t = (int)blockIdx.y;
    if (t >= M || idx_heads <= 0 || idx_heads > 16 || idx_dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_elems = idx_heads * idx_dim;
    const bool use_smem_q = (q_elems <= 1024);
    const float scale = rsqrtf((float)q_elems);

    if (tid < idx_heads) {
        s_w[tid] = __ldg(w_proj + (size_t)t * (size_t)idx_heads + tid) * scale;
    }
    if (use_smem_q) {
        const float* qt = q_idx + (size_t)t * (size_t)q_elems;
        for (int i = tid; i < q_elems; i += (int)blockDim.x) {
            s_q[i] = __ldg(qt + i);
        }
    }
    __syncthreads();

    const int ik = (int)blockIdx.x * 4 + wid;
    if (ik >= max_n_kv) {
        return;
    }
    if (ik > max_pos[t]) {
        if (lane == 0) {
            scores[(size_t)t * (size_t)max_n_kv + ik] = -INFINITY;
        }
        return;
    }

    const int nb = idx_dim >> 5;
    const uint8_t* k_row = k_idx_cache_q8 + (size_t)ik * (size_t)nb * 34u;
    float s = 0.0f;

    if (nb <= 4 && use_smem_q) {
        float k_reg[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const uint8_t* kb = k_row + (size_t)b * 34u;
                const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                k_reg[b] = dk * (float)(int8_t)__ldg(kb + 2 + lane);
            } else {
                k_reg[b] = 0.0f;
            }
        }
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < nb) {
                    dot = fmaf(s_q[h * idx_dim + b * 32 + lane], k_reg[b], dot);
                }
            }
            const float dp = nc_warp_reduce_sum(dot);
            if (lane == 0 && dp > 0.0f) {
                s = fmaf(dp, s_w[h], s);
            }
        }
    } else {
        const float* qt = q_idx + (size_t)t * (size_t)q_elems;
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* kb = k_row + (size_t)b * 34u;
                const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                const float kv = dk * (float)(int8_t)__ldg(kb + 2 + lane);
                const float qv = use_smem_q
                    ? s_q[h * idx_dim + b * 32 + lane]
                    : __ldg(qt + (size_t)h * (size_t)idx_dim + b * 32 + lane);
                dot = fmaf(qv, kv, dot);
            }
            const float dp = nc_warp_reduce_sum(dot);
            if (lane == 0 && dp > 0.0f) {
                s = fmaf(dp, s_w[h], s);
            }
        }
    }

    if (lane == 0) {
        scores[(size_t)t * (size_t)max_n_kv + ik] = s;
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_dsa_topk_select(
    const float* __restrict__ scores,
    const int32_t* __restrict__ max_pos,
    int32_t* __restrict__ topk_out,
    int M,
    int max_n_kv,
    int top_k
) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_gt_off[256];
    __shared__ uint32_t s_eq_off[256];
    __shared__ uint32_t s_prefix_buf[2];
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_total_gt;

    const int t = (int)blockIdx.x;
    if (t >= M || top_k <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int mp = max_pos[t];
    const int nv = min(max(0, mp + 1), max_n_kv);
    int32_t* out = topk_out + (size_t)t * (size_t)top_k;

    if (nv <= top_k) {
        for (int i = tid; i < top_k; i += 256) {
            out[i] = (i < nv) ? i : -1;
        }
        return;
    }

    if (tid == 0) {
        s_prefix_buf[0] = 0u;
        s_rem = (uint32_t)top_k;
    }
    __syncthreads();

    const float* sc = scores + (size_t)t * (size_t)max_n_kv;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        const uint32_t prefix = s_prefix_buf[pass & 1];
        __syncthreads();

        const uint32_t match_mask = (pass == 0) ? 0u : (0xffffffffu << (((4 - pass) * 8) & 31));
        for (int j = tid; j < nv; j += 256) {
            const uint32_t key = nc_f32_to_sortable_u32(__ldg(sc + j));
            if ((key & match_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t cnt = 0u;
            const uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            uint32_t next_rem = rem;
            for (int bucket = 255; bucket >= 0; --bucket) {
                const uint32_t h = s_hist[bucket];
                if (cnt + h >= rem) {
                    chosen = (uint32_t)bucket;
                    next_rem = rem - cnt;
                    break;
                }
                cnt += h;
            }
            s_prefix_buf[(pass + 1) & 1] = prefix | (chosen << shift);
            s_rem = next_rem;
        }
        __syncthreads();
    }

    const uint32_t pivot = s_prefix_buf[0];
    const int chunk = (nv + 255) >> 8;
    const int j0 = tid * chunk;
    const int j1 = min(nv, j0 + chunk);

    uint32_t my_gt = 0u;
    uint32_t my_eq = 0u;
    for (int j = j0; j < j1; ++j) {
        const uint32_t key = nc_f32_to_sortable_u32(__ldg(sc + j));
        if (key > pivot) {
            ++my_gt;
        } else if (key == pivot) {
            ++my_eq;
        }
    }
    s_gt_off[tid] = my_gt;
    s_eq_off[tid] = my_eq;
    __syncthreads();

    if (tid == 0) {
        uint32_t sum_gt = 0u;
        uint32_t sum_eq = 0u;
        for (int i = 0; i < 256; ++i) {
            const uint32_t cg = s_gt_off[i];
            const uint32_t ce = s_eq_off[i];
            s_gt_off[i] = sum_gt;
            s_eq_off[i] = sum_eq;
            sum_gt += cg;
            sum_eq += ce;
        }
        s_total_gt = sum_gt;
    }
    __syncthreads();

    const uint32_t total_gt = s_total_gt;
    uint32_t g_pos = s_gt_off[tid];
    uint32_t e_pos = s_eq_off[tid];
    const uint32_t rem_ties = (total_gt < (uint32_t)top_k) ? ((uint32_t)top_k - total_gt) : 0u;

    for (int j = j0; j < j1; ++j) {
        const uint32_t key = nc_f32_to_sortable_u32(__ldg(sc + j));
        if (key > pivot) {
            if (g_pos < (uint32_t)top_k) {
                out[g_pos] = j;
            }
            ++g_pos;
        } else if (key == pivot) {
            if (e_pos < rem_ties) {
                out[total_gt + e_pos] = j;
            }
            ++e_pos;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_mqa_attn_f16(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ max_pos,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M,
    int n_head,
    int head_dim,
    int top_k,
    int n_splits
) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];

    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    if (h >= n_head || t >= M || sp >= n_splits || head_dim <= 0 || head_dim > 256) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float)head_dim);
    const int mp = max_pos[t];
    const int n_kv = max(0, mp + 1);
    const bool use_sparse = (topk_ids != nullptr && top_k > 0 && n_kv > top_k);
    const int total_items = use_sparse ? top_k : n_kv;
    const int32_t* tk_row = use_sparse ? (topk_ids + (size_t)t * (size_t)top_k) : nullptr;

    const int items_per_split = (total_items + n_splits - 1) / n_splits;
    const int i_begin = sp * items_per_split;
    const int i_end = min(total_items, i_begin + items_per_split);

    const float* qh = q + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;

    float m_w = -INFINITY;
    float l_w = 0.0f;

    if (head_dim == 256 && ((((uintptr_t)qh | (uintptr_t)k_cache | (uintptr_t)v_cache) & 15u) == 0u)) {
        const float4 q0 = __ldg(reinterpret_cast<const float4*>(qh) + lane * 2 + 0);
        const float4 q1 = __ldg(reinterpret_cast<const float4*>(qh) + lane * 2 + 1);
        float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int idx = i_begin + wid; idx < i_end; idx += 8) {
            const int kv_pos = use_sparse ? tk_row[idx] : idx;
            if (kv_pos < 0 || kv_pos > mp) {
                continue;
            }
            const uint4 kpack = __ldg(
                reinterpret_cast<const uint4*>(k_cache + (size_t)kv_pos * 256u) + lane
            );
            const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.x));
            const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.y));
            const float2 k45 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.z));
            const float2 k67 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.w));

            float dot = fmaf(q0.x, k01.x, fmaf(q0.y, k01.y, fmaf(q0.z, k23.x, q0.w * k23.y)));
            dot = fmaf(q1.x, k45.x, fmaf(q1.y, k45.y, fmaf(q1.z, k67.x, fmaf(q1.w, k67.y, dot))));
            const float score = nc_warp_reduce_sum_all(dot) * scale;

            const uint4 vpack = __ldg(
                reinterpret_cast<const uint4*>(v_cache + (size_t)kv_pos * 256u) + lane
            );
            const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.x));
            const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.y));
            const float2 v45 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.z));
            const float2 v67 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.w));

            if (l_w == 0.0f) {
                m_w = score;
                l_w = 1.0f;
                o0 = make_float4(v01.x, v01.y, v23.x, v23.y);
                o1 = make_float4(v45.x, v45.y, v67.x, v67.y);
            } else {
                const float m_new = fmaxf(m_w, score);
                const float alpha = expf(m_w - m_new);
                const float p = expf(score - m_new);
                l_w = fmaf(l_w, alpha, p);
                m_w = m_new;
                o0.x = fmaf(o0.x, alpha, p * v01.x);
                o0.y = fmaf(o0.y, alpha, p * v01.y);
                o0.z = fmaf(o0.z, alpha, p * v23.x);
                o0.w = fmaf(o0.w, alpha, p * v23.y);
                o1.x = fmaf(o1.x, alpha, p * v45.x);
                o1.y = fmaf(o1.y, alpha, p * v45.y);
                o1.z = fmaf(o1.z, alpha, p * v67.x);
                o1.w = fmaf(o1.w, alpha, p * v67.y);
            }
        }

        const int d0 = lane * 8;
        s_o[wid][d0 + 0] = o0.x;
        s_o[wid][d0 + 1] = o0.y;
        s_o[wid][d0 + 2] = o0.z;
        s_o[wid][d0 + 3] = o0.w;
        s_o[wid][d0 + 4] = o1.x;
        s_o[wid][d0 + 5] = o1.y;
        s_o[wid][d0 + 6] = o1.z;
        s_o[wid][d0 + 7] = o1.w;
    } else {
        float q_reg[8];
        float o_reg[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d = b * 32 + lane;
            q_reg[b] = (d < head_dim) ? __ldg(qh + d) : 0.0f;
            o_reg[b] = 0.0f;
        }

        for (int idx = i_begin + wid; idx < i_end; idx += 8) {
            const int kv_pos = use_sparse ? tk_row[idx] : idx;
            if (kv_pos < 0 || kv_pos > mp) {
                continue;
            }
            const __half* kr = k_cache + (size_t)kv_pos * (size_t)head_dim;
            const __half* vr = v_cache + (size_t)kv_pos * (size_t)head_dim;
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int d = b * 32 + lane;
                if (d < head_dim) {
                    dot = fmaf(q_reg[b], __half2float(__ldg(kr + d)), dot);
                }
            }
            const float score = nc_warp_reduce_sum_all(dot) * scale;
            if (l_w == 0.0f) {
                m_w = score;
                l_w = 1.0f;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int d = b * 32 + lane;
                    if (d < head_dim) {
                        o_reg[b] = __half2float(__ldg(vr + d));
                    }
                }
            } else {
                const float m_new = fmaxf(m_w, score);
                const float alpha = expf(m_w - m_new);
                const float p = expf(score - m_new);
                l_w = fmaf(l_w, alpha, p);
                m_w = m_new;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int d = b * 32 + lane;
                    if (d < head_dim) {
                        o_reg[b] = fmaf(o_reg[b], alpha, p * __half2float(__ldg(vr + d)));
                    }
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d = b * 32 + lane;
            if (d < head_dim) {
                s_o[wid][d] = o_reg[b];
            }
        }
    }

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    __syncthreads();

    if (tid < head_dim) {
        float m_all = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                m_all = fmaxf(m_all, s_m[w]);
            }
        }
        float l_all = 0.0f;
        float o_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float ws = expf(s_m[w] - m_all);
                l_all = fmaf(s_l[w], ws, l_all);
                o_all = fmaf(s_o[w][tid], ws, o_all);
            }
        }

        const size_t th = (size_t)t * (size_t)n_head + (size_t)h;
        if (n_splits == 1) {
            const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            out[th * (size_t)head_dim + tid] = o_all * inv;
        } else {
            const size_t p_idx = th * (size_t)n_splits + (size_t)sp;
            if (tid == 0) {
                part_m[p_idx] = m_all;
                part_l[p_idx] = l_all;
            }
            part_o[p_idx * (size_t)head_dim + tid] = o_all;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_mqa_attn_q8_0(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    const int32_t* __restrict__ max_pos,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M,
    int n_head,
    int head_dim,
    int top_k,
    int n_splits
) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];

    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    if (h >= n_head || t >= M || sp >= n_splits || head_dim <= 0 || head_dim > 256 || (head_dim & 31) != 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nb = head_dim >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const float scale = rsqrtf((float)head_dim);
    const int mp = max_pos[t];
    const int n_kv = max(0, mp + 1);
    const bool use_sparse = (topk_ids != nullptr && top_k > 0 && n_kv > top_k);
    const int total_items = use_sparse ? top_k : n_kv;
    const int32_t* tk_row = use_sparse ? (topk_ids + (size_t)t * (size_t)top_k) : nullptr;

    const int items_per_split = (total_items + n_splits - 1) / n_splits;
    const int i_begin = sp * items_per_split;
    const int i_end = min(total_items, i_begin + items_per_split);

    const float* qh = q + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    float q_reg[8];
    float o_reg[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        q_reg[b] = (b < nb) ? __ldg(qh + b * 32 + lane) : 0.0f;
        o_reg[b] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int idx = i_begin + wid; idx < i_end; idx += 8) {
        const int kv_pos = use_sparse ? tk_row[idx] : idx;
        if (kv_pos < 0 || kv_pos > mp) {
            continue;
        }
        const uint8_t* kr = k_cache_q8 + (size_t)kv_pos * row_bytes;
        const uint8_t* vr = v_cache_q8 + (size_t)kv_pos * row_bytes;
        float dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < nb) {
                const uint8_t* kb = kr + (size_t)b * 34u;
                const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                const float kv = dk * (float)(int8_t)__ldg(kb + 2 + lane);
                dot = fmaf(q_reg[b], kv, dot);
            }
        }
        const float score = nc_warp_reduce_sum_all(dot) * scale;

        if (l_w == 0.0f) {
            m_w = score;
            l_w = 1.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < nb) {
                    const uint8_t* vb = vr + (size_t)b * 34u;
                    const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vb)));
                    o_reg[b] = dv * (float)(int8_t)__ldg(vb + 2 + lane);
                }
            }
        } else {
            const float m_new = fmaxf(m_w, score);
            const float alpha = expf(m_w - m_new);
            const float p = expf(score - m_new);
            l_w = fmaf(l_w, alpha, p);
            m_w = m_new;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < nb) {
                    const uint8_t* vb = vr + (size_t)b * 34u;
                    const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vb)));
                    const float vv = dv * (float)(int8_t)__ldg(vb + 2 + lane);
                    o_reg[b] = fmaf(o_reg[b], alpha, p * vv);
                }
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < nb) {
            s_o[wid][b * 32 + lane] = o_reg[b];
        }
    }
    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    __syncthreads();

    if (tid < head_dim) {
        float m_all = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                m_all = fmaxf(m_all, s_m[w]);
            }
        }
        float l_all = 0.0f;
        float o_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float ws = expf(s_m[w] - m_all);
                l_all = fmaf(s_l[w], ws, l_all);
                o_all = fmaf(s_o[w][tid], ws, o_all);
            }
        }

        const size_t th = (size_t)t * (size_t)n_head + (size_t)h;
        if (n_splits == 1) {
            const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            out[th * (size_t)head_dim + tid] = o_all * inv;
        } else {
            const size_t p_idx = th * (size_t)n_splits + (size_t)sp;
            if (tid == 0) {
                part_m[p_idx] = m_all;
                part_l[p_idx] = l_all;
            }
            part_o[p_idx * (size_t)head_dim + tid] = o_all;
        }
    }
}

__global__ void k_nc_mqa_splitk_combine(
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

__global__ void k_nc_kv_append_f16_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ k_cache_ptrs,
    const uint64_t* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ positions,
    int M,
    int head_dim
) {
    const size_t total = (size_t)M * (size_t)head_dim;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total || head_dim <= 0) {
        return;
    }
    const int t = (int)(idx / (size_t)head_dim);
    const int d = (int)(idx - (size_t)t * (size_t)head_dim);
    const int pos = positions[t];
    if (pos < 0) {
        return;
    }
    const size_t dst_off = (size_t)pos * (size_t)head_dim + (size_t)d;
    __half* kc = reinterpret_cast<__half*>(k_cache_ptrs[t]);
    kc[dst_off] = __float2half_rn(nc_clamp_f16_range(__ldg(k_in + idx)));
    if (v_in != nullptr && v_cache_ptrs != nullptr) {
        const uint64_t vp = v_cache_ptrs[t];
        if (vp != 0u) {
            __half* vc = reinterpret_cast<__half*>(vp);
            vc[dst_off] = __float2half_rn(nc_clamp_f16_range(__ldg(v_in + idx)));
        }
    }
}

__global__ void k_nc_kv_append_q8_0_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ k_cache_ptrs,
    const uint64_t* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ positions,
    int M,
    int head_dim
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = head_dim >> 5;
    const int blk_idx = (int)blockIdx.x * 4 + wid;
    if (blk_idx >= M * nb || nb <= 0) {
        return;
    }
    const int t = blk_idx / nb;
    const int b = blk_idx - t * nb;
    const int pos = positions[t];
    if (pos < 0) {
        return;
    }
    const size_t row_bytes = (size_t)nb * 34u;
    const size_t src_off = (size_t)t * (size_t)head_dim + (size_t)b * 32u + (size_t)lane;

    {
        uint8_t* kc = reinterpret_cast<uint8_t*>(k_cache_ptrs[t]);
        const float kv = __ldg(k_in + src_off);
        const float amax = nc_warp_reduce_max(fabsf(kv));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(kv * id);
        q = max(-127, min(127, q));
        uint8_t* dst = kc + (size_t)pos * row_bytes + (size_t)b * 34u;
        if (lane == 0) {
            *reinterpret_cast<__half*>(dst) = __float2half_rn(d);
        }
        dst[2 + lane] = (uint8_t)(int8_t)q;
    }

    if (v_in != nullptr && v_cache_ptrs != nullptr) {
        const uint64_t vp = v_cache_ptrs[t];
        if (vp != 0u) {
            uint8_t* vc = reinterpret_cast<uint8_t*>(vp);
            const float vv = __ldg(v_in + src_off);
            const float amax = nc_warp_reduce_max(fabsf(vv));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(vv * id);
            q = max(-127, min(127, q));
            uint8_t* dst = vc + (size_t)pos * row_bytes + (size_t)b * 34u;
            if (lane == 0) {
                *reinterpret_cast<__half*>(dst) = __float2half_rn(d);
            }
            dst[2 + lane] = (uint8_t)(int8_t)q;
        }
    }
}

__global__ void __launch_bounds__(128, 2) k_nc_dsa_indexer_score_f16_tiled(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_idx_cache,
    const float* __restrict__ w_proj,
    const int32_t* __restrict__ max_pos,
    float* __restrict__ scores,
    int M,
    int max_n_kv,
    int idx_heads,
    int idx_dim,
    int m_tile
) {
    __shared__ float s_q[4096];
    __shared__ float s_w[8][16];
    __shared__ int32_t s_mp[8];

    const int t0 = (int)blockIdx.y * m_tile;
    const int q_elems = idx_heads * idx_dim;
    if (t0 >= M || idx_heads <= 0 || idx_heads > 16 || idx_dim <= 0 || m_tile <= 0 || m_tile > 8 || m_tile * q_elems > 4096) {
        return;
    }
    const int m_cnt = min(m_tile, M - t0);
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float)q_elems);

    if (tid < m_cnt) {
        s_mp[tid] = __ldg(max_pos + t0 + tid);
    }
    const int w_tot = m_cnt * idx_heads;
    for (int i = tid; i < w_tot; i += 128) {
        const int tm = i / idx_heads;
        const int h = i - tm * idx_heads;
        s_w[tm][h] = __ldg(w_proj + (size_t)(t0 + tm) * (size_t)idx_heads + h) * scale;
    }
    const int q_tot = m_cnt * q_elems;
    const float* q_base = q_idx + (size_t)t0 * (size_t)q_elems;
    for (int i = tid; i < q_tot; i += 128) {
        s_q[i] = __ldg(q_base + i);
    }
    __syncthreads();

    const int ik = (int)blockIdx.x * 4 + wid;
    if (ik >= max_n_kv) {
        return;
    }

    int max_mp = -1;
    for (int tm = 0; tm < m_cnt; ++tm) {
        max_mp = max(max_mp, s_mp[tm]);
    }
    if (ik > max_mp) {
        if (lane == 0) {
            for (int tm = 0; tm < m_cnt; ++tm) {
                scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = -INFINITY;
            }
        }
        return;
    }

    const __half* ki = k_idx_cache + (size_t)ik * (size_t)idx_dim;
    if (idx_dim == 128 && ((((uintptr_t)ki) & 7u) == 0u)) {
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(ki) + lane);
        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        for (int tm = 0; tm < m_cnt; ++tm) {
            if (ik > s_mp[tm]) {
                if (lane == 0) {
                    scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = -INFINITY;
                }
                continue;
            }
            const float4* sq4 = reinterpret_cast<const float4*>(s_q + (size_t)tm * (size_t)q_elems);
            float s = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                const float4 qv = sq4[h * 32 + lane];
                const float dp = nc_warp_reduce_sum(
                    fmaf(qv.x, k01.x, fmaf(qv.y, k01.y, fmaf(qv.z, k23.x, qv.w * k23.y)))
                );
                if (lane == 0 && dp > 0.0f) {
                    s = fmaf(dp, s_w[tm][h], s);
                }
            }
            if (lane == 0) {
                scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = s;
            }
        }
    } else {
        for (int tm = 0; tm < m_cnt; ++tm) {
            if (ik > s_mp[tm]) {
                if (lane == 0) {
                    scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = -INFINITY;
                }
                continue;
            }
            const float* sqt = s_q + (size_t)tm * (size_t)q_elems;
            float s = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                float dot = 0.0f;
                for (int d = lane; d < idx_dim; d += 32) {
                    dot = fmaf(sqt[h * idx_dim + d], __half2float(__ldg(ki + d)), dot);
                }
                const float dp = nc_warp_reduce_sum(dot);
                if (lane == 0 && dp > 0.0f) {
                    s = fmaf(dp, s_w[tm][h], s);
                }
            }
            if (lane == 0) {
                scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = s;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 2) k_nc_dsa_indexer_score_q8_0_tiled(
    const float* __restrict__ q_idx,
    const uint8_t* __restrict__ k_idx_cache_q8,
    const float* __restrict__ w_proj,
    const int32_t* __restrict__ max_pos,
    float* __restrict__ scores,
    int M,
    int max_n_kv,
    int idx_heads,
    int idx_dim,
    int m_tile
) {
    __shared__ float s_q[4096];
    __shared__ float s_w[8][16];
    __shared__ int32_t s_mp[8];

    const int t0 = (int)blockIdx.y * m_tile;
    const int q_elems = idx_heads * idx_dim;
    if (t0 >= M || idx_heads <= 0 || idx_heads > 16 || idx_dim <= 0 || (idx_dim & 31) != 0 || m_tile <= 0 || m_tile > 8 || m_tile * q_elems > 4096) {
        return;
    }
    const int m_cnt = min(m_tile, M - t0);
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float)q_elems);

    if (tid < m_cnt) {
        s_mp[tid] = __ldg(max_pos + t0 + tid);
    }
    const int w_tot = m_cnt * idx_heads;
    for (int i = tid; i < w_tot; i += 128) {
        const int tm = i / idx_heads;
        const int h = i - tm * idx_heads;
        s_w[tm][h] = __ldg(w_proj + (size_t)(t0 + tm) * (size_t)idx_heads + h) * scale;
    }
    const int q_tot = m_cnt * q_elems;
    const float* q_base = q_idx + (size_t)t0 * (size_t)q_elems;
    for (int i = tid; i < q_tot; i += 128) {
        s_q[i] = __ldg(q_base + i);
    }
    __syncthreads();

    const int ik = (int)blockIdx.x * 4 + wid;
    if (ik >= max_n_kv) {
        return;
    }

    int max_mp = -1;
    for (int tm = 0; tm < m_cnt; ++tm) {
        max_mp = max(max_mp, s_mp[tm]);
    }
    if (ik > max_mp) {
        if (lane == 0) {
            for (int tm = 0; tm < m_cnt; ++tm) {
                scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = -INFINITY;
            }
        }
        return;
    }

    const int nb = idx_dim >> 5;
    const uint8_t* k_row = k_idx_cache_q8 + (size_t)ik * (size_t)nb * 34u;
    if (nb <= 4) {
        float k_reg[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const uint8_t* kb = k_row + (size_t)b * 34u;
                const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                k_reg[b] = dk * (float)(int8_t)__ldg(kb + 2 + lane);
            } else {
                k_reg[b] = 0.0f;
            }
        }
        for (int tm = 0; tm < m_cnt; ++tm) {
            if (ik > s_mp[tm]) {
                if (lane == 0) {
                    scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = -INFINITY;
                }
                continue;
            }
            const float* sqt = s_q + (size_t)tm * (size_t)q_elems;
            float s = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                float dot = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < nb) {
                        dot = fmaf(sqt[h * idx_dim + b * 32 + lane], k_reg[b], dot);
                    }
                }
                const float dp = nc_warp_reduce_sum(dot);
                if (lane == 0 && dp > 0.0f) {
                    s = fmaf(dp, s_w[tm][h], s);
                }
            }
            if (lane == 0) {
                scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = s;
            }
        }
    } else {
        for (int tm = 0; tm < m_cnt; ++tm) {
            if (ik > s_mp[tm]) {
                if (lane == 0) {
                    scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = -INFINITY;
                }
                continue;
            }
            const float* sqt = s_q + (size_t)tm * (size_t)q_elems;
            float s = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                float dot = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* kb = k_row + (size_t)b * 34u;
                    const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                    const float kv = dk * (float)(int8_t)__ldg(kb + 2 + lane);
                    dot = fmaf(sqt[h * idx_dim + b * 32 + lane], kv, dot);
                }
                const float dp = nc_warp_reduce_sum(dot);
                if (lane == 0 && dp > 0.0f) {
                    s = fmaf(dp, s_w[tm][h], s);
                }
            }
            if (lane == 0) {
                scores[(size_t)(t0 + tm) * (size_t)max_n_kv + ik] = s;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_nc_dsa_indexer_score_f16_batched(
    const float* __restrict__ q_idx,
    const uint64_t* __restrict__ k_idx_cache_ptrs,
    const float* __restrict__ w_proj,
    const int32_t* __restrict__ max_pos,
    float* __restrict__ scores,
    int M,
    int max_n_kv,
    int idx_heads,
    int idx_dim
) {
    __shared__ float s_q[1024];
    __shared__ float s_w[16];

    const int t = (int)blockIdx.y;
    if (t >= M || idx_heads <= 0 || idx_heads > 16 || idx_dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_elems = idx_heads * idx_dim;
    const bool use_smem_q = (q_elems <= 1024);
    const float scale = rsqrtf((float)q_elems);

    if (tid < idx_heads) {
        s_w[tid] = __ldg(w_proj + (size_t)t * (size_t)idx_heads + tid) * scale;
    }
    if (use_smem_q) {
        const float* qt = q_idx + (size_t)t * (size_t)q_elems;
        for (int i = tid; i < q_elems; i += (int)blockDim.x) {
            s_q[i] = __ldg(qt + i);
        }
    }
    __syncthreads();

    const int ik = (int)blockIdx.x * 4 + wid;
    if (ik >= max_n_kv) {
        return;
    }
    if (ik > max_pos[t]) {
        if (lane == 0) {
            scores[(size_t)t * (size_t)max_n_kv + ik] = -INFINITY;
        }
        return;
    }

    const __half* k_idx_cache = reinterpret_cast<const __half*>(k_idx_cache_ptrs[t]);
    const __half* ki = k_idx_cache + (size_t)ik * (size_t)idx_dim;
    float s = 0.0f;

    if (idx_dim == 128 && use_smem_q && ((((uintptr_t)ki) & 7u) == 0u)) {
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(ki) + lane);
        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        const float4* sq4 = reinterpret_cast<const float4*>(s_q);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 qv = sq4[h * 32 + lane];
            const float dp = nc_warp_reduce_sum(
                fmaf(qv.x, k01.x, fmaf(qv.y, k01.y, fmaf(qv.z, k23.x, qv.w * k23.y)))
            );
            if (lane == 0 && dp > 0.0f) {
                s = fmaf(dp, s_w[h], s);
            }
        }
    } else {
        const float* qt = q_idx + (size_t)t * (size_t)q_elems;
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
            for (int d = lane; d < idx_dim; d += 32) {
                const float qv = use_smem_q
                    ? s_q[h * idx_dim + d]
                    : __ldg(qt + (size_t)h * (size_t)idx_dim + d);
                dot = fmaf(qv, __half2float(__ldg(ki + d)), dot);
            }
            const float dp = nc_warp_reduce_sum(dot);
            if (lane == 0 && dp > 0.0f) {
                s = fmaf(dp, s_w[h], s);
            }
        }
    }

    if (lane == 0) {
        scores[(size_t)t * (size_t)max_n_kv + ik] = s;
    }
}

__global__ void __launch_bounds__(128, 4) k_nc_dsa_indexer_score_q8_0_batched(
    const float* __restrict__ q_idx,
    const uint64_t* __restrict__ k_idx_cache_ptrs,
    const float* __restrict__ w_proj,
    const int32_t* __restrict__ max_pos,
    float* __restrict__ scores,
    int M,
    int max_n_kv,
    int idx_heads,
    int idx_dim
) {
    __shared__ float s_q[1024];
    __shared__ float s_w[16];

    const int t = (int)blockIdx.y;
    if (t >= M || idx_heads <= 0 || idx_heads > 16 || idx_dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_elems = idx_heads * idx_dim;
    const bool use_smem_q = (q_elems <= 1024);
    const float scale = rsqrtf((float)q_elems);

    if (tid < idx_heads) {
        s_w[tid] = __ldg(w_proj + (size_t)t * (size_t)idx_heads + tid) * scale;
    }
    if (use_smem_q) {
        const float* qt = q_idx + (size_t)t * (size_t)q_elems;
        for (int i = tid; i < q_elems; i += (int)blockDim.x) {
            s_q[i] = __ldg(qt + i);
        }
    }
    __syncthreads();

    const int ik = (int)blockIdx.x * 4 + wid;
    if (ik >= max_n_kv) {
        return;
    }
    if (ik > max_pos[t]) {
        if (lane == 0) {
            scores[(size_t)t * (size_t)max_n_kv + ik] = -INFINITY;
        }
        return;
    }

    const uint8_t* k_idx_cache_q8 = reinterpret_cast<const uint8_t*>(k_idx_cache_ptrs[t]);
    const int nb = idx_dim >> 5;
    const uint8_t* k_row = k_idx_cache_q8 + (size_t)ik * (size_t)nb * 34u;
    float s = 0.0f;

    if (nb <= 4 && use_smem_q) {
        float k_reg[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const uint8_t* kb = k_row + (size_t)b * 34u;
                const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                k_reg[b] = dk * (float)(int8_t)__ldg(kb + 2 + lane);
            } else {
                k_reg[b] = 0.0f;
            }
        }
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < nb) {
                    dot = fmaf(s_q[h * idx_dim + b * 32 + lane], k_reg[b], dot);
                }
            }
            const float dp = nc_warp_reduce_sum(dot);
            if (lane == 0 && dp > 0.0f) {
                s = fmaf(dp, s_w[h], s);
            }
        }
    } else {
        const float* qt = q_idx + (size_t)t * (size_t)q_elems;
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* kb = k_row + (size_t)b * 34u;
                const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                const float kv = dk * (float)(int8_t)__ldg(kb + 2 + lane);
                const float qv = use_smem_q
                    ? s_q[h * idx_dim + b * 32 + lane]
                    : __ldg(qt + (size_t)h * (size_t)idx_dim + b * 32 + lane);
                dot = fmaf(qv, kv, dot);
            }
            const float dp = nc_warp_reduce_sum(dot);
            if (lane == 0 && dp > 0.0f) {
                s = fmaf(dp, s_w[h], s);
            }
        }
    }

    if (lane == 0) {
        scores[(size_t)t * (size_t)max_n_kv + ik] = s;
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_mqa_attn_f16_mh8(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const uint64_t* __restrict__ k_cache_ptrs,
    const uint64_t* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ max_pos,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M,
    int n_head,
    int top_k,
    int n_splits
) {
    __shared__ uint4 s_k[8][32];
    __shared__ uint4 s_v[8][32];
    __shared__ int32_t s_valid[8];

    const int t = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = (int)blockIdx.x * 8 + wid;
    if (t >= M || sp >= n_splits || n_splits <= 0) {
        return;
    }
    const bool h_valid = (h < n_head);
    const __half* kc = (k_cache_ptrs != nullptr)
        ? reinterpret_cast<const __half*>(k_cache_ptrs[t])
        : k_cache;
    const __half* vc = (v_cache_ptrs != nullptr)
        ? reinterpret_cast<const __half*>(v_cache_ptrs[t])
        : v_cache;
    const int mp = max_pos[t];
    const int n_kv = max(0, mp + 1);
    const bool use_sparse = (topk_ids != nullptr && top_k > 0 && n_kv > top_k);
    const int total_items = use_sparse ? top_k : n_kv;
    const int32_t* tk_row = use_sparse ? (topk_ids + (size_t)t * (size_t)top_k) : nullptr;

    const int items_per_split = (total_items + n_splits - 1) / n_splits;
    const int i_begin = sp * items_per_split;
    const int i_end = min(total_items, i_begin + items_per_split);

    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h_valid) {
        const float* qh = q + ((size_t)t * (size_t)n_head + (size_t)h) * 256u;
        q0 = __ldg(reinterpret_cast<const float4*>(qh) + lane * 2 + 0);
        q1 = __ldg(reinterpret_cast<const float4*>(qh) + lane * 2 + 1);
    }

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_w = -INFINITY;
    float l_w = 0.0f;
    const float scale = 0.0625f;

    for (int base = i_begin; base < i_end; base += 8) {
        const int idx = base + wid;
        int kv_pos = -1;
        if (idx < i_end) {
            const int p = use_sparse ? __ldg(tk_row + idx) : idx;
            if (p >= 0 && p <= mp) {
                kv_pos = p;
            }
        }
        if (lane == 0) {
            s_valid[wid] = (kv_pos >= 0) ? 1 : 0;
        }
        if (kv_pos >= 0) {
            s_k[wid][lane] = __ldg(reinterpret_cast<const uint4*>(kc + (size_t)kv_pos * 256u) + lane);
            s_v[wid][lane] = __ldg(reinterpret_cast<const uint4*>(vc + (size_t)kv_pos * 256u) + lane);
        }
        __syncthreads();

        if (h_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (s_valid[u] != 0) {
                    const uint4 kpack = s_k[u][lane];
                    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.x));
                    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.y));
                    const float2 k45 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.z));
                    const float2 k67 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.w));

                    float dot = fmaf(q0.x, k01.x, fmaf(q0.y, k01.y, fmaf(q0.z, k23.x, q0.w * k23.y)));
                    dot = fmaf(q1.x, k45.x, fmaf(q1.y, k45.y, fmaf(q1.z, k67.x, fmaf(q1.w, k67.y, dot))));
                    const float score = nc_warp_reduce_sum_all(dot) * scale;

                    const uint4 vpack = s_v[u][lane];
                    const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.x));
                    const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.y));
                    const float2 v45 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.z));
                    const float2 v67 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.w));

                    if (l_w == 0.0f) {
                        m_w = score;
                        l_w = 1.0f;
                        o0 = make_float4(v01.x, v01.y, v23.x, v23.y);
                        o1 = make_float4(v45.x, v45.y, v67.x, v67.y);
                    } else {
                        const float m_new = fmaxf(m_w, score);
                        const float alpha = expf(m_w - m_new);
                        const float p = expf(score - m_new);
                        l_w = fmaf(l_w, alpha, p);
                        m_w = m_new;
                        o0.x = fmaf(o0.x, alpha, p * v01.x);
                        o0.y = fmaf(o0.y, alpha, p * v01.y);
                        o0.z = fmaf(o0.z, alpha, p * v23.x);
                        o0.w = fmaf(o0.w, alpha, p * v23.y);
                        o1.x = fmaf(o1.x, alpha, p * v45.x);
                        o1.y = fmaf(o1.y, alpha, p * v45.y);
                        o1.z = fmaf(o1.z, alpha, p * v67.x);
                        o1.w = fmaf(o1.w, alpha, p * v67.y);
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
            float4* o_dst = reinterpret_cast<float4*>(out + th * 256u);
            o_dst[lane * 2 + 0] = make_float4(o0.x * inv, o0.y * inv, o0.z * inv, o0.w * inv);
            o_dst[lane * 2 + 1] = make_float4(o1.x * inv, o1.y * inv, o1.z * inv, o1.w * inv);
        } else {
            const size_t p_idx = th * (size_t)n_splits + (size_t)sp;
            if (lane == 0) {
                part_m[p_idx] = m_w;
                part_l[p_idx] = l_w;
            }
            float4* po_dst = reinterpret_cast<float4*>(part_o + p_idx * 256u);
            po_dst[lane * 2 + 0] = o0;
            po_dst[lane * 2 + 1] = o1;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_mqa_attn_q8_0_mh8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    const uint64_t* __restrict__ k_cache_ptrs,
    const uint64_t* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ max_pos,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M,
    int n_head,
    int top_k,
    int n_splits
) {
    __shared__ float s_dk[8][8];
    __shared__ int8_t s_kq[8][256];
    __shared__ float s_dv[8][8];
    __shared__ int8_t s_vq[8][256];
    __shared__ int32_t s_valid[8];

    const int t = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = (int)blockIdx.x * 8 + wid;
    if (t >= M || sp >= n_splits || n_splits <= 0) {
        return;
    }
    const bool h_valid = (h < n_head);
    const uint8_t* kc = (k_cache_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(k_cache_ptrs[t])
        : k_cache_q8;
    const uint8_t* vc = (v_cache_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(v_cache_ptrs[t])
        : v_cache_q8;
    const int mp = max_pos[t];
    const int n_kv = max(0, mp + 1);
    const bool use_sparse = (topk_ids != nullptr && top_k > 0 && n_kv > top_k);
    const int total_items = use_sparse ? top_k : n_kv;
    const int32_t* tk_row = use_sparse ? (topk_ids + (size_t)t * (size_t)top_k) : nullptr;

    const int items_per_split = (total_items + n_splits - 1) / n_splits;
    const int i_begin = sp * items_per_split;
    const int i_end = min(total_items, i_begin + items_per_split);

    float q_reg[8];
    float o_reg[8];
    const float* qh = q + ((size_t)t * (size_t)n_head + (size_t)h) * 256u;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        q_reg[b] = h_valid ? __ldg(qh + b * 32 + lane) : 0.0f;
        o_reg[b] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    const float scale = 0.0625f;
    const size_t row_bytes = 8u * 34u;

    for (int base = i_begin; base < i_end; base += 8) {
        const int idx = base + wid;
        int kv_pos = -1;
        if (idx < i_end) {
            const int p = use_sparse ? __ldg(tk_row + idx) : idx;
            if (p >= 0 && p <= mp) {
                kv_pos = p;
            }
        }
        if (lane == 0) {
            s_valid[wid] = (kv_pos >= 0) ? 1 : 0;
        }
        if (kv_pos >= 0) {
            const uint8_t* kr = kc + (size_t)kv_pos * row_bytes;
            const uint8_t* vr = vc + (size_t)kv_pos * row_bytes;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint8_t* kb = kr + (size_t)b * 34u;
                const uint8_t* vb = vr + (size_t)b * 34u;
                if (lane == 0) {
                    s_dk[wid][b] = __half2float(__ldg(reinterpret_cast<const __half*>(kb)));
                    s_dv[wid][b] = __half2float(__ldg(reinterpret_cast<const __half*>(vb)));
                }
                s_kq[wid][b * 32 + lane] = (int8_t)__ldg(kb + 2 + lane);
                s_vq[wid][b * 32 + lane] = (int8_t)__ldg(vb + 2 + lane);
            }
        }
        __syncthreads();

        if (h_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (s_valid[u] != 0) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const float kv = s_dk[u][b] * (float)s_kq[u][b * 32 + lane];
                        dot = fmaf(q_reg[b], kv, dot);
                    }
                    const float score = nc_warp_reduce_sum_all(dot) * scale;
                    if (l_w == 0.0f) {
                        m_w = score;
                        l_w = 1.0f;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            o_reg[b] = s_dv[u][b] * (float)s_vq[u][b * 32 + lane];
                        }
                    } else {
                        const float m_new = fmaxf(m_w, score);
                        const float alpha = expf(m_w - m_new);
                        const float p = expf(score - m_new);
                        l_w = fmaf(l_w, alpha, p);
                        m_w = m_new;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            const float vv = s_dv[u][b] * (float)s_vq[u][b * 32 + lane];
                            o_reg[b] = fmaf(o_reg[b], alpha, p * vv);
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
            float* dst = out + th * 256u;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                dst[b * 32 + lane] = o_reg[b] * inv;
            }
        } else {
            const size_t p_idx = th * (size_t)n_splits + (size_t)sp;
            if (lane == 0) {
                part_m[p_idx] = m_w;
                part_l[p_idx] = l_w;
            }
            float* pdst = part_o + p_idx * 256u;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                pdst[b * 32 + lane] = o_reg[b];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_causal_softmax_f32_to_f16(
    const float* __restrict__ scores_f32,
    const int32_t* __restrict__ max_pos,
    __half* __restrict__ probs_f16,
    int M,
    int n_head,
    int n_kv,
    float scale
) {
    __shared__ float s_warp[8];
    __shared__ float s_max;
    __shared__ float s_inv;

    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    if (h >= n_head || t >= M || n_kv <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int mp = min(max_pos[t], n_kv - 1);
    const size_t row = (size_t)t * (size_t)n_head + (size_t)h;
    const float* sr = scores_f32 + row * (size_t)n_kv;
    __half* pr = probs_f16 + row * (size_t)n_kv;

    float local_m = -INFINITY;
    for (int ik = tid; ik <= mp; ik += 256) {
        local_m = fmaxf(local_m, __ldg(sr + ik) * scale);
    }
    local_m = nc_warp_reduce_max(local_m);
    if (lane == 0) {
        s_warp[wid] = local_m;
    }
    __syncthreads();

    if (wid == 0) {
        float m = (lane < 8) ? s_warp[lane] : -INFINITY;
        m = nc_warp_reduce_max(m);
        if (lane == 0) {
            s_max = m;
        }
    }
    __syncthreads();

    const float row_max = s_max;
    float local_s = 0.0f;
    if (mp >= 0) {
        for (int ik = tid; ik <= mp; ik += 256) {
            local_s += expf(__ldg(sr + ik) * scale - row_max);
        }
    }
    local_s = nc_warp_reduce_sum(local_s);
    if (lane == 0) {
        s_warp[wid] = local_s;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int ik = tid; ik < n_kv; ik += 256) {
        const float p = (ik <= mp && inv > 0.0f) ? (expf(__ldg(sr + ik) * scale - row_max) * inv) : 0.0f;
        pr[ik] = __float2half_rn(p);
    }
}

}
