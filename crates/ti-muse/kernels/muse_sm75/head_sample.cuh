__device__ __forceinline__ void muse_online_argmax_merge(
    float& mv,
    int32_t& mi,
    float& ml,
    float ov,
    int32_t oi,
    float ol,
    float inv_t
) {
    if (oi < 0 || ol <= 0.0f || isnan(ov)) {
        return;
    }
    if (mi < 0 || ml <= 0.0f) {
        mv = ov;
        mi = oi;
        ml = ol;
        return;
    }
    if (ov > mv) {
        ml = fmaf(ml, expf((mv - ov) * inv_t), ol);
        mv = ov;
        mi = oi;
    } else if (ov == mv) {
        ml += ol;
        if (oi < mi) {
            mi = oi;
        }
    } else {
        ml = fmaf(ol, expf((ov - mv) * inv_t), ml);
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 4) k_muse_logit_scale_softcap_f32(
    float* logits,
    uint64_t n,
    float logit_scale,
    float softcap
) {
    const uint64_t idx4 = (uint64_t)blockIdx.x * 256u + (uint64_t)threadIdx.x;
    const uint64_t base = idx4 * 4u;
    const bool has_cap = (softcap > 0.0f);
    const float inv_cap = has_cap ? (1.0f / softcap) : 0.0f;

    if (base + 3u < n && (((uintptr_t)logits & 15u) == 0u)) {
        float4 v = *reinterpret_cast<const float4*>(logits + base);
        if (has_cap) {
            v.x = softcap * tanhf((v.x * logit_scale) * inv_cap);
            v.y = softcap * tanhf((v.y * logit_scale) * inv_cap);
            v.z = softcap * tanhf((v.z * logit_scale) * inv_cap);
            v.w = softcap * tanhf((v.w * logit_scale) * inv_cap);
        } else {
            v.x *= logit_scale;
            v.y *= logit_scale;
            v.z *= logit_scale;
            v.w *= logit_scale;
        }
        *reinterpret_cast<float4*>(logits + base) = v;
    } else {
        #pragma unroll
        for (uint64_t j = 0; j < 4u; ++j) {
            const uint64_t i = base + j;
            if (i < n) {
                const float x = logits[i] * logit_scale;
                logits[i] = has_cap ? (softcap * tanhf(x * inv_cap)) : x;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_argmax_prob_s1(
    const float* __restrict__ logits,
    const float* __restrict__ inv_temps,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    float* __restrict__ part_sum,
    int M,
    int vocab_size
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float s_sum[8];

    const int t = (int)blockIdx.y;
    if (t >= M || vocab_size <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = (int)gridDim.x;
    const int chunk = (vocab_size + n_blocks - 1) / n_blocks;
    const int start = (int)blockIdx.x * chunk;
    const int end = min(vocab_size, start + chunk);
    const float* row = logits + (size_t)t * (size_t)vocab_size;
    const float inv_t_raw = (inv_temps != nullptr) ? __ldg(inv_temps + t) : 1.0f;
    const float inv_t = (inv_t_raw > 0.0f) ? inv_t_raw : 1.0f;

    float best_v = -INFINITY;
    int32_t best_i = -1;
    float l_sum = 0.0f;

    for (int i = start + tid; i < end; i += 256) {
        const float v = __ldg(row + i);
        if (!isnan(v)) {
            muse_online_argmax_merge(best_v, best_i, l_sum, v, i, 1.0f, inv_t);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        const float ol = __shfl_down_sync(0xffffffffu, l_sum, off);
        muse_online_argmax_merge(best_v, best_i, l_sum, ov, oi, ol, inv_t);
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
        s_sum[wid] = l_sum;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_idx[lane] : -1;
        float bl = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float ol = __shfl_down_sync(0xffffffffu, bl, off);
            muse_online_argmax_merge(bv, bi, bl, ov, oi, ol, inv_t);
        }
        if (lane == 0) {
            const size_t out_off = (size_t)t * (size_t)n_blocks + (size_t)blockIdx.x;
            part_val[out_off] = bv;
            part_idx[out_off] = bi;
            part_sum[out_off] = bl;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_argmax_prob_s2(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    const float* __restrict__ part_sum,
    const float* __restrict__ inv_temps,
    int32_t* __restrict__ out_token_id,
    float* __restrict__ out_max_val,
    float* __restrict__ out_max_prob,
    int M,
    int n_blocks
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float s_sum[8];

    const int t = (int)blockIdx.x;
    if (t >= M || n_blocks <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* pv = part_val + (size_t)t * (size_t)n_blocks;
    const int32_t* pi = part_idx + (size_t)t * (size_t)n_blocks;
    const float* ps = part_sum + (size_t)t * (size_t)n_blocks;
    const float inv_t_raw = (inv_temps != nullptr) ? __ldg(inv_temps + t) : 1.0f;
    const float inv_t = (inv_t_raw > 0.0f) ? inv_t_raw : 1.0f;

    float best_v = -INFINITY;
    int32_t best_i = -1;
    float l_sum = 0.0f;

    for (int i = tid; i < n_blocks; i += 256) {
        const float v = __ldg(pv + i);
        const int32_t idx = __ldg(pi + i);
        const float ls = __ldg(ps + i);
        muse_online_argmax_merge(best_v, best_i, l_sum, v, idx, ls, inv_t);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        const float ol = __shfl_down_sync(0xffffffffu, l_sum, off);
        muse_online_argmax_merge(best_v, best_i, l_sum, ov, oi, ol, inv_t);
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
        s_sum[wid] = l_sum;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_idx[lane] : -1;
        float bl = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float ol = __shfl_down_sync(0xffffffffu, bl, off);
            muse_online_argmax_merge(bv, bi, bl, ov, oi, ol, inv_t);
        }
        if (lane == 0) {
            out_token_id[t] = (bi >= 0) ? bi : 0;
            if (out_max_val != nullptr) {
                out_max_val[t] = bv;
            }
            if (out_max_prob != nullptr) {
                out_max_prob[t] = (bl > 0.0f) ? (1.0f / bl) : 0.0f;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_logits_topk_s1(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int M,
    int vocab_size,
    int top_k
) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_gt_off[256];
    __shared__ uint32_t s_eq_off[256];
    __shared__ uint32_t s_prefix_buf[2];
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_total_gt;

    const int t = (int)blockIdx.y;
    const int blk = (int)blockIdx.x;
    const int n_blocks = (int)gridDim.x;
    if (t >= M || top_k <= 0 || top_k > 64 || vocab_size <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int chunk = (vocab_size + n_blocks - 1) / n_blocks;
    const int start = blk * chunk;
    const int end = min(vocab_size, start + chunk);
    const int len = max(0, end - start);
    const float* row = logits + (size_t)t * (size_t)vocab_size;
    const size_t out_base = ((size_t)t * (size_t)n_blocks + (size_t)blk) * (size_t)top_k;
    float* dst_v = part_val + out_base;
    int32_t* dst_i = part_idx + out_base;

    if (len <= top_k) {
        for (int i = tid; i < top_k; i += 256) {
            if (i < len) {
                dst_v[i] = __ldg(row + start + i);
                dst_i[i] = start + i;
            } else {
                dst_v[i] = -INFINITY;
                dst_i[i] = -1;
            }
        }
        return;
    }

    if (tid == 0) {
        s_prefix_buf[0] = 0u;
        s_rem = (uint32_t)top_k;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        const uint32_t prefix = s_prefix_buf[pass & 1];
        __syncthreads();

        const uint32_t match_mask = (pass == 0) ? 0u : (0xffffffffu << (((4 - pass) * 8) & 31));
        for (int j = tid; j < len; j += 256) {
            const uint32_t key = muse_f32_to_sortable_u32(__ldg(row + start + j));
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
    const int sub_chunk = (len + 255) >> 8;
    const int j0 = tid * sub_chunk;
    const int j1 = min(len, j0 + sub_chunk);

    uint32_t my_gt = 0u;
    uint32_t my_eq = 0u;
    for (int j = j0; j < j1; ++j) {
        const uint32_t key = muse_f32_to_sortable_u32(__ldg(row + start + j));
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
        const float v = __ldg(row + start + j);
        const uint32_t key = muse_f32_to_sortable_u32(v);
        if (key > pivot) {
            if (g_pos < (uint32_t)top_k) {
                dst_v[g_pos] = v;
                dst_i[g_pos] = start + j;
            }
            ++g_pos;
        } else if (key == pivot) {
            if (e_pos < rem_ties) {
                dst_v[total_gt + e_pos] = v;
                dst_i[total_gt + e_pos] = start + j;
            }
            ++e_pos;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_logits_topk_s2(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    int M,
    int n_cands,
    int top_k
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float s_best_v;
    __shared__ int32_t s_best_i;
    __shared__ float s_out_v[64];
    __shared__ int32_t s_out_i[64];

    const int t = (int)blockIdx.x;
    if (t >= M || top_k <= 0 || top_k > 64 || n_cands <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* pv = part_val + (size_t)t * (size_t)n_cands;
    const int32_t* pi = part_idx + (size_t)t * (size_t)n_cands;

    float prev_v = INFINITY;
    int32_t prev_i = -1;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        if (k == 0 || prev_i >= 0) {
            for (int j = tid; j < n_cands; j += 256) {
                const int32_t id = __ldg(pi + j);
                if (id < 0) {
                    continue;
                }
                const float v = __ldg(pv + j);
                if (isnan(v)) {
                    continue;
                }
                const bool below_prev = (k == 0)
                    || (v < prev_v)
                    || (v == prev_v && id > prev_i);
                if (below_prev && (best_i < 0 || v > best_v || (v == best_v && id < best_i))) {
                    best_v = v;
                    best_i = id;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();

        if (wid == 0) {
            float bv = (lane < 8) ? s_val[lane] : -INFINITY;
            int32_t bi = (lane < 8) ? s_idx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_best_v = bv;
                s_best_i = bi;
                s_out_v[k] = bv;
                s_out_i[k] = bi;
            }
        }
        __syncthreads();

        prev_v = s_best_v;
        prev_i = s_best_i;
        __syncthreads();
    }

    if (tid < top_k) {
        out_val[(size_t)t * (size_t)top_k + tid] = s_out_v[tid];
        out_idx[(size_t)t * (size_t)top_k + tid] = s_out_i[tid];
    }
}

}
