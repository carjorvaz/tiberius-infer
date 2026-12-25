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

struct __align__(16) MuseHist1024WireDevice {
    double sum_exp_all;
    float global_max;
    int32_t cutoff_bin;
    uint32_t count;
    uint32_t overflow;
    double log_z;
    int32_t ids[2048];
    float vals[2048];
};

__device__ __forceinline__ int muse_hist1024_bin(float delta) {
    if (delta <= 0.0f) return 1023;
    const int off = (int)(delta * 64.0f);
    if (off >= 1023) return 0;
    return 1023 - off;
}

__device__ __forceinline__ double muse_shfl_xor_f64(double v, int lane_mask) {
    const long long bits = __double_as_longlong(v);
    const int lo = __shfl_xor_sync(0xffffffffu, (int)(bits & 0xffffffffLL), lane_mask);
    const int hi = __shfl_xor_sync(0xffffffffu, (int)((bits >> 32) & 0xffffffffLL), lane_mask);
    return __hiloint2double(hi, lo);
}

__global__ void __launch_bounds__(256, 4) k_muse_logits_hist1024_s1(
    const float* __restrict__ logits,
    const float* __restrict__ inv_temps,
    float scalar_inv_temp,
    float* __restrict__ part_max,
    double* __restrict__ part_sum,
    int32_t* __restrict__ part_best_id,
    int M, int vocab
) {
    const int part = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int n_parts = (int)gridDim.x;
    if (row >= M || part >= n_parts) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __uint_as_float(0xff800000u);

    const float inv_t = (inv_temps != nullptr) ? __ldg(inv_temps + row) : scalar_inv_temp;
    const double inv_t64 = (inv_t > 0.0f && isfinite(inv_t)) ? (double)inv_t : 0.0;

    const int chunk_sz = (vocab + n_parts - 1) / n_parts;
    const int c0 = part * chunk_sz;
    const int c1 = min(vocab, c0 + chunk_sz);
    const float* row_l = logits + (size_t)row * (size_t)vocab;

    __shared__ float s_wm[8];
    __shared__ double s_ws[8];
    __shared__ int32_t s_wi[8];

    float m = neg_inf;
    double s = 0.0;
    int32_t bi = 0x7fffffff;

    if (inv_t64 <= 0.0) {
        #pragma unroll 1
        for (int pos = c0 + tid; pos < c1; pos += 256) {
            const float v = __ldg(row_l + pos);
            if (!isfinite(v)) continue;
            if (bi == 0x7fffffff || v > m || (v == m && pos < bi)) {
                m = v;
                bi = pos;
                s = 1.0;
            }
        }
    } else {
        #pragma unroll 1
        for (int pos = c0 + tid; pos < c1; pos += 256) {
            const float v = __ldg(row_l + pos);
            if (!isfinite(v)) continue;
            if (s == 0.0) {
                m = v;
                bi = pos;
                s = 1.0;
            } else if (v > m) {
                const double d = ((double)m - (double)v) * inv_t64;
                s = (d > -80.0) ? (s * exp(d) + 1.0) : 1.0;
                m = v;
                bi = pos;
            } else {
                if (v == m && pos < bi) bi = pos;
                const double d = ((double)v - (double)m) * inv_t64;
                if (d > -80.0) s += exp(d);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const double os = muse_shfl_xor_f64(s, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (os > 0.0) {
            if (s == 0.0) {
                m = om;
                s = os;
                bi = oi;
            } else if (inv_t64 <= 0.0) {
                if (om > m || (om == m && oi < bi)) {
                    m = om;
                    bi = oi;
                }
            } else {
                const float nm = fmaxf(m, om);
                const int32_t nbi = (om > m || (om == m && oi < bi)) ? oi : bi;
                const double dm = ((double)m - (double)nm) * inv_t64;
                const double dom = ((double)om - (double)nm) * inv_t64;
                s = ((dm > -80.0) ? (s * exp(dm)) : 0.0)
                    + ((dom > -80.0) ? (os * exp(dom)) : 0.0);
                m = nm;
                bi = nbi;
            }
        }
    }
    if (lane == 0) {
        s_wm[warp] = m;
        s_ws[warp] = s;
        s_wi[warp] = bi;
    }
    __syncthreads();

    if (warp == 0) {
        m = (lane < 8) ? s_wm[lane] : neg_inf;
        s = (lane < 8) ? s_ws[lane] : 0.0;
        bi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const double os = muse_shfl_xor_f64(s, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (os > 0.0) {
                if (s == 0.0) {
                    m = om;
                    s = os;
                    bi = oi;
                } else if (inv_t64 <= 0.0) {
                    if (om > m || (om == m && oi < bi)) {
                        m = om;
                        bi = oi;
                    }
                } else {
                    const float nm = fmaxf(m, om);
                    const int32_t nbi = (om > m || (om == m && oi < bi)) ? oi : bi;
                    const double dm = ((double)m - (double)nm) * inv_t64;
                    const double dom = ((double)om - (double)nm) * inv_t64;
                    s = ((dm > -80.0) ? (s * exp(dm)) : 0.0)
                        + ((dom > -80.0) ? (os * exp(dom)) : 0.0);
                    m = nm;
                    bi = nbi;
                }
            }
        }
        if (lane == 0) {
            const size_t po = (size_t)row * (size_t)n_parts + (size_t)part;
            part_max[po] = m;
            part_sum[po] = s;
            part_best_id[po] = bi;
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_muse_logits_hist1024_s2(
    const float* __restrict__ logits,
    const float* __restrict__ part_max,
    const double* __restrict__ part_sum,
    const int32_t* __restrict__ part_best_id,
    const float* __restrict__ inv_temps,
    const float* __restrict__ top_ps,
    const uint32_t* __restrict__ top_ks,
    float scalar_inv_temp,
    float scalar_top_p,
    uint32_t scalar_top_k,
    MuseHist1024WireDevice* __restrict__ out_wire,
    int M, int n_parts, int vocab
) {
    const int row = (int)blockIdx.x;
    if (row >= M) return;

    const int tid = (int)threadIdx.x;
    const float neg_inf = __uint_as_float(0xff800000u);
    const float inv_t_raw = (inv_temps != nullptr) ? __ldg(inv_temps + row) : scalar_inv_temp;
    const float inv_t = (inv_t_raw > 0.0f && isfinite(inv_t_raw)) ? inv_t_raw : 0.0f;
    const double inv_t64 = (double)inv_t;
    const float top_p_raw = (top_ps != nullptr) ? __ldg(top_ps + row) : scalar_top_p;
    const float top_p = isfinite(top_p_raw) ? fminf(1.0f, fmaxf(1e-6f, top_p_raw)) : 1.0f;
    const uint32_t top_k_req = (top_ks != nullptr) ? __ldg(top_ks + row) : scalar_top_k;

    __shared__ uint32_t s_hist[1024];
    __shared__ float s_bin_sum[1024];

    for (int i = tid; i < 1024; i += 256) {
        s_hist[i] = 0u;
        s_bin_sum[i] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        const size_t p0 = (size_t)row * (size_t)n_parts;
        float gm = neg_inf;
        int32_t gbi = 0x7fffffff;
        bool any = false;
        for (int p = 0; p < n_parts; ++p) {
            const double ps = __ldg(part_sum + p0 + (size_t)p);
            if (ps > 0.0) {
                const float pm = __ldg(part_max + p0 + (size_t)p);
                const int32_t pbi = __ldg(part_best_id + p0 + (size_t)p);
                if (!any || pm > gm || (pm == gm && pbi < gbi)) {
                    gm = pm;
                    gbi = pbi;
                    any = true;
                }
            }
        }
        double gs = 0.0;
        if (any) {
            if (inv_t64 <= 0.0) {
                gs = 1.0;
            } else {
                for (int p = 0; p < n_parts; ++p) {
                    const double ps = __ldg(part_sum + p0 + (size_t)p);
                    if (ps > 0.0) {
                        const float pm = __ldg(part_max + p0 + (size_t)p);
                        const double d = ((double)pm - (double)gm) * inv_t64;
                        if (d > -80.0) gs += ps * exp(d);
                    }
                }
            }
        }
        const uint64_t z_bits = (uint64_t)__double_as_longlong(gs);
        s_hist[0] = __float_as_uint(gm);
        s_hist[1] = (uint32_t)gbi;
        s_hist[2] = (uint32_t)(z_bits & 0xffffffffull);
        s_hist[3] = (uint32_t)(z_bits >> 32);
    }
    __syncthreads();

    const float global_max = __uint_as_float(s_hist[0]);
    const int32_t best_id = (int32_t)s_hist[1];
    const uint64_t z_bits_in = ((uint64_t)s_hist[3] << 32) | (uint64_t)s_hist[2];
    const double global_z = __longlong_as_double((long long)z_bits_in);
    __syncthreads();

    MuseHist1024WireDevice* dst = out_wire + row;
    if (!isfinite(global_max) || best_id < 0 || best_id >= vocab || !(global_z > 0.0)) {
        if (tid == 0) {
            dst->sum_exp_all = 0.0;
            dst->global_max = neg_inf;
            dst->cutoff_bin = 0;
            dst->count = 0u;
            dst->overflow = 1u;
            dst->log_z = 0.0;
        }
        return;
    }
    if (inv_t <= 0.0f || top_k_req == 1u) {
        if (tid == 0) {
            dst->sum_exp_all = 1.0;
            dst->global_max = global_max;
            dst->cutoff_bin = 1023;
            dst->count = 1u;
            dst->overflow = 0u;
            dst->log_z = 0.0;
            dst->ids[0] = best_id;
            dst->vals[0] = global_max;
        }
        return;
    }
    if ((top_k_req == 0u && top_p >= 1.0f) || top_k_req > 2048u) {
        if (tid == 0) {
            dst->sum_exp_all = global_z;
            dst->global_max = global_max;
            dst->cutoff_bin = 0;
            dst->count = 0u;
            dst->overflow = 1u;
            dst->log_z = (double)global_max * inv_t64 + log(global_z);
        }
        return;
    }

    if (tid < 4) {
        s_hist[tid] = 0u;
    }
    __syncthreads();

    const float* row_l = logits + (size_t)row * (size_t)vocab;
    #pragma unroll 1
    for (int pos = tid; pos < vocab; pos += 256) {
        const float v = __ldg(row_l + pos);
        if (!isfinite(v)) continue;
        const float delta = fmaxf(0.0f, (global_max - v) * inv_t);
        const int bin = muse_hist1024_bin(delta);
        atomicAdd(&s_hist[bin], 1u);
        if (bin > 0) {
            atomicAdd(&s_bin_sum[bin], expf(-delta));
        }
    }
    __syncthreads();

    int local_cut = 0;
    uint32_t local_over = 1u;
    if (tid == 0) {
        uint32_t cum_cnt = 0u;
        double cum_sum = 0.0;
        const double target_mass = (top_p >= 0.9999f)
            ? (0.99995 * global_z)
            : (fmin((double)top_p + 5e-4, 0.99995) * global_z);
        for (int b = 1023; b >= 1; --b) {
            const uint32_t hc = s_hist[b];
            if (hc == 0u) continue;
            cum_cnt += hc;
            cum_sum += (double)s_bin_sum[b];
            if (cum_cnt > 2048u) {
                local_over = 1u;
                local_cut = 0;
                break;
            }
            const bool met = (top_k_req > 0u)
                ? (cum_cnt >= top_k_req)
                : (cum_cnt >= 1u && cum_sum >= target_mass);
            if (met) {
                local_cut = b;
                local_over = 0u;
                break;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        s_hist[0] = (uint32_t)local_cut;
        s_hist[1] = local_over;
        s_hist[2] = 0u;
    }
    __syncthreads();

    const int cut_bin = (int)s_hist[0];
    const uint32_t over = s_hist[1];
    __syncthreads();

    if (over != 0u) {
        if (tid == 0) {
            dst->sum_exp_all = global_z;
            dst->global_max = global_max;
            dst->cutoff_bin = 0;
            dst->count = 0u;
            dst->overflow = 1u;
            dst->log_z = (double)global_max * inv_t64 + log(global_z);
        }
        return;
    }

    #pragma unroll 1
    for (int pos = tid; pos < vocab; pos += 256) {
        const float v = __ldg(row_l + pos);
        if (!isfinite(v)) continue;
        const float delta = fmaxf(0.0f, (global_max - v) * inv_t);
        if (muse_hist1024_bin(delta) >= cut_bin) {
            const uint32_t slot = atomicAdd(&s_hist[2], 1u);
            if (slot < 2048u) {
                dst->ids[slot] = pos;
                dst->vals[slot] = v;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t emitted = s_hist[2];
        dst->sum_exp_all = global_z;
        dst->global_max = global_max;
        dst->cutoff_bin = cut_bin;
        dst->count = (emitted <= 2048u) ? emitted : 2048u;
        dst->overflow = (emitted <= 2048u) ? 0u : 1u;
        dst->log_z = (double)global_max * inv_t64 + log(global_z);
    }
}

}
