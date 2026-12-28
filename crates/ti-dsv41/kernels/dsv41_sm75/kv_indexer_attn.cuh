extern "C" {

__global__ void k_kv_write_raw_f16(
    const float* __restrict__ kv,
    __half* __restrict__ ring,
    const int32_t* __restrict__ pos,
    int nt, int head_dim, int ring_size
) {
    const size_t total = (size_t)nt * head_dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % head_dim);
    const int t = (int)(idx / head_dim);
    const int slot = pos[t] % ring_size;
    ring[(size_t)slot * head_dim + d] = __float2half(kv[idx]);
}

__global__ void k_compress_r2_finish(
    const float* __restrict__ state_kv,
    const float* __restrict__ state_score,
    const float* __restrict__ chunk_kv,
    const float* __restrict__ chunk_score,
    const float* __restrict__ comp_norm,
    float* __restrict__ out_latent,
    int start_pos, int nt, int head_dim, float rms_eps
) {
    __shared__ float s_sum[8];
    const int out_idx = blockIdx.x;
    const int t1 = (start_pos % 2 == 0) ? (2 * out_idx + 1) : (2 * out_idx);
    if (t1 >= nt) return;
    const int t0 = t1 - 1;

    const float* kv0 = (t0 >= 0) ? (chunk_kv + (size_t)t0 * head_dim)
                                 : (state_kv + (size_t)((start_pos - 1) & 1) * head_dim);
    const float* sc0 = (t0 >= 0) ? (chunk_score + (size_t)t0 * head_dim)
                                 : (state_score + (size_t)((start_pos - 1) & 1) * head_dim);
    const float* kv1 = chunk_kv + (size_t)t1 * head_dim;
    const float* sc1 = chunk_score + (size_t)t1 * head_dim;
    float* dst = out_latent + (size_t)out_idx * head_dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float s0 = sc0[d], s1 = sc1[d];
        const float mx = fmaxf(s0, s1);
        const float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
        const float inv = 1.0f / (e0 + e1);
        const float v = kv0[d] * (e0 * inv) + kv1[d] * (e1 * inv);
        dst[d] = v;
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = warp_reduce_sum(lane < (blockDim.x >> 5) ? s_sum[lane] : 0.0f);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)head_dim + rms_eps);
    }
    __syncthreads();
    const float scale = s_sum[0];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = dst[d] * scale * comp_norm[d];
    }
}

__global__ void k_pack_comp_cache_f16(
    const float* __restrict__ comp,
    const float* __restrict__ ik,
    __half* __restrict__ comp_cache,
    int first_row, int n_blocks, int head_dim, int idx_dim, int stride
) {
    const int total = n_blocks * stride;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int b = idx / stride;
    const int col = idx - b * stride;
    const float v = (col < head_dim)
        ? comp[(size_t)b * head_dim + col]
        : ik[(size_t)b * idx_dim + (col - head_dim)];
    comp_cache[(size_t)(first_row + b) * stride + col] = __float2half(v);
}

__global__ void k_lightning_indexer_score(
    const float* __restrict__ iq,
    const __half* __restrict__ comp_cache,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int idx_dim, int comp_stride, int head_dim
) {
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    bool active = (j < max_n_comp) && (j < n_visible[t]);
    if (active && cand_blocks != nullptr) {
        const int blk = j / cand_bs;
        const int* cb = cand_blocks + (size_t)t * n_cand_blocks;
        bool ok = false;
        for (int b = 0; b < n_cand_blocks; ++b) {
            if (cb[b] == blk) {
                ok = true;
                break;
            }
        }
        if (!ok) active = false;
    }

    const float* iq_t = iq + (size_t)t * n_ih * idx_dim;
    const float* iw_t = iw + (size_t)t * n_ih;

    if (n_ih <= 32 && idx_dim == 128) {
        __shared__ float s_iq[32][64];
        __shared__ float s_iw[32];
        if (threadIdx.x < 32) {
            s_iw[threadIdx.x] = (threadIdx.x < n_ih) ? iw_t[threadIdx.x] : 0.0f;
        }
        float dp[32];
        #pragma unroll
        for (int h = 0; h < 32; ++h) dp[h] = 0.0f;

        for (int pass = 0; pass < 2; ++pass) {
            const int d0 = pass * 64;
            for (int h = 0; h < n_ih; ++h) {
                s_iq[h][threadIdx.x] = iq_t[(size_t)h * 128 + d0 + threadIdx.x];
            }
            for (int h = n_ih; h < 32; ++h) {
                s_iq[h][threadIdx.x] = 0.0f;
            }
            __syncthreads();
            if (active) {
                const __half2* ik2 = reinterpret_cast<const __half2*>(
                    comp_cache + (size_t)j * comp_stride + head_dim + d0
                );
                #pragma unroll 1
                for (int u = 0; u < 32; ++u) {
                    const float2 kf = __half22float2(ik2[u]);
                    const int d = u * 2;
                    #pragma unroll
                    for (int h = 0; h < 32; ++h) {
                        dp[h] += s_iq[h][d] * kf.x + s_iq[h][d + 1] * kf.y;
                    }
                }
            }
            if (pass == 0) __syncthreads();
        }

        if (j < max_n_comp) {
            if (!active) {
                scores[(size_t)t * max_n_comp + j] = -INFINITY;
            } else {
                float s = 0.0f;
                #pragma unroll
                for (int h = 0; h < 32; ++h) {
                    if (dp[h] > 0.0f) s += dp[h] * s_iw[h];
                }
                scores[(size_t)t * max_n_comp + j] = s;
            }
        }
        return;
    }

    if (j >= max_n_comp) return;
    if (!active) {
        scores[(size_t)t * max_n_comp + j] = -INFINITY;
        return;
    }
    const __half* ik = comp_cache + (size_t)j * comp_stride + head_dim;
    float s = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        const float* qh = iq_t + h * idx_dim;
        float dp = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < idx_dim; ++d) {
            dp += qh[d] * __half2float(ik[d]);
        }
        if (dp > 0.0f) {
            s += dp * iw_t[h];
        }
    }
    scores[(size_t)t * max_n_comp + j] = s;
}

__global__ void k_fill_neg_inf(float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = -INFINITY;
}

__global__ void k_indexer_reduce_relu_w(
    const float* __restrict__ dots,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int c0, int tile_n
) {
    __shared__ float s_iw[32];
    __shared__ uint32_t s_blk_mask[64];
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int blk0 = (cand_bs > 0) ? (c0 / cand_bs) : 0;
    if (threadIdx.x < 32) {
        s_iw[threadIdx.x] = (threadIdx.x < n_ih) ? iw[(size_t)t * n_ih + threadIdx.x] : 0.0f;
    }
    if (cand_blocks != nullptr) {
        s_blk_mask[threadIdx.x] = 0u;
    }
    __syncthreads();
    if (cand_blocks != nullptr) {
        const int32_t* cb = cand_blocks + (size_t)t * n_cand_blocks;
        for (int b = threadIdx.x; b < n_cand_blocks; b += 64) {
            const int blk = cb[b];
            const int rel = blk - blk0;
            if (blk >= 0 && rel >= 0 && rel < 2048) {
                atomicOr(&s_blk_mask[rel >> 5], 1u << (rel & 31));
            }
        }
        __syncthreads();
    }

    const int cj = blockIdx.x * blockDim.x + threadIdx.x;
    if (cj >= tile_n) return;
    const int j = c0 + cj;
    if (j >= n_visible[t]) {
        scores[(size_t)t * max_n_comp + j] = -INFINITY;
        return;
    }
    if (cand_blocks != nullptr) {
        const int blk = j / cand_bs;
        const int rel = blk - blk0;
        bool ok = false;
        if (rel >= 0 && rel < 2048) {
            ok = ((s_blk_mask[rel >> 5] >> (rel & 31)) & 1u) != 0u;
        } else {
            const int32_t* cb = cand_blocks + (size_t)t * n_cand_blocks;
            for (int b = 0; b < n_cand_blocks; ++b) {
                if (cb[b] == blk) {
                    ok = true;
                    break;
                }
            }
        }
        if (!ok) {
            scores[(size_t)t * max_n_comp + j] = -INFINITY;
            return;
        }
    }

    const float* base = dots + (size_t)t * n_ih * tile_n + cj;
    float s = 0.0f;
    #pragma unroll 4
    for (int h = 0; h < n_ih; ++h) {
        const float d = __ldg(base + (size_t)h * tile_n);
        if (d > 0.0f) s += d * s_iw[h];
    }
    scores[(size_t)t * max_n_comp + j] = s;
}

__global__ void k_lightning_indexer_score_cand(
    const float* __restrict__ iq,
    const __half* __restrict__ comp_cache,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int idx_dim, int comp_stride, int head_dim
) {
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int c_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_cand = n_cand_blocks * cand_bs;

    int j = -1;
    if (c_idx < total_cand) {
        const int b_slot = c_idx / cand_bs;
        const int b_off = c_idx - b_slot * cand_bs;
        const int blk = cand_blocks[(size_t)t * n_cand_blocks + b_slot];
        if (blk >= 0) {
            const int jj = blk * cand_bs + b_off;
            if (jj < max_n_comp && jj < n_visible[t]) {
                j = jj;
            }
        }
    }

    const float* iq_t = iq + (size_t)t * n_ih * idx_dim;
    const float* iw_t = iw + (size_t)t * n_ih;

    if (n_ih <= 32 && idx_dim == 128) {
        __shared__ float s_iq[32][64];
        __shared__ float s_iw[32];
        if (threadIdx.x < 32) {
            s_iw[threadIdx.x] = (threadIdx.x < n_ih) ? iw_t[threadIdx.x] : 0.0f;
        }
        float dp[32];
        #pragma unroll
        for (int h = 0; h < 32; ++h) dp[h] = 0.0f;

        for (int pass = 0; pass < 2; ++pass) {
            const int d0 = pass * 64;
            for (int h = 0; h < n_ih; ++h) {
                s_iq[h][threadIdx.x] = iq_t[(size_t)h * 128 + d0 + threadIdx.x];
            }
            for (int h = n_ih; h < 32; ++h) {
                s_iq[h][threadIdx.x] = 0.0f;
            }
            __syncthreads();
            if (j >= 0) {
                const __half2* ik2 = reinterpret_cast<const __half2*>(
                    comp_cache + (size_t)j * comp_stride + head_dim + d0
                );
                #pragma unroll 1
                for (int u = 0; u < 32; ++u) {
                    const float2 kf = __half22float2(ik2[u]);
                    const int d = u * 2;
                    #pragma unroll
                    for (int h = 0; h < 32; ++h) {
                        dp[h] += s_iq[h][d] * kf.x + s_iq[h][d + 1] * kf.y;
                    }
                }
            }
            if (pass == 0) __syncthreads();
        }

        if (j >= 0) {
            float s = 0.0f;
            #pragma unroll
            for (int h = 0; h < 32; ++h) {
                if (dp[h] > 0.0f) s += dp[h] * s_iw[h];
            }
            scores[(size_t)t * max_n_comp + j] = s;
        }
        return;
    }

    if (j < 0) return;
    const __half* ik = comp_cache + (size_t)j * comp_stride + head_dim;
    float s = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        const float* qh = iq_t + h * idx_dim;
        float dp = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < idx_dim; ++d) {
            dp += qh[d] * __half2float(ik[d]);
        }
        if (dp > 0.0f) {
            s += dp * iw_t[h];
        }
    }
    scores[(size_t)t * max_n_comp + j] = s;
}

__global__ void k_lightning_indexer_score_fast(
    const float* __restrict__ iq,
    const __half* __restrict__ comp_cache,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int comp_stride, int head_dim
) {
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    if (j >= max_n_comp) return;

    bool active = (j < n_visible[t]);
    if (active && cand_blocks != nullptr) {
        const int blk = j / cand_bs;
        const int* cb = cand_blocks + (size_t)t * n_cand_blocks;
        bool ok = false;
        for (int b = 0; b < n_cand_blocks; ++b) {
            if (cb[b] == blk) {
                ok = true;
                break;
            }
        }
        if (!ok) active = false;
    }
    if (!active) {
        if (lane == 0) scores[(size_t)t * max_n_comp + j] = -INFINITY;
        return;
    }

    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(comp_cache + (size_t)j * comp_stride + head_dim) + lane);
    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
    const float4* iq4 = reinterpret_cast<const float4*>(iq + (size_t)t * n_ih * 128);
    const float* iw_t = iw + (size_t)t * n_ih;

    float s = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        const float4 qv = __ldg(iq4 + (size_t)h * 32 + lane);
        const float dp = warp_reduce_sum(qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y);
        if (lane == 0 && dp > 0.0f) {
            s += dp * __ldg(iw_t + h);
        }
    }
    if (lane == 0) {
        scores[(size_t)t * max_n_comp + j] = s;
    }
}

__global__ void k_lightning_indexer_score_cand_fast(
    const float* __restrict__ iq,
    const __half* __restrict__ comp_cache,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int comp_stride, int head_dim
) {
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c_idx = blockIdx.x * 4 + warp;
    const int total_cand = n_cand_blocks * cand_bs;
    if (c_idx >= total_cand) return;

    const int b_slot = c_idx / cand_bs;
    const int b_off = c_idx - b_slot * cand_bs;
    const int blk = cand_blocks[(size_t)t * n_cand_blocks + b_slot];
    if (blk < 0) return;
    const int j = blk * cand_bs + b_off;
    if (j >= max_n_comp || j >= n_visible[t]) return;

    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(comp_cache + (size_t)j * comp_stride + head_dim) + lane);
    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
    const float4* iq4 = reinterpret_cast<const float4*>(iq + (size_t)t * n_ih * 128);
    const float* iw_t = iw + (size_t)t * n_ih;

    float s = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        const float4 qv = __ldg(iq4 + (size_t)h * 32 + lane);
        const float dp = warp_reduce_sum(qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y);
        if (lane == 0 && dp > 0.0f) {
            s += dp * __ldg(iw_t + h);
        }
    }
    if (lane == 0) {
        scores[(size_t)t * max_n_comp + j] = s;
    }
}

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__global__ void k_cand_pool_topk(
    const float* __restrict__ scores,
    const int32_t* __restrict__ n_visible,
    float* __restrict__ bmax_buf,
    int32_t* __restrict__ cand_blocks_out,
    int nt, int max_n_comp, int bs, int top_k_blocks, int n_cand_out
) {
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int nv = n_visible[t];
    const int n_blk_vis = (nv > 0) ? ((nv - 1) / bs + 1) : 0;
    const int k_keep = min(top_k_blocks, n_blk_vis);
    const int n_blk_max = (max_n_comp + bs - 1) / bs;

    int32_t* out = cand_blocks_out + (size_t)t * n_cand_out;
    if (n_blk_vis <= top_k_blocks) {
        for (int b = threadIdx.x; b < n_cand_out; b += blockDim.x) {
            out[b] = (b < n_blk_vis) ? b : -1;
        }
        return;
    }

    float* bmax = bmax_buf + (size_t)t * n_blk_max;

    for (int b = threadIdx.x; b < n_blk_max; b += blockDim.x) {
        if (b >= n_blk_vis) {
            bmax[b] = -INFINITY;
        } else {
            float m = -INFINITY;
            const int end = min((b + 1) * bs, nv);
            for (int j = b * bs; j < end; ++j) {
                m = fmaxf(m, scores[(size_t)t * max_n_comp + j]);
            }
            if (b == (nv - 1) / bs) {
                m += 1e30f;
            }
            bmax[b] = m;
        }
    }
    __syncthreads();

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_cnt_gt;
    __shared__ uint32_t s_eq_off[256];

    if (threadIdx.x == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)k_keep;
        s_cnt_gt = 0u;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[threadIdx.x] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t match_mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int b = threadIdx.x; b < n_blk_vis; b += blockDim.x) {
            const uint32_t key = f32_to_sortable_u32(bmax[b]);
            if ((key & match_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            uint32_t cnt = 0u;
            const uint32_t rem = s_rem;
            for (int bucket = 255; bucket >= 0; --bucket) {
                const uint32_t h = s_hist[bucket];
                if (cnt + h >= rem) {
                    s_prefix = prefix | ((uint32_t)bucket << shift);
                    s_rem = rem - cnt;
                    break;
                }
                cnt += h;
            }
        }
        __syncthreads();
    }

    const uint32_t pivot = s_prefix;
    const int tid = threadIdx.x;
    const int chunk = (n_blk_vis + 255) >> 8;
    const int b0 = tid * chunk;
    const int b1 = min(n_blk_vis, b0 + chunk);

    uint32_t my_eq = 0u;
    for (int b = b0; b < b1; ++b) {
        const uint32_t key = f32_to_sortable_u32(bmax[b]);
        if (key > pivot) {
            const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
            if ((int)pos < k_keep) out[pos] = b;
        } else if (key == pivot) {
            ++my_eq;
        }
    }
    s_eq_off[tid] = my_eq;
    __syncthreads();

    if (tid == 0) {
        uint32_t sum = 0u;
        for (int i = 0; i < 256; ++i) {
            const uint32_t c = s_eq_off[i];
            s_eq_off[i] = sum;
            sum += c;
        }
    }
    __syncthreads();

    const int cnt_gt = (int)s_cnt_gt;
    const int rem_ties = k_keep - cnt_gt;
    if (rem_ties > 0) {
        uint32_t off = s_eq_off[tid];
        for (int b = b0; b < b1; ++b) {
            if (f32_to_sortable_u32(bmax[b]) == pivot) {
                if ((int)off < rem_ties) {
                    out[cnt_gt + (int)off] = b;
                }
                ++off;
            }
        }
    }
    for (int k = k_keep + tid; k < n_cand_out; k += blockDim.x) {
        out[k] = -1;
    }
}

__global__ void k_indexer_topk_sort(
    const float* __restrict__ scores,
    const int32_t* __restrict__ n_visible,
    int32_t* __restrict__ topk_out,
    int nt, int max_n_comp, int top_k
) {
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int nv = min(n_visible[t], max_n_comp);
    const int k_sel = min(top_k, max_n_comp);
    int32_t* out = topk_out + (size_t)t * top_k;

    if (nv <= k_sel) {
        for (int i = threadIdx.x; i < k_sel; i += blockDim.x) {
            out[i] = (i < nv) ? i : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_cnt_gt;
    __shared__ uint32_t s_eq_off[256];
    __shared__ int32_t s_picked[512];

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)k_sel;
        s_cnt_gt = 0u;
    }
    for (int i = tid; i < 512; i += 256) {
        s_picked[i] = 0x7fffffff;
    }
    __syncthreads();

    const float* sc = scores + (size_t)t * max_n_comp;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t match_mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < nv; j += 256) {
            const uint32_t key = f32_to_sortable_u32(sc[j]);
            if ((key & match_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t cnt = 0u;
            const uint32_t rem = s_rem;
            for (int bucket = 255; bucket >= 0; --bucket) {
                const uint32_t h = s_hist[bucket];
                if (cnt + h >= rem) {
                    s_prefix = prefix | ((uint32_t)bucket << shift);
                    s_rem = rem - cnt;
                    break;
                }
                cnt += h;
            }
        }
        __syncthreads();
    }

    const uint32_t pivot = s_prefix;
    const int chunk = (nv + 255) >> 8;
    const int j0 = tid * chunk;
    const int j1 = min(nv, j0 + chunk);

    uint32_t my_eq = 0u;
    for (int j = j0; j < j1; ++j) {
        const uint32_t key = f32_to_sortable_u32(sc[j]);
        if (key > pivot) {
            const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
            if ((int)pos < k_sel) s_picked[pos] = j;
        } else if (key == pivot) {
            ++my_eq;
        }
    }
    s_eq_off[tid] = my_eq;
    __syncthreads();

    if (tid == 0) {
        uint32_t sum = 0u;
        for (int i = 0; i < 256; ++i) {
            const uint32_t c = s_eq_off[i];
            s_eq_off[i] = sum;
            sum += c;
        }
    }
    __syncthreads();

    const int cnt_gt = (int)s_cnt_gt;
    const int rem_ties = k_sel - cnt_gt;
    if (rem_ties > 0) {
        uint32_t off = s_eq_off[tid];
        for (int j = j0; j < j1; ++j) {
            if (f32_to_sortable_u32(sc[j]) == pivot) {
                if ((int)off < rem_ties) {
                    s_picked[cnt_gt + (int)off] = j;
                }
                ++off;
            }
        }
    }
    __syncthreads();

    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int i = 2 * tid - (tid & (stride - 1));
            const int j = i + stride;
            const bool dir = ((i & size) == 0);
            const int32_t a = s_picked[i];
            const int32_t b = s_picked[j];
            if ((a > b) == dir) {
                s_picked[i] = b;
                s_picked[j] = a;
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k_sel; i += 256) {
        out[i] = s_picked[i];
    }
}

__global__ void k_gather_attn_kv_f16(
    const __half* __restrict__ raw_ring,
    const __half* __restrict__ comp_cache,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    __half* __restrict__ kv_dst,
    int B, int head_dim, int swa_window, int raw_ring_size,
    int comp_stride, int k_sel, int stride_k, int raw_valid_start
) {
    const int j = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (b >= B || j >= stride_k) return;

    const int cur_pos = pos[b];
    const int raw_start = min(cur_pos + 1, max(raw_valid_start, max(0, cur_pos - swa_window + 1)));
    const int n_raw = max(0, cur_pos - raw_start + 1);

    const __half* src = nullptr;
    if (j < n_raw) {
        const int slot = (raw_start + j) % raw_ring_size;
        src = raw_ring + (size_t)slot * head_dim;
    } else if (comp_cache != nullptr && topk_ids != nullptr && n_visible != nullptr) {
        const int c_idx = j - n_raw;
        const int lim = min(n_visible[b], k_sel);
        if (c_idx < lim) {
            const int row = topk_ids[(size_t)b * k_sel + c_idx];
            if (row >= 0) {
                src = comp_cache + (size_t)row * comp_stride;
            }
        }
    }

    uint4* dst4 = reinterpret_cast<uint4*>(kv_dst + ((size_t)b * stride_k + j) * head_dim);
    const int d8 = head_dim >> 3;
    if (src != nullptr) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int i = tid; i < d8; i += blockDim.x) {
            dst4[i] = __ldg(src4 + i);
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < d8; i += blockDim.x) {
            dst4[i] = z;
        }
    }
}

__global__ void k_attn_softmax_sinks_f16(
    const float* __restrict__ scores,
    const float* __restrict__ attn_sinks,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    __half* __restrict__ probs_f16,
    int B, int n_head, int swa_window, int k_sel, int stride_k, int has_comp, int raw_valid_start
) {
    __shared__ float s_tmp[4];
    __shared__ float s_mmax;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_head || b >= B) return;

    const int cur_pos = pos[b];
    const int raw_start = min(cur_pos + 1, max(raw_valid_start, max(0, cur_pos - swa_window + 1)));
    const int n_raw = max(0, cur_pos - raw_start + 1);
    const int lim = (has_comp && topk_ids != nullptr && n_visible != nullptr) ? min(n_visible[b], k_sel) : 0;
    const int n_tot = n_raw + lim;
    const int32_t* row_ids = (lim > 0) ? (topk_ids + (size_t)b * k_sel) : nullptr;

    const float* s_row = scores + ((size_t)b * n_head + h) * stride_k;
    __half* p_row = probs_f16 + ((size_t)b * n_head + h) * stride_k;
    const float sink = attn_sinks[h];

    float mx = sink;
    for (int j = threadIdx.x; j < n_tot; j += blockDim.x) {
        bool valid = (j < n_raw) || (row_ids[j - n_raw] >= 0);
        if (valid) {
            mx = fmaxf(mx, s_row[j]);
        }
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) s_tmp[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? s_tmp[lane] : -INFINITY;
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (lane == 0) s_mmax = v;
    }
    __syncthreads();
    const float m_max = s_mmax;

    float l_sum = 0.0f;
    for (int j = threadIdx.x; j < n_tot; j += blockDim.x) {
        bool valid = (j < n_raw) || (row_ids[j - n_raw] >= 0);
        if (valid) {
            l_sum += expf(s_row[j] - m_max);
        }
    }
    l_sum = warp_reduce_sum(l_sum);
    if (lane == 0) s_tmp[warp] = l_sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? s_tmp[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) s_tmp[0] = 1.0f / (v + expf(sink - m_max));
    }
    __syncthreads();
    const float inv_l = s_tmp[0];

    for (int j = threadIdx.x; j < stride_k; j += blockDim.x) {
        float pv = 0.0f;
        if (j < n_tot) {
            bool valid = (j < n_raw) || (row_ids[j - n_raw] >= 0);
            if (valid) {
                pv = expf(s_row[j] - m_max) * inv_l;
            }
        }
        p_row[j] = __float2half(pv);
    }
}

__global__ void k_gather_raw_span_f16(
    const __half* __restrict__ raw_ring,
    __half* __restrict__ kv_dst,
    int span_start, int span_len, int stride_k, int head_dim, int raw_ring_size
) {
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    if (j >= stride_k) return;

    uint4* dst4 = reinterpret_cast<uint4*>(kv_dst + (size_t)j * head_dim);
    const int d8 = head_dim >> 3;
    if (j < span_len) {
        const int slot = (span_start + j) % raw_ring_size;
        const uint4* src4 = reinterpret_cast<const uint4*>(raw_ring + (size_t)slot * head_dim);
        for (int i = tid; i < d8; i += blockDim.x) {
            dst4[i] = __ldg(src4 + i);
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < d8; i += blockDim.x) {
            dst4[i] = z;
        }
    }
}

__global__ void k_attn_softmax_sinks_swa_f16(
    const float* __restrict__ scores,
    const float* __restrict__ attn_sinks,
    const int32_t* __restrict__ pos,
    __half* __restrict__ probs_f16,
    int B, int n_head, int swa_window, int span_start, int span_len, int stride_k, int raw_valid_start
) {
    __shared__ float s_tmp[4];
    __shared__ float s_mmax;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_head || b >= B) return;

    const int cur_pos = pos[b];
    const int raw_start = min(cur_pos + 1, max(raw_valid_start, max(0, cur_pos - swa_window + 1)));
    const int j_lo = max(0, raw_start - span_start);
    const int j_hi = min(span_len - 1, cur_pos - span_start);

    const float* s_row = scores + ((size_t)b * n_head + h) * stride_k;
    __half* p_row = probs_f16 + ((size_t)b * n_head + h) * stride_k;
    const float sink = attn_sinks[h];

    float mx = sink;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        mx = fmaxf(mx, s_row[j]);
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) s_tmp[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? s_tmp[lane] : -INFINITY;
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (lane == 0) s_mmax = v;
    }
    __syncthreads();
    const float m_max = s_mmax;

    float l_sum = 0.0f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        l_sum += expf(s_row[j] - m_max);
    }
    l_sum = warp_reduce_sum(l_sum);
    if (lane == 0) s_tmp[warp] = l_sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? s_tmp[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) s_tmp[0] = 1.0f / (v + expf(sink - m_max));
    }
    __syncthreads();
    const float inv_l = s_tmp[0];

    for (int j = threadIdx.x; j < stride_k; j += blockDim.x) {
        float pv = 0.0f;
        if (j >= j_lo && j <= j_hi) {
            pv = expf(s_row[j] - m_max) * inv_l;
        }
        p_row[j] = __float2half(pv);
    }
}

__global__ void k_dsv41_attn_f16(
    const float* __restrict__ q,
    const __half* __restrict__ raw_ring,
    const __half* __restrict__ comp_cache,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    const float* __restrict__ attn_sinks,
    float* __restrict__ out,
    int nt, int n_head, int head_dim, int swa_window, int raw_ring_size,
    int comp_stride, int k_sel, float kq_scale, int raw_valid_start
) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_ew[8];
    __shared__ float s_inv_l;
    __shared__ float s_acc[8][512];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int n_warps = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_head || t >= nt) return;

    const float* q_ptr = q + ((size_t)t * n_head + h) * head_dim;
    float q_r[16];
    float acc[16];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int d = (u * 32 + lane) * 2;
        q_r[2 * u]     = q_ptr[d];
        q_r[2 * u + 1] = q_ptr[d + 1];
        acc[2 * u]     = 0.0f;
        acc[2 * u + 1] = 0.0f;
    }

    float m = (warp == 0) ? attn_sinks[h] : -INFINITY;
    float l = (warp == 0) ? 1.0f : 0.0f;

    const int cur_pos = pos[t];
    const int raw_start = min(cur_pos + 1, max(raw_valid_start, max(0, cur_pos - swa_window + 1)));

    for (int p = raw_start + warp; p <= cur_pos; p += n_warps) {
        const __half2* k2 = reinterpret_cast<const __half2*>(raw_ring + (size_t)(p % raw_ring_size) * head_dim);
        float k_r[16];
        float dp = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float2 kf = __half22float2(__ldg(k2 + u * 32 + lane));
            k_r[2 * u]     = kf.x;
            k_r[2 * u + 1] = kf.y;
            dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
        }
        const float score = warp_reduce_sum(dp) * kq_scale;
        const float m_new = fmaxf(m, score);
        const float exp_m = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float exp_s = expf(score - m_new);
        l = l * exp_m + exp_s;
        m = m_new;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc[d] = acc[d] * exp_m + k_r[d] * exp_s;
        }
    }

    if (comp_cache != nullptr && topk_ids != nullptr && n_visible != nullptr) {
        const int nv = n_visible[t];
        const int lim = min(nv, k_sel);
        const int32_t* row_ids = topk_ids + (size_t)t * k_sel;
        for (int idx = warp; idx < lim; idx += n_warps) {
            const int row = row_ids[idx];
            if (row < 0) continue;
            const __half2* k2 = reinterpret_cast<const __half2*>(comp_cache + (size_t)row * comp_stride);
            float k_r[16];
            float dp = 0.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 kf = __half22float2(__ldg(k2 + u * 32 + lane));
                k_r[2 * u]     = kf.x;
                k_r[2 * u + 1] = kf.y;
                dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
            }
            const float score = warp_reduce_sum(dp) * kq_scale;
            const float m_new = fmaxf(m, score);
            const float exp_m = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float exp_s = expf(score - m_new);
            l = l * exp_m + exp_s;
            m = m_new;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                acc[d] = acc[d] * exp_m + k_r[d] * exp_s;
            }
        }
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int d = (u * 32 + lane) * 2;
        s_acc[warp][d]     = acc[2 * u];
        s_acc[warp][d + 1] = acc[2 * u + 1];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float m_g = s_m[0];
        for (int w = 1; w < n_warps; ++w) m_g = fmaxf(m_g, s_m[w]);
        float l_tot = 0.0f;
        for (int w = 0; w < 8; ++w) {
            const float e = (w < n_warps && s_l[w] > 0.0f) ? expf(s_m[w] - m_g) : 0.0f;
            s_ew[w] = e;
            l_tot += (w < n_warps) ? (e * s_l[w]) : 0.0f;
        }
        s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();
    const float inv_l = s_inv_l;

    float* out_ptr = out + ((size_t)t * n_head + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = 0.0f;
        for (int w = 0; w < n_warps; ++w) v += s_ew[w] * s_acc[w][d];
        out_ptr[d] = v * inv_l;
    }
}

struct __align__(8) block_q8_1_dsv {
    float2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ uint16_t load_u16_aligned2(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t load_u32_aligned2(const uint8_t* p) {
    const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}

__device__ __forceinline__ int apply_sign4_i8(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t msb = ones << 7;
    const uint32_t mask = (msb - ones) | msb;
    return (int)((g ^ mask) + ones);
}

__global__ void k_quantize_q8_1(
    const float* __restrict__ x,
    uint8_t* __restrict__ q8_1_out,
    int rows, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb = K >> 5;
    if (blk_idx >= rows * nb) return;

    const float v = x[(size_t)blk_idx * 32 + lane];
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    const float sum_q = warp_reduce_sum((float)q);

    block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(q8_1_out) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) {
        out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_hc_pre_rms_norm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ pre,
    const float* __restrict__ w,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8_1,
    int nt, int dim, float eps, int take0
) {
    __shared__ float s_sum[16];
    __shared__ float s_scale;
    const int t = blockIdx.x;
    if (t >= nt) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb32 = dim >> 5;

    const float* x0 = x + ((size_t)t * 4 + 0) * dim;
    const float* x1 = x0 + dim;
    const float* x2 = x1 + dim;
    const float* x3 = x2 + dim;
    float p0 = 1.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    if (!take0) {
        p0 = pre[t * 4 + 0];
        p1 = pre[t * 4 + 1];
        p2 = pre[t * 4 + 2];
        p3 = pre[t * 4 + 3];
    }

    float vals[10];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int blk = warp + k * 16;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            float v;
            if (take0) {
                v = __ldg(x0 + d);
            } else {
                v = p0 * __ldg(x0 + d) + p1 * __ldg(x1 + d) + p2 * __ldg(x2 + d) + p3 * __ldg(x3 + d);
            }
            vals[k] = v;
            ss += v * v;
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_scale = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float scale = s_scale;

    float* yf_row = (y_f32 != nullptr) ? (y_f32 + (size_t)t * dim) : nullptr;
    block_q8_1_dsv* yq_row = (y_q8_1 != nullptr) ? (reinterpret_cast<block_q8_1_dsv*>(y_q8_1) + (size_t)t * nb32) : nullptr;

    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int blk = warp + k * 16;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            const float yv = vals[k] * scale * __ldg(w + d);
            if (yf_row != nullptr) yf_row[d] = yv;
            if (yq_row != nullptr) {
                const float amax = warp_reduce_max(fabsf(yv));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(yv * id);
                q = max(-127, min(127, q));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_dsv* out = yq_row + blk;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
        }
    }
}

__global__ void k_rms_norm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8_1,
    int rows, int dim, float eps
) {
    __shared__ float s_sum[8];
    __shared__ float s_scale;
    const int r = blockIdx.x;
    if (r >= rows) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb32 = dim >> 5;

    const float* xr = x + (size_t)r * dim;
    float vals[5];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int blk = warp + k * 8;
        if (blk < nb32) {
            const float v = __ldg(xr + blk * 32 + lane);
            vals[k] = v;
            ss += v * v;
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_scale = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float scale = s_scale;

    float* yf_row = (y_f32 != nullptr) ? (y_f32 + (size_t)r * dim) : nullptr;
    block_q8_1_dsv* yq_row = reinterpret_cast<block_q8_1_dsv*>(y_q8_1) + (size_t)r * nb32;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int blk = warp + k * 8;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            const float yv = vals[k] * scale * ((w != nullptr) ? __ldg(w + d) : 1.0f);
            if (yf_row != nullptr) yf_row[d] = yv;
            const float amax = warp_reduce_max(fabsf(yv));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(yv * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = yq_row + blk;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
    }
}

__global__ void k_rope_dsv41_to_q8_1(
    const float* __restrict__ x,
    const int32_t* __restrict__ pos,
    uint8_t* __restrict__ q8_1_out,
    int n_tokens, int n_heads, int head_dim, int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float sin_sign
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int blks_per_head = head_dim >> 5;
    const int total_blks = n_tokens * n_heads * blks_per_head;
    if (blk_idx >= total_blks) return;

    float v = __ldg(x + (size_t)blk_idx * 32 + lane);
    const int b_in_head = blk_idx % blks_per_head;
    const int nope_blks = n_nope >> 5;
    if (b_in_head >= nope_blks) {
        const int ht = blk_idx / blks_per_head;
        const int t = ht / n_heads;
        const int pair = ((b_in_head - nope_blks) << 4) + (lane >> 1);
        const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
        if (pair < (n_rot >> 1)) {
            float c, s;
            dsv41_rope_cs(
                pair, pos[t], n_rot,
                freq_base, freq_scale, ext_factor, attn_factor,
                n_ctx_orig, beta_fast, beta_slow, sin_sign,
                &c, &s
            );
            v = ((lane & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
        }
    }

    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    const float sum_q = warp_reduce_sum((float)q);

    block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(q8_1_out) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) {
        out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void __launch_bounds__(256, 4) k_dsv41_attn_mqa_f16(
    const float* __restrict__ q,
    const __half* __restrict__ raw_ring,
    const __half* __restrict__ comp_cache,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    const float* __restrict__ attn_sinks,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int nt, int n_head, int head_dim, int swa_window, int raw_ring_size,
    int comp_stride, int k_sel, float kq_scale, int split_kv, int raw_valid_start
) {
    __shared__ __half s_kv[8][512];
    __shared__ uint8_t s_valid[8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 8 + warp;
    const int split_id = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= nt) return;

    const int cur_pos = pos[t];
    const int raw_start = min(cur_pos + 1, max(raw_valid_start, max(0, cur_pos - swa_window + 1)));
    const int n_raw = max(0, cur_pos - raw_start + 1);
    const int n_comp = (comp_cache != nullptr && topk_ids != nullptr && n_visible != nullptr)
        ? min(n_visible[t], k_sel)
        : 0;
    const int n_total = n_raw + n_comp;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);
    const int32_t* row_ids = (n_comp > 0) ? (topk_ids + (size_t)t * k_sel) : nullptr;

    float q_r[16];
    float acc[16];
    if (h < n_head) {
        const float2* q2 = reinterpret_cast<const float2*>(q + ((size_t)t * n_head + h) * head_dim);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float2 qv = __ldg(q2 + u * 32 + lane);
            q_r[2 * u]     = qv.x;
            q_r[2 * u + 1] = qv.y;
            acc[2 * u]     = 0.0f;
            acc[2 * u + 1] = 0.0f;
        }
    }

    float m = (split_id == 0 && h < n_head) ? attn_sinks[h] : -INFINITY;
    float l = (split_id == 0 && h < n_head) ? 1.0f : 0.0f;

    const int load_r = warp;
    const int load_c = lane;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (load_r < k_cnt) {
            const int k_idx = k0 + load_r;
            const __half* src = nullptr;
            if (k_idx < n_raw) {
                src = raw_ring + (size_t)((raw_start + k_idx) % raw_ring_size) * head_dim;
            } else {
                const int row = row_ids[k_idx - n_raw];
                if (row >= 0) {
                    src = comp_cache + (size_t)row * comp_stride;
                }
            }
            if (load_c == 0) s_valid[load_r] = (src != nullptr) ? 1u : 0u;
            if (src != nullptr) {
                const uint4* s4 = reinterpret_cast<const uint4*>(src);
                uint4* d4 = reinterpret_cast<uint4*>(&s_kv[load_r][0]);
                d4[load_c]      = __ldg(s4 + load_c);
                d4[load_c + 32] = __ldg(s4 + load_c + 32);
            }
        }
        __syncthreads();

        if (h < n_head) {
            for (int r = 0; r < k_cnt; ++r) {
                if (!s_valid[r]) continue;
                const __half2* k2 = reinterpret_cast<const __half2*>(&s_kv[r][0]);
                float dp = 0.0f;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float2 kf = __half22float2(k2[u * 32 + lane]);
                    dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
                }
                const float score = warp_reduce_sum(dp) * kq_scale;
                const float m_new = fmaxf(m, score);
                const float exp_m = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                const float exp_s = expf(score - m_new);
                l = l * exp_m + exp_s;
                m = m_new;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float2 kf = __half22float2(k2[u * 32 + lane]);
                    acc[2 * u]     = acc[2 * u] * exp_m + kf.x * exp_s;
                    acc[2 * u + 1] = acc[2 * u + 1] * exp_m + kf.y * exp_s;
                }
            }
        }
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (h >= n_head) return;

    if (split_kv == 1) {
        const float inv_l = 1.0f / l;
        float2* out2 = reinterpret_cast<float2*>(part_acc + ((size_t)t * n_head + h) * head_dim);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            out2[u * 32 + lane] = make_float2(acc[2 * u] * inv_l, acc[2 * u + 1] * inv_l);
        }
    } else {
        const size_t slot = ((size_t)t * n_head + h) * (size_t)split_kv + (size_t)split_id;
        if (lane == 0) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
        float2* dst2 = reinterpret_cast<float2*>(part_acc + slot * head_dim);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            dst2[u * 32 + lane] = make_float2(acc[2 * u], acc[2 * u + 1]);
        }
    }
}

__global__ void k_dsv41_attn_split_reduce(
    const float* __restrict__ part_acc,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const int32_t* __restrict__ pos,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int nt, int n_head, int head_dim, int split_kv,
    int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow
) {
    __shared__ float s_ew[16];
    __shared__ float s_inv_l;

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_head || t >= nt) return;

    const size_t base_slot = ((size_t)t * n_head + h) * (size_t)split_kv;
    if (threadIdx.x == 0) {
        float m_g = part_m[base_slot];
        for (int s = 1; s < split_kv; ++s) {
            m_g = fmaxf(m_g, part_m[base_slot + s]);
        }
        float l_tot = 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            const float ls = part_l[base_slot + s];
            const float w = (ls > 0.0f) ? expf(part_m[base_slot + s] - m_g) : 0.0f;
            s_ew[s] = w;
            l_tot += w * ls;
        }
        s_inv_l = 1.0f / l_tot;
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nope_blks = n_nope >> 5;
    const int blks_per_head = head_dim >> 5;
    const int pos_t = (out_q8_1 != nullptr) ? pos[t] : 0;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int b_in_head = warp * 2 + p;
        const int d = b_in_head * 32 + lane;
        float v = 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            const float w = s_ew[s];
            if (w != 0.0f) {
                v += w * __ldg(part_acc + (base_slot + (size_t)s) * head_dim + d);
            }
        }
        v *= inv_l;

        if (out_q8_1 != nullptr) {
            if (b_in_head >= nope_blks) {
                const int pair = ((b_in_head - nope_blks) << 4) + (lane >> 1);
                const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
                if (pair < (n_rot >> 1)) {
                    float c, s_val;
                    dsv41_rope_cs(
                        pair, pos_t, n_rot,
                        freq_base, freq_scale, ext_factor, attn_factor,
                        n_ctx_orig, beta_fast, beta_slow, -1.0f,
                        &c, &s_val
                    );
                    v = ((lane & 1) == 0) ? (v * c - partner * s_val) : (partner * s_val + v * c);
                }
            }
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(out_q8_1)
                + ((size_t)t * n_head + h) * blks_per_head + b_in_head;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        } else {
            out_f32[((size_t)t * n_head + h) * head_dim + d] = v;
        }
    }
}

__device__ __forceinline__ void q5k_unpack_scales_fast(
    uint4 hdr, int j, float* d_sc0, float* d_sc1, float* dm_m0, float* dm_m1
) {
    const float2 dm = __half22float2(__halves2half2(
        __ushort_as_half((uint16_t)(hdr.x & 0xffffu)),
        __ushort_as_half((uint16_t)(hdr.x >> 16))
    ));
    uint32_t sc0, m0, sc1, m1;
    if (j < 2) {
        const int sh = j << 4;
        const uint32_t y_s = hdr.y >> sh;
        const uint32_t z_s = hdr.z >> sh;
        sc0 = y_s & 63u;
        sc1 = (y_s >> 8) & 63u;
        m0  = z_s & 63u;
        m1  = (z_s >> 8) & 63u;
    } else {
        const int sh = (j - 2) << 4;
        const uint32_t y_s = hdr.y >> sh;
        const uint32_t z_s = hdr.z >> sh;
        const uint32_t w_s = hdr.w >> sh;
        const uint32_t b0 = w_s & 0xffu;
        const uint32_t b1 = (w_s >> 8) & 0xffu;
        sc0 = (b0 & 0x0fu) | ((y_s & 0xc0u) >> 2);
        m0  = (b0 >> 4)    | ((z_s & 0xc0u) >> 2);
        sc1 = (b1 & 0x0fu) | (((y_s >> 8) & 0xc0u) >> 2);
        m1  = (b1 >> 4)    | (((z_s >> 8) & 0xc0u) >> 2);
    }
    *d_sc0 = dm.x * (float)sc0;
    *d_sc1 = dm.x * (float)sc1;
    *dm_m0 = dm.y * (float)m0;
    *dm_m1 = dm.y * (float)m1;
}

__global__ void __launch_bounds__(256, 2) k_dsv41_mla_latent_frontend(
    float* __restrict__ qr,
    const float* __restrict__ q_norm_w,
    uint8_t* __restrict__ qr_q8_1,
    float* __restrict__ kv_cur,
    const float* __restrict__ kv_norm_w,
    __half* __restrict__ raw_ring,
    const int32_t* __restrict__ pos,
    int rows, int q_dim, int kv_dim, int n_nope, int n_rot, int raw_ring_size,
    float rms_eps,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow
) {
    __shared__ float s_qsum[8];
    __shared__ float s_qscale;
    __shared__ float s_kvsum[8];
    __shared__ float s_kvscale;

    const int r = (int)blockIdx.x;
    if (r >= rows) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = q_dim >> 5;

    float* qr_row = qr + (size_t)r * (size_t)q_dim;
    float q_vals[5];
    float q_ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int blk = warp + k * 8;
        if (blk < nb32) {
            const float v = __ldg(qr_row + blk * 32 + lane);
            q_vals[k] = v;
            q_ss += v * v;
        }
    }
    q_ss = warp_reduce_sum(q_ss);
    if (lane == 0) s_qsum[warp] = q_ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_qsum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_qscale = rsqrtf(v / (float)q_dim + rms_eps);
    }
    __syncthreads();
    const float q_scale = s_qscale;

    block_q8_1_dsv* yq_row = (qr_q8_1 != nullptr)
        ? (reinterpret_cast<block_q8_1_dsv*>(qr_q8_1) + (size_t)r * (size_t)nb32)
        : nullptr;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int blk = warp + k * 8;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            const float yv = q_vals[k] * q_scale * ((q_norm_w != nullptr) ? __ldg(q_norm_w + d) : 1.0f);
            qr_row[d] = yv;
            if (yq_row != nullptr) {
                const float amax = warp_reduce_max(fabsf(yv));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(yv * id);
                q = max(-127, min(127, q));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_dsv* out = yq_row + blk;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
        }
    }

    float* kv_row = kv_cur + (size_t)r * (size_t)kv_dim;
    const int d0 = tid * 2;
    const float kv0 = __ldg(kv_row + d0);
    const float kv1 = __ldg(kv_row + d0 + 1);
    float kv_ss = warp_reduce_sum(kv0 * kv0 + kv1 * kv1);
    if (lane == 0) s_kvsum[warp] = kv_ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_kvsum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_kvscale = rsqrtf(v / (float)kv_dim + rms_eps);
    }
    __syncthreads();
    const float kv_scale = s_kvscale;

    float y0 = kv0 * kv_scale * ((kv_norm_w != nullptr) ? __ldg(kv_norm_w + d0) : 1.0f);
    float y1 = kv1 * kv_scale * ((kv_norm_w != nullptr) ? __ldg(kv_norm_w + d0 + 1) : 1.0f);
    if (raw_ring != nullptr) {
        const int pos_r = pos[r];
        if (d0 >= n_nope && d0 < n_nope + n_rot) {
            const int pair = (d0 - n_nope) >> 1;
            float c, s;
            dsv41_rope_cs(
                pair, pos_r, n_rot,
                freq_base, freq_scale, ext_factor, attn_factor,
                n_ctx_orig, beta_fast, beta_slow, 1.0f,
                &c, &s
            );
            const float r0 = y0 * c - y1 * s;
            const float r1 = y0 * s + y1 * c;
            y0 = r0;
            y1 = r1;
        }
        kv_row[d0] = y0;
        kv_row[d0 + 1] = y1;
        const int slot = pos_r % raw_ring_size;
        const __half2 h2 = __floats2half2_rn(y0, y1);
        reinterpret_cast<__half2*>(raw_ring + (size_t)slot * (size_t)kv_dim)[tid] = h2;
    } else {
        kv_row[d0] = y0;
        kv_row[d0 + 1] = y1;
    }
}

}
