extern "C" {

__global__ void k_nc_mtp_concat_rmsnorm_eh(
    const float* __restrict__ e_raw,
    const float* __restrict__ h_prev,
    const float* __restrict__ enorm_w,
    const float* __restrict__ hnorm_w,
    float* __restrict__ eh_out,
    uint8_t* __restrict__ eh_out_q8_1,
    int M,
    int D,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int t = (int)blockIdx.x;
    const int half_sel = (int)blockIdx.y;
    if (t >= M || half_sel > 1 || D <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;

    const float* xr = (half_sel == 0)
        ? (e_raw + (size_t)t * (size_t)D)
        : (h_prev + (size_t)t * (size_t)D);
    const float* wr = (half_sel == 0) ? enorm_w : hnorm_w;
    float* yr = eh_out + (size_t)t * (size_t)(2 * D) + (size_t)half_sel * (size_t)D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += (int)blockDim.x) {
        const float v = __ldg(xr + d);
        ss = fmaf(v, v, ss);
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
            s_inv = rsqrtf((tot / (float)D) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if (eh_out_q8_1 == nullptr) {
        for (int d = tid; d < D; d += (int)blockDim.x) {
            const float wi = (wr != nullptr) ? __ldg(wr + d) : 1.0f;
            yr[d] = __ldg(xr + d) * inv * wi;
        }
        return;
    }

    const int nb32 = D >> 5;
    nc_block_q8_1* qr = reinterpret_cast<nc_block_q8_1*>(eh_out_q8_1)
        + (size_t)t * (size_t)(2 * nb32) + (size_t)half_sel * (size_t)nb32;
    for (int blk = wid; blk < nb32; blk += n_warps) {
        const int d = blk * 32 + lane;
        const float wi = (wr != nullptr) ? __ldg(wr + d) : 1.0f;
        const float v = __ldg(xr + d) * inv * wi;
        yr[d] = v;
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

__global__ void __launch_bounds__(256, 4) k_nc_argmax_s1(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int M,
    int vocab_size
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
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

    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (int i = start + tid; i < end; i += 256) {
        const float v = __ldg(row + i);
        if (!isnan(v) && (best_i < 0 || v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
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
            const size_t out_off = (size_t)t * (size_t)n_blocks + (size_t)blockIdx.x;
            part_val[out_off] = bv;
            part_idx[out_off] = bi;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_argmax_s2(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ out_token_id,
    float* __restrict__ out_max_val,
    int M,
    int n_blocks
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int t = (int)blockIdx.x;
    if (t >= M || n_blocks <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* pv = part_val + (size_t)t * (size_t)n_blocks;
    const int32_t* pi = part_idx + (size_t)t * (size_t)n_blocks;

    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (int i = tid; i < n_blocks; i += 256) {
        const float v = __ldg(pv + i);
        const int32_t idx = __ldg(pi + i);
        if (idx >= 0 && (best_i < 0 || v > best_v || (v == best_v && idx < best_i))) {
            best_v = v;
            best_i = idx;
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
            out_token_id[t] = (bi >= 0) ? bi : 0;
            if (out_max_val != nullptr) {
                out_max_val[t] = bv;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_nc_logits_topk_s1(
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
            const uint32_t key = nc_f32_to_sortable_u32(__ldg(row + start + j));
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
        const uint32_t key = nc_f32_to_sortable_u32(__ldg(row + start + j));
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
        const uint32_t key = nc_f32_to_sortable_u32(v);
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

__global__ void __launch_bounds__(256, 2) k_nc_logits_topk_s2(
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
