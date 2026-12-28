extern "C" {

__global__ void __launch_bounds__(256, 2) k_qsa_prep_qkv_write_q8_step(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ vram_kv_base,
    uint8_t* __restrict__ host_kv_base,
    const int* __restrict__ page_table,
    const int* __restrict__ d_step,
    int M, int start_pos_fb, int H_q, int H_kv, int head_dim, int n_rot, float theta, float eps, int rope_neox, int kv_rot
) {
    __shared__ float s_w[8];
    __shared__ float s_vec[256];
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int start_pos = (d_step != nullptr) ? __ldg(d_step) : start_pos_fb;
    const int pos = start_pos + t;

    if (item < H_q) {
        const int h = item;
        const float* src = q_full + (size_t)t * (size_t)H_q * (size_t)(2 * head_dim) + (size_t)h * (size_t)(2 * head_dim);
        const float qv = src[tid];
        const float gv = src[head_dim + tid];
        gate_out[(size_t)t * (size_t)H_q * head_dim + (size_t)h * head_dim + tid] = gv;
        float ss = warp_reduce_sum(qv * qv);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = qv * s_w[0] * q_norm_w[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float out_v = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        if (kv_rot != 0) {
            __syncthreads();
            s_vec[tid] = out_v;
            __syncthreads();
            fwht256_smem(s_vec, tid);
            out_v = s_vec[tid];
        }
        q_out[(size_t)t * (size_t)H_q * head_dim + (size_t)h * head_dim + tid] = out_v;
    } else if (item < H_q + H_kv) {
        const int hkv = item - H_q;
        const size_t row_stride = (size_t)H_kv * 2 * 272;

        const float* ks = k_in + (size_t)t * (size_t)H_kv * head_dim + (size_t)hkv * head_dim;
        const float kv = ks[tid];
        float ss = warp_reduce_sum(kv * kv);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = kv * s_w[0] * k_norm_w[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float k_rot = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                k_rot = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                k_rot = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        if (kv_rot != 0) {
            __syncthreads();
            s_vec[tid] = k_rot;
            __syncthreads();
            fwht256_smem(s_vec, tid);
            k_rot = s_vec[tid];
        }
        float vv = v_in[(size_t)t * (size_t)H_kv * head_dim + (size_t)hkv * head_dim + tid];
        if (kv_rot != 0) {
            __syncthreads();
            s_vec[tid] = vv;
            __syncthreads();
            fwht256_smem(s_vec, tid);
            vv = s_vec[tid];
        }

        const float kamax = warp_reduce_max(fabsf(k_rot));
        const float kd = kamax / 127.0f;
        const float kid = (kd > 0.0f) ? (127.0f / kamax) : 0.0f;
        const int kq = max(-127, min(127, __float2int_rn(k_rot * kid)));
        const __half kdh = __float2half_rn(kd);

        const float vamax = warp_reduce_max(fabsf(vv));
        const float vd = vamax / 127.0f;
        const float vid = (vd > 0.0f) ? (127.0f / vamax) : 0.0f;
        const int vq = max(-127, min(127, __float2int_rn(vv * vid)));
        const __half vdh = __float2half_rn(vd);

        if (host_kv_base != nullptr) {
            uint8_t* hcell = host_kv_base + (size_t)pos * row_stride;
            uint8_t* hkdst = hcell + (size_t)hkv * 272;
            uint8_t* hvdst = hcell + (size_t)(H_kv + hkv) * 272;
            hkdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)kq;
            hvdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)vq;
            if (lane == 0) {
                *reinterpret_cast<__half*>(hkdst + warp * 34) = kdh;
                *reinterpret_cast<__half*>(hvdst + warp * 34) = vdh;
            }
        }
        if (vram_kv_base != nullptr) {
            long long vrow = -1;
            if (page_table != nullptr) {
                const int sl = page_table[pos >> 5];
                if (sl >= 0) vrow = ((long long)sl << 5) | (pos & 31);
            } else {
                vrow = (long long)pos;
            }
            if (vrow >= 0) {
                uint8_t* vcell = vram_kv_base + (size_t)vrow * row_stride;
                uint8_t* vkdst = vcell + (size_t)hkv * 272;
                uint8_t* vvdst = vcell + (size_t)(H_kv + hkv) * 272;
                vkdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)kq;
                vvdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)vq;
                if (lane == 0) {
                    *reinterpret_cast<__half*>(vkdst + warp * 34) = kdh;
                    *reinterpret_cast<__half*>(vvdst + warp * 34) = vdh;
                }
            }
        }
    }
}

__global__ void k_qsa_idx_prep_q_and_pool_k_step(
    const float* __restrict__ q_idx_raw,
    const float* __restrict__ k_idx_raw,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ k_raw_ring,
    __half* __restrict__ k_pool_out,
    float* __restrict__ q_idx_out,
    const int* __restrict__ d_step,
    int M, int start_pos_fb, int n_rot, float theta, float eps, int rope_neox
) {
    __shared__ float s_w[4];
    __shared__ float s_vec[128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
    const int start_pos = (d_step != nullptr) ? __ldg(d_step) : start_pos_fb;
    const int pos = start_pos + t;

    if (item < 4) {
        const float v = q_idx_raw[(size_t)t * 512 + (size_t)item * 128 + tid];
        float ss = warp_reduce_sum(v * v);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
        }
        __syncthreads();
        s_vec[tid] = v * s_w[0] * idx_q_norm[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float out_v = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        q_idx_out[(size_t)t * 512 + (size_t)item * 128 + tid] = out_v;
    } else if (item == 4 && t == 0) {
        for (int s_i = 0; s_i < M; ++s_i) {
            const int p = start_pos + s_i;
            const int slot = p & 3;
            k_raw_ring[(size_t)slot * 128 + tid] = k_idx_raw[(size_t)s_i * 128 + tid];
            __syncthreads();
            if (slot == 3) {
                const int b = p >> 2;
                const float mean_v = 0.25f * (
                    k_raw_ring[0 * 128 + tid] + k_raw_ring[1 * 128 + tid] +
                    k_raw_ring[2 * 128 + tid] + k_raw_ring[3 * 128 + tid]
                );
                float ss = warp_reduce_sum(mean_v * mean_v);
                if (lane == 0) s_w[warp] = ss;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < 4) ? s_w[lane] : 0.0f;
                    tot = warp_reduce_sum(tot);
                    if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
                }
                __syncthreads();
                s_vec[tid] = mean_v * s_w[0] * idx_k_norm[tid];
                __syncthreads();
                const int half_rot = n_rot >> 1;
                float out_v = s_vec[tid];
                if (tid < n_rot) {
                    if (rope_neox != 0) {
                        const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                        float c, s;
                        qwen4_rope_cs(b * 4, pair, n_rot, theta, c, s);
                        out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                                 : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
                    } else {
                        const int pair = tid >> 1;
                        float c, s;
                        qwen4_rope_cs(b * 4, pair, n_rot, theta, c, s);
                        out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                                 : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
                    }
                }
                k_pool_out[(size_t)b * 128 + tid] = __float2half_rn(out_v);
                __syncthreads();
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_qsa_idx_score_blocks_step(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_pool,
    float* __restrict__ scores_out,
    const int* __restrict__ d_step
) {
    const int q_pos = __ldg(d_step);
    const int n_kv = q_pos + 1;
    if (n_kv <= 2051) return;
    const int n_blocks = n_kv >> 2;

    __shared__ float s_q[4][128];
    for (int i = threadIdx.x; i < 512; i += 256) {
        s_q[i >> 7][i & 127] = q_idx[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 8;
    for (int b = blockIdx.x * 8 + warp; b < n_blocks; b += stride) {
        const __half* kp = k_pool + (size_t)b * 128;
        const float k0 = __half2float(__ldg(kp + lane));
        const float k1 = __half2float(__ldg(kp + 32 + lane));
        const float k2 = __half2float(__ldg(kp + 64 + lane));
        const float k3 = __half2float(__ldg(kp + 96 + lane));
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d = s_q[h][lane] * k0 + s_q[h][32 + lane] * k1
                    + s_q[h][64 + lane] * k2 + s_q[h][96 + lane] * k3;
            d = warp_reduce_sum(d);
            if (lane == 0) total += fmaxf(d, 0.0f);
        }
        if (lane == 0) scores_out[b] = total;
    }
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_sample_batch(
    const float* __restrict__ scores,
    int* __restrict__ out_blks,
    int n_q, int n_blocks, int score_stride, int k_blk
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint32_t* s_keys = reinterpret_cast<uint32_t*>(smem_raw);
    int* s_ids = reinterpret_cast<int*>(smem_raw + 8192);
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw + 16384);
    int* s_ctl = reinterpret_cast<int*>(smem_raw + 17408);

    const int qi = blockIdx.x;
    if (qi >= n_q) return;
    topk_sample_emit_blks<false>(
        scores + (size_t)qi * score_stride,
        n_blocks,
        k_blk,
        out_blks + (size_t)qi * k_blk,
        s_keys,
        s_ids,
        s_hist,
        s_ctl,
        threadIdx.x
    );
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_sample_step(
    const float* __restrict__ scores,
    int* __restrict__ out_cells,
    const int* __restrict__ d_step,
    int k_blk, int q_pos_fb
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint32_t* s_keys = reinterpret_cast<uint32_t*>(smem_raw);
    int* s_ids = reinterpret_cast<int*>(smem_raw + 8192);
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw + 16384);
    int* s_ctl = reinterpret_cast<int*>(smem_raw + 17408);

    const int tid = threadIdx.x;
    const int q_pos = (d_step != nullptr) ? __ldg(d_step) : q_pos_fb;
    const int n_kv = q_pos + 1;
    if (n_kv <= 2051) return;
    const int n_blocks = n_kv >> 2;
    topk_sample_emit_blks<true>(scores, n_blocks, k_blk, out_cells, s_keys, s_ids, s_hist, s_ctl, tid);
    const int tail_start = (n_kv >> 2) << 2;
    const int tail_cnt = n_kv - tail_start;
    if (tid < 3) {
        out_cells[k_blk * 4 + tid] = (tid < tail_cnt) ? (tail_start + tid) : -1;
    }
}

__global__ void __launch_bounds__(1024, 1) k_kv_clock_resolve(
    int* __restrict__ page_table,
    int* __restrict__ slot_block,
    int* __restrict__ slot_stamp,
    int* __restrict__ slot_ref,
    int* __restrict__ miss_block,
    int* __restrict__ miss_slot,
    int* __restrict__ ctl,
    const int* __restrict__ cell_ids,
    const int* __restrict__ d_step,
    int n_slots, int n_cells_in, int start_pos_fb, int n_q
) {
    __shared__ int s_warp[32];
    __shared__ int s_nmiss;
    __shared__ int s_cut;

    const int tid = threadIdx.x;
    const int epoch = ctl[0] + 1;
    if (tid == 0) s_nmiss = 0;
    __syncthreads();

    if (cell_ids == nullptr) {
        const int end_pos = ((d_step != nullptr) ? __ldg(d_step) : start_pos_fb) + n_q;
        const int n_pages = (end_pos + 31) >> 5;
        for (int b = tid; b < n_pages; b += 1024) {
            const int sl = page_table[b];
            if (sl >= 0) {
                slot_stamp[sl] = epoch;
                slot_ref[sl] = 1;
            } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < n_slots) {
                    miss_block[idx] = b;
                } else {
                    page_table[b] = -1;
                }
            }
        }
    } else if (d_step != nullptr && __ldg(d_step) + 1 <= 2051) {
        const int n_pages = (__ldg(d_step) + 32) >> 5;
        for (int b = tid; b < n_pages; b += 1024) {
            const int sl = page_table[b];
            if (sl >= 0) {
                slot_stamp[sl] = epoch;
                slot_ref[sl] = 1;
            } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < n_slots) {
                    miss_block[idx] = b;
                } else {
                    page_table[b] = -1;
                }
            }
        }
    } else {
        const int total = n_q * n_cells_in;
        for (int i = tid; i < total; i += 1024) {
            const int cell = cell_ids[i];
            if (cell < 0) continue;
            const int b = cell >> 5;
            const int sl = page_table[b];
            if (sl >= 0) {
                slot_stamp[sl] = epoch;
                slot_ref[sl] = 1;
            } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < n_slots) {
                    miss_block[idx] = b;
                } else {
                    page_table[b] = -1;
                }
            }
        }
    }
    __syncthreads();

    const int need = min(s_nmiss, n_slots);
    int hand = ctl[1];
    int got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n_slots; scanned += 1024) {
        const int j = (hand + tid) % n_slots;
        const bool in_range = tid < n_slots;
        const bool mine = in_range && (slot_stamp[j] == epoch);
        const bool cand = in_range && !mine && (slot_block[j] < 0 || slot_ref[j] == 0);
        int total_c = 0;
        const int rank = block_scan_1024(cand ? 1 : 0, s_warp, total_c);
        const int want = need - got;
        if (tid == 0) s_cut = min(1024, n_slots);
        __syncthreads();
        if (cand && rank == want - 1) s_cut = tid + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            miss_slot[got + rank] = j;
            slot_stamp[j] = epoch;
        } else if (in_range && tid < cut && !mine) {
            slot_ref[j] = 0;
        }
        got += (total_c < want) ? total_c : want;
        hand = (hand + cut) % n_slots;
        __syncthreads();
    }

    const int placed = (got < need) ? got : need;
    for (int k = tid; k < need; k += 1024) {
        const int b = miss_block[k];
        if (k >= placed) {
            page_table[b] = -1;
            continue;
        }
        const int sl = miss_slot[k];
        const int old = slot_block[sl];
        if (old >= 0) page_table[old] = -1;
        slot_block[sl] = b;
        slot_stamp[sl] = epoch;
        slot_ref[sl] = 1;
        page_table[b] = sl;
    }
    if (tid == 0) {
        ctl[0] = epoch;
        ctl[1] = hand;
        ctl[2] = placed;
        ctl[3] += placed;
    }
}

__global__ void __launch_bounds__(1024, 1) k_kv_clock_resolve_blks(
    int* __restrict__ page_table,
    int* __restrict__ slot_block,
    int* __restrict__ slot_stamp,
    int* __restrict__ slot_ref,
    int* __restrict__ miss_block,
    int* __restrict__ miss_slot,
    int* __restrict__ ctl,
    const int* __restrict__ group_blks,
    int n_slots, int k_blk, int start_pos, int n_q
) {
    __shared__ int s_warp[32];
    __shared__ int s_nmiss;
    __shared__ int s_cut;

    const int tid = threadIdx.x;
    const int epoch = ctl[0] + 1;
    if (tid == 0) s_nmiss = 0;
    __syncthreads();

    const int total = n_q * k_blk;
    for (int i = tid; i < total; i += 1024) {
        const int blk = group_blks[i];
        if (blk < 0) continue;
        const int b = blk >> 3;
        const int sl = page_table[b];
        if (sl >= 0) {
            slot_stamp[sl] = epoch;
            slot_ref[sl] = 1;
        } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
            const int idx = atomicAdd(&s_nmiss, 1);
            if (idx < n_slots) {
                miss_block[idx] = b;
            } else {
                page_table[b] = -1;
            }
        }
    }
    const int p0 = start_pos >> 5;
    const int p1 = (start_pos + n_q - 1) >> 5;
    for (int b = p0 + tid; b <= p1; b += 1024) {
        const int sl = page_table[b];
        if (sl >= 0) {
            slot_stamp[sl] = epoch;
            slot_ref[sl] = 1;
        } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
            const int idx = atomicAdd(&s_nmiss, 1);
            if (idx < n_slots) {
                miss_block[idx] = b;
            } else {
                page_table[b] = -1;
            }
        }
    }
    __syncthreads();

    const int need = min(s_nmiss, n_slots);
    int hand = ctl[1];
    int got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n_slots; scanned += 1024) {
        const int j = (hand + tid) % n_slots;
        const bool in_range = tid < n_slots;
        const bool mine = in_range && (slot_stamp[j] == epoch);
        const bool cand = in_range && !mine && (slot_block[j] < 0 || slot_ref[j] == 0);
        int total_c = 0;
        const int rank = block_scan_1024(cand ? 1 : 0, s_warp, total_c);
        const int want = need - got;
        if (tid == 0) s_cut = min(1024, n_slots);
        __syncthreads();
        if (cand && rank == want - 1) s_cut = tid + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            miss_slot[got + rank] = j;
            slot_stamp[j] = epoch;
        } else if (in_range && tid < cut && !mine) {
            slot_ref[j] = 0;
        }
        got += (total_c < want) ? total_c : want;
        hand = (hand + cut) % n_slots;
        __syncthreads();
    }

    const int placed = (got < need) ? got : need;
    for (int k = tid; k < need; k += 1024) {
        const int b = miss_block[k];
        if (k >= placed) {
            page_table[b] = -1;
            continue;
        }
        const int sl = miss_slot[k];
        const int old = slot_block[sl];
        if (old >= 0) page_table[old] = -1;
        slot_block[sl] = b;
        slot_stamp[sl] = epoch;
        slot_ref[sl] = 1;
        page_table[b] = sl;
    }
    if (tid == 0) {
        ctl[0] = epoch;
        ctl[1] = hand;
        ctl[2] = placed;
        ctl[3] += placed;
    }
}

__global__ void __launch_bounds__(256, 4) k_kv_clock_copy(
    const uint8_t* __restrict__ host_kv,
    uint8_t* __restrict__ vram_kv,
    const int* __restrict__ miss_block,
    const int* __restrict__ miss_slot,
    const int* __restrict__ ctl,
    int page_bytes
) {
    const int need = ctl[2];
    if (need <= 0) return;
    const int n16 = page_bytes >> 4;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = (long long)miss_block[k];
        const long long sl = (long long)miss_slot[k];
        const uint4* src = reinterpret_cast<const uint4*>(host_kv + b * (long long)page_bytes);
        uint4* dst = reinterpret_cast<uint4*>(vram_kv + sl * (long long)page_bytes);
        for (int i = threadIdx.x; i < n16; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_decode_q8_gqa_splitk(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ kv_q8_base,
    const uint8_t* __restrict__ host_kv_base,
    const int* __restrict__ page_table,
    const int* __restrict__ cell_ids,
    const int* __restrict__ d_step,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int H_q, int H_kv, int n_cells_in, int n_splits
) {
    __shared__ float s_red[8][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_p[16];

    const int hkv = blockIdx.x;
    const int sp = blockIdx.y;
    if (hkv >= H_kv || sp >= n_splits) return;
    const int G = H_q / H_kv;
    const int hq0 = hkv * G;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool use_sparse = (cell_ids != nullptr) && ((d_step != nullptr) ? (__ldg(d_step) + 1 > 2051) : true);
    const int n_cells = (d_step != nullptr)
        ? (use_sparse ? n_cells_in : (__ldg(d_step) + 1))
        : n_cells_in;

    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        q_reg[g] = (g < G) ? (Q[(size_t)(hq0 + g) * 256 + tid] * 0.0625f) : 0.0f;
        o_reg[g] = 0.0f;
    }
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    const int cells_per_split = (n_cells + n_splits - 1) / n_splits;
    const int c0 = sp * cells_per_split;
    const int c1 = min(c0 + cells_per_split, n_cells);
    const size_t row_stride = (size_t)H_kv * 2 * 272;

    for (int ci = c0; ci < c1; ++ci) {
        const int pos = use_sparse ? cell_ids[ci] : ci;
        if (pos < 0) continue;
        const uint8_t* cell = nullptr;
        if (page_table != nullptr) {
            const int sl = page_table[pos >> 5];
            if (sl >= 0) {
                const long long row = ((long long)sl << 5) | (pos & 31);
                cell = kv_q8_base + (size_t)row * row_stride;
            } else if (host_kv_base != nullptr) {
                cell = host_kv_base + (size_t)pos * row_stride;
            }
        } else {
            cell = kv_q8_base + (size_t)pos * row_stride;
        }
        if (cell == nullptr) continue;
        const uint8_t* kptr = cell + (size_t)hkv * 272;
        const uint8_t* vptr = cell + (size_t)(H_kv + hkv) * 272;

        const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kptr + warp * 34)));
        const float kval = dk * (float)(int8_t)__ldg(kptr + warp * 34 + 2 + lane);
        const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vptr + warp * 34)));
        const float vval = dv * (float)(int8_t)__ldg(vptr + warp * 34 + 2 + lane);

        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            if (g < G) {
                const float partial = warp_reduce_sum(q_reg[g] * kval);
                if (lane == 0) s_red[warp][g] = partial;
            }
        }
        __syncthreads();

        if (tid < G) {
            const float qk = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                           + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            const float m_old = s_m[tid];
            const float m_new = fmaxf(m_old, qk);
            const float alpha = expf(m_old - m_new);
            const float p = expf(qk - m_new);
            s_m[tid] = m_new;
            s_l[tid] = s_l[tid] * alpha + p;
            s_alpha[tid] = alpha;
            s_p[tid] = p;
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            if (g < G) {
                o_reg[g] = fmaf(s_p[g], vval, o_reg[g] * s_alpha[g]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        if (g < G) {
            const size_t out_idx = (size_t)(hq0 + g) * n_splits + sp;
            part_o[out_idx * 256 + tid] = o_reg[g];
            if (tid == 0) {
                part_ml[out_idx * 2 + 0] = s_m[g];
                part_ml[out_idx * 2 + 1] = s_l[g];
            }
        }
    }
}

__device__ __forceinline__ void qsa_load_tile32_raw(
    const uint8_t* const* __restrict__ s_cptr,
    size_t kv_head_off,
    int8_t* __restrict__ s_kv,
    int t
) {
    const int grp16 = t >> 4;
    const int l16 = t & 15;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int c = pass * 8 + grp16;
        const uint8_t* cell_ptr = s_cptr[c];
        uint4* dst4 = reinterpret_cast<uint4*>(s_kv + c * 272);
        if (cell_ptr != nullptr) {
            const uint4* src4 = reinterpret_cast<const uint4*>(cell_ptr + kv_head_off);
            dst4[l16] = __ldg(src4 + l16);
            if (l16 == 15) dst4[16] = __ldg(src4 + 16);
        } else {
            dst4[l16] = make_uint4(0u, 0u, 0u, 0u);
            if (l16 == 15) dst4[16] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_qsa_prompt_attn_tc_sm75(
    const float* __restrict__ Q,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ kv_q8_base,
    const uint8_t* __restrict__ host_kv_base,
    const int* __restrict__ page_table,
    const int* __restrict__ group_blks,
    float* __restrict__ attn_out,
    int M, int start_pos, int H_q, int H_kv, int k_blk
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t* s_q = reinterpret_cast<int8_t*>(smem_raw);
    float* s_qs = reinterpret_cast<float*>(smem_raw + 4224);
    int8_t* s_kv = reinterpret_cast<int8_t*>(smem_raw + 4736);
    float* s_s = reinterpret_cast<float*>(smem_raw + 13440);
    float* s_alpha = reinterpret_cast<float*>(smem_raw + 15552);
    float* s_lsum = reinterpret_cast<float*>(smem_raw + 15616);
    float* s_mrow = reinterpret_cast<float*>(smem_raw + 15680);
    const uint8_t** s_cptr = reinterpret_cast<const uint8_t**>(smem_raw + 15744);
    uint8_t* s_ok = smem_raw + 16000;

    const int qi = blockIdx.x;
    const int hkv = blockIdx.y;
    if (qi >= M || hkv >= H_kv) return;
    const int G = H_q / H_kv;
    const int hq0 = hkv * G;
    const int q_pos = start_pos + qi;
    const int n_kv = q_pos + 1;
    const bool sparse = (group_blks != nullptr) && (n_kv > 2051);
    const int tail_start = (n_kv >> 2) << 2;
    const int tail_cnt = n_kv - tail_start;
    const int n_cells = sparse ? (k_blk * 4 + tail_cnt) : n_kv;
    const int* q_blks = sparse ? (group_blks + (size_t)qi * k_blk) : nullptr;
    const size_t row_stride = (size_t)H_kv * 2 * 272;
    const size_t k_head_off = (size_t)hkv * 272;
    const size_t v_head_off = (size_t)(H_kv + hkv) * 272;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const float* q_ptr = Q + (size_t)qi * (size_t)H_q * 256 + (size_t)hq0 * 256;
    for (int blk = warp; blk < 128; blk += 4) {
        const int h = blk >> 3;
        const int g = blk & 7;
        const float qv = (h < G) ? q_ptr[(size_t)h * 256 + g * 32 + lane] : 0.0f;
        const float amax = warp_reduce_max(fabsf(qv));
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi_val = __float2int_rn(qv * inv_s);
        qi_val = max(-127, min(127, qi_val));
        s_q[h * 264 + g * 32 + lane] = (int8_t)qi_val;
        if (lane == 0) {
            s_qs[h * 8 + g] = (amax * (1.0f / 127.0f)) * (0.0625f * 1.4426950408889634f);
        }
    }
    if (t < 16) {
        s_mrow[t] = -1e30f;
        s_lsum[t] = 0.0f;
    }

    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    __syncthreads();

    auto cell_of = [&](int idx) -> int {
        if (idx >= n_cells) return -1;
        if (!sparse) return idx;
        if (idx < k_blk * 4) {
            const int b = q_blks[idx >> 2];
            return (b >= 0) ? (b * 4 + (idx & 3)) : -1;
        }
        return tail_start + (idx - k_blk * 4);
    };

    for (int c0 = 0; c0 < n_cells; c0 += 32) {
        if (t < 32) {
            const int cell = cell_of(c0 + t);
            const uint8_t* cp = nullptr;
            uint8_t ok = 0u;
            if (cell >= 0 && cell <= q_pos) {
                ok = 1u;
                if (page_table != nullptr) {
                    const int sl = page_table[cell >> 5];
                    if (sl >= 0) {
                        const long long row = ((long long)sl << 5) | (cell & 31);
                        cp = kv_q8_base + (size_t)row * row_stride;
                    } else if (host_kv_base != nullptr) {
                        cp = host_kv_base + (size_t)cell * row_stride;
                    }
                } else {
                    cp = kv_q8_base + (size_t)cell * row_stride;
                }
            }
            s_cptr[t] = cp;
            s_ok[t] = ok;
        }
        __syncthreads();

        qsa_load_tile32_raw(s_cptr, k_head_off, s_kv, t);
        __syncthreads();

        const int cb = warp * 8;
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int8_t* kv_k0 = s_kv + (cb + gid) * 272;
        const int8_t* kv_s0 = s_kv + (cb + 2 * tig) * 272;
        const int8_t* kv_s1 = kv_s0 + 272;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int d00 = 0, d01 = 0, d10 = 0, d11 = 0;
            const int blk_off = g * 34;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int k0 = kk * 16 + 4 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_q + gid * 264 + g * 32 + k0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_q + (gid + 8) * 264 + g * 32 + k0);
                uint32_t b0;
                if ((g & 1) != 0) {
                    b0 = *reinterpret_cast<const uint32_t*>(kv_k0 + blk_off + 2 + k0);
                } else {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(kv_k0 + blk_off + 2 + k0);
                    b0 = (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
                }
                mma8816_s32_s8_sm75(d00, d01, a0, b0);
                mma8816_s32_s8_sm75(d10, d11, a1, b0);
            }
            const float ks0 = __half2float(*reinterpret_cast<const __half*>(kv_s0 + blk_off));
            const float ks1 = __half2float(*reinterpret_cast<const __half*>(kv_s1 + blk_off));
            const float qs0 = s_qs[gid * 8 + g];
            const float qs1 = s_qs[(gid + 8) * 8 + g];
            sc[0] = fmaf((float)d00 * qs0, ks0, sc[0]);
            sc[1] = fmaf((float)d01 * qs0, ks1, sc[1]);
            sc[2] = fmaf((float)d10 * qs1, ks0, sc[2]);
            sc[3] = fmaf((float)d11 * qs1, ks1, sc[3]);
        }
        const int col0 = cb + 2 * tig;
        const bool ok0 = (s_ok[col0] != 0u);
        const bool ok1 = (s_ok[col0 + 1] != 0u);
        s_s[gid * 33 + col0] = ok0 ? sc[0] : -1e30f;
        s_s[gid * 33 + col0 + 1] = ok1 ? sc[1] : -1e30f;
        s_s[(gid + 8) * 33 + col0] = ok0 ? sc[2] : -1e30f;
        s_s[(gid + 8) * 33 + col0 + 1] = ok1 ? sc[3] : -1e30f;
        __syncthreads();

        qsa_load_tile32_raw(s_cptr, v_head_off, s_kv, t);

        {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4];
            float mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = s_s[r * 33 + sub * 4 + j];
                mx = fmaxf(mx, x[j]);
            }
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            float m_old_s = 0.0f;
            if (sub == 0) m_old_s = s_mrow[r];
            const float m_old = __shfl_sync(0xffffffffu, m_old_s, lane & ~7);
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] <= -1e29f) ? 0.0f : exp2f(x[j] - m_new);
                s_s[r * 33 + sub * 4 + j] = e;
                sum += e;
            }
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = (m_old <= -1e29f) ? 0.0f : exp2f(m_old - m_new);
                s_alpha[r] = a;
                s_lsum[r] = fmaf(s_lsum[r], a, sum);
                s_mrow[r] = m_new;
            }
        }
        __syncthreads();

        const float a_lo = s_alpha[gid];
        const float a_hi = s_alpha[gid + 8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j][0] *= a_lo;
            acc[j][1] *= a_lo;
            acc[j][2] *= a_hi;
            acc[j][3] *= a_hi;
        }

        #pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
            const int vg = warp * 2 + gi;
            const int v_blk_off = vg * 34;
            const float v_sc = __half2float(
                *reinterpret_cast<const __half*>(s_kv + lane * 272 + v_blk_off));
            const float vmax = warp_reduce_max(fabsf(v_sc));
            const float vup = (vmax > 0.0f) ? (16384.0f / vmax) : 0.0f;
            const float vdown = vmax * (1.0f / 16384.0f);
            const float v_sc_up = v_sc * vup;

            float tmp[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                tmp[nt][0] = tmp[nt][1] = tmp[nt][2] = tmp[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int cA = ks * 8 + 2 * tig;
                const float w0 = __shfl_sync(0xffffffffu, v_sc_up, cA);
                const float w1 = __shfl_sync(0xffffffffu, v_sc_up, cA + 1);
                const uint32_t a0 = pack_h2_sm75(s_s[gid * 33 + cA] * w0, s_s[gid * 33 + cA + 1] * w1);
                const uint32_t a1 = pack_h2_sm75(s_s[(gid + 8) * 33 + cA] * w0, s_s[(gid + 8) * 33 + cA + 1] * w1);
                const int8_t* v_row0 = s_kv + cA * 272 + v_blk_off + 2;
                const int8_t* v_row1 = v_row0 + 272;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int d_off = nt * 8 + gid;
                    const uint8_t b_lo = (uint8_t)v_row0[d_off];
                    const uint8_t b_hi = (uint8_t)v_row1[d_off];
                    const uint32_t b0 = i8x2_to_h2_sm75((uint16_t)b_lo | ((uint16_t)b_hi << 8));
                    mma1688_f32_f16_sm75(tmp[nt], a0, a1, b0);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j = gi * 4 + nt;
                acc[j][0] = fmaf(tmp[nt][0], vdown, acc[j][0]);
                acc[j][1] = fmaf(tmp[nt][1], vdown, acc[j][1]);
                acc[j][2] = fmaf(tmp[nt][2], vdown, acc[j][2]);
                acc[j][3] = fmaf(tmp[nt][3], vdown, acc[j][3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (s_lsum[gid] > 0.0f) ? (1.0f / s_lsum[gid]) : 0.0f;
    const float inv_l1 = (s_lsum[gid + 8] > 0.0f) ? (1.0f / s_lsum[gid + 8]) : 0.0f;
    float* out_base = attn_out + (size_t)qi * (size_t)H_q * 256 + (size_t)hq0 * 256;
    const float* gate_base = (gate != nullptr)
        ? (gate + (size_t)qi * (size_t)H_q * 256 + (size_t)hq0 * 256)
        : nullptr;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = warp * 64 + j * 8 + 2 * tig;
        if (gid < G) {
            float v0 = acc[j][0] * inv_l0;
            float v1 = acc[j][1] * inv_l0;
            if (gate_base != nullptr) {
                v0 *= sigmoidf_fast(gate_base[(size_t)gid * 256 + d0]);
                v1 *= sigmoidf_fast(gate_base[(size_t)gid * 256 + d0 + 1]);
            }
            out_base[(size_t)gid * 256 + d0] = v0;
            out_base[(size_t)gid * 256 + d0 + 1] = v1;
        }
        if (gid + 8 < G) {
            float v2 = acc[j][2] * inv_l1;
            float v3 = acc[j][3] * inv_l1;
            if (gate_base != nullptr) {
                v2 *= sigmoidf_fast(gate_base[(size_t)(gid + 8) * 256 + d0]);
                v3 *= sigmoidf_fast(gate_base[(size_t)(gid + 8) * 256 + d0 + 1]);
            }
            out_base[(size_t)(gid + 8) * 256 + d0] = v2;
            out_base[(size_t)(gid + 8) * 256 + d0 + 1] = v3;
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_qsa_idx_score_blocks_tc_sm75(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_pool,
    float* __restrict__ scores_out,
    int n_q, int n_blocks, int start_q_pos
) {
    __shared__ __half s_q[16][136];
    __shared__ __half s_k[32][136];
    __shared__ float s_qmax[4];

    const int b0 = blockIdx.x * 32;
    const int qi0 = blockIdx.y * 4;
    if (b0 >= n_blocks || qi0 >= n_q) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int q_rem = min(4, n_q - qi0);
    const int q_elems = q_rem * 512;
    const float* q_base = q_idx + (size_t)qi0 * 512;
    float qm = 0.0f;
    for (int i = tid; i < q_elems; i += 128) {
        qm = fmaxf(qm, fabsf(__ldg(q_base + i)));
    }
    qm = warp_reduce_max(qm);
    if (lane == 0) s_qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = (qm > 0.0f) ? ldexpf(1.0f, 14 - qe) : 1.0f;
    const float qdown = (qm > 0.0f) ? ldexpf(1.0f, qe - 14) : 1.0f;

    for (int i = tid; i < 16 * 128; i += 128) {
        const int r = i >> 7;
        const int c = i & 127;
        const float v = (i < q_elems) ? (__ldg(q_base + i) * qup) : 0.0f;
        s_q[r][c] = __float2half_rn(v);
    }
    for (int idx = tid; idx < 32 * 16; idx += 128) {
        const int b_loc = idx >> 4;
        const int v_off = (idx & 15) * 8;
        const int b_glb = b0 + b_loc;
        const uint4 kv = (b_glb < n_blocks)
            ? __ldg(reinterpret_cast<const uint4*>(k_pool + (size_t)b_glb * 128 + v_off))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(s_k[b_loc] + v_off) = kv;
    }
    __syncthreads();

    const int col_base = warp * 8;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const int k0 = kk * 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_q[gid] + k0 + 2 * tig);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_q[gid + 8] + k0 + 2 * tig);
        const uint32_t b_f = *reinterpret_cast<const uint32_t*>(s_k[col_base + gid] + k0 + 2 * tig);
        mma1688_f32_f16_sm75(d, a0, a1, b_f);
    }

    float r0 = fmaxf(d[0] * qdown, 0.0f);
    float r1 = fmaxf(d[1] * qdown, 0.0f);
    float r2 = fmaxf(d[2] * qdown, 0.0f);
    float r3 = fmaxf(d[3] * qdown, 0.0f);
    r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
    r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
    r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
    r1 += __shfl_xor_sync(0xffffffffu, r1, 8);
    r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
    r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
    r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
    r3 += __shfl_xor_sync(0xffffffffu, r3, 8);

    if ((gid & 3) == 0) {
        const int q_lo = qi0 + (gid >> 2);
        const int q_hi = q_lo + 2;
        const int b_c0 = b0 + col_base + 2 * tig;
        const int b_c1 = b_c0 + 1;
        if (q_lo < n_q) {
            const int n_valid = (start_q_pos + q_lo + 1) >> 2;
            if (b_c0 < n_blocks) {
                scores_out[(size_t)q_lo * n_blocks + b_c0] = (b_c0 < n_valid) ? r0 : -1e30f;
            }
            if (b_c1 < n_blocks) {
                scores_out[(size_t)q_lo * n_blocks + b_c1] = (b_c1 < n_valid) ? r1 : -1e30f;
            }
        }
        if (q_hi < n_q) {
            const int n_valid = (start_q_pos + q_hi + 1) >> 2;
            if (b_c0 < n_blocks) {
                scores_out[(size_t)q_hi * n_blocks + b_c0] = (b_c0 < n_valid) ? r2 : -1e30f;
            }
            if (b_c1 < n_blocks) {
                scores_out[(size_t)q_hi * n_blocks + b_c1] = (b_c1 < n_valid) ? r3 : -1e30f;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_argmax_top1_prob_s1(
    const float* __restrict__ logits,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int* __restrict__ part_idx,
    int vocab
) {
    __shared__ float s_m[8];
    __shared__ float s_s[8];
    __shared__ int s_i[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float m = -3.4e38f;
    float s = 0.0f;
    int idx = vocab;

    for (int i = blockIdx.x * 256 + tid; i < vocab; i += gridDim.x * 256) {
        const float v = __ldg(logits + i);
        if (s == 0.0f) {
            m = v;
            s = 1.0f;
            idx = i;
        } else if (v > m) {
            const float d = m - v;
            s = (d > -40.0f) ? (s * expf(d) + 1.0f) : 1.0f;
            m = v;
            idx = i;
        } else {
            const float d = v - m;
            if (d > -40.0f) s += expf(d);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (os > 0.0f) {
            if (s == 0.0f) {
                m = om;
                s = os;
                idx = oi;
            } else {
                const float nm = fmaxf(m, om);
                const float dm = m - nm;
                const float dom = om - nm;
                s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                if (om > m || (om == m && oi < idx)) {
                    m = om;
                    idx = oi;
                }
            }
        }
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_s[warp] = s;
        s_i[warp] = idx;
    }
    __syncthreads();

    if (warp == 0) {
        m = (lane < 8) ? s_m[lane] : -3.4e38f;
        s = (lane < 8) ? s_s[lane] : 0.0f;
        idx = (lane < 8) ? s_i[lane] : vocab;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (os > 0.0f) {
                if (s == 0.0f) {
                    m = om;
                    s = os;
                    idx = oi;
                } else {
                    const float nm = fmaxf(m, om);
                    const float dm = m - nm;
                    const float dom = om - nm;
                    s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                    if (om > m || (om == m && oi < idx)) {
                        m = om;
                        idx = oi;
                    }
                }
            }
        }
        if (lane == 0) {
            part_max[blockIdx.x] = m;
            part_sum[blockIdx.x] = s;
            part_idx[blockIdx.x] = idx;
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_argmax_top1_prob_s2(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const int* __restrict__ part_idx,
    volatile int* out_tok_prob,
    int n_parts
) {
    __shared__ float s_m[4];
    __shared__ float s_s[4];
    __shared__ int s_i[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float m = (tid < n_parts) ? part_max[tid] : -3.4e38f;
    float s = (tid < n_parts) ? part_sum[tid] : 0.0f;
    int idx = (tid < n_parts) ? part_idx[tid] : 0x7fffffff;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (os > 0.0f) {
            if (s == 0.0f) {
                m = om;
                s = os;
                idx = oi;
            } else {
                const float nm = fmaxf(m, om);
                const float dm = m - nm;
                const float dom = om - nm;
                s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                if (om > m || (om == m && oi < idx)) {
                    m = om;
                    idx = oi;
                }
            }
        }
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_s[warp] = s;
        s_i[warp] = idx;
    }
    __syncthreads();

    if (warp == 0) {
        m = (lane < 4) ? s_m[lane] : -3.4e38f;
        s = (lane < 4) ? s_s[lane] : 0.0f;
        idx = (lane < 4) ? s_i[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (os > 0.0f) {
                if (s == 0.0f) {
                    m = om;
                    s = os;
                    idx = oi;
                } else {
                    const float nm = fmaxf(m, om);
                    const float dm = m - nm;
                    const float dom = om - nm;
                    s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                    if (om > m || (om == m && oi < idx)) {
                        m = om;
                        idx = oi;
                    }
                }
            }
        }
        if (lane == 0) {
            const float prob = (s > 0.0f) ? (1.0f / s) : 1.0f;
            out_tok_prob[0] = (s > 0.0f) ? idx : 0;
            out_tok_prob[1] = __float_as_int(prob);
            __threadfence_system();
        }
    }
}

__global__ void k_chain_continue_step(
    const volatile int* __restrict__ prev_tok_prob,
    int* __restrict__ tok_ids,
    int* __restrict__ d_step
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        tok_ids[0] = prev_tok_prob[0];
        d_step[0] = d_step[0] + 1;
    }
}

__global__ void __launch_bounds__(128, 8) k_hc_down_inject_silu_bf16_m1(
    const uint16_t* __restrict__ W_down,
    const uint16_t* __restrict__ W_inj,
    const float* __restrict__ X,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int hc_lr, int hc, int K
) {
    __shared__ float s_w[4];
    const int row = blockIdx.x;
    const int total_rows = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    if (row >= total_rows) return;
    const uint16_t* W_mat = (row >= hc_lr && W_inj != nullptr) ? W_inj : W_down;
    const int r_local = (row >= hc_lr && W_inj != nullptr) ? (row - hc_lr) : row;
    const uint16_t* wr = W_mat + (size_t)r_local * K;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool aligned16 = ((K & 7) == 0) && ((((uintptr_t)wr | (uintptr_t)X) & 15) == 0);

    float acc = 0.0f;
    if (aligned16) {
        for (int k = tid * 8; k < K; k += 1024) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(X + k));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(X + k + 4));
            acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xffffu)), x0.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)), x0.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xffffu)), x0.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)), x0.w, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.z & 0xffffu)), x1.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.z >> 16)), x1.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.w & 0xffffu)), x1.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.w >> 16)), x1.w, acc);
        }
    } else {
        for (int k = tid; k < K; k += 128) {
            acc = fmaf(bf16_to_f32(__ldg(wr + k)), __ldg(X + k), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float v = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float)hc;
        if (row < hc_lr) {
            lo_out[row] = siluf_fast(v);
        } else {
            inject_out[row - hc_lr] = v;
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_hc_down_inject_silu_q8_0_soa_m1(
    const uint8_t* __restrict__ W_down,
    const uint8_t* __restrict__ W_inj,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int N_down, int hc_lr, int hc, int K
) {
    __shared__ float s_w[4];
    const int row = blockIdx.x;
    const int total_rows = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    if (row >= total_rows) return;
    const bool use_inj = (row >= hc_lr && W_inj != nullptr);
    const uint8_t* W_mat = use_inj ? W_inj : W_down;
    const int N_mat = use_inj ? hc : N_down;
    const int r_local = use_inj ? (row - hc_lr) : row;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N_mat * (size_t)nb;
    const int8_t* qs_all = reinterpret_cast<const int8_t*>(W_mat);
    const __half* d_all = reinterpret_cast<const __half*>(W_mat + total_blks * 32);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = tid >> 3;
    const int sub = tid & 7;

    float acc = 0.0f;
    for (int b = grp; b < nb; b += 16) {
        const size_t bi = (size_t)r_local * nb + b;
        const float dw = __half2float(__ldg(d_all + bi));
        const int w4 = __ldg(reinterpret_cast<const int*>(qs_all + bi * 32) + sub);
        const block_q8_1_qw* yb = xb + b;
        const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
        acc = fmaf(dw * __ldg(&yb->ds.x), (float)__dp4a(w4, q4, 0), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float v = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float)hc;
        if (row < hc_lr) {
            lo_out[row] = siluf_fast(v);
        } else {
            inject_out[row - hc_lr] = v;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_hc_mean_tap_f32(
    const float* __restrict__ res_hc,
    float* __restrict__ dst_taps,
    int M, int D, int hc, int tap_slot, int n_taps
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    const int t = idx / D;
    const int j = idx - t * D;
    float sum = 0.0f;
    const size_t base = (size_t)t * (size_t)hc * D + j;
    for (int c = 0; c < hc; ++c) {
        sum += res_hc[base + (size_t)c * D];
    }
    dst_taps[(size_t)t * (size_t)n_taps * D + (size_t)tap_slot * D + j] = sum / (float)hc;
}

__global__ void __launch_bounds__(256, 4) k_doorbell_publish_res_mt(
    const float* __restrict__ x,
    const int* __restrict__ ids,
    const float* __restrict__ wts,
    const uint64_t* __restrict__ g_table,
    const uint64_t* __restrict__ u_table,
    const uint64_t* __restrict__ d_table,
    MoeGroupDesc* __restrict__ groups,
    float* x_out,
    int* ids_out,
    float* wts_out,
    uint32_t* seq,
    int M, int D, int K_top
) {
    __shared__ int s_eid[128];
    __shared__ int s_tok[128];
    __shared__ float s_wt[128];
    __shared__ uint64_t s_gp[128];
    __shared__ int s_hit[128];
    __shared__ int s_gid_of[128];
    __shared__ int s_grp_cnt[128];
    __shared__ int s_grp_mid[128];
    __shared__ int s_wsum[8];
    __shared__ int s_n_g;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = M * K_top;

    int my_eid = -1;
    int my_hit = 0;
    if (tid < total) {
        my_eid = ids[tid];
        const float w = wts[tid];
        ids_out[tid] = my_eid;
        wts_out[tid] = w;
        const uint64_t gp = (g_table != nullptr && my_eid >= 0) ? g_table[my_eid] : 0ull;
        my_hit = (gp != 0ull) ? 1 : 0;
        s_eid[tid] = my_eid;
        s_tok[tid] = tid / K_top;
        s_wt[tid] = w;
        s_gp[tid] = gp;
        s_hit[tid] = my_hit;
    }
    const int any_miss = __syncthreads_or(tid < total && my_hit == 0) ? 1 : 0;

    int occ = 0;
    int chunk_ldr = tid;
    if (tid < total && my_hit != 0) {
        for (int j = 0; j < tid; ++j) {
            if (s_hit[j] != 0 && s_eid[j] == my_eid) {
                if ((occ & 3) == 0) chunk_ldr = j;
                ++occ;
            }
        }
        if ((occ & 3) == 0) chunk_ldr = tid;
    }
    const int is_leader = (tid < total && my_hit != 0 && (occ & 3) == 0) ? 1 : 0;
    const uint32_t lmask = __ballot_sync(0xffffffffu, is_leader != 0);
    const int wrank = __popc(lmask & ((1u << lane) - 1u));
    if (lane == 0) s_wsum[warp] = __popc(lmask);
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < 8; ++w) {
            const int v = s_wsum[w];
            s_wsum[w] = acc;
            acc += v;
        }
        s_n_g = acc;
    }
    __syncthreads();

    const int n_g = s_n_g;
    if (is_leader != 0) {
        const int gid = s_wsum[warp] + wrank;
        s_gid_of[tid] = gid;
        s_grp_cnt[gid] = 0;
    }
    __syncthreads();

    int my_gid = -1;
    if (tid < total && my_hit != 0) {
        my_gid = s_gid_of[chunk_ldr];
        atomicMax(&s_grp_cnt[my_gid], (occ & 3) + 1);
    }
    __syncthreads();

    int c_val = (tid < n_g) ? s_grp_cnt[tid] : 0;
    int c_scan = c_val;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, c_scan, d);
        if (lane >= d) c_scan += up;
    }
    if (lane == 31) s_wsum[warp] = c_scan;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < 8; ++w) {
            const int v = s_wsum[w];
            s_wsum[w] = acc;
            acc += v;
        }
    }
    __syncthreads();
    if (tid < n_g) {
        s_grp_mid[tid] = s_wsum[warp] + c_scan - c_val;
    }
    __syncthreads();

    if (is_leader != 0) {
        const int gid = s_gid_of[tid];
        const int c = s_grp_cnt[gid];
        groups[gid].gate_ptr = s_gp[tid];
        groups[gid].up_ptr = u_table[my_eid];
        groups[gid].down_ptr = d_table[my_eid];
        groups[gid].m_cnt = c;
        groups[gid].mid_base = s_grp_mid[gid];
        for (int j = c; j < 4; ++j) {
            groups[gid].tok_ids[j] = 0;
            groups[gid].weights[j] = 0.0f;
        }
    }
    if (tid < total && my_hit != 0) {
        const int slot = occ & 3;
        groups[my_gid].tok_ids[slot] = s_tok[tid];
        groups[my_gid].weights[slot] = s_wt[tid];
    }
    if (tid >= n_g && tid < total) {
        groups[tid].m_cnt = 0;
    }
    if (tid == 0) {
        groups[total].m_cnt = n_g;
        groups[total].mid_base = any_miss;
    }
    if (any_miss != 0) {
        const int n4 = (M * D) >> 2;
        const float4* xs = reinterpret_cast<const float4*>(x);
        float4* xd = reinterpret_cast<float4*>(x_out);
        for (int i = tid; i < n4; i += blockDim.x) {
            xd[i] = xs[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile uint32_t*)seq = *(volatile uint32_t*)seq + 1u;
    }
}

__global__ void __launch_bounds__(256, 4) k_add_from_mapped_if_miss_mt(
    float* dst,
    const volatile float* src,
    const volatile MoeGroupDesc* groups,
    int sentinel_idx, int total_f32
) {
    if (groups[sentinel_idx].mid_base == 0) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = total_f32 >> 2;
    if (i4 >= n4) return;
    const float4 v = ld_volatile_f32x4(src + (size_t)i4 * 4);
    float4 cur = reinterpret_cast<float4*>(dst)[i4];
    cur.x += v.x;
    cur.y += v.y;
    cur.z += v.z;
    cur.w += v.w;
    reinterpret_cast<float4*>(dst)[i4] = cur;
}

__global__ void __launch_bounds__(128, 8) k_gather_rows_f32_to_q8_1(
    const float* __restrict__ src_f32,
    const int* __restrict__ tok_ids,
    uint8_t* __restrict__ dst_q8,
    int m_e, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb = K >> 5;
    if (blk_idx >= m_e * nb) return;
    const int row = blk_idx / nb;
    const int b = blk_idx - row * nb;
    const int t = __ldg(tok_ids + row);
    const float v = __ldg(src_f32 + (size_t)t * K + b * 32 + lane);
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    const float sum_q = warp_reduce_sum((float)q);
    block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(dst_q8) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) out->ds = make_float2(d, d * sum_q);
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq3_s_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint32_t* __restrict__ iq3s_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint32_t s_grid[512];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 512; i += 128) s_grid[i] = __ldg(iq3s_grid + i);
    __syncthreads();
    TcLoaderIq3S loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3S, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3S, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3S, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq3_s_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint32_t* __restrict__ iq3s_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 512; i += 128) s_grid[i] = __ldg(iq3s_grid + i);
    __syncthreads();
    TcLoaderIq3S loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3S, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3S, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3S, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq3_xxs_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint32_t* __restrict__ iq3xxs_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 256; i += 128) s_grid[i] = __ldg(iq3xxs_grid + i);
    __syncthreads();
    TcLoaderIq3Xxs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3Xxs, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3Xxs, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3Xxs, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq3_xxs_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint32_t* __restrict__ iq3xxs_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 256; i += 128) s_grid[i] = __ldg(iq3xxs_grid + i);
    __syncthreads();
    TcLoaderIq3Xxs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3Xxs, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3Xxs, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3Xxs, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_s_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint64_t* __restrict__ iq2s_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint2 s_grid[1024];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 1024; i += 128) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2S loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2S, true, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2S, true, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2S, true, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_s_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint64_t* __restrict__ iq2s_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 1024; i += 128) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2S loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2S, true, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2S, true, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2S, true, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_xs_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint64_t* __restrict__ iq2xs_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint2 s_grid[512];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 512; i += 128) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2Xs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xs, true, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xs, true, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xs, true, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_xs_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint64_t* __restrict__ iq2xs_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint2 s_grid[512];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 512; i += 128) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2Xs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xs, true, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xs, true, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xs, true, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_xxs_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint64_t* __restrict__ iq2xxs_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint2 s_grid[256];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 256; i += 128) {
        const uint64_t ge = __ldg(iq2xxs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2Xxs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xxs, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xxs, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xxs, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_xxs_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint64_t* __restrict__ iq2xxs_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint2 s_grid[256];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 256; i += 128) {
        const uint64_t ge = __ldg(iq2xxs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2Xxs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xxs, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xxs, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xxs, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq4_xs_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ TcPrefillGuSmem s;
    TcLoaderIq4Xs loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Xs, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Xs, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Xs, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq4_xs_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    int is_soa16, int m_e, int N, int K
) {
    __shared__ TcPrefillDnSmem s;
    TcLoaderIq4Xs loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Xs, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Xs, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Xs, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq4_nl_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ TcPrefillGuSmem s;
    TcLoaderIq4Nl loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Nl, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Nl, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Nl, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq4_nl_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    int is_soa16, int m_e, int N, int K
) {
    __shared__ TcPrefillDnSmem s;
    TcLoaderIq4Nl loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Nl, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Nl, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Nl, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_q2_0_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ TcPrefillGuSmem s;
    TcLoaderQ2_0 loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderQ2_0, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderQ2_0, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderQ2_0, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_q2_0_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    int is_soa16, int m_e, int N, int K
) {
    __shared__ TcPrefillDnSmem s;
    TcLoaderQ2_0 loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderQ2_0, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderQ2_0, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderQ2_0, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

}
