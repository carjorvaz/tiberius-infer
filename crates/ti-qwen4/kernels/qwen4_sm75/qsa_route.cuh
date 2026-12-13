extern "C" {

__global__ void k_qsa_prep_qkv_write_q8(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ kv_q8_base,
    int M, int start_pos, int H_q, int H_kv, int head_dim, int n_rot, float theta, float eps, int rope_neox
) {
    __shared__ float s_w[8];
    __shared__ float s_vec[256];
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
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
        if (rope_neox != 0) {
            if (tid < n_rot) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                const float x0 = s_vec[pair];
                const float x1 = s_vec[pair + half_rot];
                out_v = (tid < half_rot) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        } else {
            if (tid < n_rot) {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                const float x0 = s_vec[pair * 2];
                const float x1 = s_vec[pair * 2 + 1];
                out_v = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        }
        q_out[(size_t)t * (size_t)H_q * head_dim + (size_t)h * head_dim + tid] = out_v;
    } else if (item < H_q + H_kv) {
        const int hkv = item - H_q;
        const size_t row_stride = (size_t)H_kv * 2 * 272;
        uint8_t* cell = kv_q8_base + (size_t)pos * row_stride;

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
        if (rope_neox != 0) {
            if (tid < n_rot) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                const float x0 = s_vec[pair];
                const float x1 = s_vec[pair + half_rot];
                k_rot = (tid < half_rot) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        } else {
            if (tid < n_rot) {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                const float x0 = s_vec[pair * 2];
                const float x1 = s_vec[pair * 2 + 1];
                k_rot = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        }
        {
            const float amax = warp_reduce_max(fabsf(k_rot));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(k_rot * id);
            q = max(-127, min(127, q));
            uint8_t* kdst = cell + (size_t)hkv * 272;
            kdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)q;
            if (lane == 0) *reinterpret_cast<__half*>(kdst + warp * 34) = __float2half_rn(d);
        }
        {
            const float vv = v_in[(size_t)t * (size_t)H_kv * head_dim + (size_t)hkv * head_dim + tid];
            const float amax = warp_reduce_max(fabsf(vv));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(vv * id);
            q = max(-127, min(127, q));
            uint8_t* vdst = cell + (size_t)(H_kv + hkv) * 272;
            vdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)q;
            if (lane == 0) *reinterpret_cast<__half*>(vdst + warp * 34) = __float2half_rn(d);
        }
    }
}

__global__ void k_qsa_idx_prep_q_and_pool_k(
    const float* __restrict__ q_idx_raw,
    const float* __restrict__ k_idx_raw,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ k_raw_ring,
    __half* __restrict__ k_pool_out,
    float* __restrict__ q_idx_out,
    int M, int start_pos, int n_rot, float theta, float eps, int rope_neox
) {
    __shared__ float s_w[4];
    __shared__ float s_vec[128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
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

__global__ void __launch_bounds__(256, 4) k_qsa_idx_score_blocks(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_pool,
    float* __restrict__ scores_out,
    int n_blocks, int start_q_pos
) {
    __shared__ float s_q[4][128];
    const int qi = blockIdx.y;
    const float* qr = q_idx + (size_t)qi * 512;
    for (int i = threadIdx.x; i < 512; i += 256) {
        s_q[i >> 7][i & 127] = qr[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    if (b >= n_blocks) return;

    const int n_valid = (start_q_pos + qi + 1) >> 2;
    if (b >= n_valid) {
        if (lane == 0) scores_out[(size_t)qi * n_blocks + b] = -1e30f;
        return;
    }

    const __half* kp = k_pool + (size_t)b * 128;
    float k0 = __half2float(__ldg(kp + lane));
    float k1 = __half2float(__ldg(kp + 32 + lane));
    float k2 = __half2float(__ldg(kp + 64 + lane));
    float k3 = __half2float(__ldg(kp + 96 + lane));

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float d = s_q[h][lane] * k0 + s_q[h][32 + lane] * k1
                + s_q[h][64 + lane] * k2 + s_q[h][96 + lane] * k3;
        d = warp_reduce_sum(d);
        if (lane == 0) total += fmaxf(d, 0.0f);
    }
    if (lane == 0) scores_out[(size_t)qi * n_blocks + b] = total;
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_topk_pass1(
    const float* __restrict__ in_scores,
    const int* __restrict__ in_ids,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    int n_in, int k_per_cta
) {
    __shared__ float s_sc[1024];
    __shared__ int s_id[1024];
    const int tid = threadIdx.x;
    const int seg_start = blockIdx.x * 1024;
    for (int i = tid; i < 1024; i += 256) {
        const int g = seg_start + i;
        if (g < n_in) {
            s_sc[i] = in_scores[g];
            s_id[i] = (in_ids != nullptr) ? in_ids[g] : g;
        } else {
            s_sc[i] = -1e30f;
            s_id[i] = -1;
        }
    }
    __syncthreads();

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < 1024; p += 256) {
                const int ixj = p ^ j;
                if (ixj > p) {
                    const bool dir = ((p & k) == 0);
                    const float va = s_sc[p], vb = s_sc[ixj];
                    const int ia = s_id[p], ib = s_id[ixj];
                    const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                             : (va > vb || (va == vb && ia < ib));
                    if (swap_it) {
                        s_sc[p] = vb; s_id[p] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    const int out_base = blockIdx.x * k_per_cta;
    for (int i = tid; i < k_per_cta; i += 256) {
        cand_scores[out_base + i] = s_sc[i];
        cand_ids[out_base + i] = s_id[i];
    }
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_expand(
    const float* __restrict__ in_scores,
    const int* __restrict__ in_ids,
    int* __restrict__ out_cells,
    int n_in, int k_blk, int q_pos
) {
    __shared__ float s_sc[1024];
    __shared__ int s_id[1024];
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += 256) {
        if (i < n_in) {
            s_sc[i] = in_scores[i];
            s_id[i] = (in_ids != nullptr) ? in_ids[i] : i;
        } else {
            s_sc[i] = -1e30f;
            s_id[i] = -1;
        }
    }
    __syncthreads();

    for (int base = 1024; base < n_in; base += 512) {
        for (int k = 2; k <= 1024; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int p = tid; p < 1024; p += 256) {
                    const int ixj = p ^ j;
                    if (ixj > p) {
                        const bool dir = ((p & k) == 0);
                        const float va = s_sc[p], vb = s_sc[ixj];
                        const int ia = s_id[p], ib = s_id[ixj];
                        const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                                 : (va > vb || (va == vb && ia < ib));
                        if (swap_it) {
                            s_sc[p] = vb; s_id[p] = ib;
                            s_sc[ixj] = va; s_id[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < 512; i += 256) {
            const int src = base + i;
            if (src < n_in) {
                s_sc[512 + i] = in_scores[src];
                s_id[512 + i] = (in_ids != nullptr) ? in_ids[src] : src;
            } else {
                s_sc[512 + i] = -1e30f;
                s_id[512 + i] = -1;
            }
        }
        __syncthreads();
    }

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < 1024; p += 256) {
                const int ixj = p ^ j;
                if (ixj > p) {
                    const bool dir = ((p & k) == 0);
                    const float va = s_sc[p], vb = s_sc[ixj];
                    const int ia = s_id[p], ib = s_id[ixj];
                    const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                             : (va > vb || (va == vb && ia < ib));
                    if (swap_it) {
                        s_sc[p] = vb; s_id[p] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k_blk; i += 256) {
        const int b = s_id[i];
        out_cells[i * 4 + 0] = (b >= 0) ? (b * 4 + 0) : -1;
        out_cells[i * 4 + 1] = (b >= 0) ? (b * 4 + 1) : -1;
        out_cells[i * 4 + 2] = (b >= 0) ? (b * 4 + 2) : -1;
        out_cells[i * 4 + 3] = (b >= 0) ? (b * 4 + 3) : -1;
    }
    const int tail_start = ((q_pos + 1) >> 2) << 2;
    const int tail_cnt = (q_pos + 1) - tail_start;
    if (tid < 3) {
        out_cells[k_blk * 4 + tid] = (tid < tail_cnt) ? (tail_start + tid) : -1;
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_score_blocks_batch(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_pool,
    float* __restrict__ scores_out,
    int n_q, int n_blocks, int start_q_pos
) {
    __shared__ float s_q[8][4][128];
    const int tid = threadIdx.x;
    const int tot_q = n_q * 512;
    for (int i = tid; i < tot_q; i += 256) {
        const int qi = i >> 9;
        const int rem = i & 511;
        s_q[qi][rem >> 7][rem & 127] = q_idx[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.x * 8 + warp;
    if (b >= n_blocks) return;

    const __half* kp = k_pool + (size_t)b * 128;
    const float k0 = __half2float(__ldg(kp + lane));
    const float k1 = __half2float(__ldg(kp + 32 + lane));
    const float k2 = __half2float(__ldg(kp + 64 + lane));
    const float k3 = __half2float(__ldg(kp + 96 + lane));

    for (int qi = 0; qi < n_q; ++qi) {
        const int n_valid = (start_q_pos + qi + 1) >> 2;
        if (b >= n_valid) {
            if (lane == 0) scores_out[(size_t)qi * n_blocks + b] = -1e30f;
            continue;
        }
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d = s_q[qi][h][lane] * k0 + s_q[qi][h][32 + lane] * k1
                    + s_q[qi][h][64 + lane] * k2 + s_q[qi][h][96 + lane] * k3;
            d = warp_reduce_sum(d);
            if (lane == 0) total += fmaxf(d, 0.0f);
        }
        if (lane == 0) scores_out[(size_t)qi * n_blocks + b] = total;
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_topk_pass1_batch(
    const float* __restrict__ in_scores,
    const int* __restrict__ in_ids,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    int n_in, int in_stride, int k_per_cta, int out_stride
) {
    __shared__ float s_sc[1024];
    __shared__ int s_id[1024];
    const int qi = blockIdx.y;
    const int tid = threadIdx.x;
    const float* qi_sc = in_scores + (size_t)qi * in_stride;
    const int* qi_id = (in_ids != nullptr) ? (in_ids + (size_t)qi * in_stride) : nullptr;
    const int seg_start = blockIdx.x * 1024;
    for (int i = tid; i < 1024; i += 256) {
        const int g = seg_start + i;
        if (g < n_in) {
            s_sc[i] = qi_sc[g];
            s_id[i] = (qi_id != nullptr) ? qi_id[g] : g;
        } else {
            s_sc[i] = -1e30f;
            s_id[i] = -1;
        }
    }
    __syncthreads();

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < 1024; p += 256) {
                const int ixj = p ^ j;
                if (ixj > p) {
                    const bool dir = ((p & k) == 0);
                    const float va = s_sc[p], vb = s_sc[ixj];
                    const int ia = s_id[p], ib = s_id[ixj];
                    const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                             : (va > vb || (va == vb && ia < ib));
                    if (swap_it) {
                        s_sc[p] = vb; s_id[p] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    const size_t out_base = (size_t)qi * out_stride + (size_t)blockIdx.x * k_per_cta;
    for (int i = tid; i < k_per_cta; i += 256) {
        cand_scores[out_base + i] = s_sc[i];
        cand_ids[out_base + i] = s_id[i];
    }
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_blks_batch(
    const float* __restrict__ in_scores,
    const int* __restrict__ in_ids,
    int* __restrict__ out_blks,
    int n_in, int in_stride, int k_blk
) {
    __shared__ float s_sc[1024];
    __shared__ int s_id[1024];
    const int qi = blockIdx.y;
    const int tid = threadIdx.x;
    const float* qi_sc = in_scores + (size_t)qi * in_stride;
    const int* qi_id = (in_ids != nullptr) ? (in_ids + (size_t)qi * in_stride) : nullptr;
    for (int i = tid; i < 1024; i += 256) {
        if (i < n_in) {
            s_sc[i] = qi_sc[i];
            s_id[i] = (qi_id != nullptr) ? qi_id[i] : i;
        } else {
            s_sc[i] = -1e30f;
            s_id[i] = -1;
        }
    }
    __syncthreads();

    for (int base = 1024; base < n_in; base += 512) {
        for (int k = 2; k <= 1024; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int p = tid; p < 1024; p += 256) {
                    const int ixj = p ^ j;
                    if (ixj > p) {
                        const bool dir = ((p & k) == 0);
                        const float va = s_sc[p], vb = s_sc[ixj];
                        const int ia = s_id[p], ib = s_id[ixj];
                        const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                                 : (va > vb || (va == vb && ia < ib));
                        if (swap_it) {
                            s_sc[p] = vb; s_id[p] = ib;
                            s_sc[ixj] = va; s_id[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < 512; i += 256) {
            const int src = base + i;
            if (src < n_in) {
                s_sc[512 + i] = qi_sc[src];
                s_id[512 + i] = (qi_id != nullptr) ? qi_id[src] : src;
            } else {
                s_sc[512 + i] = -1e30f;
                s_id[512 + i] = -1;
            }
        }
        __syncthreads();
    }

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < 1024; p += 256) {
                const int ixj = p ^ j;
                if (ixj > p) {
                    const bool dir = ((p & k) == 0);
                    const float va = s_sc[p], vb = s_sc[ixj];
                    const int ia = s_id[p], ib = s_id[ixj];
                    const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                             : (va > vb || (va == vb && ia < ib));
                    if (swap_it) {
                        s_sc[p] = vb; s_id[p] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    int* dst = out_blks + (size_t)qi * k_blk;
    for (int i = tid; i < k_blk; i += 256) {
        dst[i] = (s_sc[i] > -1e29f) ? s_id[i] : -1;
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_decode_q8_splitk(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ kv_q8_base,
    const int* __restrict__ cell_ids,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int H_q, int H_kv, int n_cells, int n_splits
) {
    __shared__ float s_q[256];
    __shared__ float s_o[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    const int hq = blockIdx.x;
    const int sp = blockIdx.y;
    if (hq >= H_q || sp >= n_splits) return;
    const int hkv = hq / (H_q / H_kv);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_q[tid] = Q[(size_t)hq * 256 + tid] * 0.0625f;
    for (int w = 0; w < 8; ++w) s_o[w][tid] = 0.0f;
    __syncthreads();

    const int cells_per_split = (n_cells + n_splits - 1) / n_splits;
    const int c0 = sp * cells_per_split;
    const int c1 = min(c0 + cells_per_split, n_cells);
    const size_t row_stride = (size_t)H_kv * 2 * 272;

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int ci = c0 + warp; ci < c1; ci += 8) {
        const int pos = (cell_ids != nullptr) ? cell_ids[ci] : ci;
        if (pos < 0) continue;
        const uint8_t* cell = kv_q8_base + (size_t)pos * row_stride;
        const uint8_t* kptr = cell + (size_t)hkv * 272;
        const uint8_t* vptr = cell + (size_t)(H_kv + hkv) * 272;

        float qk = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(kptr + b * 34)));
            const int8_t qk_b = (int8_t)__ldg(kptr + b * 34 + 2 + lane);
            qk = fmaf(s_q[b * 32 + lane], d * (float)qk_b, qk);
        }
        qk = warp_reduce_sum(qk);
        qk = __shfl_sync(0xffffffffu, qk, 0);

        const float m_new = fmaxf(m_w, qk);
        const float alpha = expf(m_w - m_new);
        const float p = expf(qk - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vptr + b * 34)));
            const int8_t vb = (int8_t)__ldg(vptr + b * 34 + 2 + lane);
            s_o[warp][b * 32 + lane] = fmaf(p, dv * (float)vb, s_o[warp][b * 32 + lane] * alpha);
        }
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    __syncthreads();

    float m_tot = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_tot = fmaxf(m_tot, s_m[w]);

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float lw = s_l[w];
        if (lw > 0.0f) {
            const float sc = expf(s_m[w] - m_tot);
            l_tot += lw * sc;
            o_tot += s_o[w][tid] * sc;
        }
    }
    const size_t out_idx = ((size_t)hq * n_splits + sp);
    part_o[out_idx * 256 + tid] = o_tot;
    if (tid == 0) {
        part_ml[out_idx * 2 + 0] = m_tot;
        part_ml[out_idx * 2 + 1] = l_tot;
    }
}

__global__ void k_qsa_split_reduce_gate_q8(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ gate,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8,
    int H_q, int n_splits
) {
    const int hq = blockIdx.x;
    if (hq >= H_q) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m_tot = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_tot = fmaxf(m_tot, part_ml[((size_t)hq * n_splits + sp) * 2 + 0]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t idx = (size_t)hq * n_splits + sp;
        const float ls = part_ml[idx * 2 + 1];
        if (ls > 0.0f) {
            const float sc = expf(part_ml[idx * 2 + 0] - m_tot);
            l_tot += ls * sc;
            o_tot += part_o[idx * 256 + tid] * sc;
        }
    }
    const float base_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    const float v = (gate != nullptr) ? (base_v * sigmoidf_fast(gate[(size_t)hq * 256 + tid])) : base_v;
    if (out_f32 != nullptr) out_f32[(size_t)hq * 256 + tid] = v;
    if (out_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(out_q8) + (size_t)hq * 8 + warp;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_qsa_apply_gate_f32(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) attn_out[idx] *= sigmoidf_fast(gate[idx]);
}

__global__ void k_qsa_dequant_kv_tile_f16(
    const uint8_t* __restrict__ kv_q8_base,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int start_cell, int n_tile, int H_kv
) {
    const int ci = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    if (ci >= n_tile || hkv >= H_kv) return;
    const int pos = start_cell + ci;
    const size_t row_stride = (size_t)H_kv * 2 * 272;
    const uint8_t* cell = kv_q8_base + (size_t)pos * row_stride;
    const int blk = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* kp = cell + (size_t)hkv * 272 + blk * 34;
    const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kp)));
    const float kv = dk * (float)(int8_t)__ldg(kp + 2 + lane);
    k_f16[((size_t)hkv * n_tile + ci) * 256 + tid] = __float2half_rn(kv);

    const uint8_t* vp = cell + (size_t)(H_kv + hkv) * 272 + blk * 34;
    const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vp)));
    const float vv = dv * (float)(int8_t)__ldg(vp + 2 + lane);
    v_f16[((size_t)hkv * n_tile + ci) * 256 + tid] = __float2half_rn(vv);
}

__global__ void k_qsa_dequant_kv_indexed_f16(
    const uint8_t* __restrict__ kv_q8_base,
    const int* __restrict__ union_blks,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int u0, int n_tile, int H_kv, int max_kv_pos
) {
    const int ci = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    if (ci >= n_tile || hkv >= H_kv) return;
    const int blk_id = union_blks[u0 + (ci >> 2)];
    const int pos = (blk_id >= 0) ? (blk_id * 4 + (ci & 3)) : -1;
    const size_t dst_idx = ((size_t)hkv * n_tile + ci) * 256 + tid;
    if (pos < 0 || pos >= max_kv_pos) {
        const __half z = __float2half_rn(0.0f);
        k_f16[dst_idx] = z;
        v_f16[dst_idx] = z;
        return;
    }
    const size_t row_stride = (size_t)H_kv * 2 * 272;
    const uint8_t* cell = kv_q8_base + (size_t)pos * row_stride;
    const int blk = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* kp = cell + (size_t)hkv * 272 + blk * 34;
    const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kp)));
    const float kv = dk * (float)(int8_t)__ldg(kp + 2 + lane);
    k_f16[dst_idx] = __float2half_rn(kv);

    const uint8_t* vp = cell + (size_t)(H_kv + hkv) * 272 + blk * 34;
    const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vp)));
    const float vv = dv * (float)(int8_t)__ldg(vp + 2 + lane);
    v_f16[dst_idx] = __float2half_rn(vv);
}

__global__ void k_qsa_prefill_softmax_tile_masked(
    const float* __restrict__ s_tile,
    const uint32_t* __restrict__ cell_masks,
    __half* __restrict__ p_f16,
    float* __restrict__ o_acc,
    float* __restrict__ m_acc,
    float* __restrict__ l_acc,
    int M, int H_q, int n_k
) {
    __shared__ float s_w[8];
    __shared__ float s_bcast[2];
    const int hq = blockIdx.y;
    const int qi = blockIdx.x;
    if (hq >= H_q || qi >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t qbit = 1u << qi;
    const size_t row_idx = (size_t)hq * M + qi;
    const float* s_row = s_tile + row_idx * n_k;
    __half* p_row = p_f16 + row_idx * n_k;

    float local_max = -1e30f;
    for (int k = tid; k < n_k; k += 256) {
        if ((cell_masks[k] & qbit) != 0u) {
            local_max = fmaxf(local_max, s_row[k]);
        }
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : -1e30f;
        m = warp_reduce_max(m);
        if (lane == 0) {
            const float m_prev = m_acc[row_idx];
            const float m_new = fmaxf(m_prev, m);
            const float alpha = (m_prev > -1e29f) ? expf(m_prev - m_new) : 0.0f;
            s_bcast[0] = m_new;
            s_bcast[1] = alpha;
            m_acc[row_idx] = m_new;
        }
    }
    __syncthreads();
    const float m_new = s_bcast[0];
    const float alpha = s_bcast[1];

    float local_sum = 0.0f;
    for (int k = tid; k < n_k; k += 256) {
        const float pv = ((cell_masks[k] & qbit) != 0u) ? expf(s_row[k] - m_new) : 0.0f;
        p_row[k] = __float2half_rn(pv);
        local_sum += pv;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) s_w[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float ls = (lane < 8) ? s_w[lane] : 0.0f;
        ls = warp_reduce_sum(ls);
        if (lane == 0) {
            l_acc[row_idx] = l_acc[row_idx] * alpha + ls;
        }
    }
    if (o_acc != nullptr) {
        o_acc[row_idx * 256 + tid] *= alpha;
    }
}

__global__ void k_qsa_prefill_softmax_tile(
    const float* __restrict__ s_tile,
    __half* __restrict__ p_f16,
    float* __restrict__ o_acc,
    float* __restrict__ m_acc,
    float* __restrict__ l_acc,
    float* __restrict__ alpha_out,
    int M, int H_q, int start_q_pos, int start_k_pos, int n_k
) {
    __shared__ float s_w[8];
    __shared__ float s_bcast[2];
    const int hq = blockIdx.y;
    const int qi = blockIdx.x;
    if (hq >= H_q || qi >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_pos = start_q_pos + qi;
    const size_t row_idx = (size_t)hq * M + qi;
    const float* s_row = s_tile + row_idx * n_k;
    __half* p_row = p_f16 + row_idx * n_k;

    float local_max = -1e30f;
    for (int k = tid; k < n_k; k += 256) {
        if (start_k_pos + k <= q_pos) {
            local_max = fmaxf(local_max, s_row[k]);
        }
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : -1e30f;
        m = warp_reduce_max(m);
        if (lane == 0) {
            const float m_prev = m_acc[row_idx];
            const float m_new = fmaxf(m_prev, m);
            const float alpha = (m_prev > -1e29f) ? expf(m_prev - m_new) : 0.0f;
            s_bcast[0] = m_new;
            s_bcast[1] = alpha;
            m_acc[row_idx] = m_new;
            if (alpha_out != nullptr) alpha_out[row_idx] = alpha;
        }
    }
    __syncthreads();
    const float m_new = s_bcast[0];
    const float alpha = s_bcast[1];

    float local_sum = 0.0f;
    for (int k = tid; k < n_k; k += 256) {
        const float pv = (start_k_pos + k <= q_pos) ? expf(s_row[k] - m_new) : 0.0f;
        p_row[k] = __float2half_rn(pv);
        local_sum += pv;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) s_w[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float ls = (lane < 8) ? s_w[lane] : 0.0f;
        ls = warp_reduce_sum(ls);
        if (lane == 0) {
            l_acc[row_idx] = l_acc[row_idx] * alpha + ls;
        }
    }
    if (o_acc != nullptr) {
        o_acc[row_idx * 256 + tid] *= alpha;
    }
}

__global__ void k_qsa_prefill_finish_gate(
    const float* __restrict__ o_acc,
    const float* __restrict__ l_acc,
    const float* __restrict__ gate,
    float* __restrict__ out_f32,
    int M, int H_q
) {
    const int qi = blockIdx.x;
    const int hq = blockIdx.y;
    const int tid = threadIdx.x;
    if (qi >= M || hq >= H_q) return;
    const size_t row_idx = (size_t)hq * M + qi;
    const float inv_l = (l_acc[row_idx] > 0.0f) ? (1.0f / l_acc[row_idx]) : 0.0f;
    const size_t dst = ((size_t)qi * H_q + hq) * 256 + tid;
    out_f32[dst] = o_acc[row_idx * 256 + tid] * inv_l * sigmoidf_fast(gate[dst]);
}

__global__ void k_mtp_prep_eh(
    const float* __restrict__ h_flat,
    const float* __restrict__ tok_emb,
    const float* __restrict__ w_hnorm,
    const float* __restrict__ w_enorm,
    float* __restrict__ eh_out,
    int D, int hc, float eps
) {
    __shared__ float s_w[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hc_dim = hc * D;

    if (blockIdx.x == 0) {
        float ss = 0.0f;
        for (int i = tid; i < hc_dim; i += 256) {
            const float v = h_flat[i];
            ss += v * v;
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)hc_dim + eps);
        }
        __syncthreads();
        const float inv = s_w[0];
        for (int i = tid; i < hc_dim; i += 256) {
            const int c = i / D;
            const int j = i - c * D;
            eh_out[(size_t)c * (2 * D) + D + j] = h_flat[i] * inv * w_hnorm[i];
        }
    } else if (blockIdx.x == 1) {
        float ss = 0.0f;
        for (int i = tid; i < D; i += 256) {
            const float v = tok_emb[i];
            ss += v * v;
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
        }
        __syncthreads();
        const float inv = s_w[0];
        for (int i = tid; i < D; i += 256) {
            const float ev = tok_emb[i] * inv * w_enorm[i];
            for (int c = 0; c < hc; ++c) {
                eh_out[(size_t)c * (2 * D) + i] = ev;
            }
        }
    }
}

__global__ void k_moe_route_softmax_topk(
    const float* __restrict__ logits,
    int* __restrict__ out_ids,
    float* __restrict__ out_wts,
    int M, int E, int K_top
) {
    __shared__ float s_vals[512];
    __shared__ float s_w[8];
    __shared__ int s_idx[8];
    __shared__ float s_gmax;
    __shared__ float s_wsum;
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* lr = logits + (size_t)t * E;

    float mx = -1e30f;
    for (int i = tid; i < E; i += 256) {
        const float v = lr[i];
        s_vals[i] = v;
        mx = fmaxf(mx, v);
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) s_w[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float gm = (lane < 8) ? s_w[lane] : -1e30f;
        gm = warp_reduce_max(gm);
        if (lane == 0) s_gmax = gm;
    }
    __syncthreads();
    const float gmax = s_gmax;

    float sm = 0.0f;
    for (int i = tid; i < E; i += 256) {
        const float ev = expf(s_vals[i] - gmax);
        s_vals[i] = ev;
        sm += ev;
    }
    sm = warp_reduce_sum(sm);
    if (lane == 0) s_w[warp] = sm;
    __syncthreads();
    if (warp == 0) {
        float gs = (lane < 8) ? s_w[lane] : 0.0f;
        gs = warp_reduce_sum(gs);
        if (lane == 0) {
            s_w[0] = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
            s_wsum = 0.0f;
        }
    }
    __syncthreads();
    const float inv_s = s_w[0];
    for (int i = tid; i < E; i += 256) s_vals[i] *= inv_s;
    __syncthreads();

    int* ids = out_ids + (size_t)t * K_top;
    float* wts = out_wts + (size_t)t * K_top;
    for (int k = 0; k < K_top; ++k) {
        float bv = -2.0f;
        int bi = 0x7fffffff;
        for (int i = tid; i < E; i += 256) {
            const float v = s_vals[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_w[warp] = bv;
            s_idx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_w[lane] : -2.0f;
            int wi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                const int oi = __shfl_down_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                ids[k] = wi;
                wts[k] = wv;
                s_vals[wi] = -2.0f;
                s_wsum += wv;
            }
        }
        __syncthreads();
    }
    if (tid < K_top) {
        const float inv_w = (s_wsum > 0.0f) ? (1.0f / s_wsum) : 1.0f;
        wts[tid] *= inv_w;
    }
}

__global__ void __launch_bounds__(32, 8) k_moe_route_softmax_topk_warp(
    const float* __restrict__ logits,
    int* __restrict__ out_ids,
    float* __restrict__ out_wts,
    int M, int E, int K_top
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int lane = threadIdx.x & 31;
    const float* lr = logits + (size_t)t * (size_t)E;

    float vals[16];
    float mx = -3.402823466e+38f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int idx = lane + j * 32;
        if (idx < E) {
            const float v = __ldg(lr + idx);
            vals[j] = v;
            mx = fmaxf(mx, v);
        } else {
            vals[j] = -3.402823466e+38f;
        }
    }
    const float gmax = warp_reduce_max(mx);

    float sm = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int idx = lane + j * 32;
        if (idx < E) {
            const float ev = expf(vals[j] - gmax);
            vals[j] = ev;
            sm += ev;
        } else {
            vals[j] = -2.0f;
        }
    }
    const float gs = __shfl_sync(0xffffffffu, warp_reduce_sum(sm), 0);
    const float inv_s = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int idx = lane + j * 32;
        if (idx < E) {
            vals[j] *= inv_s;
        }
    }

    int my_id = 0;
    float my_wt = 0.0f;
    float wsum = 0.0f;
    for (int k = 0; k < K_top; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int idx = lane + j * 32;
            const float v = vals[j];
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        bv = __shfl_sync(0xffffffffu, bv, 0);
        bi = __shfl_sync(0xffffffffu, bi, 0);
        if (lane == k) {
            my_id = bi;
            my_wt = bv;
        }
        wsum += bv;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (lane + j * 32 == bi) {
                vals[j] = -2.0f;
            }
        }
    }
    const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
    if (lane < K_top) {
        out_ids[(size_t)t * (size_t)K_top + lane] = my_id;
        out_wts[(size_t)t * (size_t)K_top + lane] = my_wt * inv_w;
    }
}

__global__ void k_moe_build_resident_topk_desc(
    const int* __restrict__ eids,
    const float* __restrict__ wts,
    const uint64_t* __restrict__ g_table,
    const uint64_t* __restrict__ u_table,
    const uint64_t* __restrict__ d_table,
    MoeTopKDesc* __restrict__ desc,
    int K_top
) {
    if (threadIdx.x == 0) {
        desc->n_hits = K_top;
        for (int k = 0; k < K_top; ++k) {
            const int e = eids[k];
            desc->g_ptrs[k] = g_table[e];
            desc->u_ptrs[k] = u_table[e];
            desc->d_ptrs[k] = d_table[e];
            desc->weights[k] = wts[k];
        }
    }
}

__global__ void k_moe_reduce_add_shexp(
    float* __restrict__ dst_cur,
    const float* __restrict__ tmp_down,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    int n_hits, int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float acc = 0.0f;
    for (int h = 0; h < n_hits; ++h) {
        acc += tmp_down[(size_t)h * N + idx];
    }
    if (shexp_out != nullptr) {
        const float sg = (shexp_gate_scalar != nullptr) ? sigmoidf_fast(*shexp_gate_scalar) : 1.0f;
        acc += sg * shexp_out[idx];
    }
    dst_cur[idx] += acc;
}

__global__ void k_shexp_gate_add_mt(
    float* __restrict__ dst_cur,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalars,
    int M, int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    const int t = idx / D;
    dst_cur[idx] += sigmoidf_fast(shexp_gate_scalars[t]) * shexp_out[idx];
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_reduce_add_shexp(
    float* __restrict__ dst_cur,
    const float* __restrict__ tmp_down,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalars,
    const MoeGroupDesc* __restrict__ descs,
    int n_descs, int M, int N
) {
    __shared__ int s_slots[256];
    __shared__ int s_wsum[8];
    __shared__ int s_n_match;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = blockIdx.y;
    const int idx = blockIdx.x * 256 + tid;
    if (tok >= M) return;
    const int ng = (n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt;
    const int total_e = ng * 4;
    float acc = 0.0f;
    int any_hit = 0;
    for (int base = 0; base < total_e; base += 256) {
        const int e = base + tid;
        int matched = 0;
        int my_slot = 0;
        if (e < total_e) {
            const MoeGroupDesc* dp = descs + (e >> 2);
            const int m = e & 3;
            if (m < dp->m_cnt && dp->tok_ids[m] == tok) {
                matched = 1;
                my_slot = dp->mid_base + m;
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, matched != 0);
        const int wrank = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_wsum[warp] = __popc(mask);
        __syncthreads();
        if (tid == 0) {
            int sum = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int v = s_wsum[w];
                s_wsum[w] = sum;
                sum += v;
            }
            s_n_match = sum;
        }
        __syncthreads();
        if (matched != 0) {
            s_slots[s_wsum[warp] + wrank] = my_slot;
        }
        __syncthreads();
        const int n_match = s_n_match;
        if (n_match > 0) {
            any_hit = 1;
            if (idx < N) {
                for (int h = 0; h < n_match; ++h) {
                    acc += __ldg(tmp_down + (size_t)s_slots[h] * N + idx);
                }
            }
        }
        if (base + 256 < total_e) __syncthreads();
    }
    if (idx < N) {
        if (shexp_out != nullptr) {
            const float sg = (shexp_gate_scalars != nullptr) ? sigmoidf_fast(__ldg(shexp_gate_scalars + tok)) : 1.0f;
            acc += sg * __ldg(shexp_out + (size_t)tok * N + idx);
            dst_cur[(size_t)tok * N + idx] += acc;
        } else if (any_hit != 0) {
            dst_cur[(size_t)tok * N + idx] += acc;
        }
    }
}

}
