
struct __align__(16) BatchSegDesc {
    int slot_id;
    int row_off;
    int row_len;
    int start_pos;
    int write_back;
    int pad0;
    int pad1;
    int pad2;
};

struct __align__(16) BatchStepDesc {
    int tok_ids[8];
    int row_pos[8];
    int row_slot[8];
    int row_seg[8];
    float inv_temps[8];
    int n_rows;
    int n_segs;
    int top_k_req;
    int pad0;
    BatchSegDesc segs[8];
    int row_qsa_splits[8];
    int row_qsa_split_off[8];
};

struct __align__(16) GdnCommitLayerDesc {
    uint64_t qkv_in_ptr;
    uint64_t conv_w_ptr;
    uint64_t conv_state_ptr;
    uint64_t beta_raw_ptr;
    uint64_t alpha_raw_ptr;
    uint64_t dt_bias_ptr;
    uint64_t ssm_a_ptr;
    uint64_t s_state_ptr;
};

struct __align__(16) PleCommitLayerDesc {
    uint64_t normed_ptr;
    uint64_t hist_state_ptr;
};

struct __align__(16) QsaCommitLayerDesc {
    uint64_t k_idx_raw_ptr;
    uint64_t k_raw_ring_ptr;
};

struct __align__(16) CompactLogitsWire {
    float max_logit;
    int count;
    double sum_exp_all;
    int ids[64];
    float vals[64];
};

__device__ __forceinline__ uint32_t warp_reduce_max_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_reduce_or_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v |= __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int block_excl_scan_256(int val, int* s_warp, int& total_out) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int x = val;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += up;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int ws = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, ws, d);
            if (lane >= d) ws += up;
        }
        if (lane < 8) s_warp[lane] = ws;
    }
    __syncthreads();
    total_out = s_warp[7];
    const int w_off = (warp > 0) ? s_warp[warp - 1] : 0;
    return w_off + x - val;
}

__device__ __forceinline__ uint32_t topk_order_bits(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint64_t topk_block_key(float s, int b) {
    return ((uint64_t)topk_order_bits(s) << 32) | (uint32_t)(0xffffffffu - (uint32_t)b);
}

__device__ __forceinline__ int topk_key_id(uint64_t k) {
    return (int)(0xffffffffu - (uint32_t)k);
}

struct TopkPartStorage {
    union {
        int hist[4][256];
        uint32_t diff[16];
        int warp_scan[8];
        uint64_t ties[256];
    } u;
    uint64_t prefix;
    uint64_t anchor;
    uint64_t mask;
    int shift;
    int remaining;
    int selected_count;
};

template<int Items, class Store>
__device__ void select_topk_radix_sm75(
    uint64_t (&keys)[Items], int count, int K, TopkPartStorage& s, Store store
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (count <= K) {
        int kept = 0;
        #pragma unroll
        for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull) ? 1 : 0;
        int tot = 0;
        int rank = block_excl_scan_256(kept, s.u.warp_scan, tot);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (keys[j] != 0ull) store(rank++, keys[j]);
        }
        return;
    }
    if (tid == 0) s.anchor = 0ull;
    __syncthreads();
    uint64_t mine = 0ull;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (mine == 0ull && keys[j] != 0ull) mine = keys[j];
    }
    if (mine != 0ull) atomicMax((unsigned long long*)&s.anchor, (unsigned long long)mine);
    __syncthreads();
    const uint64_t anchor = s.anchor;
    uint64_t difference = 0ull;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull) difference |= (keys[j] ^ anchor);
    }
    const uint32_t lo_w = warp_reduce_or_u32((uint32_t)difference);
    const uint32_t hi_w = warp_reduce_or_u32((uint32_t)(difference >> 32));
    if (lane == 0) {
        s.u.diff[warp] = lo_w;
        s.u.diff[8 + warp] = hi_w;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t lo = warp_reduce_or_u32((lane < 8) ? s.u.diff[lane] : 0u);
        const uint32_t hi = warp_reduce_or_u32((lane < 8) ? s.u.diff[8 + lane] : 0u);
        if (lane == 0) {
            const int msb = (hi != 0u) ? (63 - __clz((int)hi)) : ((lo != 0u) ? (31 - __clz((int)lo)) : 0);
            s.shift = (msb / 8) * 8;
            s.mask = (s.shift >= 56) ? 0ull : (~0ull << (s.shift + 8));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= 8) {
        for (int i = tid; i < 1024; i += 256) {
            s.u.hist[i >> 8][i & 255] = 0;
        }
        __syncthreads();
        const uint64_t mask = s.mask;
        const uint64_t prefix = s.prefix;
        #pragma unroll
        for (int j = 0; j < Items; ++j) {
            const uint64_t key = keys[j];
            if (key != 0ull && (key & mask) == prefix) {
                atomicAdd(&s.u.hist[warp & 3][(key >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        const int h_cnt = s.u.hist[0][tid] + s.u.hist[1][tid] + s.u.hist[2][tid] + s.u.hist[3][tid];
        __syncthreads();
        int total_c = 0;
        const int below = block_excl_scan_256(h_cnt, s.u.warp_scan, total_c);
        const int above = total_c - below - h_cnt;
        const int remaining = s.remaining;
        __syncthreads();
        if (above < remaining && above + h_cnt >= remaining) {
            s.prefix |= ((uint64_t)tid << shift);
            s.mask |= (255ull << shift);
            s.remaining = remaining - above;
            s.selected_count = h_cnt;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t threshold = s.prefix;
    int kept = 0;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull && keys[j] >= threshold) ++kept;
    }
    int tot = 0;
    int rank = block_excl_scan_256(kept, s.u.warp_scan, tot);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull && keys[j] >= threshold) store(rank++, keys[j]);
    }
}

template<int Items, class Store>
__device__ void select_topk_fast_sm75(
    uint64_t (&keys)[Items], int count, int K, TopkPartStorage& s, Store store
) {
    if (count <= K) {
        select_topk_radix_sm75(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t highest = 0u;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const uint32_t sc = (uint32_t)(keys[j] >> 32);
        if (sc > highest) highest = sc;
    }
    highest = warp_reduce_max_u32(highest);
    if (lane == 0) s.u.diff[warp] = highest;
    __syncthreads();
    if (warp == 0) {
        const uint32_t h_all = warp_reduce_max_u32((lane < 8) ? s.u.diff[lane] : 0u);
        if (lane == 0) {
            s.anchor = (h_all > (4u << 23)) ? (uint64_t)(h_all - (4u << 23)) : 0ull;
        }
    }
    __syncthreads();
    const uint32_t base = (uint32_t)s.anchor;
    for (int i = tid; i < 1024; i += 256) {
        s.u.hist[i >> 8][i & 255] = 0;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull) {
            const uint32_t sc = (uint32_t)(keys[j] >> 32);
            const uint32_t clamped = (sc > base) ? (sc - base) : 0u;
            const uint32_t bin = min(255u, clamped >> 17);
            atomicAdd(&s.u.hist[warp & 3][bin], 1);
        }
    }
    __syncthreads();
    const int h_cnt = s.u.hist[0][tid] + s.u.hist[1][tid] + s.u.hist[2][tid] + s.u.hist[3][tid];
    __syncthreads();
    int total_c = 0;
    const int below = block_excl_scan_256(h_cnt, s.u.warp_scan, total_c);
    const int above = total_c - below - h_cnt;
    __syncthreads();
    if (above < K && above + h_cnt >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = h_cnt;
    }
    __syncthreads();
    const uint32_t cutoff = (uint32_t)s.shift;
    const int boundary = s.selected_count;
    const int keep = s.remaining;
    __syncthreads();
    if (boundary > 256 && keep != boundary) {
        select_topk_radix_sm75(keys, count, K, s, store);
        return;
    }
    uint32_t in_mask = 0u;
    uint32_t eq_mask = 0u;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull) {
            const uint32_t sc = (uint32_t)(keys[j] >> 32);
            const uint32_t clamped = (sc > base) ? (sc - base) : 0u;
            const uint32_t bin = min(255u, clamped >> 17);
            if (bin > cutoff || (keep == boundary && bin == cutoff)) in_mask |= (1u << j);
            if (bin == cutoff && keep != boundary) eq_mask |= (1u << j);
        }
    }
    int tot_packed = 0;
    const int rank = block_excl_scan_256((__popc(in_mask) << 16) + __popc(eq_mask), s.u.warp_scan, tot_packed);
    __syncthreads();
    int i_out = rank >> 16;
    int t_out = rank & 65535;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in_mask & (1u << j)) store(i_out++, keys[j]);
        if (eq_mask & (1u << j)) s.u.ties[t_out++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = s.u.ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) {
            if (s.u.ties[p] > key) ++better;
        }
        if (better < keep) store(K - keep + better, key);
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 4) k_ple_dilated_conv_add_segs(
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    const float* __restrict__ conv_w,
    const uint64_t* __restrict__ slot_hist_ptrs,
    const uint64_t* __restrict__ slot_replay_ptrs,
    float* __restrict__ res_hc,
    const BatchStepDesc* __restrict__ desc,
    int ch_total
) {
    const int seg_i = blockIdx.y;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= ch_total) return;

    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    const int write_back = __ldg(&desc->segs[seg_i].write_back);

    float* hist_state = reinterpret_cast<float*>(__ldg(slot_hist_ptrs + slot_id));
    float* replay_dst = (write_back == 0 && slot_replay_ptrs != nullptr)
        ? reinterpret_cast<float*>(__ldg(slot_replay_ptrs + slot_id))
        : nullptr;

    const float w0 = conv_w[(size_t)ch * 4 + 0];
    const float w1 = conv_w[(size_t)ch * 4 + 1];
    const float w2 = conv_w[(size_t)ch * 4 + 2];
    const float w3 = conv_w[(size_t)ch * 4 + 3];

    float h[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        h[k] = __ldg(hist_state + (size_t)k * ch_total + ch);
    }

    for (int t = 0; t < row_len; ++t) {
        const size_t off = (size_t)(row_off + t) * ch_total + ch;
        const float cur = normed[off];
        if (replay_dst != nullptr) {
            replay_dst[(size_t)t * ch_total + ch] = cur;
        }
        const float conv = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        res_hc[off] += gated[off] + siluf_fast(conv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = h[k + 1];
        h[8] = cur;
    }

    if (write_back != 0) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            hist_state[(size_t)k * ch_total + ch] = h[k];
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gdn_conv1d_silu_segs(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    const uint64_t* __restrict__ slot_conv_ptrs,
    const uint64_t* __restrict__ slot_replay_qkv_ptrs,
    float* __restrict__ qkv_out,
    const BatchStepDesc* __restrict__ desc,
    int conv_ch
) {
    const int seg_i = blockIdx.y;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_ch) return;

    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    const int write_back = __ldg(&desc->segs[seg_i].write_back);

    float* conv_state = reinterpret_cast<float*>(__ldg(slot_conv_ptrs + slot_id));
    float* replay_dst = (write_back == 0 && slot_replay_qkv_ptrs != nullptr)
        ? reinterpret_cast<float*>(__ldg(slot_replay_qkv_ptrs + slot_id))
        : nullptr;

    const float w0 = conv_w[(size_t)ch * 4 + 0];
    const float w1 = conv_w[(size_t)ch * 4 + 1];
    const float w2 = conv_w[(size_t)ch * 4 + 2];
    const float w3 = conv_w[(size_t)ch * 4 + 3];
    float s0 = __ldg(conv_state + (size_t)0 * conv_ch + ch);
    float s1 = __ldg(conv_state + (size_t)1 * conv_ch + ch);
    float s2 = __ldg(conv_state + (size_t)2 * conv_ch + ch);

    for (int t = 0; t < row_len; ++t) {
        const size_t off = (size_t)(row_off + t) * conv_ch + ch;
        const float x = qkv_in[off];
        if (replay_dst != nullptr) {
            replay_dst[(size_t)t * conv_ch + ch] = x;
        }
        const float c = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[off] = siluf_fast(c);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    if (write_back != 0) {
        conv_state[(size_t)0 * conv_ch + ch] = s0;
        conv_state[(size_t)1 * conv_ch + ch] = s1;
        conv_state[(size_t)2 * conv_ch + ch] = s2;
    }
}

__global__ void __launch_bounds__(128, 8) k_gdn_save_gates_segs(
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const uint64_t* __restrict__ slot_replay_beta_ptrs,
    const uint64_t* __restrict__ slot_replay_alpha_ptrs,
    const BatchStepDesc* __restrict__ desc,
    int H_v
) {
    const int seg_i = blockIdx.x;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    if (__ldg(&desc->segs[seg_i].write_back) != 0) return;
    const int hv = threadIdx.x;
    if (hv >= H_v) return;
    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    float* b_dst = reinterpret_cast<float*>(__ldg(slot_replay_beta_ptrs + slot_id));
    float* a_dst = reinterpret_cast<float*>(__ldg(slot_replay_alpha_ptrs + slot_id));
    if (b_dst == nullptr || a_dst == nullptr) return;
    for (int t = 0; t < row_len; ++t) {
        b_dst[(size_t)t * H_v + hv] = beta_raw[(size_t)(row_off + t) * H_v + hv];
        a_dst[(size_t)t * H_v + hv] = alpha_raw[(size_t)(row_off + t) * H_v + hv];
    }
}

__global__ void __launch_bounds__(256, 4) k_save_res_hc_segs(
    const float* __restrict__ res_hc,
    const uint64_t* __restrict__ slot_res_hc_ptrs,
    const BatchStepDesc* __restrict__ desc,
    int hc_dim
) {
    const int seg_i = blockIdx.y;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    if (__ldg(&desc->segs[seg_i].write_back) != 0) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hc_dim) return;
    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    float* dst = reinterpret_cast<float*>(__ldg(slot_res_hc_ptrs + slot_id));
    if (dst == nullptr) return;
    for (int t = 0; t < row_len; ++t) {
        dst[(size_t)t * hc_dim + j] = res_hc[(size_t)(row_off + t) * hc_dim + j];
    }
}

__global__ void __launch_bounds__(256, 3) k_gdn_window_verify_segs(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    const uint64_t* __restrict__ slot_s_ptrs,
    float* __restrict__ o_out,
    const BatchStepDesc* __restrict__ desc,
    int H_k, int H_v, int conv_ch, int repeat_mode
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[8][32];
    __shared__ float s_delta[32];

    const int seg_i = blockIdx.y;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    const int hv = blockIdx.x >> 2;
    const int tile_v = blockIdx.x & 3;
    if (hv >= H_v) return;

    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    const int write_back = __ldg(&desc->segs[seg_i].write_back);

    const int grp = H_v / H_k;
    const int hk = (repeat_mode == 0) ? (hv % H_k) : (hv / grp);
    const int j_loc = threadIdx.x & 31;
    const int r_grp = threadIdx.x >> 5;
    const int j = tile_v * 32 + j_loc;

    float* S_state = reinterpret_cast<float*>(__ldg(slot_s_ptrs + slot_id));
    float* S_h = S_state + (size_t)hv * 16384;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        s_reg[r] = __ldg(S_h + (size_t)i * 128 + j);
    }

    for (int local_t = 0; local_t < row_len; ++local_t) {
        const int tok_idx = row_off + local_t;
        const float* q_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)hk * 128;
        const float* k_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)(H_k + hk) * 128;
        const float* v_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)(2 * H_k + hv) * 128;

        if (threadIdx.x < 128) {
            s_q[threadIdx.x] = __ldg(q_ptr + threadIdx.x);
            s_k[threadIdx.x] = __ldg(k_ptr + threadIdx.x);
        }
        __syncthreads();

        const float decay = expf(__ldg(g_arr + (size_t)tok_idx * H_v + hv));
        const float beta = __ldg(beta_arr + (size_t)tok_idx * H_v + hv);

        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            const float sv = s_reg[r] * decay;
            s_reg[r] = sv;
            sk_part = fmaf(sv, s_k[i], sk_part);
        }
        s_red[r_grp][j_loc] = sk_part;
        __syncthreads();

        if (r_grp == 0) {
            float sk = 0.0f;
            #pragma unroll
            for (int rg = 0; rg < 8; ++rg) sk += s_red[rg][j_loc];
            s_delta[j_loc] = (__ldg(v_ptr + j) - sk) * beta;
        }
        __syncthreads();

        const float delta = s_delta[j_loc];
        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            const float sv = fmaf(s_k[i], delta, s_reg[r]);
            s_reg[r] = sv;
            o_part = fmaf(sv, s_q[i], o_part);
        }
        s_red[r_grp][j_loc] = o_part;
        __syncthreads();

        if (r_grp == 0) {
            float ov = 0.0f;
            #pragma unroll
            for (int rg = 0; rg < 8; ++rg) ov += s_red[rg][j_loc];
            o_out[(size_t)tok_idx * (size_t)H_v * 128 + (size_t)hv * 128 + j] = ov * 0.08838834764831845f;
        }
        __syncthreads();
    }

    if (write_back != 0) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            S_h[(size_t)i * 128 + j] = s_reg[r];
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_gdn_commit_conv_l2_layers(
    const GdnCommitLayerDesc* __restrict__ layers,
    float* __restrict__ beta_all,
    float* __restrict__ g_all,
    const int* __restrict__ d_n_keep,
    int n_keep_fb, int n_gdn, int H_k, int H_v, int conv_ch, float eps
) {
    __shared__ float s_w[4];
    const int il = blockIdx.y;
    if (il >= n_gdn) return;
    const int n_keep = (d_n_keep != nullptr) ? __ldg(d_n_keep) : n_keep_fb;
    if (n_keep <= 0 || n_keep > 8) return;

    const GdnCommitLayerDesc ld = layers[il];
    const int item = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_heads_all = 2 * H_k + H_v;

    if (item < n_heads_all) {
        const int ch = item * 128 + tid;
        if (ch >= conv_ch) return;
        float* qkv_io = reinterpret_cast<float*>(ld.qkv_in_ptr);
        const float* conv_w = reinterpret_cast<const float*>(ld.conv_w_ptr);
        float* conv_state = reinterpret_cast<float*>(ld.conv_state_ptr);

        const float w0 = conv_w[(size_t)ch * 4 + 0];
        const float w1 = conv_w[(size_t)ch * 4 + 1];
        const float w2 = conv_w[(size_t)ch * 4 + 2];
        const float w3 = conv_w[(size_t)ch * 4 + 3];
        float s0 = conv_state[(size_t)0 * conv_ch + ch];
        float s1 = conv_state[(size_t)1 * conv_ch + ch];
        float s2 = conv_state[(size_t)2 * conv_ch + ch];

        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int t = 0; t < n_keep; ++t) {
            const size_t off = (size_t)t * conv_ch + ch;
            const float x = qkv_io[off];
            const float v = siluf_fast(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
            s0 = s1;
            s1 = s2;
            s2 = x;
            if (item < 2 * H_k) {
                float ss = warp_reduce_sum(v * v);
                if (lane == 0) s_w[warp] = ss;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < 4) ? s_w[lane] : 0.0f;
                    tot = warp_reduce_sum(tot);
                    if (lane == 0) s_w[0] = rsqrtf(tot + eps);
                }
                __syncthreads();
                qkv_io[off] = v * s_w[0];
                __syncthreads();
            } else {
                qkv_io[off] = v;
            }
        }
        conv_state[(size_t)0 * conv_ch + ch] = s0;
        conv_state[(size_t)1 * conv_ch + ch] = s1;
        conv_state[(size_t)2 * conv_ch + ch] = s2;
    } else if (item == n_heads_all && tid < H_v) {
        const float* br = reinterpret_cast<const float*>(ld.beta_raw_ptr);
        const float* ar = reinterpret_cast<const float*>(ld.alpha_raw_ptr);
        const float* db = reinterpret_cast<const float*>(ld.dt_bias_ptr);
        const float* sa = reinterpret_cast<const float*>(ld.ssm_a_ptr);
        const float dtb = db[tid];
        const float sv_a = sa[tid];
        float* bo = beta_all + (size_t)il * 8 * (size_t)H_v;
        float* go = g_all + (size_t)il * 8 * (size_t)H_v;
        for (int t = 0; t < n_keep; ++t) {
            const size_t off = (size_t)t * H_v + tid;
            bo[off] = sigmoidf_fast(br[off]);
            go[off] = softplusf_exact(ar[off] + dtb) * sv_a;
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_gdn_commit_state_layers(
    const GdnCommitLayerDesc* __restrict__ layers,
    const float* __restrict__ beta_all,
    const float* __restrict__ g_all,
    const int* __restrict__ d_n_keep,
    int n_keep_fb, int n_gdn, int H_k, int H_v, int conv_ch, int repeat_mode
) {
    __shared__ float s_k[128];
    __shared__ float s_red[8][32];
    __shared__ float s_delta[32];

    const int il = blockIdx.y;
    if (il >= n_gdn) return;
    const int n_keep = (d_n_keep != nullptr) ? __ldg(d_n_keep) : n_keep_fb;
    if (n_keep <= 0 || n_keep > 8) return;

    const int hv = blockIdx.x >> 2;
    const int tile_v = blockIdx.x & 3;
    if (hv >= H_v) return;

    const GdnCommitLayerDesc ld = layers[il];
    const float* qkv_silu = reinterpret_cast<const float*>(ld.qkv_in_ptr);
    const float* beta_arr = beta_all + (size_t)il * 8 * (size_t)H_v;
    const float* g_arr = g_all + (size_t)il * 8 * (size_t)H_v;
    float* S_h = reinterpret_cast<float*>(ld.s_state_ptr) + (size_t)hv * 16384;

    const int grp = H_v / H_k;
    const int hk = (repeat_mode == 0) ? (hv % H_k) : (hv / grp);
    const int j_loc = threadIdx.x & 31;
    const int r_grp = threadIdx.x >> 5;
    const int j = tile_v * 32 + j_loc;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        s_reg[r] = __ldg(S_h + (size_t)i * 128 + j);
    }

    for (int t = 0; t < n_keep; ++t) {
        const float* k_ptr = qkv_silu + (size_t)t * conv_ch + (size_t)(H_k + hk) * 128;
        const float* v_ptr = qkv_silu + (size_t)t * conv_ch + (size_t)(2 * H_k + hv) * 128;
        if (threadIdx.x < 128) {
            s_k[threadIdx.x] = __ldg(k_ptr + threadIdx.x);
        }
        __syncthreads();

        const float decay = expf(__ldg(g_arr + (size_t)t * H_v + hv));
        const float beta = __ldg(beta_arr + (size_t)t * H_v + hv);

        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            const float sv = s_reg[r] * decay;
            s_reg[r] = sv;
            sk_part = fmaf(sv, s_k[i], sk_part);
        }
        s_red[r_grp][j_loc] = sk_part;
        __syncthreads();

        if (r_grp == 0) {
            float sk = 0.0f;
            #pragma unroll
            for (int rg = 0; rg < 8; ++rg) sk += s_red[rg][j_loc];
            s_delta[j_loc] = (__ldg(v_ptr + j) - sk) * beta;
        }
        __syncthreads();

        const float delta = s_delta[j_loc];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            s_reg[r] = fmaf(s_k[i], delta, s_reg[r]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        S_h[(size_t)i * 128 + j] = s_reg[r];
    }
}

__global__ void __launch_bounds__(256, 4) k_spec_commit_ple_qsa_layers(
    const PleCommitLayerDesc* __restrict__ ple_descs,
    const QsaCommitLayerDesc* __restrict__ qsa_descs,
    const int* __restrict__ d_n_keep,
    int n_keep_fb, int start_pos, int n_ple, int n_qsa, int ch_total
) {
    const int n_keep = (d_n_keep != nullptr) ? __ldg(d_n_keep) : n_keep_fb;
    if (n_keep <= 0 || n_keep > 8) return;
    const int item = blockIdx.y;
    if (item < n_ple) {
        const int ch = blockIdx.x * blockDim.x + threadIdx.x;
        if (ch >= ch_total) return;
        const PleCommitLayerDesc pd = ple_descs[item];
        const float* normed = reinterpret_cast<const float*>(pd.normed_ptr);
        float* hist_state = reinterpret_cast<float*>(pd.hist_state_ptr);
        if (normed == nullptr || hist_state == nullptr) return;
        float h[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) h[k] = hist_state[(size_t)k * ch_total + ch];
        for (int t = 0; t < n_keep; ++t) {
            const float cur = normed[(size_t)t * ch_total + ch];
            #pragma unroll
            for (int k = 0; k < 8; ++k) h[k] = h[k + 1];
            h[8] = cur;
        }
        #pragma unroll
        for (int k = 0; k < 9; ++k) hist_state[(size_t)k * ch_total + ch] = h[k];
    } else if (item < n_ple + n_qsa && blockIdx.x == 0 && threadIdx.x < 128) {
        const int qs = item - n_ple;
        const int tid = threadIdx.x;
        const QsaCommitLayerDesc qd = qsa_descs[qs];
        const float* k_src = reinterpret_cast<const float*>(qd.k_idx_raw_ptr);
        float* k_ring = reinterpret_cast<float*>(qd.k_raw_ring_ptr);
        if (k_src == nullptr || k_ring == nullptr) return;
        for (int t = 0; t < n_keep; ++t) {
            const int slot = (start_pos + t) & 3;
            k_ring[(size_t)slot * 128 + tid] = k_src[(size_t)t * 128 + tid];
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_prep_qkv_write_q8_segs(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    const uint64_t* __restrict__ slot_vram_kv_ptrs,
    const uint64_t* __restrict__ slot_host_kv_ptrs,
    const uint64_t* __restrict__ slot_page_table_ptrs,
    const BatchStepDesc* __restrict__ desc,
    int M, int H_q, int H_kv, int head_dim, int n_rot, float theta, float eps, int rope_neox, int kv_rot
) {
    __shared__ float s_w[8];
    __shared__ float s_vec[256];
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = __ldg(&desc->row_pos[t]);
    const int slot_id = __ldg(&desc->row_slot[t]);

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
        uint8_t* vram_kv_base = reinterpret_cast<uint8_t*>(__ldg(slot_vram_kv_ptrs + slot_id));
        uint8_t* host_kv_base = reinterpret_cast<uint8_t*>(__ldg(slot_host_kv_ptrs + slot_id));
        const int* page_table = reinterpret_cast<const int*>(__ldg(slot_page_table_ptrs + slot_id));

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

__global__ void __launch_bounds__(128, 4) k_qsa_idx_prep_q_and_pool_k_segs(
    const float* __restrict__ q_idx_raw,
    const float* __restrict__ k_idx_raw,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    const uint64_t* __restrict__ slot_k_ring_ptrs,
    const uint64_t* __restrict__ slot_k_pool_ptrs,
    const uint64_t* __restrict__ slot_replay_k_ptrs,
    float* __restrict__ q_idx_out,
    const BatchStepDesc* __restrict__ desc,
    int M, int n_rot, float theta, float eps, int rope_neox
) {
    __shared__ float s_w[4];
    __shared__ float s_vec[128];
    __shared__ float s_ring[4][128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = blockIdx.y;
    const int item = blockIdx.x;

    if (item < 4) {
        if (t >= M) return;
        const int pos = __ldg(&desc->row_pos[t]);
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
    } else if (item == 4) {
        const int n_segs = __ldg(&desc->n_segs);
        if (t >= n_segs) return;
        const int slot_id = __ldg(&desc->segs[t].slot_id);
        const int row_off = __ldg(&desc->segs[t].row_off);
        const int row_len = __ldg(&desc->segs[t].row_len);
        const int start_pos = __ldg(&desc->segs[t].start_pos);
        const int write_back = __ldg(&desc->segs[t].write_back);

        float* k_raw_ring = reinterpret_cast<float*>(__ldg(slot_k_ring_ptrs + slot_id));
        __half* k_pool_out = reinterpret_cast<__half*>(__ldg(slot_k_pool_ptrs + slot_id));
        float* replay_k = (write_back == 0 && slot_replay_k_ptrs != nullptr)
            ? reinterpret_cast<float*>(__ldg(slot_replay_k_ptrs + slot_id))
            : nullptr;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_ring[r][tid] = k_raw_ring[(size_t)r * 128 + tid];
        }
        __syncthreads();

        for (int s_i = 0; s_i < row_len; ++s_i) {
            const int p = start_pos + s_i;
            const int rslot = p & 3;
            const float kv = k_idx_raw[(size_t)(row_off + s_i) * 128 + tid];
            s_ring[rslot][tid] = kv;
            if (replay_k != nullptr) {
                replay_k[(size_t)s_i * 128 + tid] = kv;
            }
            __syncthreads();
            if (rslot == 3) {
                const int b = p >> 2;
                const float mean_v = 0.25f * (
                    s_ring[0][tid] + s_ring[1][tid] + s_ring[2][tid] + s_ring[3][tid]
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
        if (write_back != 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                k_raw_ring[(size_t)r * 128 + tid] = s_ring[r][tid];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_qsa_idx_score_blocks_segs(
    const float* __restrict__ q_idx,
    const uint64_t* __restrict__ slot_k_pool_ptrs,
    float* __restrict__ scores_out,
    const BatchStepDesc* __restrict__ desc,
    int M, int score_stride
) {
    const int t = blockIdx.y;
    if (t >= M) return;
    const int q_pos = __ldg(&desc->row_pos[t]);
    const int n_kv = q_pos + 1;
    if (n_kv <= 2051) return;
    const int n_blocks = n_kv >> 2;
    if ((int)blockIdx.x * 8 >= n_blocks) return;
    const int slot_id = __ldg(&desc->row_slot[t]);
    const __half* k_pool = reinterpret_cast<const __half*>(__ldg(slot_k_pool_ptrs + slot_id));

    __shared__ float s_q[4][128];
    const float* qt = q_idx + (size_t)t * 512;
    for (int i = threadIdx.x; i < 512; i += 256) {
        s_q[i >> 7][i & 127] = qt[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 8;
    float* dst = scores_out + (size_t)t * (size_t)score_stride;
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
        if (lane == 0) dst[b] = total;
    }
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_sample_segs(
    const float* __restrict__ scores,
    int* __restrict__ out_cells,
    const BatchStepDesc* __restrict__ desc,
    int M, int score_stride, int k_blk
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint32_t* s_keys = reinterpret_cast<uint32_t*>(smem_raw);
    int* s_ids = reinterpret_cast<int*>(smem_raw + 8192);
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw + 16384);
    int* s_ctl = reinterpret_cast<int*>(smem_raw + 17408);

    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int q_pos = __ldg(&desc->row_pos[t]);
    const int n_kv = q_pos + 1;
    if (n_kv <= 2051) return;
    const int n_blocks = n_kv >> 2;
    const float* row_sc = scores + (size_t)t * (size_t)score_stride;
    int* row_cells = out_cells + (size_t)t * 2051;

    topk_sample_emit_blks<true>(row_sc, n_blocks, k_blk, row_cells, s_keys, s_ids, s_hist, s_ctl, tid);
    const int tail_start = (n_kv >> 2) << 2;
    const int tail_cnt = n_kv - tail_start;
    if (tid < 3) {
        row_cells[k_blk * 4 + tid] = (tid < tail_cnt) ? (tail_start + tid) : -1;
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_topk_part_s1(
    const float* __restrict__ scores,
    uint64_t* __restrict__ cand_keys,
    const BatchStepDesc* __restrict__ desc,
    int n_q, int n_blocks_fb, int score_stride, int n_parts, int k_blk
) {
    __shared__ TopkPartStorage s;
    const int part = blockIdx.x;
    const int qi = blockIdx.y;
    if (part >= n_parts || qi >= n_q) return;

    int n_blocks = n_blocks_fb;
    if (desc != nullptr) {
        const int n_kv = __ldg(&desc->row_pos[qi]) + 1;
        if (n_kv <= 2051) return;
        n_blocks = n_kv >> 2;
    }
    const int base = part * 4096;
    uint64_t* out = cand_keys + ((size_t)qi * (size_t)n_parts + (size_t)part) * (size_t)k_blk;
    const int tid = threadIdx.x;
    if (base >= n_blocks) {
        if (desc == nullptr) {
            for (int i = tid; i < k_blk; i += 256) out[i] = 0ull;
        }
        return;
    }
    const float* row_sc = scores + (size_t)qi * (size_t)score_stride;
    uint64_t keys[16];
    int valid = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int b = base + tid + j * 256;
        if (b < n_blocks) {
            const float v = __ldg(row_sc + b);
            if (v > -1e29f) {
                keys[j] = topk_block_key(v, b);
                ++valid;
            } else {
                keys[j] = 0ull;
            }
        } else {
            keys[j] = 0ull;
        }
    }
    const int count = min(4096, n_blocks - base);
    if (count < k_blk) {
        for (int i = tid; i < k_blk; i += 256) out[i] = 0ull;
        __syncthreads();
    }
    int tot_valid = 0;
    (void)block_excl_scan_256(valid, s.u.warp_scan, tot_valid);
    __syncthreads();
    if (tot_valid < k_blk) {
        for (int i = tid; i < k_blk; i += 256) out[i] = 0ull;
        __syncthreads();
    }
    select_topk_fast_sm75<16>(keys, tot_valid, k_blk, s, [out](int rank, uint64_t key) {
        out[rank] = key;
    });
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_topk_part_merge(
    const uint64_t* __restrict__ in_keys,
    uint64_t* __restrict__ out_keys,
    int* __restrict__ out_blks,
    int* __restrict__ out_cells,
    const BatchStepDesc* __restrict__ desc,
    int n_q, int n_in_lists, int n_out_groups, int k_blk, int q_pos_fb
) {
    __shared__ TopkPartStorage s;
    const int grp = blockIdx.x;
    const int qi = blockIdx.y;
    if (grp >= n_out_groups || qi >= n_q) return;
    const int tid = threadIdx.x;

    int q_pos = q_pos_fb + qi;
    int active_lists = n_in_lists;
    if (desc != nullptr) {
        q_pos = __ldg(&desc->row_pos[qi]);
        if (q_pos + 1 <= 2051) return;
        const int n_blocks = (q_pos + 1) >> 2;
        const int blk_per_list = (q_pos_fb > 0) ? q_pos_fb : 4096;
        active_lists = min(n_in_lists, (n_blocks + blk_per_list - 1) / blk_per_list);
    }

    const int list0 = grp * 8;
    if (list0 >= active_lists) return;
    const int list1 = min(list0 + 8, active_lists);
    const int n_take = (list1 - list0) * k_blk;
    const uint64_t* src = in_keys + ((size_t)qi * (size_t)n_in_lists + (size_t)list0) * (size_t)k_blk;

    uint64_t keys[16];
    int valid = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int idx = tid + j * 256;
        if (idx < n_take) {
            const uint64_t k = __ldg(src + idx);
            keys[j] = k;
            if (k != 0ull) ++valid;
        } else {
            keys[j] = 0ull;
        }
    }
    int tot_valid = 0;
    (void)block_excl_scan_256(valid, s.u.warp_scan, tot_valid);
    __syncthreads();

    if (out_keys != nullptr) {
        uint64_t* dst = out_keys + ((size_t)qi * (size_t)n_out_groups + (size_t)grp) * (size_t)k_blk;
        if (tot_valid < k_blk) {
            for (int i = tid; i < k_blk; i += 256) dst[i] = 0ull;
            __syncthreads();
        }
        select_topk_fast_sm75<16>(keys, tot_valid, k_blk, s, [dst](int rank, uint64_t key) {
            dst[rank] = key;
        });
    } else if (out_cells != nullptr) {
        int* row_cells = out_cells + (size_t)qi * 2051;
        if (tot_valid < k_blk) {
            for (int i = tid; i < k_blk; i += 256) {
                row_cells[i * 4 + 0] = -1;
                row_cells[i * 4 + 1] = -1;
                row_cells[i * 4 + 2] = -1;
                row_cells[i * 4 + 3] = -1;
            }
            __syncthreads();
        }
        select_topk_fast_sm75<16>(keys, tot_valid, k_blk, s, [row_cells](int rank, uint64_t key) {
            const int b = topk_key_id(key);
            row_cells[rank * 4 + 0] = b * 4 + 0;
            row_cells[rank * 4 + 1] = b * 4 + 1;
            row_cells[rank * 4 + 2] = b * 4 + 2;
            row_cells[rank * 4 + 3] = b * 4 + 3;
        });
        const int n_kv = q_pos + 1;
        const int tail_start = (n_kv >> 2) << 2;
        const int tail_cnt = n_kv - tail_start;
        if (tid < 3) {
            row_cells[k_blk * 4 + tid] = (tid < tail_cnt) ? (tail_start + tid) : -1;
        }
    } else if (out_blks != nullptr) {
        int* row_blks = out_blks + (size_t)qi * (size_t)k_blk;
        if (tot_valid < k_blk) {
            for (int i = tid; i < k_blk; i += 256) row_blks[i] = -1;
            __syncthreads();
        }
        select_topk_fast_sm75<16>(keys, tot_valid, k_blk, s, [row_blks](int rank, uint64_t key) {
            row_blks[rank] = topk_key_id(key);
        });
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_decode_q8_gqa_splitk_batched(
    const float* __restrict__ Q,
    const uint64_t* __restrict__ slot_vram_kv_ptrs,
    const uint64_t* __restrict__ slot_host_kv_ptrs,
    const uint64_t* __restrict__ slot_page_table_ptrs,
    const int* __restrict__ cell_ids,
    const BatchStepDesc* __restrict__ desc,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int M, int H_q, int H_kv, int n_cells_in, int n_splits
) {
    __shared__ float s_red[8][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_p[16];

    const int hkv = blockIdx.x;
    const int sp = blockIdx.y;
    const int t = blockIdx.z;
    if (hkv >= H_kv || sp >= n_splits || t >= M) return;

    const int q_pos = __ldg(&desc->row_pos[t]);
    const int slot_id = __ldg(&desc->row_slot[t]);
    const uint8_t* kv_q8_base = reinterpret_cast<const uint8_t*>(__ldg(slot_vram_kv_ptrs + slot_id));
    const uint8_t* host_kv_base = reinterpret_cast<const uint8_t*>(__ldg(slot_host_kv_ptrs + slot_id));
    const int* page_table = reinterpret_cast<const int*>(__ldg(slot_page_table_ptrs + slot_id));
    const int* row_cells = (cell_ids != nullptr) ? (cell_ids + (size_t)t * 2051) : nullptr;

    const int G = H_q / H_kv;
    const int hq0 = hkv * G;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool use_sparse = (cell_ids != nullptr) && (q_pos + 1 > 2051);
    const int n_cells = use_sparse ? n_cells_in : (q_pos + 1);
    const float* Q_t = Q + (size_t)t * (size_t)H_q * 256;

    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        q_reg[g] = (g < G) ? (Q_t[(size_t)(hq0 + g) * 256 + tid] * 0.0625f) : 0.0f;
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
        const int pos = use_sparse ? row_cells[ci] : ci;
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
            const size_t out_idx = ((size_t)t * (size_t)H_q + (size_t)(hq0 + g)) * (size_t)n_splits + (size_t)sp;
            part_o[out_idx * 256 + tid] = o_reg[g];
            if (tid == 0) {
                part_ml[out_idx * 2 + 0] = s_m[g];
                part_ml[out_idx * 2 + 1] = s_l[g];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_qsa_split_reduce_gate_q8_batched(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ gate,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8,
    int M, int H_q, int n_splits, int kv_rot
) {
    __shared__ float s_vec[256];
    const int hq = blockIdx.x;
    const int t = blockIdx.y;
    if (hq >= H_q || t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base_idx = ((size_t)t * (size_t)H_q + (size_t)hq) * (size_t)n_splits;
    float m_tot = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_tot = fmaxf(m_tot, part_ml[(base_idx + sp) * 2 + 0]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t idx = base_idx + sp;
        const float ls = part_ml[idx * 2 + 1];
        if (ls > 0.0f) {
            const float sc = expf(part_ml[idx * 2 + 0] - m_tot);
            l_tot += ls * sc;
            o_tot += part_o[idx * 256 + tid] * sc;
        }
    }
    float base_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    if (kv_rot != 0) {
        s_vec[tid] = base_v;
        __syncthreads();
        fwht256_smem(s_vec, tid);
        base_v = s_vec[tid];
    }
    const size_t head_off = ((size_t)t * (size_t)H_q + (size_t)hq) * 256 + tid;
    const float v = (gate != nullptr) ? (base_v * sigmoidf_fast(gate[head_off])) : base_v;
    if (out_f32 != nullptr) out_f32[head_off] = v;
    if (out_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(out_q8)
            + ((size_t)t * (size_t)H_q + (size_t)hq) * 8 + warp;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_decode_q8_gqa_splitk_profile(
    const float* __restrict__ Q,
    const uint64_t* __restrict__ slot_vram_kv_ptrs,
    const uint64_t* __restrict__ slot_host_kv_ptrs,
    const uint64_t* __restrict__ slot_page_table_ptrs,
    const int* __restrict__ cell_ids,
    const BatchStepDesc* __restrict__ desc,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int M, int H_q, int H_kv, int n_cells_in, int split_cap
) {
    __shared__ float s_red[8][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_p[16];

    const int hkv = blockIdx.x;
    const int g_sp = blockIdx.y;
    if (hkv >= H_kv || g_sp >= split_cap || M <= 0) return;

    int t = -1;
    int sp = 0;
    int row_splits = 0;
    const int custom_enabled = __ldg(&desc->row_qsa_splits[0]) > 0;
    if (custom_enabled) {
        for (int r = 0; r < M; ++r) {
            const int off = __ldg(&desc->row_qsa_split_off[r]);
            const int cnt = __ldg(&desc->row_qsa_splits[r]);
            if (g_sp >= off && g_sp < off + cnt) {
                t = r;
                sp = g_sp - off;
                row_splits = cnt;
                break;
            }
        }
    } else {
        const int u_sp = max(1, split_cap / M);
        const int r = g_sp / u_sp;
        if (r < M) {
            t = r;
            sp = g_sp - r * u_sp;
            row_splits = u_sp;
        }
    }
    if (t < 0 || row_splits <= 0) return;

    const int q_pos = __ldg(&desc->row_pos[t]);
    const int slot_id = __ldg(&desc->row_slot[t]);
    const uint8_t* kv_q8_base = reinterpret_cast<const uint8_t*>(__ldg(slot_vram_kv_ptrs + slot_id));
    const uint8_t* host_kv_base = reinterpret_cast<const uint8_t*>(__ldg(slot_host_kv_ptrs + slot_id));
    const int* page_table = reinterpret_cast<const int*>(__ldg(slot_page_table_ptrs + slot_id));
    const int* row_cells = (cell_ids != nullptr) ? (cell_ids + (size_t)t * 2051) : nullptr;

    const int G = H_q / H_kv;
    const int hq0 = hkv * G;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool use_sparse = (cell_ids != nullptr) && (q_pos + 1 > 2051);
    const int n_cells = use_sparse ? n_cells_in : (q_pos + 1);
    const float* Q_t = Q + (size_t)t * (size_t)H_q * 256;

    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        q_reg[g] = (g < G) ? (Q_t[(size_t)(hq0 + g) * 256 + tid] * 0.0625f) : 0.0f;
        o_reg[g] = 0.0f;
    }
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    const int cells_per_split = (n_cells + row_splits - 1) / row_splits;
    const int c0 = sp * cells_per_split;
    const int c1 = min(c0 + cells_per_split, n_cells);
    const size_t row_stride = (size_t)H_kv * 2 * 272;

    for (int ci = c0; ci < c1; ++ci) {
        const int pos = use_sparse ? row_cells[ci] : ci;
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
            const size_t out_idx = (size_t)(hq0 + g) * (size_t)split_cap + (size_t)g_sp;
            part_o[out_idx * 256 + tid] = o_reg[g];
            if (tid == 0) {
                part_ml[out_idx * 2 + 0] = s_m[g];
                part_ml[out_idx * 2 + 1] = s_l[g];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_qsa_split_reduce_gate_q8_profile(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ gate,
    const BatchStepDesc* __restrict__ desc,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8,
    int M, int H_q, int split_cap, int kv_rot
) {
    __shared__ float s_vec[256];
    const int hq = blockIdx.x;
    const int t = blockIdx.y;
    if (hq >= H_q || t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int custom_enabled = __ldg(&desc->row_qsa_splits[0]) > 0;
    const int u_sp = max(1, split_cap / max(1, M));
    const int row_splits = custom_enabled ? __ldg(&desc->row_qsa_splits[t]) : u_sp;
    const int row_off = custom_enabled ? __ldg(&desc->row_qsa_split_off[t]) : (t * u_sp);

    const size_t base_idx = (size_t)hq * (size_t)split_cap + (size_t)row_off;
    float m_tot = -1e30f;
    for (int sp = 0; sp < row_splits; ++sp) {
        m_tot = fmaxf(m_tot, part_ml[(base_idx + sp) * 2 + 0]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < row_splits; ++sp) {
        const size_t idx = base_idx + sp;
        const float ls = part_ml[idx * 2 + 1];
        if (ls > 0.0f) {
            const float sc = expf(part_ml[idx * 2 + 0] - m_tot);
            l_tot += ls * sc;
            o_tot += part_o[idx * 256 + tid] * sc;
        }
    }
    float base_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    if (kv_rot != 0) {
        s_vec[tid] = base_v;
        __syncthreads();
        fwht256_smem(s_vec, tid);
        base_v = s_vec[tid];
    }
    const size_t head_off = ((size_t)t * (size_t)H_q + (size_t)hq) * 256 + tid;
    const float v = (gate != nullptr) ? (base_v * sigmoidf_fast(gate[head_off])) : base_v;
    if (out_f32 != nullptr) out_f32[head_off] = v;
    if (out_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(out_q8)
            + ((size_t)t * (size_t)H_q + (size_t)hq) * 8 + warp;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void __launch_bounds__(256, 4) k_logits_topk64_z_s1(
    const float* __restrict__ logits,
    const BatchStepDesc* __restrict__ desc,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int M, int vocab
) {
    const int part = blockIdx.x;
    const int row = blockIdx.y;
    const int n_parts = gridDim.x;
    if (row >= M || part >= n_parts) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

    const float inv_t = (desc != nullptr) ? __ldg(&desc->inv_temps[row]) : 0.0f;
    const int req_k = (desc != nullptr) ? __ldg(&desc->top_k_req) : 64;
    const int top_k = (inv_t <= 0.0f || req_k <= 1) ? 1 : min(64, req_k);

    const int chunk_sz = (vocab + n_parts - 1) / n_parts;
    const int c0 = part * chunk_sz;
    const int c1 = min(vocab, c0 + chunk_sz);
    const float* row_l = logits + (size_t)row * (size_t)vocab;

    __shared__ float s_top_v[64];
    __shared__ int s_top_i[64];
    __shared__ float s_wm[8];
    __shared__ float s_ws[8];
    __shared__ int s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win_thr;

    float m = neg_inf;
    float s = 0.0f;
    int idx = vocab;

    if (top_k == 1) {
        for (int pos = c0 + tid; pos < c1; pos += 256) {
            const float v = __ldg(row_l + pos);
            if (dflash2_better(v, pos, m, idx)) {
                m = v;
                idx = pos;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_down_sync(0xffffffffu, m, off);
            const int oi = __shfl_down_sync(0xffffffffu, idx, off);
            if (dflash2_better(om, oi, m, idx)) {
                m = om;
                idx = oi;
            }
        }
        if (lane == 0) {
            s_wm[warp] = m;
            s_wi[warp] = idx;
        }
        __syncthreads();
        if (warp == 0) {
            m = (lane < 8) ? s_wm[lane] : neg_inf;
            idx = (lane < 8) ? s_wi[lane] : vocab;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float om = __shfl_down_sync(0xffffffffu, m, off);
                const int oi = __shfl_down_sync(0xffffffffu, idx, off);
                if (dflash2_better(om, oi, m, idx)) {
                    m = om;
                    idx = oi;
                }
            }
            if (lane == 0) {
                const size_t po = (size_t)row * (size_t)n_parts + (size_t)part;
                part_max[po] = m;
                part_sum[po] = 1.0f;
                part_ids[po * 64] = idx;
                part_vals[po * 64] = m;
            }
        }
        return;
    }

    for (int pos = c0 + tid; pos < c1; pos += 256) {
        const float v = __ldg(row_l + pos);
        const float vs = v * inv_t;
        if (s == 0.0f) {
            m = vs;
            s = 1.0f;
        } else if (vs > m) {
            const float d = m - vs;
            s = (d > -40.0f) ? (s * expf(d) + 1.0f) : 1.0f;
            m = vs;
        } else {
            const float d = vs - m;
            if (d > -40.0f) s += expf(d);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        if (os > 0.0f) {
            if (s == 0.0f) {
                m = om;
                s = os;
            } else {
                const float nm = fmaxf(m, om);
                const float dm = m - nm;
                const float dom = om - nm;
                s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                m = nm;
            }
        }
    }
    if (lane == 0) {
        s_wm[warp] = m;
        s_ws[warp] = s;
    }
    if (tid < top_k) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();
    if (warp == 0) {
        m = (lane < 8) ? s_wm[lane] : neg_inf;
        s = (lane < 8) ? s_ws[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            if (os > 0.0f) {
                if (s == 0.0f) {
                    m = om;
                    s = os;
                } else {
                    const float nm = fmaxf(m, om);
                    const float dm = m - nm;
                    const float dom = om - nm;
                    s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                    m = nm;
                }
            }
        }
        if (lane == 0) {
            const size_t po = (size_t)row * (size_t)n_parts + (size_t)part;
            part_max[po] = m;
            part_sum[po] = s;
        }
    }
    __syncthreads();

    for (int base = c0; base < c1; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < c1) {
            my_v = __ldg(row_l + pos);
            my_tok = pos;
            active = dflash2_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1]);
        }
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int ct = active ? my_tok : 0x7fffffff;
            int cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || dflash2_better(ov, ot, cv, ct))) {
                    cv = ov; ct = ot; cthr = othr;
                }
            }
            if (lane == 0) {
                s_wm[warp] = cv;
                s_wi[warp] = ct;
                s_wt[warp] = cthr;
            }
            __syncthreads();
            if (tid == 0) {
                float bv = neg_inf;
                int bt = 0x7fffffff;
                int bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || dflash2_better(s_wm[w], s_wi[w], bv, bt))) {
                        bv = s_wm[w]; bt = s_wi[w]; bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dflash2_better(bv, bt, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                    int ins = top_k - 1;
                    while (ins > 0 && dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
                        s_top_v[ins] = s_top_v[ins - 1];
                        s_top_i[ins] = s_top_i[ins - 1];
                        --ins;
                    }
                    s_top_v[ins] = bv;
                    s_top_i[ins] = bt;
                }
                s_win_thr = bthr;
            }
            __syncthreads();
            if (tid == s_win_thr) {
                active = false;
            } else if (active && !dflash2_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                active = false;
            }
        }
    }

    if (tid < top_k) {
        const size_t po = ((size_t)row * (size_t)n_parts + (size_t)part) * 64 + (size_t)tid;
        part_ids[po] = s_top_i[tid];
        part_vals[po] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 4) k_logits_topk64_z_s2(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const int* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    const BatchStepDesc* __restrict__ desc,
    CompactLogitsWire* out_mapped,
    int M, int n_parts
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

    const float inv_t = (desc != nullptr) ? __ldg(&desc->inv_temps[row]) : 0.0f;
    const int req_k = (desc != nullptr) ? __ldg(&desc->top_k_req) : 64;
    const int top_k = (inv_t <= 0.0f || req_k <= 1) ? 1 : min(64, req_k);

    __shared__ float s_top_v[64];
    __shared__ int s_top_i[64];
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win_thr;
    __shared__ double s_z_all;

    if (tid == 0) {
        if (top_k == 1) {
            s_z_all = 1.0;
        } else {
            const size_t p0 = (size_t)row * (size_t)n_parts;
            double gm = -1e300;
            for (int p = 0; p < n_parts; ++p) {
                const double pm = (double)part_max[p0 + p];
                if (part_sum[p0 + p] > 0.0f && pm > gm) gm = pm;
            }
            double gs = 0.0;
            for (int p = 0; p < n_parts; ++p) {
                const double ps = (double)part_sum[p0 + p];
                if (ps > 0.0) {
                    const double d = (double)part_max[p0 + p] - gm;
                    if (d > -80.0) gs += ps * exp(d);
                }
            }
            s_z_all = gs;
        }
    }
    if (tid < top_k) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();

    const int total = n_parts * top_k;
    const size_t row_base = (size_t)row * (size_t)n_parts * 64;

    for (int base = 0; base < total; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < total) {
            const int p = pos / top_k;
            const int k = pos - p * top_k;
            const size_t src_off = row_base + (size_t)p * 64 + (size_t)k;
            my_tok = __ldg(part_ids + src_off);
            if (my_tok != 0x7fffffff) {
                my_v = __ldg(part_vals + src_off);
                active = dflash2_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1]);
            }
        }
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int ct = active ? my_tok : 0x7fffffff;
            int cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || dflash2_better(ov, ot, cv, ct))) {
                    cv = ov; ct = ot; cthr = othr;
                }
            }
            if (lane == 0) {
                s_wv[warp] = cv;
                s_wi[warp] = ct;
                s_wt[warp] = cthr;
            }
            __syncthreads();
            if (tid == 0) {
                float bv = neg_inf;
                int bt = 0x7fffffff;
                int bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || dflash2_better(s_wv[w], s_wi[w], bv, bt))) {
                        bv = s_wv[w]; bt = s_wi[w]; bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dflash2_better(bv, bt, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                    int ins = top_k - 1;
                    while (ins > 0 && dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
                        s_top_v[ins] = s_top_v[ins - 1];
                        s_top_i[ins] = s_top_i[ins - 1];
                        --ins;
                    }
                    s_top_v[ins] = bv;
                    s_top_i[ins] = bt;
                }
                s_win_thr = bthr;
            }
            __syncthreads();
            if (tid == s_win_thr) {
                active = false;
            } else if (active && !dflash2_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                active = false;
            }
        }
    }

    if (tid < top_k) {
        out_mapped[row].ids[tid] = s_top_i[tid];
        out_mapped[row].vals[tid] = s_top_v[tid];
    }
    if (tid == 0) {
        out_mapped[row].max_logit = s_top_v[0];
        out_mapped[row].count = top_k;
        out_mapped[row].sum_exp_all = s_z_all;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(256, 2) k_dflash2_select_path_shortlist(
    const Dflash2StepParams* __restrict__ params,
    const uint8_t* __restrict__ short_pred_cb,
    const uint8_t* __restrict__ short_succ_cb,
    const uint8_t* __restrict__ host_pred_cb,
    const uint8_t* __restrict__ host_succ_cb,
    const int* __restrict__ tok_to_short,
    const float* __restrict__ sel_hp,
    const int* __restrict__ top_ids,
    const float* __restrict__ top_vals,
    int* __restrict__ out_path,
    int* __restrict__ out_top1,
    float* __restrict__ out_probs,
    int draft_rows, int rank, int k_sel, int cb_dtype
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_qsel[512];
    __shared__ float s_scores[32];
    __shared__ int s_pred;
    if (tid == 0) s_pred = __ldg(&params->anchor_tok);
    __syncthreads();

    for (int i = 0; i < draft_rows; ++i) {
        const int pred = s_pred;
        const int sp = (tok_to_short != nullptr && pred >= 0) ? __ldg(tok_to_short + pred) : -1;
        const uint8_t* p_cb = (sp >= 0 && short_pred_cb != nullptr) ? short_pred_cb : host_pred_cb;
        const int p_row = (sp >= 0 && short_pred_cb != nullptr) ? sp : pred;
        const float* hp_i = sel_hp + (size_t)i * (size_t)rank;
        for (int c = tid; c < rank; c += 256) {
            s_qsel[c] = dflash2_read_cb_elem(p_cb, p_row, c, rank, cb_dtype) * __ldg(hp_i + c);
        }
        __syncthreads();

        for (int j = warp; j < k_sel; j += 8) {
            const int sr = __ldg(top_ids + (size_t)i * (size_t)k_sel + j);
            const int ss = (tok_to_short != nullptr && sr >= 0) ? __ldg(tok_to_short + sr) : -1;
            const uint8_t* s_cb = (ss >= 0 && short_succ_cb != nullptr) ? short_succ_cb : host_succ_cb;
            const int s_row = (ss >= 0 && short_succ_cb != nullptr) ? ss : sr;
            float dot = 0.0f;
            for (int c = lane; c < rank; c += 32) {
                dot = fmaf(dflash2_read_cb_elem(s_cb, s_row, c, rank, cb_dtype), s_qsel[c], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                s_scores[j] = __ldg(top_vals + (size_t)i * (size_t)k_sel + j) + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_j = 0;
            float best_s = __int_as_float(0xff800000u);
            for (int j = 0; j < k_sel; ++j) {
                const float sc = s_scores[j];
                if (sc > best_s) {
                    best_s = sc;
                    best_j = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < k_sel; ++j) {
                z += expf(s_scores[j] - best_s);
            }
            const int chosen = top_ids[(size_t)i * (size_t)k_sel + best_j];
            out_path[i] = chosen;
            out_top1[i] = top_ids[(size_t)i * (size_t)k_sel];
            out_probs[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            s_pred = chosen;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_add_from_mapped_and_fetch_mt(
    float* dst,
    const volatile float* src_cpu,
    const volatile float* src_fetch,
    const volatile uint32_t* flag,
    const volatile MoeGroupDesc* groups,
    int sentinel_idx, int total_f32
) {
    if (groups[sentinel_idx].mid_base == 0) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = total_f32 >> 2;
    if (i4 >= n4) return;
    const float4 v = ld_volatile_f32x4(src_cpu + (size_t)i4 * 4);
    float4 cur = reinterpret_cast<float4*>(dst)[i4];
    cur.x += v.x;
    cur.y += v.y;
    cur.z += v.z;
    cur.w += v.w;
    if (src_fetch != nullptr && flag != nullptr && flag[3] != 0u) {
        const float4 vf = ld_volatile_f32x4(src_fetch + (size_t)i4 * 4);
        cur.x += vf.x;
        cur.y += vf.y;
        cur.z += vf.z;
        cur.w += vf.w;
    }
    reinterpret_cast<float4*>(dst)[i4] = cur;
}

__global__ void __launch_bounds__(256, 4) k_add_from_mapped_and_fetch_m1(
    float* dst,
    const volatile float* src_cpu,
    const volatile float* src_fetch,
    const volatile uint32_t* flag,
    const volatile MoeTopKDesc* desc,
    int D, int K_top
) {
    if (desc->n_hits >= K_top) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int d4 = D >> 2;
    if (i4 >= d4) return;
    const float4 v = ld_volatile_f32x4(src_cpu + (size_t)i4 * 4);
    float4 cur = reinterpret_cast<float4*>(dst)[i4];
    cur.x += v.x;
    cur.y += v.y;
    cur.z += v.z;
    cur.w += v.w;
    if (src_fetch != nullptr && flag != nullptr && flag[3] != 0u) {
        const float4 vf = ld_volatile_f32x4(src_fetch + (size_t)i4 * 4);
        cur.x += vf.x;
        cur.y += vf.y;
        cur.z += vf.z;
        cur.w += vf.w;
    }
    reinterpret_cast<float4*>(dst)[i4] = cur;
}


}
