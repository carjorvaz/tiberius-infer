
__device__ __forceinline__ uint32_t f32_to_ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t i8x2_to_h2_sm75(uint16_t raw2) {
    const uint32_t x = (uint32_t)raw2 ^ 0x8080u;
    const uint32_t y = ((x & 0xffu) | 0x6400u) | (((x & 0xff00u) << 8) | 0x64000000u);
    const uint32_t bias = 0x64806480u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&y), *reinterpret_cast<const __half2*>(&bias));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2_sm75(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma1688_f32_f16_sm75(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

__device__ __forceinline__ void fwht256_smem(float* s, int tid) {
    for (int stride = 1; stride < 256; stride <<= 1) {
        const int half = tid & (stride - 1);
        const int blk = tid & ~(stride - 1);
        const int i0 = (blk << 1) + half;
        if (i0 < 256) {
            const float a = s[i0];
            const float b = s[i0 + stride];
            s[i0] = a + b;
            s[i0 + stride] = a - b;
        }
        __syncthreads();
    }
    s[tid] *= 0.0625f;
    __syncthreads();
}

__device__ __forceinline__ int block_scan_1024(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ uint32_t radix_kth_smem(
    const uint32_t* keys, int count, int k_want, uint32_t* s_hist, int tid
) {
    uint32_t prefix = 0u;
    int rem = k_want;
    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        for (int i = tid; i < count; i += 256) {
            const uint32_t kv = keys[i];
            if ((kv & mask) == prefix) {
                atomicAdd(&s_hist[(kv >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = (int)s_hist[b];
                if (acc + c >= rem) {
                    chosen = b;
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            s_hist[0] = (uint32_t)chosen;
            s_hist[1] = (uint32_t)rem;
        }
        __syncthreads();
        prefix |= (s_hist[0] << shift);
        rem = (int)s_hist[1];
        __syncthreads();
    }
    return prefix;
}

__device__ __forceinline__ uint32_t radix_kth_global(
    const float* scores, int n_blocks, int k_want, uint32_t* s_hist, int tid
) {
    uint32_t prefix = 0u;
    int rem = k_want;
    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        for (int i = tid; i < n_blocks; i += 256) {
            const uint32_t kv = f32_to_ord_u32(__ldg(scores + i));
            if ((kv & mask) == prefix) {
                atomicAdd(&s_hist[(kv >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = (int)s_hist[b];
                if (acc + c >= rem) {
                    chosen = b;
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            s_hist[0] = (uint32_t)chosen;
            s_hist[1] = (uint32_t)rem;
        }
        __syncthreads();
        prefix |= (s_hist[0] << shift);
        rem = (int)s_hist[1];
        __syncthreads();
    }
    return prefix;
}

template<bool EXPAND_4>
__device__ __forceinline__ void topk_emit_slot(int* out, int pos, int b) {
    if (EXPAND_4) {
        out[pos * 4 + 0] = (b >= 0) ? (b * 4 + 0) : -1;
        out[pos * 4 + 1] = (b >= 0) ? (b * 4 + 1) : -1;
        out[pos * 4 + 2] = (b >= 0) ? (b * 4 + 2) : -1;
        out[pos * 4 + 3] = (b >= 0) ? (b * 4 + 3) : -1;
    } else {
        out[pos] = b;
    }
}

template<bool EXPAND_4>
__device__ __forceinline__ void topk_sample_emit_blks(
    const float* scores, int n_blocks, int k_blk, int* out_blks, uint32_t* s_keys, int* s_ids, uint32_t* s_hist, int* s_ctl, int tid
) {
    if (n_blocks <= 0) {
        for (int i = tid; i < k_blk; i += 256) topk_emit_slot<EXPAND_4>(out_blks, i, -1);
        return;
    }
    if (n_blocks <= k_blk) {
        for (int i = tid; i < k_blk; i += 256) {
            topk_emit_slot<EXPAND_4>(out_blks, i, (i < n_blocks && __ldg(scores + i) > -1e29f) ? i : -1);
        }
        return;
    }
    const int stride = (n_blocks <= 4096) ? 1 : (n_blocks <= 32768) ? 16 : (n_blocks <= 131072) ? 64 : ((n_blocks + 2047) >> 11);
    bool use_smem_cands = false;
    int cand_cnt = 0;
    if (stride > 1) {
        const int n_samp = (n_blocks + stride - 1) / stride;
        const int cap_samp = (n_samp <= 2048) ? n_samp : 2048;
        for (int i = tid; i < cap_samp; i += 256) {
            s_keys[i] = f32_to_ord_u32(__ldg(scores + i * stride));
        }
        __syncthreads();
        const int k_samp = min(cap_samp, max((1280 + stride - 1) / stride, (k_blk + stride - 1) / stride + 4));
        const uint32_t lb = radix_kth_smem(s_keys, cap_samp, k_samp, s_hist, tid);
        if (tid == 0) s_ctl[0] = 0;
        __syncthreads();
        for (int i = tid; i < n_blocks; i += 256) {
            const uint32_t kv = f32_to_ord_u32(__ldg(scores + i));
            if (kv >= lb) {
                const int pos = atomicAdd(&s_ctl[0], 1);
                if (pos < 2048) {
                    s_keys[pos] = kv;
                    s_ids[pos] = i;
                }
            }
        }
        __syncthreads();
        cand_cnt = s_ctl[0];
        if (cand_cnt >= k_blk && cand_cnt <= 2048) {
            use_smem_cands = true;
        }
    }

    if (use_smem_cands) {
        const uint32_t thresh = radix_kth_smem(s_keys, cand_cnt, k_blk, s_hist, tid);
        if (tid == 0) {
            s_ctl[0] = 0;
            s_ctl[1] = 0;
        }
        __syncthreads();
        for (int i = tid; i < cand_cnt; i += 256) {
            if (s_keys[i] > thresh) {
                const int pos = atomicAdd(&s_ctl[0], 1);
                if (pos < k_blk) topk_emit_slot<EXPAND_4>(out_blks, pos, s_ids[i]);
            }
        }
        __syncthreads();
        const int gt_cnt = min(s_ctl[0], k_blk);
        const int eq_need = k_blk - gt_cnt;
        if (eq_need > 0) {
            uint32_t my_eq[8];
            int my_cnt = 0;
            for (int i = tid; i < cand_cnt; i += 256) {
                if (s_keys[i] == thresh && my_cnt < 8) {
                    my_eq[my_cnt++] = (uint32_t)s_ids[i];
                }
            }
            __syncthreads();
            if (my_cnt > 0) {
                const int base_pos = atomicAdd(&s_ctl[1], my_cnt);
                for (int j = 0; j < my_cnt; ++j) {
                    const int pos = base_pos + j;
                    if (pos < 2048) s_keys[pos] = my_eq[j];
                }
            }
            __syncthreads();
            const int eq_cnt = min(s_ctl[1], 2048);
            if (eq_cnt > 0) {
                const uint32_t min_id_inv = radix_kth_smem(s_keys, eq_cnt, eq_cnt - min(eq_cnt, eq_need) + 1, s_hist, tid);
                if (tid == 0) s_ctl[0] = gt_cnt;
                __syncthreads();
                for (int i = tid; i < eq_cnt; i += 256) {
                    const uint32_t bid = s_keys[i];
                    if (bid <= min_id_inv) {
                        const int pos = atomicAdd(&s_ctl[0], 1);
                        if (pos < k_blk) topk_emit_slot<EXPAND_4>(out_blks, pos, (int)bid);
                    }
                }
                __syncthreads();
            }
        }
        const int filled = s_ctl[0];
        for (int i = filled + tid; i < k_blk; i += 256) topk_emit_slot<EXPAND_4>(out_blks, i, -1);
        return;
    }

    const uint32_t thresh = radix_kth_global(scores, n_blocks, k_blk, s_hist, tid);
    if (tid == 0) s_ctl[0] = 0;
    __syncthreads();
    for (int i = tid; i < n_blocks; i += 256) {
        const uint32_t kv = f32_to_ord_u32(__ldg(scores + i));
        if (kv > thresh) {
            const int pos = atomicAdd(&s_ctl[0], 1);
            if (pos < k_blk) topk_emit_slot<EXPAND_4>(out_blks, pos, i);
        }
    }
    __syncthreads();
    const int cur = s_ctl[0];
    if (cur < k_blk) {
        for (int i = tid; i < n_blocks; i += 256) {
            if (f32_to_ord_u32(__ldg(scores + i)) == thresh) {
                const int pos = atomicAdd(&s_ctl[0], 1);
                if (pos < k_blk) topk_emit_slot<EXPAND_4>(out_blks, pos, i);
            }
        }
        __syncthreads();
        const int filled = s_ctl[0];
        for (int i = filled + tid; i < k_blk; i += 256) topk_emit_slot<EXPAND_4>(out_blks, i, -1);
    }
    __syncthreads();
}

template<int MT>
__device__ __forceinline__ void hc_up_mix_q8_0_soa_mt_impl(
    const uint8_t* __restrict__ W_q8_soa,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int D, int hc, int hc_lr,
    int (*s_lo_q)[8],
    float* s_lo_d,
    float (*s_gate)[4][32]
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = hc_lr >> 5;
    const int total_b = MT * nb;

    for (int tb = warp; tb < total_b; tb += 8) {
        const int tm = tb / nb;
        const int b = tb - tm * nb;
        const float xv = lo_f32[(size_t)tm * hc_lr + b * 32 + lane];
        const float amax = warp_reduce_max(fabsf(xv));
        const float dx = amax / 127.0f;
        const float idx = (dx > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(xv * idx)));
        const uint32_t qb = (uint32_t)(q & 0xff);
        const uint32_t q1 = __shfl_down_sync(0xffffffffu, qb, 1);
        const uint32_t q2 = __shfl_down_sync(0xffffffffu, qb, 2);
        const uint32_t q3 = __shfl_down_sync(0xffffffffu, qb, 3);
        if ((lane & 3) == 0) {
            s_lo_q[tb][lane >> 2] = (int)(qb | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        if (lane == 0) s_lo_d[tb] = dx;
    }
    __syncthreads();

    const size_t total_blks = (size_t)hc * (size_t)D * (size_t)nb;
    const int* qs_all = reinterpret_cast<const int*>(W_q8_soa);
    const __half* d_all = reinterpret_cast<const __half*>(W_q8_soa + total_blks * 32);
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int n_rows_blk = hc * 32;
    for (int r0 = warp * 4; r0 < n_rows_blk; r0 += 32) {
        const int r = r0 + g;
        const int c = r >> 5;
        const int j_loc = r & 31;
        const int row = c * D + blk * 32 + j_loc;
        const size_t bi0 = (size_t)row * nb;
        float acc[MT];
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) acc[tm] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const size_t bi = bi0 + (size_t)b;
            const int wq = __ldg(qs_all + bi * 8 + ib);
            const float dw = __half2float(__ldg(d_all + bi));
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) {
                const int tb = tm * nb + b;
                acc[tm] = fmaf(dw * s_lo_d[tb], (float)__dp4a(wq, s_lo_q[tb][ib], 0), acc[tm]);
            }
        }
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const float v = warp_reduce_sum8(acc[tm]);
            if (ib == 0) s_gate[tm][c][j_loc] = v;
        }
    }
    __syncthreads();

    if (warp < MT) {
        const int tm = warp;
        const int j = blk * 32 + lane;
        const float inv_hc = 1.0f / (float)hc;
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            sum = fmaf(xn_f32[((size_t)tm * hc + c) * D + j], sigmoidf_fast(s_gate[tm][c][lane]), sum);
        }
        const float v = sum * inv_hc;
        if (mixed_f32 != nullptr) mixed_f32[(size_t)tm * D + j] = v;
        if (mixed_q8 != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mixed_q8) + (size_t)tm * (D >> 5) + blk;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(d, d * sum_q);
        }
    }
}

__device__ __forceinline__ void mma8816_s32_s8_sm75(int& d0, int& d1, uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0)
    );
}

__device__ __forceinline__ uint32_t pack_q2_0_byte_s8(uint8_t u) {
    const uint32_t b0 = (uint32_t)((int)(u & 3u) - 1) & 0xffu;
    const uint32_t b1 = (uint32_t)((int)((u >> 2) & 3u) - 1) & 0xffu;
    const uint32_t b2 = (uint32_t)((int)((u >> 4) & 3u) - 1) & 0xffu;
    const uint32_t b3 = (uint32_t)((int)((u >> 6) & 3u) - 1) & 0xffu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

union TcPrefillGuSmem {
    struct {
        int8_t x[32][36];
        int8_t w[32][36];
        float xd[32];
        float wd0[32];
        float wd1[32];
    } mm;
    float mid[32][32];
};

struct TcPrefillDnSmem {
    int8_t x[32][36];
    int8_t w[32][36];
    float xd[32];
    float wd0[32];
    float wd1[32];
};

struct TcLoaderIq3S {
    const uint32_t* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1760 + (size_t)b * 1760;
            const uint32_t* ql_p = reinterpret_cast<const uint32_t*>(bp + ((l >> 1) ? 512 : 0)) + lane_s * 4 + (l & 1) * 2;
            const uint32_t q0 = (__ldg(ql_p + 0) >> sh) & 0xffu;
            const uint32_t q1 = (__ldg(ql_p + 1) >> sh) & 0xffu;
            const uint32_t sg = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane_s * 4 + l) >> sh) & 0xffu;
            const uint32_t qh_r = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane_s) >> sh) & 0xffu;
            const uint32_t i0 = q0 | (((qh_r >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = q1 | (((qh_r >> (2 * l + 1)) & 1u) << 8);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[i0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[i1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint32_t sc_b = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1)) >> sh) & 0xffu;
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1728) + g * 4 + rg);
                const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
                s_wd0[r] = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 440;
            const uint32_t q0 = __ldg(r4 + rr * 64 + ib * 8 + l * 2);
            const uint32_t q1 = __ldg(r4 + rr * 64 + ib * 8 + l * 2 + 1);
            const uint32_t qh = __ldg(r4 + 384 + rr * 8 + ib);
            const uint32_t sg = __ldg(r4 + 256 + rr * 32 + ib * 4 + l);
            const uint32_t i0 = q0 | (((qh >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = q1 | (((qh >> (2 * l + 1)) & 1u) << 8);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[i0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[i1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 432 + rr * 2)));
                const uint8_t sc_b = __ldg(r4 + 416 + rr * 4 + (ib >> 1));
                const uint32_t sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
                s_wd0[r] = dw * (float)(2u * sc + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 110 + (size_t)b * 110;
            const uint32_t q0 = __ldg(blk + 2 + ib * 8 + l * 2);
            const uint32_t q1 = __ldg(blk + 2 + ib * 8 + l * 2 + 1);
            const uint32_t qh = __ldg(blk + 66 + ib);
            const uint32_t sg = __ldg(blk + 74 + ib * 4 + l);
            const uint32_t i0 = q0 | (((qh >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = q1 | (((qh >> (2 * l + 1)) & 1u) << 8);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[i0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[i1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                const uint8_t sc_b = __ldg(blk + 106 + (ib >> 1));
                const uint32_t sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
                s_wd0[r] = dw * (float)(2u * sc + 1u);
            }
        }
    }
};

struct TcLoaderIq3Xxs {
    const uint32_t* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1568 + (size_t)b * 1568;
            const uint32_t* ql_p = reinterpret_cast<const uint32_t*>(bp + ((l >> 1) ? 512 : 0)) + lane_s * 4 + (l & 1) * 2;
            const uint32_t g0 = (__ldg(ql_p + 0) >> sh) & 0xffu;
            const uint32_t g1 = (__ldg(ql_p + 1) >> sh) & 0xffu;
            const uint32_t aux = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane_s * 4 + rg);
            const uint32_t sg = parity_sign8((aux >> (7 * l)) & 127u);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[g0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[g1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1536) + g * 4 + rg);
                const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
                s_wd0[r] = 0.25f * dw * (float)(2u * (aux >> 28) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 408;
            const uint32_t g0 = __ldg(r4 + rr * 64 + ib * 8 + l * 2);
            const uint32_t g1 = __ldg(r4 + rr * 64 + ib * 8 + l * 2 + 1);
            const uint32_t sg = __ldg(r4 + 256 + rr * 32 + ib * 4 + l);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[g0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[g1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 400 + rr * 2)));
                const uint8_t sc_b = __ldg(r4 + 384 + rr * 4 + (ib >> 1));
                const uint32_t sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
                s_wd0[r] = 0.25f * dw * (float)(2u * sc + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 98 + (size_t)b * 98;
            const uint32_t g0 = __ldg(blk + 2 + ib * 8 + l * 2);
            const uint32_t g1 = __ldg(blk + 2 + ib * 8 + l * 2 + 1);
            const uint32_t aux = load_u32_ldg_aligned2(blk + 66 + ib * 4);
            const uint32_t sg = parity_sign8((aux >> (7 * l)) & 127u);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[g0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[g1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                s_wd0[r] = 0.25f * dw * (float)(2u * (aux >> 28) + 1u);
            }
        }
    }
};

struct TcLoaderIq2S {
    const uint2* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) {
                s_wd0[r] = 0.0f;
                s_wd1[r] = 0.0f;
            }
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1312 + (size_t)b * 1312;
            const uint32_t ql = (__ldg(reinterpret_cast<const uint32_t*>(bp) + lane_s * 4 + l) >> sh) & 0xffu;
            const uint32_t sg = (__ldg(reinterpret_cast<const uint32_t*>(bp + 512) + lane_s * 4 + l) >> sh) & 0xffu;
            const uint32_t qh_r = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane_s) >> sh) & 0xffu;
            const uint32_t idx = ql | (((qh_r >> (2 * l)) & 3u) << 8);
            const uint2 gv = s_grid[idx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1280) + g * 4 + rg);
                const float dw = 0.125f * __half2float(*reinterpret_cast<const __half*>(&dh));
                const uint32_t sc_b = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane_s) >> sh) & 0xffu;
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 328;
            const uint32_t ql = __ldg(r4 + rr * 32 + ib * 4 + l);
            const uint32_t sg = __ldg(r4 + 128 + rr * 32 + ib * 4 + l);
            const uint32_t qh = __ldg(r4 + 256 + rr * 8 + ib);
            const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
            const uint2 gv = s_grid[idx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = 0.125f * __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 320 + rr * 2)));
                const uint8_t sc_b = __ldg(r4 + 288 + rr * 8 + ib);
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 82 + (size_t)b * 82;
            const uint32_t ql = __ldg(blk + 2 + ib * 4 + l);
            const uint32_t sg = __ldg(blk + 34 + ib * 4 + l);
            const uint32_t qh = __ldg(blk + 66 + ib);
            const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
            const uint2 gv = s_grid[idx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = 0.125f * __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                const uint8_t sc_b = __ldg(blk + 74 + ib);
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        }
    }
};

struct TcLoaderIq2Xs {
    const uint2* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) {
                s_wd0[r] = 0.0f;
                s_wd1[r] = 0.0f;
            }
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1184 + (size_t)b * 1184;
            const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(bp + ((l >> 1) ? 512 : 0)) + lane_s * 8 + (l & 1) * 4 + rg);
            const uint2 gv = s_grid[qs & 511u];
            const uint32_t sg = parity_sign8(qs >> 9);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint32_t sc_b = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane_s) >> sh) & 0xffu;
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1152) + g * 4 + rg);
                const float dw = 0.125f * __half2float(*reinterpret_cast<const __half*>(&dh));
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 296;
            const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(r4 + rr * 64 + (ib * 4 + l) * 2));
            const uint2 gv = s_grid[qs & 511u];
            const uint32_t sg = parity_sign8(qs >> 9);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = 0.125f * __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 288 + rr * 2)));
                const uint8_t sc_b = __ldg(r4 + 256 + rr * 8 + ib);
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 74 + (size_t)b * 74;
            const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + (ib * 4 + l) * 2));
            const uint2 gv = s_grid[qs & 511u];
            const uint32_t sg = parity_sign8(qs >> 9);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = 0.125f * __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                const uint8_t sc_b = __ldg(blk + 66 + ib);
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        }
    }
};

struct TcLoaderIq2Xxs {
    const uint2* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1056 + (size_t)b * 1056;
            const uint32_t gidx = (__ldg(reinterpret_cast<const uint32_t*>(bp) + lane_s * 4 + l) >> sh) & 0xffu;
            const uint32_t aux1 = __ldg(reinterpret_cast<const uint32_t*>(bp + 512) + lane_s * 4 + rg);
            const uint32_t sg = parity_sign8((aux1 >> (7 * l)) & 127u);
            const uint2 gv = s_grid[gidx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1024) + g * 4 + rg);
                const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
                s_wd0[r] = 0.125f * dw * (float)(2u * (aux1 >> 28) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 264;
            const uint32_t gidx = __ldg(r4 + rr * 64 + ib * 8 + l);
            const uint32_t aux1 = __ldg(reinterpret_cast<const uint32_t*>(r4 + rr * 64 + ib * 8 + 4));
            const uint32_t sg = parity_sign8((aux1 >> (7 * l)) & 127u);
            const uint2 gv = s_grid[gidx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 256 + rr * 2)));
                s_wd0[r] = 0.125f * dw * (float)(2u * (aux1 >> 28) + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 66 + (size_t)b * 66;
            const uint32_t gidx = __ldg(blk + 2 + ib * 8 + l);
            const uint32_t aux1 = load_u32_ldg_aligned2(blk + 2 + ib * 8 + 4);
            const uint32_t sg = parity_sign8((aux1 >> (7 * l)) & 127u);
            const uint2 gv = s_grid[gidx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                s_wd0[r] = 0.125f * dw * (float)(2u * (aux1 >> 28) + 1u);
            }
        }
    }
};

struct TcLoaderIq4Xs {
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l] = 0u;
            sw[4 + l] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 2176 + (size_t)b * 2176;
            const uint4 qc = __ldg(reinterpret_cast<const uint4*>(bp + l * 512) + lane_s);
            const uint8_t q0 = (qc.x >> sh) & 0xffu;
            const uint8_t q1 = (qc.y >> sh) & 0xffu;
            const uint8_t q2 = (qc.z >> sh) & 0xffu;
            const uint8_t q3 = (qc.w >> sh) & 0xffu;
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
                const uint16_t sch_r = __ldg(reinterpret_cast<const uint16_t*>(bp + 2112) + g * 4 + rg);
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 2144) + g * 4 + rg);
                const uint32_t sl_b = (sl4 >> sh) & 0xffu;
                const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sch_r >> (2 * ib)) & 3u) << 4)) - 32;
                s_wd0[r] = __half2float(*reinterpret_cast<const __half*>(&dh)) * (float)ls;
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 552;
            const uint8_t* qp = r4 + rr * 128 + ib * 16 + l * 4;
            const uint8_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 544 + rr * 2)));
                const int ls = (int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + rr * 8 + ib));
                s_wd0[r] = dw * (float)ls;
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 136 + (size_t)b * 136;
            const uint8_t* qp = blk + 8 + ib * 16 + l * 4;
            const uint8_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                const uint16_t sh16 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
                const uint8_t sl_b = __ldg(blk + 4 + (ib >> 1));
                const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sh16 >> (2 * ib)) & 3u) << 4)) - 32;
                s_wd0[r] = dw * (float)ls;
            }
        }
    }
};

struct TcLoaderIq4Nl {
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l] = 0u;
            sw[4 + l] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int nb = K >> 5;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 288 + (size_t)bk * 288;
            const uint4 qb = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + l);
            const uint8_t q0 = (qb.x >> sh) & 0xffu;
            const uint8_t q1 = (qb.y >> sh) & 0xffu;
            const uint8_t q2 = (qb.z >> sh) & 0xffu;
            const uint8_t q3 = (qb.w >> sh) & 0xffu;
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 256) + g * 4 + rg);
                s_wd0[r] = __half2float(*reinterpret_cast<const __half*>(&dh));
            }
        } else if (LAYOUT == 2) {
            const int nb_pair = K >> 6;
            const int bp_idx = bk >> 1;
            const int half = bk & 1;
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb_pair + (size_t)bp_idx) * 144;
            const uint8_t* qp = r4 + half * 64 + rr * 16 + l * 4;
            const uint8_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                s_wd0[r] = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 128 + half * 8 + rr * 2)));
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 18 + (size_t)bk * 18;
            const uint8_t q0 = __ldg(blk + 2 + l * 4 + 0);
            const uint8_t q1 = __ldg(blk + 2 + l * 4 + 1);
            const uint8_t q2 = __ldg(blk + 2 + l * 4 + 2);
            const uint8_t q3 = __ldg(blk + 2 + l * 4 + 3);
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                s_wd0[r] = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
            }
        }
    }
};

struct TcLoaderQ2_0 {
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int nb64 = K >> 6;
        const int b64 = bk >> 1;
        const int half = bk & 1;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb64 * 288 + (size_t)b64 * 288;
            const int ib_q = half * 2 + (l >> 1);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp) + (g * 4 + ib_q) * 4 + (l & 1) * 2;
            const uint8_t u0 = (__ldg(qp + 0) >> sh) & 0xffu;
            const uint8_t u1 = (__ldg(qp + 1) >> sh) & 0xffu;
            sw[l * 2 + 0] = pack_q2_0_byte_s8(u0);
            sw[l * 2 + 1] = pack_q2_0_byte_s8(u1);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 256) + g * 4 + rg);
                s_wd0[r] = __half2float(*reinterpret_cast<const __half*>(&dh));
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb64 + (size_t)b64) * 72;
            const uint8_t u0 = __ldg(r4 + rr * 16 + half * 8 + l * 2 + 0);
            const uint8_t u1 = __ldg(r4 + rr * 16 + half * 8 + l * 2 + 1);
            sw[l * 2 + 0] = pack_q2_0_byte_s8(u0);
            sw[l * 2 + 1] = pack_q2_0_byte_s8(u1);
            if (l == 0) {
                s_wd0[r] = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 64 + rr * 2)));
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb64 * 18 + (size_t)b64 * 18;
            const uint8_t u0 = __ldg(blk + 2 + half * 8 + l * 2 + 0);
            const uint8_t u1 = __ldg(blk + 2 + half * 8 + l * 2 + 1);
            sw[l * 2 + 0] = pack_q2_0_byte_s8(u0);
            sw[l * 2 + 1] = pack_q2_0_byte_s8(u1);
            if (l == 0) {
                s_wd0[r] = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
            }
        }
    }
};

template<bool SPLIT16>
__device__ __forceinline__ void tc_i8_mma_tile32_accum(
    const int8_t (*s_x)[36], const float* s_xd,
    const int8_t (*s_w)[36], const float* s_wd0, const float* s_wd1,
    int wm, int wn, int gid, int tig,
    float& a00, float& a01, float& a02, float& a03,
    float& a10, float& a11, float& a12, float& a13
) {
    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int c0_base = wn * 16;
    const int c1_base = c0_base + 8;
    const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[r0][4 * tig]);
    const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[r0][16 + 4 * tig]);
    const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[r1][4 * tig]);
    const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[r1][16 + 4 * tig]);
    const uint32_t w00 = *reinterpret_cast<const uint32_t*>(&s_w[c0_base + gid][4 * tig]);
    const uint32_t w01 = *reinterpret_cast<const uint32_t*>(&s_w[c0_base + gid][16 + 4 * tig]);
    const uint32_t w10 = *reinterpret_cast<const uint32_t*>(&s_w[c1_base + gid][4 * tig]);
    const uint32_t w11 = *reinterpret_cast<const uint32_t*>(&s_w[c1_base + gid][16 + 4 * tig]);
    const float xd0 = s_xd[r0];
    const float xd1 = s_xd[r1];
    if (!SPLIT16) {
        int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
        mma8816_s32_s8_sm75(p00, p01, x00, w00);
        mma8816_s32_s8_sm75(p00, p01, x01, w01);
        mma8816_s32_s8_sm75(p10, p11, x10, w00);
        mma8816_s32_s8_sm75(p10, p11, x11, w01);
        const float wd0 = s_wd0[c0_base + 2 * tig];
        const float wd1 = s_wd0[c0_base + 2 * tig + 1];
        a00 = fmaf((float)p00, xd0 * wd0, a00);
        a01 = fmaf((float)p01, xd0 * wd1, a01);
        a10 = fmaf((float)p10, xd1 * wd0, a10);
        a11 = fmaf((float)p11, xd1 * wd1, a11);

        int q00 = 0, q01 = 0, q10 = 0, q11 = 0;
        mma8816_s32_s8_sm75(q00, q01, x00, w10);
        mma8816_s32_s8_sm75(q00, q01, x01, w11);
        mma8816_s32_s8_sm75(q10, q11, x10, w10);
        mma8816_s32_s8_sm75(q10, q11, x11, w11);
        const float wd2 = s_wd0[c1_base + 2 * tig];
        const float wd3 = s_wd0[c1_base + 2 * tig + 1];
        a02 = fmaf((float)q00, xd0 * wd2, a02);
        a03 = fmaf((float)q01, xd0 * wd3, a03);
        a12 = fmaf((float)q10, xd1 * wd2, a12);
        a13 = fmaf((float)q11, xd1 * wd3, a13);
    } else {
        int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
        mma8816_s32_s8_sm75(p00, p01, x00, w00);
        mma8816_s32_s8_sm75(p10, p11, x10, w00);
        float wd0 = s_wd0[c0_base + 2 * tig];
        float wd1 = s_wd0[c0_base + 2 * tig + 1];
        a00 = fmaf((float)p00, xd0 * wd0, a00);
        a01 = fmaf((float)p01, xd0 * wd1, a01);
        a10 = fmaf((float)p10, xd1 * wd0, a10);
        a11 = fmaf((float)p11, xd1 * wd1, a11);

        p00 = 0; p01 = 0; p10 = 0; p11 = 0;
        mma8816_s32_s8_sm75(p00, p01, x01, w01);
        mma8816_s32_s8_sm75(p10, p11, x11, w01);
        wd0 = s_wd1[c0_base + 2 * tig];
        wd1 = s_wd1[c0_base + 2 * tig + 1];
        a00 = fmaf((float)p00, xd0 * wd0, a00);
        a01 = fmaf((float)p01, xd0 * wd1, a01);
        a10 = fmaf((float)p10, xd1 * wd0, a10);
        a11 = fmaf((float)p11, xd1 * wd1, a11);

        int q00 = 0, q01 = 0, q10 = 0, q11 = 0;
        mma8816_s32_s8_sm75(q00, q01, x00, w10);
        mma8816_s32_s8_sm75(q10, q11, x10, w10);
        float wd2 = s_wd0[c1_base + 2 * tig];
        float wd3 = s_wd0[c1_base + 2 * tig + 1];
        a02 = fmaf((float)q00, xd0 * wd2, a02);
        a03 = fmaf((float)q01, xd0 * wd3, a03);
        a12 = fmaf((float)q10, xd1 * wd2, a12);
        a13 = fmaf((float)q11, xd1 * wd3, a13);

        q00 = 0; q01 = 0; q10 = 0; q11 = 0;
        mma8816_s32_s8_sm75(q00, q01, x01, w11);
        mma8816_s32_s8_sm75(q10, q11, x11, w11);
        wd2 = s_wd1[c1_base + 2 * tig];
        wd3 = s_wd1[c1_base + 2 * tig + 1];
        a02 = fmaf((float)q00, xd0 * wd2, a02);
        a03 = fmaf((float)q01, xd0 * wd3, a03);
        a12 = fmaf((float)q10, xd1 * wd2, a12);
        a13 = fmaf((float)q11, xd1 * wd3, a13);
    }
}

template<typename Loader, bool SPLIT16, int LAYOUT>
__device__ __forceinline__ void moe_prefill_tc_i8_gu_q8_impl(
    const Loader& loader,
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8,
    int m_e, int ff_exp, int K,
    TcPrefillGuSmem& s
) {
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 32;
    if (n0 >= ff_exp || m0 >= m_e) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wr = tid >> 2;
    const int wl = tid & 3;
    const int xr_base = tid >> 3;
    const int xc = tid & 7;
    const int nb32 = K >> 5;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
    float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
    float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

    for (int bk = 0; bk < nb32; ++bk) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 16 + xr_base;
            const int gm = m0 + r;
            if (gm < m_e) {
                const block_q8_1_qw* xb = x_base + (size_t)gm * nb32 + bk;
                reinterpret_cast<uint32_t*>(s.mm.x[r])[xc] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + xc);
                if (xc == 0) s.mm.xd[r] = __ldg(&xb->ds.x);
            } else {
                reinterpret_cast<uint32_t*>(s.mm.x[r])[xc] = 0u;
                if (xc == 0) s.mm.xd[r] = 0.0f;
            }
        }
        loader.template load<LAYOUT>(W_gate, n0, ff_exp, K, bk, wr, wl, s.mm.w, s.mm.wd0, s.mm.wd1);
        __syncthreads();
        tc_i8_mma_tile32_accum<SPLIT16>(s.mm.x, s.mm.xd, s.mm.w, s.mm.wd0, s.mm.wd1, wm, wn, gid, tig, g00, g01, g02, g03, g10, g11, g12, g13);
        __syncthreads();
        loader.template load<LAYOUT>(W_up, n0, ff_exp, K, bk, wr, wl, s.mm.w, s.mm.wd0, s.mm.wd1);
        __syncthreads();
        tc_i8_mma_tile32_accum<SPLIT16>(s.mm.x, s.mm.xd, s.mm.w, s.mm.wd0, s.mm.wd1, wm, wn, gid, tig, u00, u01, u02, u03, u10, u11, u12, u13);
        __syncthreads();
    }

    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int c0 = wn * 16 + 2 * tig;
    const int c2 = c0 + 8;
    s.mid[r0][c0] = siluf_fast(g00) * u00;
    s.mid[r0][c0 + 1] = siluf_fast(g01) * u01;
    s.mid[r0][c2] = siluf_fast(g02) * u02;
    s.mid[r0][c2 + 1] = siluf_fast(g03) * u03;
    s.mid[r1][c0] = siluf_fast(g10) * u10;
    s.mid[r1][c0 + 1] = siluf_fast(g11) * u11;
    s.mid[r1][c2] = siluf_fast(g12) * u12;
    s.mid[r1][c2 + 1] = siluf_fast(g13) * u13;
    __syncthreads();

    const int m_rem = min(32, m_e - m0);
    const int nb_ff = ff_exp >> 5;
    block_q8_1_qw* out_base = reinterpret_cast<block_q8_1_qw*>(mid_q8);
    for (int r = warp; r < m_rem; r += 4) {
        const float v = s.mid[r][lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * id)));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = out_base + (size_t)(m0 + r) * nb_ff + blockIdx.x;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
    }
}

template<typename Loader, bool SPLIT16, int LAYOUT>
__device__ __forceinline__ void moe_prefill_tc_i8_dn_scatter_impl(
    const Loader& loader,
    const uint8_t* __restrict__ W_dn,
    const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids,
    const float* __restrict__ tok_wts,
    float* __restrict__ out_f32,
    int m_e, int N, int K,
    TcPrefillDnSmem& s
) {
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 32;
    if (n0 >= N || m0 >= m_e) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wr = tid >> 2;
    const int wl = tid & 3;
    const int xr_base = tid >> 3;
    const int xc = tid & 7;
    const int nb32 = K >> 5;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (int bk = 0; bk < nb32; ++bk) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 16 + xr_base;
            const int gm = m0 + r;
            if (gm < m_e) {
                const block_q8_1_qw* xb = x_base + (size_t)gm * nb32 + bk;
                reinterpret_cast<uint32_t*>(s.x[r])[xc] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + xc);
                if (xc == 0) s.xd[r] = __ldg(&xb->ds.x);
            } else {
                reinterpret_cast<uint32_t*>(s.x[r])[xc] = 0u;
                if (xc == 0) s.xd[r] = 0.0f;
            }
        }
        loader.template load<LAYOUT>(W_dn, n0, N, K, bk, wr, wl, s.w, s.wd0, s.wd1);
        __syncthreads();
        tc_i8_mma_tile32_accum<SPLIT16>(s.x, s.xd, s.w, s.wd0, s.wd1, wm, wn, gid, tig, a00, a01, a02, a03, a10, a11, a12, a13);
        __syncthreads();
    }

    const int gm0 = m0 + wm * 16 + gid;
    const int gm1 = gm0 + 8;
    const int gc0 = n0 + wn * 16 + 2 * tig;
    const int gc2 = gc0 + 8;
    if (gm0 < m_e) {
        const int t0 = __ldg(tok_ids + gm0);
        const float w0 = __ldg(tok_wts + gm0);
        float* dst = out_f32 + (size_t)t0 * N;
        if (gc0 < N) atomicAdd(dst + gc0, a00 * w0);
        if (gc0 + 1 < N) atomicAdd(dst + gc0 + 1, a01 * w0);
        if (gc2 < N) atomicAdd(dst + gc2, a02 * w0);
        if (gc2 + 1 < N) atomicAdd(dst + gc2 + 1, a03 * w0);
    }
    if (gm1 < m_e) {
        const int t1 = __ldg(tok_ids + gm1);
        const float w1 = __ldg(tok_wts + gm1);
        float* dst = out_f32 + (size_t)t1 * N;
        if (gc0 < N) atomicAdd(dst + gc0, a10 * w1);
        if (gc0 + 1 < N) atomicAdd(dst + gc0 + 1, a11 * w1);
        if (gc2 < N) atomicAdd(dst + gc2, a12 * w1);
        if (gc2 + 1 < N) atomicAdd(dst + gc2 + 1, a13 * w1);
    }
}

extern "C" {

__global__ void k_copy_i32_from_mapped(
    int* __restrict__ dst,
    const volatile int* src,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_copy_f32_from_mapped(
    float* __restrict__ dst,
    const volatile float* src,
    int n
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (i4 < n4) {
        reinterpret_cast<float4*>(dst)[i4] = ld_volatile_f32x4(src + (size_t)i4 * 4);
    }
    const int rem_i = (n4 << 2) + threadIdx.x;
    if (blockIdx.x == 0 && rem_i < n) {
        dst[rem_i] = src[rem_i];
    }
}

__global__ void __launch_bounds__(256, 4) k_add_inplace_from_mapped(
    float* dst,
    const volatile float* src_cpu,
    int n
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (i4 < n4) {
        const float4 v = ld_volatile_f32x4(src_cpu + (size_t)i4 * 4);
        float4 cur = reinterpret_cast<float4*>(dst)[i4];
        cur.x += v.x;
        cur.y += v.y;
        cur.z += v.z;
        cur.w += v.w;
        reinterpret_cast<float4*>(dst)[i4] = cur;
    }
    const int rem_i = (n4 << 2) + threadIdx.x;
    if (blockIdx.x == 0 && rem_i < n) {
        dst[rem_i] += src_cpu[rem_i];
    }
}

__global__ void __launch_bounds__(256, 4) k_scatter_add_rows_from_mapped(
    const volatile float* src_dn,
    const volatile int* tok_ids,
    const volatile float* wts,
    float* dst_accum,
    int m_e, int D
) {
    const int d4 = D >> 2;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= m_e * d4) return;
    const int row = idx4 / d4;
    const int col4 = idx4 - row * d4;
    const int t = tok_ids[row];
    const float w = (wts != nullptr) ? wts[row] : 1.0f;
    const float4 s = ld_volatile_f32x4(src_dn + (size_t)row * D + (size_t)col4 * 4);
    float4* dst_p = reinterpret_cast<float4*>(dst_accum + (size_t)t * D + (size_t)col4 * 4);
    float4 d = *dst_p;
    d.x = fmaf(s.x, w, d.x);
    d.y = fmaf(s.y, w, d.y);
    d.z = fmaf(s.z, w, d.z);
    d.w = fmaf(s.w, w, d.w);
    *dst_p = d;
}

__global__ void __launch_bounds__(256, 4) k_doorbell_publish_res(
    const float* __restrict__ x,
    const int* __restrict__ ids,
    const float* __restrict__ wts,
    const uint64_t* __restrict__ g_table,
    const uint64_t* __restrict__ u_table,
    const uint64_t* __restrict__ d_table,
    MoeTopKDesc* __restrict__ desc,
    float* x_out,
    int* ids_out,
    float* wts_out,
    uint32_t* seq,
    int D, int K_top
) {
    __shared__ int s_any_miss;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int nh = 0;
        int miss = 0;
        for (int k = 0; k < K_top; ++k) {
            const int e = ids[k];
            const float w = wts[k];
            ids_out[k] = e;
            wts_out[k] = w;
            const uint64_t gp = (g_table != nullptr && e >= 0) ? g_table[e] : 0ull;
            if (gp != 0ull) {
                desc->g_ptrs[nh] = gp;
                desc->u_ptrs[nh] = u_table[e];
                desc->d_ptrs[nh] = d_table[e];
                desc->weights[nh] = w;
                ++nh;
            } else {
                miss = 1;
            }
        }
        desc->n_hits = nh;
        s_any_miss = miss;
    }
    __syncthreads();
    if (s_any_miss != 0) {
        const int d4 = D >> 2;
        const float4* xs = reinterpret_cast<const float4*>(x);
        float4* xd = reinterpret_cast<float4*>(x_out);
        for (int i = tid; i < d4; i += blockDim.x) {
            xd[i] = xs[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile uint32_t*)seq = *(volatile uint32_t*)seq + 1u;
    }
}

__global__ void k_doorbell_wait(
    volatile uint32_t* flag,
    const volatile uint32_t* seq
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t want = *seq;
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        const uint64_t timeout_ns = 30000000000ull;
        uint32_t spins = 0u;
        while (*flag < want) {
            if (flag[1] != 0u) break;
            if ((++spins & 255u) == 0u) {
                uint64_t now;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                if (now - t0 > timeout_ns) {
                    flag[2] = 1u;
                    __threadfence_system();
                    break;
                }
            }
            asm volatile("nanosleep.u32 64;");
        }
        __threadfence_system();
    }
}

__global__ void k_add_from_mapped_if_miss(
    float* dst,
    const volatile float* src,
    const volatile MoeTopKDesc* desc,
    int D, int K_top
) {
    if (desc->n_hits >= K_top) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int d4 = D >> 2;
    if (i4 >= d4) return;
    const float4 v = ld_volatile_f32x4(src + (size_t)i4 * 4);
    float4 cur = reinterpret_cast<float4*>(dst)[i4];
    cur.x += v.x;
    cur.y += v.y;
    cur.z += v.z;
    cur.w += v.w;
    reinterpret_cast<float4*>(dst)[i4] = cur;
}

__global__ void k_moe_reduce_add_shexp_desc(
    float* __restrict__ dst_cur,
    const float* __restrict__ tmp_down,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    const MoeTopKDesc* __restrict__ desc,
    int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const int n_hits = desc->n_hits;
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

__global__ void k_l2_prefetch_ptrs(
    const uint64_t* __restrict__ ptrs,
    const uint64_t* __restrict__ lens,
    int n_bufs
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int b = 0; b < n_bufs; ++b) {
        const uint64_t base = ptrs[b];
        const uint64_t len = lens[b];
        for (uint64_t off = (uint64_t)tid * 128ull; off < len; off += (uint64_t)stride * 128ull) {
            const uint64_t addr = base + off;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_hc_up_mix_bf16_q8_1_m1(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int D, int hc, int hc_lr
) {
    __shared__ float s_lo[512];
    __shared__ float s_gate[4][32];
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int i = tid; i < hc_lr; i += 256) {
        s_lo[i] = lo_f32[i];
    }
    __syncthreads();

    const int n_rows_blk = hc * 32;
    for (int r = warp; r < n_rows_blk; r += 8) {
        const int c = r >> 5;
        const int j_loc = r & 31;
        const int row = c * D + blk * 32 + j_loc;
        const uint16_t* wr = W_bf16 + (size_t)row * hc_lr;
        float acc = 0.0f;
        for (int k = lane; k < hc_lr; k += 32) {
            acc = fmaf(bf16_to_f32(__ldg(wr + k)), s_lo[k], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) s_gate[c][j_loc] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        const int j = blk * 32 + lane;
        const float inv_hc = 1.0f / (float)hc;
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            sum = fmaf(xn_f32[(size_t)c * D + j], sigmoidf_fast(s_gate[c][lane]), sum);
        }
        const float v = sum * inv_hc;
        if (mixed_f32 != nullptr) mixed_f32[j] = v;
        if (mixed_q8 != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mixed_q8) + blk;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(d, d * sum_q);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_hc_up_mix_q8_0_q8_1_m1(
    const uint8_t* __restrict__ W_q8_soa,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int D, int hc, int hc_lr
) {
    __shared__ int s_lo_q[16][8];
    __shared__ float s_lo_d[16];
    __shared__ float s_gate[4][32];
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = hc_lr >> 5;

    for (int b = warp; b < nb; b += 8) {
        const float xv = lo_f32[b * 32 + lane];
        const float amax = warp_reduce_max(fabsf(xv));
        const float dx = amax / 127.0f;
        const float idx = (dx > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(xv * idx)));
        const uint32_t qb = (uint32_t)(q & 0xff);
        const uint32_t q1 = __shfl_down_sync(0xffffffffu, qb, 1);
        const uint32_t q2 = __shfl_down_sync(0xffffffffu, qb, 2);
        const uint32_t q3 = __shfl_down_sync(0xffffffffu, qb, 3);
        if ((lane & 3) == 0) {
            s_lo_q[b][lane >> 2] = (int)(qb | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        if (lane == 0) s_lo_d[b] = dx;
    }
    __syncthreads();

    const size_t total_blks = (size_t)hc * (size_t)D * (size_t)nb;
    const int* qs_all = reinterpret_cast<const int*>(W_q8_soa);
    const __half* d_all = reinterpret_cast<const __half*>(W_q8_soa + total_blks * 32);
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int n_rows_blk = hc * 32;
    for (int r0 = warp * 4; r0 < n_rows_blk; r0 += 32) {
        const int r = r0 + g;
        const int c = r >> 5;
        const int j_loc = r & 31;
        const int row = c * D + blk * 32 + j_loc;
        const size_t bi0 = (size_t)row * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const size_t bi = bi0 + (size_t)b;
            const int wq = __ldg(qs_all + bi * 8 + ib);
            const int xq = s_lo_q[b][ib];
            const float dw = __half2float(__ldg(d_all + bi));
            acc = fmaf(dw * s_lo_d[b], (float)__dp4a(wq, xq, 0), acc);
        }
        acc = warp_reduce_sum8(acc);
        if (ib == 0) s_gate[c][j_loc] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        const int j = blk * 32 + lane;
        const float inv_hc = 1.0f / (float)hc;
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            sum = fmaf(xn_f32[(size_t)c * D + j], sigmoidf_fast(s_gate[c][lane]), sum);
        }
        const float v = sum * inv_hc;
        if (mixed_f32 != nullptr) mixed_f32[j] = v;
        if (mixed_q8 != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mixed_q8) + blk;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(d, d * sum_q);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_hc_up_mix_q8_0_q8_1_mt(
    const uint8_t* __restrict__ W_q8_soa,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int M, int D, int hc, int hc_lr
) {
    __shared__ int s_lo_q[128][8];
    __shared__ float s_lo_d[128];
    __shared__ float s_gate[8][4][32];
    switch (M) {
        case 1: hc_up_mix_q8_0_soa_mt_impl<1>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 2: hc_up_mix_q8_0_soa_mt_impl<2>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 3: hc_up_mix_q8_0_soa_mt_impl<3>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 4: hc_up_mix_q8_0_soa_mt_impl<4>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 5: hc_up_mix_q8_0_soa_mt_impl<5>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 6: hc_up_mix_q8_0_soa_mt_impl<6>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 7: hc_up_mix_q8_0_soa_mt_impl<7>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 8: hc_up_mix_q8_0_soa_mt_impl<8>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_build_resident_groups(
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const uint64_t* __restrict__ g_table,
    const uint64_t* __restrict__ u_table,
    const uint64_t* __restrict__ d_table,
    MoeGroupDesc* __restrict__ groups,
    int M, int K_top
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
        my_eid = topk_ids[tid];
        const float w = topk_wts[tid];
        const uint64_t gp = (g_table != nullptr && my_eid >= 0) ? g_table[my_eid] : 0ull;
        my_hit = (gp != 0ull) ? 1 : 0;
        s_eid[tid] = my_eid;
        s_tok[tid] = tid / K_top;
        s_wt[tid] = w;
        s_gp[tid] = gp;
        s_hit[tid] = my_hit;
    }
    __syncthreads();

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
    }
}

__global__ void __launch_bounds__(128, 8) k_gdn_conv1d_silu_l2_gates_m1(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_out,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    int H_k, int H_v, int conv_ch, float eps
) {
    __shared__ float s_w[4];
    const int item = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_heads_all = 2 * H_k + H_v;
    if (item < n_heads_all) {
        const int ch = item * 128 + tid;
        if (ch >= conv_ch) return;
        const float w0 = conv_w[(size_t)ch * 4 + 0];
        const float w1 = conv_w[(size_t)ch * 4 + 1];
        const float w2 = conv_w[(size_t)ch * 4 + 2];
        const float w3 = conv_w[(size_t)ch * 4 + 3];
        const float s0 = conv_state[(size_t)0 * conv_ch + ch];
        const float s1 = conv_state[(size_t)1 * conv_ch + ch];
        const float s2 = conv_state[(size_t)2 * conv_ch + ch];
        const float x = qkv_in[ch];
        const float v = siluf_fast(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
        conv_state[(size_t)0 * conv_ch + ch] = s1;
        conv_state[(size_t)1 * conv_ch + ch] = s2;
        conv_state[(size_t)2 * conv_ch + ch] = x;

        if (item < 2 * H_k) {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            float ss = warp_reduce_sum(v * v);
            if (lane == 0) s_w[warp] = ss;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_w[lane] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (lane == 0) s_w[0] = rsqrtf(tot + eps);
            }
            __syncthreads();
            qkv_out[ch] = v * s_w[0];
        } else {
            qkv_out[ch] = v;
        }
    } else if (item == n_heads_all && tid < H_v) {
        beta_out[tid] = sigmoidf_fast(beta_raw[tid]);
        const float a = alpha_raw[tid] + dt_bias[tid];
        g_out[tid] = softplusf_exact(a) * ssm_a[tid];
    }
}

__global__ void __launch_bounds__(512, 2) k_gdn_step_norm_gate_q8_m1(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    const float* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    float* __restrict__ S_state,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8,
    int H_k, int H_v, int conv_ch, float eps, int gate_silu
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4][128];
    __shared__ float s_delta[128];
    __shared__ float s_w[4];

    const int hv = blockIdx.x;
    if (hv >= H_v) return;
    const int tid = threadIdx.x;
    const int hk = hv % H_k;
    const float* q_ptr = qkv_silu + (size_t)hk * 128;
    const float* k_ptr = qkv_silu + (size_t)(H_k + hk) * 128;
    const float* v_ptr = qkv_silu + (size_t)(2 * H_k + hv) * 128;

    if (tid < 128) {
        s_q[tid] = q_ptr[tid];
        s_k[tid] = k_ptr[tid];
    }
    __syncthreads();

    const int j = tid & 127;
    const int rg = tid >> 7;
    const float decay = expf(g_arr[hv]);
    const float beta = beta_arr[hv];
    float* S_h = S_state + (size_t)hv * 16384;

    float s_reg[32];
    float sk_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int i = rg * 32 + r;
        const float sv = S_h[(size_t)i * 128 + j] * decay;
        s_reg[r] = sv;
        sk_part = fmaf(sv, s_k[i], sk_part);
    }
    s_red[rg][j] = sk_part;
    __syncthreads();

    if (rg == 0) {
        const float sk = s_red[0][j] + s_red[1][j] + s_red[2][j] + s_red[3][j];
        s_delta[j] = (v_ptr[j] - sk) * beta;
    }
    __syncthreads();

    const float delta = s_delta[j];
    float o_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int i = rg * 32 + r;
        const float sv = fmaf(s_k[i], delta, s_reg[r]);
        S_h[(size_t)i * 128 + j] = sv;
        o_part = fmaf(sv, s_q[i], o_part);
    }
    s_red[rg][j] = o_part;
    __syncthreads();

    if (rg == 0) {
        const float ov = (s_red[0][j] + s_red[1][j] + s_red[2][j] + s_red[3][j]) * 0.08838834764831845f;
        const int warp = j >> 5;
        const int lane = j & 31;
        float ss = warp_reduce_sum(ov * ov);
        if (lane == 0) s_w[warp] = ss;
        __syncwarp();
        s_red[1][j] = ov;
    }
    __syncthreads();
    if (rg == 0) {
        const int warp = j >> 5;
        const int lane = j & 31;
        if (warp == 0) {
            float tot = (lane < 4) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
        }
    }
    __syncthreads();
    if (rg == 0) {
        const int warp = j >> 5;
        const int lane = j & 31;
        const float zv = z_in[(size_t)hv * 128 + j];
        const float gv = (gate_silu != 0) ? siluf_fast(zv) : sigmoidf_fast(zv);
        const float v = s_red[1][j] * s_w[0] * ssm_norm[j] * gv;
        if (y_f32 != nullptr) y_f32[(size_t)hv * 128 + j] = v;
        if (y_q8 != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(y_q8) + (size_t)hv * 4 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(d, d * sum_q);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_q2_0_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 6;
    const size_t row_bytes = (size_t)nb * 18;
    const uint8_t* r0 = W + (size_t)n0 * row_bytes;
    const uint8_t* r1 = has1 ? (r0 + row_bytes) : r0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int g = lane >> 3;
    const int ib = lane & 7;
    for (int b = g; b < nb; b += 4) {
        const block_q8_1_qw* y0 = xb + b * 2;
        const block_q8_1_qw* y1 = y0 + 1;
        const int x0 = __ldg(reinterpret_cast<const int*>(y0->qs) + ib);
        const int x1 = __ldg(reinterpret_cast<const int*>(y1->qs) + ib);
        const float dy0 = __ldg(&y0->ds.x), sy0 = __ldg(&y0->ds.y);
        const float dy1 = __ldg(&y1->ds.x), sy1 = __ldg(&y1->ds.y);

        const uint8_t* b0 = r0 + (size_t)b * 18;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0)));
        const uint8_t qb0 = __ldg(b0 + 2 + ib);
        const uint8_t qb1 = __ldg(b0 + 10 + ib);
        const uint32_t w0 = ((uint32_t)(qb0 & 3u)) | (((uint32_t)((qb0 >> 2) & 3u)) << 8)
                          | (((uint32_t)((qb0 >> 4) & 3u)) << 16) | (((uint32_t)((qb0 >> 6) & 3u)) << 24);
        const uint32_t w1 = ((uint32_t)(qb1 & 3u)) | (((uint32_t)((qb1 >> 2) & 3u)) << 8)
                          | (((uint32_t)((qb1 >> 4) & 3u)) << 16) | (((uint32_t)((qb1 >> 6) & 3u)) << 24);
        const int dp0_a = __dp4a((int)w0, x0, 0);
        const int dp0_b = __dp4a((int)w1, x1, 0);
        acc0 = fmaf(dw0, fmaf(dy0, (float)dp0_a, (ib == 0 ? -sy0 : 0.0f))
                       + fmaf(dy1, (float)dp0_b, (ib == 0 ? -sy1 : 0.0f)), acc0);

        if (has1) {
            const uint8_t* b1 = r1 + (size_t)b * 18;
            const float dw1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1)));
            const uint8_t qc0 = __ldg(b1 + 2 + ib);
            const uint8_t qc1 = __ldg(b1 + 10 + ib);
            const uint32_t u0 = ((uint32_t)(qc0 & 3u)) | (((uint32_t)((qc0 >> 2) & 3u)) << 8)
                              | (((uint32_t)((qc0 >> 4) & 3u)) << 16) | (((uint32_t)((qc0 >> 6) & 3u)) << 24);
            const uint32_t u1 = ((uint32_t)(qc1 & 3u)) | (((uint32_t)((qc1 >> 2) & 3u)) << 8)
                              | (((uint32_t)((qc1 >> 4) & 3u)) << 16) | (((uint32_t)((qc1 >> 6) & 3u)) << 24);
            const int dp1_a = __dp4a((int)u0, x0, 0);
            const int dp1_b = __dp4a((int)u1, x1, 0);
            acc1 = fmaf(dw1, fmaf(dy0, (float)dp1_a, (ib == 0 ? -sy0 : 0.0f))
                           + fmaf(dy1, (float)dp1_b, (ib == 0 ? -sy1 : 0.0f)), acc1);
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = acc0;
        if (has1) Y[n0 + 1] = acc1;
    }
}


}
