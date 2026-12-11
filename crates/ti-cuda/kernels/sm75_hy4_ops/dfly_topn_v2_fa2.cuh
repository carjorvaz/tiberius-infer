__device__ __forceinline__ void ops_hist_add_top11(uint32_t* hist, uint32_t ord, int lane) {
    const uint32_t b = ord >> 21;
    const uint32_t active = __activemask();
    const uint32_t match = __match_any_sync(active, b);
    if (lane == (__ffs(match) - 1)) {
        atomicAdd(&hist[b], (uint32_t)__popc(match));
    }
}

__device__ __forceinline__ bool ops_warp_atomic_alloc(
    uint32_t* counter,
    bool pred,
    int lane,
    uint32_t& out_pos
) {
    const uint32_t active = __activemask();
    const uint32_t mask = __ballot_sync(active, pred);
    if (mask == 0u) return false;
    const int leader = __ffs(mask) - 1;
    uint32_t base = 0u;
    if (lane == leader) {
        base = atomicAdd(counter, (uint32_t)__popc(mask));
    }
    base = __shfl_sync(active, base, leader);
    if (pred) {
        out_pos = base + (uint32_t)__popc(mask & ((1u << lane) - 1u));
        return true;
    }
    return false;
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_topn_v2_hist(
    const float* __restrict__ logits,
    uint32_t* __restrict__ g_hist,
    int V,
    int K,
    int n_parts
) {
    __shared__ uint32_t s_hist[2048];
    const int p = (int)blockIdx.x;
    const int k = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (p >= n_parts || k >= K || V <= 0) return;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();

    const float* row = logits + (size_t)k * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            ops_hist_add_top11(s_hist, f32_to_ord(v.x), lane);
            ops_hist_add_top11(s_hist, f32_to_ord(v.y), lane);
            ops_hist_add_top11(s_hist, f32_to_ord(v.z), lane);
            ops_hist_add_top11(s_hist, f32_to_ord(v.w), lane);
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            ops_hist_add_top11(s_hist, f32_to_ord(__ldg(row + i)), lane);
        }
    }
    __syncthreads();

    uint32_t* gh = g_hist + (size_t)k * 2048;
    for (int b = tid; b < 2048; b += 256) {
        const uint32_t cnt = s_hist[b];
        if (cnt != 0u) atomicAdd(&gh[b], cnt);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_topn_v2_prefix(
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ g_meta,
    int V,
    int K,
    int N
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t coarse[256];
    const int k = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (k >= K) return;

    uint32_t* gh = g_hist + (size_t)k * 2048;
    for (int b = tid; b < 2048; b += 256) {
        s_hist[b] = gh[b];
        gh[b] = 0u;
    }
    __syncthreads();

    uint32_t cs = 0u;
    const int base = tid * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) cs += s_hist[base + r];
    coarse[tid] = cs;
    __syncthreads();

    if (tid == 0) {
        const uint32_t target_n = (uint32_t)min(max(0, N), max(0, V));
        uint32_t acc = 0u;
        uint32_t cut_bin = 0u;
        uint32_t rem_in_cut = 0u;
        if (target_n > 0u) {
            for (int cb = 255; cb >= 0; --cb) {
                const uint32_t cc = coarse[cb];
                if (acc + cc >= target_n) {
                    for (int r = 7; r >= 0; --r) {
                        const int b = cb * 8 + r;
                        const uint32_t c = s_hist[b];
                        if (acc + c >= target_n) {
                            cut_bin = (uint32_t)b;
                            rem_in_cut = target_n - acc;
                            break;
                        }
                        acc += c;
                    }
                    break;
                }
                acc += cc;
            }
        }
        uint32_t* meta = g_meta + (size_t)k * 4;
        meta[0] = cut_bin;
        meta[1] = rem_in_cut;
        meta[2] = 0u;
        meta[3] = 0u;
    }
}

__device__ __forceinline__ void ops_topn_gather_emit(
    uint32_t ord,
    int idx,
    uint32_t cut_bin,
    uint32_t target_n,
    uint32_t eq_cap,
    uint32_t* gt_cnt_ptr,
    uint32_t* eq_cnt_ptr,
    int32_t* dst_ids,
    uint32_t* dst_eq_ords,
    int32_t* dst_eq_ids,
    int lane
) {
    const uint32_t bin = ord >> 21;
    uint32_t pos = 0u;
    if (ops_warp_atomic_alloc(gt_cnt_ptr, bin > cut_bin, lane, pos)) {
        if (pos < target_n) dst_ids[pos] = idx;
    }
    uint32_t epos = 0u;
    if (ops_warp_atomic_alloc(eq_cnt_ptr, bin == cut_bin, lane, epos)) {
        if (epos < eq_cap) {
            dst_eq_ords[epos] = ord;
            dst_eq_ids[epos] = idx;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_topn_v2_gather(
    const float* __restrict__ logits,
    uint32_t* __restrict__ g_meta,
    int32_t* __restrict__ out_ids,
    uint32_t* __restrict__ eq_ords,
    int32_t* __restrict__ eq_ids,
    int V,
    int K,
    int N,
    int n_parts,
    int eq_cap
) {
    const int p = (int)blockIdx.x;
    const int k = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (p >= n_parts || k >= K || V <= 0 || N <= 0) return;

    uint32_t* meta = g_meta + (size_t)k * 4;
    const uint32_t cut_bin = meta[0];
    const uint32_t target_n = (uint32_t)min(N, V);
    const uint32_t cap_u = (uint32_t)max(0, eq_cap);
    int32_t* dst_ids = out_ids + (size_t)k * N;
    uint32_t* dst_eq_ords = eq_ords + (size_t)k * eq_cap;
    int32_t* dst_eq_ids = eq_ids + (size_t)k * eq_cap;

    const float* row = logits + (size_t)k * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            const int b = i4 * 4;
            ops_topn_gather_emit(f32_to_ord(v.x), b, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
            ops_topn_gather_emit(f32_to_ord(v.y), b + 1, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
            ops_topn_gather_emit(f32_to_ord(v.z), b + 2, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
            ops_topn_gather_emit(f32_to_ord(v.w), b + 3, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            ops_topn_gather_emit(f32_to_ord(__ldg(row + i)), i, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_topn_v2_finish(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ g_meta,
    int32_t* __restrict__ out_ids,
    const uint32_t* __restrict__ eq_ords,
    const int32_t* __restrict__ eq_ids,
    int V,
    int K,
    int N,
    int eq_cap
) {
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t coarse[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_done;

    const int k = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (k >= K || V <= 0 || N <= 0) return;

    const uint32_t* meta = g_meta + (size_t)k * 4;
    const uint32_t cut_bin = meta[0];
    const uint32_t rem_in_cut = meta[1];
    const uint32_t gt_cnt = meta[2];
    const uint32_t eq_cnt = meta[3];
    const uint32_t target_n = (uint32_t)min(N, V);
    if (rem_in_cut == 0u || gt_cnt >= target_n) return;

    int32_t* dst = out_ids + (size_t)k * N;
    const uint32_t* my_eq_ords = eq_ords + (size_t)k * eq_cap;
    const int32_t* my_eq_ids = eq_ids + (size_t)k * eq_cap;
    const bool use_eq_buf = (eq_cnt <= (uint32_t)eq_cap);

    if (use_eq_buf && eq_cnt <= rem_in_cut) {
        for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
            const uint32_t pos = gt_cnt + i;
            if (pos < target_n) dst[pos] = my_eq_ids[i];
        }
        return;
    }

    if (tid == 0) {
        s_prefix = cut_bin << 21;
        s_rem = rem_in_cut;
        s_done = 0u;
    }
    __syncthreads();

    const float* row = logits + (size_t)k * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    uint32_t prefix_mask = 0xFFE00000u;
    for (int pass = 1; pass < 3; ++pass) {
        if (s_done) break;
        const int shift = (pass == 1) ? 10 : 0;
        const int nbins = (pass == 1) ? 2048 : 1024;
        const uint32_t bin_mask = (uint32_t)(nbins - 1);
        const uint32_t prefix = s_prefix;
        const uint32_t rem = s_rem;
        for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
        __syncthreads();

        if (use_eq_buf) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                hist_add_ord(hist, my_eq_ords[i], prefix, prefix_mask, shift, bin_mask, lane);
            }
        } else if (use_v4) {
            for (int i4 = tid; i4 < V4; i4 += 256) {
                const float4 v = __ldg(row4 + i4);
                hist_add_ord(hist, f32_to_ord(v.x), prefix, prefix_mask, shift, bin_mask, lane);
                hist_add_ord(hist, f32_to_ord(v.y), prefix, prefix_mask, shift, bin_mask, lane);
                hist_add_ord(hist, f32_to_ord(v.z), prefix, prefix_mask, shift, bin_mask, lane);
                hist_add_ord(hist, f32_to_ord(v.w), prefix, prefix_mask, shift, bin_mask, lane);
            }
        } else {
            for (int i = tid; i < V; i += 256) {
                hist_add_ord(hist, f32_to_ord(__ldg(row + i)), prefix, prefix_mask, shift, bin_mask, lane);
            }
        }
        __syncthreads();

        uint32_t cs = 0u;
        const int base = tid * 8;
        if (base < nbins) {
#pragma unroll
            for (int r = 0; r < 8; ++r) cs += hist[base + r];
        }
        coarse[tid] = cs;
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            const int n_coarse = nbins >> 3;
            int cut = 0;
            uint32_t cut_c = 0u;
            for (int cb = n_coarse - 1; cb >= 0; --cb) {
                const uint32_t cc = coarse[cb];
                if (acc + cc >= rem) {
                    for (int r = 7; r >= 0; --r) {
                        const int b = cb * 8 + r;
                        const uint32_t c = hist[b];
                        if (acc + c >= rem) {
                            cut = b;
                            cut_c = c;
                            s_rem = rem - acc;
                            break;
                        }
                        acc += c;
                    }
                    break;
                }
                acc += cc;
            }
            s_prefix = prefix | ((uint32_t)cut << shift);
            if (s_rem == cut_c) {
                s_done = 1u;
            }
        }
        prefix_mask |= (bin_mask << shift);
        __syncthreads();
    }

    const uint32_t cutoff = s_prefix;
    const uint32_t exact_ge = s_done;
    if (tid == 0) s_count = gt_cnt;
    __syncthreads();

    if (use_eq_buf) {
        if (exact_ge) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                if (my_eq_ords[i] >= cutoff) {
                    const uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < target_n) dst[p] = my_eq_ids[i];
                }
            }
            return;
        }
        for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
            if (my_eq_ords[i] > cutoff) {
                const uint32_t p = atomicAdd(&s_count, 1u);
                if (p < target_n) dst[p] = my_eq_ids[i];
            }
        }
        __syncthreads();
        if (s_count < target_n) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                if (s_count >= target_n) break;
                if (my_eq_ords[i] == cutoff) {
                    const uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < target_n) dst[p] = my_eq_ids[i];
                }
            }
        }
        return;
    }

    const uint32_t bin_hi = cut_bin << 21;
    if (exact_ge) {
        for (int i = tid; i < V; i += 256) {
            const uint32_t ord = f32_to_ord(__ldg(row + i));
            if ((ord & 0xFFE00000u) == bin_hi && ord >= cutoff) {
                const uint32_t p = atomicAdd(&s_count, 1u);
                if (p < target_n) dst[p] = i;
            }
        }
        return;
    }
    for (int i = tid; i < V; i += 256) {
        const uint32_t ord = f32_to_ord(__ldg(row + i));
        if ((ord & 0xFFE00000u) == bin_hi && ord > cutoff) {
            const uint32_t p = atomicAdd(&s_count, 1u);
            if (p < target_n) dst[p] = i;
        }
    }
    __syncthreads();
    if (s_count < target_n) {
        for (int i = tid; i < V; i += 256) {
            if (s_count >= target_n) break;
            const uint32_t ord = f32_to_ord(__ldg(row + i));
            if (ord == cutoff) {
                const uint32_t p = atomicAdd(&s_count, 1u);
                if (p < target_n) dst[p] = i;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_cand_score_dp4a(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ x,
    float* __restrict__ out_scores,
    int N,
    int HID,
    int code_id,
    int is_soa8,
    int hi
) {
    __shared__ int4 s_q12[384];
    __shared__ float4 s_ds4[48];
    __shared__ float s_part[2][4];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = HID >> 6;
    if (HID <= 0 || HID > 3072 || (HID & 255) != 0) return;

    if (code_id != 0) {
        for (int b = warp; b < nb; b += 8) {
            const float2 v = __ldg(reinterpret_cast<const float2*>(x + (size_t)b * 64) + lane);
            ops_quantize_q8_1_warp_p(v.x, v.y, &s_q12[b * 8], &s_ds4[b], lane, hi);
        }
        __syncthreads();
    }

    const int cand_local = warp >> 2;
    const int w4 = warp & 3;
    const int c_idx = (int)blockIdx.x * 2 + cand_local;

    float acc = 0.0f;
    if (c_idx < N) {
        const int tok = cand_ids[c_idx];
        if (code_id == 0) {
            const float* row = reinterpret_cast<const float*>(W) + (size_t)tok * HID;
            for (int d = w4 * 32 + lane; d < HID; d += 128) {
                acc = fmaf(__ldg(row + d), __ldg(x + d), acc);
            }
        } else {
            const int n_sb = HID >> 8;
            const int sb_bytes = sk_sb_bytes(code_id);
            const float half_bias = sk_half_bias(code_id);
            const int g = lane >> 3;
            const int l = lane & 7;
            const int tile = tok >> 3;
            const int r_in_tile = tok & 7;
            const size_t soa8_sb_bytes = (size_t)sb_bytes * 8;

            for (int s = w4; s < n_sb; s += 4) {
                int w_lo, w_hi;
                float eff;
                if (is_soa8) {
                    const uint8_t* sb = W + ((size_t)tile * n_sb + (size_t)s) * soa8_sb_bytes;
                    ops_load_sk_soa8_single_row(sb, code_id, r_in_tile, g, lane, w_lo, w_hi, eff);
                } else {
                    const uint8_t* blk = W + ((size_t)tok * n_sb + (size_t)s) * (size_t)sb_bytes;
                    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                    eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                    ops_load_sk_aos_lane(blk, code_id, lane, w_lo, w_hi);
                }
                const int b = s * 4 + g;
                const float4 ds = s_ds4[b];
                const int4 x12 = s_q12[b * 8 + l];
                float term;
                if (hi) {
                    const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                    const int p2 = ops_dp4a_s32(w_lo, x12.z, ops_dp4a_s32(w_hi, x12.w, 0));
                    term = fmaf(ds.y, (float)p2, ds.x * (float)p1);
                } else {
                    const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                    term = ds.x * (float)p1;
                }
                acc = fmaf(eff, term, acc);
                if (code_id != 8 && l == 0) {
                    acc = fmaf(-eff * half_bias, ds.z, acc);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        }
    }
    if (lane == 0) {
        s_part[cand_local][w4] = acc;
    }
    __syncthreads();

    if (tid < 2) {
        const int c_out = (int)blockIdx.x * 2 + tid;
        if (c_out < N) {
            out_scores[c_out] = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4_logits_max_part(
    const float* __restrict__ logits,
    float* __restrict__ part_max,
    int V,
    int M,
    int n_parts
) {
    __shared__ float sh[8];
    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (p >= n_parts || m >= M || V <= 0) return;

    const float* row = logits + (size_t)m * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    float mx = -INFINITY;
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            mx = fmaxf(mx, __ldg(row + i));
        }
    }
    mx = ops_warp_max(mx);
    if (lane == 0) sh[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? sh[lane] : -INFINITY;
        bm = ops_warp_max(bm);
        if (lane == 0) {
            part_max[(size_t)m * n_parts + p] = bm;
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void k_hy4_logits_max_finish(
    const float* __restrict__ part_max,
    float* __restrict__ out_max,
    uint32_t* __restrict__ out_counts,
    int M,
    int n_parts
) {
    const int m = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    if (m >= M) return;
    const float* pm = part_max + (size_t)m * n_parts;
    float mx = -INFINITY;
    for (int p = lane; p < n_parts; p += 32) {
        mx = fmaxf(mx, pm[p]);
    }
    mx = ops_warp_max(mx);
    if (lane == 0) {
        out_max[m] = mx;
        out_counts[m] = 0u;
    }
}

__device__ __forceinline__ void ops_logits_compact_emit(
    float val,
    int idx,
    float cutoff,
    uint32_t cap_u,
    uint32_t* cnt_ptr,
    int32_t* dst_ids,
    float* dst_vals,
    int lane
) {
    uint32_t pos = 0u;
    if (ops_warp_atomic_alloc(cnt_ptr, val >= cutoff, lane, pos)) {
        if (pos < cap_u) {
            dst_ids[pos] = idx;
            dst_vals[pos] = val;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4_logits_compact_filter(
    const float* __restrict__ logits,
    const float* __restrict__ out_max,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_counts,
    int V,
    int M,
    float margin,
    int cap,
    int n_parts
) {
    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (p >= n_parts || m >= M || V <= 0) return;

    const float cutoff = out_max[m] - margin;
    const uint32_t cap_u = (uint32_t)max(0, cap);
    uint32_t* cnt_ptr = out_counts + m;
    int32_t* dst_ids = out_ids + (size_t)m * cap;
    float* dst_vals = out_vals + (size_t)m * cap;

    const float* row = logits + (size_t)m * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            const int b = i4 * 4;
            ops_logits_compact_emit(v.x, b, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.y, b + 1, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.z, b + 2, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.w, b + 3, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            ops_logits_compact_emit(__ldg(row + i), i, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_add_vec_f16_to_f32(
    float* __restrict__ dst,
    const uint16_t* __restrict__ src_f16,
    int n
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    dst[i] += __half2float(*reinterpret_cast<const __half*>(src_f16 + i));
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_prefill_fa2_tc_q16(
    const uint16_t* __restrict__ q_f16_hm,
    const uint8_t* __restrict__ cache,
    const uint8_t* __restrict__ stage_opt,
    const float* __restrict__ sinks,
    uint16_t* __restrict__ ctx_f16_out,
    const int32_t* __restrict__ block_table,
    int p0,
    int stage_p0,
    int swa_ring,
    int block_size,
    int is_swa,
    int window,
    int kv_q8,
    int fp16_round,
    int NH,
    int M
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * 16;
    const int m0 = m_base + groupID;
    const int m1 = m0 + 8;
    if (h >= NH || m_base >= M) return;

    const int m_end = min(M, m_base + 16);
    const int pos0 = p0 + m0;
    const int pos1 = p0 + m1;
    const int lo0 = is_swa ? max(0, pos0 + 1 - window) : 0;
    const int lo1 = is_swa ? max(0, pos1 + 1 - window) : 0;
    const int pos_max = p0 + m_end - 1;
    const int lo_min = is_swa ? max(0, p0 + m_base + 1 - window) : 0;

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const uint16_t* q_head = q_f16_hm + (size_t)h * (size_t)M * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        q_frag[u][0] = (m0 < M)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_head + (size_t)m0 * 576 + col))
            : 0u;
        q_frag[u][1] = (m1 < M)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_head + (size_t)m1 * 576 + col))
            : 0u;
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        q_frag[8][0] = (m0 < M)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_head + (size_t)m0 * 576 + col_pe))
            : 0u;
        q_frag[8][1] = (m1 < M)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_head + (size_t)m1 * 576 + col_pe))
            : 0u;
    }

    const float sink_h = sinks[h];
    float m0_s = (m0 < M) ? sink_h : -INFINITY;
    float l0_s = (m0 < M) ? 1.0f : 0.0f;
    float m1_s = (m1 < M) ? sink_h : -INFINITY;
    float l1_s = (m1 < M) ? 1.0f : 0.0f;

    const int wmask = window - 1;
    const bool wpow2 = (window > 0) && ((window & wmask) == 0);
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int swa_base = swa_ring * window;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = lo_min; k0 <= pos_max; k0 += 8) {
        const int k_cnt = min(8, pos_max + 1 - k0);
        if (warp < k_cnt) {
            const int kp = k0 + warp;
            const uint8_t* row;
            if (is_swa && stage_opt != nullptr && kp >= stage_p0) {
                row = stage_opt + (size_t)(kp - stage_p0) * slot_bytes;
            } else {
                const int slot = is_swa
                    ? (swa_base + (wpow2 ? (kp & wmask) : (kp % window)))
                    : (bpow2
                        ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                        : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size)));
                row = cache + (size_t)slot * slot_bytes;
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[groupID][d_base + u * 8 + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(q_frag[u][0]), "r"(q_frag[u][1]), "r"(b0)
            );
        }
        {
            const uint32_t b_pe = *reinterpret_cast<const uint32_t*>(&s_kv[groupID][512 + warp * 8 + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(q_frag[8][0]), "r"(q_frag[8][1]), "r"(b_pe)
            );
        }

        s_scores[warp][groupID][tid * 2] = s0;
        s_scores[warp][groupID][tid * 2 + 1] = s1;
        s_scores[warp][groupID + 8][tid * 2] = s2;
        s_scores[warp][groupID + 8][tid * 2 + 1] = s3;
        __syncthreads();

        float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f, ts3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            ts0 += s_scores[w][groupID][tid * 2];
            ts1 += s_scores[w][groupID][tid * 2 + 1];
            ts2 += s_scores[w][groupID + 8][tid * 2];
            ts3 += s_scores[w][groupID + 8][tid * 2 + 1];
        }
        const int kp_even = k0 + tid * 2;
        const int kp_odd = kp_even + 1;
        const bool k_ev = (tid * 2 < k_cnt) && (s_valid[tid * 2] != 0);
        const bool k_od = (tid * 2 + 1 < k_cnt) && (s_valid[tid * 2 + 1] != 0);
        const bool v0_ev = (m0 < M) && k_ev && (kp_even >= lo0) && (kp_even <= pos0);
        const bool v0_od = (m0 < M) && k_od && (kp_odd >= lo0) && (kp_odd <= pos0);
        const bool v1_ev = (m1 < M) && k_ev && (kp_even >= lo1) && (kp_even <= pos1);
        const bool v1_od = (m1 < M) && k_od && (kp_odd >= lo1) && (kp_odd <= pos1);
        const float kq_scale = 0.0625f;
        ts0 = v0_ev ? (ts0 * kq_scale) : -INFINITY;
        ts1 = v0_od ? (ts1 * kq_scale) : -INFINITY;
        ts2 = v1_ev ? (ts2 * kq_scale) : -INFINITY;
        ts3 = v1_od ? (ts3 * kq_scale) : -INFINITY;

        float tm0 = fmaxf(ts0, ts1);
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        const float m0_new = fmaxf(m0_s, tm0);
        const float exp_m0 = (l0_s > 0.0f && m0_new > -1e30f) ? expf(m0_s - m0_new) : 0.0f;
        const float p0_v = (v0_ev && m0_new > -1e30f) ? expf(ts0 - m0_new) : 0.0f;
        const float p1_v = (v0_od && m0_new > -1e30f) ? expf(ts1 - m0_new) : 0.0f;
        float tl0 = p0_v + p1_v;
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        l0_s = l0_s * exp_m0 + tl0;
        m0_s = m0_new;

        float tm1 = fmaxf(ts2, ts3);
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
        const float m1_new = fmaxf(m1_s, tm1);
        const float exp_m1 = (l1_s > 0.0f && m1_new > -1e30f) ? expf(m1_s - m1_new) : 0.0f;
        const float p2_v = (v1_ev && m1_new > -1e30f) ? expf(ts2 - m1_new) : 0.0f;
        const float p3_v = (v1_od && m1_new > -1e30f) ? expf(ts3 - m1_new) : 0.0f;
        float tl1 = p2_v + p3_v;
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l1_s = l1_s * exp_m1 + tl1;
        m1_s = m1_new;

        const uint32_t a0 = ops_pack_f32x2_to_h2_u32(p0_v, p1_v);
        const uint32_t a1 = ops_pack_f32x2_to_h2_u32(p2_v, p3_v);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            acc[u][0] *= exp_m0;
            acc[u][1] *= exp_m0;
            acc[u][2] *= exp_m1;
            acc[u][3] *= exp_m1;
            const int col_v = d_base + u * 8 + groupID;
            const uint32_t bv = ops_pack_h16x2_to_u32(s_kv[tid * 2][col_v], s_kv[tid * 2 + 1][col_v]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(acc[u][0]), "+f"(acc[u][1]), "+f"(acc[u][2]), "+f"(acc[u][3])
                : "r"(a0), "r"(a1), "r"(bv)
            );
        }
        if (k0 + 8 <= pos_max) __syncthreads();
    }

    if (m0 < M) {
        const float inv0 = (l0_s > 0.0f) ? (1.0f / l0_s) : 0.0f;
        uint16_t* dst0 = ctx_f16_out + ((size_t)m0 * NH + h) * 512;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            float c0 = acc[u][0] * inv0;
            float c1 = acc[u][1] * inv0;
            if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
            *reinterpret_cast<__half2*>(dst0 + col) = __floats2half2_rn(c0, c1);
        }
    }
    if (m1 < M) {
        const float inv1 = (l1_s > 0.0f) ? (1.0f / l1_s) : 0.0f;
        uint16_t* dst1 = ctx_f16_out + ((size_t)m1 * NH + h) * 512;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            float c0 = acc[u][2] * inv1;
            float c1 = acc[u][3] * inv1;
            if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
            *reinterpret_cast<__half2*>(dst1 + col) = __floats2half2_rn(c0, c1);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_batch_k1_attn_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables,
    int max_blocks,
    int block_size,
    const int32_t* __restrict__ anchor_pos_arr,
    int kv_q8,
    int fp16_round,
    int NH,
    int B,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= B || h_base >= NH || split_id >= split_kv) return;

    const int req_i = m >> 1;
    const int anchor_pos = anchor_pos_arr[req_i];
    const int pos = anchor_pos + (m & 1);
    const int n_total = pos + 1;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);
    const int32_t* bt_row = block_tables + (size_t)req_i * (size_t)max_blocks;
    const int draft_base = req_i << 1;

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col));
            q_frag[u][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col));
            q_frag[u][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col_pe));
            q_frag[8][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col_pe));
            q_frag[8][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int kp = k0 + warp;
            const uint8_t* row;
            if (kp < anchor_pos) {
                const int slot = bpow2
                    ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size));
                row = target_cache + (size_t)slot * slot_bytes;
            } else {
                row = draft_cache + (size_t)(draft_base + (kp - anchor_pos)) * slot_bytes;
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * NH + h0) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * NH + h1) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * NH + h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * NH + h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}


extern "C" __global__ __launch_bounds__(256) void k_dfly_mtp_prep_q8_batched(
    const float* __restrict__ d_h,
    const float* __restrict__ h_slots,
    const int32_t* __restrict__ ring_ids,
    const float* __restrict__ mtp_enorm,
    const float* __restrict__ mtp_hnorm,
    float* __restrict__ hcin_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int D,
    int h_row_stride,
    int n_req,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    const int req_i = (int)blockIdx.x;
    if (req_i >= n_req) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = D >> 6;
    const int nb2 = nb * 2;
    const int k8_2 = (2 * D) >> 3;

    const float2* e2 = reinterpret_cast<const float2*>(d_h + (size_t)(req_i * h_row_stride) * D);
    const float2* ew2 = reinterpret_cast<const float2*>(mtp_enorm);
    float ss_e = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float2 v = __ldg(e2 + i);
        ss_e += v.x * v.x + v.y * v.y;
    }
    ss_e = block_sum_256(ss_e, sh);
    const float inv_e = rsqrtf(ss_e / (float)D + eps);
    float2* hc0 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)req_i * (2 * D)) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(e2 + idx);
        const float2 w = __ldg(ew2 + idx);
        v.x = v.x * inv_e * w.x;
        v.y = v.y * inv_e * w.y;
        if (fp16_round) { v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y); }
        if (hc0) hc0[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)req_i * k8_2 + (size_t)b * 8,
            ds4_out + (size_t)req_i * nb2 + b,
            lane, hi
        );
    }

    const int ring = ring_ids[req_i];
    const float2* h2 = reinterpret_cast<const float2*>(h_slots + (size_t)ring * D);
    const float2* hw2 = reinterpret_cast<const float2*>(mtp_hnorm);
    float ss_h = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float2 v = __ldg(h2 + i);
        ss_h += v.x * v.x + v.y * v.y;
    }
    ss_h = block_sum_256(ss_h, sh);
    const float inv_h = rsqrtf(ss_h / (float)D + eps);
    float2* hc1 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)req_i * (2 * D) + D) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(h2 + idx);
        const float2 w = __ldg(hw2 + idx);
        v.x = v.x * inv_h * w.x;
        v.y = v.y * inv_h * w.y;
        if (fp16_round) { v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y); }
        if (hc1) hc1[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)req_i * k8_2 + (size_t)(nb + b) * 8,
            ds4_out + (size_t)req_i * nb2 + (nb + b),
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_mtp_add_batched(
    float* __restrict__ d_h,
    const float* __restrict__ gate,
    const float* __restrict__ delta,
    int D,
    int h_row_stride,
    int n_req
) {
    const int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int req_i = (int)blockIdx.y;
    if (d >= D || req_i >= n_req) return;
    d_h[(size_t)(req_i * h_row_stride) * D + d] += gate[d] * delta[(size_t)req_i * D + d];
}

__device__ __forceinline__ float ops_decode_s8k_elem(const uint8_t* __restrict__ row, int d) {
    const int sb = d >> 8;
    const int i = d & 255;
    const int g = i >> 6;
    const uint8_t* blk = row + (size_t)sb * 262;
    const uint16_t hb = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    const float eff = fp16_bits_to_f32(hb) * ((float)blk[2 + g] / 255.0f);
    return (float)(int8_t)blk[6 + i] * eff;
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_hc_prep_q8(
    const uint8_t* __restrict__ embed_w_s8k,
    const int32_t* __restrict__ ids,
    const float* __restrict__ hf_base,
    int hf_row_stride,
    int hf_row_off,
    const float* __restrict__ hc_hidden_norm,
    const float* __restrict__ hc_embed_norm,
    float* __restrict__ hcin_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int D,
    int M,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = D >> 6;
    const int nb2 = nb * 2;
    const int k8_2 = (2 * D) >> 3;

    const float2* hf2 = reinterpret_cast<const float2*>(hf_base + (size_t)(m * hf_row_stride + hf_row_off) * D);
    const float2* hw2 = reinterpret_cast<const float2*>(hc_hidden_norm);
    float ss_h = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float2 v = __ldg(hf2 + i);
        ss_h += v.x * v.x + v.y * v.y;
    }
    ss_h = block_sum_256(ss_h, sh);
    const float inv_h = rsqrtf(ss_h / (float)D + eps);
    float2* hc0 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)m * (2 * D)) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(hf2 + idx);
        const float2 w = __ldg(hw2 + idx);
        v.x = v.x * inv_h * w.x;
        v.y = v.y * inv_h * w.y;
        if (fp16_round) { v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y); }
        if (hc0) hc0[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8_2 + (size_t)b * 8,
            ds4_out + (size_t)m * nb2 + b,
            lane, hi
        );
    }

    const int tok = ids[m];
    const uint8_t* erow = embed_w_s8k + (size_t)tok * (size_t)(D >> 8) * 262;
    const float2* ew2 = reinterpret_cast<const float2*>(hc_embed_norm);
    float ss_e = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float vx = ops_decode_s8k_elem(erow, i * 2);
        const float vy = ops_decode_s8k_elem(erow, i * 2 + 1);
        ss_e += vx * vx + vy * vy;
    }
    ss_e = block_sum_256(ss_e, sh);
    const float inv_e = rsqrtf(ss_e / (float)D + eps);
    float2* hc1 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)m * (2 * D) + D) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float vx = ops_decode_s8k_elem(erow, idx * 2);
        float vy = ops_decode_s8k_elem(erow, idx * 2 + 1);
        const float2 w = __ldg(ew2 + idx);
        vx = vx * inv_e * w.x;
        vy = vy * inv_e * w.y;
        if (fp16_round) { vx = round_f16_f32(vx); vy = round_f16_f32(vy); }
        if (hc1) hc1[idx] = make_float2(vx, vy);
        ops_quantize_q8_1_warp_p(
            vx, vy,
            q12_out + (size_t)m * k8_2 + (size_t)(nb + b) * 8,
            ds4_out + (size_t)m * nb2 + (nb + b),
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_hcorr_conf(
    const float* __restrict__ hf_base,
    int hf_row_stride,
    int hf_row_off,
    const float* __restrict__ delta,
    const float* __restrict__ conf_w,
    const float* __restrict__ conf_b,
    float* __restrict__ hcorr_out,
    float* __restrict__ conf_out,
    int D,
    int M,
    int compute_conf
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const float* hf_row = hf_base + (size_t)(m * hf_row_stride + hf_row_off) * D;
    const float* del_row = delta + (size_t)m * D;
    float* dst_row = hcorr_out + (size_t)m * D;
    float dot = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = __ldg(hf_row + d) + __ldg(del_row + d);
        dst_row[d] = v;
        if (compute_conf) {
            dot = fmaf(v, __ldg(conf_w + d), dot);
        }
    }
    if (compute_conf) {
        dot = block_sum_256(dot, sh);
        if (tid == 0) {
            conf_out[m] = sigmoidf_(dot + conf_b[0]);
        }
    }
}

