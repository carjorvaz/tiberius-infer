extern "C" __global__ void k_swiglu_unclamped_f32(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ out,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float gv = g[i];
    out[i] = (gv / (1.0f + expf(-gv))) * u[i];
}

extern "C" __global__ void k_swiglu_clamp_div_sq_f32(
    const float* __restrict__ g,
    const float* __restrict__ u,
    const uint16_t* __restrict__ sq_fp16,
    float* __restrict__ out,
    int n,
    int d_mod,
    float limit
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float gv = g[i];
    float si = fminf(__fdiv_rn(gv, 1.0f + expf_poly_cpu(-gv)), limit);
    float uv = fmaxf(-limit, fminf(limit, u[i]));
    float sq = fp16_bits_to_f32(sq_fp16[i % d_mod]);
    out[i] = __fdiv_rn(si * uv, sq);
}

extern "C" __global__ __launch_bounds__(256) void k_router_topk16_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ idx_out,
    float* __restrict__ w_out,
    int E,
    int K,
    float scale,
    int M
) {
    int m = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (m >= M) return;
    const float* lg = logits + (size_t)m * E;

    if (E <= 512 && K <= 16) {
        if (tid >= 32) return;
        float ls[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            int idx = r * 32 + tid;
            if (idx < E) {
                float p = sigmoidf_(__ldg(lg + idx));
                ls[r] = p + __ldg(bias + idx);
            } else {
                ls[r] = -3.0e38f;
            }
        }
        int my_i = 0;
        float my_p = 0.0f;
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = ls[0];
            int bi = tid;
#pragma unroll
            for (int r = 1; r < 16; ++r) {
                if (ls[r] > bv) {
                    bv = ls[r];
                    bi = r * 32 + tid;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if ((unsigned)bi >= (unsigned)E) bi = 0;
            int owner = bi & 31;
            int slot = bi >> 5;
            if (tid == owner) {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if (r == slot) {
                        ls[r] = -3.0e38f;
                    }
                }
            }
            float win_p = sigmoidf_(__ldg(lg + bi));
            sum += win_p;
            if (tid == k) {
                my_i = bi;
                my_p = win_p;
            }
        }
        if (tid < K) {
            float inv = scale / (sum + 1e-20f);
            idx_out[(size_t)m * K + tid] = my_i;
            w_out[(size_t)m * K + tid] = my_p * inv;
        }
        return;
    }

    __shared__ float sp[512];
    __shared__ float ss[512];
    __shared__ float rv[8];
    __shared__ int ri[8];
    __shared__ int chosen[16];

    for (int e = tid; e < E; e += 256) {
        float p = sigmoidf_(lg[e]);
        sp[e] = p;
        ss[e] = p + bias[e];
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        for (int e = tid; e < E; e += 256) {
            float v = ss[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        int wv = tid >> 5;
        if ((tid & 31) == 0) {
            rv[wv] = bv;
            ri[wv] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float b2 = rv[0];
            int i2 = ri[0];
            for (int q = 1; q < 8; ++q) {
                if (rv[q] > b2 || (rv[q] == b2 && ri[q] < i2)) {
                    b2 = rv[q];
                    i2 = ri[q];
                }
            }
            if ((unsigned)i2 >= (unsigned)E) i2 = 0;
            chosen[k] = i2;
            ss[i2] = -3.0e38f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sp[chosen[k]];
        float inv = scale / (sum + 1e-20f);
        for (int k = 0; k < K; ++k) {
            idx_out[(size_t)m * K + k] = chosen[k];
            w_out[(size_t)m * K + k] = sp[chosen[k]] * inv;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_gpu_expert_accumulate_f32(
    const float* __restrict__ y_pairs,
    const int32_t* __restrict__ pos_of,
    const float* __restrict__ weights,
    const float* __restrict__ cpu_add_opt,
    float* __restrict__ z_out,
    int M,
    int top_k,
    int D
) {
    int m = (int)blockIdx.x;
    int d = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (m >= M || d >= D) return;

    float acc = cpu_add_opt ? cpu_add_opt[(size_t)m * D + d] : 0.0f;
    for (int s = 0; s < top_k; ++s) {
        int p = pos_of[(size_t)m * top_k + s];
        if (p >= 0) {
            acc += weights[(size_t)m * top_k + s] * y_pairs[(size_t)p * D + d];
        }
    }
    z_out[(size_t)m * D + d] = acc;
}

extern "C" __global__ __launch_bounds__(256) void k_argmax_f32(
    const float* __restrict__ logits,
    int V,
    int M,
    int32_t* __restrict__ out_ids
) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (size_t)m * V;

    float bv = -3.0e38f;
    int bi = 0;
    for (int i = (int)threadIdx.x; i < V; i += 256) {
        float v = row[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = bv;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b2 = sv[0];
        int i2 = si[0];
        for (int q = 1; q < 8; ++q) {
            if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) {
                b2 = sv[q];
                i2 = si[q];
            }
        }
        out_ids[m] = i2;
    }
}

extern "C" __global__ __launch_bounds__(256) void k_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ dst,
    int M_out,
    int D
) {
    int r = (int)blockIdx.x;
    int d = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (r >= M_out || d >= D) return;
    int tok = tok_idx[r];
    dst[(size_t)r * D + d] = src[(size_t)tok * D + d];
}

extern "C" __global__ __launch_bounds__(256) void k_mla_pack_q_rope_f16(
    float* __restrict__ qa_f32,
    const float* __restrict__ q_b,
    const int32_t* __restrict__ pos_arr,
    uint16_t* __restrict__ q_f16_hm,
    int M,
    int NH,
    float theta,
    int fp16_round
) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    float* qa_h = qa_f32 + ((size_t)m * NH + h) * 576;
    uint16_t* dst = q_f16_hm ? (q_f16_hm + ((size_t)h * M + m) * 576) : nullptr;
    if (dst) {
        float q0 = qa_h[tid];
        float q1 = qa_h[256 + tid];
        dst[tid] = __half_as_ushort(__float2half(fp16_round ? round_f16_f32(q0) : q0));
        dst[256 + tid] = __half_as_ushort(__float2half(fp16_round ? round_f16_f32(q1) : q1));
    }

    if (tid < 32) {
        const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
        float v0 = qb_h[192 + 2 * tid];
        float v1 = qb_h[192 + 2 * tid + 1];
        float r0 = v0 * cs - v1 * sn;
        float r1 = v0 * sn + v1 * cs;
        qa_h[512 + 2 * tid] = fp16_round ? round_f16_f32(r0) : r0;
        qa_h[512 + 2 * tid + 1] = fp16_round ? round_f16_f32(r1) : r1;
        if (dst) {
            dst[512 + 2 * tid] = __half_as_ushort(__float2half(r0));
            dst[512 + 2 * tid + 1] = __half_as_ushort(__float2half(r1));
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_mla_init_state_f32(
    const float* __restrict__ sinks,
    float* __restrict__ m_state,
    float* __restrict__ l_state,
    float* __restrict__ ctx,
    int NH,
    int M
) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;
    if (tid == 0) {
        m_state[(size_t)h * M + m] = sinks[h];
        l_state[(size_t)h * M + m] = 1.0f;
    }
    float* dst = ctx + ((size_t)m * NH + h) * 512;
    dst[tid] = 0.0f;
    dst[256 + tid] = 0.0f;
}

extern "C" __global__ __launch_bounds__(256) void k_kv_gather_f16(
    const uint8_t* __restrict__ cache,
    uint16_t* __restrict__ k_tile_f16,
    const int32_t* __restrict__ block_table,
    const uint8_t* __restrict__ stage_opt,
    int stage_p0,
    int swa_ring,
    int max_blocks,
    int block_size,
    int is_swa,
    int window,
    int kv_q8,
    int tile_start,
    int k_len
) {
    int j = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (j >= k_len) return;
    int kp = tile_start + j;
    const uint8_t* row;
    if (is_swa && stage_opt != nullptr && kp >= stage_p0) {
        size_t rb = kv_q8 ? 656 : 1152;
        row = stage_opt + (size_t)(kp - stage_p0) * rb;
    } else {
        const int wmask = window - 1;
        const bool wpow2 = (window > 0) && ((window & wmask) == 0);
        const int bmask = block_size - 1;
        const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
        const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
        int slot = is_swa
            ? (swa_ring * window + (wpow2 ? (kp & wmask) : (kp % window)))
            : (bpow2
                ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size)));
        size_t rb = kv_q8 ? 656 : 1152;
        row = cache + (size_t)slot * rb;
    }

    uint16_t* dst = k_tile_f16 + (size_t)j * 576;
    if (kv_q8) {
        if (tid < 64) {
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(row) + tid);
            const uint32_t q4_hi = __ldg(reinterpret_cast<const uint32_t*>(row) + 64 + tid);
            const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(row + 512);
            const float sc0 = fp16_bits_to_f32(__ldg(sc16 + (tid >> 4)));
            const float sc1 = fp16_bits_to_f32(__ldg(sc16 + 4 + (tid >> 4)));
            const __half2 h0 = __floats2half2_rn((float)(int8_t)(q4 & 0xFFu) * sc0, (float)(int8_t)((q4 >> 8) & 0xFFu) * sc0);
            const __half2 h1 = __floats2half2_rn((float)(int8_t)((q4 >> 16) & 0xFFu) * sc0, (float)(int8_t)(q4 >> 24) * sc0);
            const __half2 h2 = __floats2half2_rn((float)(int8_t)(q4_hi & 0xFFu) * sc1, (float)(int8_t)((q4_hi >> 8) & 0xFFu) * sc1);
            const __half2 h3 = __floats2half2_rn((float)(int8_t)((q4_hi >> 16) & 0xFFu) * sc1, (float)(int8_t)(q4_hi >> 24) * sc1);
            reinterpret_cast<uint2*>(dst)[tid] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
            );
            reinterpret_cast<uint2*>(dst)[64 + tid] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)
            );
        } else if (tid < 96) {
            const int t2 = tid - 64;
            reinterpret_cast<uint32_t*>(dst + 512)[t2] =
                __ldg(reinterpret_cast<const uint32_t*>(row + 528) + t2);
        }
    } else {
        if (tid < 64) {
            reinterpret_cast<uint4*>(dst)[tid] = __ldg(reinterpret_cast<const uint4*>(row) + tid);
        } else if (tid < 72) {
            const int t4 = tid - 64;
            reinterpret_cast<uint4*>(dst + 512)[t4] =
                __ldg(reinterpret_cast<const uint4*>(row + 1024) + t4);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_swa_commit_stage(
    const uint8_t* __restrict__ stage,
    uint8_t* __restrict__ swa_kv,
    const int32_t* __restrict__ phys_swa,
    int sub_m,
    int slot_bytes
) {
    int r = (int)blockIdx.x;
    if (r >= sub_m) return;
    const uint8_t* src = stage + (size_t)r * slot_bytes;
    uint8_t* dst = swa_kv + (size_t)phys_swa[r] * slot_bytes;
    for (int i = (int)threadIdx.x; i < slot_bytes; i += 256) {
        dst[i] = src[i];
    }
}

extern "C" __global__ __launch_bounds__(256) void k_zero_f32(
    float* __restrict__ dst,
    int n
) {
    int i = (int)(blockIdx.x * 256 + threadIdx.x);
    if (i < n) dst[i] = 0.0f;
}

extern "C" __global__ __launch_bounds__(256) void k_expert_scatter_add_f32(
    const float* __restrict__ y_exp,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ z_out,
    int mg,
    int D
) {
    int r = (int)blockIdx.x;
    int d = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (r >= mg || d >= D) return;
    int tok = tok_idx[r];
    z_out[(size_t)tok * D + d] += tok_w[r] * y_exp[(size_t)r * D + d];
}

extern "C" __global__ __launch_bounds__(256) void k_mla_tile_softmax_f32_f16(
    const float* __restrict__ s_tile,
    uint16_t* __restrict__ p_tile,
    float* __restrict__ m_state,
    float* __restrict__ l_state,
    float* __restrict__ tile_corr,
    int h0,
    int hc,
    int M,
    int k_len,
    int tile_start,
    int p0,
    int is_swa,
    int window
) {
    __shared__ float sh[8];
    __shared__ float s_nm;
    int h_rel = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h_rel >= hc || m >= M) return;

    int h = h0 + h_rel;
    int q_pos = p0 + m;
    size_t row_off = ((size_t)h_rel * M + m) * k_len;
    const float* s_row = s_tile + row_off;
    uint16_t* p_row = p_tile + row_off;

    int j_lo = is_swa ? max(0, q_pos + 1 - window - tile_start) : 0;
    int j_hi = min(k_len, q_pos - tile_start + 1);

    if (j_lo >= j_hi) {
        if (tid == 0) tile_corr[(size_t)h_rel * M + m] = 1.0f;
        if ((k_len & 3) == 0 && (row_off & 3u) == 0u) {
            uint2* p2 = reinterpret_cast<uint2*>(p_row);
            int k4 = k_len >> 2;
            uint2 z2 = make_uint2(0u, 0u);
            for (int j4 = tid; j4 < k4; j4 += 256) p2[j4] = z2;
        } else {
            for (int j = tid; j < k_len; j += 256) p_row[j] = 0u;
        }
        return;
    }

    const bool full_v4 = (j_lo == 0) && (j_hi == k_len) && ((k_len & 3) == 0) && ((row_off & 3u) == 0u);
    float tmax = -3.0e38f;
    if (full_v4) {
        const float4* s4 = reinterpret_cast<const float4*>(s_row);
        int k4 = k_len >> 2;
        for (int j4 = tid; j4 < k4; j4 += 256) {
            float4 v = __ldg(s4 + j4);
            tmax = fmaxf(tmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int j = j_lo + tid; j < j_hi; j += 256) {
            tmax = fmaxf(tmax, __ldg(s_row + j));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, o));
    }
    if ((tid & 31) == 0) sh[tid >> 5] = tmax;
    __syncthreads();
    if (tid == 0) {
        float bm = sh[0];
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, sh[w]);
        s_nm = bm;
    }
    __syncthreads();

    float row_tmax = s_nm;
    if (row_tmax <= -1.0e37f) {
        if (tid == 0) tile_corr[(size_t)h_rel * M + m] = 1.0f;
        for (int j = tid; j < k_len; j += 256) p_row[j] = 0u;
        return;
    }

    float old_m = m_state[(size_t)h * M + m];
    float nm = fmaxf(old_m, row_tmax);
    float lsum = 0.0f;
    if (full_v4) {
        const float4* s4 = reinterpret_cast<const float4*>(s_row);
        uint2* p2 = reinterpret_cast<uint2*>(p_row);
        int k4 = k_len >> 2;
        for (int j4 = tid; j4 < k4; j4 += 256) {
            float4 v = __ldg(s4 + j4);
            float e0 = expf(v.x - nm);
            float e1 = expf(v.y - nm);
            float e2 = expf(v.z - nm);
            float e3 = expf(v.w - nm);
            lsum += (e0 + e1) + (e2 + e3);
            __half2 h0 = __floats2half2_rn(e0, e1);
            __half2 h1 = __floats2half2_rn(e2, e3);
            uint2 out;
            out.x = *reinterpret_cast<const uint32_t*>(&h0);
            out.y = *reinterpret_cast<const uint32_t*>(&h1);
            p2[j4] = out;
        }
    } else {
        for (int j = tid; j < k_len; j += 256) {
            if (j >= j_lo && j < j_hi) {
                float p = expf(__ldg(s_row + j) - nm);
                lsum += p;
                p_row[j] = __half_as_ushort(__float2half(p));
            } else {
                p_row[j] = 0u;
            }
        }
    }
    float tile_l = block_sum_256(lsum, sh);
    if (tid == 0) {
        float corr = expf(old_m - nm);
        m_state[(size_t)h * M + m] = nm;
        l_state[(size_t)h * M + m] = l_state[(size_t)h * M + m] * corr + tile_l;
        tile_corr[(size_t)h_rel * M + m] = corr;
    }
}

extern "C" __global__ __launch_bounds__(256) void k_mla_accum_ctx_tile_f32(
    float* __restrict__ ctx,
    const float* __restrict__ ctx_tile,
    const float* __restrict__ tile_corr,
    int h0,
    int hc,
    int NH,
    int M
) {
    int h_rel = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h_rel >= hc || m >= M) return;

    float corr = tile_corr[(size_t)h_rel * M + m];
    float2* dst2 = reinterpret_cast<float2*>(ctx + ((size_t)m * NH + (h0 + h_rel)) * 512);
    const float2* src2 = reinterpret_cast<const float2*>(ctx_tile + ((size_t)h_rel * M + m) * 512);
    float2 d = dst2[tid];
    float2 s = __ldg(src2 + tid);
    d.x = d.x * corr + s.x;
    d.y = d.y * corr + s.y;
    dst2[tid] = d;
}

extern "C" __global__ __launch_bounds__(256) void k_mla_finalize_ctx_f16(
    const float* __restrict__ ctx,
    const float* __restrict__ l_state,
    uint16_t* __restrict__ ctx_f16,
    int NH,
    int M,
    int fp16_round
) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    float inv_l = 1.0f / l_state[(size_t)h * M + m];
    size_t off = ((size_t)m * NH + h) * 512;
    float2 c = __ldg(reinterpret_cast<const float2*>(ctx + off) + tid);
    float c0 = c.x * inv_l;
    float c1 = c.y * inv_l;
    if (fp16_round) {
        c0 = round_f16_f32(c0);
        c1 = round_f16_f32(c1);
    }
    reinterpret_cast<__half2*>(ctx_f16 + off)[tid] = __floats2half2_rn(c0, c1);
}

extern "C" __global__ __launch_bounds__(256) void k_mul_sigmoid_gate_f32(
    float* __restrict__ o_out,
    const float* __restrict__ gate,
    int n,
    int fp16_round
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float val = o_out[i] * sigmoidf_(gate[i]);
    o_out[i] = fp16_round ? round_f16_f32(val) : val;
}

extern "C" __global__ __launch_bounds__(256) void k_embed_s8k_f32(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int M,
    int HID
) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tok = ids[m];
    int n_sb = HID >> 8;
    const uint8_t* row = W + (size_t)tok * n_sb * 262;
    float* dst = out + (size_t)m * HID;
    for (int d = (int)threadIdx.x; d < HID; d += 256) {
        int sb = d >> 8;
        int i = d & 255;
        int g = i >> 6;
        const uint8_t* blk = row + sb * 262;
        uint16_t hb = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float eff = fp16_bits_to_f32(hb) * ((float)blk[2 + g] / 255.0f);
        dst[d] = (float)(int8_t)blk[6 + i] * eff;
    }
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_mtp_add_f32(
    float* __restrict__ dst_row,
    const float* __restrict__ gate,
    const float* __restrict__ delta,
    int D
) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    dst_row[d] += gate[d] * delta[d];
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_rms_resid_f32(
    float* __restrict__ x,
    const float* __restrict__ o,
    const float* __restrict__ norm_w,
    int D,
    int M,
    float eps,
    int fp16_round
) {
    __shared__ float sh[8];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    const float* orow = o + (size_t)m * D;
    float* xrow = x + (size_t)m * D;
    float ss = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += 256) {
        float v = orow[d];
        ss += v * v;
    }
    ss = block_sum_256(ss, sh);
    float inv = rsqrtf(ss / (float)D + eps);
    for (int d = (int)threadIdx.x; d < D; d += 256) {
        float v = orow[d] * inv * norm_w[d];
        xrow[d] += fp16_round ? round_f16_f32(v) : v;
    }
}

extern "C" __global__ __launch_bounds__(256) void k_add_vec_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    dst[i] += src[i];
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_conf_score_f32(
    const float* __restrict__ h_corr,
    const float* __restrict__ proj_w,
    const float* __restrict__ proj_b,
    float* __restrict__ out_conf,
    int D
) {
    __shared__ float sh[8];
    float dot = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += 256) {
        dot += h_corr[d] * proj_w[d];
    }
    dot = block_sum_256(dot, sh);
    if (threadIdx.x == 0) {
        out_conf[0] = sigmoidf_(dot + proj_b[0]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_paged_attn_f32(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ ctx,
    const int32_t* __restrict__ block_table,
    int block_size,
    const int32_t* __restrict__ anchor_pos_ptr,
    int kv_q8,
    int fp16_round,
    int NH,
    int B
) {
    __shared__ float wm[8];
    __shared__ float wl[8];
    __shared__ float we[8];
    __shared__ float wacc[8][256];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= B) return;

    int warp = tid >> 5;
    int lane = tid & 31;
    int anchor_pos = anchor_pos_ptr[0];
    int pos = anchor_pos + m;

    const float* qrow = qa + ((size_t)m * NH + h) * 576;
    const float4* q4 = reinterpret_cast<const float4*>(qrow + lane * 16);
    float4 qv0 = __ldg(q4);
    float4 qv1 = __ldg(q4 + 1);
    float4 qv2 = __ldg(q4 + 2);
    float4 qv3 = __ldg(q4 + 3);
    float2 qp = __ldg(reinterpret_cast<const float2*>(qrow + 512) + lane);

    float max_s = (warp == 0) ? sinks[h] : -3.0e38f;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

    const float scale = 0.0625f;
    const int sc_idx = lane >> 2;
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;

    if (kv_q8) {
        for (int kp = warp; kp <= pos; kp += 8) {
            const uint8_t* src_cache = (kp < anchor_pos) ? target_cache : draft_cache;
            int slot = (kp < anchor_pos)
                ? (bpow2
                    ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size)))
                : (kp - anchor_pos);
            const uint8_t* row = src_cache + (size_t)slot * 656;
            int4 raw = __ldg(reinterpret_cast<const int4*>(row) + lane);
            float sc = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row + 512) + sc_idx));
            float2 kp2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(row + 528) + lane));

            float pd_q = dot4_i8_f32(raw.x, qv0.x, qv0.y, qv0.z, qv0.w)
                       + dot4_i8_f32(raw.y, qv1.x, qv1.y, qv1.z, qv1.w)
                       + dot4_i8_f32(raw.z, qv2.x, qv2.y, qv2.z, qv2.w)
                       + dot4_i8_f32(raw.w, qv3.x, qv3.y, qv3.z, qv3.w);
            float pd = pd_q * sc + qp.x * kp2.x + qp.y * kp2.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) pd += __shfl_xor_sync(0xFFFFFFFFu, pd, o);

            float s = pd * scale;
            float nm = fmaxf(max_s, s);
            float corr = (l > 0.0f) ? expf(max_s - nm) : 0.0f;
            float w = expf(s - nm);
            l = l * corr + w;
            max_s = nm;
            float ws = w * sc;
            acc4_i8_f32(raw.x, corr, ws, acc[0], acc[1], acc[2], acc[3]);
            acc4_i8_f32(raw.y, corr, ws, acc[4], acc[5], acc[6], acc[7]);
            acc4_i8_f32(raw.z, corr, ws, acc[8], acc[9], acc[10], acc[11]);
            acc4_i8_f32(raw.w, corr, ws, acc[12], acc[13], acc[14], acc[15]);
        }
    } else {
        for (int kp = warp; kp <= pos; kp += 8) {
            const uint8_t* src_cache = (kp < anchor_pos) ? target_cache : draft_cache;
            int slot = (kp < anchor_pos)
                ? (bpow2
                    ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size)))
                : (kp - anchor_pos);
            const uint8_t* row = src_cache + (size_t)slot * 1152;
            const uint4* r4 = reinterpret_cast<const uint4*>(row);
            uint4 h0 = __ldg(r4 + lane * 2);
            uint4 h1 = __ldg(r4 + lane * 2 + 1);
            float2 kp2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(row + 1024) + lane));

            float pd = qp.x * kp2.x + qp.y * kp2.y
                     + dot2_h2_f32(h0.x, qv0.x, qv0.y) + dot2_h2_f32(h0.y, qv0.z, qv0.w)
                     + dot2_h2_f32(h0.z, qv1.x, qv1.y) + dot2_h2_f32(h0.w, qv1.z, qv1.w)
                     + dot2_h2_f32(h1.x, qv2.x, qv2.y) + dot2_h2_f32(h1.y, qv2.z, qv2.w)
                     + dot2_h2_f32(h1.z, qv3.x, qv3.y) + dot2_h2_f32(h1.w, qv3.z, qv3.w);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) pd += __shfl_xor_sync(0xFFFFFFFFu, pd, o);

            float s = pd * scale;
            float nm = fmaxf(max_s, s);
            float corr = (l > 0.0f) ? expf(max_s - nm) : 0.0f;
            float w = expf(s - nm);
            l = l * corr + w;
            max_s = nm;
            acc2_h2_f32(h0.x, corr, w, acc[0], acc[1]);
            acc2_h2_f32(h0.y, corr, w, acc[2], acc[3]);
            acc2_h2_f32(h0.z, corr, w, acc[4], acc[5]);
            acc2_h2_f32(h0.w, corr, w, acc[6], acc[7]);
            acc2_h2_f32(h1.x, corr, w, acc[8], acc[9]);
            acc2_h2_f32(h1.y, corr, w, acc[10], acc[11]);
            acc2_h2_f32(h1.z, corr, w, acc[12], acc[13]);
            acc2_h2_f32(h1.w, corr, w, acc[14], acc[15]);
        }
    }

    if (lane == 0) {
        wm[warp] = max_s;
        wl[warp] = l;
    }
    if (lane < 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r) wacc[warp][lane * 16 + r] = acc[r];
    }
    __syncthreads();

    if (tid == 0) {
        float gm = wm[0];
        for (int w = 1; w < 8; ++w) {
            if (wl[w] > 0.0f) gm = fmaxf(gm, wm[w]);
        }
        float gl = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float e = (wl[w] > 0.0f) ? expf(wm[w] - gm) : 0.0f;
            we[w] = e;
            gl += wl[w] * e;
        }
        float inv_gl = 1.0f / gl;
        for (int w = 0; w < 8; ++w) we[w] *= inv_gl;
    }
    __syncthreads();

    float sum0 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum0 += wacc[w][tid] * we[w];
    float* dst = ctx + ((size_t)m * NH + h) * 512;
    dst[tid] = fp16_round ? round_f16_f32(sum0) : sum0;
    __syncthreads();

    if (lane >= 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r) wacc[warp][(lane - 16) * 16 + r] = acc[r];
    }
    __syncthreads();

    float sum1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum1 += wacc[w][tid] * we[w];
    dst[256 + tid] = fp16_round ? round_f16_f32(sum1) : sum1;
}

extern "C" __global__ __launch_bounds__(256) void k_swa_snapshot_slots(
    const uint8_t* __restrict__ swa_kv,
    uint8_t* __restrict__ backup,
    const int32_t* __restrict__ swa_slots,
    int n_layers,
    int n_slots,
    size_t layer_stride,
    int slot_bytes
) {
    int l = (int)blockIdx.x;
    int s = (int)blockIdx.y;
    if (l >= n_layers || s >= n_slots) return;
    int slot = swa_slots[s];
    const uint8_t* src = swa_kv + (size_t)l * layer_stride + (size_t)slot * slot_bytes;
    uint8_t* dst = backup + ((size_t)l * n_slots + s) * slot_bytes;
    for (int i = (int)threadIdx.x; i < slot_bytes; i += 256) {
        dst[i] = src[i];
    }
}

extern "C" __global__ __launch_bounds__(256) void k_swa_restore_slots(
    uint8_t* __restrict__ swa_kv,
    const uint8_t* __restrict__ backup,
    const int32_t* __restrict__ swa_slots,
    int n_layers,
    int start_slot,
    int n_slots,
    size_t layer_stride,
    int slot_bytes
) {
    int l = (int)blockIdx.x;
    int s = start_slot + (int)blockIdx.y;
    if (l >= n_layers || s >= n_slots) return;
    int slot = swa_slots[s];
    const uint8_t* src = backup + ((size_t)l * n_slots + s) * slot_bytes;
    uint8_t* dst = swa_kv + (size_t)l * layer_stride + (size_t)slot * slot_bytes;
    for (int i = (int)threadIdx.x; i < slot_bytes; i += 256) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ uint32_t f32_to_ord(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        u = 0xFF7FFFFFu;
    }
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ void hist_add_ord(
    uint32_t* hist,
    uint32_t ord,
    uint32_t prefix,
    uint32_t prefix_mask,
    int shift,
    uint32_t bin_mask,
    int lane
) {
    if ((ord & prefix_mask) == prefix) {
        uint32_t b = (ord >> shift) & bin_mask;
        uint32_t active = __activemask();
        uint32_t match = __match_any_sync(active, b);
        if (lane == (__ffs(match) - 1)) {
            atomicAdd(&hist[b], (uint32_t)__popc(match));
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_topn_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int V,
    int K,
    int N
) {
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t coarse[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_done;
    int k = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    if (k >= K || N <= 0 || V <= 0) return;

    const float* row = logits + (size_t)k * V;
    int target_n = min(N, V);
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)target_n;
        s_done = 0u;
    }
    __syncthreads();

    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    uint32_t prefix_mask = 0u;
    for (int pass = 0; pass < 3; ++pass) {
        if (s_done) break;
        int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        int nbins = (pass < 2) ? 2048 : 1024;
        uint32_t bin_mask = (uint32_t)(nbins - 1);
        uint32_t prefix = s_prefix;
        uint32_t rem = s_rem;
        for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
        __syncthreads();

        if (use_v4) {
            for (int i4 = tid; i4 < V4; i4 += 256) {
                float4 v = __ldg(row4 + i4);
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
        int base = tid * 8;
        if (base < nbins) {
#pragma unroll
            for (int r = 0; r < 8; ++r) cs += hist[base + r];
        }
        coarse[tid] = cs;
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int n_coarse = nbins >> 3;
            int cut = 0;
            uint32_t cut_c = 0u;
            for (int cb = n_coarse - 1; cb >= 0; --cb) {
                uint32_t cc = coarse[cb];
                if (acc + cc >= rem) {
                    for (int r = 7; r >= 0; --r) {
                        int b = cb * 8 + r;
                        uint32_t c = hist[b];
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

    uint32_t cutoff = s_prefix;
    uint32_t exact_ge = s_done;
    if (tid == 0) s_count = 0u;
    __syncthreads();

    int32_t* dst = out_ids + (size_t)k * N;
    if (exact_ge) {
        if (use_v4) {
            for (int i4 = tid; i4 < V4; i4 += 256) {
                float4 v = __ldg(row4 + i4);
                int b = i4 * 4;
                if (f32_to_ord(v.x) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = b;
                }
                if (f32_to_ord(v.y) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = b + 1;
                }
                if (f32_to_ord(v.z) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = b + 2;
                }
                if (f32_to_ord(v.w) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = b + 3;
                }
            }
        } else {
            for (int i = tid; i < V; i += 256) {
                if (f32_to_ord(__ldg(row + i)) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = i;
                }
            }
        }
        return;
    }

    if (use_v4) {
        for (int i4 = tid; i4 < V4; i4 += 256) {
            float4 v = __ldg(row4 + i4);
            int b = i4 * 4;
            if (f32_to_ord(v.x) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = b;
            }
            if (f32_to_ord(v.y) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = b + 1;
            }
            if (f32_to_ord(v.z) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = b + 2;
            }
            if (f32_to_ord(v.w) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = b + 3;
            }
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            if (f32_to_ord(__ldg(row + i)) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = i;
            }
        }
    }
    __syncthreads();

    if (s_count < (uint32_t)target_n) {
        for (int i = tid; i < V; i += 256) {
            if (s_count >= (uint32_t)target_n) break;
            if (f32_to_ord(__ldg(row + i)) == cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = i;
            }
        }
    }
}

template <int CODE_ID>
__device__ __forceinline__ float dfly_cand_dot_sk(
    const uint8_t* __restrict__ W,
    const float* sx,
    int tok,
    int n_sb,
    int lane
) {
    const int sb_bytes = (CODE_ID == 3) ? 102
                       : (CODE_ID == 4) ? 134
                       : (CODE_ID == 5) ? 166
                       : (CODE_ID == 6) ? 198
                       : 262;
    const int g = lane >> 3;
    const int sub = lane & 7;
    const int d0 = g * 64 + sub * 4;
    const int d1 = d0 + 32;
    const uint8_t* row = W + (size_t)tok * n_sb * sb_bytes;
    float acc = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row + (size_t)s * sb_bytes;
        float base_d = 0.0f;
        uint32_t sc4 = 0u;
        if (lane == 0) {
            uint16_t dh = *reinterpret_cast<const uint16_t*>(blk);
            base_d = fp16_bits_to_f32(dh) * (1.0f / 255.0f);
            sc4 = (uint32_t)blk[2]
                | ((uint32_t)blk[3] << 8)
                | ((uint32_t)blk[4] << 16)
                | ((uint32_t)blk[5] << 24);
        }
        base_d = __shfl_sync(0xFFFFFFFFu, base_d, 0);
        sc4 = __shfl_sync(0xFFFFFFFFu, sc4, 0);
        float eff = base_d * (float)((sc4 >> (g * 8)) & 0xFFu);
        float4 w0 = sk_load_4_f32<CODE_ID>(blk, d0);
        float4 w1 = sk_load_4_f32<CODE_ID>(blk, d1);
        const float* sm = sx + s * 256;
        float4 a0 = *reinterpret_cast<const float4*>(sm + d0);
        float4 a1 = *reinterpret_cast<const float4*>(sm + d1);
        acc += (w0.x * a0.x + w0.y * a0.y + w0.z * a0.z + w0.w * a0.w
              + w1.x * a1.x + w1.y * a1.y + w1.z * a1.z + w1.w * a1.w) * eff;
    }
    return acc;
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_cand_score_s8k(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ x,
    float* __restrict__ out_scores,
    int N,
    int HID,
    int code_id
) {
    __shared__ float sx[3072];
    int tid = (int)threadIdx.x;
    if ((HID & 3) == 0 && HID <= 3072) {
        int H4 = HID >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* s4 = reinterpret_cast<float4*>(sx);
        for (int d = tid; d < H4; d += 256) {
            s4[d] = __ldg(x4 + d);
        }
    } else {
        for (int d = tid; d < HID && d < 3072; d += 256) {
            sx[d] = x[d];
        }
    }
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int c_idx = (int)blockIdx.x * 8 + warp;
    if (c_idx >= N) return;

    int tok = cand_ids[c_idx];
    float acc = 0.0f;
    if (code_id == 0) {
        const float* row = reinterpret_cast<const float*>(W) + (size_t)tok * HID;
        for (int d = lane; d < HID; d += 32) {
            acc += __ldg(row + d) * sx[d];
        }
    } else {
        int n_sb = HID >> 8;
        if (code_id == 8) {
            acc = dfly_cand_dot_sk<8>(W, sx, tok, n_sb, lane);
        } else if (code_id == 6) {
            acc = dfly_cand_dot_sk<6>(W, sx, tok, n_sb, lane);
        } else if (code_id == 4) {
            acc = dfly_cand_dot_sk<4>(W, sx, tok, n_sb, lane);
        } else if (code_id == 5) {
            acc = dfly_cand_dot_sk<5>(W, sx, tok, n_sb, lane);
        } else {
            acc = dfly_cand_dot_sk<3>(W, sx, tok, n_sb, lane);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    }
    if (lane == 0) {
        out_scores[c_idx] = acc;
    }
}
