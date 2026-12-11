
__device__ __forceinline__ int ops_dp4a_s32(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* ap = reinterpret_cast<const int8_t*>(&a);
    const int8_t* bp = reinterpret_cast<const int8_t*>(&b);
    return c + (int)ap[0] * (int)bp[0] + (int)ap[1] * (int)bp[1]
             + (int)ap[2] * (int)bp[2] + (int)ap[3] * (int)bp[3];
#endif
}

__device__ __forceinline__ float ops_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (ov > v) v = ov;
    }
    return v;
}

__device__ __forceinline__ int ops_warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void ops_quantize_q8_1_warp_p(
    float v0,
    float v1,
    int4* q12_row,
    float4* ds4_ptr,
    int lane,
    int hi
) {
    float amax = ops_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    float d = __fdiv_rn(amax, 127.0f);
    float inv = (d > 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int qsum = ops_warp_sum_i32(q0 + q1);

    int pair1_lo = (q0 & 0xFF) | ((q1 & 0xFF) << 8);
    int pair1_hi = __shfl_down_sync(0xFFFFFFFFu, pair1_lo, 1);
    int w1_0 = pair1_lo | (pair1_hi << 16);
    int w1_1 = __shfl_down_sync(0xFFFFFFFFu, w1_0, 2);

    float s1 = d * (float)qsum;
    int w2_0 = 0;
    int w2_1 = 0;
    float dr = 0.0f;
    float s_tot = s1;

    if (hi) {
        float r0 = v0 - d * (float)q0;
        float r1 = v1 - d * (float)q1;
        float rmax = ops_warp_max(fmaxf(fabsf(r0), fabsf(r1)));
        dr = __fdiv_rn(rmax, 127.0f);
        float invr = (dr > 0.0f) ? __fdiv_rn(1.0f, dr) : 0.0f;
        int rq0 = max(-127, min(127, __float2int_rn(r0 * invr)));
        int rq1 = max(-127, min(127, __float2int_rn(r1 * invr)));
        int rsum = ops_warp_sum_i32(rq0 + rq1);
        int pair2_lo = (rq0 & 0xFF) | ((rq1 & 0xFF) << 8);
        int pair2_hi = __shfl_down_sync(0xFFFFFFFFu, pair2_lo, 1);
        w2_0 = pair2_lo | (pair2_hi << 16);
        w2_1 = __shfl_down_sync(0xFFFFFFFFu, w2_0, 2);
        s_tot = s1 + dr * (float)rsum;
    }

    if ((lane & 3) == 0) {
        q12_row[lane >> 2] = make_int4(w1_0, w1_1, w2_0, w2_1);
    }
    if (lane == 0) {
        *ds4_ptr = make_float4(d, dr, s_tot, 0.0f);
    }
}

__device__ __forceinline__ uint32_t ops_pack_f32x2_to_h2_u32(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t ops_pack_h16x2_to_u32(__half a, __half b) {
    return ((uint32_t)__half_as_ushort(a)) | (((uint32_t)__half_as_ushort(b)) << 16);
}

__device__ __forceinline__ void ops_load_kv_slot_to_smem(
    __half* dst_row,
    const uint8_t* __restrict__ row,
    int kv_q8,
    int lane
) {
    if (kv_q8) {
        const int4 raw = __ldg(reinterpret_cast<const int4*>(row) + lane);
        const float sc = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row + 512) + (lane >> 2)));
        uint4* d4 = reinterpret_cast<uint4*>(dst_row);
        d4[lane * 2] = ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(raw.x & 0xFF) * sc,
            (float)(int8_t)((raw.x >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.x >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.x >> 24) * sc,
            (float)(int8_t)(raw.y & 0xFF) * sc,
            (float)(int8_t)((raw.y >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.y >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.y >> 24) * sc
        );
        d4[lane * 2 + 1] = ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(raw.z & 0xFF) * sc,
            (float)(int8_t)((raw.z >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.z >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.z >> 24) * sc,
            (float)(int8_t)(raw.w & 0xFF) * sc,
            (float)(int8_t)((raw.w >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.w >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.w >> 24) * sc
        );
        reinterpret_cast<uint32_t*>(dst_row + 512)[lane] =
            __ldg(reinterpret_cast<const uint32_t*>(row + 528) + lane);
    } else {
        const uint4* s4 = reinterpret_cast<const uint4*>(row);
        uint4* d4 = reinterpret_cast<uint4*>(dst_row);
        d4[lane * 2] = __ldg(s4 + lane * 2);
        d4[lane * 2 + 1] = __ldg(s4 + lane * 2 + 1);
        reinterpret_cast<uint32_t*>(dst_row + 512)[lane] =
            __ldg(reinterpret_cast<const uint32_t*>(row + 1024) + lane);
    }
}

__device__ __forceinline__ void ops_zero_kv_smem_row(__half* dst_row, int lane) {
    uint4* d4 = reinterpret_cast<uint4*>(dst_row);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    d4[lane * 2] = z;
    d4[lane * 2 + 1] = z;
    reinterpret_cast<uint32_t*>(dst_row + 512)[lane] = 0u;
}

__device__ __forceinline__ void ops_mla_tc_step8(
    const __half s_kv[8][584],
    float s_scores[8][16][8],
    const uint8_t s_valid[8],
    const uint32_t q_frag[9][2],
    float acc[8][4],
    float& m0,
    float& l0,
    float& m1,
    float& l1,
    int k_cnt,
    int warp,
    int groupID,
    int tid
) {
    const int d_base = warp * 64;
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
    const bool v_even = (tid * 2 < k_cnt) && (s_valid[tid * 2] != 0);
    const bool v_odd = (tid * 2 + 1 < k_cnt) && (s_valid[tid * 2 + 1] != 0);
    const float kq_scale = 0.0625f;
    ts0 = v_even ? (ts0 * kq_scale) : -INFINITY;
    ts1 = v_odd ? (ts1 * kq_scale) : -INFINITY;
    ts2 = v_even ? (ts2 * kq_scale) : -INFINITY;
    ts3 = v_odd ? (ts3 * kq_scale) : -INFINITY;

    float tm0 = fmaxf(ts0, ts1);
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
    const float m0_new = fmaxf(m0, tm0);
    const float exp_m0 = (l0 > 0.0f && m0_new > -1e30f) ? expf(m0 - m0_new) : 0.0f;
    const float p0 = (v_even && m0_new > -1e30f) ? expf(ts0 - m0_new) : 0.0f;
    const float p1 = (v_odd && m0_new > -1e30f) ? expf(ts1 - m0_new) : 0.0f;
    float tl0 = p0 + p1;
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
    l0 = l0 * exp_m0 + tl0;
    m0 = m0_new;

    float tm1 = fmaxf(ts2, ts3);
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
    const float m1_new = fmaxf(m1, tm1);
    const float exp_m1 = (l1 > 0.0f && m1_new > -1e30f) ? expf(m1 - m1_new) : 0.0f;
    const float p2 = (v_even && m1_new > -1e30f) ? expf(ts2 - m1_new) : 0.0f;
    const float p3 = (v_odd && m1_new > -1e30f) ? expf(ts3 - m1_new) : 0.0f;
    float tl1 = p2 + p3;
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
    l1 = l1 * exp_m1 + tl1;
    m1 = m1_new;

    const uint32_t a0 = ops_pack_f32x2_to_h2_u32(p0, p1);
    const uint32_t a1 = ops_pack_f32x2_to_h2_u32(p2, p3);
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
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_paged_attn_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    int max_blocks,
    int block_size,
    int is_swa,
    int window,
    int kv_q8,
    int fp16_round,
    int NH,
    int M,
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
    if (m >= M || h_base >= NH || split_id >= split_kv) return;

    const int slen = seq_lens[m];
    const int pos = slen - 1;
    const int lo = is_swa ? max(0, pos + 1 - window) : 0;
    const int n_total = (pos >= lo) ? (pos - lo + 1) : 0;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = lo + split_id * chunk;
    const int k_end = min(pos + 1, k_begin + chunk);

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

    const int swa_ring = (is_swa && block_tables) ? block_tables[(size_t)m * max_blocks] : 0;
    const int32_t* bt_row = (!is_swa && block_tables) ? (block_tables + (size_t)m * max_blocks) : nullptr;
    const int wmask = window - 1;
    const bool wpow2 = (window > 0) && ((window & wmask) == 0);
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int swa_base = swa_ring * window;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int kp = k0 + warp;
            const int slot = is_swa
                ? (swa_base + (wpow2 ? (kp & wmask) : (kp % window)))
                : (bpow2
                    ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size)));
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], cache + (size_t)slot * slot_bytes, kv_q8, lane);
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


extern "C" __global__ __launch_bounds__(256, 4) void k_mla_paged_attn_tc_reduce(
    const float* __restrict__ part_acc_f32,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out_ctx,
    int NH,
    int M,
    int split_kv,
    int fp16_round
) {
    __shared__ float s_w[32];
    const int h = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const size_t base_slot = ((size_t)m * NH + h) * (size_t)split_kv;
    if (tid == 0) {
        float m_g = part_m[base_slot];
        for (int s = 1; s < split_kv; ++s) {
            if (part_l[base_slot + s] > 0.0f) {
                m_g = fmaxf(m_g, part_m[base_slot + s]);
            }
        }
        float l_tot = 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            const float ls = part_l[base_slot + s];
            const float w = (ls > 0.0f) ? (expf(part_m[base_slot + s] - m_g) * ls) : 0.0f;
            s_w[s] = w;
            l_tot += w;
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            s_w[s] *= inv_l;
        }
    }
    __syncthreads();

    float v0 = 0.0f, v1 = 0.0f;
    for (int s = 0; s < split_kv; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) {
            const float2 hv = __ldg(
                reinterpret_cast<const float2*>(part_acc_f32 + (base_slot + (size_t)s) * 512) + tid
            );
            v0 = fmaf(w, hv.x, v0);
            v1 = fmaf(w, hv.y, v1);
        }
    }
    if (fp16_round) {
        v0 = round_f16_f32(v0);
        v1 = round_f16_f32(v1);
    }
    reinterpret_cast<float2*>(out_ctx + ((size_t)m * NH + h) * 512)[tid] = make_float2(v0, v1);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_paged_attn_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_table,
    int block_size,
    const int32_t* __restrict__ anchor_pos_ptr,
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

    const int anchor_pos = anchor_pos_ptr[0];
    const int pos = anchor_pos + m;
    const int n_total = pos + 1;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);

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
                    ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size));
                row = target_cache + (size_t)slot * slot_bytes;
            } else {
                row = draft_cache + (size_t)(kp - anchor_pos) * slot_bytes;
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


extern "C" __global__ __launch_bounds__(256, 2) void k_mla_prefill_fa2_tc(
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
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int m = (int)blockIdx.y;
    if (m >= M || h_base >= NH) return;

    const int pos = p0 + m;
    const int lo = is_swa ? max(0, pos + 1 - window) : 0;

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        q_frag[u][0] = (h0 < NH)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_f16_hm + ((size_t)h0 * M + m) * 576 + col))
            : 0u;
        q_frag[u][1] = (h1 < NH)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_f16_hm + ((size_t)h1 * M + m) * 576 + col))
            : 0u;
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        q_frag[8][0] = (h0 < NH)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_f16_hm + ((size_t)h0 * M + m) * 576 + col_pe))
            : 0u;
        q_frag[8][1] = (h1 < NH)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_f16_hm + ((size_t)h1 * M + m) * 576 + col_pe))
            : 0u;
    }

    float m0 = (h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (h0 < NH) ? 1.0f : 0.0f;
    float m1 = (h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (h1 < NH) ? 1.0f : 0.0f;

    const int wmask = window - 1;
    const bool wpow2 = (window > 0) && ((window & wmask) == 0);
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int swa_base = swa_ring * window;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = lo; k0 <= pos; k0 += 8) {
        const int k_cnt = min(8, pos + 1 - k0);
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

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 <= pos) __syncthreads();
    }

    if (h0 < NH) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        uint16_t* dst0 = ctx_f16_out + ((size_t)m * NH + h0) * 512;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            float c0 = acc[u][0] * inv0;
            float c1 = acc[u][1] * inv0;
            if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
            *reinterpret_cast<__half2*>(dst0 + col) = __floats2half2_rn(c0, c1);
        }
    }
    if (h1 < NH) {
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        uint16_t* dst1 = ctx_f16_out + ((size_t)m * NH + h1) * 512;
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

__device__ __forceinline__ void ops_load_sk_aos_lane(
    const uint8_t* __restrict__ blk,
    int code_id,
    int lane,
    int& w_lo,
    int& w_hi
) {
    const uint8_t* pl = blk + 6;
    if (code_id == 8) {
        w_lo = (int)ops_load_u32_a2_ldg(pl + lane * 8);
        w_hi = (int)ops_load_u32_a2_ldg(pl + lane * 8 + 4);
    } else if (code_id == 3) {
        const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl) + lane);
        const uint32_t hm = (uint32_t)__ldg(pl + 64 + lane);
        const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
        const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
        w_lo = (int)(__byte_perm(a, b, 0x6420u)
            | ((hm << 2) & 0x00000004u)
            | ((hm << 9) & 0x00000400u)
            | ((hm << 16) & 0x00040000u)
            | ((hm << 23) & 0x04000000u));
        w_hi = (int)(__byte_perm(a, b, 0x7531u)
            | ((hm >> 2) & 0x00000004u)
            | ((hm << 5) & 0x00000400u)
            | ((hm << 12) & 0x00040000u)
            | ((hm << 19) & 0x04000000u));
    } else {
        const uint32_t nib4 = ops_load_u32_a2_ldg(pl + lane * 4);
        const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
        const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
        w_lo = (int)__byte_perm(lo_nib, hi_nib, 0x5140u);
        w_hi = (int)__byte_perm(lo_nib, hi_nib, 0x7362u);
        if (code_id == 5) {
            const uint32_t hm = (uint32_t)__ldg(pl + 128 + lane);
            w_lo |= (int)(((hm << 4) & 0x00000010u)
                        | ((hm << 11) & 0x00001000u)
                        | ((hm << 18) & 0x00100000u)
                        | ((hm << 25) & 0x10000000u));
            w_hi |= (int)((hm & 0x00000010u)
                        | ((hm << 7) & 0x00001000u)
                        | ((hm << 14) & 0x00100000u)
                        | ((hm << 21) & 0x10000000u));
        } else if (code_id == 6) {
            const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl + 128) + lane);
            const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
            const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
            w_lo |= (int)__byte_perm(ha, hb, 0x6420u);
            w_hi |= (int)__byte_perm(ha, hb, 0x7531u);
        }
    }
}

__device__ __forceinline__ void ops_load_sk_soa8_single_row(
    const uint8_t* __restrict__ sb,
    int code_id,
    int r_in_tile,
    int g,
    int lane,
    int& w_lo,
    int& w_hi,
    float& eff
) {
    const int q = r_in_tile >> 2;
    const int sub = r_in_tile & 3;
    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(sb) + r_in_tile);
    const uint8_t sc = __ldg(sb + 16 + q * 16 + g * 4 + sub);
    eff = fp16_bits_to_f32(dh) * ((float)sc * (1.0f / 255.0f));
    if (code_id == 8) {
        const int sp = sub >> 1;
        const int hp = sub & 1;
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2 + sp) * 512) + lane);
        w_lo = (int)((hp == 0) ? u.x : u.z);
        w_hi = (int)((hp == 0) ? u.y : u.w);
    } else if (code_id == 3) {
        const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sb + 48 + q * 256) + lane * 4 + sub);
        const uint32_t hm = (uint32_t)__ldg(sb + 560 + q * 128 + lane * 4 + sub);
        const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
        const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
        w_lo = (int)(__byte_perm(a, b, 0x6420u)
            | ((hm << 2) & 0x00000004u)
            | ((hm << 9) & 0x00000400u)
            | ((hm << 16) & 0x00040000u)
            | ((hm << 23) & 0x04000000u));
        w_hi = (int)(__byte_perm(a, b, 0x7531u)
            | ((hm >> 2) & 0x00000004u)
            | ((hm << 5) & 0x00000400u)
            | ((hm << 12) & 0x00040000u)
            | ((hm << 19) & 0x04000000u));
    } else {
        const uint32_t nib4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 48 + q * 512) + lane * 4 + sub);
        const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
        const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
        w_lo = (int)__byte_perm(lo_nib, hi_nib, 0x5140u);
        w_hi = (int)__byte_perm(lo_nib, hi_nib, 0x7362u);
        if (code_id == 5) {
            const uint32_t hm = (uint32_t)__ldg(sb + 1072 + q * 128 + lane * 4 + sub);
            w_lo |= (int)(((hm << 4) & 0x00000010u)
                        | ((hm << 11) & 0x00001000u)
                        | ((hm << 18) & 0x00100000u)
                        | ((hm << 25) & 0x10000000u));
            w_hi |= (int)((hm & 0x00000010u)
                        | ((hm << 7) & 0x00001000u)
                        | ((hm << 14) & 0x00100000u)
                        | ((hm << 21) & 0x10000000u));
        } else if (code_id == 6) {
            const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sb + 1072 + q * 256) + lane * 4 + sub);
            const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
            const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
            w_lo |= (int)__byte_perm(ha, hb, 0x6420u);
            w_hi |= (int)__byte_perm(ha, hb, 0x7531u);
        }
    }
}

template <int M_EXACT, bool HI_IN>
__device__ __forceinline__ void mla_vup_gate_sk_dp4a_core(
    const int4 s_q12[8][64],
    const float4 s_ds4[8][8],
    float s_out[8][64],
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out_opt,
    int NH,
    int M,
    int fp16_round,
    int code_id,
    int is_soa8,
    int blk64,
    int h,
    int warp,
    int lane
) {
    constexpr int M_CAP = (M_EXACT > 0) ? M_EXACT : 8;
    const int g = lane >> 3;
    const int l = lane & 7;
    const int j_base = blk64 * 64 + warp * 8;
    const int sb_bytes = sk_sb_bytes(code_id);
    const float half_bias = sk_half_bias(code_id);
    const size_t row_bytes = (size_t)2 * (size_t)sb_bytes;
    const uint8_t* wv_base = kv_b_raw + ((size_t)h * 448 + 192) * row_bytes;
    const int tile_v = blk64 * 8 + warp;
    const size_t tile_bytes = (size_t)16 * (size_t)sb_bytes;

    for (int r = 0; r < 8; ++r) {
        const int j = j_base + r;
        float acc[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

        if (code_id == 0) {
            const float* wv = reinterpret_cast<const float*>(kv_b_raw) + ((size_t)h * 448 + 192 + j) * 512;
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    const float* ch = ctx + ((size_t)m * NH + h) * 512;
                    float a = 0.0f;
                    for (int d = lane; d < 512; d += 32) {
                        a = fmaf(__ldg(wv + d), __ldg(ch + d), a);
                    }
                    acc[m] = a;
                }
            }
        } else {
            for (int s = 0; s < 2; ++s) {
                int w_lo, w_hi;
                float eff;
                if (is_soa8) {
                    ops_load_sk_soa8_single_row(
                        wv_base + (size_t)tile_v * tile_bytes + (size_t)s * (size_t)(sb_bytes * 8),
                        code_id, r, g, lane, w_lo, w_hi, eff
                    );
                } else {
                    const uint8_t* blk = wv_base + (size_t)j * row_bytes + (size_t)s * sb_bytes;
                    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                    eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                    ops_load_sk_aos_lane(blk, code_id, lane, w_lo, w_hi);
                }
                const int b = s * 4 + g;
                const int x_off = b * 8 + l;
#pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    if (M_EXACT > 0 || m < M) {
                        const float4 ds = s_ds4[m][b];
                        const int4 x12 = s_q12[m][x_off];
                        float term;
                        if constexpr (HI_IN) {
                            const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                            const int p2 = ops_dp4a_s32(w_lo, x12.z, ops_dp4a_s32(w_hi, x12.w, 0));
                            term = fmaf(ds.y, (float)p2, ds.x * (float)p1);
                        } else {
                            const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                            term = ds.x * (float)p1;
                        }
                        acc[m] = fmaf(eff, term, acc[m]);
                        if (code_id != 8 && l == 0) {
                            acc[m] = fmaf(-eff * half_bias, ds.z, acc[m]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                float v = acc[m];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                }
                if (lane == 0) {
                    const size_t gi = ((size_t)m * NH + h) * 256 + j;
                    float val = v * sigmoidf_(__ldg(gate + gi));
                    if (fp16_round) val = round_f16_f32(val);
                    s_out[m][warp * 8 + r] = val;
                    if (o_out_opt != nullptr) {
                        o_out_opt[gi] = val;
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_vup_gate_sk_dp4a(
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out_opt,
    int4* __restrict__ q12_out_opt,
    float4* __restrict__ ds4_out_opt,
    int NH,
    int M,
    int fp16_round,
    int code_id,
    int is_soa8,
    int hi_in,
    int hi_out
) {
    __shared__ int4 s_q12[8][64];
    __shared__ float4 s_ds4[8][8];
    __shared__ float s_out[8][64];

    const int blk64 = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    if (blk64 >= 4 || h >= NH || M <= 0 || M > 8) return;

    for (int m = 0; m < M; ++m) {
        const float* ch = ctx + ((size_t)m * NH + h) * 512 + warp * 64;
        const float2 v = __ldg(reinterpret_cast<const float2*>(ch) + lane);
        ops_quantize_q8_1_warp_p(v.x, v.y, &s_q12[m][warp * 8], &s_ds4[m][warp], lane, hi_in);
    }
    __syncthreads();

    if (hi_in) {
        if (M == 1) {
            mla_vup_gate_sk_dp4a_core<1, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 2) {
            mla_vup_gate_sk_dp4a_core<2, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 4) {
            mla_vup_gate_sk_dp4a_core<4, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 5) {
            mla_vup_gate_sk_dp4a_core<5, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 6) {
            mla_vup_gate_sk_dp4a_core<6, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 8) {
            mla_vup_gate_sk_dp4a_core<8, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else {
            mla_vup_gate_sk_dp4a_core<0, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        }
    } else {
        if (M == 1) {
            mla_vup_gate_sk_dp4a_core<1, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 2) {
            mla_vup_gate_sk_dp4a_core<2, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 4) {
            mla_vup_gate_sk_dp4a_core<4, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 5) {
            mla_vup_gate_sk_dp4a_core<5, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 6) {
            mla_vup_gate_sk_dp4a_core<6, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 8) {
            mla_vup_gate_sk_dp4a_core<8, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else {
            mla_vup_gate_sk_dp4a_core<0, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        }
    }

    if (q12_out_opt != nullptr && ds4_out_opt != nullptr) {
        __syncthreads();
        if (warp < M) {
            const int b_out = h * 4 + blk64;
            const int k_tot = NH * 256;
            const int nb_tot = k_tot >> 6;
            const size_t qoff = (size_t)warp * (k_tot >> 3) + (size_t)b_out * 8;
            const size_t doff = (size_t)warp * nb_tot + b_out;
            ops_quantize_q8_1_warp_p(
                s_out[warp][lane * 2], s_out[warp][lane * 2 + 1],
                q12_out_opt + qoff, ds4_out_opt + doff, lane, hi_out
            );
        }
    }
}

__device__ __forceinline__ int ops_wk_grp_bytes(int code_id) {
    return (code_id == 3) ? 24
         : (code_id == 4) ? 32
         : (code_id == 5) ? 40
         : (code_id == 6) ? 48
         : 64;
}

extern "C" __global__ __launch_bounds__(256, 4) void k_repack_kvb_repacked_oop(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int NH,
    int code_id
) {
    const int h = (int)blockIdx.x;
    const int part = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= NH || part >= 34) return;

    const int sb_bytes = sk_sb_bytes(code_id);
    const size_t row_bytes = (size_t)2 * (size_t)sb_bytes;
    const size_t head_bytes = (size_t)448 * row_bytes;
    const uint8_t* h_src = src + (size_t)h * head_bytes;
    uint8_t* h_dst = dst + (size_t)h * head_bytes;

    if (part < 2) {
        const int s = part;
        const size_t wk_sb_bytes = (size_t)192 * (size_t)sb_bytes;
        uint8_t* sb_dst = h_dst + (size_t)s * wk_sb_bytes;
        if (tid < 192) {
            const uint8_t* blk = h_src + (size_t)tid * row_bytes + (size_t)s * sb_bytes;
            uint8_t* hd = sb_dst + tid * 6;
            hd[0] = blk[0]; hd[1] = blk[1]; hd[2] = blk[2];
            hd[3] = blk[3]; hd[4] = blk[4]; hd[5] = blk[5];
        }
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int grp_stride = 192 * ops_wk_grp_bytes(code_id);
        uint8_t* pl_dst = sb_dst + 1152;
        for (int g = 0; g < 4; ++g) {
            uint8_t* g_dst = pl_dst + (size_t)g * (size_t)grp_stride;
            for (int i = warp; i < 192; i += 8) {
                const uint8_t* pl = h_src + (size_t)i * row_bytes + (size_t)s * sb_bytes + 6;
                if (code_id == 8) {
                    reinterpret_cast<uint16_t*>(g_dst + (size_t)i * 64)[lane] =
                        __ldg(reinterpret_cast<const uint16_t*>(pl + g * 64) + lane);
                } else if (code_id == 4) {
                    g_dst[(size_t)i * 32 + lane] = __ldg(pl + g * 32 + lane);
                } else if (code_id == 5) {
                    g_dst[(size_t)i * 32 + lane] = __ldg(pl + g * 32 + lane);
                    if (lane < 8) {
                        g_dst[192 * 32 + (size_t)i * 8 + lane] = __ldg(pl + 128 + g * 8 + lane);
                    }
                } else if (code_id == 6) {
                    g_dst[(size_t)i * 32 + lane] = __ldg(pl + g * 32 + lane);
                    if (lane < 16) {
                        g_dst[192 * 32 + (size_t)i * 16 + lane] = __ldg(pl + 128 + g * 16 + lane);
                    }
                } else {
                    if (lane < 16) {
                        g_dst[(size_t)i * 16 + lane] = __ldg(pl + g * 16 + lane);
                    }
                    if (lane < 8) {
                        g_dst[192 * 16 + (size_t)i * 8 + lane] = __ldg(pl + 64 + g * 8 + lane);
                    }
                }
            }
        }
    } else {
        const int tile = part - 2;
        if (tid >= 128) return;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int s = warp >> 1;
        const int q = warp & 1;
        const uint8_t* wv_src = h_src + (size_t)192 * row_bytes;
        uint8_t* wv_dst = h_dst + (size_t)192 * row_bytes;
        const uint8_t* r0 = wv_src + (size_t)(tile * 8 + q * 4 + 0) * row_bytes + (size_t)s * sb_bytes;
        const uint8_t* r1 = r0 + row_bytes;
        const uint8_t* r2 = r1 + row_bytes;
        const uint8_t* r3 = r2 + row_bytes;
        uint8_t* dst_sb = wv_dst + ((size_t)tile * 2 + (size_t)s) * (size_t)(sb_bytes * 8);

        if (lane == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(dst_sb)[q] = make_uint2(d01, d23);
        }
        if (lane < 4) {
            const uint32_t sc4 = (uint32_t)r0[2 + lane]
                               | ((uint32_t)r1[2 + lane] << 8)
                               | ((uint32_t)r2[2 + lane] << 16)
                               | ((uint32_t)r3[2 + lane] << 24);
            reinterpret_cast<uint32_t*>(dst_sb + 16 + q * 16)[lane] = sc4;
        }
        const uint8_t* p0 = r0 + 6;
        const uint8_t* p1 = r1 + 6;
        const uint8_t* p2 = r2 + 6;
        const uint8_t* p3 = r3 + 6;
        if (code_id == 8) {
            const int off = lane * 8;
            reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2) * 512)[lane] = make_uint4(
                ops_load_u32_a2_ldg(p0 + off), ops_load_u32_a2_ldg(p0 + off + 4),
                ops_load_u32_a2_ldg(p1 + off), ops_load_u32_a2_ldg(p1 + off + 4)
            );
            reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2 + 1) * 512)[lane] = make_uint4(
                ops_load_u32_a2_ldg(p2 + off), ops_load_u32_a2_ldg(p2 + off + 4),
                ops_load_u32_a2_ldg(p3 + off), ops_load_u32_a2_ldg(p3 + off + 4)
            );
        } else if (code_id == 3) {
            const int off = lane * 2;
            const uint32_t q01 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p0 + off))
                               | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p1 + off)) << 16);
            const uint32_t q23 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p2 + off))
                               | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p3 + off)) << 16);
            reinterpret_cast<uint2*>(dst_sb + 48 + q * 256)[lane] = make_uint2(q01, q23);
            const uint32_t hb4 = (uint32_t)__ldg(p0 + 64 + lane)
                               | ((uint32_t)__ldg(p1 + 64 + lane) << 8)
                               | ((uint32_t)__ldg(p2 + 64 + lane) << 16)
                               | ((uint32_t)__ldg(p3 + 64 + lane) << 24);
            reinterpret_cast<uint32_t*>(dst_sb + 560 + q * 128)[lane] = hb4;
        } else {
            const int off = lane * 4;
            reinterpret_cast<uint4*>(dst_sb + 48 + q * 512)[lane] = make_uint4(
                ops_load_u32_a2_ldg(p0 + off), ops_load_u32_a2_ldg(p1 + off),
                ops_load_u32_a2_ldg(p2 + off), ops_load_u32_a2_ldg(p3 + off)
            );
            if (code_id == 5) {
                const uint32_t hb4 = (uint32_t)__ldg(p0 + 128 + lane)
                                   | ((uint32_t)__ldg(p1 + 128 + lane) << 8)
                                   | ((uint32_t)__ldg(p2 + 128 + lane) << 16)
                                   | ((uint32_t)__ldg(p3 + 128 + lane) << 24);
                reinterpret_cast<uint32_t*>(dst_sb + 1072 + q * 128)[lane] = hb4;
            } else if (code_id == 6) {
                const int hoff = 128 + lane * 2;
                const uint32_t h01 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p0 + hoff))
                                   | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p1 + hoff)) << 16);
                const uint32_t h23 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p2 + hoff))
                                   | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p3 + hoff)) << 16);
                reinterpret_cast<uint2*>(dst_sb + 1072 + q * 256)[lane] = make_uint2(h01, h23);
            }
        }
    }
}

template <int CODE_ID, int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_prep_q_grp_accum(
    const float qs[8][192],
    const uint8_t* __restrict__ sb_base,
    float acc0[M_CAP],
    float acc1[M_CAP],
    int g,
    int M
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int grp_stride = 192 * ops_wk_grp_bytes(CODE_ID);
    const uint8_t* g_base = sb_base + 1152 + (size_t)g * (size_t)grp_stride;

    for (int i = warp * 4; i < 192; i += 32) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = i + u;
            float eff = 0.0f;
            if (lane == 0) {
                const uint8_t* hd = sb_base + r * 6;
                const uint16_t dh = *reinterpret_cast<const uint16_t*>(hd);
                eff = fp16_bits_to_f32(dh) * ((float)hd[2 + g] * (1.0f / 255.0f));
            }
            eff = __shfl_sync(0xFFFFFFFFu, eff, 0);
            float w0, w1;
            if (CODE_ID == 8) {
                const uint16_t w2 = __ldg(reinterpret_cast<const uint16_t*>(g_base + (size_t)r * 64) + lane);
                w0 = (float)(int8_t)(w2 & 0xFFu) * eff;
                w1 = (float)(int8_t)(w2 >> 8) * eff;
            } else if (CODE_ID == 4) {
                const uint8_t nb = __ldg(g_base + (size_t)r * 32 + lane);
                w0 = ((float)(int)(nb & 0x0Fu) - 7.5f) * eff;
                w1 = ((float)(int)(nb >> 4) - 7.5f) * eff;
            } else if (CODE_ID == 5) {
                const uint8_t nb = __ldg(g_base + (size_t)r * 32 + lane);
                const uint8_t hb = __ldg(g_base + 192 * 32 + (size_t)r * 8 + (lane >> 2));
                const int hsh = (lane & 3) * 2;
                w0 = ((float)((int)(nb & 0x0Fu) | (((int)(hb >> hsh) & 1) << 4)) - 15.5f) * eff;
                w1 = ((float)((int)(nb >> 4) | (((int)(hb >> (hsh + 1)) & 1) << 4)) - 15.5f) * eff;
            } else if (CODE_ID == 6) {
                const uint8_t nb = __ldg(g_base + (size_t)r * 32 + lane);
                const uint8_t hb = __ldg(g_base + 192 * 32 + (size_t)r * 16 + (lane >> 1));
                const int hsh = (lane & 1) * 4;
                w0 = ((float)((int)(nb & 0x0Fu) | (((int)(hb >> hsh) & 3) << 4)) - 31.5f) * eff;
                w1 = ((float)((int)(nb >> 4) | (((int)(hb >> (hsh + 2)) & 3) << 4)) - 31.5f) * eff;
            } else {
                const uint8_t lb = __ldg(g_base + (size_t)r * 16 + (lane >> 1));
                const uint8_t hb = __ldg(g_base + 192 * 16 + (size_t)r * 8 + (lane >> 2));
                const int lsh = (lane & 1) * 4;
                const int hsh = (lane & 3) * 2;
                w0 = ((float)(((int)(lb >> lsh) & 3) | (((int)(hb >> hsh) & 1) << 2)) - 3.5f) * eff;
                w1 = ((float)(((int)(lb >> (lsh + 2)) & 3) | (((int)(hb >> (hsh + 1)) & 1) << 2)) - 3.5f) * eff;
            }
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    const float qv = qs[m][r];
                    acc0[m] = fmaf(qv, w0, acc0[m]);
                    acc1[m] = fmaf(qv, w1, acc1[m]);
                }
            }
        }
    }
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_prep_q_v2_dispatch(
    const float qs[8][192],
    float red[8][2][64],
    const uint8_t* __restrict__ sb_base,
    float* __restrict__ qa,
    int h,
    int s,
    int g,
    int M,
    int NH,
    int fp16_round,
    int code_id
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = s * 256 + g * 64;
    float acc0[M_CAP], acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }
    if (code_id == 8) mla_prep_q_grp_accum<8, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);
    else if (code_id == 6) mla_prep_q_grp_accum<6, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);
    else if (code_id == 4) mla_prep_q_grp_accum<4, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);
    else if (code_id == 5) mla_prep_q_grp_accum<5, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);
    else mla_prep_q_grp_accum<3, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);

#pragma unroll
    for (int m0 = 0; m0 < M_CAP; m0 += 2) {
        if (M_EXACT > 0 || m0 < M) {
            if (m0 > 0) __syncthreads();
            red[warp][0][2 * lane] = acc0[m0];
            red[warp][0][2 * lane + 1] = acc1[m0];
            if (m0 + 1 < M_CAP && (M_EXACT > 0 || m0 + 1 < M)) {
                red[warp][1][2 * lane] = acc0[m0 + 1];
                red[warp][1][2 * lane + 1] = acc1[m0 + 1];
            }
            __syncthreads();
            if (tid < 128) {
                const int slot = tid >> 6;
                const int col = tid & 63;
                const int m = m0 + slot;
                if (m < M_CAP && (M_EXACT > 0 || m < M)) {
                    const float sum = red[0][slot][col] + red[1][slot][col]
                                    + red[2][slot][col] + red[3][slot][col]
                                    + red[4][slot][col] + red[5][slot][col]
                                    + red[6][slot][col] + red[7][slot][col];
                    qa[((size_t)m * NH + h) * 576 + col_base + col] =
                        fp16_round ? round_f16_f32(sum) : sum;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_prep_q_sk_v2(
    const float* __restrict__ q_b,
    const uint8_t* __restrict__ kv_b_repacked,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ qa,
    int M,
    int NH,
    float theta,
    int fp16_round,
    int code_id
) {
    __shared__ float qs[8][192];
    __shared__ float red[8][2][64];
    const int h = (int)blockIdx.x;
    const int sg = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= NH || sg >= 8 || M <= 0 || M > 8) return;

    if (tid < 192) {
        for (int m = 0; m < M; ++m) {
            qs[m][tid] = __ldg(q_b + ((size_t)m * NH + h) * 256 + tid);
        }
    }
    __syncthreads();

    const int s = sg >> 2;
    const int g = sg & 3;
    const int sb_bytes = sk_sb_bytes(code_id);
    const size_t head_bytes = (size_t)448 * 2 * (size_t)sb_bytes;
    const uint8_t* sb_base = kv_b_repacked + (size_t)h * head_bytes + (size_t)s * 192 * (size_t)sb_bytes;

    if (M == 1) mla_prep_q_v2_dispatch<1, 1>(qs, red, sb_base, qa, h, s, g, 1, NH, fp16_round, code_id);
    else if (M == 4) mla_prep_q_v2_dispatch<4, 4>(qs, red, sb_base, qa, h, s, g, 4, NH, fp16_round, code_id);
    else if (M == 8) mla_prep_q_v2_dispatch<8, 8>(qs, red, sb_base, qa, h, s, g, 8, NH, fp16_round, code_id);
    else if (M == 5) mla_prep_q_v2_dispatch<5, 5>(qs, red, sb_base, qa, h, s, g, 5, NH, fp16_round, code_id);
    else if (M == 6) mla_prep_q_v2_dispatch<6, 6>(qs, red, sb_base, qa, h, s, g, 6, NH, fp16_round, code_id);
    else if (M == 7) mla_prep_q_v2_dispatch<7, 7>(qs, red, sb_base, qa, h, s, g, 7, NH, fp16_round, code_id);
    else if (M == 2) mla_prep_q_v2_dispatch<2, 2>(qs, red, sb_base, qa, h, s, g, 2, NH, fp16_round, code_id);
    else if (M == 3) mla_prep_q_v2_dispatch<3, 3>(qs, red, sb_base, qa, h, s, g, 3, NH, fp16_round, code_id);
    else if (M <= 4) mla_prep_q_v2_dispatch<0, 4>(qs, red, sb_base, qa, h, s, g, M, NH, fp16_round, code_id);
    else mla_prep_q_v2_dispatch<0, 8>(qs, red, sb_base, qa, h, s, g, M, NH, fp16_round, code_id);

    if (sg == 0 && tid < 32) {
        const double freq = ops_rope_freq_f64(tid, theta);
        for (int m = 0; m < M; ++m) {
            const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
            float sn, cs;
            ops_rope_sincos_from_freq_f64(pos_arr[m], freq, sn, cs);
            const float q0 = qb_h[192 + 2 * tid];
            const float q1 = qb_h[192 + 2 * tid + 1];
            const float r0 = q0 * cs - q1 * sn;
            const float r1 = q0 * sn + q1 * cs;
            float* qa_h = qa + ((size_t)m * NH + h) * 576;
            qa_h[512 + 2 * tid] = fp16_round ? round_f16_f32(r0) : r0;
            qa_h[512 + 2 * tid + 1] = fp16_round ? round_f16_f32(r1) : r1;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_kvb_repacked_f16(
    const uint8_t* __restrict__ kv_b_repacked,
    uint16_t* __restrict__ out_f16,
    int NH,
    int code_id
) {
    const int h = (int)blockIdx.x;
    const int part = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    if (h >= NH || part >= 88) return;

    const int sb_bytes = sk_sb_bytes(code_id);
    const float half_bias = sk_half_bias(code_id);
    const size_t head_bytes = (size_t)448 * 2 * (size_t)sb_bytes;
    const uint8_t* h_src = kv_b_repacked + (size_t)h * head_bytes;
    uint16_t* h_dst = out_f16 + (size_t)h * 448 * 512;

    if (part < 24) {
        const int r = part * 8 + warp;
        const int g = lane >> 3;
        const int grp_stride = 192 * ops_wk_grp_bytes(code_id);
        for (int s = 0; s < 2; ++s) {
            const uint8_t* sb_base = h_src + (size_t)s * 192 * (size_t)sb_bytes;
            const uint8_t* hd = sb_base + r * 6;
            const uint16_t dh = *reinterpret_cast<const uint16_t*>(hd);
            const float eff = fp16_bits_to_f32(dh) * ((float)hd[2 + g] * (1.0f / 255.0f));
            const float neg_b = -half_bias * eff;
            const uint8_t* g_base = sb_base + 1152 + (size_t)g * (size_t)grp_stride;
            const int l = lane & 7;
            uint4 out_u4;
            if (code_id == 8) {
                const uint32_t w0 = ops_load_u32_a2_ldg(g_base + (size_t)r * 64 + l * 8);
                const uint32_t w1 = ops_load_u32_a2_ldg(g_base + (size_t)r * 64 + l * 8 + 4);
                out_u4 = ops_pack_8_f32_to_h2_u4(
                    (float)(int8_t)(w0 & 0xFFu) * eff, (float)(int8_t)((w0 >> 8) & 0xFFu) * eff,
                    (float)(int8_t)((w0 >> 16) & 0xFFu) * eff, (float)(int8_t)(w0 >> 24) * eff,
                    (float)(int8_t)(w1 & 0xFFu) * eff, (float)(int8_t)((w1 >> 8) & 0xFFu) * eff,
                    (float)(int8_t)((w1 >> 16) & 0xFFu) * eff, (float)(int8_t)(w1 >> 24) * eff
                );
            } else {
                uint32_t w_lo, w_hi;
                if (code_id == 3) {
                    const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(g_base + (size_t)r * 16) + l);
                    const uint32_t hm = (uint32_t)__ldg(g_base + 192 * 16 + (size_t)r * 8 + l);
                    const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
                    const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
                    w_lo = __byte_perm(a, b, 0x6420u)
                         | ((hm << 2) & 0x00000004u) | ((hm << 9) & 0x00000400u)
                         | ((hm << 16) & 0x00040000u) | ((hm << 23) & 0x04000000u);
                    w_hi = __byte_perm(a, b, 0x7531u)
                         | ((hm >> 2) & 0x00000004u) | ((hm << 5) & 0x00000400u)
                         | ((hm << 12) & 0x00040000u) | ((hm << 19) & 0x04000000u);
                } else {
                    const uint32_t nib4 = ops_load_u32_a2_ldg(g_base + (size_t)r * 32 + l * 4);
                    const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
                    const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
                    w_lo = __byte_perm(lo_nib, hi_nib, 0x5140u);
                    w_hi = __byte_perm(lo_nib, hi_nib, 0x7362u);
                    if (code_id == 5) {
                        const uint32_t hm = (uint32_t)__ldg(g_base + 192 * 32 + (size_t)r * 8 + l);
                        w_lo |= ((hm << 4) & 0x00000010u) | ((hm << 11) & 0x00001000u)
                              | ((hm << 18) & 0x00100000u) | ((hm << 25) & 0x10000000u);
                        w_hi |= (hm & 0x00000010u) | ((hm << 7) & 0x00001000u)
                              | ((hm << 14) & 0x00100000u) | ((hm << 21) & 0x10000000u);
                    } else if (code_id == 6) {
                        const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(g_base + 192 * 32 + (size_t)r * 16) + l);
                        const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
                        const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
                        w_lo |= __byte_perm(ha, hb, 0x6420u);
                        w_hi |= __byte_perm(ha, hb, 0x7531u);
                    }
                }
                out_u4 = ops_pack_8_f32_to_h2_u4(
                    fmaf((float)(w_lo & 0xFFu), eff, neg_b), fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_b),
                    fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_b), fmaf((float)(w_lo >> 24), eff, neg_b),
                    fmaf((float)(w_hi & 0xFFu), eff, neg_b), fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_b),
                    fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_b), fmaf((float)(w_hi >> 24), eff, neg_b)
                );
            }
            *reinterpret_cast<uint4*>(h_dst + (size_t)r * 512 + (size_t)s * 256 + lane * 8) = out_u4;
        }
    } else {
        const int vblk = part - 24;
        const int tile = vblk >> 1;
        const int s = vblk & 1;
        const int r = warp;
        const int g = lane >> 3;
        const uint8_t* wv_src = h_src + (size_t)192 * 2 * (size_t)sb_bytes;
        const uint8_t* sb = wv_src + ((size_t)tile * 2 + (size_t)s) * (size_t)(sb_bytes * 8);
        int w_lo, w_hi;
        float eff;
        ops_load_sk_soa8_single_row(sb, code_id, r, g, lane, w_lo, w_hi, eff);
        uint4 out_u4;
        if (code_id == 8) {
            out_u4 = ops_pack_8_f32_to_h2_u4(
                (float)(int8_t)(w_lo & 0xFF) * eff, (float)(int8_t)((w_lo >> 8) & 0xFF) * eff,
                (float)(int8_t)((w_lo >> 16) & 0xFF) * eff, (float)(int8_t)(w_lo >> 24) * eff,
                (float)(int8_t)(w_hi & 0xFF) * eff, (float)(int8_t)((w_hi >> 8) & 0xFF) * eff,
                (float)(int8_t)((w_hi >> 16) & 0xFF) * eff, (float)(int8_t)(w_hi >> 24) * eff
            );
        } else {
            const float neg_b = -half_bias * eff;
            out_u4 = ops_pack_8_f32_to_h2_u4(
                fmaf((float)(w_lo & 0xFFu), eff, neg_b), fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_b),
                fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_b), fmaf((float)(w_lo >> 24), eff, neg_b),
                fmaf((float)(w_hi & 0xFFu), eff, neg_b), fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_b),
                fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_b), fmaf((float)(w_hi >> 24), eff, neg_b)
            );
        }
        *reinterpret_cast<uint4*>(h_dst + (size_t)(192 + tile * 8 + r) * 512 + (size_t)s * 256 + lane * 8) = out_u4;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_gather_rows_f16(
    const float* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    uint16_t* __restrict__ dst_f16,
    int M_out,
    int D
) {
    const int d4_cnt = D >> 2;
    const size_t idx = (size_t)blockIdx.x * 256 + (size_t)threadIdx.x;
    const size_t total = (size_t)M_out * (size_t)d4_cnt;
    if (idx >= total) return;
    const int r = (int)(idx / (size_t)d4_cnt);
    const int c4 = (int)(idx - (size_t)r * (size_t)d4_cnt);
    const int tok = __ldg(tok_idx + r);
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + (size_t)tok * d4_cnt + c4);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void k_swiglu_clamp_div_sq_gu_f16(
    const float* __restrict__ y_gu,
    const uint16_t* __restrict__ sq_fp16,
    uint16_t* __restrict__ out_f16,
    int M,
    int D,
    float limit
) {
    const int d4_cnt = D >> 2;
    const size_t idx = (size_t)blockIdx.x * 256 + (size_t)threadIdx.x;
    const size_t total = (size_t)M * (size_t)d4_cnt;
    if (idx >= total) return;
    const int m = (int)(idx / (size_t)d4_cnt);
    const int c4 = (int)(idx - (size_t)m * (size_t)d4_cnt);
    const float4 gv = __ldg(reinterpret_cast<const float4*>(y_gu + (size_t)m * (2 * D)) + c4);
    const float4 uv = __ldg(reinterpret_cast<const float4*>(y_gu + (size_t)m * (2 * D) + D) + c4);
    const uint2 sq4 = __ldg(reinterpret_cast<const uint2*>(sq_fp16) + c4);
    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sq4.x));
    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sq4.y));

    const float o0 = __fdiv_rn(fminf(__fdiv_rn(gv.x, 1.0f + expf_poly_cpu(-gv.x)), limit) * fmaxf(-limit, fminf(limit, uv.x)), s01.x);
    const float o1 = __fdiv_rn(fminf(__fdiv_rn(gv.y, 1.0f + expf_poly_cpu(-gv.y)), limit) * fmaxf(-limit, fminf(limit, uv.y)), s01.y);
    const float o2 = __fdiv_rn(fminf(__fdiv_rn(gv.z, 1.0f + expf_poly_cpu(-gv.z)), limit) * fmaxf(-limit, fminf(limit, uv.z)), s23.x);
    const float o3 = __fdiv_rn(fminf(__fdiv_rn(gv.w, 1.0f + expf_poly_cpu(-gv.w)), limit) * fmaxf(-limit, fminf(limit, uv.w)), s23.y);
    const __half2 h0 = __floats2half2_rn(o0, o1);
    const __half2 h1 = __floats2half2_rn(o2, o3);
    reinterpret_cast<uint2*>(out_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void k_swiglu_unclamped_f16(
    const float* __restrict__ g,
    const float* __restrict__ u,
    uint16_t* __restrict__ out_f16,
    int n4
) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= n4) return;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(g) + idx);
    const float4 uv = __ldg(reinterpret_cast<const float4*>(u) + idx);
    const float o0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
    const float o1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
    const float o2 = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
    const float o3 = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
    const __half2 h0 = __floats2half2_rn(o0, o1);
    const __half2 h1 = __floats2half2_rn(o2, o3);
    reinterpret_cast<uint2*>(out_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void k_mul_sigmoid_gate_f16(
    const float* __restrict__ o_in,
    const float* __restrict__ gate,
    uint16_t* __restrict__ out_f16,
    int n4,
    int fp16_round
) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= n4) return;
    const float4 ov = __ldg(reinterpret_cast<const float4*>(o_in) + idx);
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate) + idx);
    float r0 = ov.x * sigmoidf_(gv.x);
    float r1 = ov.y * sigmoidf_(gv.y);
    float r2 = ov.z * sigmoidf_(gv.z);
    float r3 = ov.w * sigmoidf_(gv.w);
    if (fp16_round) {
        r0 = round_f16_f32(r0); r1 = round_f16_f32(r1);
        r2 = round_f16_f32(r2); r3 = round_f16_f32(r3);
    }
    const __half2 h0 = __floats2half2_rn(r0, r1);
    const __half2 h1 = __floats2half2_rn(r2, r3);
    reinterpret_cast<uint2*>(out_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void k_rmsnorm_f16(
    const float* __restrict__ x,
    const float* __restrict__ w_opt,
    uint16_t* __restrict__ out_f16,
    int D,
    int M,
    float eps,
    int fp16_round
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * D);
    const float4* w4 = w_opt ? reinterpret_cast<const float4*>(w_opt) : nullptr;
    uint2* y2 = reinterpret_cast<uint2*>(out_f16 + (size_t)m * D);
    float ss = 0.0f;
    for (int d = tid; d < D4; d += 256) {
        const float4 v = __ldg(x4 + d);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum_256(ss, sh);
    const float inv = rsqrtf(ss / (float)D + eps);
    for (int d = tid; d < D4; d += 256) {
        float4 v = __ldg(x4 + d);
        if (w4) {
            const float4 w = __ldg(w4 + d);
            v.x = v.x * inv * w.x; v.y = v.y * inv * w.y;
            v.z = v.z * inv * w.z; v.w = v.w * inv * w.w;
        } else {
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        }
        if (fp16_round) {
            v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y);
            v.z = round_f16_f32(v.z); v.w = round_f16_f32(v.w);
        }
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        y2[d] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_mla_pack_q_rope_from_f16(
    const float* __restrict__ qa_f32,
    const uint16_t* __restrict__ q_b_f16,
    const int32_t* __restrict__ pos_arr,
    uint16_t* __restrict__ q_f16_hm,
    int M,
    int NH,
    float theta,
    int fp16_round
) {
    const int h = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* qa_h = qa_f32 + ((size_t)m * NH + h) * 576;
    uint16_t* dst = q_f16_hm + ((size_t)h * M + m) * 576;
    const float2 qv = __ldg(reinterpret_cast<const float2*>(qa_h) + tid);
    float q0 = fp16_round ? round_f16_f32(qv.x) : qv.x;
    float q1 = fp16_round ? round_f16_f32(qv.y) : qv.y;
    reinterpret_cast<__half2*>(dst)[tid] = __floats2half2_rn(q0, q1);

    if (tid < 32) {
        const uint16_t* qb_h = q_b_f16 + ((size_t)m * NH + h) * 256;
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
        const float2 v = __half22float2(__ldg(reinterpret_cast<const __half2*>(qb_h + 192) + tid));
        const float r0 = v.x * cs - v.y * sn;
        const float r1 = v.x * sn + v.y * cs;
        reinterpret_cast<__half2*>(dst + 512)[tid] = __floats2half2_rn(r0, r1);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_rmsnorm_q8(
    const float* __restrict__ x,
    const float* __restrict__ w_opt,
    float* __restrict__ out_f32_opt,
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
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = D >> 6;
    const int k8 = D >> 3;
    const float2* x2 = reinterpret_cast<const float2*>(x + (size_t)m * D);
    const float2* w2 = w_opt ? reinterpret_cast<const float2*>(w_opt) : nullptr;
    float2* y2 = out_f32_opt ? reinterpret_cast<float2*>(out_f32_opt + (size_t)m * D) : nullptr;

    float ss = 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const float2 v = __ldg(x2 + b * 32 + lane);
        ss += v.x * v.x + v.y * v.y;
    }
    ss = block_sum_256(ss, sh);
    const float inv = rsqrtf(ss / (float)D + eps);

    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(x2 + idx);
        if (w2) {
            const float2 w = __ldg(w2 + idx);
            v.x = v.x * inv * w.x;
            v.y = v.y * inv * w.y;
        } else {
            v.x *= inv;
            v.y *= inv;
        }
        if (fp16_round) {
            v.x = round_f16_f32(v.x);
            v.y = round_f16_f32(v.y);
        }
        if (y2) y2[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8 + (size_t)b * 8,
            ds4_out + (size_t)m * nb + b,
            lane, hi
        );
    }
}

