__device__ __forceinline__ float ops_block_sum_128(float v, float* s_red) {
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float ops_idx_q8row_dot128(
    const uint8_t* __restrict__ w_q8row,
    const float* __restrict__ s_x,
    int row
) {
    const float sc = __ldg(reinterpret_cast<const float*>(w_q8row) + row);
    const uint32_t* qs4 = reinterpret_cast<const uint32_t*>(w_q8row + 512 + (size_t)row * 128);
    float acc = 0.0f;
#pragma unroll 8
    for (int k4 = 0; k4 < 32; ++k4) {
        const uint32_t w = __ldg(qs4 + k4);
        const int k = k4 << 2;
        acc = fmaf((float)(int8_t)(w & 0xFFu), s_x[k + 0], acc);
        acc = fmaf((float)(int8_t)((w >> 8) & 0xFFu), s_x[k + 1], acc);
        acc = fmaf((float)(int8_t)((w >> 16) & 0xFFu), s_x[k + 2], acc);
        acc = fmaf((float)(int8_t)(w >> 24), s_x[k + 3], acc);
    }
    return acc * sc;
}

__device__ __forceinline__ void ops_idx_pool_norm_rope_write(
    float wv,
    float* s_buf,
    float* s_red,
    const float* __restrict__ knw,
    uint16_t* __restrict__ kpool_dst,
    int grp_pos,
    float theta,
    float eps,
    int tid
) {
    const float ss = ops_block_sum_128(wv * wv, s_red);
    const float inv = rsqrtf(ss / 128.0f + eps);
    s_buf[tid] = wv * inv * __ldg(knw + tid);
    __syncthreads();
    if (tid < 32) {
        float sn, cs;
        ops_rope_sincos_f64(grp_pos, tid, theta, sn, cs);
        const int p0 = 64 + tid * 2;
        const float x0 = s_buf[p0];
        const float x1 = s_buf[p0 + 1];
        s_buf[p0] = x0 * cs - x1 * sn;
        s_buf[p0 + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    kpool_dst[tid] = __half_as_ushort(__float2half(s_buf[tid]));
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_kvg_pool_write(
    const float* __restrict__ ik_f,
    const float* __restrict__ tk_nw,
    const uint8_t* __restrict__ w_kv_q8row,
    const uint8_t* __restrict__ w_kg_q8row,
    const float* __restrict__ ape,
    const float* __restrict__ knw,
    const int32_t* __restrict__ phys_dsa,
    uint16_t* __restrict__ kpool_f16,
    int g_tok0,
    int n_grp,
    int p0,
    float theta,
    float eps
) {
    __shared__ float s_ikh[4][128];
    __shared__ float s_acc[128];
    __shared__ float s_red[4];

    const int g_idx = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (g_idx >= n_grp) return;

    const int tok0 = g_tok0 + g_idx * 4;
    const int pos0 = p0 + tok0;
    const int phys_grp = __ldg(phys_dsa + tok0) >> 2;
    const float tw = __ldg(tk_nw + tid);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = __ldg(ik_f + (size_t)(tok0 + j) * 128 + tid);
        const float ss = ops_block_sum_128(x * x, s_red);
        s_ikh[j][tid] = x * rsqrtf(ss / 128.0f + eps) * tw;
    }
    __syncthreads();

    const float sc_v = __ldg(reinterpret_cast<const float*>(w_kv_q8row) + tid);
    const float sc_g = __ldg(reinterpret_cast<const float*>(w_kg_q8row) + tid);
    const uint32_t* qv4 = reinterpret_cast<const uint32_t*>(w_kv_q8row + 512 + (size_t)tid * 128);
    const uint32_t* qg4 = reinterpret_cast<const uint32_t*>(w_kg_q8row + 512 + (size_t)tid * 128);
    float iv0 = 0.0f, iv1 = 0.0f, iv2 = 0.0f, iv3 = 0.0f;
    float ig0 = 0.0f, ig1 = 0.0f, ig2 = 0.0f, ig3 = 0.0f;

    for (int k4 = 0; k4 < 32; ++k4) {
        const uint32_t wv = __ldg(qv4 + k4);
        const uint32_t wg = __ldg(qg4 + k4);
        const int k = k4 << 2;
        const float v0 = (float)(int8_t)(wv & 0xFFu);
        const float v1 = (float)(int8_t)((wv >> 8) & 0xFFu);
        const float v2 = (float)(int8_t)((wv >> 16) & 0xFFu);
        const float v3 = (float)(int8_t)(wv >> 24);
        const float g0 = (float)(int8_t)(wg & 0xFFu);
        const float g1 = (float)(int8_t)((wg >> 8) & 0xFFu);
        const float g2 = (float)(int8_t)((wg >> 16) & 0xFFu);
        const float g3 = (float)(int8_t)(wg >> 24);

        const float4 x0 = *reinterpret_cast<const float4*>(&s_ikh[0][k]);
        iv0 = fmaf(v0, x0.x, fmaf(v1, x0.y, fmaf(v2, x0.z, fmaf(v3, x0.w, iv0))));
        ig0 = fmaf(g0, x0.x, fmaf(g1, x0.y, fmaf(g2, x0.z, fmaf(g3, x0.w, ig0))));
        const float4 x1 = *reinterpret_cast<const float4*>(&s_ikh[1][k]);
        iv1 = fmaf(v0, x1.x, fmaf(v1, x1.y, fmaf(v2, x1.z, fmaf(v3, x1.w, iv1))));
        ig1 = fmaf(g0, x1.x, fmaf(g1, x1.y, fmaf(g2, x1.z, fmaf(g3, x1.w, ig1))));
        const float4 x2 = *reinterpret_cast<const float4*>(&s_ikh[2][k]);
        iv2 = fmaf(v0, x2.x, fmaf(v1, x2.y, fmaf(v2, x2.z, fmaf(v3, x2.w, iv2))));
        ig2 = fmaf(g0, x2.x, fmaf(g1, x2.y, fmaf(g2, x2.z, fmaf(g3, x2.w, ig2))));
        const float4 x3 = *reinterpret_cast<const float4*>(&s_ikh[3][k]);
        iv3 = fmaf(v0, x3.x, fmaf(v1, x3.y, fmaf(v2, x3.z, fmaf(v3, x3.w, iv3))));
        ig3 = fmaf(g0, x3.x, fmaf(g1, x3.y, fmaf(g2, x3.z, fmaf(g3, x3.w, ig3))));
    }

    const float l0 = ig0 * sc_g + __ldg(ape + 0 * 128 + tid);
    const float l1 = ig1 * sc_g + __ldg(ape + 1 * 128 + tid);
    const float l2 = ig2 * sc_g + __ldg(ape + 2 * 128 + tid);
    const float l3 = ig3 * sc_g + __ldg(ape + 3 * 128 + tid);
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));
    const float wv_sum = (((e0 * iv0 + e1 * iv1) + (e2 * iv2 + e3 * iv3)) * sc_v) * inv_s;

    ops_idx_pool_norm_rope_write(
        wv_sum, s_acc, s_red, knw, kpool_f16 + (size_t)phys_grp * 128, pos0, theta, eps, tid
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_ivg_write(
    const float* __restrict__ ik_f,
    const float* __restrict__ tk_nw,
    const uint8_t* __restrict__ w_kv_q8row,
    const uint8_t* __restrict__ w_kg_q8row,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ swa_rings,
    float* __restrict__ ivg_tail,
    int M,
    float eps
) {
    __shared__ float s_ikh[128];
    __shared__ float s_red[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;

    const float x = __ldg(ik_f + (size_t)m * 128 + tid);
    const float ss = ops_block_sum_128(x * x, s_red);
    s_ikh[tid] = x * rsqrtf(ss / 128.0f + eps) * __ldg(tk_nw + tid);
    __syncthreads();

    const float iv = ops_idx_q8row_dot128(w_kv_q8row, s_ikh, tid);
    const float ig = ops_idx_q8row_dot128(w_kg_q8row, s_ikh, tid);
    const int pos = __ldg(pos_arr + m);
    const int ring = __ldg(swa_rings + m);
    const size_t dst_off = ((size_t)ring * 16 + (size_t)(pos & 15)) * 256;
    ivg_tail[dst_off + tid] = iv;
    ivg_tail[dst_off + 128 + tid] = ig;
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_pool_from_tail(
    const float* __restrict__ ivg_tail,
    const float* __restrict__ ape,
    const float* __restrict__ knw,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ swa_rings,
    const int32_t* __restrict__ phys_dsa,
    uint16_t* __restrict__ kpool_f16,
    int M,
    float theta,
    float eps
) {
    __shared__ float s_acc[128];
    __shared__ float s_red[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;

    const int pos = __ldg(pos_arr + m);
    if ((pos & 3) != 3) return;

    const int ring = __ldg(swa_rings + m);
    const int slot_base = (pos & 15) & ~3;
    const int phys_grp = __ldg(phys_dsa + m) >> 2;
    const int grp_pos = pos - 3;
    const float* base = ivg_tail + ((size_t)ring * 16 + (size_t)slot_base) * 256;

    const float iv0 = __ldg(base + 0 * 256 + tid);
    const float iv1 = __ldg(base + 1 * 256 + tid);
    const float iv2 = __ldg(base + 2 * 256 + tid);
    const float iv3 = __ldg(base + 3 * 256 + tid);
    const float l0 = __ldg(base + 0 * 256 + 128 + tid) + __ldg(ape + 0 * 128 + tid);
    const float l1 = __ldg(base + 1 * 256 + 128 + tid) + __ldg(ape + 1 * 128 + tid);
    const float l2 = __ldg(base + 2 * 256 + 128 + tid) + __ldg(ape + 2 * 128 + tid);
    const float l3 = __ldg(base + 3 * 256 + 128 + tid) + __ldg(ape + 3 * 128 + tid);
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));
    const float wv_sum = ((e0 * iv0 + e1 * iv1) + (e2 * iv2 + e3 * iv3)) * inv_s;

    ops_idx_pool_norm_rope_write(
        wv_sum, s_acc, s_red, knw, kpool_f16 + (size_t)phys_grp * 128, grp_pos, theta, eps, tid
    );
}

extern "C" __global__ __launch_bounds__(64, 8) void k_idx_q_rope_f16(
    const float* __restrict__ iq_f32,
    uint16_t* __restrict__ iq_f16,
    const int32_t* __restrict__ pos_arr,
    int n_ih,
    int M,
    float theta
) {
    const int h = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= n_ih || m >= M) return;

    const size_t base = ((size_t)m * (size_t)n_ih + (size_t)h) * 128;
    if (tid < 32) {
        const float2 v = __ldg(reinterpret_cast<const float2*>(iq_f32 + base) + tid);
        reinterpret_cast<__half2*>(iq_f16 + base)[tid] = __floats2half2_rn(v.x, v.y);
    } else {
        const int i = tid - 32;
        const int pos = __ldg(pos_arr + m);
        float sn, cs;
        ops_rope_sincos_f64(pos, i, theta, sn, cs);
        const float2 v = __ldg(reinterpret_cast<const float2*>(iq_f32 + base + 64) + i);
        const float r0 = v.x * cs - v.y * sn;
        const float r1 = v.x * sn + v.y * cs;
        reinterpret_cast<__half2*>(iq_f16 + base + 64)[i] = __floats2half2_rn(r0, r1);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_score_tc(
    const uint16_t* __restrict__ iq_f16,
    const float* __restrict__ hw_f32,
    const uint16_t* __restrict__ kpool_f16,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ scores_out,
    int max_blocks,
    int bt_stride,
    int block_size,
    int max_g,
    int index_topk,
    int kpool,
    int M
) {
    __shared__ __half s_q[16][136];
    __shared__ __half s_k[32][136];
    __shared__ float s_hw[16];

    const int tid_all = (int)threadIdx.x;
    const int n_top = index_topk / kpool - 1;
    const float hscale = 0.02209708691207961f;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int grp_per_blk = block_size / kpool;
    const int gmask = grp_per_blk - 1;
    const bool gpow2 = (grp_per_blk > 0) && ((grp_per_blk & gmask) == 0);
    const int gshift = gpow2 ? (__ffs(grp_per_blk) - 1) : 0;
    const uint2 zero2 = make_uint2(0u, 0u);

    if (bt_stride == 0 && M >= 8) {
        const int m0 = (int)blockIdx.x * 8;
        const int q_cnt = min(8, M - m0);
        if (q_cnt <= 0) return;

        int grp_max = 0;
        for (int qi = 0; qi < q_cnt; ++qi) {
            const int gq = __ldg(pos_arr + m0 + qi) / kpool;
            if (gq > grp_max) grp_max = gq;
        }
        if (grp_max <= n_top) return;

        for (int g_base = (int)blockIdx.y * 32; g_base < grp_max; g_base += (int)gridDim.y * 32) {
            for (int j = 0; j < 8; ++j) {
                const int g_loc = warp * 8 + j;
                const int g = g_base + g_loc;
                uint2* dst2 = reinterpret_cast<uint2*>(&s_k[g_loc][0]);
                if (g < grp_max) {
                    const int blk_idx = gpow2 ? (g >> gshift) : (g / grp_per_blk);
                    const int blk_off = gpow2 ? (g & gmask) : (g % grp_per_blk);
                    const int phys_grp = (blk_idx < max_blocks)
                        ? ((__ldg(block_tables + blk_idx) * grp_per_blk) + blk_off)
                        : 0;
                    const uint2* src2 = reinterpret_cast<const uint2*>(kpool_f16 + (size_t)phys_grp * 128);
                    dst2[lane] = __ldg(src2 + lane);
                } else {
                    dst2[lane] = zero2;
                }
            }
            __syncthreads();

            for (int qi = 0; qi < q_cnt; ++qi) {
                const int m_q = m0 + qi;
                const int grp_q = __ldg(pos_arr + m_q) / kpool;
                if (grp_q <= n_top || g_base >= grp_q) continue;

                if (tid_all < 16) {
                    s_hw[tid_all] = __ldg(hw_f32 + (size_t)m_q * 16 + tid_all) * hscale;
                }
                const uint4* q4_src = reinterpret_cast<const uint4*>(iq_f16 + (size_t)m_q * 2048);
                for (int idx = tid_all; idx < 256; idx += 128) {
                    const int r = idx >> 4;
                    const int c8 = (idx & 15) << 3;
                    *reinterpret_cast<uint4*>(&s_q[r][c8]) = __ldg(q4_src + idx);
                }
                __syncthreads();

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (int k = 0; k < 128; k += 8) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[groupID][k + tid * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[groupID + 8][k + tid * 2]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[warp * 8 + groupID][k + tid * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(b0)
                    );
                }

                const float w0 = s_hw[groupID];
                const float w1 = s_hw[groupID + 8];
                float v_even = fmaxf(0.0f, d0) * w0 + fmaxf(0.0f, d2) * w1;
                float v_odd  = fmaxf(0.0f, d1) * w0 + fmaxf(0.0f, d3) * w1;
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 4);
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 8);
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 16);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 4);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 8);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 16);

                if (groupID == 0) {
                    float* out_row = scores_out + (size_t)m_q * (size_t)max_g;
                    const int g0 = g_base + warp * 8 + tid * 2;
                    if (g0 < grp_q) out_row[g0] = v_even;
                    if (g0 + 1 < grp_q) out_row[g0 + 1] = v_odd;
                }
                __syncthreads();
            }
        }
        return;
    }

    const int m = (int)blockIdx.x;
    if (m >= M) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (grp <= n_top) return;

    if (tid_all < 16) {
        s_hw[tid_all] = __ldg(hw_f32 + (size_t)m * 16 + tid_all) * hscale;
    }
    const uint4* q4_src = reinterpret_cast<const uint4*>(iq_f16 + (size_t)m * 2048);
    for (int idx = tid_all; idx < 256; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&s_q[r][c8]) = __ldg(q4_src + idx);
    }

    const int32_t* bt_row = block_tables + (size_t)m * (size_t)bt_stride;
    float* out_row = scores_out + (size_t)m * (size_t)max_g;

    for (int g_base = (int)blockIdx.y * 32; g_base < grp; g_base += (int)gridDim.y * 32) {
        for (int j = 0; j < 8; ++j) {
            const int g_loc = warp * 8 + j;
            const int g = g_base + g_loc;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_k[g_loc][0]);
            if (g < grp) {
                const int blk_idx = gpow2 ? (g >> gshift) : (g / grp_per_blk);
                const int blk_off = gpow2 ? (g & gmask) : (g % grp_per_blk);
                const int phys_grp = (blk_idx < max_blocks)
                    ? ((__ldg(bt_row + blk_idx) * grp_per_blk) + blk_off)
                    : 0;
                const uint2* src2 = reinterpret_cast<const uint2*>(kpool_f16 + (size_t)phys_grp * 128);
                dst2[lane] = __ldg(src2 + lane);
            } else {
                dst2[lane] = zero2;
            }
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 128; k += 8) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[groupID][k + tid * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[groupID + 8][k + tid * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[warp * 8 + groupID][k + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(b0)
            );
        }

        const float hw0 = s_hw[groupID];
        const float hw1 = s_hw[groupID + 8];
        float ev = fmaxf(d0, 0.0f) * hw0 + fmaxf(d2, 0.0f) * hw1;
        float od = fmaxf(d1, 0.0f) * hw0 + fmaxf(d3, 0.0f) * hw1;
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 4);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 4);
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 8);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 8);
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 16);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 16);
        if (groupID == 0) {
            const int g_ev = g_base + warp * 8 + tid * 2;
            if (g_ev < grp) out_row[g_ev] = ev;
            if (g_ev + 1 < grp) out_row[g_ev + 1] = od;
        }
        if (g_base + (int)gridDim.y * 32 < grp) __syncthreads();
    }
}

__device__ __forceinline__ uint32_t ops_f32_to_ord(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void ops_radix_find_bucket_2048(
    const uint32_t* s_hist,
    uint32_t* s_scan,
    uint32_t* s_meta,
    uint32_t rem,
    int tid
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_hi = 2047 - tid * 8;
    uint32_t loc = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        loc += s_hist[b_hi - j];
    }
    uint32_t val = loc;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, val, d);
        if (lane >= d) val += t;
    }
    if (lane == 31) s_scan[warp] = val;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t c = s_scan[w];
            s_scan[w] = run;
            run += c;
        }
    }
    __syncthreads();
    uint32_t before = s_scan[warp] + (val - loc);
    if (before < rem && before + loc >= rem) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t c = s_hist[b_hi - j];
            if (before + c >= rem) {
                s_meta[0] = (uint32_t)(b_hi - j);
                s_meta[1] = rem - before;
                break;
            }
            before += c;
        }
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_topk511(
    const float* __restrict__ scores,
    const int32_t* __restrict__ pos_arr,
    int32_t* __restrict__ top_g_out,
    int max_g,
    int n_top,
    int index_topk,
    int kpool,
    int M
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    __shared__ uint32_t s_meta[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M || n_top <= 0) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (pos < index_topk || grp <= n_top) return;

    const float* row = scores + (size_t)m * (size_t)max_g;
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < grp; g += 256) {
        atomicAdd(&s_hist[ops_f32_to_ord(__ldg(row + g)) >> 21], 1u);
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, (uint32_t)n_top, tid);
    const uint32_t b0 = s_meta[0];
    const uint32_t rem1 = s_meta[1];

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < grp; g += 256) {
        const uint32_t ord = ops_f32_to_ord(__ldg(row + g));
        if ((ord >> 21) == b0) {
            atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem1, tid);
    const uint32_t b1 = s_meta[0];
    const uint32_t rem2 = s_meta[1];
    const uint32_t hi22 = (b0 << 11) | b1;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < grp; g += 256) {
        const uint32_t ord = ops_f32_to_ord(__ldg(row + g));
        if ((ord >> 10) == hi22) {
            atomicAdd(&s_hist[1024u + (ord & 0x3FFu)], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem2, tid);
    const uint32_t b2 = s_meta[0] - 1024u;
    const uint32_t need_eq = s_meta[1];
    const uint32_t thresh = (hi22 << 10) | b2;
    const uint32_t gt_total = (uint32_t)n_top - need_eq;

    if (tid == 0) {
        s_meta[2] = 0u;
        s_meta[3] = 0u;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;
    int32_t* out_row = top_g_out + (size_t)m * (size_t)n_top;

    for (int g0 = 0; g0 < grp; g0 += 256) {
        const int g = g0 + tid;
        const uint32_t ord = (g < grp) ? ops_f32_to_ord(__ldg(row + g)) : 0u;
        const bool is_gt = (g < grp) && (ord > thresh);
        const bool is_eq = (g < grp) && (ord == thresh);
        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            s_gt[warp] = __popc(m_gt);
            s_eq[warp] = __popc(m_eq);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rg = s_meta[2];
            uint32_t re = s_meta[3];
            for (int w = 0; w < 8; ++w) {
                const uint32_t cg = s_gt[w];
                const uint32_t ce = s_eq[w];
                s_gt[w] = rg;
                s_eq[w] = re;
                rg += cg;
                re += ce;
            }
            s_meta[2] = rg;
            s_meta[3] = re;
        }
        __syncthreads();
        if (is_gt) {
            const uint32_t pos_gt = s_gt[warp] + (uint32_t)__popc(m_gt & lo_mask);
            if (pos_gt < gt_total) out_row[pos_gt] = g;
        }
        if (is_eq) {
            const uint32_t pos_eq = s_eq[warp] + (uint32_t)__popc(m_eq & lo_mask);
            if (pos_eq < need_eq) out_row[gt_total + pos_eq] = g;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_build_union_mask(
    const int32_t* __restrict__ top_g,
    uint32_t* __restrict__ g_bits_ws,
    int32_t* __restrict__ u_groups,
    uint32_t* __restrict__ u_masks,
    int32_t* __restrict__ u_counts,
    int p0,
    int sub_m,
    int max_g,
    int n_top,
    int kpool,
    int n_blks
) {
    __shared__ uint32_t s_cnt[8];
    __shared__ uint32_t s_tot;

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (b >= n_blks) return;

    const int q0 = b * 32;
    const int bq = min(32, sub_m - q0);
    if (bq <= 0) {
        if (tid == 0) u_counts[b] = 0;
        return;
    }

    const int pos_max_blk = p0 + q0 + bq - 1;
    const int n_grp_blk = min(max_g, (pos_max_blk / kpool) + 1);
    uint32_t* bits = g_bits_ws + (size_t)b * (size_t)max_g;
    int32_t* ug_b = u_groups + (size_t)b * (size_t)max_g;
    uint32_t* um_b = u_masks + (size_t)b * (size_t)max_g;

    for (int g = tid; g < n_grp_blk; g += 256) bits[g] = 0u;
    __syncthreads();

    const int stride = n_top + 1;
    const int total_pairs = bq * stride;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        const int q = idx / stride;
        const int k = idx - q * stride;
        const int pos_q = p0 + q0 + q;
        const int grp_q = pos_q / kpool;
        if (grp_q <= n_top) {
            if (k <= grp_q && k < n_grp_blk) {
                atomicOr(&bits[k], 1u << q);
            }
        } else {
            const int g = (k < n_top) ? __ldg(top_g + (size_t)(q0 + q) * (size_t)n_top + k) : grp_q;
            if (g >= 0 && g < n_grp_blk) {
                atomicOr(&bits[g], 1u << q);
            }
        }
    }
    __syncthreads();

    if (tid == 0) s_tot = 0u;
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;
    for (int g0 = 0; g0 < n_grp_blk; g0 += 256) {
        const int g = g0 + tid;
        const uint32_t mask = (g < n_grp_blk) ? bits[g] : 0u;
        const bool nz = (mask != 0u);
        const uint32_t m_nz = __ballot_sync(0xFFFFFFFFu, nz);
        if (lane == 0) s_cnt[warp] = __popc(m_nz);
        __syncthreads();
        if (tid == 0) {
            uint32_t r = s_tot;
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = s_cnt[w];
                s_cnt[w] = r;
                r += c;
            }
            s_tot = r;
        }
        __syncthreads();
        if (nz) {
            const uint32_t out_u = s_cnt[warp] + (uint32_t)__popc(m_nz & lo_mask);
            ug_b[out_u] = g;
            um_b[out_u] = mask;
        }
        __syncthreads();
    }
    if (tid == 0) u_counts[b] = (int32_t)s_tot;
}

extern "C" __global__ __launch_bounds__(256) void k_kv_gather_sparse_f16(
    const uint8_t* __restrict__ cache,
    uint16_t* __restrict__ k_tile_f16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ u_groups,
    int block_size,
    int kv_q8,
    int kpool,
    int u0,
    int n_u_tile,
    int pos_max_blk
) {
    const int j = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int k_len = n_u_tile * kpool;
    if (j >= k_len) return;

    const int u_idx = j / kpool;
    const int sub = j - u_idx * kpool;
    const int g = __ldg(u_groups + u0 + u_idx);
    const int kp = g * kpool + sub;
    uint16_t* dst = k_tile_f16 + (size_t)j * 576;

    if (kp < 0 || kp > pos_max_blk) {
        if (tid < 72) {
            reinterpret_cast<uint4*>(dst)[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int slot = bpow2
        ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
        : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size));
    const size_t rb = kv_q8 ? 656 : 1152;
    const uint8_t* row = cache + (size_t)slot * rb;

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

extern "C" __global__ __launch_bounds__(256) void k_mla_tile_softmax_sparse_f32_f16(
    const float* __restrict__ s_tile,
    uint16_t* __restrict__ p_tile,
    float* __restrict__ m_state,
    float* __restrict__ l_state,
    float* __restrict__ tile_corr,
    const int32_t* __restrict__ u_groups,
    const uint32_t* __restrict__ u_masks,
    int h0,
    int hc,
    int q0,
    int bq,
    int m_stride,
    int k_len,
    int u0,
    int p0_blk,
    int kpool
) {
    __shared__ float sh[8];
    __shared__ float s_nm;
    const int h_rel = (int)blockIdx.x;
    const int q_loc = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h_rel >= hc || q_loc >= bq) return;

    const int h = h0 + h_rel;
    const int q_pos = p0_blk + q_loc;
    const uint32_t q_bit = 1u << q_loc;
    const size_t row_off = ((size_t)h_rel * (size_t)bq + (size_t)q_loc) * (size_t)k_len;
    const float* s_row = s_tile + row_off;
    uint16_t* p_row = p_tile + row_off;

    float tmax = -3.0e38f;
    for (int j = tid; j < k_len; j += 256) {
        const int u_idx = j / kpool;
        const int sub = j - u_idx * kpool;
        if ((__ldg(u_masks + u0 + u_idx) & q_bit) != 0u) {
            const int kp = __ldg(u_groups + u0 + u_idx) * kpool + sub;
            if (kp <= q_pos) {
                tmax = fmaxf(tmax, __ldg(s_row + j));
            }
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

    const float row_tmax = s_nm;
    if (row_tmax <= -1.0e37f) {
        if (tid == 0) tile_corr[(size_t)h_rel * (size_t)bq + (size_t)q_loc] = 1.0f;
        for (int j = tid; j < k_len; j += 256) p_row[j] = 0u;
        return;
    }

    const size_t st_idx = (size_t)h * (size_t)m_stride + (size_t)(q0 + q_loc);
    const float old_m = m_state[st_idx];
    const float nm = fmaxf(old_m, row_tmax);
    float lsum = 0.0f;
    for (int j = tid; j < k_len; j += 256) {
        const int u_idx = j / kpool;
        const int sub = j - u_idx * kpool;
        const bool ok = ((__ldg(u_masks + u0 + u_idx) & q_bit) != 0u)
            && (__ldg(u_groups + u0 + u_idx) * kpool + sub <= q_pos);
        if (ok) {
            const float p = expf(__ldg(s_row + j) - nm);
            lsum += p;
            p_row[j] = __half_as_ushort(__float2half(p));
        } else {
            p_row[j] = 0u;
        }
    }
    const float tile_l = block_sum_256(lsum, sh);
    if (tid == 0) {
        const float corr = expf(old_m - nm);
        m_state[st_idx] = nm;
        l_state[st_idx] = l_state[st_idx] * corr + tile_l;
        tile_corr[(size_t)h_rel * (size_t)bq + (size_t)q_loc] = corr;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_paged_attn_sparse_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ top_g,
    int max_blocks,
    int block_size,
    int n_top,
    int index_topk,
    int kpool,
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
    const int grp = (pos >= 0) ? (pos / kpool) : 0;
    const bool use_sparse = (pos >= index_topk) && (grp > n_top);
    const int n_top_keys = n_top * kpool;
    const int n_own = (pos >= 0) ? (pos - grp * kpool + 1) : 0;
    const int n_total = (pos >= 0) ? (use_sparse ? (n_top_keys + n_own) : (pos + 1)) : 0;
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

    const int32_t* bt_row = block_tables + (size_t)m * (size_t)max_blocks;
    const int32_t* top_row = top_g + (size_t)m * (size_t)n_top;
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int idx = k0 + warp;
            int kp;
            if (use_sparse) {
                if (idx < n_top_keys) {
                    const int gi = idx / kpool;
                    const int sub = idx - gi * kpool;
                    kp = __ldg(top_row + gi) * kpool + sub;
                } else {
                    kp = grp * kpool + (idx - n_top_keys);
                }
            } else {
                kp = idx;
            }
            const int slot = bpow2
                ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size));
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

