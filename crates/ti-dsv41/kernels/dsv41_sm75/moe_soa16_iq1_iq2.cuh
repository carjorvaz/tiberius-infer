extern "C" {

__global__ void k_repack_iq1_m_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 56;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;

    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = ib * 4;
    const int qh_off0 = 32 + ib * 2;
    const int sc_w16 = ib >> 1;
    const int sc_sh6 = (ib & 1) ? 6 : 0;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 896;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 56;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 56;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 56;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 56;

        uint32_t ql[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = q_base + l;
            ql[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8)
                  | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);

        const uint32_t b0_0 = r0[qh_off0],     b0_1 = r1[qh_off0],     b0_2 = r2[qh_off0],     b0_3 = r3[qh_off0];
        const uint32_t b1_0 = r0[qh_off0 + 1], b1_1 = r1[qh_off0 + 1], b1_2 = r2[qh_off0 + 1], b1_3 = r3[qh_off0 + 1];
        const uint32_t h0 = (b0_0 & 0xfu) | ((b0_1 & 0xfu) << 4) | ((b0_2 & 0xfu) << 8) | ((b0_3 & 0xfu) << 12);
        const uint32_t h1 = (b0_0 >> 4)   | ((b0_1 >> 4) << 4)   | ((b0_2 >> 4) << 8)   | ((b0_3 >> 4) << 12);
        const uint32_t h2 = (b1_0 & 0xfu) | ((b1_1 & 0xfu) << 4) | ((b1_2 & 0xfu) << 8) | ((b1_3 & 0xfu) << 12);
        const uint32_t h3 = (b1_0 >> 4)   | ((b1_1 >> 4) << 4)   | ((b1_2 >> 4) << 8)   | ((b1_3 >> 4) << 12);
        reinterpret_cast<uint2*>(blk_dst + 512)[lane] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));

        if (ib == 0) {
            auto ext_d = [](const uint8_t* rk) -> uint32_t {
                const uint2 sc = *reinterpret_cast<const uint2*>(rk + 48);
                return ((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u)
                     | ((sc.y >> 4)  & 0x0f00u) | ((sc.y >> 16) & 0xf000u);
            };
            const uint32_t d01 = ext_d(r0) | (ext_d(r1) << 16);
            const uint32_t d23 = ext_d(r2) | (ext_d(r3) << 16);
            reinterpret_cast<uint2*>(blk_dst + 768)[g] = make_uint2(d01, d23);
        }

        const uint32_t s0_6 = ((uint32_t)reinterpret_cast<const uint16_t*>(r0 + 48)[sc_w16] >> sc_sh6) & 0x3fu;
        const uint32_t s1_6 = ((uint32_t)reinterpret_cast<const uint16_t*>(r1 + 48)[sc_w16] >> sc_sh6) & 0x3fu;
        const uint32_t s2_6 = ((uint32_t)reinterpret_cast<const uint16_t*>(r2 + 48)[sc_w16] >> sc_sh6) & 0x3fu;
        const uint32_t s3_6 = ((uint32_t)reinterpret_cast<const uint16_t*>(r3 + 48)[sc_w16] >> sc_sh6) & 0x3fu;
        const uint32_t sc24 = s0_6 | (s1_6 << 6) | (s2_6 << 12) | (s3_6 << 18);

        const uint32_t sc_next = __shfl_sync(0xffffffffu, sc24, (g << 3) | ((ib + 1) & 7));
        uint32_t* sc_dst = reinterpret_cast<uint32_t*>(blk_dst + 800 + g * 24);
        if (ib == 0)      sc_dst[0] = sc24 | (sc_next << 24);
        else if (ib == 1) sc_dst[1] = (sc24 >> 8) | (sc_next << 16);
        else if (ib == 2) sc_dst[2] = (sc24 >> 16) | (sc_next << 8);
        else if (ib == 4) sc_dst[3] = sc24 | (sc_next << 24);
        else if (ib == 5) sc_dst[4] = (sc24 >> 8) | (sc_next << 16);
        else if (ib == 6) sc_dst[5] = (sc24 >> 16) | (sc_next << 8);
    }
}

__global__ void k_repack_iq2_xxs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 66;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;

    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int g_base = 2 + ib * 8;
    const int a_off = 6 + ib * 8;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 1056;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 66;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 66;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 66;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 66;

        uint32_t ql[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = g_base + l;
            ql[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8)
                  | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);

        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(r0 + a_off);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(r1 + a_off);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(r2 + a_off);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(r3 + a_off);
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(
            (uint32_t)p0[0] | ((uint32_t)p0[1] << 16),
            (uint32_t)p1[0] | ((uint32_t)p1[1] << 16),
            (uint32_t)p2[0] | ((uint32_t)p2[1] << 16),
            (uint32_t)p3[0] | ((uint32_t)p3[1] << 16)
        );

        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1024)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq2_xs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 74;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;

    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = ib * 4;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 1184;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 74;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 74;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 74;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 74;

        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(r0 + 2) + q_base;
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(r1 + 2) + q_base;
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(r2 + 2) + q_base;
        const uint16_t* q3 = reinterpret_cast<const uint16_t*>(r3 + 2) + q_base;

        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(
            (uint32_t)q0[0] | ((uint32_t)q1[0] << 16),
            (uint32_t)q2[0] | ((uint32_t)q3[0] << 16),
            (uint32_t)q0[1] | ((uint32_t)q1[1] << 16),
            (uint32_t)q2[1] | ((uint32_t)q3[1] << 16)
        );
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(
            (uint32_t)q0[2] | ((uint32_t)q1[2] << 16),
            (uint32_t)q2[2] | ((uint32_t)q3[2] << 16),
            (uint32_t)q0[3] | ((uint32_t)q1[3] << 16),
            (uint32_t)q2[3] | ((uint32_t)q3[3] << 16)
        );
        const uint32_t sc4 = (uint32_t)r0[66 + ib]
                           | ((uint32_t)r1[66 + ib] << 8)
                           | ((uint32_t)r2[66 + ib] << 16)
                           | ((uint32_t)r3[66 + ib] << 24);
        reinterpret_cast<uint32_t*>(blk_dst + 1024)[lane] = sc4;

        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1152)[g] = make_uint2(d01, d23);
        }
    }
}

#define PICK6_SOA(h, p0, p1, p2, p3, p4, p5) \
    ((h) == 0 ? (p0) : (h) == 1 ? (p1) : (h) == 2 ? (p2) : (h) == 3 ? (p3) : (h) == 4 ? (p4) : (p5))

__global__ void __launch_bounds__(256, 4) k_moe6_iq1_m_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;

    const uint2 saved_g = (threadIdx.x < 64) ? s_grid[threadIdx.x] : make_uint2(0u, 0u);
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 896;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 q8_0 = __ldg(qp + 0);
            const int2 q8_1 = __ldg(qp + 1);
            const int2 q8_2 = __ldg(qp + 2);
            const int2 q8_3 = __ldg(qp + 3);
            const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));
            const int sq1 = __dp4a(0x01010101, q8_1.x, __dp4a(0x01010101, q8_1.y, 0));
            const int sq2 = __dp4a(0x01010101, q8_2.x, __dp4a(0x01010101, q8_2.y, 0));
            const int sq3 = __dp4a(0x01010101, q8_3.x, __dp4a(0x01010101, q8_3.y, 0));
            iq1m_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 896, lane, g, sc_w0, sc_w1, sc_bsh, s_grid,
                q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.125f;
        const float v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f;
        const float v3 = warp_reduce_sum8(a3) * 0.125f;

        __syncthreads();
        float* s_gu = reinterpret_cast<float*>(s_grid);
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) {
            __syncthreads();
            if (threadIdx.x < 64) s_grid[threadIdx.x] = saved_g;
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq1_m_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 896;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 q8_0 = __ldg(qp + 0);
            const int2 q8_1 = __ldg(qp + 1);
            const int2 q8_2 = __ldg(qp + 2);
            const int2 q8_3 = __ldg(qp + 3);
            const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));
            const int sq1 = __dp4a(0x01010101, q8_1.x, __dp4a(0x01010101, q8_1.y, 0));
            const int sq2 = __dp4a(0x01010101, q8_2.x, __dp4a(0x01010101, q8_2.y, 0));
            const int sq3 = __dp4a(0x01010101, q8_3.x, __dp4a(0x01010101, q8_3.y, 0));
            iq1m_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 896, lane, g, sc_w0, sc_w1, sc_bsh, s_grid,
                q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xxs_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[256];
    __shared__ float s_gu[128];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1056;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2xxs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1056, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.125f;
        const float v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f;
        const float v3 = warp_reduce_sum8(a3) * 0.125f;

        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xxs_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint2 s_grid[256];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1056;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2xxs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1056, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xs_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[512];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1184;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2xs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1184, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.125f;
        const float v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f;
        const float v3 = warp_reduce_sum8(a3) * 0.125f;

        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xs_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1184;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2xs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1184, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__device__ __forceinline__ void iq1m_soa16_v2_grouped_row(
    int R,
    const uint4 qs4, const uint2 qh4, const uint32_t sc24, const float dw,
    const uint2* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int qs_sh  = R * 8;
    const int qh_sh0 = R * 4;
    const int qh_sh1 = 16 + R * 4;
    const uint32_t sgn0 = 8u << qh_sh0;
    const uint32_t sgn1 = 8u << qh_sh1;
    const int ls_lo = (int)((((sc24 >> (R * 6)) & 7u) << 1) | 1u);
    const int ls_hi = (int)((((sc24 >> (R * 6 + 3)) & 7u) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            int dp_lo = 0;
            {
                const int2 q0 = __ldg(qp + 0);
                const int sq0 = __dp4a(0x01010101, q0.x, __dp4a(0x01010101, q0.y, 0));
                const uint2 g0 = s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)];
                dp_lo = __dp4a((int)g0.x, q0.x, __dp4a((int)g0.y, q0.y, (qh4.x & sgn0) ? -sq0 : sq0));
            }
            {
                const int2 q1 = __ldg(qp + 1);
                const int sq1 = __dp4a(0x01010101, q1.x, __dp4a(0x01010101, q1.y, 0));
                const uint2 g1 = s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)];
                dp_lo = __dp4a((int)g1.x, q1.x, __dp4a((int)g1.y, q1.y, dp_lo + ((qh4.x & sgn1) ? -sq1 : sq1)));
            }
            int dp_hi = 0;
            {
                const int2 q2 = __ldg(qp + 2);
                const int sq2 = __dp4a(0x01010101, q2.x, __dp4a(0x01010101, q2.y, 0));
                const uint2 g2 = s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)];
                dp_hi = __dp4a((int)g2.x, q2.x, __dp4a((int)g2.y, q2.y, (qh4.y & sgn0) ? -sq2 : sq2));
            }
            {
                const int2 q3 = __ldg(qp + 3);
                const int sq3 = __dp4a(0x01010101, q3.x, __dp4a(0x01010101, q3.y, 0));
                const uint2 g3 = s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)];
                dp_hi = __dp4a((int)g3.x, q3.x, __dp4a((int)g3.y, q3.y, dp_hi + ((qh4.y & sgn1) ? -sq3 : sq3)));
            }
            const float dwy = dw * dy;
            acc[m] = fmaf(dwy, (float)(ls_lo * dp_lo), acc[m]);
            acc[m] = fmaf(dwy, (float)(ls_hi * dp_hi), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq2xxs_soa16_v2_grouped_row(
    int R,
    const uint4 qs4, const uint32_t a1, const float dw,
    const uint2* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int qs_sh = R * 8;
    const int ls = (int)(((a1 >> 28) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            int dp = dp8_iq2_s7(s_grid[(qs4.x >> qs_sh) & 0xffu], a1 & 127u, __ldg(qp + 0), 0);
            dp = dp8_iq2_s7(s_grid[(qs4.y >> qs_sh) & 0xffu], (a1 >> 7) & 127u, __ldg(qp + 1), dp);
            dp = dp8_iq2_s7(s_grid[(qs4.z >> qs_sh) & 0xffu], (a1 >> 14) & 127u, __ldg(qp + 2), dp);
            dp = dp8_iq2_s7(s_grid[(qs4.w >> qs_sh) & 0xffu], (a1 >> 21) & 127u, __ldg(qp + 3), dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq2xs_soa16_v2_grouped_row(
    int R,
    const uint4 qs_lo, const uint4 qs_hi, const uint32_t sc4, const float dw,
    const uint2* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int q_sh = (R & 1) * 16;
    const uint32_t sc_b = (sc4 >> (R * 8)) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const uint32_t q0 = (((R < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
            const uint32_t q1 = (((R < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
            const uint32_t q2 = (((R < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
            const uint32_t q3 = (((R < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
            int dp_lo = dp8_iq2_s7(s_grid[q0 & 511u], q0 >> 9, __ldg(qp + 0), 0);
            dp_lo = dp8_iq2_s7(s_grid[q1 & 511u], q1 >> 9, __ldg(qp + 1), dp_lo);
            int dp_hi = dp8_iq2_s7(s_grid[q2 & 511u], q2 >> 9, __ldg(qp + 2), 0);
            dp_hi = dp8_iq2_s7(s_grid[q3 & 511u], q3 >> 9, __ldg(qp + 3), dp_hi);
            const float dwy = dw * dy;
            acc[m] = fmaf(dwy, (float)(ls_lo * dp_lo), acc[m]);
            acc[m] = fmaf(dwy, (float)(ls_hi * dp_hi), acc[m]);
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq1_m_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;

    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 896;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 768) + g);
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(bp + 800 + g * 24);
            const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq1m_soa16_v2_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq1m_soa16_v2_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq1m_soa16_v2_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq1m_soa16_v2_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        __syncthreads();
        float* s_gu = reinterpret_cast<float*>(s_grid);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) {
            __syncthreads();
            const uint64_t ge_r = __ldg(iq1s_grid + threadIdx.x);
            s_grid[threadIdx.x] = make_uint2(iq1m_scale8_u32((uint32_t)ge_r), iq1m_scale8_u32((uint32_t)(ge_r >> 32)));
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq1_m_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq1s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 896;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 768) + g);
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(bp + 800 + g * 24);
            const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq1m_soa16_v2_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq1m_soa16_v2_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq1m_soa16_v2_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq1m_soa16_v2_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[256];
    __shared__ float s_gu[512];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1056;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_v2_grouped_row(0, qs4, a4.x, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2xxs_soa16_v2_grouped_row(1, qs4, a4.y, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2xxs_soa16_v2_grouped_row(2, qs4, a4.z, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2xxs_soa16_v2_grouped_row(3, qs4, a4.w, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq2_xxs_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[256];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1056;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_v2_grouped_row(0, qs4, a4.x, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2xxs_soa16_v2_grouped_row(1, qs4, a4.y, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2xxs_soa16_v2_grouped_row(2, qs4, a4.z, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2xxs_soa16_v2_grouped_row(3, qs4, a4.w, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[512];
    __shared__ float s_gu[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1184;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_v2_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2xs_soa16_v2_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2xs_soa16_v2_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2xs_soa16_v2_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq2_xs_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1184;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_v2_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2xs_soa16_v2_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2xs_soa16_v2_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2xs_soa16_v2_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq1_m_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid,
    int M, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 896;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 768) + g);
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(bp + 800 + g * 24);
            const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq1m_soa16_v2_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq1m_soa16_v2_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq1m_soa16_v2_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq1m_soa16_v2_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq2_xxs_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xxs_grid,
    int M, int N, int K
) {
    __shared__ uint2 s_grid[256];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1056;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_v2_grouped_row(0, qs4, a4.x, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq2xxs_soa16_v2_grouped_row(1, qs4, a4.y, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq2xxs_soa16_v2_grouped_row(2, qs4, a4.z, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq2xxs_soa16_v2_grouped_row(3, qs4, a4.w, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq2_xs_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xs_grid,
    int M, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1184;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_v2_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq2xs_soa16_v2_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq2xs_soa16_v2_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq2xs_soa16_v2_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__device__ __forceinline__ void store_dequant8_f16_iq1m(
    __half* dst, uint2 gv, float dl, float delta
) {
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(dl * ((float)(int8_t)(gv.x & 0xffu) + delta),       dl * ((float)(int8_t)((gv.x >> 8) & 0xffu) + delta));
    p[1] = __floats2half2_rn(dl * ((float)(int8_t)((gv.x >> 16) & 0xffu) + delta), dl * ((float)(int8_t)((gv.x >> 24) & 0xffu) + delta));
    p[2] = __floats2half2_rn(dl * ((float)(int8_t)(gv.y & 0xffu) + delta),       dl * ((float)(int8_t)((gv.y >> 8) & 0xffu) + delta));
    p[3] = __floats2half2_rn(dl * ((float)(int8_t)((gv.y >> 16) & 0xffu) + delta), dl * ((float)(int8_t)((gv.y >> 24) & 0xffu) + delta));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void store_dequant8_f16_iq2(
    __half* dst, uint2 gv, uint32_t s7, float db
) {
    const uint32_t s_lo = s7 & 0x0fu;
    const uint32_t s_hi = (s7 >> 4) | ((0x34cb0u >> ((s7 ^ (s7 >> 4)) & 15u)) & 8u);
    const uint32_t w0 = (uint32_t)apply_sign4_i8_v2(gv.x, s_lo);
    const uint32_t w1 = (uint32_t)apply_sign4_i8_v2(gv.y, s_hi);
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(db * (float)(int8_t)(w0 & 0xffu),       db * (float)(int8_t)((w0 >> 8) & 0xffu));
    p[1] = __floats2half2_rn(db * (float)(int8_t)((w0 >> 16) & 0xffu), db * (float)(int8_t)((w0 >> 24) & 0xffu));
    p[2] = __floats2half2_rn(db * (float)(int8_t)(w1 & 0xffu),       db * (float)(int8_t)((w1 >> 8) & 0xffu));
    p[3] = __floats2half2_rn(db * (float)(int8_t)((w1 >> 16) & 0xffu), db * (float)(int8_t)((w1 >> 24) & 0xffu));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq1_m_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq1s_grid,
    int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;

    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 896 + (size_t)b * 896;
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
    const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 768) + g);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(bp + 800 + g * 24);
    const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const float dl_lo = dw * (float)((((sc24 >> (r * 6)) & 7u) << 1) | 1u);
        const float dl_hi = dw * (float)((((sc24 >> (r * 6 + 3)) & 7u) << 1) | 1u);
        const int qs_sh = r * 8, qh_sh0 = r * 4, qh_sh1 = 16 + r * 4;
        const uint32_t sgn0 = 8u << qh_sh0, sgn1 = 8u << qh_sh1;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq1m(out +  0, s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)], dl_lo, (qh4.x & sgn0) ? -0.125f : 0.125f);
        store_dequant8_f16_iq1m(out +  8, s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)], dl_lo, (qh4.x & sgn1) ? -0.125f : 0.125f);
        store_dequant8_f16_iq1m(out + 16, s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)], dl_hi, (qh4.y & sgn0) ? -0.125f : 0.125f);
        store_dequant8_f16_iq1m(out + 24, s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)], dl_hi, (qh4.y & sgn1) ? -0.125f : 0.125f);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xxs_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xxs_grid,
    int N, int K
) {
    __shared__ uint2 s_grid[256];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1056 + (size_t)b * 1056;
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t a1 = (r == 0) ? a4.x : (r == 1) ? a4.y : (r == 2) ? a4.z : a4.w;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const float db = dw * (0.125f * (float)(((a1 >> 28) << 1) | 1u));
        const int qs_sh = r * 8;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq2(out +  0, s_grid[(qs4.x >> qs_sh) & 0xffu], a1 & 127u,         db);
        store_dequant8_f16_iq2(out +  8, s_grid[(qs4.y >> qs_sh) & 0xffu], (a1 >> 7) & 127u,  db);
        store_dequant8_f16_iq2(out + 16, s_grid[(qs4.z >> qs_sh) & 0xffu], (a1 >> 14) & 127u, db);
        store_dequant8_f16_iq2(out + 24, s_grid[(qs4.w >> qs_sh) & 0xffu], (a1 >> 21) & 127u, db);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xs_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xs_grid,
    int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1184 + (size_t)b * 1184;
    const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc_b = (sc4 >> (r * 8)) & 0xffu;
        const float db_lo = dw * (0.125f * (float)(((sc_b & 0x0fu) << 1) | 1u));
        const float db_hi = dw * (0.125f * (float)(((sc_b >> 4) << 1) | 1u));
        const int q_sh = (r & 1) * 16;
        const uint32_t q0 = (((r < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
        const uint32_t q1 = (((r < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
        const uint32_t q2 = (((r < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
        const uint32_t q3 = (((r < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq2(out +  0, s_grid[q0 & 511u], q0 >> 9, db_lo);
        store_dequant8_f16_iq2(out +  8, s_grid[q1 & 511u], q1 >> 9, db_lo);
        store_dequant8_f16_iq2(out + 16, s_grid[q2 & 511u], q2 >> 9, db_hi);
        store_dequant8_f16_iq2(out + 24, s_grid[q3 & 511u], q3 >> 9, db_hi);
    }
}

__global__ void k_dspark_logits_max_f32(
    float* __restrict__ logits,
    const float* __restrict__ delta,
    float* __restrict__ block_max,
    uint32_t* __restrict__ block_idx,
    uint32_t* __restrict__ out_cnt,
    int N
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.x == 0 && tid == 0 && out_cnt != nullptr) {
        *out_cnt = 0u;
    }

    float best_v = __uint_as_float(0xff800000u);
    uint32_t best_i = 0xffffffffu;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < N; idx += stride) {
        float v = logits[idx];
        if (delta != nullptr) {
            v += delta[idx];
            logits[idx] = v;
        }
        if (v > best_v || (v == best_v && (uint32_t)idx < best_i)) {
            best_v = v;
            best_i = (uint32_t)idx;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_val[lane] : __uint_as_float(0xff800000u);
        uint32_t bi = (lane < 8) ? s_idx[lane] : 0xffffffffu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            block_max[blockIdx.x] = bv;
            block_idx[blockIdx.x] = bi;
        }
    }
}

__global__ void k_dspark_logits_argmax_finalize(
    const float* __restrict__ block_max,
    const uint32_t* __restrict__ block_idx,
    float* __restrict__ out_max,
    uint32_t* __restrict__ out_argmax,
    int n_blocks
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = (tid < n_blocks) ? block_max[tid] : __uint_as_float(0xff800000u);
    uint32_t best_i = (tid < n_blocks) ? block_idx[tid] : 0xffffffffu;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_val[lane] : __uint_as_float(0xff800000u);
        uint32_t bi = (lane < 8) ? s_idx[lane] : 0xffffffffu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            *out_max = bv;
            *out_argmax = (bi == 0xffffffffu) ? 0u : bi;
        }
    }
}

__global__ void k_dspark_logits_filter_cutoff(
    const float* __restrict__ logits,
    const float* __restrict__ max_val_ptr,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_cnt,
    int N,
    float margin,
    int max_out
) {
    const float max_v = *max_val_ptr;
    if (!isfinite(max_v)) return;
    const float cutoff = max_v - margin;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    const int stride = gridDim.x * blockDim.x;
    for (int base_idx = blockIdx.x * blockDim.x; base_idx < N; base_idx += stride) {
        const int idx = base_idx + tid;
        const float v = (idx < N) ? __ldg(logits + idx) : __uint_as_float(0xff800000u);
        const bool hit = (idx < N) && (v >= cutoff);
        const uint32_t mask = __ballot_sync(0xffffffffu, hit);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            const int w_cnt = __popc(mask);
            uint32_t pos_base = 0u;
            if (lane == leader) {
                pos_base = atomicAdd(out_cnt, (uint32_t)w_cnt);
            }
            pos_base = __shfl_sync(0xffffffffu, pos_base, leader);
            if (hit) {
                const uint32_t pos = pos_base + (uint32_t)__popc(mask & lane_mask_lt);
                if ((int)pos < max_out) {
                    out_ids[pos] = (uint32_t)idx;
                    out_vals[pos] = v;
                }
            }
        }
    }
}

}

template <int MT>
__device__ __forceinline__ void gemv_q5_k_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n0, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const bool has1 = (n0 + 1) < N;
    const int n1 = has1 ? (n0 + 1) : n0;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* w_row1 = W + (size_t)n1 * row_bytes;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        float d_sc0_a, d_sc1_a, dm_m0_a, dm_m1_a;
        float d_sc0_b, d_sc1_b, dm_m0_b, dm_m1_b;
        q5k_unpack_scales_fast(hdr0, j, &d_sc0_a, &d_sc1_a, &dm_m0_a, &dm_m1_a);
        q5k_unpack_scales_fast(hdr1, j, &d_sc0_b, &d_sc1_b, &dm_m0_b, &dm_m1_b);

        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);
        const int q5_lo_a = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j)) & 0x01010101u) << 4));
        const int q5_hi_a = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));

        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);
        const int q5_lo_b = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j)) & 0x01010101u) << 4));
        const int q5_hi_b = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo_a = __dp4a(q5_lo_a, q8_lo, 0);
            const int dp_hi_a = __dp4a(q5_hi_a, q8_hi, 0);
            acc0[m] = fmaf(d_sc0_a * ds_lo.x, (float)dp_lo_a, fmaf(d_sc1_a * ds_hi.x, (float)dp_hi_a, acc0[m]));

            const int dp_lo_b = __dp4a(q5_lo_b, q8_lo, 0);
            const int dp_hi_b = __dp4a(q5_hi_b, q8_hi, 0);
            acc1[m] = fmaf(d_sc0_b * ds_lo.x, (float)dp_lo_b, fmaf(d_sc1_b * ds_hi.x, (float)dp_hi_b, acc1[m]));

            if (q8_off == 0) {
                acc0[m] = fmaf(-dm_m0_a, ds_lo.y, fmaf(-dm_m1_a, ds_hi.y, acc0[m]));
                acc1[m] = fmaf(-dm_m0_b, ds_lo.y, fmaf(-dm_m1_b, ds_hi.y, acc1[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n0] = v0;
            if (has1) Y[(size_t)m * N + n1] = v1;
        }
    }
}

template <int MT>
__device__ __forceinline__ void gemv_q8_0_soa_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n0, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const bool has1 = (n0 + 1) < N;
    const int n1 = has1 ? (n0 + 1) : n0;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int4* qs_row4_0 = reinterpret_cast<const int4*>(W + (size_t)n0 * (size_t)nb * 32);
    const int4* qs_row4_1 = reinterpret_cast<const int4*>(W + (size_t)n1 * (size_t)nb * 32);
    const __half* d_base = reinterpret_cast<const __half*>(W + total_blks * 32);
    const __half* d_row0 = d_base + (size_t)n0 * nb;
    const __half* d_row1 = d_base + (size_t)n1 * nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;
    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = b_off; b < nb; b += 16) {
        const int4 w0 = __ldg(qs_row4_0 + b * 2 + half_b);
        const float dw0 = __half2float(__ldg(d_row0 + b));
        const int4 w1 = __ldg(qs_row4_1 + b * 2 + half_b);
        const float dw1 = __half2float(__ldg(d_row1 + b));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp0 = __dp4a(w0.x, y_lo.x, __dp4a(w0.y, y_lo.y, __dp4a(w0.z, y_hi.x, __dp4a(w0.w, y_hi.y, 0))));
            const int dp1 = __dp4a(w1.x, y_lo.x, __dp4a(w1.y, y_lo.y, __dp4a(w1.z, y_hi.x, __dp4a(w1.w, y_hi.y, 0))));
            acc0[m] = fmaf(dw0 * dy, (float)dp0, acc0[m]);
            acc1[m] = fmaf(dw1 * dy, (float)dp1, acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n0] = v0;
            if (has1) Y[(size_t)m * N + n1] = v1;
        }
    }
}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q5_k_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out0, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out0 / out_per_group;
    const int row0 = out0 - g * out_per_group;
    const int row1 = row0 + 1;
    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_grp = W + (size_t)g * (size_t)out_per_group * row_bytes;
    const uint8_t* w_row0 = w_grp + (size_t)row0 * row_bytes;
    const uint8_t* w_row1 = w_grp + (size_t)row1 * row_bytes;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        float d_sc0_a, d_sc1_a, dm_m0_a, dm_m1_a;
        float d_sc0_b, d_sc1_b, dm_m0_b, dm_m1_b;
        q5k_unpack_scales_fast(hdr0, j, &d_sc0_a, &d_sc1_a, &dm_m0_a, &dm_m1_a);
        q5k_unpack_scales_fast(hdr1, j, &d_sc0_b, &d_sc1_b, &dm_m0_b, &dm_m1_b);

        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);
        const int q5_lo_a = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j)) & 0x01010101u) << 4));
        const int q5_hi_a = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));

        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);
        const int q5_lo_b = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j)) & 0x01010101u) << 4));
        const int q5_hi_b = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + ((size_t)m * n_groups + g) * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo_a = __dp4a(q5_lo_a, q8_lo, 0);
            const int dp_hi_a = __dp4a(q5_hi_a, q8_hi, 0);
            acc0[m] = fmaf(d_sc0_a * ds_lo.x, (float)dp_lo_a, fmaf(d_sc1_a * ds_hi.x, (float)dp_hi_a, acc0[m]));

            const int dp_lo_b = __dp4a(q5_lo_b, q8_lo, 0);
            const int dp_hi_b = __dp4a(q5_hi_b, q8_hi, 0);
            acc1[m] = fmaf(d_sc0_b * ds_lo.x, (float)dp_lo_b, fmaf(d_sc1_b * ds_hi.x, (float)dp_hi_b, acc1[m]));

            if (q8_off == 0) {
                acc0[m] = fmaf(-dm_m0_a, ds_lo.y, fmaf(-dm_m1_a, ds_hi.y, acc0[m]));
                acc1[m] = fmaf(-dm_m0_b, ds_lo.y, fmaf(-dm_m1_b, ds_hi.y, acc1[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * total_out + out0] = v0;
            Y[(size_t)m * total_out + out0 + 1] = v1;
        }
    }
}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out0, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out0 / out_per_group;
    const int row0 = out0 - g * out_per_group;
    const int row1 = row0 + 1;
    const int nb = in_per_group >> 5;
    const size_t n_blks_g = (size_t)out_per_group * (size_t)nb;
    const size_t grp_bytes = n_blks_g * 34;
    const uint8_t* wg = W + (size_t)g * grp_bytes;
    const int4* qs_base = reinterpret_cast<const int4*>(wg);
    const int4* qs_row4_0 = qs_base + (size_t)row0 * (size_t)(nb << 1);
    const int4* qs_row4_1 = qs_base + (size_t)row1 * (size_t)(nb << 1);
    const __half* d_base = reinterpret_cast<const __half*>(wg + n_blks_g * 32);
    const __half* d_row0 = d_base + (size_t)row0 * (size_t)nb;
    const __half* d_row1 = d_base + (size_t)row1 * (size_t)nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;

    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = b_off; b < nb; b += 16) {
        const int4 w0 = __ldg(qs_row4_0 + b * 2 + half_b);
        const float dw0 = __half2float(__ldg(d_row0 + b));
        const int4 w1 = __ldg(qs_row4_1 + b * 2 + half_b);
        const float dw1 = __half2float(__ldg(d_row1 + b));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + ((size_t)m * n_groups + g) * nb + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp0 = __dp4a(w0.x, y_lo.x, __dp4a(w0.y, y_lo.y, __dp4a(w0.z, y_hi.x, __dp4a(w0.w, y_hi.y, 0))));
            const int dp1 = __dp4a(w1.x, y_lo.x, __dp4a(w1.y, y_lo.y, __dp4a(w1.z, y_hi.x, __dp4a(w1.w, y_hi.y, 0))));
            acc0[m] = fmaf(dw0 * dy, (float)dp0, acc0[m]);
            acc1[m] = fmaf(dw1 * dy, (float)dp1, acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * total_out + out0] = v0;
            Y[(size_t)m * total_out + out0 + 1] = v1;
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(128, 4) k_gemv_q5_k_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    switch (M) {
        case 2: gemv_q5_k_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, n0, N, K); break;
        case 3: gemv_q5_k_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, n0, N, K); break;
        case 4: gemv_q5_k_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, n0, N, K); break;
        case 5: gemv_q5_k_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, n0, N, K); break;
        default: break;
    }
}

__global__ void __launch_bounds__(128, 4) k_gemv_q8_0_soa_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    switch (M) {
        case 2: gemv_q8_0_soa_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, n0, N, K); break;
        case 3: gemv_q8_0_soa_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, n0, N, K); break;
        case 4: gemv_q8_0_soa_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, n0, N, K); break;
        case 5: gemv_q8_0_soa_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, n0, N, K); break;
        default: break;
    }
}

__global__ void __launch_bounds__(128, 4) k_grouped_gemv_q5_k_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int out0 = (blockIdx.x * 4 + warp) * 2;
    const int total_out = n_groups * out_per_group;
    if (out0 >= total_out) return;
    switch (M) {
        case 2: grouped_gemv_q5_k_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q5_k_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q5_k_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q5_k_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

__global__ void __launch_bounds__(128, 4) k_grouped_gemv_q8_0_soa_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int out0 = (blockIdx.x * 4 + warp) * 2;
    const int total_out = n_groups * out_per_group;
    if (out0 >= total_out) return;
    switch (M) {
        case 2: grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

}
