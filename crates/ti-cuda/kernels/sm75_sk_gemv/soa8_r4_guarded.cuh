extern "C" __global__ __launch_bounds__(128, 4) void k_repack_expert_soa8_inplace(
    uint8_t* __restrict__ w_gu,
    uint8_t* __restrict__ w_dn,
    int D,
    int gu_code,
    int dn_code
) {
    extern __shared__ uint4 s_tile[];
    const int n_tiles_gu = (2 * D) >> 3;
    const int n_tiles_total = n_tiles_gu + (D >> 3);
    const int n_sb = D >> 8;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* s_raw = reinterpret_cast<const uint8_t*>(s_tile);
    const int total_q = n_sb * 2;

    for (int bx = (int)blockIdx.x; bx < n_tiles_total; bx += (int)gridDim.x) {
        const bool is_dn = (bx >= n_tiles_gu);
        const int tile = is_dn ? (bx - n_tiles_gu) : bx;
        uint8_t* W = is_dn ? w_dn : w_gu;
        const int code_id = is_dn ? dn_code : gu_code;
        const int sb_bytes = sk_soa8_sb_bytes_dyn(code_id) >> 3;
        const size_t row_bytes = (size_t)n_sb * (size_t)sb_bytes;
        const size_t tile_bytes = (size_t)8 * row_bytes;
        uint8_t* tile_ptr = W + (size_t)tile * tile_bytes;

        const int n_u4 = (int)(tile_bytes >> 4);
        uint4* g_u4 = reinterpret_cast<uint4*>(tile_ptr);
        for (int i = (int)threadIdx.x; i < n_u4; i += 128) {
            s_tile[i] = g_u4[i];
        }
        __syncthreads();

        for (int sq = warp; sq < total_q; sq += 4) {
            const int s = sq >> 1;
            const int q = sq & 1;
            const uint8_t* sb_base = s_raw + (size_t)s * (size_t)sb_bytes;
            const uint8_t* r0 = sb_base + (size_t)(q * 4 + 0) * row_bytes;
            const uint8_t* r1 = r0 + row_bytes;
            const uint8_t* r2 = r1 + row_bytes;
            const uint8_t* r3 = r2 + row_bytes;
            uint8_t* dst_sb = tile_ptr + (size_t)s * (size_t)(sb_bytes * 8);
            sk_repack_sb_soa8_q_dyn(code_id, r0, r1, r2, r3, dst_sb, q, lane);
        }
        if (bx + (int)gridDim.x < n_tiles_total) {
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint32_t sk_r4_qh_byte_plain(
    const uint8_t* __restrict__ qh_row,
    int lane
) {
    const int w = lane >> 4;
    const int sh = (lane & 15) * 2;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(qh_row);
    const uint32_t m0 = (qp[0 + w] >> sh) & 3u;
    const uint32_t m1 = (qp[2 + w] >> sh) & 3u;
    const uint32_t m2 = (qp[4 + w] >> sh) & 3u;
    const uint32_t m3 = (qp[6 + w] >> sh) & 3u;
    return (m0 & 1u)
         | ((m1 & 1u) << 1)
         | ((m2 & 1u) << 2)
         | ((m3 & 1u) << 3)
         | ((m0 & 2u) << 3)
         | ((m1 & 2u) << 4)
         | ((m2 & 2u) << 5)
         | ((m3 & 2u) << 6);
}

template <int CODE, bool INPLACE>
__device__ __forceinline__ void sk_repack_r4_sb_to_soa8(
    const uint8_t* src_sb,
    uint8_t* dst_sb,
    int q,
    int lane
) {
    const int sb_bytes = (CODE == 3) ? 102
                       : (CODE == 4) ? 134
                       : (CODE == 5) ? 166
                       : (CODE == 6) ? 198
                       : 262;
    const uint8_t* quad = src_sb + (size_t)q * (size_t)(sb_bytes * 4);

    uint2 dh4 = make_uint2(0u, 0u);
    if (lane == 0) {
        dh4 = *reinterpret_cast<const uint2*>(quad);
    }
    uint32_t sc4 = 0u;
    if (lane < 4) {
        sc4 = reinterpret_cast<const uint32_t*>(quad + 8)[lane];
    }

    if (CODE == 8) {
        uint32_t w_lo[4];
        uint32_t w_hi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t p0 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + (0 * 4 + k) * 64)[lane] ^ 0x8080u;
            const uint32_t p1 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + (1 * 4 + k) * 64)[lane] ^ 0x8080u;
            const uint32_t p2 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + (2 * 4 + k) * 64)[lane] ^ 0x8080u;
            const uint32_t p3 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + (3 * 4 + k) * 64)[lane] ^ 0x8080u;
            const uint32_t p01 = __byte_perm(p0, p1, 0x5140u);
            const uint32_t p23 = __byte_perm(p2, p3, 0x5140u);
            w_lo[k] = __byte_perm(p01, p23, 0x5410u);
            w_hi[k] = __byte_perm(p01, p23, 0x7632u);
        }
        const uint4 u01 = make_uint4(w_lo[0], w_hi[0], w_lo[1], w_hi[1]);
        const uint4 u23 = make_uint4(w_lo[2], w_hi[2], w_lo[3], w_hi[3]);
        if (INPLACE) __syncthreads();
        if (lane == 0) reinterpret_cast<uint2*>(dst_sb)[q] = dh4;
        if (lane < 4) reinterpret_cast<uint32_t*>(dst_sb + 16 + q * 16)[lane] = sc4;
        reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2) * 512)[lane] = u01;
        reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2 + 1) * 512)[lane] = u23;
    } else if (CODE == 3) {
        const uint32_t q0 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + 0 * 64)[lane];
        const uint32_t q1 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + 1 * 64)[lane];
        const uint32_t q2 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + 2 * 64)[lane];
        const uint32_t q3 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + 3 * 64)[lane];
        const uint2 q0123 = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
        const uint32_t hb4 = sk_r4_qh_byte_plain(quad + 280 + 0 * 32, lane)
                           | (sk_r4_qh_byte_plain(quad + 280 + 1 * 32, lane) << 8)
                           | (sk_r4_qh_byte_plain(quad + 280 + 2 * 32, lane) << 16)
                           | (sk_r4_qh_byte_plain(quad + 280 + 3 * 32, lane) << 24);
        if (INPLACE) __syncthreads();
        if (lane == 0) reinterpret_cast<uint2*>(dst_sb)[q] = dh4;
        if (lane < 4) reinterpret_cast<uint32_t*>(dst_sb + 16 + q * 16)[lane] = sc4;
        reinterpret_cast<uint2*>(dst_sb + 48 + q * 256)[lane] = q0123;
        reinterpret_cast<uint32_t*>(dst_sb + 560 + q * 128)[lane] = hb4;
    } else {
        uint32_t nv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t e = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + k * 128)[lane];
            const uint32_t o = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + k * 128 + 64)[lane];
            nv[k] = __byte_perm(e, o, 0x5140u);
        }
        const uint4 n4 = make_uint4(nv[0], nv[1], nv[2], nv[3]);
        uint32_t hb4 = 0u;
        uint2 h0123 = make_uint2(0u, 0u);
        if (CODE == 5) {
            hb4 = sk_r4_qh_byte_plain(quad + 536 + 0 * 32, lane)
                | (sk_r4_qh_byte_plain(quad + 536 + 1 * 32, lane) << 8)
                | (sk_r4_qh_byte_plain(quad + 536 + 2 * 32, lane) << 16)
                | (sk_r4_qh_byte_plain(quad + 536 + 3 * 32, lane) << 24);
        } else if (CODE == 6) {
            const uint32_t h0 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 536 + 0 * 64)[lane];
            const uint32_t h1 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 536 + 1 * 64)[lane];
            const uint32_t h2 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 536 + 2 * 64)[lane];
            const uint32_t h3 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 536 + 3 * 64)[lane];
            h0123 = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
        }
        if (INPLACE) __syncthreads();
        if (lane == 0) reinterpret_cast<uint2*>(dst_sb)[q] = dh4;
        if (lane < 4) reinterpret_cast<uint32_t*>(dst_sb + 16 + q * 16)[lane] = sc4;
        reinterpret_cast<uint4*>(dst_sb + 48 + q * 512)[lane] = n4;
        if (CODE == 5) {
            reinterpret_cast<uint32_t*>(dst_sb + 1072 + q * 128)[lane] = hb4;
        } else if (CODE == 6) {
            reinterpret_cast<uint2*>(dst_sb + 1072 + q * 256)[lane] = h0123;
        }
    }
}

template <bool INPLACE>
__device__ __forceinline__ void sk_repack_r4_sb_to_soa8_dyn(
    int code_id,
    const uint8_t* src_sb,
    uint8_t* dst_sb,
    int q,
    int lane
) {
    if (code_id == 4) {
        sk_repack_r4_sb_to_soa8<4, INPLACE>(src_sb, dst_sb, q, lane);
    } else if (code_id == 5) {
        sk_repack_r4_sb_to_soa8<5, INPLACE>(src_sb, dst_sb, q, lane);
    } else if (code_id == 6) {
        sk_repack_r4_sb_to_soa8<6, INPLACE>(src_sb, dst_sb, q, lane);
    } else if (code_id == 3) {
        sk_repack_r4_sb_to_soa8<3, INPLACE>(src_sb, dst_sb, q, lane);
    } else {
        sk_repack_r4_sb_to_soa8<8, INPLACE>(src_sb, dst_sb, q, lane);
    }
}

extern "C" __global__ __launch_bounds__(64, 16) void k_repack_sk_r4_to_soa8_oop(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K,
    int code_id
) {
    const int tile = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int n_sb = K >> 8;
    if (tile >= (N >> 3) || s >= n_sb) return;
    const int q = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t sb8_bytes = (size_t)sk_soa8_sb_bytes_dyn(code_id);
    const size_t sb_off = ((size_t)tile * (size_t)n_sb + (size_t)s) * sb8_bytes;
    sk_repack_r4_sb_to_soa8_dyn<false>(code_id, src + sb_off, dst + sb_off, q, lane);
}

extern "C" __global__ __launch_bounds__(64, 16) void k_repack_sk_r4_to_soa8_inplace(
    uint8_t* __restrict__ W,
    int N,
    int K,
    int code_id
) {
    const int tile = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int n_sb = K >> 8;
    if (tile >= (N >> 3) || s >= n_sb) return;
    const int q = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t sb8_bytes = (size_t)sk_soa8_sb_bytes_dyn(code_id);
    uint8_t* sb_ptr = W + ((size_t)tile * (size_t)n_sb + (size_t)s) * sb8_bytes;
    sk_repack_r4_sb_to_soa8_dyn<true>(code_id, sb_ptr, sb_ptr, q, lane);
}

extern "C" __global__ __launch_bounds__(64, 16) void k_repack_expert_r4_to_soa8_inplace(
    uint8_t* __restrict__ w_gu,
    uint8_t* __restrict__ w_dn,
    int D,
    int gu_code,
    int dn_code
) {
    const int n_sb = D >> 8;
    const int n_gu_sbs = ((2 * D) >> 3) * n_sb;
    const int n_total_sbs = n_gu_sbs + ((D >> 3) * n_sb);
    const int q = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t gu_sb8 = (size_t)sk_soa8_sb_bytes_dyn(gu_code);
    const size_t dn_sb8 = (size_t)sk_soa8_sb_bytes_dyn(dn_code);

    for (int bx = (int)blockIdx.x; bx < n_total_sbs; bx += (int)gridDim.x) {
        const bool is_dn = (bx >= n_gu_sbs);
        const int idx = is_dn ? (bx - n_gu_sbs) : bx;
        uint8_t* sb_ptr = is_dn ? (w_dn + (size_t)idx * dn_sb8) : (w_gu + (size_t)idx * gu_sb8);
        const int code_id = is_dn ? dn_code : gu_code;
        sk_repack_r4_sb_to_soa8_dyn<true>(code_id, sb_ptr, sb_ptr, q, lane);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_sh_gate_up_swiglu_q8_soa8_guarded(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int K,
    int M,
    int g_code,
    int u_code,
    int hi
) {
    __shared__ float s_g[8][64];
    __shared__ float s_u[8][64];
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int blk64 = (int)blockIdx.x;
    if (blk64 * 64 >= N || M != 1) return;

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const size_t g_tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(g_code);
    const size_t u_tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(u_code);
    const int tile = blk64 * 8 + warp;

    if (hi) {
        if (g_code == 4) sk_soa8_tile8_to_smem<4, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 5) sk_soa8_tile8_to_smem<5, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 6) sk_soa8_tile8_to_smem<6, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 3) sk_soa8_tile8_to_smem<3, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else sk_soa8_tile8_to_smem<8, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        if (u_code == 4) sk_soa8_tile8_to_smem<4, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 5) sk_soa8_tile8_to_smem<5, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 6) sk_soa8_tile8_to_smem<6, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 3) sk_soa8_tile8_to_smem<3, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else sk_soa8_tile8_to_smem<8, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
    } else {
        if (g_code == 4) sk_soa8_tile8_to_smem<4, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 5) sk_soa8_tile8_to_smem<5, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 6) sk_soa8_tile8_to_smem<6, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 3) sk_soa8_tile8_to_smem<3, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else sk_soa8_tile8_to_smem<8, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        if (u_code == 4) sk_soa8_tile8_to_smem<4, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 5) sk_soa8_tile8_to_smem<5, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 6) sk_soa8_tile8_to_smem<6, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 3) sk_soa8_tile8_to_smem<3, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else sk_soa8_tile8_to_smem<8, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
    }
    __syncthreads();

    if (warp < M) {
        const float g0 = s_g[warp][lane * 2];
        const float g1 = s_g[warp][lane * 2 + 1];
        const float u0 = s_u[warp][lane * 2];
        const float u1 = s_u[warp][lane * 2 + 1];
        const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
        const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
        const int nb_out = N >> 6;
        const size_t qoff = (size_t)warp * (N >> 3) + (size_t)blk64 * 8;
        const size_t doff = (size_t)warp * nb_out + blk64;
        quantize_q8_1_warp_p(v0, v1, q12_out + qoff, ds4_out + doff, lane, hi);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_sh_gate_up_sk4_part_soa8_guarded(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    float* __restrict__ part_buf,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int K,
    int M,
    int g_code,
    int u_code,
    int hi
) {
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int blk64 = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    if (blk64 * 64 >= N || sp >= 4 || M <= 0 || M > 8) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int tile = blk64 * 8 + warp;
    const int g = lane >> 3;
    const int l = lane & 7;

    for (int is_up = 0; is_up < 2; ++is_up) {
        const uint8_t* W = is_up ? Wu : Wg;
        const int code = is_up ? u_code : g_code;
        const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
        const float half_bias = sk_soa8_half_bias_dyn(code);
        const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
        float* dst_sp = part_buf + (size_t)(is_up * 4 + sp) * (size_t)M * (size_t)N;

        if (M <= 4) {
            for (int q = 0; q < 2; ++q) {
                float a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
                }
                for (int s = sp; s < n_sb; s += 4) {
                    int w_lo[4], w_hi[4];
                    float eff[4];
                    sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
                    sk_soa8_accum_4rows_dyn4(
                        code, hi, w_lo, w_hi, eff, q12_in, ds4_in, a0, a1, a2, a3,
                        s, g, l, nb, k8_stride, M, half_bias
                    );
                }
                const int row0 = tile * 8 + q * 4;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < M) {
                        float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                        }
                        if (lane == 0) {
                            *reinterpret_cast<float4*>(dst_sp + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                        }
                    }
                }
            }
        } else {
            for (int q = 0; q < 2; ++q) {
                float a0[8], a1[8], a2[8], a3[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
                }
                for (int s = sp; s < n_sb; s += 4) {
                    int w_lo[4], w_hi[4];
                    float eff[4];
                    sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
                    sk_soa8_accum_4rows_dyn8(
                        code, hi, w_lo, w_hi, eff, q12_in, ds4_in, a0, a1, a2, a3,
                        s, g, l, nb, k8_stride, M, half_bias
                    );
                }
                const int row0 = tile * 8 + q * 4;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) {
                        float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                        }
                        if (lane == 0) {
                            *reinterpret_cast<float4*>(dst_sp + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 8) void k_sh_gate_up_sk4_finish_q8_guarded(
    const float* __restrict__ part_buf,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int M,
    int hi
) {
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int blk64 = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (blk64 * 64 >= N || m >= M) return;

    const size_t stride_sp = (size_t)M * (size_t)N;
    const size_t row_off = (size_t)m * (size_t)N + (size_t)blk64 * 64;
    const float2* g0p = reinterpret_cast<const float2*>(part_buf + 0 * stride_sp + row_off);
    const float2* g1p = reinterpret_cast<const float2*>(part_buf + 1 * stride_sp + row_off);
    const float2* g2p = reinterpret_cast<const float2*>(part_buf + 2 * stride_sp + row_off);
    const float2* g3p = reinterpret_cast<const float2*>(part_buf + 3 * stride_sp + row_off);
    const float2* u0p = reinterpret_cast<const float2*>(part_buf + 4 * stride_sp + row_off);
    const float2* u1p = reinterpret_cast<const float2*>(part_buf + 5 * stride_sp + row_off);
    const float2* u2p = reinterpret_cast<const float2*>(part_buf + 6 * stride_sp + row_off);
    const float2* u3p = reinterpret_cast<const float2*>(part_buf + 7 * stride_sp + row_off);

    const float2 ga = __ldg(g0p + lane);
    const float2 gb = __ldg(g1p + lane);
    const float2 gc = __ldg(g2p + lane);
    const float2 gd = __ldg(g3p + lane);
    const float g0 = ((ga.x + gb.x) + gc.x) + gd.x;
    const float g1 = ((ga.y + gb.y) + gc.y) + gd.y;

    const float2 ua = __ldg(u0p + lane);
    const float2 ub = __ldg(u1p + lane);
    const float2 uc = __ldg(u2p + lane);
    const float2 ud = __ldg(u3p + lane);
    const float u0 = ((ua.x + ub.x) + uc.x) + ud.x;
    const float u1 = ((ua.y + ub.y) + uc.y) + ud.y;

    const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
    const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
    const int nb_out = N >> 6;
    const size_t qoff = (size_t)m * (N >> 3) + (size_t)blk64 * 8;
    const size_t doff = (size_t)m * nb_out + blk64;
    quantize_q8_1_warp_p(v0, v1, q12_out + qoff, ds4_out + doff, lane, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_soa8_m1_r4_guarded(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int K,
    int code_id,
    int hi
) {
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int warp = (int)threadIdx.x >> 5;
    const int g_half = (int)blockIdx.x * 4 + warp;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (code_id == 4) sk_soa8_r4_core<4, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 5) sk_soa8_r4_core<5, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 6) sk_soa8_r4_core<6, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 3) sk_soa8_r4_core<3, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else sk_soa8_r4_core<8, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
    } else {
        if (code_id == 4) sk_soa8_r4_core<4, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 5) sk_soa8_r4_core<5, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 6) sk_soa8_r4_core<6, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 3) sk_soa8_r4_core<3, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else sk_soa8_r4_core<8, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_soa8_m1_sk4_guarded(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int K,
    int code_id,
    int hi
) {
    __shared__ float sh[4][4][4];
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int g_half = (int)blockIdx.x;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (code_id == 4) sk_soa8_sk4_core<4, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 5) sk_soa8_sk4_core<5, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 6) sk_soa8_sk4_core<6, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 3) sk_soa8_sk4_core<3, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else sk_soa8_sk4_core<8, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
    } else {
        if (code_id == 4) sk_soa8_sk4_core<4, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 5) sk_soa8_sk4_core<5, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 6) sk_soa8_sk4_core<6, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 3) sk_soa8_sk4_core<3, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else sk_soa8_sk4_core<8, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_r4_m8_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int g_half = (int)blockIdx.x * 4 + warp;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (M == 5) sk_soa8_r4_core<CODE, 5, 5, true>(W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 6) sk_soa8_r4_core<CODE, 6, 6, true>(W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 8) sk_soa8_r4_core<CODE, 8, 8, true>(W, q12, ds4, Y, N, K, M, tile, q);
        else sk_soa8_r4_core<CODE, 0, 8, true>(W, q12, ds4, Y, N, K, M, tile, q);
    } else {
        if (M == 5) sk_soa8_r4_core<CODE, 5, 5, false>(W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 6) sk_soa8_r4_core<CODE, 6, 6, false>(W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 8) sk_soa8_r4_core<CODE, 8, 8, false>(W, q12, ds4, Y, N, K, M, tile, q);
        else sk_soa8_r4_core<CODE, 0, 8, false>(W, q12, ds4, Y, N, K, M, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s3k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s4k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s5k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s6k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_sk4_m8_core(
    float sh[4][4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
                sh[warp][2][m] = v2;
                sh[warp][3][m] = v3;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            const int row0 = tile * 8 + q * 4;
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_sk4_m8_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][8];
    const int g_half = (int)blockIdx.x;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (M == 5) sk_soa8_sk4_m8_core<CODE, 5, 5, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 6) sk_soa8_sk4_m8_core<CODE, 6, 6, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 8) sk_soa8_sk4_m8_core<CODE, 8, 8, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else sk_soa8_sk4_m8_core<CODE, 0, 8, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
    } else {
        if (M == 5) sk_soa8_sk4_m8_core<CODE, 5, 5, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 6) sk_soa8_sk4_m8_core<CODE, 6, 6, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 8) sk_soa8_sk4_m8_core<CODE, 8, 8, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else sk_soa8_sk4_m8_core<CODE, 0, 8, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s3k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s4k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s5k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s6k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s8k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void attn_qkvg_soa8_r4_m8_core(
    float sh[4][4][8],
    const uint8_t* __restrict__ tile_ptr,
    float* __restrict__ Y,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int N,
    int code,
    int sb8_bytes,
    float half_bias,
    int n_sb,
    int nb,
    int k8_stride,
    int M,
    int tile,
    int q,
    int warp,
    int lane,
    int g,
    int l,
    bool is_gate
) {
    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    const int s0 = is_gate ? 0 : warp;
    const int s_step = is_gate ? 1 : 4;
    for (int s = s0; s < n_sb; s += s_step) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_dyn_m<M_EXACT, M_CAP, HI>(
            code, w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                if (is_gate) {
                    *reinterpret_cast<float4*>(Y + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                } else {
                    sh[warp][0][m] = v0;
                    sh[warp][1][m] = v1;
                    sh[warp][2][m] = v2;
                    sh[warp][3][m] = v3;
                }
            }
        }
    }
    if (!is_gate) {
        __syncthreads();
        if (warp == 0) {
            const int r = lane >> 3;
            const int m = lane & 7;
            if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
                Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_attn_qkvg_soa8_r4_m8(
    const uint8_t* __restrict__ W_qa,
    float* __restrict__ Y_qa,
    int N_qa,
    int c_qa,
    const uint8_t* __restrict__ W_kva,
    float* __restrict__ Y_kva,
    int N_kva,
    int c_kva,
    const uint8_t* __restrict__ W_g,
    float* __restrict__ Y_g,
    int N_g,
    int c_g,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi_qkv
) {
    __shared__ float sh[4][4][8];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_qa = N_qa >> 2;
    const int b_kva = N_kva >> 2;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int g = lane >> 3;
    const int l = lane & 7;

    const bool is_gate = (bx >= b_qa + b_kva);
    const uint8_t* W = is_gate ? W_g : ((bx < b_qa) ? W_qa : W_kva);
    float* Y = is_gate ? Y_g : ((bx < b_qa) ? Y_qa : Y_kva);
    const int N = is_gate ? N_g : ((bx < b_qa) ? N_qa : N_kva);
    const int code = is_gate ? c_g : ((bx < b_qa) ? c_qa : c_kva);
    const int hi = is_gate ? 0 : hi_qkv;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);

    const int g_half = is_gate
        ? ((bx - b_qa - b_kva) * 4 + warp)
        : ((bx < b_qa) ? bx : (bx - b_qa));
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;

    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    if (hi) {
        if (M == 5) attn_qkvg_soa8_r4_m8_core<5, 5, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else if (M == 6) attn_qkvg_soa8_r4_m8_core<6, 6, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else if (M == 8) attn_qkvg_soa8_r4_m8_core<8, 8, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else attn_qkvg_soa8_r4_m8_core<0, 8, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
    } else {
        if (M == 5) attn_qkvg_soa8_r4_m8_core<5, 5, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else if (M == 6) attn_qkvg_soa8_r4_m8_core<6, 6, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else if (M == 8) attn_qkvg_soa8_r4_m8_core<8, 8, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else attn_qkvg_soa8_r4_m8_core<0, 8, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
    }
}

template <int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void mlp_rg_rd_soa8_r4_m8_core(
    float sh[4][4][8],
    const uint8_t* __restrict__ tile_ptr,
    float* __restrict__ Y,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int N,
    int code,
    int sb8_bytes,
    float half_bias,
    int n_sb,
    int nb,
    int k8_stride,
    int M,
    int tile,
    int q,
    int warp,
    int lane,
    int g,
    int l
) {
    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_dyn_m<M_EXACT, M_CAP, HI>(
            code, w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
                sh[warp][2][m] = v2;
                sh[warp][3][m] = v3;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_mlp_rg_rd_soa8_r4_m8(
    const uint8_t* __restrict__ W_rg,
    float* __restrict__ Y_rg,
    int N_rg,
    int c_rg,
    const uint8_t* __restrict__ W_rd,
    float* __restrict__ Y_rd,
    int N_rd,
    int c_rd,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][8];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_rg = N_rg >> 2;
    const bool is_rd = (bx >= b_rg);
    const uint8_t* W = is_rd ? W_rd : W_rg;
    float* Y = is_rd ? Y_rd : Y_rg;
    const int N = is_rd ? N_rd : N_rg;
    const int code = is_rd ? c_rd : c_rg;
    const int g_half = is_rd ? (bx - b_rg) : bx;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    if (hi) {
        if (M == 5) mlp_rg_rd_soa8_r4_m8_core<5, 5, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else if (M == 6) mlp_rg_rd_soa8_r4_m8_core<6, 6, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else if (M == 8) mlp_rg_rd_soa8_r4_m8_core<8, 8, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else mlp_rg_rd_soa8_r4_m8_core<0, 8, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
    } else {
        if (M == 5) mlp_rg_rd_soa8_r4_m8_core<5, 5, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else if (M == 6) mlp_rg_rd_soa8_r4_m8_core<6, 6, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else if (M == 8) mlp_rg_rd_soa8_r4_m8_core<8, 8, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else mlp_rg_rd_soa8_r4_m8_core<0, 8, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
    }
}
