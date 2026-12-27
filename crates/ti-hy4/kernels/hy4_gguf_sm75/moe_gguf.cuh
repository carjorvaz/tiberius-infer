template <int EPL>
__device__ __forceinline__ void hy4g_router_topk_impl(
    const float* __restrict__ lg,
    const float* __restrict__ bias,
    const float* __restrict__ steer_opt,
    float steer_strength,
    int32_t* __restrict__ idx_row,
    float* __restrict__ w_row,
    int E,
    int K,
    float scale,
    int lane
) {
    const bool use_steer = (steer_opt != nullptr) && (steer_strength != 0.0f);
    float lp[EPL];
    float ls[EPL];
    #pragma unroll
    for (int r = 0; r < EPL; ++r) {
        const int idx = r * 32 + lane;
        if (idx < E) {
            const float p = hy4g_sigmoidf(__ldg(lg + idx));
            float s = p + (bias ? __ldg(bias + idx) : 0.0f);
            if (use_steer) {
                s = fmaf(steer_strength, __ldg(steer_opt + idx), s);
            }
            lp[r] = p;
            ls[r] = s;
        } else {
            lp[r] = 0.0f;
            ls[r] = -3.0e38f;
        }
    }

    const float p0_fallback = __shfl_sync(0xffffffffu, lp[0], 0);
    int my_i = 0;
    float my_p = 0.0f;
    float sum = 0.0f;

    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        float bv = ls[0];
        int bi = lane;
        float bp = lp[0];
        #pragma unroll
        for (int r = 1; r < EPL; ++r) {
            const int cand = r * 32 + lane;
            if (ls[r] > bv) {
                bv = ls[r];
                bi = cand;
                bp = lp[r];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float op = __shfl_down_sync(0xffffffffu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        bi = __shfl_sync(0xffffffffu, bi, 0);
        bp = __shfl_sync(0xffffffffu, bp, 0);
        if ((unsigned)bi >= (unsigned)E) {
            bi = 0;
            bp = p0_fallback;
        }
        const int owner = bi & 31;
        const int slot = bi >> 5;
        if (lane == owner) {
            #pragma unroll
            for (int r = 0; r < EPL; ++r) {
                if (r == slot) ls[r] = -3.0e38f;
            }
        }
        sum += bp;
        if (lane == k) {
            my_i = bi;
            my_p = bp;
        }
    }

    if (lane < K) {
        const float denom = fmaxf(sum, 6.103515625e-5f);
        const float inv = scale / denom;
        idx_row[lane] = my_i;
        w_row[lane] = my_p * inv;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_hy4g_router_topk_warp(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ steer_opt,
    float steer_strength,
    int32_t* __restrict__ idx_out,
    float* __restrict__ w_out,
    int E,
    int K,
    float scale,
    int M
) {
    const int warp_id = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int m = ti_u32_uniform((int)blockIdx.x * 4 + warp_id);
    if (m >= M || E <= 0 || K <= 0 || K > 32) return;
    const float* lg = logits + (size_t)m * (size_t)E;
    int32_t* idx_row = idx_out + (size_t)m * (size_t)K;
    float* w_row = w_out + (size_t)m * (size_t)K;
    if (E <= 256) {
        hy4g_router_topk_impl<8>(lg, bias, steer_opt, steer_strength, idx_row, w_row, E, K, scale, lane);
    } else if (E <= 512) {
        hy4g_router_topk_impl<16>(lg, bias, steer_opt, steer_strength, idx_row, w_row, E, K, scale, lane);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_swiglu_clamp10_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < n) {
        out[i] = hy4g_swiglu_clamp10(__ldg(gate + i), __ldg(up + i));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_swiglu_unclamped_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < n) {
        const float g = __ldg(gate + i);
        out[i] = hy4g_siluf(g) * __ldg(up + i);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_moe_reduce_pairs_f32(
    const float* __restrict__ y_pairs,
    const int32_t* __restrict__ pair_map,
    const float* __restrict__ pair_w,
    float* __restrict__ dst_y,
    int M,
    int K_slots,
    int D
) {
    const int m = ti_u32_uniform((int)blockIdx.y);
    const int d = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (m >= M || d >= D) return;
    const int d_u = ti_u32_uniform(D);
    const int ks_u = ti_u32_uniform(K_slots);
    float acc = 0.0f;
    for (int k = 0; k < ks_u; ++k) {
        const int p_idx = __ldg(pair_map + (size_t)m * (size_t)ks_u + k);
        if (p_idx >= 0) {
            const float w = __ldg(pair_w + (size_t)m * (size_t)ks_u + k);
            acc = fmaf(w, __ldg(y_pairs + (size_t)p_idx * (size_t)d_u + d), acc);
        }
    }
    dst_y[(size_t)m * (size_t)d_u + d] += acc;
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_repack_q4_k_soa16(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int tid = (int)threadIdx.x;
    const size_t tile_bytes = 2304u;
    uint8_t* out = dst + ((size_t)tile * (size_t)nb + (size_t)sb) * tile_bytes;

    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 5;
        const int word = i & 31;
        const int g = r >> 2;
        const int rr = r & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 144u;
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + word);
        reinterpret_cast<uint32_t*>(out)[(g * 32 + word) * 4 + rr] = v;
    }
    if (tid < 48) {
        const int r = tid / 3;
        const int w = tid - r * 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 144u;
        reinterpret_cast<uint32_t*>(out + 2048)[tid] = __ldg(reinterpret_cast<const uint32_t*>(blk + 4) + w);
    }
    if (tid < 16) {
        const uint8_t* blk = src + ((size_t)(row0 + tid) * (size_t)nb + (size_t)sb) * 144u;
        reinterpret_cast<uint32_t*>(out + 2240)[tid] = __ldg(reinterpret_cast<const uint32_t*>(blk));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_repack_q5_k_soa16(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int tid = (int)threadIdx.x;
    const size_t tile_bytes = 2816u;
    uint8_t* out = dst + ((size_t)tile * (size_t)nb + (size_t)sb) * tile_bytes;

    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 5;
        const int word = i & 31;
        const int g = r >> 2;
        const int rr = r & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 176u;
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + word);
        reinterpret_cast<uint32_t*>(out)[(g * 32 + word) * 4 + rr] = v;
    }
    if (tid < 128) {
        const int r = tid >> 3;
        const int word = tid & 7;
        const int g = r >> 2;
        const int rr = r & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 176u;
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + word);
        reinterpret_cast<uint32_t*>(out + 2048)[(g * 8 + word) * 4 + rr] = v;
    }
    if (tid < 48) {
        const int r = tid / 3;
        const int w = tid - r * 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 176u;
        reinterpret_cast<uint32_t*>(out + 2560)[tid] = __ldg(reinterpret_cast<const uint32_t*>(blk + 4) + w);
    }
    if (tid < 16) {
        const uint8_t* blk = src + ((size_t)(row0 + tid) * (size_t)nb + (size_t)sb) * 176u;
        reinterpret_cast<uint32_t*>(out + 2752)[tid] = __ldg(reinterpret_cast<const uint32_t*>(blk));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_repack_q6_k_soa16(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int tid = (int)threadIdx.x;
    const size_t tile_bytes = 3360u;
    uint8_t* out = dst + ((size_t)tile * (size_t)nb + (size_t)sb) * tile_bytes;

    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 5;
        const int word = i & 31;
        const int g = r >> 2;
        const int rr = r & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 210u;
        const uint32_t v = hy4g_load_u32_a2_ldg(blk + word * 4);
        reinterpret_cast<uint32_t*>(out)[(g * 32 + word) * 4 + rr] = v;
    }
    for (int i = tid; i < 256; i += 256) {
        const int r = i >> 4;
        const int word = i & 15;
        const int g = r >> 2;
        const int rr = r & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 210u;
        const uint32_t v = hy4g_load_u32_a2_ldg(blk + 128 + word * 4);
        reinterpret_cast<uint32_t*>(out + 2048)[(g * 16 + word) * 4 + rr] = v;
    }
    if (tid < 64) {
        const int r = tid >> 2;
        const int w = tid & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 210u;
        reinterpret_cast<uint32_t*>(out + 3072)[tid] = hy4g_load_u32_a2_ldg(blk + 192 + w * 4);
    }
    if (tid < 16) {
        const uint8_t* blk = src + ((size_t)(row0 + tid) * (size_t)nb + (size_t)sb) * 210u;
        reinterpret_cast<uint16_t*>(out + 3328)[tid] = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_repack_iq4_xs_soa16(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int tid = (int)threadIdx.x;
    const size_t tile_bytes = 2176u;
    uint8_t* out = dst + ((size_t)tile * (size_t)nb + (size_t)sb) * tile_bytes;

    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 5;
        const int word = i & 31;
        const int g = r >> 2;
        const int rr = r & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 136u;
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(blk + 8) + word);
        reinterpret_cast<uint32_t*>(out)[(g * 32 + word) * 4 + rr] = v;
    }
    if (tid < 16) {
        const uint8_t* blk = src + ((size_t)(row0 + tid) * (size_t)nb + (size_t)sb) * 136u;
        reinterpret_cast<uint32_t*>(out + 2048)[tid] = __ldg(reinterpret_cast<const uint32_t*>(blk + 4));
        reinterpret_cast<uint16_t*>(out + 2112)[tid] = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        reinterpret_cast<uint16_t*>(out + 2144)[tid] = __ldg(reinterpret_cast<const uint16_t*>(blk));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_repack_q2_k_soa16(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int tid = (int)threadIdx.x;
    const size_t tile_bytes = 1344u;
    uint8_t* out = dst + ((size_t)tile * (size_t)nb + (size_t)sb) * tile_bytes;

    {
        const int r = tid >> 4;
        const int word = tid & 15;
        const int g = r >> 2;
        const int rr = r & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 84u;
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + word);
        reinterpret_cast<uint32_t*>(out)[(g * 16 + word) * 4 + rr] = v;
    }
    if (tid < 64) {
        const int r = tid >> 2;
        const int w = tid & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 84u;
        reinterpret_cast<uint32_t*>(out + 1024)[tid] = __ldg(reinterpret_cast<const uint32_t*>(blk) + w);
    }
    if (tid < 16) {
        const uint8_t* blk = src + ((size_t)(row0 + tid) * (size_t)nb + (size_t)sb) * 84u;
        reinterpret_cast<uint32_t*>(out + 1280)[tid] = __ldg(reinterpret_cast<const uint32_t*>(blk + 80));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_repack_q3_k_soa16(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int tid = (int)threadIdx.x;
    const size_t tile_bytes = 1760u;
    uint8_t* out = dst + ((size_t)tile * (size_t)nb + (size_t)sb) * tile_bytes;

    {
        const int r = tid >> 4;
        const int word = tid & 15;
        const int g = r >> 2;
        const int rr = r & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 110u;
        const uint32_t v = hy4g_load_u32_a2_ldg(blk + 32 + word * 4);
        reinterpret_cast<uint32_t*>(out)[(g * 16 + word) * 4 + rr] = v;
    }
    if (tid < 128) {
        const int r = tid >> 3;
        const int word = tid & 7;
        const int g = r >> 2;
        const int rr = r & 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 110u;
        const uint32_t v = hy4g_load_u32_a2_ldg(blk + word * 4);
        reinterpret_cast<uint32_t*>(out + 1024)[(g * 8 + word) * 4 + rr] = v;
    }
    if (tid < 48) {
        const int r = tid / 3;
        const int w = tid - r * 3;
        const uint8_t* blk = src + ((size_t)(row0 + r) * (size_t)nb + (size_t)sb) * 110u;
        reinterpret_cast<uint32_t*>(out + 1536)[tid] = hy4g_load_u32_a2_ldg(blk + 96 + w * 4);
    }
    if (tid < 16) {
        const uint8_t* blk = src + ((size_t)(row0 + tid) * (size_t)nb + (size_t)sb) * 110u;
        reinterpret_cast<uint16_t*>(out + 1728)[tid] = __ldg(reinterpret_cast<const uint16_t*>(blk + 108));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q4_k_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)sb) * 2304u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    #pragma unroll 1
    for (int r = warp; r < 16; r += 8) {
        const int g = r >> 2;
        const int rr = r & 3;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(tp + 2240) + r);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
        const uint32_t* sc3 = reinterpret_cast<const uint32_t*>(tp + 2048) + r * 3;
        uint8_t sc, mn;
        hy4g_get_scale_min_k4_u32(ib, __ldg(sc3), __ldg(sc3 + 1), __ldg(sc3 + 2), sc, mn);
        const float dl = dd.x * (float)sc;
        const float ml = dd.y * (float)mn;
        const int w0_idx = grp64 * 8 + sub * 2;
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + w0_idx) * 4 + rr);
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + w0_idx + 1) * 4 + rr);
        __half* out = dst + (size_t)(row0 + r) * (size_t)K + (size_t)sb * 256u + ib * 32 + sub * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b0 = (q0 >> (j * 8)) & 0xffu;
            const uint8_t b1 = (q1 >> (j * 8)) & 0xffu;
            out[j] = __float2half_rn(dl * (float)(is_hi ? (b0 >> 4) : (b0 & 0x0fu)) - ml);
            out[4 + j] = __float2half_rn(dl * (float)(is_hi ? (b1 >> 4) : (b1 & 0x0fu)) - ml);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q5_k_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)sb) * 2816u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    #pragma unroll 1
    for (int r = warp; r < 16; r += 8) {
        const int g = r >> 2;
        const int rr = r & 3;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(tp + 2752) + r);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
        const uint32_t* sc3 = reinterpret_cast<const uint32_t*>(tp + 2560) + r * 3;
        uint8_t sc, mn;
        hy4g_get_scale_min_k4_u32(ib, __ldg(sc3), __ldg(sc3 + 1), __ldg(sc3 + 2), sc, mn);
        const float dl = dd.x * (float)sc;
        const float ml = dd.y * (float)mn;
        const int w0_idx = grp64 * 8 + sub * 2;
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + w0_idx) * 4 + rr);
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + w0_idx + 1) * 4 + rr);
        const uint32_t h0 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + (g * 8 + sub * 2) * 4 + rr);
        const uint32_t h1 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + (g * 8 + sub * 2 + 1) * 4 + rr);
        __half* out = dst + (size_t)(row0 + r) * (size_t)K + (size_t)sb * 256u + ib * 32 + sub * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b0 = (q0 >> (j * 8)) & 0xffu;
            const uint8_t b1 = (q1 >> (j * 8)) & 0xffu;
            const int hi0 = (((h0 >> (j * 8)) >> ib) & 1u) ? 16 : 0;
            const int hi1 = (((h1 >> (j * 8)) >> ib) & 1u) ? 16 : 0;
            out[j] = __float2half_rn(dl * (float)((is_hi ? (b0 >> 4) : (b0 & 0x0fu)) | hi0) - ml);
            out[4 + j] = __float2half_rn(dl * (float)((is_hi ? (b1 >> 4) : (b1 & 0x0fu)) | hi1) - ml);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q6_k_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)sb) * 3360u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi = q_part >> 1;
    const int ql_w = half_idx * 16 + (q_part & 1) * 8 + sub * 2;
    const int qh_w = half_idx * 8 + sub * 2;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    #pragma unroll 1
    for (int r = warp; r < 16; r += 8) {
        const int g = r >> 2;
        const int rr = r & 3;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(tp + 3328) + r);
        const float dl = d * (float)(int8_t)__ldg(tp + 3072 + r * 16 + sc_idx);
        const uint32_t ql0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + ql_w) * 4 + rr);
        const uint32_t ql1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + ql_w + 1) * 4 + rr);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + (g * 16 + qh_w) * 4 + rr);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + (g * 16 + qh_w + 1) * 4 + rr);
        __half* out = dst + (size_t)(row0 + r) * (size_t)K + (size_t)sb * 256u + ib * 32 + sub * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t l0 = (ql0 >> (j * 8)) & 0xffu;
            const uint8_t l1 = (ql1 >> (j * 8)) & 0xffu;
            const uint8_t h0 = ((qh0 >> (j * 8)) >> qh_sh) & 3u;
            const uint8_t h1 = ((qh1 >> (j * 8)) >> qh_sh) & 3u;
            out[j] = __float2half_rn(dl * (float)((int)((is_hi ? (l0 >> 4) : (l0 & 0x0fu)) | (h0 << 4)) - 32));
            out[4 + j] = __float2half_rn(dl * (float)((int)((is_hi ? (l1 >> 4) : (l1 & 0x0fu)) | (h1 << 4)) - 32));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_iq4_xs_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    __shared__ int8_t s_lut[16];
    if ((int)threadIdx.x < 16) s_lut[threadIdx.x] = c_hy4g_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)sb) * 2176u;
    const int ib = lane >> 2;
    const int sub = lane & 3;

    #pragma unroll 1
    for (int r = warp; r < 16; r += 8) {
        const int g = r >> 2;
        const int rr = r & 3;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(tp + 2144) + r);
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(tp + 2112) + r);
        const uint32_t sl_all = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + r);
        const uint8_t sl = (sl_all >> ((ib >> 1) * 8)) & 0xffu;
        const int ls = (int)(((ib & 1) ? (sl >> 4) : (sl & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = d * (float)ls;
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + ib * 4 + sub) * 4 + rr);
        __half* out = dst + (size_t)(row0 + r) * (size_t)K + (size_t)sb * 256u + ib * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = (q4 >> (j * 8)) & 0xffu;
            out[sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb & 0x0fu]);
            out[16 + sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb >> 4]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q2_k_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)sb) * 1344u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int is = ib * 2 + (sub >> 1);
    const int w0_idx = half_idx * 8 + sub * 2;

    #pragma unroll 1
    for (int r = warp; r < 16; r += 8) {
        const int g = r >> 2;
        const int rr = r & 3;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(tp + 1280) + r);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
        const uint8_t sb_sc = __ldg(tp + 1024 + r * 16 + is);
        const float dl = dd.x * (float)(sb_sc & 0x0fu);
        const float ml = dd.y * (float)(sb_sc >> 4);
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 16 + w0_idx) * 4 + rr);
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 16 + w0_idx + 1) * 4 + rr);
        __half* out = dst + (size_t)(row0 + r) * (size_t)K + (size_t)sb * 256u + ib * 32 + sub * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b0 = (q0 >> (j * 8)) & 0xffu;
            const uint8_t b1 = (q1 >> (j * 8)) & 0xffu;
            out[j] = __float2half_rn(dl * (float)((b0 >> shift) & 3u) - ml);
            out[4 + j] = __float2half_rn(dl * (float)((b1 >> shift) & 3u) - ml);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q3_k_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int tile = (int)blockIdx.x;
    const int sb = (int)blockIdx.y;
    const int nb = ti_u32_uniform(K >> 8);
    const int row0 = tile * 16;
    if (row0 >= N || sb >= nb) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)sb) * 1760u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int half_l = sub >> 1;
    const int w0_idx = half_idx * 8 + sub * 2;
    const int h0_idx = sub * 2;
    const int lo_off = ((ib & 3) << 1) + half_l;
    const int hi_off = 8 + ((ib & 1) << 1) + half_l;

    #pragma unroll 1
    for (int r = warp; r < 16; r += 8) {
        const int g = r >> 2;
        const int rr = r & 3;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(tp + 1728) + r);
        const uint8_t* sc_p = tp + 1536 + r * 12;
        const uint32_t lo = ((uint32_t)__ldg(sc_p + lo_off) >> (ib & 4)) & 0x0fu;
        const uint32_t hi = ((uint32_t)__ldg(sc_p + hi_off) >> ((ib >> 1) << 1)) & 0x03u;
        const float dl = d * (float)((int)(lo | (hi << 4)) - 32);
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 16 + w0_idx) * 4 + rr);
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 16 + w0_idx + 1) * 4 + rr);
        const uint32_t h0 = __ldg(reinterpret_cast<const uint32_t*>(tp + 1024) + (g * 8 + h0_idx) * 4 + rr);
        const uint32_t h1 = __ldg(reinterpret_cast<const uint32_t*>(tp + 1024) + (g * 8 + h0_idx + 1) * 4 + rr);
        __half* out = dst + (size_t)(row0 + r) * (size_t)K + (size_t)sb * 256u + ib * 32 + sub * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b0 = (q0 >> (j * 8)) & 0xffu;
            const uint8_t b1 = (q1 >> (j * 8)) & 0xffu;
            const int m0 = (((h0 >> (j * 8)) >> ib) & 1u) ? 0 : 4;
            const int m1 = (((h1 >> (j * 8)) >> ib) & 1u) ? 0 : 4;
            out[j] = __float2half_rn(dl * (float)((int)((b0 >> shift) & 3u) - m0));
            out[4 + j] = __float2half_rn(dl * (float)((int)((b1 >> shift) & 3u) - m1));
        }
    }
}

__device__ __forceinline__ float hy4g_dot_row_q4_k(
    const uint8_t* __restrict__ w_row,
    const hy4g_block_q8_1* __restrict__ y_row,
    int nb,
    int lane
) {
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        uint8_t sc, mn;
        hy4g_get_scale_min_k4_u32(ib, hdr.y, hdr.z, hdr.w, sc, mn);
        const float dl = dd.x * (float)sc;
        const float ml = (sub == 0) ? -(dd.y * (float)mn) : 0.0f;
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + grp64 * 32 + sub * 8));
        const int w0 = (int)((is_hi ? (qv.x >> 4) : qv.x) & 0x0f0f0f0fu);
        const int w1 = (int)((is_hi ? (qv.y >> 4) : qv.y) & 0x0f0f0f0fu);
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float2 ds = __ldg(&yb->ds);
        acc = fmaf(ml, ds.y, fmaf(dl * ds.x, (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc));
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_q5_k(
    const uint8_t* __restrict__ w_row,
    const hy4g_block_q8_1* __restrict__ y_row,
    int nb,
    int lane
) {
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176u;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        uint8_t sc, mn;
        hy4g_get_scale_min_k4_u32(ib, hdr.y, hdr.z, hdr.w, sc, mn);
        const float dl = dd.x * (float)sc;
        const float ml = (sub == 0) ? -(dd.y * (float)mn) : 0.0f;
        const uint2 qh = __ldg(reinterpret_cast<const uint2*>(blk + 16 + sub * 8));
        const uint2 qs = __ldg(reinterpret_cast<const uint2*>(blk + 48 + grp64 * 32 + sub * 8));
        const int w0 = (int)(((is_hi ? (qs.x >> 4) : qs.x) & 0x0f0f0f0fu) | (((qh.x >> ib) & 0x01010101u) << 4));
        const int w1 = (int)(((is_hi ? (qs.y >> 4) : qs.y) & 0x0f0f0f0fu) | (((qh.y >> ib) & 0x01010101u) << 4));
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float2 ds = __ldg(&yb->ds);
        acc = fmaf(ml, ds.y, fmaf(dl * ds.x, (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc));
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_q6_k(
    const uint8_t* __restrict__ w_row,
    const hy4g_block_q8_1* __restrict__ y_row,
    int nb,
    int lane
) {
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210u;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 208));
        const float dl = d * (float)(int8_t)__ldg(blk + 192 + sc_idx);
        const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
        const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
        const uint32_t ql0 = hy4g_load_u32_a2_ldg(ql);
        const uint32_t ql1 = hy4g_load_u32_a2_ldg(ql + 4);
        const uint32_t qh0 = hy4g_load_u32_a2_ldg(qh);
        const uint32_t qh1 = hy4g_load_u32_a2_ldg(qh + 4);
        const uint32_t u0 = ((is_hi ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u1 = ((is_hi ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4);
        const int w0 = (int)((u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u));
        const int w1 = (int)((u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u));
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        acc = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc);
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_iq4_xs(
    const uint8_t* __restrict__ w_row,
    const hy4g_block_q8_1* __restrict__ y_row,
    int nb,
    int lane
) {
    const int ib = lane >> 2;
    const int sub = lane & 3;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 136u;
        const float dw = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t sl = __ldg(blk + 4 + (ib >> 1));
        const int ls = (int)(((ib & 1) ? (sl >> 4) : (sl & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = dw * (float)ls;
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 8 + ib * 16 + sub * 4));
        const int w_lo = hy4g_pack_iq4nl_4(q4 & 0x0fu, (q4 >> 8) & 0x0fu, (q4 >> 16) & 0x0fu, (q4 >> 24) & 0x0fu);
        const int w_hi = hy4g_pack_iq4nl_4((q4 >> 4) & 0x0fu, (q4 >> 12) & 0x0fu, (q4 >> 20) & 0x0fu, (q4 >> 28) & 0x0fu);
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        const int qa = __ldg(qp + sub);
        const int qb = __ldg(qp + 4 + sub);
        acc = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w_lo, qa, __dp4a(w_hi, qb, 0)), acc);
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_q8_0(
    const uint8_t* __restrict__ w_row,
    const hy4g_block_q8_1* __restrict__ y_row,
    int nb32,
    int lane
) {
    const int b_off = lane >> 3;
    const int q_off = lane & 7;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = b_off; b < nb32; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float dw = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
        const int w4 = (int)hy4g_load_u32_a2_ldg(blk + 2 + q_off * 4);
        const hy4g_block_q8_1* yb = y_row + b;
        const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
        acc = fmaf(dw * __ldg(&yb->ds.x), (float)__dp4a(w4, y4, 0), acc);
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_soa16_q4_k(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ y_row,
    int n,
    int nb,
    int lane
) {
    const int tile = n >> 4;
    const int r = n & 15;
    const int g = r >> 2;
    const int rr = r & 3;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    const int w0_idx = grp64 * 8 + sub * 2;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)b) * 2304u;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(tp + 2240) + r);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
        const uint32_t* sc3 = reinterpret_cast<const uint32_t*>(tp + 2048) + r * 3;
        uint8_t sc, mn;
        hy4g_get_scale_min_k4_u32(ib, __ldg(sc3), __ldg(sc3 + 1), __ldg(sc3 + 2), sc, mn);
        const float dl = dd.x * (float)sc;
        const float ml = (sub == 0) ? -(dd.y * (float)mn) : 0.0f;
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + w0_idx) * 4 + rr);
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + w0_idx + 1) * 4 + rr);
        const int w0 = (int)((is_hi ? (q0 >> 4) : q0) & 0x0f0f0f0fu);
        const int w1 = (int)((is_hi ? (q1 >> 4) : q1) & 0x0f0f0f0fu);
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float2 ds = __ldg(&yb->ds);
        acc = fmaf(ml, ds.y, fmaf(dl * ds.x, (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc));
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_soa16_q5_k(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ y_row,
    int n,
    int nb,
    int lane
) {
    const int tile = n >> 4;
    const int r = n & 15;
    const int g = r >> 2;
    const int rr = r & 3;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    const int w0_idx = grp64 * 8 + sub * 2;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)b) * 2816u;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(tp + 2752) + r);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
        const uint32_t* sc3 = reinterpret_cast<const uint32_t*>(tp + 2560) + r * 3;
        uint8_t sc, mn;
        hy4g_get_scale_min_k4_u32(ib, __ldg(sc3), __ldg(sc3 + 1), __ldg(sc3 + 2), sc, mn);
        const float dl = dd.x * (float)sc;
        const float ml = (sub == 0) ? -(dd.y * (float)mn) : 0.0f;
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + w0_idx) * 4 + rr);
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + w0_idx + 1) * 4 + rr);
        const uint32_t h0 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + (g * 8 + sub * 2) * 4 + rr);
        const uint32_t h1 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + (g * 8 + sub * 2 + 1) * 4 + rr);
        const int w0 = (int)(((is_hi ? (q0 >> 4) : q0) & 0x0f0f0f0fu) | (((h0 >> ib) & 0x01010101u) << 4));
        const int w1 = (int)(((is_hi ? (q1 >> 4) : q1) & 0x0f0f0f0fu) | (((h1 >> ib) & 0x01010101u) << 4));
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float2 ds = __ldg(&yb->ds);
        acc = fmaf(ml, ds.y, fmaf(dl * ds.x, (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc));
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_soa16_q6_k(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ y_row,
    int n,
    int nb,
    int lane
) {
    const int tile = n >> 4;
    const int r = n & 15;
    const int g = r >> 2;
    const int rr = r & 3;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi = q_part >> 1;
    const int ql_w = half_idx * 16 + (q_part & 1) * 8 + sub * 2;
    const int qh_w = half_idx * 8 + sub * 2;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)b) * 3360u;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(tp + 3328) + r);
        const float dl = d * (float)(int8_t)__ldg(tp + 3072 + r * 16 + sc_idx);
        const uint32_t ql0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + ql_w) * 4 + rr);
        const uint32_t ql1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + ql_w + 1) * 4 + rr);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + (g * 16 + qh_w) * 4 + rr);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + (g * 16 + qh_w + 1) * 4 + rr);
        const uint32_t u0 = ((is_hi ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u1 = ((is_hi ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4);
        const int w0 = (int)((u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u));
        const int w1 = (int)((u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u));
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        acc = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc);
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_soa16_iq4_xs(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ y_row,
    int n,
    int nb,
    int lane
) {
    const int tile = n >> 4;
    const int r = n & 15;
    const int g = r >> 2;
    const int rr = r & 3;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)b) * 2176u;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(tp + 2144) + r);
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(tp + 2112) + r);
        const uint32_t sl_all = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048) + r);
        const uint8_t sl = (sl_all >> ((ib >> 1) * 8)) & 0xffu;
        const int ls = (int)(((ib & 1) ? (sl >> 4) : (sl & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = d * (float)ls;
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 32 + ib * 4 + sub) * 4 + rr);
        const int w_lo = hy4g_pack_iq4nl_4(q4 & 0x0fu, (q4 >> 8) & 0x0fu, (q4 >> 16) & 0x0fu, (q4 >> 24) & 0x0fu);
        const int w_hi = hy4g_pack_iq4nl_4((q4 >> 4) & 0x0fu, (q4 >> 12) & 0x0fu, (q4 >> 20) & 0x0fu, (q4 >> 28) & 0x0fu);
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        const int qa = __ldg(qp + sub);
        const int qb = __ldg(qp + 4 + sub);
        acc = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w_lo, qa, __dp4a(w_hi, qb, 0)), acc);
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_q2_k(
    const uint8_t* __restrict__ w_row,
    const hy4g_block_q8_1* __restrict__ y_row,
    int nb,
    int lane
) {
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int is = ib * 2 + (sub >> 1);
    const int q_off = 16 + half_idx * 32 + sub * 8;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 84u;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 80));
        const float dmin = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 82));
        const uint8_t sb_sc = __ldg(blk + is);
        const float dl = d * (float)(sb_sc & 0x0fu);
        const float ml = dmin * (float)(sb_sc >> 4);
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(blk + q_off));
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(blk + q_off + 4));
        const int w0 = (int)((q0 >> shift) & 0x03030303u);
        const int w1 = (int)((q1 >> shift) & 0x03030303u);
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
        const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
        acc = fmaf(__ldg(&yb->ds.x), fmaf(dl, (float)dp, -ml * (float)sq), acc);
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_q3_k(
    const uint8_t* __restrict__ w_row,
    const hy4g_block_q8_1* __restrict__ y_row,
    int nb,
    int lane
) {
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int half_l = sub >> 1;
    const int lo_off = 96 + ((ib & 3) << 1) + half_l;
    const int hi_off = 104 + ((ib & 1) << 1) + half_l;
    const int q_off = 32 + half_idx * 32 + sub * 8;
    const int h_off = sub * 8;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 110u;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 108));
        const uint32_t lo = ((uint32_t)__ldg(blk + lo_off) >> (ib & 4)) & 0x0fu;
        const uint32_t hi = ((uint32_t)__ldg(blk + hi_off) >> ((ib >> 1) << 1)) & 0x03u;
        const float dl = d * (float)((int)(lo | (hi << 4)) - 32);
        const uint32_t q0 = hy4g_load_u32_a2_ldg(blk + q_off);
        const uint32_t q1 = hy4g_load_u32_a2_ldg(blk + q_off + 4);
        const uint32_t h0 = hy4g_load_u32_a2_ldg(blk + h_off);
        const uint32_t h1 = hy4g_load_u32_a2_ldg(blk + h_off + 4);
        const int w0 = (int)(((q0 >> shift) & 0x03030303u) | (((~(h0 >> ib)) & 0x01010101u) * 0xfcu));
        const int w1 = (int)(((q1 >> shift) & 0x03030303u) | (((~(h1 >> ib)) & 0x01010101u) * 0xfcu));
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        acc = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc);
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_soa16_q2_k(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ y_row,
    int n,
    int nb,
    int lane
) {
    const int tile = n >> 4;
    const int r = n & 15;
    const int g = r >> 2;
    const int rr = r & 3;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int is = ib * 2 + (sub >> 1);
    const int w0_idx = half_idx * 8 + sub * 2;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)b) * 1344u;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(tp + 1280) + r);
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&dm));
        const uint8_t sb_sc = __ldg(tp + 1024 + r * 16 + is);
        const float dl = dd.x * (float)(sb_sc & 0x0fu);
        const float ml = dd.y * (float)(sb_sc >> 4);
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 16 + w0_idx) * 4 + rr);
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 16 + w0_idx + 1) * 4 + rr);
        const int w0 = (int)((q0 >> shift) & 0x03030303u);
        const int w1 = (int)((q1 >> shift) & 0x03030303u);
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
        const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
        acc = fmaf(__ldg(&yb->ds.x), fmaf(dl, (float)dp, -ml * (float)sq), acc);
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_soa16_q3_k(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ y_row,
    int n,
    int nb,
    int lane
) {
    const int tile = n >> 4;
    const int r = n & 15;
    const int g = r >> 2;
    const int rr = r & 3;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int half_l = sub >> 1;
    const int w0_idx = half_idx * 8 + sub * 2;
    const int h0_idx = sub * 2;
    const int lo_off = ((ib & 3) << 1) + half_l;
    const int hi_off = 8 + ((ib & 1) << 1) + half_l;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* tp = W + ((size_t)tile * (size_t)nb + (size_t)b) * 1760u;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(tp + 1728) + r);
        const uint8_t* sc_p = tp + 1536 + r * 12;
        const uint32_t lo = ((uint32_t)__ldg(sc_p + lo_off) >> (ib & 4)) & 0x0fu;
        const uint32_t hi = ((uint32_t)__ldg(sc_p + hi_off) >> ((ib >> 1) << 1)) & 0x03u;
        const float dl = d * (float)((int)(lo | (hi << 4)) - 32);
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 16 + w0_idx) * 4 + rr);
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(tp) + (g * 16 + w0_idx + 1) * 4 + rr);
        const uint32_t h0 = __ldg(reinterpret_cast<const uint32_t*>(tp + 1024) + (g * 8 + h0_idx) * 4 + rr);
        const uint32_t h1 = __ldg(reinterpret_cast<const uint32_t*>(tp + 1024) + (g * 8 + h0_idx + 1) * 4 + rr);
        const int w0 = (int)(((q0 >> shift) & 0x03030303u) | (((~(h0 >> ib)) & 0x01010101u) * 0xfcu));
        const int w1 = (int)(((q1 >> shift) & 0x03030303u) | (((~(h1 >> ib)) & 0x01010101u) * 0xfcu));
        const hy4g_block_q8_1* yb = y_row + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        acc = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc);
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_row_f32(
    const float* __restrict__ w_row,
    const float* __restrict__ x_row,
    int K,
    int lane
) {
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    float acc = 0.0f;
    #pragma unroll 1
    for (int i = lane; i < k4; i += 32) {
        const float4 wv = __ldg(w4 + i);
        const float4 xv = __ldg(x4 + i);
        acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    return hy4g_warp_sum_f32(acc);
}

__device__ __forceinline__ float hy4g_dot_dispatch(
    int fmt,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    const float* __restrict__ X_f32,
    int tok_idx,
    int n,
    int K,
    int lane
) {
    const int nb256 = K >> 8;
    const int nb32 = K >> 5;
    if (fmt == 0) {
        const size_t rb = (size_t)nb256 * 144u;
        return hy4g_dot_row_q4_k(W + (size_t)n * rb, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, nb256, lane);
    } else if (fmt == 1) {
        const size_t rb = (size_t)nb256 * 176u;
        return hy4g_dot_row_q5_k(W + (size_t)n * rb, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, nb256, lane);
    } else if (fmt == 2) {
        const size_t rb = (size_t)nb256 * 210u;
        return hy4g_dot_row_q6_k(W + (size_t)n * rb, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, nb256, lane);
    } else if (fmt == 3) {
        const size_t rb = (size_t)nb256 * 136u;
        return hy4g_dot_row_iq4_xs(W + (size_t)n * rb, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, nb256, lane);
    } else if (fmt == 4) {
        const size_t rb = (size_t)nb32 * 34u;
        return hy4g_dot_row_q8_0(W + (size_t)n * rb, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, nb32, lane);
    } else if (fmt == 5) {
        return hy4g_dot_row_soa16_q4_k(W, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, n, nb256, lane);
    } else if (fmt == 6) {
        return hy4g_dot_row_soa16_q5_k(W, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, n, nb256, lane);
    } else if (fmt == 7) {
        return hy4g_dot_row_soa16_q6_k(W, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, n, nb256, lane);
    } else if (fmt == 8) {
        return hy4g_dot_row_soa16_iq4_xs(W, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, n, nb256, lane);
    } else if (fmt == 10) {
        const size_t rb = (size_t)nb256 * 84u;
        return hy4g_dot_row_q2_k(W + (size_t)n * rb, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, nb256, lane);
    } else if (fmt == 11) {
        const size_t rb = (size_t)nb256 * 110u;
        return hy4g_dot_row_q3_k(W + (size_t)n * rb, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, nb256, lane);
    } else if (fmt == 12) {
        return hy4g_dot_row_soa16_q2_k(W, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, n, nb256, lane);
    } else if (fmt == 13) {
        return hy4g_dot_row_soa16_q3_k(W, reinterpret_cast<const hy4g_block_q8_1*>(X_q8) + (size_t)tok_idx * (size_t)nb32, n, nb256, lane);
    } else {
        return hy4g_dot_row_f32(
            reinterpret_cast<const float*>(W) + (size_t)n * (size_t)K,
            X_f32 + (size_t)tok_idx * (size_t)K,
            K,
            lane
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_hy4g_moe_grouped_gu_swiglu10(
    const Hy4gMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8,
    const float* __restrict__ X_f32,
    float* __restrict__ mid_f32,
    int n_groups,
    int ff_exp,
    int K,
    int gate_fmt,
    int up_fmt
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int g = ti_u32_uniform((int)blockIdx.y);
    if (g >= n_groups || n >= ff_exp) return;

    const Hy4gMoeGroupDesc d = descs[g];
    const uint8_t* wg = reinterpret_cast<const uint8_t*>(ti_u64_uniform(d.gate_ptr));
    const uint8_t* wu = reinterpret_cast<const uint8_t*>(ti_u64_uniform(d.up_ptr));
    const int mc = ti_u32_uniform(d.m_cnt);
    const int mid_base = ti_u32_uniform(d.mid_base);
    const int ff_u = ti_u32_uniform(ff_exp);
    const int k_u = ti_u32_uniform(K);
    const int gf_u = ti_u32_uniform(gate_fmt);
    const int uf_u = ti_u32_uniform(up_fmt);

    #pragma unroll 1
    for (int m = 0; m < mc; ++m) {
        const int tok = ti_u32_uniform(d.tok_ids[m]);
        const float gv = hy4g_dot_dispatch(gf_u, wg, X_q8, X_f32, tok, n, k_u, lane);
        const float uv = hy4g_dot_dispatch(uf_u, wu, X_q8, X_f32, tok, n, k_u, lane);
        if (lane == 0) {
            mid_f32[(size_t)(mid_base + m) * (size_t)ff_u + n] = hy4g_swiglu_clamp10(gv, uv);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_hy4g_moe_grouped_down_pairs(
    const Hy4gMoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8,
    const float* __restrict__ mid_f32,
    float* __restrict__ y_pairs,
    int n_groups,
    int D,
    int ff_exp,
    int fmt
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int g = ti_u32_uniform((int)blockIdx.y);
    if (g >= n_groups || n >= D) return;

    const Hy4gMoeGroupDesc d = descs[g];
    const uint8_t* wd = reinterpret_cast<const uint8_t*>(ti_u64_uniform(d.down_ptr));
    const int mc = ti_u32_uniform(d.m_cnt);
    const int mid_base = ti_u32_uniform(d.mid_base);
    const int d_u = ti_u32_uniform(D);
    const int ff_u = ti_u32_uniform(ff_exp);
    const int fmt_u = ti_u32_uniform(fmt);

    #pragma unroll 1
    for (int m = 0; m < mc; ++m) {
        const int p_idx = mid_base + m;
        const float v = hy4g_dot_dispatch(fmt_u, wd, mid_q8, mid_f32, p_idx, n, ff_u, lane);
        if (lane == 0) {
            y_pairs[(size_t)p_idx * (size_t)d_u + n] = v;
        }
    }
}
