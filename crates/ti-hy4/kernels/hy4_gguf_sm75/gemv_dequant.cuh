extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_embed_q8_0_f32(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int M,
    int HID,
    int n_streams
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int hid_u = ti_u32_uniform(HID);
    const int ns_u = ti_u32_uniform(n_streams);
    const int tok = ti_u32_uniform(ids[m]);
    const int nb = hid_u >> 5;
    const uint8_t* row = W + (size_t)tok * (size_t)nb * 34u;
    for (int d = tid; d < hid_u; d += 256) {
        const int b = d >> 5;
        const int i = d & 31;
        const uint8_t* blk = row + (size_t)b * 34u;
        const float sc = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
        const float v = (float)(int8_t)__ldg(blk + 2 + i) * sc;
        for (int s = 0; s < ns_u; ++s) {
            out[((size_t)m * (size_t)ns_u + (size_t)s) * (size_t)hid_u + d] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_embed_bf16_f32(
    const uint16_t* __restrict__ W,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int M,
    int HID,
    int n_streams
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int hid_u = ti_u32_uniform(HID);
    const int ns_u = ti_u32_uniform(n_streams);
    const int tok = ti_u32_uniform(ids[m]);
    const uint16_t* row = W + (size_t)tok * (size_t)hid_u;
    for (int d = tid; d < hid_u; d += 256) {
        const float v = hy4g_bf16_to_f32(__ldg(row + d));
        for (int s = 0; s < ns_u; ++s) {
            out[((size_t)m * (size_t)ns_u + (size_t)s) * (size_t)hid_u + d] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_embed_f16_f32(
    const uint16_t* __restrict__ W,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int M,
    int HID,
    int n_streams
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int hid_u = ti_u32_uniform(HID);
    const int ns_u = ti_u32_uniform(n_streams);
    const int tok = ti_u32_uniform(ids[m]);
    const uint16_t* row = W + (size_t)tok * (size_t)hid_u;
    for (int d = tid; d < hid_u; d += 256) {
        const float v = hy4g_load_f16_as_f32_ldg(row + d);
        for (int s = 0; s < ns_u; ++s) {
            out[((size_t)m * (size_t)ns_u + (size_t)s) * (size_t)hid_u + d] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_embed_f32_f32(
    const float* __restrict__ W,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int M,
    int HID,
    int n_streams
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int hid_u = ti_u32_uniform(HID);
    const int ns_u = ti_u32_uniform(n_streams);
    const int tok = ti_u32_uniform(ids[m]);
    const float* row = W + (size_t)tok * (size_t)hid_u;
    for (int d = tid; d < hid_u; d += 256) {
        const float v = __ldg(row + d);
        for (int s = 0; s < ns_u; ++s) {
            out[((size_t)m * (size_t)ns_u + (size_t)s) * (size_t)hid_u + d] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_embed_kquant_f32(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int M,
    int HID,
    int n_streams,
    int qkind
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int hid_u = ti_u32_uniform(HID);
    const int ns_u = ti_u32_uniform(n_streams);
    const int tok = ti_u32_uniform(ids[m]);
    const int nb = hid_u >> 8;
    const size_t sb_bytes = (qkind == 2) ? 84u : ((qkind == 3) ? 110u : ((qkind == 4) ? 144u : ((qkind == 5) ? 176u : 210u)));
    const uint8_t* row = W + (size_t)tok * (size_t)nb * sb_bytes;
    for (int d = tid; d < hid_u; d += 256) {
        const int sb = d >> 8;
        const int i = d & 255;
        const uint8_t* blk = row + (size_t)sb * sb_bytes;
        float v = 0.0f;
        if (qkind == 2) {
            const float dv = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 80));
            const float dm = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 82));
            const int ib = i >> 5;
            const int sub = i & 31;
            const int is = ib * 2 + (sub >> 4);
            const uint8_t sb_sc = __ldg(blk + is);
            const uint8_t qb = __ldg(blk + 16 + (ib >> 2) * 32 + sub);
            const int q = (int)((qb >> ((ib & 3) << 1)) & 3u);
            v = dv * (float)(sb_sc & 0x0fu) * (float)q - dm * (float)(sb_sc >> 4);
        } else if (qkind == 3) {
            const float dv = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 108));
            const int ib = i >> 5;
            const int sub = i & 31;
            const int hl = sub >> 4;
            const uint32_t lo = ((uint32_t)__ldg(blk + 96 + ((ib & 3) << 1) + hl) >> (ib & 4)) & 0x0fu;
            const uint32_t hi = ((uint32_t)__ldg(blk + 104 + ((ib & 1) << 1) + hl) >> ((ib >> 1) << 1)) & 0x03u;
            const int sc = (int)(lo | (hi << 4)) - 32;
            const int q2 = (int)((__ldg(blk + 32 + (ib >> 2) * 32 + sub) >> ((ib & 3) << 1)) & 3u);
            const int hm = (__ldg(blk + sub) & (1u << ib)) ? 0 : 4;
            v = dv * (float)sc * (float)(q2 - hm);
        } else if (qkind == 4 || qkind == 5) {
            const float dv = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
            const float dm = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 2));
            const int ib = i >> 5;
            const int sub = i & 31;
            const int grp64 = ib >> 1;
            const int is_hi = ib & 1;
            uint8_t sc, mn;
            hy4g_get_scale_min_k4(ib, blk + 4, sc, mn);
            const uint8_t qb = __ldg(blk + ((qkind == 4) ? 16 : 48) + grp64 * 32 + sub);
            int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu));
            if (qkind == 5) {
                const uint8_t qhb = __ldg(blk + 16 + sub);
                if (qhb & (1u << ib)) q |= 16;
            }
            v = dv * (float)sc * (float)q - dm * (float)mn;
        } else {
            const float dv = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 208));
            const int half_idx = i >> 7;
            const int r = i & 127;
            const int q_part = r >> 5;
            const int sub = r & 31;
            const int is_hi = q_part >> 1;
            const int ql_off = (q_part & 1) * 32;
            const int qh_sh = q_part * 2;
            const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 4);
            const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
            const uint8_t ql = __ldg(blk + half_idx * 64 + ql_off + sub);
            const uint8_t qh = __ldg(blk + 128 + half_idx * 32 + sub);
            const int q = (int)((is_hi ? (ql >> 4) : (ql & 0x0fu)) | (((qh >> qh_sh) & 3u) << 4)) - 32;
            v = dv * (float)sc * (float)q;
        }
        for (int s = 0; s < ns_u; ++s) {
            out[((size_t)m * (size_t)ns_u + (size_t)s) * (size_t)hid_u + d] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_repack_q8_0_to_soa(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 5));
    if (blk >= total) return;
    const uint8_t* s = src + (size_t)blk * 34u;
    dst[(size_t)blk * 32u + lane] = __ldg(s + 2 + lane);
    if (lane == 0) {
        reinterpret_cast<uint16_t*>(dst + (size_t)total * 32u)[blk] =
            __ldg(reinterpret_cast<const uint16_t*>(s));
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q8_0_impl(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ xb,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 5);
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34u;
    const int b_off = lane >> 3;
    const int q_off = lane & 7;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float dw = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
        const int w4 = (int)hy4g_load_u32_a2_ldg(blk + 2 + q_off * 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const hy4g_block_q8_1* yb = xb + (size_t)(m0 + m) * (size_t)nb + b;
            const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)__dp4a(w4, y4, 0), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q8_0_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(X_q8_1);
    switch (mc) {
        case 1: hy4g_gemv_q8_0_impl<1>(W, xb, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q8_0_impl<2>(W, xb, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q8_0_impl<3>(W, xb, Y, m0, n, N, K); break;
        default: hy4g_gemv_q8_0_impl<4>(W, xb, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q8_0_f32_impl(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 5);
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34u;
    const int b_off = lane >> 3;
    const int q_off = lane & 7;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float dw = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
        const uint32_t w4 = hy4g_load_u32_a2_ldg(blk + 2 + q_off * 4);
        const float f0 = (float)(int8_t)(w4 & 0xffu);
        const float f1 = (float)(int8_t)((w4 >> 8) & 0xffu);
        const float f2 = (float)(int8_t)((w4 >> 16) & 0xffu);
        const float f3 = (float)(int8_t)(w4 >> 24);
        const int x4_idx = b * 8 + q_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + m) * (size_t)K) + x4_idx);
            const float dot = fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, f3 * xv.w)));
            acc[m] = fmaf(dw, dot, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q8_0_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    switch (mc) {
        case 1: hy4g_gemv_q8_0_f32_impl<1>(W, X, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q8_0_f32_impl<2>(W, X, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q8_0_f32_impl<3>(W, X, Y, m0, n, N, K); break;
        default: hy4g_gemv_q8_0_f32_impl<4>(W, X, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q8_0_soa_f32_impl(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 5);
    const size_t total = (size_t)N * (size_t)nb;
    const uint32_t* qs1 = reinterpret_cast<const uint32_t*>(W + (size_t)n * (size_t)nb * 32u);
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(W + total * 32u) + (size_t)n * (size_t)nb;
    const int b_off = lane >> 3;
    const int q_off = lane & 7;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = b_off; b < nb; b += 4) {
        const float dw = hy4g_load_f16_as_f32_ldg(d_row + b);
        const uint32_t w4 = __ldg(qs1 + b * 8 + q_off);
        const float f0 = (float)(int8_t)(w4 & 0xffu);
        const float f1 = (float)(int8_t)((w4 >> 8) & 0xffu);
        const float f2 = (float)(int8_t)((w4 >> 16) & 0xffu);
        const float f3 = (float)(int8_t)(w4 >> 24);
        const int x4_idx = b * 8 + q_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + m) * (size_t)K) + x4_idx);
            const float dot = fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, f3 * xv.w)));
            acc[m] = fmaf(dw, dot, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q8_0_soa_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    switch (mc) {
        case 1: hy4g_gemv_q8_0_soa_f32_impl<1>(W, X, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q8_0_soa_f32_impl<2>(W, X, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q8_0_soa_f32_impl<3>(W, X, Y, m0, n, N, K); break;
        default: hy4g_gemv_q8_0_soa_f32_impl<4>(W, X, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q8_0_soa_impl(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ xb,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 5);
    const size_t total = (size_t)N * (size_t)nb;
    const int4* qs4 = reinterpret_cast<const int4*>(W + (size_t)n * (size_t)nb * 32u);
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(W + total * 32u) + (size_t)n * (size_t)nb;
    const int b_off = lane >> 1;
    const int half_b = lane & 1;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = b_off; b < nb; b += 16) {
        const int4 w16 = __ldg(qs4 + b * 2 + half_b);
        const float dw = hy4g_load_f16_as_f32_ldg(d_row + b);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const hy4g_block_q8_1* yb = xb + (size_t)(m0 + m) * (size_t)nb + b;
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 yl = __ldg(y2);
            const int2 yh = __ldg(y2 + 1);
            const int dp = __dp4a(
                w16.x, yl.x,
                __dp4a(w16.y, yl.y, __dp4a(w16.z, yh.x, __dp4a(w16.w, yh.y, 0)))
            );
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q8_0_soa_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(X_q8_1);
    switch (mc) {
        case 1: hy4g_gemv_q8_0_soa_impl<1>(W, xb, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q8_0_soa_impl<2>(W, xb, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q8_0_soa_impl<3>(W, xb, Y, m0, n, N, K); break;
        default: hy4g_gemv_q8_0_soa_impl<4>(W, xb, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q4_k_impl(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ xb,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 8);
    const int nb32 = ti_u32_uniform(K >> 5);
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 144u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 144u;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        uint8_t sc, mn;
        hy4g_get_scale_min_k4_u32(ib, hdr.y, hdr.z, hdr.w, sc, mn);
        const float dl = dd.x * (float)sc;
        const float ml = (sub == 0) ? -(dd.y * (float)mn) : 0.0f;
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + grp64 * 32 + sub * 8));
        const int w0 = (int)((is_hi ? (qv.x >> 4) : qv.x) & 0x0f0f0f0fu);
        const int w1 = (int)((is_hi ? (qv.y >> 4) : qv.y) & 0x0f0f0f0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const hy4g_block_q8_1* yb = xb + (size_t)(m0 + m) * (size_t)nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const float2 ds = __ldg(&yb->ds);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(ml, ds.y, fmaf(dl * ds.x, (float)dp, acc[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q4_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(X_q8_1);
    switch (mc) {
        case 1: hy4g_gemv_q4_k_impl<1>(W, xb, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q4_k_impl<2>(W, xb, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q4_k_impl<3>(W, xb, Y, m0, n, N, K); break;
        default: hy4g_gemv_q4_k_impl<4>(W, xb, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q5_k_impl(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ xb,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 8);
    const int nb32 = ti_u32_uniform(K >> 5);
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 176u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 176u;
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
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const hy4g_block_q8_1* yb = xb + (size_t)(m0 + m) * (size_t)nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const float2 ds = __ldg(&yb->ds);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(ml, ds.y, fmaf(dl * ds.x, (float)dp, acc[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q5_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(X_q8_1);
    switch (mc) {
        case 1: hy4g_gemv_q5_k_impl<1>(W, xb, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q5_k_impl<2>(W, xb, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q5_k_impl<3>(W, xb, Y, m0, n, N, K); break;
        default: hy4g_gemv_q5_k_impl<4>(W, xb, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q6_k_impl(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ xb,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 8);
    const int nb32 = ti_u32_uniform(K >> 5);
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 210u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 210u;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 208));
        const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
        const float dl = d * (float)sc;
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
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const hy4g_block_q8_1* yb = xb + (size_t)(m0 + m) * (size_t)nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q6_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(X_q8_1);
    switch (mc) {
        case 1: hy4g_gemv_q6_k_impl<1>(W, xb, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q6_k_impl<2>(W, xb, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q6_k_impl<3>(W, xb, Y, m0, n, N, K); break;
        default: hy4g_gemv_q6_k_impl<4>(W, xb, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q4_0_impl(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ xb,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 5);
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 18u;
    const int b_off = lane >> 2;
    const int sub = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = b_off; b < nb; b += 8) {
        const uint8_t* blk = wr + (size_t)b * 18u;
        const float dw = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
        const uint32_t q4 = hy4g_load_u32_a2_ldg(blk + 2 + sub * 4);
        const int w_lo = (int)(q4 & 0x0f0f0f0fu);
        const int w_hi = (int)((q4 >> 4) & 0x0f0f0f0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const hy4g_block_q8_1* yb = xb + (size_t)(m0 + m) * (size_t)nb + b;
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            const int q_lo = __ldg(qp + sub);
            const int q_hi = __ldg(qp + 4 + sub);
            const float2 ds = __ldg(&yb->ds);
            const int dp = __dp4a(w_lo, q_lo, __dp4a(w_hi, q_hi, 0));
            const float term = fmaf(ds.x, (float)dp, (sub == 0) ? (-8.0f * ds.y) : 0.0f);
            acc[m] = fmaf(dw, term, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q4_0_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(X_q8_1);
    switch (mc) {
        case 1: hy4g_gemv_q4_0_impl<1>(W, xb, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q4_0_impl<2>(W, xb, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q4_0_impl<3>(W, xb, Y, m0, n, N, K); break;
        default: hy4g_gemv_q4_0_impl<4>(W, xb, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_iq4_xs_impl(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ xb,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 8);
    const int nb32 = ti_u32_uniform(K >> 5);
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 136u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 136u;
        const float dw = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t sl = __ldg(blk + 4 + (ib >> 1));
        const int ls = (int)(((ib & 1) ? (sl >> 4) : (sl & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = dw * (float)ls;
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 8 + ib * 16 + sub * 4));
        const int w_lo = hy4g_pack_iq4nl_4(q4 & 0x0fu, (q4 >> 8) & 0x0fu, (q4 >> 16) & 0x0fu, (q4 >> 24) & 0x0fu);
        const int w_hi = hy4g_pack_iq4nl_4((q4 >> 4) & 0x0fu, (q4 >> 12) & 0x0fu, (q4 >> 20) & 0x0fu, (q4 >> 28) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const hy4g_block_q8_1* yb = xb + (size_t)(m0 + m) * (size_t)nb32 + b * 8 + ib;
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            const int qa = __ldg(qp + sub);
            const int qb = __ldg(qp + 4 + sub);
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w_lo, qa, __dp4a(w_hi, qb, 0)), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_iq4_xs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(X_q8_1);
    switch (mc) {
        case 1: hy4g_gemv_iq4_xs_impl<1>(W, xb, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_iq4_xs_impl<2>(W, xb, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_iq4_xs_impl<3>(W, xb, Y, m0, n, N, K); break;
        default: hy4g_gemv_iq4_xs_impl<4>(W, xb, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_bf16_impl(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int k4 = ti_u32_uniform(K >> 2);
    const uint2* w4 = reinterpret_cast<const uint2*>(W + (size_t)n * (size_t)K);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int i = lane; i < k4; i += 32) {
        const uint2 p = __ldg(w4 + i);
        const float f0 = hy4g_bf16_to_f32((uint16_t)(p.x & 0xffffu));
        const float f1 = hy4g_bf16_to_f32((uint16_t)(p.x >> 16));
        const float f2 = hy4g_bf16_to_f32((uint16_t)(p.y & 0xffffu));
        const float f3 = hy4g_bf16_to_f32((uint16_t)(p.y >> 16));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + m) * (size_t)K) + i);
            acc[m] = fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, fmaf(f3, xv.w, acc[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_hy4g_gemv_bf16_f32(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 8);
    if (n >= N || m0 >= M) return;
    const int mc = min(8, M - m0);
    switch (mc) {
        case 1: hy4g_gemv_bf16_impl<1>(W, X, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_bf16_impl<2>(W, X, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_bf16_impl<3>(W, X, Y, m0, n, N, K); break;
        case 4: hy4g_gemv_bf16_impl<4>(W, X, Y, m0, n, N, K); break;
        case 5: hy4g_gemv_bf16_impl<5>(W, X, Y, m0, n, N, K); break;
        case 6: hy4g_gemv_bf16_impl<6>(W, X, Y, m0, n, N, K); break;
        case 7: hy4g_gemv_bf16_impl<7>(W, X, Y, m0, n, N, K); break;
        default: hy4g_gemv_bf16_impl<8>(W, X, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_f16_impl(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int k4 = ti_u32_uniform(K >> 2);
    const uint2* w4 = reinterpret_cast<const uint2*>(W + (size_t)n * (size_t)K);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int i = lane; i < k4; i += 32) {
        const uint2 p = __ldg(w4 + i);
        const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&p.x));
        const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&p.y));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + m) * (size_t)K) + i);
            acc[m] = fmaf(h0.x, xv.x, fmaf(h0.y, xv.y, fmaf(h1.x, xv.z, fmaf(h1.y, xv.w, acc[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_f16_f32(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    switch (mc) {
        case 1: hy4g_gemv_f16_impl<1>(W, X, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_f16_impl<2>(W, X, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_f16_impl<3>(W, X, Y, m0, n, N, K); break;
        default: hy4g_gemv_f16_impl<4>(W, X, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_f32_impl(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int k4 = ti_u32_uniform(K >> 2);
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)n * (size_t)K);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int i = lane; i < k4; i += 32) {
        const float4 wv = __ldg(w4 + i);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + m) * (size_t)K) + i);
            acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_f32_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    switch (mc) {
        case 1: hy4g_gemv_f32_impl<1>(W, X, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_f32_impl<2>(W, X, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_f32_impl<3>(W, X, Y, m0, n, N, K); break;
        default: hy4g_gemv_f32_impl<4>(W, X, Y, m0, n, N, K); break;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q8_0_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 5));
    if (blk >= total) return;
    const uint8_t* p = W + (size_t)blk * 34u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(p));
    dst[(size_t)blk * 32u + lane] = __float2half_rn(d * (float)(int8_t)__ldg(p + 2 + lane));
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q8_0_soa_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 5));
    if (blk >= total) return;
    const float d = hy4g_load_f16_as_f32_ldg(
        reinterpret_cast<const uint16_t*>(W + (size_t)total * 32u) + blk
    );
    dst[(size_t)blk * 32u + lane] = __float2half_rn(d * (float)(int8_t)__ldg(W + (size_t)blk * 32u + lane));
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q4_k_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk_idx = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 8));
    if (blk_idx >= total) return;
    const uint8_t* blk = W + (size_t)blk_idx * 144u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
    const float dmin = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 2));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    uint8_t sc, mn;
    hy4g_get_scale_min_k4(ib, blk + 4, sc, mn);
    const float dl = d * (float)sc;
    const float ml = dmin * (float)mn;
    const uint8_t* qp = blk + 16 + grp64 * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = __ldg(qp + j);
        const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu));
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q5_k_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk_idx = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 8));
    if (blk_idx >= total) return;
    const uint8_t* blk = W + (size_t)blk_idx * 176u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
    const float dmin = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 2));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    const uint8_t hm = (uint8_t)(1u << ib);
    uint8_t sc, mn;
    hy4g_get_scale_min_k4(ib, blk + 4, sc, mn);
    const float dl = d * (float)sc;
    const float ml = dmin * (float)mn;
    const uint8_t* qh = blk + 16 + sub * 8;
    const uint8_t* qs = blk + 48 + grp64 * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = __ldg(qs + j);
        const int h = (__ldg(qh + j) & hm) ? 16 : 0;
        const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu)) | h;
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q6_k_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk_idx = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 8));
    if (blk_idx >= total) return;
    const uint8_t* blk = W + (size_t)blk_idx * 210u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 208));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);
    const float dl = d * (float)(int8_t)__ldg(blk + 192 + sc_idx);
    const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
    const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t l = __ldg(ql + j);
        const uint8_t h = (__ldg(qh + j) >> qh_sh) & 3u;
        const int q = (int)((is_hi ? (l >> 4) : (l & 0x0fu)) | (h << 4)) - 32;
        out[j] = __float2half_rn(dl * (float)q);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q4_0_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk_idx = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 5));
    if (blk_idx >= total) return;
    const uint8_t* blk = W + (size_t)blk_idx * 18u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
    const uint8_t qb = __ldg(blk + 2 + (lane & 15));
    const int q = (int)((lane < 16) ? (qb & 0x0fu) : (qb >> 4)) - 8;
    dst[(size_t)blk_idx * 32u + lane] = __float2half_rn(d * (float)q);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_iq4_xs_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    __shared__ int8_t s_lut[16];
    if ((int)threadIdx.x < 16) s_lut[threadIdx.x] = c_hy4g_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk_idx = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 8));
    if (blk_idx >= total) return;
    const uint8_t* blk = W + (size_t)blk_idx * 136u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
    const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const uint8_t sl = __ldg(blk + 4 + (ib >> 1));
    const int ls = (int)(((ib & 1) ? (sl >> 4) : (sl & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
    const float dl = d * (float)ls;
    const uint8_t* qp = blk + 8 + ib * 16 + sub * 4;
    __half* out = dst + (size_t)blk_idx * 256u + ib * 32;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t qb = __ldg(qp + j);
        out[sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb & 0x0fu]);
        out[16 + sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb >> 4]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_bf16_f16(
    const uint16_t* __restrict__ W,
    __half* __restrict__ dst,
    int n
) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half_rn(hy4g_bf16_to_f32(__ldg(W + idx)));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_f32_f16(
    const float* __restrict__ W,
    __half* __restrict__ dst,
    int n
) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half_rn(__ldg(W + idx));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q8_0_r4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    const int bi = ti_u32_uniform((int)blockIdx.y);
    const int nb = ti_u32_uniform(K >> 5);
    if (n >= N || bi >= nb) return;
    const int rg = n >> 2;
    const int r = n & 3;
    const uint8_t* blk = W + ((size_t)rg * (size_t)nb + (size_t)bi) * 136u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + r * 2));
    const int8_t q = (int8_t)__ldg(blk + 8 + r * 32 + lane);
    dst[(size_t)n * (size_t)K + (size_t)bi * 32u + lane] = __float2half_rn(d * (float)q);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q4_k_r4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    const int bi = ti_u32_uniform((int)blockIdx.y);
    const int nb = ti_u32_uniform(K >> 8);
    if (n >= N || bi >= nb) return;
    const int rg = n >> 2;
    const int r = n & 3;
    const uint8_t* blk = W + ((size_t)rg * (size_t)nb + (size_t)bi) * 576u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + r * 2));
    const float dmin = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 8 + r * 2));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    uint8_t sc, mn;
    hy4g_get_scale_min_k4(ib, blk + 16 + r * 12, sc, mn);
    const float dl = d * (float)sc;
    const float ml = dmin * (float)mn;
    const uint8_t* qp = blk + 64 + r * 128 + grp64 * 32 + sub * 8;
    __half* out = dst + (size_t)n * (size_t)K + (size_t)bi * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = __ldg(qp + j);
        const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu));
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q5_k_r4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    const int bi = ti_u32_uniform((int)blockIdx.y);
    const int nb = ti_u32_uniform(K >> 8);
    if (n >= N || bi >= nb) return;
    const int rg = n >> 2;
    const int r = n & 3;
    const uint8_t* blk = W + ((size_t)rg * (size_t)nb + (size_t)bi) * 704u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + r * 2));
    const float dmin = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 8 + r * 2));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    const uint8_t hm = (uint8_t)(1u << ib);
    uint8_t sc, mn;
    hy4g_get_scale_min_k4(ib, blk + 16 + r * 12, sc, mn);
    const float dl = d * (float)sc;
    const float ml = dmin * (float)mn;
    const uint8_t* qh = blk + 64 + r * 32 + sub * 8;
    const uint8_t* qs = blk + 192 + r * 128 + grp64 * 32 + sub * 8;
    __half* out = dst + (size_t)n * (size_t)K + (size_t)bi * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = __ldg(qs + j);
        const int h = (__ldg(qh + j) & hm) ? 16 : 0;
        const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu)) | h;
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q6_k_r4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    const int bi = ti_u32_uniform((int)blockIdx.y);
    const int nb = ti_u32_uniform(K >> 8);
    if (n >= N || bi >= nb) return;
    const int rg = n >> 2;
    const int r = n & 3;
    const uint8_t* blk = W + ((size_t)rg * (size_t)nb + (size_t)bi) * 840u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + r * 2));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);
    const float dl = d * (float)(int8_t)__ldg(blk + 8 + r * 16 + sc_idx);
    const uint8_t* qh = blk + 72 + r * 64 + half_idx * 32 + sub * 8;
    const uint8_t* ql = blk + 328 + r * 128 + half_idx * 64 + ql_off + sub * 8;
    __half* out = dst + (size_t)n * (size_t)K + (size_t)bi * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t l = __ldg(ql + j);
        const uint8_t h = (__ldg(qh + j) >> qh_sh) & 3u;
        const int q = (int)((is_hi ? (l >> 4) : (l & 0x0fu)) | (h << 4)) - 32;
        out[j] = __float2half_rn(dl * (float)q);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_iq4_xs_r4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    __shared__ int8_t s_lut[16];
    if ((int)threadIdx.x < 16) s_lut[threadIdx.x] = c_hy4g_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    const int bi = ti_u32_uniform((int)blockIdx.y);
    const int nb = ti_u32_uniform(K >> 8);
    if (n >= N || bi >= nb) return;
    const int rg = n >> 2;
    const int r = n & 3;
    const uint8_t* blk = W + ((size_t)rg * (size_t)nb + (size_t)bi) * 544u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + r * 2));
    const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 8 + r * 2));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const uint8_t sl = __ldg(blk + 16 + r * 4 + (ib >> 1));
    const int ls = (int)(((ib & 1) ? (sl >> 4) : (sl & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
    const float dl = d * (float)ls;
    const uint8_t* qp = blk + 32 + r * 128 + ib * 16 + sub * 4;
    __half* out = dst + (size_t)n * (size_t)K + (size_t)bi * 256u + ib * 32;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t qb = __ldg(qp + j);
        out[sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb & 0x0fu]);
        out[16 + sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb >> 4]);
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q2_k_impl(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ xb,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 8);
    const int nb32 = ti_u32_uniform(K >> 5);
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 84u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int is = ib * 2 + (sub >> 1);
    const int q_off = 16 + half_idx * 32 + sub * 8;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 84u;
        const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 80));
        const float dmin = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 82));
        const uint8_t sb_sc = __ldg(blk + is);
        const float dl = d * (float)(sb_sc & 0x0fu);
        const float ml = dmin * (float)(sb_sc >> 4);
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(blk + q_off));
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(blk + q_off + 4));
        const int w0 = (int)((q0 >> shift) & 0x03030303u);
        const int w1 = (int)((q1 >> shift) & 0x03030303u);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const hy4g_block_q8_1* yb = xb + (size_t)(m0 + m) * (size_t)nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
            acc[m] = fmaf(__ldg(&yb->ds.x), fmaf(dl, (float)dp, -ml * (float)sq), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q2_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(X_q8_1);
    switch (mc) {
        case 1: hy4g_gemv_q2_k_impl<1>(W, xb, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q2_k_impl<2>(W, xb, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q2_k_impl<3>(W, xb, Y, m0, n, N, K); break;
        default: hy4g_gemv_q2_k_impl<4>(W, xb, Y, m0, n, N, K); break;
    }
}

template <int MT>
__device__ __forceinline__ void hy4g_gemv_q3_k_impl(
    const uint8_t* __restrict__ W,
    const hy4g_block_q8_1* __restrict__ xb,
    float* __restrict__ Y,
    int m0,
    int n,
    int N,
    int K
) {
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(K >> 8);
    const int nb32 = ti_u32_uniform(K >> 5);
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 110u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int half_l = sub >> 1;
    const int lo_off = 96 + ((ib & 3) << 1) + half_l;
    const int hi_off = 104 + ((ib & 1) << 1) + half_l;
    const int q_off = 32 + half_idx * 32 + sub * 8;
    const int h_off = sub * 8;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 110u;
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
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const hy4g_block_q8_1* yb = xb + (size_t)(m0 + m) * (size_t)nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)__dp4a(w0, q8.x, __dp4a(w1, q8.y, 0)), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = hy4g_warp_sum_f32(acc[m]);
        if (lane == 0) Y[(size_t)(m0 + m) * (size_t)N + n] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_gemv_q3_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int n = ti_u32_uniform((int)blockIdx.x * 8 + warp);
    const int m0 = ti_u32_uniform((int)blockIdx.y * 4);
    if (n >= N || m0 >= M) return;
    const int mc = min(4, M - m0);
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(X_q8_1);
    switch (mc) {
        case 1: hy4g_gemv_q3_k_impl<1>(W, xb, Y, m0, n, N, K); break;
        case 2: hy4g_gemv_q3_k_impl<2>(W, xb, Y, m0, n, N, K); break;
        case 3: hy4g_gemv_q3_k_impl<3>(W, xb, Y, m0, n, N, K); break;
        default: hy4g_gemv_q3_k_impl<4>(W, xb, Y, m0, n, N, K); break;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q2_k_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk_idx = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 8));
    if (blk_idx >= total) return;
    const uint8_t* blk = W + (size_t)blk_idx * 84u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 80));
    const float dmin = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 82));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int is = ib * 2 + (sub >> 1);
    const uint8_t sb_sc = __ldg(blk + is);
    const float dl = d * (float)(sb_sc & 0x0fu);
    const float ml = dmin * (float)(sb_sc >> 4);
    const uint8_t* qp = blk + 16 + half_idx * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q = (int)((__ldg(qp + j) >> shift) & 3u);
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q3_k_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk_idx = (int)blockIdx.x * 8 + warp;
    const int total = ti_u32_uniform(N * (K >> 8));
    if (blk_idx >= total) return;
    const uint8_t* blk = W + (size_t)blk_idx * 110u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 108));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int half_l = sub >> 1;
    const uint32_t lo = ((uint32_t)__ldg(blk + 96 + ((ib & 3) << 1) + half_l) >> (ib & 4)) & 0x0fu;
    const uint32_t hi = ((uint32_t)__ldg(blk + 104 + ((ib & 1) << 1) + half_l) >> ((ib >> 1) << 1)) & 0x03u;
    const float dl = d * (float)((int)(lo | (hi << 4)) - 32);
    const uint8_t* qp = blk + 32 + half_idx * 32 + sub * 8;
    const uint8_t* hp = blk + sub * 8;
    const uint8_t hm_bit = (uint8_t)(1u << ib);
    __half* out = dst + (size_t)blk_idx * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q2 = (int)((__ldg(qp + j) >> shift) & 3u);
        const int hm = (__ldg(hp + j) & hm_bit) ? 0 : 4;
        out[j] = __float2half_rn(dl * (float)(q2 - hm));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q2_k_r4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    const int bi = ti_u32_uniform((int)blockIdx.y);
    const int nb = ti_u32_uniform(K >> 8);
    if (n >= N || bi >= nb) return;
    const int rg = n >> 2;
    const int r = n & 3;
    const uint8_t* blk = W + ((size_t)rg * (size_t)nb + (size_t)bi) * 336u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + r * 2));
    const float dmin = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + 8 + r * 2));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int is = ib * 2 + (sub >> 1);
    const uint8_t sb_sc = __ldg(blk + 16 + r * 16 + is);
    const float dl = d * (float)(sb_sc & 0x0fu);
    const float ml = dmin * (float)(sb_sc >> 4);
    const uint8_t* qp = blk + 80 + r * 64 + half_idx * 32 + sub * 8;
    __half* out = dst + (size_t)n * (size_t)K + (size_t)bi * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q = (int)((__ldg(qp + j) >> shift) & 3u);
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dequant_q3_k_r4_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N,
    int K
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    const int bi = ti_u32_uniform((int)blockIdx.y);
    const int nb = ti_u32_uniform(K >> 8);
    if (n >= N || bi >= nb) return;
    const int rg = n >> 2;
    const int r = n & 3;
    const uint8_t* blk = W + ((size_t)rg * (size_t)nb + (size_t)bi) * 440u;
    const float d = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk + r * 2));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int shift = (ib & 3) << 1;
    const int half_l = sub >> 1;
    const uint8_t* sc_p = blk + 8 + r * 12;
    const uint32_t lo = ((uint32_t)__ldg(sc_p + ((ib & 3) << 1) + half_l) >> (ib & 4)) & 0x0fu;
    const uint32_t hi = ((uint32_t)__ldg(sc_p + 8 + ((ib & 1) << 1) + half_l) >> ((ib >> 1) << 1)) & 0x03u;
    const float dl = d * (float)((int)(lo | (hi << 4)) - 32);
    const uint8_t* hp = blk + 56 + r * 32 + sub * 8;
    const uint8_t* qp = blk + 184 + r * 64 + half_idx * 32 + sub * 8;
    const uint8_t hm_bit = (uint8_t)(1u << ib);
    __half* out = dst + (size_t)n * (size_t)K + (size_t)bi * 256u + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q2 = (int)((__ldg(qp + j) >> shift) & 3u);
        const int hm = (__ldg(hp + j) & hm_bit) ? 0 : 4;
        out[j] = __float2half_rn(dl * (float)(q2 - hm));
    }
}
