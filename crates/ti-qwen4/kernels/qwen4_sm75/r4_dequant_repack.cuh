extern "C" {

__global__ void __launch_bounds__(256, 4) k_swiglu_interleaved_f32_to_f16(
    const float* __restrict__ gu, __half* __restrict__ dst, int M, int ff
) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ff4 = ff >> 2;
    if (idx4 >= M * ff4) return;
    const int t = idx4 / ff4;
    const int c4 = idx4 - t * ff4;
    const size_t base = (size_t)t * (size_t)(ff * 2);
    const float4 g = __ldg(reinterpret_cast<const float4*>(gu + base) + c4);
    const float4 u = __ldg(reinterpret_cast<const float4*>(gu + base + ff) + c4);
    const __half2 h01 = __floats2half2_rn(siluf_fast(g.x) * u.x, siluf_fast(g.y) * u.y);
    const __half2 h23 = __floats2half2_rn(siluf_fast(g.z) * u.z, siluf_fast(g.w) * u.w);
    reinterpret_cast<uint2*>(dst + (size_t)t * (size_t)ff)[c4] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq3_s(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3s_grid, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 440;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 432 + r * 2)));
        const uint16_t q01 = __ldg(reinterpret_cast<const uint16_t*>(r4 + r * 64 + ib * 8 + l * 2));
        const uint8_t qh = __ldg(r4 + 384 + r * 8 + ib);
        const uint32_t i0 = (uint32_t)(q01 & 0xffu) | ((((uint32_t)qh >> (2 * l)) & 1u) << 8);
        const uint32_t i1 = (uint32_t)(q01 >> 8) | ((((uint32_t)qh >> (2 * l + 1)) & 1u) << 8);
        const uint32_t sg = __ldg(r4 + 256 + r * 32 + ib * 4 + l);
        const uint8_t sc_b = __ldg(r4 + 416 + r * 4 + (ib >> 1));
        const float dl = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
        store_dequant8_f16_s8(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, make_uint2(s_grid[i0], s_grid[i1]), sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq3_xxs(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3xxs_grid, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 408;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 400 + r * 2))) * 0.25f;
        const uint16_t g01 = __ldg(reinterpret_cast<const uint16_t*>(r4 + r * 64 + ib * 8 + l * 2));
        const uint32_t sg = __ldg(r4 + 256 + r * 32 + ib * 4 + l);
        const uint8_t sc_b = __ldg(r4 + 384 + r * 4 + (ib >> 1));
        const float dl = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
        store_dequant8_f16_s8(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, make_uint2(s_grid[g01 & 0xffu], s_grid[g01 >> 8]), sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq2_s(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2s_grid, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 328;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 320 + r * 2))) * 0.125f;
        const uint32_t ql = __ldg(r4 + r * 32 + lane);
        const uint32_t sg = __ldg(r4 + 128 + r * 32 + lane);
        const uint32_t qh = __ldg(r4 + 256 + r * 8 + ib);
        const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
        const uint8_t sc_b = __ldg(r4 + 288 + r * 8 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        store_dequant8_f16_s8(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, s_grid[idx], sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq2_xs(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xs_grid, int N, int K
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
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 296;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 288 + r * 2))) * 0.125f;
        const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(r4 + r * 64 + lane * 2));
        const uint8_t sc_b = __ldg(r4 + 256 + r * 8 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        store_dequant8_f16_s7(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, s_grid[qs & 511u], qs >> 9, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq2_xxs(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xxs_grid, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 264;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 256 + r * 2))) * 0.125f;
        const uint8_t gidx = __ldg(r4 + r * 64 + ib * 8 + l);
        const uint32_t aux1 = __ldg(reinterpret_cast<const uint32_t*>(r4 + r * 64 + ib * 8 + 4));
        const float dl = dw * (float)(2u * (aux1 >> 28) + 1u);
        store_dequant8_f16_s7(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, s_grid[gidx], (aux1 >> (7 * l)) & 127u, dl);
    }
}

__global__ void __launch_bounds__(512, 2) k_dequant_r4_f16_iq1_m(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq1s_grid, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int sc_pos = (ib >> 1) * 2;
    const int half_b = ib & 1;
    for (int r4_idx = blockIdx.x * 4 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 4) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 224;
        const uint16_t* scp = reinterpret_cast<const uint16_t*>(r4 + 192 + r * 8);
        const uint16_t s0 = __ldg(scp + 0);
        const uint16_t s1 = __ldg(scp + 1);
        const uint16_t s2 = __ldg(scp + 2);
        const uint16_t s3 = __ldg(scp + 3);
        const uint16_t d_bits = ((s0 >> 12) & 0x000fu) | (((s1 >> 12) & 0x000fu) << 4)
                              | (((s2 >> 12) & 0x000fu) << 8) | (((s3 >> 12) & 0x000fu) << 12);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint16_t sc_word = (sc_pos == 0) ? s0 : (sc_pos == 2) ? s1 : (sc_pos == 4) ? s2 : s3;
        const float dl = dw * (float)(2u * ((sc_word >> (half_b * 6 + ((l >= 2) ? 3 : 0))) & 7u) + 1u);
        const uint8_t ql = __ldg(r4 + r * 32 + lane);
        const uint8_t qh_b = __ldg(r4 + 128 + r * 16 + (lane >> 1));
        const uint8_t qh = (lane & 1) ? (qh_b >> 4) : (qh_b & 0x0fu);
        const uint2 gv = s_grid[(uint32_t)ql | ((uint32_t)(qh & 7u) << 8)];
        const float delta = (qh & 8u) ? -0.125f : 0.125f;
        __half* out = dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j] = __float2half_rn(dl * ((float)(int8_t)((gv.x >> (8 * j)) & 0xffu) + delta));
            out[4 + j] = __float2half_rn(dl * ((float)(int8_t)((gv.y >> (8 * j)) & 0xffu) + delta));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq4_xs(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 552;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 544 + r * 2)));
        const int ls = (int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + r * 8 + ib));
        const float dl = dw * (float)ls;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(r4 + r * 128 + ib * 16 + sub * 4));
        __half* out = dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + ib * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = (qw >> (8 * j)) & 0xffu;
            out[sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb & 0x0fu]);
            out[16 + sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb >> 4]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq4_nl(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb_pair = K >> 6;
    const int total_r4 = (N >> 2) * nb_pair;
    const int r = warp & 3;
    const int lane_lo = lane & 15;
    const bool is_lo = (lane < 16);
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb_pair;
        const int bp = r4_idx - rg * nb_pair;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 144;
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 128 + r * 2)));
        const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 136 + r * 2)));
        const uint8_t qb0 = __ldg(r4 + r * 16 + lane_lo);
        const uint8_t qb1 = __ldg(r4 + 64 + r * 16 + lane_lo);
        const int8_t kv0 = s_lut[is_lo ? (qb0 & 0x0fu) : (qb0 >> 4)];
        const int8_t kv1 = s_lut[is_lo ? (qb1 & 0x0fu) : (qb1 >> 4)];
        __half* out = dst + ((size_t)n * (size_t)nb_pair + (size_t)bp) * 64;
        out[lane] = __float2half_rn(d0 * (float)kv0);
        out[32 + lane] = __float2half_rn(d1 * (float)kv1);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_q2_0(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 6;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int idx0 = lane * 2;
    const int sh = (idx0 & 3) << 1;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 72;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 64 + r * 2)));
        const uint8_t qb = __ldg(r4 + r * 16 + (idx0 >> 2));
        const int q0 = (int)((qb >> sh) & 3u) - 1;
        const int q1 = (int)((qb >> (sh + 2)) & 3u) - 1;
        __half* out = dst + ((size_t)n * (size_t)nb + (size_t)b) * 64 + idx0;
        out[0] = __float2half_rn(d * (float)q0);
        out[1] = __float2half_rn(d * (float)q1);
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq3_s(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1760;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 440;
        uint8_t* bp = tile_dst + (size_t)b * 1760;
        uint32_t qlo[4], qhi[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = ib * 8 + l;
            const int o1 = ib * 8 + 4 + l;
            const int os = ib * 4 + l;
            qlo[l] = (uint32_t)__ldg(r4 + 0 * 64 + o0) | ((uint32_t)__ldg(r4 + 1 * 64 + o0) << 8)
                   | ((uint32_t)__ldg(r4 + 2 * 64 + o0) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o0) << 24);
            qhi[l] = (uint32_t)__ldg(r4 + 0 * 64 + o1) | ((uint32_t)__ldg(r4 + 1 * 64 + o1) << 8)
                   | ((uint32_t)__ldg(r4 + 2 * 64 + o1) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o1) << 24);
            sg[l]  = (uint32_t)__ldg(r4 + 256 + 0 * 32 + os) | ((uint32_t)__ldg(r4 + 256 + 1 * 32 + os) << 8)
                   | ((uint32_t)__ldg(r4 + 256 + 2 * 32 + os) << 16) | ((uint32_t)__ldg(r4 + 256 + 3 * 32 + os) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);
        const uint32_t qh4 = (uint32_t)__ldg(r4 + 384 + 0 * 8 + ib) | ((uint32_t)__ldg(r4 + 384 + 1 * 8 + ib) << 8)
                           | ((uint32_t)__ldg(r4 + 384 + 2 * 8 + ib) << 16) | ((uint32_t)__ldg(r4 + 384 + 3 * 8 + ib) << 24);
        reinterpret_cast<uint32_t*>(bp + 1536)[lane] = qh4;
        if ((ib & 1) == 0) {
            const int si = ib >> 1;
            const uint32_t sc4 = (uint32_t)__ldg(r4 + 416 + 0 * 4 + si) | ((uint32_t)__ldg(r4 + 416 + 1 * 4 + si) << 8)
                               | ((uint32_t)__ldg(r4 + 416 + 2 * 4 + si) << 16) | ((uint32_t)__ldg(r4 + 416 + 3 * 4 + si) << 24);
            reinterpret_cast<uint32_t*>(bp + 1664)[g * 4 + si] = sc4;
        }
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1728)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 432));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq3_xxs(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1568;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 408;
        uint8_t* bp = tile_dst + (size_t)b * 1568;
        uint32_t qlo[4], qhi[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = ib * 8 + l;
            const int o1 = ib * 8 + 4 + l;
            qlo[l] = (uint32_t)__ldg(r4 + 0 * 64 + o0) | ((uint32_t)__ldg(r4 + 1 * 64 + o0) << 8)
                   | ((uint32_t)__ldg(r4 + 2 * 64 + o0) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o0) << 24);
            qhi[l] = (uint32_t)__ldg(r4 + 0 * 64 + o1) | ((uint32_t)__ldg(r4 + 1 * 64 + o1) << 8)
                   | ((uint32_t)__ldg(r4 + 2 * 64 + o1) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o1) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        uint32_t aux[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const uint8_t* sp = r4 + 256 + rr * 32 + ib * 4;
            const uint8_t sc_b = __ldg(r4 + 384 + rr * 4 + (ib >> 1));
            const uint32_t sc_n = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
            aux[rr] = (uint32_t)(__ldg(sp + 0) & 0x7fu)
                    | ((uint32_t)(__ldg(sp + 1) & 0x7fu) << 7)
                    | ((uint32_t)(__ldg(sp + 2) & 0x7fu) << 14)
                    | ((uint32_t)(__ldg(sp + 3) & 0x7fu) << 21)
                    | (sc_n << 28);
        }
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(aux[0], aux[1], aux[2], aux[3]);
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1536)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 400));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq2_s(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1312;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 328;
        uint8_t* bp = tile_dst + (size_t)b * 1312;
        uint32_t ql[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 4 + l;
            ql[l] = (uint32_t)__ldg(r4 + 0 * 32 + o) | ((uint32_t)__ldg(r4 + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(r4 + 2 * 32 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 32 + o) << 24);
            sg[l] = (uint32_t)__ldg(r4 + 128 + 0 * 32 + o) | ((uint32_t)__ldg(r4 + 128 + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(r4 + 128 + 2 * 32 + o) << 16) | ((uint32_t)__ldg(r4 + 128 + 3 * 32 + o) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);
        reinterpret_cast<uint32_t*>(bp + 1024)[lane] = (uint32_t)__ldg(r4 + 256 + 0 * 8 + ib)
            | ((uint32_t)__ldg(r4 + 256 + 1 * 8 + ib) << 8)
            | ((uint32_t)__ldg(r4 + 256 + 2 * 8 + ib) << 16)
            | ((uint32_t)__ldg(r4 + 256 + 3 * 8 + ib) << 24);
        reinterpret_cast<uint32_t*>(bp + 1152)[lane] = (uint32_t)__ldg(r4 + 288 + 0 * 8 + ib)
            | ((uint32_t)__ldg(r4 + 288 + 1 * 8 + ib) << 8)
            | ((uint32_t)__ldg(r4 + 288 + 2 * 8 + ib) << 16)
            | ((uint32_t)__ldg(r4 + 288 + 3 * 8 + ib) << 24);
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1280)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 320));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq2_xs(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1184;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 296;
        uint8_t* bp = tile_dst + (size_t)b * 1184;
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(r4 + 0 * 64 + ib * 8);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(r4 + 1 * 64 + ib * 8);
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(r4 + 2 * 64 + ib * 8);
        const uint16_t* q3 = reinterpret_cast<const uint16_t*>(r4 + 3 * 64 + ib * 8);
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(
            (uint32_t)__ldg(q0 + 0) | ((uint32_t)__ldg(q1 + 0) << 16),
            (uint32_t)__ldg(q2 + 0) | ((uint32_t)__ldg(q3 + 0) << 16),
            (uint32_t)__ldg(q0 + 1) | ((uint32_t)__ldg(q1 + 1) << 16),
            (uint32_t)__ldg(q2 + 1) | ((uint32_t)__ldg(q3 + 1) << 16));
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(
            (uint32_t)__ldg(q0 + 2) | ((uint32_t)__ldg(q1 + 2) << 16),
            (uint32_t)__ldg(q2 + 2) | ((uint32_t)__ldg(q3 + 2) << 16),
            (uint32_t)__ldg(q0 + 3) | ((uint32_t)__ldg(q1 + 3) << 16),
            (uint32_t)__ldg(q2 + 3) | ((uint32_t)__ldg(q3 + 3) << 16));
        reinterpret_cast<uint32_t*>(bp + 1024)[lane] = (uint32_t)__ldg(r4 + 256 + 0 * 8 + ib)
            | ((uint32_t)__ldg(r4 + 256 + 1 * 8 + ib) << 8)
            | ((uint32_t)__ldg(r4 + 256 + 2 * 8 + ib) << 16)
            | ((uint32_t)__ldg(r4 + 256 + 3 * 8 + ib) << 24);
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1152)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 288));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq2_xxs(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1056;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 264;
        uint8_t* bp = tile_dst + (size_t)b * 1056;
        uint32_t a0[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 8 + l;
            a0[l] = (uint32_t)__ldg(r4 + 0 * 64 + o) | ((uint32_t)__ldg(r4 + 1 * 64 + o) << 8)
                  | ((uint32_t)__ldg(r4 + 2 * 64 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(a0[0], a0[1], a0[2], a0[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(
            __ldg(reinterpret_cast<const uint32_t*>(r4 + 0 * 64 + ib * 8 + 4)),
            __ldg(reinterpret_cast<const uint32_t*>(r4 + 1 * 64 + ib * 8 + 4)),
            __ldg(reinterpret_cast<const uint32_t*>(r4 + 2 * 64 + ib * 8 + 4)),
            __ldg(reinterpret_cast<const uint32_t*>(r4 + 3 * 64 + ib * 8 + 4)));
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1024)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 256));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq1_m(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 896;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 224;
        uint8_t* bp = tile_dst + (size_t)b * 896;
        uint32_t qs[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 4 + l;
            qs[l] = (uint32_t)__ldg(r4 + 0 * 32 + o) | ((uint32_t)__ldg(r4 + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(r4 + 2 * 32 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 32 + o) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qs[0], qs[1], qs[2], qs[3]);
        const int ho = ib * 2;
        const uint8_t h0_0 = __ldg(r4 + 128 + 0 * 16 + ho);
        const uint8_t h0_1 = __ldg(r4 + 128 + 1 * 16 + ho);
        const uint8_t h0_2 = __ldg(r4 + 128 + 2 * 16 + ho);
        const uint8_t h0_3 = __ldg(r4 + 128 + 3 * 16 + ho);
        const uint8_t h1_0 = __ldg(r4 + 128 + 0 * 16 + ho + 1);
        const uint8_t h1_1 = __ldg(r4 + 128 + 1 * 16 + ho + 1);
        const uint8_t h1_2 = __ldg(r4 + 128 + 2 * 16 + ho + 1);
        const uint8_t h1_3 = __ldg(r4 + 128 + 3 * 16 + ho + 1);
        const uint32_t h0 = ((uint32_t)(h0_0 & 0xfu) << 0) | ((uint32_t)(h0_1 & 0xfu) << 4)
                          | ((uint32_t)(h0_2 & 0xfu) << 8) | ((uint32_t)(h0_3 & 0xfu) << 12)
                          | ((uint32_t)(h0_0 >> 4) << 16) | ((uint32_t)(h0_1 >> 4) << 20)
                          | ((uint32_t)(h0_2 >> 4) << 24) | ((uint32_t)(h0_3 >> 4) << 28);
        const uint32_t h1 = ((uint32_t)(h1_0 & 0xfu) << 0) | ((uint32_t)(h1_1 & 0xfu) << 4)
                          | ((uint32_t)(h1_2 & 0xfu) << 8) | ((uint32_t)(h1_3 & 0xfu) << 12)
                          | ((uint32_t)(h1_0 >> 4) << 16) | ((uint32_t)(h1_1 >> 4) << 20)
                          | ((uint32_t)(h1_2 >> 4) << 24) | ((uint32_t)(h1_3 >> 4) << 28);
        reinterpret_cast<uint2*>(bp + 512)[lane] = make_uint2(h0, h1);
        if (ib == 0) {
            const uint2* src_sc = reinterpret_cast<const uint2*>(r4 + 192);
            uint2* dst_sc = reinterpret_cast<uint2*>(bp + 768) + g * 4;
            dst_sc[0] = __ldg(src_sc + 0);
            dst_sc[1] = __ldg(src_sc + 1);
            dst_sc[2] = __ldg(src_sc + 2);
            dst_sc[3] = __ldg(src_sc + 3);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq4_xs(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 2176;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 552;
        uint8_t* bp = tile_dst + (size_t)b * 2176;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = ib * 16 + c * 4 + l;
                qw[l] = (uint32_t)__ldg(r4 + 0 * 128 + o) | ((uint32_t)__ldg(r4 + 1 * 128 + o) << 8)
                      | ((uint32_t)__ldg(r4 + 2 * 128 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 128 + o) << 24);
            }
            reinterpret_cast<uint4*>(bp + c * 512)[lane] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        if ((ib & 1) == 0) {
            const int si = ib >> 1;
            const int ib0 = si * 2;
            uint32_t sl4 = 0u;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const uint32_t ls0 = (uint32_t)((int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + rr * 8 + ib0)) + 32);
                const uint32_t ls1 = (uint32_t)((int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + rr * 8 + ib0 + 1)) + 32);
                const uint32_t sl_b = (ls0 & 0x0fu) | ((ls1 & 0x0fu) << 4);
                sl4 |= (sl_b << (rr * 8));
            }
            reinterpret_cast<uint32_t*>(bp + 2048)[g * 4 + si] = sl4;
        }
        if (ib == 0) {
            uint32_t sh[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                uint32_t s = 0u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t ls = (uint32_t)((int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + rr * 8 + k)) + 32);
                    s |= ((ls >> 4) & 3u) << (2 * k);
                }
                sh[rr] = s;
            }
            reinterpret_cast<uint2*>(bp + 2112)[g] = make_uint2(sh[0] | (sh[1] << 16), sh[2] | (sh[3] << 16));
            reinterpret_cast<uint2*>(bp + 2144)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 544));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq4_nl(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb_pair = K >> 6;
    const int nb32 = K >> 5;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb32 * 288;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b0 = warp * 8; b0 < nb_pair; b0 += 64) {
        const int bp_idx = b0 + ib;
        if (bp_idx >= nb_pair) continue;
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb_pair + (size_t)bp_idx) * 144;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint8_t* bp = tile_dst + (size_t)(bp_idx * 2 + half) * 288;
            const uint8_t* qp = r4 + half * 64;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t qw[4];
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int o = c * 4 + l;
                    qw[l] = (uint32_t)__ldg(qp + 0 * 16 + o) | ((uint32_t)__ldg(qp + 1 * 16 + o) << 8)
                          | ((uint32_t)__ldg(qp + 2 * 16 + o) << 16) | ((uint32_t)__ldg(qp + 3 * 16 + o) << 24);
                }
                reinterpret_cast<uint4*>(bp)[g * 4 + c] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
            }
            reinterpret_cast<uint2*>(bp + 256)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 128 + half * 8));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_q2_0(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 6;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 288;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b0 = warp * 8; b0 < nb; b0 += 64) {
        const int b = b0 + ib;
        if (b >= nb) continue;
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 72;
        uint8_t* bp = tile_dst + (size_t)b * 288;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = c * 4 + l;
                qw[l] = (uint32_t)__ldg(r4 + 0 * 16 + o) | ((uint32_t)__ldg(r4 + 1 * 16 + o) << 8)
                      | ((uint32_t)__ldg(r4 + 2 * 16 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 16 + o) << 24);
            }
            reinterpret_cast<uint4*>(bp)[g * 4 + c] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        reinterpret_cast<uint2*>(bp + 256)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 64));
    }
}

__global__ void __launch_bounds__(256, 4) k_dot_vec_f32(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= M) return;
    const float* xr = X + (size_t)t * (size_t)K;
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 wv = __ldg(w4 + i);
        const float4 xv = __ldg(x4 + i);
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    for (int i = (k4 << 2) + lane; i < K; i += 32) {
        acc = fmaf(__ldg(W + i), __ldg(xr + i), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[t] = acc;
}

__global__ void __launch_bounds__(256, 4) k_dot_vec_bf16(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= M) return;
    const float* xr = X + (size_t)t * (size_t)K;
    const int k4 = K >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const uint2 wv = __ldg(w2 + i);
        const float4 xv = __ldg(x4 + i);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xffffu)), xv.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)), xv.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xffffu)), xv.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)), xv.w, acc);
    }
    for (int i = (k4 << 2) + lane; i < K; i += 32) {
        acc = fmaf(bf16_to_f32(__ldg(W + i)), __ldg(xr + i), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[t] = acc;
}

__global__ void __launch_bounds__(256, 4) k_dot_vec_f16(
    const __half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= M) return;
    const float* xr = X + (size_t)t * (size_t)K;
    const int k4 = K >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const uint2 wv = __ldg(w2 + i);
        const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        const float4 xv = __ldg(x4 + i);
        acc = fmaf(w01.x, xv.x, acc);
        acc = fmaf(w01.y, xv.y, acc);
        acc = fmaf(w23.x, xv.z, acc);
        acc = fmaf(w23.y, xv.w, acc);
    }
    for (int i = (k4 << 2) + lane; i < K; i += 32) {
        acc = fmaf(__half2float(__ldg(W + i)), __ldg(xr + i), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[t] = acc;
}

__global__ void __launch_bounds__(256, 4) k_gather_rows_f32(
    const float* __restrict__ src,
    const int* __restrict__ tok_ids,
    float* __restrict__ dst,
    int n_rows, int D
) {
    const int d4 = D >> 2;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= n_rows * d4) return;
    const int row = idx4 / d4;
    const int col4 = idx4 - row * d4;
    const int t = __ldg(tok_ids + row);
    reinterpret_cast<float4*>(dst + (size_t)row * D)[col4] =
        __ldg(reinterpret_cast<const float4*>(src + (size_t)t * D) + col4);
}

}
