extern "C" {

__global__ void k_quantize_q8_1(
    const float* __restrict__ x,
    uint8_t* __restrict__ q8_1_out,
    int rows, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb = K >> 5;
    if (blk_idx >= rows * nb) return;

    const float v = x[(size_t)blk_idx * 32 + lane];
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    const float sum_q = warp_reduce_sum((float)q);

    block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(q8_1_out) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) out->ds = make_float2(d, d * sum_q);
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + idx);
        __align__(8) __half2 h[2];
        h[0] = __floats2half2_rn(v.x, v.y);
        h[1] = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + idx) = *reinterpret_cast<const uint2*>(h);
    } else {
        for (int i = idx; i < n; ++i) dst[i] = __float2half_rn(src[i]);
    }
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ void k_scale_inplace(float* __restrict__ dst, float scale, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] *= scale;
}

__global__ void k_split_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst_a,
    float* __restrict__ dst_b,
    int M, int cols_a, int cols_b
) {
    const int total = cols_a + cols_b;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * total) return;
    const int t = idx / total;
    const int c = idx - t * total;
    if (c < cols_a) {
        dst_a[(size_t)t * cols_a + c] = src[idx];
    } else {
        dst_b[(size_t)t * cols_b + (c - cols_a)] = src[idx];
    }
}

__global__ void k_gather_rows_f32_to_f16(
    const float* __restrict__ src_f32,
    const int* __restrict__ tok_ids,
    __half* __restrict__ dst_f16,
    int m_e, int D
) {
    const int d4 = D >> 2;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= m_e * d4) return;
    const int row = idx4 / d4;
    const int col4 = idx4 - row * d4;
    const int t = tok_ids[row];
    const float4 v = *reinterpret_cast<const float4*>(src_f32 + (size_t)t * D + (size_t)col4 * 4);
    __align__(8) __half2 h[2];
    h[0] = __floats2half2_rn(v.x, v.y);
    h[1] = __floats2half2_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(dst_f16 + (size_t)row * D + (size_t)col4 * 4) =
        *reinterpret_cast<const uint2*>(h);
}

__global__ void k_scatter_add_rows_f32(
    const float* __restrict__ src_dn,
    const int* __restrict__ tok_ids,
    const float* __restrict__ wts,
    float* __restrict__ dst_accum,
    int m_e, int D
) {
    const int d4 = D >> 2;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= m_e * d4) return;
    const int row = idx4 / d4;
    const int col4 = idx4 - row * d4;
    const int t = tok_ids[row];
    const float w = (wts != nullptr) ? wts[row] : 1.0f;
    const float4 s = *reinterpret_cast<const float4*>(src_dn + (size_t)row * D + (size_t)col4 * 4);
    float4* dst_p = reinterpret_cast<float4*>(dst_accum + (size_t)t * D + (size_t)col4 * 4);
    float4 d = *dst_p;
    d.x = fmaf(s.x, w, d.x);
    d.y = fmaf(s.y, w, d.y);
    d.z = fmaf(s.z, w, d.z);
    d.w = fmaf(s.w, w, d.w);
    *dst_p = d;
}

__global__ void k_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = gate[idx];
        out[idx] = siluf_fast(g) * up[idx];
    }
}

__global__ void k_swiglu_f32_to_f16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__ out_f16,
    int n
) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = idx4 * 4;
    if (base + 3 < n) {
        const float4 g = *reinterpret_cast<const float4*>(gate + base);
        const float4 u = *reinterpret_cast<const float4*>(up + base);
        const __half2 h0 = __floats2half2_rn(siluf_fast(g.x) * u.x, siluf_fast(g.y) * u.y);
        const __half2 h1 = __floats2half2_rn(siluf_fast(g.z) * u.z, siluf_fast(g.w) * u.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&h0);
        packed.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(out_f16 + base) = packed;
    } else {
        for (int i = base; i < n && i < base + 4; ++i) {
            out_f16[i] = __float2half_rn(siluf_fast(gate[i]) * up[i]);
        }
    }
}

__global__ void k_swiglu_q8_1(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint8_t* __restrict__ out_q8,
    int rows, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb = K >> 5;
    if (blk_idx >= rows * nb) return;

    const size_t idx = (size_t)blk_idx * 32 + lane;
    const float v = siluf_fast(gate[idx]) * up[idx];
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    const float sum_q = warp_reduce_sum((float)q);
    block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(out_q8) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) out->ds = make_float2(d, d * sum_q);
}

__global__ void k_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows, int dim, float eps
) {
    __shared__ float s_sum[8];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    float* yr = y + (size_t)row * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
    }
}

__global__ void k_embed_repeat_hc4_f32(
    const float* __restrict__ src_emb,
    float* __restrict__ res_hc,
    int M, int D, int hc
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * hc * D;
    if (idx >= total) return;
    const int j = idx % D;
    const int t = idx / (hc * D);
    res_hc[idx] = src_emb[(size_t)t * D + j];
}

__global__ void k_hc_grouped_rmsnorm_q8_1(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_f32,
    uint8_t* __restrict__ xn_q8,
    int M, int D, int hc, float eps
) {
    __shared__ float s_sum[8];
    const int tc = blockIdx.x;
    if (tc >= M * hc) return;
    const int t = tc / hc;
    const int c = tc - t * hc;
    const float* xr = res_hc + (size_t)tc * D;
    const float* wr = w_norm + (size_t)c * D;
    float* yr = xn_f32 + (size_t)tc * D;

    float ss = 0.0f;
    if ((D & 3) == 0) {
        const int d4 = D >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        for (int i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 v = __ldg(xr4 + i);
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = xr[i];
            ss += v * v;
        }
    }
    ss = warp_reduce_sum(ss);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    const int nb32 = D >> 5;
    if (xn_q8 == nullptr) {
        if ((D & 3) == 0) {
            const int d4 = D >> 2;
            const float4* xr4 = reinterpret_cast<const float4*>(xr);
            const float4* wr4 = reinterpret_cast<const float4*>(wr);
            float4* yr4 = reinterpret_cast<float4*>(yr);
            for (int i = threadIdx.x; i < d4; i += blockDim.x) {
                const float4 xv = __ldg(xr4 + i);
                const float4 wv = __ldg(wr4 + i);
                yr4[i] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
            }
        } else {
            for (int i = threadIdx.x; i < D; i += blockDim.x) {
                yr[i] = xr[i] * inv * wr[i];
            }
        }
        return;
    }
    block_q8_1_qw* qr = reinterpret_cast<block_q8_1_qw*>(xn_q8) + (size_t)tc * nb32;
    const int n_warps = blockDim.x >> 5;
    for (int blk = warp; blk < nb32; blk += n_warps) {
        const int i = blk * 32 + lane;
        const float v = xr[i] * inv * wr[i];
        yr[i] = v;
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = qr + blk;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__device__ __forceinline__ float qwen4_inv_hc_uniform(int hc) {
    if (hc == 4) return 0.25f;
    if (hc == 1) return 1.0f;
    if (hc == 2) return 0.5f;
    if (hc == 8) return 0.125f;
    const float fh = __int2float_rn(hc);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fh));
    return fmaf(r, fmaf(-fh, r, 1.0f), r);
}

__global__ void k_hc_silu_scale_split(
    const float* __restrict__ raw,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int M, int hc_lr, int hc, int fused_stride
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M) return;
    const float inv_hc = qwen4_inv_hc_uniform(hc);
    if (i < hc_lr) {
        const float v = raw[(size_t)t * fused_stride + i] * inv_hc;
        lo_out[(size_t)t * hc_lr + i] = siluf_fast(v);
    } else if (inject_out != nullptr && i < hc_lr + hc) {
        const int c = i - hc_lr;
        inject_out[(size_t)t * hc + c] = raw[(size_t)t * fused_stride + i] * inv_hc;
    }
}

__global__ void k_hc_mix_q8_1(
    const float* __restrict__ xn_f32,
    const float* __restrict__ gate_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int M, int D, int hc
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb32 = D >> 5;
    if (blk_idx >= M * nb32) return;
    const int t = blk_idx / nb32;
    const int blk = blk_idx - t * nb32;
    const int j = blk * 32 + lane;
    const float inv_hc = qwen4_inv_hc_uniform(hc);
    float acc = 0.0f;
    const size_t base = (size_t)t * (size_t)hc * D + j;
    for (int c = 0; c < hc; ++c) {
        const size_t off = base + (size_t)c * D;
        acc += xn_f32[off] * sigmoidf_fast(gate_f32[off]);
    }
    const float v = acc * inv_hc;
    if (mixed_f32 != nullptr) mixed_f32[(size_t)t * D + j] = v;
    if (mixed_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mixed_q8) + blk_idx;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void __launch_bounds__(256, 4) k_hc_combine_inplace(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int M, int D, int hc
) {
    const int tc = blockIdx.x;
    if (tc >= M * hc) return;
    const int t = tc / hc;
    const float w = (inject != nullptr) ? (2.0f * sigmoidf_fast(__ldg(inject + tc))) : 1.0f;
    float* rr = res_hc + (size_t)tc * D;
    const float* br = block_out + (size_t)t * D;
    if ((D & 3) == 0) {
        const int d4 = D >> 2;
        float4* rr4 = reinterpret_cast<float4*>(rr);
        const float4* br4 = reinterpret_cast<const float4*>(br);
        for (int j4 = threadIdx.x; j4 < d4; j4 += blockDim.x) {
            float4 rv = rr4[j4];
            const float4 bv = __ldg(br4 + j4);
            rv.x = fmaf(w, bv.x, rv.x);
            rv.y = fmaf(w, bv.y, rv.y);
            rv.z = fmaf(w, bv.z, rv.z);
            rv.w = fmaf(w, bv.w, rv.w);
            rr4[j4] = rv;
        }
    } else {
        for (int j = threadIdx.x; j < D; j += blockDim.x) {
            rr[j] = fmaf(w, __ldg(br + j), rr[j]);
        }
    }
}

__global__ void k_hc_combine_grouped_rmsnorm_q8_1(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_f32,
    uint8_t* __restrict__ xn_q8,
    int M, int D, int hc, float eps
) {
    __shared__ float s_sum[8];
    const int tc = blockIdx.x;
    if (tc >= M * hc) return;
    const int t = tc / hc;
    const int c = tc - t * hc;
    const float w_inj = (inject != nullptr) ? (2.0f * sigmoidf_fast(inject[tc])) : 1.0f;
    float* rr = res_hc + (size_t)tc * D;
    const float* br = block_out + (size_t)t * D;
    const float* wr = w_norm + (size_t)c * D;
    float* yr = xn_f32 + (size_t)tc * D;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = rr[i] + w_inj * br[i];
        rr[i] = v;
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    const int nb32 = D >> 5;
    if (xn_q8 == nullptr) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            yr[i] = rr[i] * inv * wr[i];
        }
        return;
    }
    block_q8_1_qw* qr = reinterpret_cast<block_q8_1_qw*>(xn_q8) + (size_t)tc * nb32;
    const int n_warps = blockDim.x >> 5;
    for (int blk = warp; blk < nb32; blk += n_warps) {
        const int i = blk * 32 + lane;
        const float v = rr[i] * inv * wr[i];
        yr[i] = v;
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = qr + blk;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_ple_norm_dot_gate(
    const float* __restrict__ ple_key_raw,
    const float* __restrict__ res_hc,
    const float* __restrict__ ple_val,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    const float* __restrict__ w_norm_conv,
    float* __restrict__ gated_out,
    float* __restrict__ normed_out,
    int M, int D, int hc, float eps
) {
    __shared__ float s_buf[3][8];
    __shared__ float s_bcast[3];
    const int tc = blockIdx.x;
    if (tc >= M * hc) return;
    const int t = tc / hc;
    const int c = tc - t * hc;
    const float* kr = ple_key_raw + (size_t)tc * D;
    const float* qr = res_hc + (size_t)tc * D;
    const float* vr = ple_val + (size_t)t * D;
    const float* wk = w_norm_key + (size_t)c * D;
    const float* wq = w_norm_query + (size_t)c * D;
    const float* wc = w_norm_conv + (size_t)c * D;
    float* go = gated_out + (size_t)tc * D;
    float* no = normed_out + (size_t)tc * D;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    float sk = 0.0f, sq = 0.0f, sv = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float kv = kr[i];
        const float qv = qr[i];
        const float vv = vr[i];
        sk += kv * kv;
        sq += qv * qv;
        sv += vv * vv;
    }
    sk = warp_reduce_sum(sk);
    sq = warp_reduce_sum(sq);
    sv = warp_reduce_sum(sv);
    if (lane == 0) {
        s_buf[0][warp] = sk;
        s_buf[1][warp] = sq;
        s_buf[2][warp] = sv;
    }
    __syncthreads();
    if (warp == 0) {
        float tk = (lane < n_warps) ? s_buf[0][lane] : 0.0f;
        float tq = (lane < n_warps) ? s_buf[1][lane] : 0.0f;
        float tv = (lane < n_warps) ? s_buf[2][lane] : 0.0f;
        tk = warp_reduce_sum(tk);
        tq = warp_reduce_sum(tq);
        tv = warp_reduce_sum(tv);
        if (lane == 0) {
            s_bcast[0] = rsqrtf(tk / (float)D + eps);
            s_bcast[1] = rsqrtf(tq / (float)D + eps);
            s_bcast[2] = tv;
        }
    }
    __syncthreads();
    const float inv_k = s_bcast[0];
    const float inv_q = s_bcast[1];
    const float val_ss = s_bcast[2];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float kn = kr[i] * inv_k * wk[i];
        const float qn = qr[i] * inv_q * wq[i];
        dot += kn * qn;
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) s_buf[0][warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float td = (lane < n_warps) ? s_buf[0][lane] : 0.0f;
        td = warp_reduce_sum(td);
        if (lane == 0) {
            const float s_val = td * rsqrtf((float)D);
            const float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
            const float g = sigmoidf_fast(sgn * sqrtf(fmaxf(fabsf(s_val), 1e-6f)));
            s_buf[0][0] = g;
            s_buf[1][0] = rsqrtf((val_ss * g * g) / (float)D + eps);
        }
    }
    __syncthreads();
    const float gate = s_buf[0][0];
    const float inv_g = s_buf[1][0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float gv = vr[i] * gate;
        go[i] = gv;
        no[i] = gv * inv_g * wc[i];
    }
}

__global__ void k_ple_dilated_conv_add(
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    const float* __restrict__ conv_w,
    float* __restrict__ hist_state,
    float* __restrict__ res_hc,
    int M, int ch_total
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= ch_total) return;
    const float w0 = conv_w[(size_t)ch * 4 + 0];
    const float w1 = conv_w[(size_t)ch * 4 + 1];
    const float w2 = conv_w[(size_t)ch * 4 + 2];
    const float w3 = conv_w[(size_t)ch * 4 + 3];

    float h[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        h[k] = hist_state[(size_t)k * ch_total + ch];
    }

    for (int t = 0; t < M; ++t) {
        const size_t off = (size_t)t * ch_total + ch;
        const float cur = normed[off];
        const float conv = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        res_hc[off] += gated[off] + siluf_fast(conv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = h[k + 1];
        h[8] = cur;
    }

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        hist_state[(size_t)k * ch_total + ch] = h[k];
    }
}

__global__ void k_gdn_conv1d_silu(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_out,
    int M, int conv_ch
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_ch) return;
    const float w0 = conv_w[(size_t)ch * 4 + 0];
    const float w1 = conv_w[(size_t)ch * 4 + 1];
    const float w2 = conv_w[(size_t)ch * 4 + 2];
    const float w3 = conv_w[(size_t)ch * 4 + 3];
    float s0 = conv_state[(size_t)0 * conv_ch + ch];
    float s1 = conv_state[(size_t)1 * conv_ch + ch];
    float s2 = conv_state[(size_t)2 * conv_ch + ch];

    for (int t = 0; t < M; ++t) {
        const size_t off = (size_t)t * conv_ch + ch;
        const float x = qkv_in[off];
        const float c = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[off] = siluf_fast(c);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    conv_state[(size_t)0 * conv_ch + ch] = s0;
    conv_state[(size_t)1 * conv_ch + ch] = s1;
    conv_state[(size_t)2 * conv_ch + ch] = s2;
}

__global__ void k_gdn_l2norm_qk_and_gates(
    float* __restrict__ qkv_silu,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    int M, int H_k, int H_v, int conv_ch, float eps
) {
    const int tid = threadIdx.x;
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;

    if (item < 2 * H_k) {
        const int is_k = item >= H_k ? 1 : 0;
        const int hk = is_k ? (item - H_k) : item;
        float* vec = qkv_silu + (size_t)t * conv_ch + (size_t)(is_k * H_k + hk) * 128;
        const float v = vec[tid];
        float ss = warp_reduce_sum(v * v);
        __shared__ float s_w[4];
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot + eps);
        }
        __syncthreads();
        vec[tid] = v * s_w[0];
    } else if (item == 2 * H_k && tid < H_v) {
        const int hv = tid;
        const size_t off = (size_t)t * H_v + hv;
        beta_out[off] = sigmoidf_fast(beta_raw[off]);
        const float a = alpha_raw[off] + dt_bias[hv];
        g_out[off] = softplusf_exact(a) * ssm_a[hv];
    }
}

__global__ void __launch_bounds__(256, 3) k_gdn_state_update_step(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    float* __restrict__ S_state,
    float* __restrict__ o_out,
    int tok_idx, int H_k, int H_v, int conv_ch, int repeat_mode
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[8][32];
    __shared__ float s_delta[32];

    const int hv = blockIdx.x >> 2;
    const int tile_v = blockIdx.x & 3;
    if (hv >= H_v) return;

    const int grp = H_v / H_k;
    const int hk = (repeat_mode == 0) ? (hv % H_k) : (hv / grp);
    const float* q_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)hk * 128;
    const float* k_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)(H_k + hk) * 128;
    const float* v_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)(2 * H_k + hv) * 128;

    if (threadIdx.x < 128) {
        s_q[threadIdx.x] = q_ptr[threadIdx.x];
        s_k[threadIdx.x] = k_ptr[threadIdx.x];
    }
    __syncthreads();

    const int j_loc = threadIdx.x & 31;
    const int r_grp = threadIdx.x >> 5;
    const int j = tile_v * 32 + j_loc;
    const float decay = expf(g_arr[(size_t)tok_idx * H_v + hv]);
    const float beta = beta_arr[(size_t)tok_idx * H_v + hv];

    float* S_h = S_state + (size_t)hv * 16384;
    float s_reg[16];
    float sk_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        const float sv = S_h[(size_t)i * 128 + j] * decay;
        s_reg[r] = sv;
        sk_part = fmaf(sv, s_k[i], sk_part);
    }
    s_red[r_grp][j_loc] = sk_part;
    __syncthreads();

    if (r_grp == 0) {
        float sk = 0.0f;
        #pragma unroll
        for (int rg = 0; rg < 8; ++rg) sk += s_red[rg][j_loc];
        s_delta[j_loc] = (v_ptr[j] - sk) * beta;
    }
    __syncthreads();

    const float delta = s_delta[j_loc];
    float o_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        const float sv = fmaf(s_k[i], delta, s_reg[r]);
        S_h[(size_t)i * 128 + j] = sv;
        o_part = fmaf(sv, s_q[i], o_part);
    }
    s_red[r_grp][j_loc] = o_part;
    __syncthreads();

    if (r_grp == 0) {
        float ov = 0.0f;
        #pragma unroll
        for (int rg = 0; rg < 8; ++rg) ov += s_red[rg][j_loc];
        o_out[(size_t)tok_idx * (size_t)H_v * 128 + (size_t)hv * 128 + j] = ov * 0.08838834764831845f;
    }
}

__global__ void k_gdn_wy_prep_chunk(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    float* __restrict__ g_cs_out,
    __half* __restrict__ k_beta_f16,
    __half* __restrict__ k_f16,
    __half* __restrict__ q_f16,
    __half* __restrict__ v_beta_f16,
    int M, int chunk_start, int chunk_len, int H_k, int H_v, int conv_ch, int repeat_mode
) {
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    if (hv >= H_v) return;
    const int grp = H_v / H_k;
    const int hk = (repeat_mode == 0) ? (hv % H_k) : (hv / grp);

    __shared__ float s_g[64];
    if (tid < 64) {
        const int t = chunk_start + tid;
        s_g[tid] = (tid < chunk_len && t < M) ? g_arr[(size_t)t * H_v + hv] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
            g_cs_out[(size_t)hv * 64 + i] = acc;
        }
    }
    __syncthreads();

    const size_t base = (size_t)hv * 64 * 128;
    for (int i = 0; i < 64; ++i) {
        const int t = chunk_start + i;
        const size_t dst = base + (size_t)i * 128 + tid;
        if (i < chunk_len && t < M) {
            const float b = beta_arr[(size_t)t * H_v + hv];
            const float kv = qkv_silu[(size_t)t * conv_ch + (size_t)(H_k + hk) * 128 + tid];
            const float qv = qkv_silu[(size_t)t * conv_ch + (size_t)hk * 128 + tid];
            const float vv = qkv_silu[(size_t)t * conv_ch + (size_t)(2 * H_k + hv) * 128 + tid];
            k_beta_f16[dst] = __float2half_rn(kv * b);
            k_f16[dst] = __float2half_rn(kv);
            q_f16[dst] = __float2half_rn(qv * 0.08838834764831845f);
            v_beta_f16[dst] = __float2half_rn(vv * b);
        } else {
            const __half z = __float2half_rn(0.0f);
            k_beta_f16[dst] = z;
            k_f16[dst] = z;
            q_f16[dst] = z;
            v_beta_f16[dst] = z;
        }
    }
}

__global__ void __launch_bounds__(64, 4) k_gdn_wy_tri_inv_64(
    const float* __restrict__ kk_raw,
    const float* __restrict__ g_cs,
    __half* __restrict__ T_f16,
    int H_v
) {
    __shared__ float s_T[64][65];
    const int hv = blockIdx.x;
    const int col = threadIdx.x;
    if (hv >= H_v) return;
    const float* kk = kk_raw + (size_t)hv * 4096;
    const float* gc = g_cs + (size_t)hv * 64;

    const float g_col = gc[col];
    for (int i = 0; i < 64; ++i) {
        if (i == col) {
            s_T[i][col] = 1.0f;
        } else if (i > col) {
            s_T[i][col] = kk[i * 64 + col] * expf(gc[i] - g_col);
        } else {
            s_T[i][col] = 0.0f;
        }
    }
    __syncthreads();

    for (int i = 1; i < 64; ++i) {
        float val = 0.0f;
        if (col < i) {
            val = -s_T[i][col];
            for (int m = col + 1; m < i; ++m) {
                val = fmaf(-s_T[i][m], s_T[m][col], val);
            }
        }
        __syncthreads();
        if (col < i) s_T[i][col] = val;
        __syncthreads();
    }

    __half* out = T_f16 + (size_t)hv * 4096;
    for (int i = 0; i < 64; ++i) {
        out[i * 64 + col] = __float2half_rn(s_T[i][col]);
    }
}

__global__ void k_gdn_wy_scale_for_state(
    const __half* __restrict__ k_beta_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ q_f16,
    const float* __restrict__ g_cs,
    __half* __restrict__ kb_exp_f16,
    __half* __restrict__ k_tail_exp_f16,
    __half* __restrict__ q_exp_f16,
    int H_v
) {
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    if (hv >= H_v) return;
    const float* gc = g_cs + (size_t)hv * 64;
    const float g_last = gc[63];
    const size_t base = (size_t)hv * 64 * 128;
    for (int i = 0; i < 64; ++i) {
        const float eg = expf(gc[i]);
        const float et = expf(g_last - gc[i]);
        const size_t off = base + (size_t)i * 128 + tid;
        kb_exp_f16[off] = __float2half_rn(__half2float(k_beta_f16[off]) * eg);
        k_tail_exp_f16[off] = __float2half_rn(__half2float(k_f16[off]) * et);
        q_exp_f16[off] = __float2half_rn(__half2float(q_f16[off]) * eg);
    }
}

__global__ void k_gdn_wy_mask_qk_decay(
    const float* __restrict__ qk_raw,
    const float* __restrict__ g_cs,
    __half* __restrict__ qk_masked_f16,
    int H_v
) {
    const int hv = blockIdx.x;
    const int idx = threadIdx.x;
    if (hv >= H_v) return;
    const float* gc = g_cs + (size_t)hv * 64;
    const float* src = qk_raw + (size_t)hv * 4096;
    __half* dst = qk_masked_f16 + (size_t)hv * 4096;
    for (int k = idx; k < 4096; k += blockDim.x) {
        const int i = k >> 6;
        const int j = k & 63;
        const float v = (i >= j) ? (src[k] * expf(gc[i] - gc[j])) : 0.0f;
        dst[k] = __float2half_rn(v);
    }
}

__global__ void k_gdn_wy_sub_to_f16(
    const float* __restrict__ u_f32,
    const float* __restrict__ ws_f32,
    __half* __restrict__ v_new_f16,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) v_new_f16[idx] = __float2half_rn(u_f32[idx] - ws_f32[idx]);
}

__global__ void k_gdn_wy_finish_chunk(
    const float* __restrict__ o_inter,
    const float* __restrict__ o_intra,
    float* __restrict__ o_out,
    const float* __restrict__ dS,
    const float* __restrict__ g_cs,
    float* __restrict__ S_state,
    int M, int chunk_start, int chunk_len, int H_v
) {
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    if (hv >= H_v) return;
    const float decay = expf(g_cs[(size_t)hv * 64 + 63]);
    float* S_h = S_state + (size_t)hv * 16384;
    const float* dS_h = dS + (size_t)hv * 16384;
    for (int k = tid; k < 16384; k += blockDim.x) {
        S_h[k] = fmaf(S_h[k], decay, dS_h[k]);
    }
    const float* oi_h = o_inter + (size_t)hv * 64 * 128;
    const float* oa_h = o_intra + (size_t)hv * 64 * 128;
    for (int k = tid; k < chunk_len * 128; k += blockDim.x) {
        const int i = k >> 7;
        const int j = k & 127;
        const int t = chunk_start + i;
        if (t < M) {
            o_out[(size_t)t * (size_t)H_v * 128 + (size_t)hv * 128 + j] = oi_h[k] + oa_h[k];
        }
    }
}

__global__ void k_gdn_gated_rmsnorm_q8_1(
    const float* __restrict__ o_in,
    const float* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8,
    int M, int H_v, float eps, int gate_silu
) {
    __shared__ float s_w[4];
    const int th = blockIdx.x;
    if (th >= M * H_v) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* orow = o_in + (size_t)th * 128;
    const float* zrow = z_in + (size_t)th * 128;
    const float ov = orow[tid];
    float ss = warp_reduce_sum(ov * ov);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
    }
    __syncthreads();
    const float zv = zrow[tid];
    const float gv = (gate_silu != 0) ? siluf_fast(zv) : sigmoidf_fast(zv);
    const float v = ov * s_w[0] * ssm_norm[tid] * gv;
    if (y_f32 != nullptr) y_f32[(size_t)th * 128 + tid] = v;
    if (y_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(y_q8) + (size_t)th * 4 + warp;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}


}
