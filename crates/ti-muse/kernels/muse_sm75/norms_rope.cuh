extern "C" {

__global__ void __launch_bounds__(256, 4) k_muse_embed_gather_f32(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out,
    int M,
    int D,
    int vocab_size,
    int ggml_ty
) {
    const int t = (int)blockIdx.y;
    const int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (t >= M || col >= D || D <= 0) {
        return;
    }
    const int tok = __ldg(tok_ids + t);
    float val = 0.0f;
    if (tok >= 0 && tok < vocab_size) {
        if (ggml_ty == 0) {
            val = __ldg(reinterpret_cast<const float*>(W) + (size_t)tok * (size_t)D + col);
        } else if (ggml_ty == 1) {
            val = __half2float(__ldg(reinterpret_cast<const __half*>(W) + (size_t)tok * (size_t)D + col));
        } else if (ggml_ty == 30) {
            val = muse_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(W) + (size_t)tok * (size_t)D + col));
        } else if (ggml_ty == 2) {
            const int nb = D >> 5;
            const int b = col >> 5;
            const int l = col & 31;
            const uint8_t* blk = W + ((size_t)tok * (size_t)nb + (size_t)b) * 18u;
            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
            const uint8_t qb = __ldg(blk + 2 + (l & 15));
            const int q = (l < 16) ? (int)(qb & 0x0fu) : (int)(qb >> 4);
            val = d * (float)(q - 8);
        } else if (ggml_ty == 8) {
            const int nb = D >> 5;
            const int b = col >> 5;
            const int l = col & 31;
            const uint8_t* blk = W + ((size_t)tok * (size_t)nb + (size_t)b) * 34u;
            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
            val = d * (float)(int8_t)__ldg(blk + 2 + l);
        } else if (ggml_ty == 12) {
            const int nb = D >> 8;
            const int b = col >> 8;
            const int off = col & 255;
            const int ib = off >> 5;
            const int grp64 = ib >> 1;
            const int is_hi = ib & 1;
            const int l = off & 31;
            const uint8_t* blk = W + ((size_t)tok * (size_t)nb + (size_t)b) * 144u;
            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
            const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
            uint8_t sc, mn;
            muse_get_scale_min_k4_ptr(ib, blk + 4, sc, mn);
            const uint8_t qb = __ldg(blk + 16 + grp64 * 32 + l);
            const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu));
            val = fmaf(d * (float)sc, (float)q, -(dmin * (float)mn));
        } else if (ggml_ty == 13) {
            const int nb = D >> 8;
            const int b = col >> 8;
            const int off = col & 255;
            const int ib = off >> 5;
            const int grp64 = ib >> 1;
            const int is_hi = ib & 1;
            const int l = off & 31;
            const uint8_t* blk = W + ((size_t)tok * (size_t)nb + (size_t)b) * 176u;
            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
            const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
            uint8_t sc, mn;
            muse_get_scale_min_k4_ptr(ib, blk + 4, sc, mn);
            const uint8_t qb = __ldg(blk + 48 + grp64 * 32 + l);
            const int h = (__ldg(blk + 16 + l) & (1u << ib)) ? 16 : 0;
            const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu)) | h;
            val = fmaf(d * (float)sc, (float)q, -(dmin * (float)mn));
        } else if (ggml_ty == 14) {
            const int nb = D >> 8;
            const int b = col >> 8;
            const int off = col & 255;
            const int ib = off >> 5;
            const int half_idx = ib >> 2;
            const int q_part = ib & 3;
            const int is_hi = q_part >> 1;
            const int ql_off = (q_part & 1) * 32;
            const int l = off & 31;
            const uint8_t* blk = W + ((size_t)tok * (size_t)nb + (size_t)b) * 210u;
            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
            const int sc_idx = half_idx * 8 + q_part * 2 + (l >> 4);
            const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
            const uint8_t ql = __ldg(blk + half_idx * 64 + ql_off + l);
            const uint8_t qh = (__ldg(blk + 128 + half_idx * 32 + l) >> (q_part * 2)) & 3u;
            const int q = (int)((is_hi ? (ql >> 4) : (ql & 0x0fu)) | (qh << 4)) - 32;
            val = d * (float)sc * (float)q;
        }
    }
    out[(size_t)t * (size_t)D + col] = val;
}

__global__ void __launch_bounds__(256, 4) k_muse_rmsnorm_f32(
    const float* X,
    const float* __restrict__ W,
    float* Y,
    int M,
    int dim,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int row = (int)blockIdx.x;
    if (row >= M || dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xr = X + (size_t)row * (size_t)dim;
    float* yr = Y + (size_t)row * (size_t)dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = muse_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = muse_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dim) + eps);
        }
    }
    __syncthreads();
    const float inv = s_inv;

    if (W != nullptr) {
        for (int i = tid; i < dim; i += 256) {
            yr[i] = xr[i] * inv * __ldg(W + i);
        }
    } else {
        for (int i = tid; i < dim; i += 256) {
            yr[i] = xr[i] * inv;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_rmsnorm_q8_1(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y_f32,
    uint8_t* __restrict__ Y_q8,
    int M,
    int dim,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int row = (int)blockIdx.x;
    if (row >= M || dim <= 0 || (dim & 31) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xr = X + (size_t)row * (size_t)dim;
    float* yr = (Y_f32 != nullptr) ? (Y_f32 + (size_t)row * (size_t)dim) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = __ldg(xr + i);
        ss = fmaf(v, v, ss);
    }
    ss = muse_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = muse_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dim) + eps);
        }
    }
    __syncthreads();
    const float inv = s_inv;

    const int nb = dim >> 5;
    muse_block_q8_1* qb = (Y_q8 != nullptr)
        ? (reinterpret_cast<muse_block_q8_1*>(Y_q8) + (size_t)row * (size_t)nb)
        : nullptr;
    for (int b = wid; b < nb; b += 8) {
        const int col = b * 32 + lane;
        const float wi = (W != nullptr) ? __ldg(W + col) : 1.0f;
        const float v = __ldg(xr + col) * inv * wi;
        if (yr != nullptr) {
            yr[col] = v;
        }
        if (qb != nullptr) {
            const float amax = muse_warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sq = muse_warp_reduce_sum((float)q);
            muse_block_q8_1* out = qb + b;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) {
                out->ds = make_float2(dq, dq * sq);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_rmsnorm_res_add_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ H_inout,
    float* __restrict__ out_normed,
    int M,
    int dim,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int row = (int)blockIdx.x;
    if (row >= M || dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xr = X + (size_t)row * (size_t)dim;
    float* hr = H_inout + (size_t)row * (size_t)dim;
    float* nr = (out_normed != nullptr) ? (out_normed + (size_t)row * (size_t)dim) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = __ldg(xr + i);
        ss = fmaf(v, v, ss);
    }
    ss = muse_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = muse_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dim) + eps);
        }
    }
    __syncthreads();
    const float inv = s_inv;

    for (int i = tid; i < dim; i += 256) {
        const float wi = (W != nullptr) ? __ldg(W + i) : 1.0f;
        const float nv = __ldg(xr + i) * inv * wi;
        if (nr != nullptr) {
            nr[i] = nv;
        }
        hr[i] += nv;
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_add_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint64_t n
) {
    const uint64_t idx4 = (uint64_t)blockIdx.x * 256u + (uint64_t)threadIdx.x;
    const uint64_t base = idx4 * 4u;
    if (base + 3u < n && ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u)) {
        float4 d = *reinterpret_cast<const float4*>(dst + base);
        const float4 s = __ldg(reinterpret_cast<const float4*>(src + base));
        d.x += s.x;
        d.y += s.y;
        d.z += s.z;
        d.w += s.w;
        *reinterpret_cast<float4*>(dst + base) = d;
    } else {
        #pragma unroll
        for (uint64_t j = 0; j < 4u; ++j) {
            const uint64_t i = base + j;
            if (i < n) {
                dst[i] += __ldg(src + i);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_copy_f32_bulk(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint64_t n
) {
    const uint64_t idx4 = (uint64_t)blockIdx.x * 256u + (uint64_t)threadIdx.x;
    const uint64_t base = idx4 * 4u;
    if (base + 3u < n && ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u)) {
        *reinterpret_cast<float4*>(dst + base) = __ldg(reinterpret_cast<const float4*>(src + base));
    } else {
        #pragma unroll
        for (uint64_t j = 0; j < 4u; ++j) {
            const uint64_t i = base + j;
            if (i < n) {
                dst[i] = __ldg(src + i);
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_qk_norm_rope_norm_f32(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ positions,
    int pos0,
    int M,
    int n_head,
    int n_kv_head,
    int head_dim,
    int apply_rope,
    float eps,
    float rope_theta
) {
    __shared__ float s_x[256];
    __shared__ float s_w[4];

    const int hi = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    if (hi >= n_head + n_kv_head || t >= M || head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool is_q = (hi < n_head);
    float* vec = is_q
        ? (Q + ((size_t)t * (size_t)n_head + (size_t)hi) * (size_t)head_dim)
        : (K + ((size_t)t * (size_t)n_kv_head + (size_t)(hi - n_head)) * (size_t)head_dim);
    const float* nw = is_q ? q_norm : k_norm;

    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
        const float v = vec[d];
        ss = fmaf(v, v, ss);
    }
    ss = muse_warp_reduce_sum(ss);
    if (lane == 0) {
        s_w[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = muse_warp_reduce_sum(tot);
        if (lane == 0) {
            s_w[0] = rsqrtf((tot / (float)head_dim) + eps);
        }
    }
    __syncthreads();
    const float inv = s_w[0];

    for (int d = tid; d < head_dim; d += 128) {
        const float wi = (nw != nullptr) ? __ldg(nw + d) : 1.0f;
        s_x[d] = vec[d] * inv * wi;
    }
    __syncthreads();

    if (apply_rope == 0) {
        for (int d = tid; d < head_dim; d += 128) {
            vec[d] = s_x[d];
        }
        return;
    }

    const int half = head_dim >> 1;
    const int pos = (positions != nullptr) ? __ldg(positions + t) : (pos0 + t);
    for (int pair = tid; pair < half; pair += 128) {
        float c, s;
        muse_rope_cs(pos, pair, head_dim, rope_theta, c, s);
        const float x0 = s_x[2 * pair];
        const float x1 = s_x[2 * pair + 1];
        vec[2 * pair] = x0 * c - x1 * s;
        vec[2 * pair + 1] = x0 * s + x1 * c;
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_qk_norm_rope_neox_f32(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ positions,
    int pos0,
    int M,
    int n_head,
    int n_kv_head,
    int head_dim,
    float eps,
    float rope_theta
) {
    __shared__ float s_x[256];
    __shared__ float s_w[4];

    const int hi = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    if (hi >= n_head + n_kv_head || t >= M || head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool is_q = (hi < n_head);
    float* vec = is_q
        ? (Q + ((size_t)t * (size_t)n_head + (size_t)hi) * (size_t)head_dim)
        : (K + ((size_t)t * (size_t)n_kv_head + (size_t)(hi - n_head)) * (size_t)head_dim);
    const float* nw = is_q ? q_norm : k_norm;

    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
        const float v = vec[d];
        ss = fmaf(v, v, ss);
    }
    ss = muse_warp_reduce_sum(ss);
    if (lane == 0) {
        s_w[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = muse_warp_reduce_sum(tot);
        if (lane == 0) {
            s_w[0] = rsqrtf((tot / (float)head_dim) + eps);
        }
    }
    __syncthreads();
    const float inv = s_w[0];

    for (int d = tid; d < head_dim; d += 128) {
        const float wi = (nw != nullptr) ? __ldg(nw + d) : 1.0f;
        s_x[d] = vec[d] * inv * wi;
    }
    __syncthreads();

    const int half = head_dim >> 1;
    const int pos = (positions != nullptr) ? __ldg(positions + t) : (pos0 + t);
    for (int pair = tid; pair < half; pair += 128) {
        float c, s;
        muse_rope_cs(pos, pair, head_dim, rope_theta, c, s);
        const float x0 = s_x[pair];
        const float x1 = s_x[pair + half];
        vec[pair] = x0 * c - x1 * s;
        vec[pair + half] = x1 * c + x0 * s;
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_attn_gate_sigmoid_mul_q8_1(
    const float* __restrict__ sdpa_out,
    const float* __restrict__ gate_raw,
    float* __restrict__ out_f32,
    float* __restrict__ gate_sig_out,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int dim
) {
    const int nb = dim >> 5;
    const int gblk = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (gblk >= M * nb || nb <= 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const size_t idx = (size_t)gblk * 32u + (size_t)lane;
    const float g_sig = muse_sigmoidf(__ldg(gate_raw + idx));
    const float v = __ldg(sdpa_out + idx) * g_sig;
    if (gate_sig_out != nullptr) {
        gate_sig_out[idx] = g_sig;
    }
    if (out_f32 != nullptr) {
        out_f32[idx] = v;
    }
    if (out_q8_1 != nullptr) {
        const float amax = muse_warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * id)));
        const float sq = muse_warp_reduce_sum((float)q);
        muse_block_q8_1* dst = reinterpret_cast<muse_block_q8_1*>(out_q8_1) + gblk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = make_float2(dq, dq * sq);
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_swiglu_q8_1(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int dim
) {
    const int nb = dim >> 5;
    const int gblk = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (gblk >= M * nb || nb <= 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const size_t idx = (size_t)gblk * 32u + (size_t)lane;
    const float v = muse_siluf(__ldg(gate + idx)) * __ldg(up + idx);
    if (out_f32 != nullptr) {
        out_f32[idx] = v;
    }
    if (out_q8_1 != nullptr) {
        const float amax = muse_warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * id)));
        const float sq = muse_warp_reduce_sum((float)q);
        muse_block_q8_1* dst = reinterpret_cast<muse_block_q8_1*>(out_q8_1) + gblk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = make_float2(dq, dq * sq);
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_muse_quantize_q8_1(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_q8,
    int M,
    int dim
) {
    const int nb = dim >> 5;
    const int gblk = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (gblk >= M * nb || nb <= 0) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const float v = __ldg(src + (size_t)gblk * 32u + (size_t)lane);
    const float amax = muse_warp_reduce_max(fabsf(v));
    const float dq = amax / 127.0f;
    const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    const float sq = muse_warp_reduce_sum((float)q);
    muse_block_q8_1* dst = reinterpret_cast<muse_block_q8_1*>(dst_q8) + gblk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = make_float2(dq, dq * sq);
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint64_t n
) {
    const uint64_t idx4 = (uint64_t)blockIdx.x * 256u + (uint64_t)threadIdx.x;
    const uint64_t base = idx4 * 4u;
    if (base + 3u < n && ((((uintptr_t)src & 15u) == 0u) && (((uintptr_t)dst & 7u) == 0u))) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src + base));
        const __half2 h0 = __floats2half2_rn(muse_clamp_f16_range(v.x), muse_clamp_f16_range(v.y));
        const __half2 h1 = __floats2half2_rn(muse_clamp_f16_range(v.z), muse_clamp_f16_range(v.w));
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h0);
        pack.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst + base) = pack;
    } else {
        #pragma unroll
        for (uint64_t j = 0; j < 4u; ++j) {
            const uint64_t i = base + j;
            if (i < n) {
                dst[i] = __float2half_rn(muse_clamp_f16_range(__ldg(src + i)));
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_muse_f32_to_f16_split2(
    const float* __restrict__ src,
    __half* __restrict__ dst_hi,
    __half* __restrict__ dst_lo,
    uint64_t n
) {
    const uint64_t i = (uint64_t)blockIdx.x * 256u + (uint64_t)threadIdx.x;
    if (i >= n) {
        return;
    }
    const float v = muse_clamp_f16_range(__ldg(src + i));
    const __half h0 = __float2half_rn(v);
    const float r = muse_clamp_f16_range(v - __half2float(h0));
    dst_hi[i] = h0;
    dst_lo[i] = __float2half_rn(r);
}

__global__ void __launch_bounds__(32, 1) k_muse_fill_positions_from_step(
    const MuseStepParams* __restrict__ step,
    int32_t* __restrict__ positions,
    int max_tokens
) {
    const int tid = (int)threadIdx.x;
    const int pos0 = __ldg(&step->pos0);
    const int nt = min(max_tokens, __ldg(&step->n_tokens));
    for (int t = tid; t < max_tokens; t += 32) {
        positions[t] = (t < nt) ? (pos0 + t) : -1;
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_lora_low_rank_add_f16_r32(
    const float* __restrict__ X_f32,
    const __half* __restrict__ A_f16,
    const __half* __restrict__ B_f16,
    float* __restrict__ Y_io,
    const float* __restrict__ row_scales,
    int M,
    int N,
    int K,
    int rank,
    float default_scale
) {
    const int row = (int)blockIdx.y;
    if (row >= M || rank <= 0 || rank > 32) {
        return;
    }
    const float sc = (row_scales != nullptr) ? __ldg(row_scales + row) : default_scale;
    if (sc == 0.0f) {
        return;
    }
    __shared__ float s_z[32];
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* x_row = X_f32 + (size_t)row * (size_t)K;
    for (int r = wid; r < rank; r += 4) {
        const __half* a_row = A_f16 + (size_t)r * (size_t)K;
        float acc = 0.0f;
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__half2float(__ldg(a_row + k)), __ldg(x_row + k), acc);
        }
        acc = muse_warp_reduce_sum(acc);
        if (lane == 0) {
            s_z[r] = acc * sc;
        }
    }
    __syncthreads();
    const int n0 = (int)blockIdx.x * 128 + tid;
    if (n0 < N) {
        const __half* b_row = B_f16 + (size_t)n0 * (size_t)rank;
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) {
            delta = fmaf(__half2float(__ldg(b_row + r)), s_z[r], delta);
        }
        Y_io[(size_t)row * (size_t)N + (size_t)n0] += delta;
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_lora_a_proj_f16_r32(
    const float* __restrict__ X_f32,
    const __half* __restrict__ A_f16,
    float* __restrict__ H_f32,
    const float* __restrict__ row_scales,
    int M,
    int K,
    int rank,
    float default_scale
) {
    __shared__ float s_part[8][4];
    const int r = (int)blockIdx.x;
    const int m0 = (int)blockIdx.y * 8;
    if (rank <= 0 || m0 >= M) {
        return;
    }
    const int eff_rank = (rank < 32) ? rank : 32;
    if (r >= eff_rank) {
        return;
    }
    const int mc = min(8, M - m0);
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    bool active[8];
    bool any_active = false;
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        if (mi < mc) {
            const float sc = (row_scales != nullptr) ? __ldg(row_scales + m0 + mi) : default_scale;
            active[mi] = (sc != 0.0f);
            any_active = any_active || active[mi];
        } else {
            active[mi] = false;
        }
    }
    if (!any_active) {
        if (tid < mc) {
            H_f32[(size_t)(m0 + tid) * (size_t)rank + (size_t)r] = 0.0f;
        }
        return;
    }

    const __half* a_row = A_f16 + (size_t)r * (size_t)K;
    const float* x_m0 = X_f32 + (size_t)m0 * (size_t)K;
    float acc[8];
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        acc[mi] = 0.0f;
    }
    for (int k = tid; k < K; k += 128) {
        const float av = __half2float(__ldg(a_row + k));
        const float* xp = x_m0 + k;
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi >= mc) {
                break;
            }
            if (active[mi]) {
                acc[mi] = fmaf(__ldg(xp), av, acc[mi]);
            }
            xp += (size_t)K;
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        const float wsum = muse_warp_reduce_sum(acc[mi]);
        if (lane == 0) {
            s_part[mi][wid] = wsum;
        }
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi >= mc) {
                break;
            }
            float v = (lane < 4) ? s_part[mi][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                H_f32[(size_t)(m0 + mi) * (size_t)rank + (size_t)r] = active[mi] ? v : 0.0f;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_muse_lora_b_add_f16_r32(
    const float* __restrict__ H_f32,
    const __half* __restrict__ B_f16,
    float* __restrict__ Y_io,
    const float* __restrict__ row_scales,
    int M,
    int N,
    int rank,
    float default_scale
) {
    __shared__ float s_h[8][32];
    __shared__ float s_sc[8];
    const int m0 = (int)blockIdx.y * 8;
    if (rank <= 0 || m0 >= M) {
        return;
    }
    const int eff_rank = (rank < 32) ? rank : 32;
    const int mc = min(8, M - m0);
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int slot = 0; slot < 8; slot += 4) {
        const int mi = wid + slot;
        float hv = 0.0f;
        if (mi < mc && lane < eff_rank) {
            hv = __ldg(H_f32 + (size_t)(m0 + mi) * (size_t)rank + (size_t)lane);
        }
        s_h[mi][lane] = hv;
    }
    if (tid < 8) {
        s_sc[tid] = (tid < mc)
            ? ((row_scales != nullptr) ? __ldg(row_scales + m0 + tid) : default_scale)
            : 0.0f;
    }
    __syncthreads();

    const int n_row = (int)blockIdx.x * 4 + wid;
    if (n_row >= N) {
        return;
    }
    const float bv = (lane < eff_rank)
        ? __half2float(__ldg(B_f16 + (size_t)n_row * (size_t)rank + (size_t)lane))
        : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        if (mi >= mc) {
            break;
        }
        const float sc = s_sc[mi];
        if (sc == 0.0f) {
            continue;
        }
        const float delta = muse_warp_reduce_sum(s_h[mi][lane] * bv);
        if (lane == 0) {
            float* yp = Y_io + (size_t)(m0 + mi) * (size_t)N + (size_t)n_row;
            *yp = fmaf(sc, delta, *yp);
        }
    }
}

}
