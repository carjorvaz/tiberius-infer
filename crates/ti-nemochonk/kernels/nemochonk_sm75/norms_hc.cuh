extern "C" {

__global__ void k_nc_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int row = (int)blockIdx.x;
    if (row >= rows || dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const float* xr = x + (size_t)row * (size_t)dim;
    float* yr = out + (size_t)row * (size_t)dim;
    const bool vec_ok = ((dim & 3) == 0)
        && ((((uintptr_t)xr | (uintptr_t)yr | (w ? (uintptr_t)w : 0u)) & 15u) == 0u);

    float ss = 0.0f;
    if (vec_ok) {
        const int d4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < d4; i += (int)blockDim.x) {
            const float4 v = __ldg(x4 + i);
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
        }
    } else {
        for (int i = tid; i < dim; i += (int)blockDim.x) {
            const float v = __ldg(xr + i);
            ss = fmaf(v, v, ss);
        }
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dim) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if (vec_ok && w != nullptr) {
        const int d4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        for (int i = tid; i < d4; i += (int)blockDim.x) {
            const float4 xv = __ldg(x4 + i);
            const float4 wv = __ldg(w4 + i);
            y4[i] = make_float4(
                xv.x * inv * wv.x,
                xv.y * inv * wv.y,
                xv.z * inv * wv.z,
                xv.w * inv * wv.w
            );
        }
    } else {
        for (int i = tid; i < dim; i += (int)blockDim.x) {
            const float wi = (w != nullptr) ? __ldg(w + i) : 1.0f;
            yr[i] = __ldg(xr + i) * inv * wi;
        }
    }
}

__global__ void k_nc_rmsnorm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int rows,
    int dim,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int row = (int)blockIdx.x;
    if (row >= rows || dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const float* xr = x + (size_t)row * (size_t)dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += (int)blockDim.x) {
        const float v = __ldg(xr + i);
        ss = fmaf(v, v, ss);
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)dim) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    const int nb32 = dim >> 5;
    float* yr = (out_f32 != nullptr) ? (out_f32 + (size_t)row * (size_t)dim) : nullptr;
    nc_block_q8_1* qr = (out_q8_1 != nullptr)
        ? (reinterpret_cast<nc_block_q8_1*>(out_q8_1) + (size_t)row * (size_t)nb32)
        : nullptr;

    for (int blk = wid; blk < nb32; blk += n_warps) {
        const int i = blk * 32 + lane;
        const float wi = (w != nullptr) ? __ldg(w + i) : 1.0f;
        const float v = __ldg(xr + i) * inv * wi;
        if (yr != nullptr) {
            yr[i] = v;
        }
        if (qr != nullptr) {
            const float amax = nc_warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = nc_warp_reduce_sum((float)q);
            nc_block_q8_1* dst = qr + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = make_float2(d, d * sum_q);
            }
        }
    }
}

__global__ void k_nc_layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    __shared__ double s_warp[8];
    __shared__ double s_mean;
    __shared__ double s_inv;
    const int row = (int)blockIdx.x;
    if (row >= rows || dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const float* xr = x + (size_t)row * (size_t)dim;
    float* yr = out + (size_t)row * (size_t)dim;

    double local_sum = 0.0;
    for (int i = tid; i < dim; i += (int)blockDim.x) {
        local_sum += (double)__ldg(xr + i);
    }
    local_sum = nc_warp_reduce_sum_f64(local_sum);
    if (lane == 0) {
        s_warp[wid] = local_sum;
    }
    __syncthreads();

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = nc_warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_mean = tot / (double)dim;
        }
    }
    __syncthreads();

    const double mean = s_mean;
    double local_var = 0.0;
    for (int i = tid; i < dim; i += (int)blockDim.x) {
        const double diff = (double)__ldg(xr + i) - mean;
        local_var += diff * diff;
    }
    local_var = nc_warp_reduce_sum_f64(local_var);
    if (lane == 0) {
        s_warp[wid] = local_var;
    }
    __syncthreads();

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = nc_warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_inv = rsqrt((tot / (double)dim) + (double)eps);
        }
    }
    __syncthreads();

    const double inv = s_inv;
    for (int i = tid; i < dim; i += (int)blockDim.x) {
        const double wi = (w != nullptr) ? (double)__ldg(w + i) : 1.0;
        const double bi = (b != nullptr) ? (double)__ldg(b + i) : 0.0;
        yr[i] = (float)((((double)__ldg(xr + i) - mean) * inv) * wi + bi);
    }
}

__global__ void k_nc_embed_broadcast_streams(
    const float* __restrict__ emb_in,
    float* __restrict__ streams_out,
    int M,
    int D,
    int n_streams
) {
    const size_t total = (size_t)M * (size_t)n_streams * (size_t)D;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) {
        return;
    }
    const size_t sd = (size_t)n_streams * (size_t)D;
    const size_t t = idx / sd;
    const size_t rem = idx - t * sd;
    const size_t d = rem % (size_t)D;
    streams_out[idx] = __ldg(emb_in + t * (size_t)D + d);
}

__global__ void k_nc_hc_read_rmsnorm(
    const float* __restrict__ streams,
    const float* __restrict__ hc_read,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int M,
    int D,
    int n_streams,
    float eps
) {
    __shared__ float s_r[8];
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    const int t = (int)blockIdx.x;
    if (t >= M || D <= 0 || n_streams <= 0 || n_streams > 8) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;

    if (tid < n_streams) {
        s_r[tid] = __ldg(hc_read + tid);
    }
    __syncthreads();

    const float* st_t = streams + (size_t)t * (size_t)n_streams * (size_t)D;
    float* yr = out_f32 + (size_t)t * (size_t)D;

    float ss = 0.0f;
    if (n_streams == 3 && ((D & 3) == 0) && ((((uintptr_t)st_t | (uintptr_t)yr) & 15u) == 0u)) {
        const float r0 = s_r[0];
        const float r1 = s_r[1];
        const float r2 = s_r[2];
        const int d4 = D >> 2;
        const float4* a0 = reinterpret_cast<const float4*>(st_t);
        const float4* a1 = reinterpret_cast<const float4*>(st_t + (size_t)D);
        const float4* a2 = reinterpret_cast<const float4*>(st_t + (size_t)2 * (size_t)D);
        float4* y4 = reinterpret_cast<float4*>(yr);
        for (int i = tid; i < d4; i += (int)blockDim.x) {
            const float4 v0 = __ldg(a0 + i);
            const float4 v1 = __ldg(a1 + i);
            const float4 v2 = __ldg(a2 + i);
            const float x0 = fmaf(r0, v0.x, fmaf(r1, v1.x, r2 * v2.x));
            const float x1 = fmaf(r0, v0.y, fmaf(r1, v1.y, r2 * v2.y));
            const float x2 = fmaf(r0, v0.z, fmaf(r1, v1.z, r2 * v2.z));
            const float x3 = fmaf(r0, v0.w, fmaf(r1, v1.w, r2 * v2.w));
            y4[i] = make_float4(x0, x1, x2, x3);
            ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, ss))));
        }
    } else {
        for (int d = tid; d < D; d += (int)blockDim.x) {
            float acc = 0.0f;
            for (int s = 0; s < n_streams; ++s) {
                acc = fmaf(s_r[s], __ldg(st_t + (size_t)s * (size_t)D + d), acc);
            }
            yr[d] = acc;
            ss = fmaf(acc, acc, ss);
        }
    }
    ss = nc_warp_reduce_sum(ss);
    if (lane == 0) {
        s_warp[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = nc_warp_reduce_sum(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)D) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if (out_q8_1 == nullptr) {
        if (((D & 3) == 0) && norm_w != nullptr && ((((uintptr_t)yr | (uintptr_t)norm_w) & 15u) == 0u)) {
            const int d4 = D >> 2;
            float4* y4 = reinterpret_cast<float4*>(yr);
            const float4* w4 = reinterpret_cast<const float4*>(norm_w);
            for (int i = tid; i < d4; i += (int)blockDim.x) {
                const float4 xv = y4[i];
                const float4 wv = __ldg(w4 + i);
                y4[i] = make_float4(
                    xv.x * inv * wv.x,
                    xv.y * inv * wv.y,
                    xv.z * inv * wv.z,
                    xv.w * inv * wv.w
                );
            }
        } else {
            for (int d = tid; d < D; d += (int)blockDim.x) {
                const float wi = (norm_w != nullptr) ? __ldg(norm_w + d) : 1.0f;
                yr[d] = yr[d] * inv * wi;
            }
        }
        return;
    }

    const int nb32 = D >> 5;
    nc_block_q8_1* qr = reinterpret_cast<nc_block_q8_1*>(out_q8_1) + (size_t)t * (size_t)nb32;
    for (int blk = wid; blk < nb32; blk += n_warps) {
        const int d = blk * 32 + lane;
        const float wi = (norm_w != nullptr) ? __ldg(norm_w + d) : 1.0f;
        const float v = yr[d] * inv * wi;
        yr[d] = v;
        const float amax = nc_warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = nc_warp_reduce_sum((float)q);
        nc_block_q8_1* dst = qr + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = make_float2(dq, dq * sum_q);
        }
    }
}

__global__ void k_nc_hc_write_mix(
    float* __restrict__ streams,
    const float* __restrict__ hc_mix,
    const float* __restrict__ hc_write,
    const float* __restrict__ u_in,
    int M,
    int D,
    int n_streams
) {
    __shared__ float s_mix[64];
    __shared__ float s_w[8];
    if (n_streams <= 0 || n_streams > 8) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int sq = n_streams * n_streams;
    if (tid < sq) {
        s_mix[tid] = __ldg(hc_mix + tid);
    }
    if (tid < n_streams) {
        s_w[tid] = __ldg(hc_write + tid);
    }
    __syncthreads();

    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
    const size_t total = (size_t)M * (size_t)D;
    if (idx >= total) {
        return;
    }
    const size_t t = idx / (size_t)D;
    const size_t d = idx - t * (size_t)D;
    float* st_t = streams + t * (size_t)n_streams * (size_t)D + d;
    const float uv = __ldg(u_in + idx);

    if (n_streams == 3) {
        const float o0 = st_t[0];
        const float o1 = st_t[(size_t)D];
        const float o2 = st_t[(size_t)2 * (size_t)D];
        const float n0 = fmaf(s_mix[0], o0, fmaf(s_mix[1], o1, fmaf(s_mix[2], o2, s_w[0] * uv)));
        const float n1 = fmaf(s_mix[3], o0, fmaf(s_mix[4], o1, fmaf(s_mix[5], o2, s_w[1] * uv)));
        const float n2 = fmaf(s_mix[6], o0, fmaf(s_mix[7], o1, fmaf(s_mix[8], o2, s_w[2] * uv)));
        st_t[0] = n0;
        st_t[(size_t)D] = n1;
        st_t[(size_t)2 * (size_t)D] = n2;
        return;
    }

    float old_v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        old_v[k] = (k < n_streams) ? st_t[(size_t)k * (size_t)D] : 0.0f;
    }
    for (int s = 0; s < n_streams; ++s) {
        float acc = s_w[s] * uv;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < n_streams) {
                acc = fmaf(s_mix[s * n_streams + k], old_v[k], acc);
            }
        }
        st_t[(size_t)s * (size_t)D] = acc;
    }
}

__global__ void k_nc_add_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < n) {
        dst[idx] += __ldg(src + idx);
    }
}

__global__ void k_nc_add2_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < n) {
        out[idx] = __ldg(a + idx) + __ldg(b + idx);
    }
}

__global__ void k_nc_relu2_tanh16_f32(
    const float* x,
    float* out,
    int n,
    float clamp
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < n) {
        out[idx] = nc_relu2_tanh16(x[idx], clamp);
    }
}

__global__ void k_nc_relu2_tanh16_to_f16(
    const float* __restrict__ x,
    __half* __restrict__ out,
    int n,
    float clamp
) {
    const int idx = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 4;
    if (idx + 3 < n && ((((uintptr_t)x | (uintptr_t)out) & 15u) == 0u)) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(x + idx));
        __align__(8) __half2 h[2];
        h[0] = __floats2half2_rn(nc_relu2_tanh16(v.x, clamp), nc_relu2_tanh16(v.y, clamp));
        h[1] = __floats2half2_rn(nc_relu2_tanh16(v.z, clamp), nc_relu2_tanh16(v.w, clamp));
        *reinterpret_cast<uint2*>(out + idx) = *reinterpret_cast<const uint2*>(h);
    } else {
        for (int i = idx; i < n && i < idx + 4; ++i) {
            out[i] = __float2half_rn(nc_relu2_tanh16(__ldg(x + i), clamp));
        }
    }
}

__global__ void k_nc_relu2_tanh16_to_q8_1(
    const float* __restrict__ x,
    uint8_t* __restrict__ out_q8_1,
    int rows,
    int K,
    float clamp
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk_idx = (int)blockIdx.x * 4 + wid;
    const int nb = K >> 5;
    if (blk_idx >= rows * nb) {
        return;
    }
    const float v = nc_relu2_tanh16(__ldg(x + (size_t)blk_idx * 32 + lane), clamp);
    const float amax = nc_warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    const float sum_q = nc_warp_reduce_sum((float)q);
    nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(out_q8_1) + blk_idx;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_nc_quantize_q8_1(
    const float* __restrict__ x,
    uint8_t* __restrict__ out_q8_1,
    int rows,
    int K
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int blk_idx = (int)blockIdx.x * 4 + wid;
    const int nb = K >> 5;
    if (blk_idx >= rows * nb) {
        return;
    }
    const float v = __ldg(x + (size_t)blk_idx * 32 + lane);
    const float amax = nc_warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    const float sum_q = nc_warp_reduce_sum((float)q);
    nc_block_q8_1* dst = reinterpret_cast<nc_block_q8_1*>(out_q8_1) + blk_idx;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_nc_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint64_t n_elems
) {
    const uint64_t idx = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) * 4u;
    if (idx + 3u < n_elems && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src + idx));
        __align__(8) __half2 h[2];
        h[0] = __floats2half2_rn(nc_clamp_f16_range(v.x), nc_clamp_f16_range(v.y));
        h[1] = __floats2half2_rn(nc_clamp_f16_range(v.z), nc_clamp_f16_range(v.w));
        *reinterpret_cast<uint2*>(dst + idx) = *reinterpret_cast<const uint2*>(h);
    } else {
        for (uint64_t i = idx; i < n_elems && i < idx + 4u; ++i) {
            dst[i] = __float2half_rn(nc_clamp_f16_range(__ldg(src + i)));
        }
    }
}

__global__ void k_nc_f32_to_f16_split2(
    const float* __restrict__ src,
    __half* __restrict__ dst_hi,
    __half* __restrict__ dst_lo,
    uint64_t n_elems
) {
    const uint64_t idx = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) * 4u;
    if (idx + 3u < n_elems
        && ((((uintptr_t)src | (uintptr_t)dst_hi | (uintptr_t)dst_lo) & 15u) == 0u)) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src + idx));
        const float s0 = nc_clamp_f16_range(v.x * 0.125f);
        const float s1 = nc_clamp_f16_range(v.y * 0.125f);
        const float s2 = nc_clamp_f16_range(v.z * 0.125f);
        const float s3 = nc_clamp_f16_range(v.w * 0.125f);
        __align__(8) __half2 hh[2];
        hh[0] = __floats2half2_rn(s0, s1);
        hh[1] = __floats2half2_rn(s2, s3);
        const float2 h01 = __half22float2(hh[0]);
        const float2 h23 = __half22float2(hh[1]);
        __align__(8) __half2 hl[2];
        hl[0] = __floats2half2_rn(
            nc_clamp_f16_range((s0 - h01.x) * 2048.0f),
            nc_clamp_f16_range((s1 - h01.y) * 2048.0f)
        );
        hl[1] = __floats2half2_rn(
            nc_clamp_f16_range((s2 - h23.x) * 2048.0f),
            nc_clamp_f16_range((s3 - h23.y) * 2048.0f)
        );
        *reinterpret_cast<uint2*>(dst_hi + idx) = *reinterpret_cast<const uint2*>(hh);
        *reinterpret_cast<uint2*>(dst_lo + idx) = *reinterpret_cast<const uint2*>(hl);
    } else {
        for (uint64_t i = idx; i < n_elems && i < idx + 4u; ++i) {
            const float s = nc_clamp_f16_range(__ldg(src + i) * 0.125f);
            const __half h = __float2half_rn(s);
            const float hf = __half2float(h);
            dst_hi[i] = h;
            dst_lo[i] = __float2half_rn(nc_clamp_f16_range((s - hf) * 2048.0f));
        }
    }
}

__global__ void k_nc_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    float* __restrict__ dst,
    int n_rows,
    int dim
) {
    const int r = (int)blockIdx.y;
    const int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (r >= n_rows || d >= dim) {
        return;
    }
    const int src_row = __ldg(row_ids + r);
    if (src_row < 0) {
        dst[(size_t)r * (size_t)dim + d] = 0.0f;
        return;
    }
    dst[(size_t)r * (size_t)dim + d] = __ldg(src + (size_t)src_row * (size_t)dim + d);
}

__global__ void __launch_bounds__(256, 4) k_nc_gather_rows_f32_to_f16(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __half* __restrict__ dst,
    int n_rows,
    int dim
) {
    const int r = (int)blockIdx.y;
    const int d0 = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 4;
    if (r >= n_rows || d0 >= dim) {
        return;
    }
    const int src_row = __ldg(row_ids + r);
    __half* dst_row = dst + (size_t)r * (size_t)dim;
    if (src_row < 0) {
        if (d0 + 3 < dim && (((uintptr_t)(dst_row + d0) & 7u) == 0u)) {
            *reinterpret_cast<uint2*>(dst_row + d0) = make_uint2(0u, 0u);
        } else {
            for (int d = d0; d < dim && d < d0 + 4; ++d) {
                dst_row[d] = __float2half_rn(0.0f);
            }
        }
        return;
    }
    const float* src_row_p = src + (size_t)src_row * (size_t)dim;
    if (d0 + 3 < dim
        && (((uintptr_t)(src_row_p + d0) & 15u) == 0u)
        && (((uintptr_t)(dst_row + d0) & 7u) == 0u)) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src_row_p + d0));
        __align__(8) __half2 h[2];
        h[0] = __floats2half2_rn(nc_clamp_f16_range(v.x), nc_clamp_f16_range(v.y));
        h[1] = __floats2half2_rn(nc_clamp_f16_range(v.z), nc_clamp_f16_range(v.w));
        *reinterpret_cast<uint2*>(dst_row + d0) = *reinterpret_cast<const uint2*>(h);
    } else {
        for (int d = d0; d < dim && d < d0 + 4; ++d) {
            dst_row[d] = __float2half_rn(nc_clamp_f16_range(__ldg(src_row_p + d)));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_gather_rows_f16(
    const __half* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __half* __restrict__ dst,
    int n_rows,
    int dim
) {
    const int r = (int)blockIdx.y;
    const int d0 = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 8;
    if (r >= n_rows || d0 >= dim) {
        return;
    }
    const int src_row = __ldg(row_ids + r);
    __half* dst_row = dst + (size_t)r * (size_t)dim;
    if (src_row < 0) {
        if (d0 + 7 < dim && (((uintptr_t)(dst_row + d0) & 15u) == 0u)) {
            *reinterpret_cast<uint4*>(dst_row + d0) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            for (int d = d0; d < dim && d < d0 + 8; ++d) {
                dst_row[d] = __float2half_rn(0.0f);
            }
        }
        return;
    }
    const __half* src_row_p = src + (size_t)src_row * (size_t)dim;
    if (d0 + 7 < dim && ((((uintptr_t)(src_row_p + d0) | (uintptr_t)(dst_row + d0)) & 15u) == 0u)) {
        *reinterpret_cast<uint4*>(dst_row + d0) = __ldg(reinterpret_cast<const uint4*>(src_row_p + d0));
    } else {
        for (int d = d0; d < dim && d < d0 + 8; ++d) {
            dst_row[d] = __ldg(src_row_p + d);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_scatter_add_weighted_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int n_rows,
    int dim
) {
    const int r = (int)blockIdx.y;
    const int d0 = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 4;
    if (r >= n_rows || d0 >= dim) {
        return;
    }
    const int dst_row = __ldg(row_ids + r);
    if (dst_row < 0) {
        return;
    }
    const float w = (weights != nullptr) ? __ldg(weights + r) : 1.0f;
    const float* src_row_p = src + (size_t)r * (size_t)dim;
    float* dst_row_p = dst + (size_t)dst_row * (size_t)dim;
    if (d0 + 3 < dim && ((((uintptr_t)(src_row_p + d0) | (uintptr_t)(dst_row_p + d0)) & 15u) == 0u)) {
        const float4 sv = __ldg(reinterpret_cast<const float4*>(src_row_p + d0));
        float4* d4 = reinterpret_cast<float4*>(dst_row_p + d0);
        float4 dv = *d4;
        dv.x = fmaf(w, sv.x, dv.x);
        dv.y = fmaf(w, sv.y, dv.y);
        dv.z = fmaf(w, sv.z, dv.z);
        dv.w = fmaf(w, sv.w, dv.w);
        *d4 = dv;
    } else {
        for (int d = d0; d < dim && d < d0 + 4; ++d) {
            dst_row_p[d] = fmaf(w, __ldg(src_row_p + d), dst_row_p[d]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_nc_engram_gate_inject_f32(
    float* __restrict__ streams,
    const float* __restrict__ kv_out,
    const float* __restrict__ w_gate,
    const float* __restrict__ smask,
    const float* __restrict__ keep,
    const float* __restrict__ row_alphas,
    int M,
    int D,
    int n_streams,
    int shared_key,
    float rms_eps,
    float tau,
    float smooth_temp
) {
    __shared__ float s_x[8];
    __shared__ float s_k[8];
    __shared__ float s_dot[8];
    __shared__ float s_scale;

    const int t = (int)blockIdx.x;
    if (t >= M || D <= 0 || n_streams <= 0) {
        return;
    }
    const float alpha_t = __ldg(row_alphas + t);
    const float keep_t = __ldg(keep + t);
    if (alpha_t == 0.0f || keep_t == 0.0f) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const size_t kv_stride = (size_t)(shared_key != 0 ? 2 : (n_streams + 1)) * (size_t)D;
    const float* kv_t = kv_out + (size_t)t * kv_stride;
    const float* val_t = kv_t + (size_t)(shared_key != 0 ? 1 : n_streams) * (size_t)D;
    const float inv_sqrt_d = rsqrtf((float)D);
    const int d4_cnt = D >> 2;

    for (int s = 0; s < n_streams; ++s) {
        const float sm = __ldg(smask + s);
        if (sm == 0.0f) {
            continue;
        }
        float* x_s = streams + ((size_t)t * (size_t)n_streams + (size_t)s) * (size_t)D;
        const float* k_s = kv_t + (size_t)(shared_key != 0 ? 0 : s) * (size_t)D;
        const float* g_s = w_gate + (size_t)s * (size_t)D;

        float ss_x = 0.0f;
        float ss_k = 0.0f;
        float raw_dot = 0.0f;
        const bool vec4 = ((D & 3) == 0)
            && ((((uintptr_t)x_s | (uintptr_t)k_s | (uintptr_t)g_s) & 15u) == 0u);
        if (vec4) {
            const float4* x4 = reinterpret_cast<const float4*>(x_s);
            const float4* k4 = reinterpret_cast<const float4*>(k_s);
            const float4* g4 = reinterpret_cast<const float4*>(g_s);
            for (int i = tid; i < d4_cnt; i += 256) {
                const float4 xv = x4[i];
                const float4 kv = __ldg(k4 + i);
                const float4 gv = __ldg(g4 + i);
                ss_x = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss_x))));
                ss_k = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, ss_k))));
                raw_dot = fmaf(xv.x * kv.x, gv.x, fmaf(xv.y * kv.y, gv.y, fmaf(xv.z * kv.z, gv.z, fmaf(xv.w * kv.w, gv.w, raw_dot))));
            }
        } else {
            for (int d = tid; d < D; d += 256) {
                const float xv = x_s[d];
                const float kv = __ldg(k_s + d);
                const float gv = __ldg(g_s + d);
                ss_x = fmaf(xv, xv, ss_x);
                ss_k = fmaf(kv, kv, ss_k);
                raw_dot = fmaf(xv * kv, gv, raw_dot);
            }
        }

        ss_x = nc_warp_reduce_sum(ss_x);
        ss_k = nc_warp_reduce_sum(ss_k);
        raw_dot = nc_warp_reduce_sum(raw_dot);
        if (lane == 0) {
            s_x[wid] = ss_x;
            s_k[wid] = ss_k;
            s_dot[wid] = raw_dot;
        }
        __syncthreads();

        if (wid == 0) {
            float tx = (lane < 8) ? s_x[lane] : 0.0f;
            float tk = (lane < 8) ? s_k[lane] : 0.0f;
            float td = (lane < 8) ? s_dot[lane] : 0.0f;
            tx = nc_warp_reduce_sum(tx);
            tk = nc_warp_reduce_sum(tk);
            td = nc_warp_reduce_sum(td);
            if (lane == 0) {
                const float inv_x = rsqrtf((tx / (float)D) + rms_eps);
                const float inv_k = rsqrtf((tk / (float)D) + rms_eps);
                const float dot = td * inv_x * inv_k * inv_sqrt_d;
                const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
                const float smag = (dot < 0.0f) ? -mag : mag;
                const float g_sig = 1.0f / (1.0f + expf(-smag));
                float g_eff;
                if (smooth_temp > 0.0f) {
                    const float z = (g_sig - tau) / smooth_temp;
                    const float sig = 1.0f / (1.0f + expf(-z));
                    const float ind = fminf(1.0f, fmaxf(0.0f, 1.03019738f * sig - 0.03019738f));
                    g_eff = fminf(1.0f, fmaxf(0.0f, g_sig * ind));
                } else {
                    g_eff = fminf(1.0f, fmaxf(0.0f, g_sig - tau));
                }
                s_scale = g_eff * sm * keep_t * alpha_t;
            }
        }
        __syncthreads();

        const float scale = s_scale;
        if (scale != 0.0f) {
            const bool vec4_v = ((D & 3) == 0) && ((((uintptr_t)x_s | (uintptr_t)val_t) & 15u) == 0u);
            if (vec4_v) {
                float4* x4 = reinterpret_cast<float4*>(x_s);
                const float4* v4 = reinterpret_cast<const float4*>(val_t);
                for (int i = tid; i < d4_cnt; i += 256) {
                    float4 xv = x4[i];
                    const float4 vv = __ldg(v4 + i);
                    xv.x = fmaf(scale, vv.x, xv.x);
                    xv.y = fmaf(scale, vv.y, xv.y);
                    xv.z = fmaf(scale, vv.z, xv.z);
                    xv.w = fmaf(scale, vv.w, xv.w);
                    x4[i] = xv;
                }
            } else {
                for (int d = tid; d < D; d += 256) {
                    x_s[d] = fmaf(scale, __ldg(val_t + d), x_s[d]);
                }
            }
        }
        if (s + 1 < n_streams) {
            __syncthreads();
        }
    }
}

}
