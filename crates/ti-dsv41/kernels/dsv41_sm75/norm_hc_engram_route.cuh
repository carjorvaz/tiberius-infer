template <int MT>
__device__ __forceinline__ void gemv_f32_f32_impl(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    float (&smem)[8][8],
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)n * K);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int idx = threadIdx.x; idx < k4; idx += blockDim.x) {
        const float4 wv = __ldg(w4 + idx);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * K) + idx);
            acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float s = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][warp] = s;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (lane < 8) ? smem[m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

extern "C" {

__global__ void k_gemv_f32_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[8][8];
    if ((int)blockIdx.x >= N) return;
    switch (M) {
        case 1: gemv_f32_f32_impl<1>(W, X, Y, smem, N, K); break;
        case 2: gemv_f32_f32_impl<2>(W, X, Y, smem, N, K); break;
        case 3: gemv_f32_f32_impl<3>(W, X, Y, smem, N, K); break;
        case 4: gemv_f32_f32_impl<4>(W, X, Y, smem, N, K); break;
        case 5: gemv_f32_f32_impl<5>(W, X, Y, smem, N, K); break;
        case 6: gemv_f32_f32_impl<6>(W, X, Y, smem, N, K); break;
        case 7: gemv_f32_f32_impl<7>(W, X, Y, smem, N, K); break;
        case 8: gemv_f32_f32_impl<8>(W, X, Y, smem, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_f32_f32_batched(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const float* w_row = W + (size_t)n * K;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    if ((K & 3) == 0) {
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        for (int idx = lane; idx < k4; idx += 32) {
            const float4 wv = w4[idx];
            const float4 xv = x4[idx];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc += w_row[k] * x_row[k];
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int n
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = i4 << 2;
    if (base + 3 < n) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i4);
        const __half2 h01 = __floats2half2_rn(v.x, v.y);
        const __half2 h23 = __floats2half2_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h01);
        out.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(dst)[i4] = out;
    } else {
        for (int k = base; k < n && k < base + 4; ++k) {
            dst[k] = __float2half(src[k]);
        }
    }
}

__global__ void k_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows, int dim, float eps
) {
    __shared__ float s_sum[16];
    __shared__ float s_scale;
    const int r = blockIdx.x;
    if (r >= rows) return;

    const float* xr = x + (size_t)r * dim;
    float* yr = y + (size_t)r * dim;
    const int nw = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float4* y4 = reinterpret_cast<float4*>(yr);
        if (dim4 <= 5 * blockDim.x) {
            float4 cached[5];
            float ss = 0.0f;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                const int d = threadIdx.x + k * blockDim.x;
                if (d < dim4) {
                    const float4 v = __ldg(x4 + d);
                    cached[k] = v;
                    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
            }
            ss = warp_reduce_sum(ss);
            if (lane == 0) s_sum[warp] = ss;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < nw) ? s_sum[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) {
                    s_scale = rsqrtf(v / (float)dim + eps);
                }
            }
            __syncthreads();
            const float scale = s_scale;
            if (w != nullptr) {
                const float4* w4 = reinterpret_cast<const float4*>(w);
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int d = threadIdx.x + k * blockDim.x;
                    if (d < dim4) {
                        const float4 vx = cached[k];
                        const float4 vw = __ldg(w4 + d);
                        y4[d] = make_float4(vx.x * scale * vw.x, vx.y * scale * vw.y, vx.z * scale * vw.z, vx.w * scale * vw.w);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int d = threadIdx.x + k * blockDim.x;
                    if (d < dim4) {
                        const float4 vx = cached[k];
                        y4[d] = make_float4(vx.x * scale, vx.y * scale, vx.z * scale, vx.w * scale);
                    }
                }
            }
            return;
        }

        float ss = 0.0f;
        for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
            const float4 v = __ldg(x4 + d);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_sum[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nw) ? s_sum[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                s_scale = rsqrtf(v / (float)dim + eps);
            }
        }
        __syncthreads();
        const float scale = s_scale;
        if (w != nullptr) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
                const float4 vx = __ldg(x4 + d);
                const float4 vw = __ldg(w4 + d);
                y4[d] = make_float4(vx.x * scale * vw.x, vx.y * scale * vw.y, vx.z * scale * vw.z, vx.w * scale * vw.w);
            }
        } else {
            for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
                const float4 vx = __ldg(x4 + d);
                y4[d] = make_float4(vx.x * scale, vx.y * scale, vx.z * scale, vx.w * scale);
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = xr[d];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            s_scale = rsqrtf(v / (float)dim + eps);
        }
    }
    __syncthreads();
    const float scale = s_scale;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float wt = (w != nullptr) ? w[d] : 1.0f;
        yr[d] = xr[d] * scale * wt;
    }
}

__device__ __forceinline__ void dsv41_rope_cs(
    int pair, int pos_t, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float sin_sign,
    float* out_c, float* out_s
) {
    const int i0 = pair * 2;
    const double theta_scale = exp(-((double)i0 / (double)n_rot) * log((double)freq_base));
    const double theta_extrap = (double)pos_t * theta_scale;
    const double theta_interp = (double)freq_scale * theta_extrap;
    double theta = theta_interp;
    float mscale = attn_factor;

    if (ext_factor != 0.0f) {
        const float two_pi = 6.28318530717958647692f;
        const float log_base = logf(freq_base);
        const float low_raw = (float)n_rot * logf((float)n_ctx_orig / (beta_fast * two_pi)) / (2.0f * log_base);
        const float high_raw = (float)n_rot * logf((float)n_ctx_orig / (beta_slow * two_pi)) / (2.0f * log_base);
        const float low = fmaxf(0.0f, floorf(low_raw));
        const float high = fminf((float)(n_rot - 1), ceilf(high_raw));
        const float y = ((float)pair - low) / fmaxf(0.001f, high - low);
        const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        const double ramp_mix = (double)(ramp * ext_factor);
        theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    const double k = rint(theta * 0.159154943091895335768883763372514362);
    const float theta_red = (float)fma(k, -6.283185307179586231995926937088370323, theta);
    float sn, cs;
    sincosf(theta_red, &sn, &cs);
    *out_c = cs * mscale;
    *out_s = sn * mscale * sin_sign;
}

__global__ void k_rope_dsv41(
    float* __restrict__ x,
    const int32_t* __restrict__ pos,
    int n_tokens, int n_heads, int head_dim, int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float sin_sign
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int pair = threadIdx.x;
    if (h >= n_heads || t >= n_tokens || pair >= (n_rot >> 1)) return;

    const int i0 = pair * 2;
    float c, s;
    dsv41_rope_cs(
        pair, pos[t], n_rot,
        freq_base, freq_scale, ext_factor, attn_factor,
        n_ctx_orig, beta_fast, beta_slow, sin_sign,
        &c, &s
    );

    float* ptr = x + ((size_t)t * n_heads + h) * head_dim + n_nope + i0;
    const float x0 = ptr[0];
    const float x1 = ptr[1];
    ptr[0] = x0 * c - x1 * s;
    ptr[1] = x0 * s + x1 * c;
}

__global__ void k_rope_dsv41_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    const int32_t* __restrict__ pos,
    int n_tokens, int n_heads, int head_dim, int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float sin_sign
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_heads || t >= n_tokens) return;
    const size_t base = ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    const float4* s4 = reinterpret_cast<const float4*>(src + base);
    uint2* d4_out = reinterpret_cast<uint2*>(dst + base);
    const int hd4 = head_dim >> 2;
    const int nope4 = n_nope >> 2;
    const int rot_end4 = (n_nope + n_rot) >> 2;
    const int pos_t = pos[t];

    for (int d4 = threadIdx.x; d4 < hd4; d4 += blockDim.x) {
        const float4 v = __ldg(s4 + d4);
        __half2 h01, h23;
        if (d4 >= nope4 && d4 < rot_end4) {
            const int pair0 = (d4 - nope4) << 1;
            float c0, s0, c1, s1;
            dsv41_rope_cs(
                pair0, pos_t, n_rot,
                freq_base, freq_scale, ext_factor, attn_factor,
                n_ctx_orig, beta_fast, beta_slow, sin_sign,
                &c0, &s0
            );
            dsv41_rope_cs(
                pair0 + 1, pos_t, n_rot,
                freq_base, freq_scale, ext_factor, attn_factor,
                n_ctx_orig, beta_fast, beta_slow, sin_sign,
                &c1, &s1
            );
            h01 = __floats2half2_rn(v.x * c0 - v.y * s0, v.x * s0 + v.y * c0);
            h23 = __floats2half2_rn(v.z * c1 - v.w * s1, v.z * s1 + v.w * c1);
        } else {
            h01 = __floats2half2_rn(v.x, v.y);
            h23 = __floats2half2_rn(v.z, v.w);
        }
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h01);
        pack.y = *reinterpret_cast<const uint32_t*>(&h23);
        d4_out[d4] = pack;
    }
}

__global__ void k_rope_q_kv_write_raw_f16(
    float* __restrict__ q,
    float* __restrict__ kv,
    __half* __restrict__ ring,
    const int32_t* __restrict__ pos,
    int n_tokens, int n_heads, int head_dim, int n_nope, int n_rot, int raw_ring_size,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow
) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tokens || b > n_heads) return;

    const int pos_t = pos[t];
    const int half_rot = n_rot >> 1;

    if (b < n_heads) {
        const int pair = threadIdx.x;
        if (pair >= half_rot) return;
        float c, s;
        dsv41_rope_cs(
            pair, pos_t, n_rot,
            freq_base, freq_scale, ext_factor, attn_factor,
            n_ctx_orig, beta_fast, beta_slow, 1.0f,
            &c, &s
        );
        float* ptr = q + ((size_t)t * n_heads + b) * head_dim + n_nope + pair * 2;
        const float x0 = ptr[0];
        const float x1 = ptr[1];
        ptr[0] = x0 * c - x1 * s;
        ptr[1] = x0 * s + x1 * c;
    } else {
        float* kv_t = kv + (size_t)t * head_dim;
        if (threadIdx.x < half_rot) {
            const int pair = threadIdx.x;
            float c, s;
            dsv41_rope_cs(
                pair, pos_t, n_rot,
                freq_base, freq_scale, ext_factor, attn_factor,
                n_ctx_orig, beta_fast, beta_slow, 1.0f,
                &c, &s
            );
            float* ptr = kv_t + n_nope + pair * 2;
            const float x0 = ptr[0];
            const float x1 = ptr[1];
            ptr[0] = x0 * c - x1 * s;
            ptr[1] = x0 * s + x1 * c;
        }
        __syncthreads();
        const int slot = pos_t % raw_ring_size;
        __half* dst = ring + (size_t)slot * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst[d] = __float2half(kv_t[d]);
        }
    }
}

__global__ void k_hc_init(
    const float* __restrict__ x,
    float* __restrict__ out,
    int nt, int hc, int dim
) {
    const size_t total = (size_t)nt * hc * dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const int t = (int)(idx / ((size_t)hc * dim));
    out[idx] = x[(size_t)t * dim + d];
}

__global__ void k_hc_take0(
    const float* __restrict__ x,
    float* __restrict__ out,
    int nt, int hc, int dim
) {
    const size_t total = (size_t)nt * dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const int t = (int)(idx / dim);
    out[idx] = x[((size_t)t * hc) * dim + d];
}

__global__ void k_hc_mix_sinkhorn(
    const float* __restrict__ mixes,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int nt, int sinkhorn_iters, float hc_eps
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nt) return;

    const float* mx = mixes + (size_t)t * 24;
    const float s_pre = scale[0];
    const float s_post = scale[1];
    const float s_comb = scale[2];

    for (int h = 0; h < 4; ++h) {
        const float ap = mx[h] * s_pre + base[h];
        pre_out[t * 4 + h] = (1.0f / (1.0f + expf(-ap))) + hc_eps;

        const float ao = mx[4 + h] * s_post + base[4 + h];
        post_out[t * 4 + h] = 2.0f / (1.0f + expf(-ao));
    }

    float c[16];
    for (int src = 0; src < 4; ++src) {
        float row_max = -1e30f;
        for (int dst = 0; dst < 4; ++dst) {
            const int k = src * 4 + dst;
            const float v = mx[8 + k] * s_comb + base[8 + k];
            c[k] = v;
            row_max = fmaxf(row_max, v);
        }
        float row_sum = 0.0f;
        for (int dst = 0; dst < 4; ++dst) {
            const int k = src * 4 + dst;
            c[k] = expf(c[k] - row_max);
            row_sum += c[k];
        }
        const float inv = 1.0f / row_sum;
        for (int dst = 0; dst < 4; ++dst) {
            const int k = src * 4 + dst;
            c[k] = c[k] * inv + hc_eps;
        }
    }

    for (int dst = 0; dst < 4; ++dst) {
        float col_sum = hc_eps;
        for (int src = 0; src < 4; ++src) col_sum += c[src * 4 + dst];
        const float inv = 1.0f / col_sum;
        for (int src = 0; src < 4; ++src) c[src * 4 + dst] *= inv;
    }

    for (int it = 1; it < sinkhorn_iters; ++it) {
        for (int src = 0; src < 4; ++src) {
            float row_sum = hc_eps;
            for (int dst = 0; dst < 4; ++dst) row_sum += c[src * 4 + dst];
            const float inv = 1.0f / row_sum;
            for (int dst = 0; dst < 4; ++dst) c[src * 4 + dst] *= inv;
        }
        for (int dst = 0; dst < 4; ++dst) {
            float col_sum = hc_eps;
            for (int src = 0; src < 4; ++src) col_sum += c[src * 4 + dst];
            const float inv = 1.0f / col_sum;
            for (int src = 0; src < 4; ++src) c[src * 4 + dst] *= inv;
        }
    }

    for (int k = 0; k < 16; ++k) {
        comb_out[t * 16 + k] = c[k];
    }
}

__global__ void k_hc_pre(
    const float* __restrict__ x,
    const float* __restrict__ pre,
    float* __restrict__ out,
    int nt, int hc, int dim
) {
    const size_t total = (size_t)nt * dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const int t = (int)(idx / dim);
    float acc = 0.0f;
    for (int h = 0; h < hc; ++h) {
        acc += pre[t * hc + h] * x[((size_t)t * hc + h) * dim + d];
    }
    out[idx] = acc;
}

__global__ void k_hc_post(
    const float* __restrict__ cur,
    const float* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* __restrict__ out,
    int nt, int hc, int dim
) {
    const size_t total = (size_t)nt * hc * dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const size_t rem = idx / dim;
    const int dst = (int)(rem % hc);
    const int t = (int)(rem / hc);

    float acc = post[t * hc + dst] * cur[(size_t)t * dim + d];
    for (int src = 0; src < hc; ++src) {
        acc += comb[(t * hc + src) * hc + dst] * residual[((size_t)t * hc + src) * dim + d];
    }
    out[idx] = acc;
}

__global__ void k_hc_post_inplace(
    const float* __restrict__ cur,
    float* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    int nt, int dim
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)nt * dim4;
    if (idx >= total) return;
    const int t = (int)(idx / dim4);
    const int d4 = (int)(idx - (size_t)t * dim4);

    const float4 c = __ldg(reinterpret_cast<const float4*>(cur) + idx);
    float4* res4 = reinterpret_cast<float4*>(residual) + ((size_t)t * 4) * dim4 + d4;
    const float4 r0 = res4[0 * dim4];
    const float4 r1 = res4[1 * dim4];
    const float4 r2 = res4[2 * dim4];
    const float4 r3 = res4[3 * dim4];

    const float* p = post + (size_t)t * 4;
    const float* cb = comb + (size_t)t * 16;
    #pragma unroll
    for (int dst = 0; dst < 4; ++dst) {
        const float pd = p[dst];
        const float c0 = cb[0 * 4 + dst];
        const float c1 = cb[1 * 4 + dst];
        const float c2 = cb[2 * 4 + dst];
        const float c3 = cb[3 * 4 + dst];
        float4 o;
        o.x = pd * c.x + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x;
        o.y = pd * c.y + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y;
        o.z = pd * c.z + c0 * r0.z + c1 * r1.z + c2 * r2.z + c3 * r3.z;
        o.w = pd * c.w + c0 * r0.w + c1 * r1.w + c2 * r2.w + c3 * r3.w;
        res4[dst * dim4] = o;
    }
}

__global__ void k_engram_apply(
    float* __restrict__ x,
    const float* __restrict__ kv_proj,
    const float* __restrict__ egate,
    int nt, int hc, int dim, float rms_eps
) {
    __shared__ float s_x[8], s_k[8], s_dot[8], s_gate;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= hc || t >= nt) return;

    float* xh = x + ((size_t)t * hc + h) * dim;
    const float* kh = kv_proj + ((size_t)t * (hc + 1) + h) * dim;
    const float* val = kv_proj + ((size_t)t * (hc + 1) + hc) * dim;
    const float* eg = egate + (size_t)h * dim;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;

    if ((dim & 3) == 0 && (dim >> 2) <= 5 * (int)blockDim.x) {
        const int dim4 = dim >> 2;
        float4* xh4 = reinterpret_cast<float4*>(xh);
        const float4* kh4 = reinterpret_cast<const float4*>(kh);
        const float4* val4 = reinterpret_cast<const float4*>(val);
        const float4* eg4 = reinterpret_cast<const float4*>(eg);

        float4 cached_x[5];
        float sx = 0.0f, sk = 0.0f, sdot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int d = threadIdx.x + k * blockDim.x;
            if (d < dim4) {
                const float4 xv = xh4[d];
                const float4 kv = __ldg(kh4 + d);
                const float4 ev = __ldg(eg4 + d);
                cached_x[k] = xv;
                sx   += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                sk   += kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
                sdot += xv.x * kv.x * ev.x + xv.y * kv.y * ev.y + xv.z * kv.z * ev.z + xv.w * kv.w * ev.w;
            }
        }
        sx = warp_reduce_sum(sx);
        sk = warp_reduce_sum(sk);
        sdot = warp_reduce_sum(sdot);
        if (lane == 0) {
            s_x[warp] = sx;
            s_k[warp] = sk;
            s_dot[warp] = sdot;
        }
        __syncthreads();
        if (warp == 0) {
            float vx = warp_reduce_sum(lane < nw ? s_x[lane] : 0.0f);
            float vk = warp_reduce_sum(lane < nw ? s_k[lane] : 0.0f);
            float vd = warp_reduce_sum(lane < nw ? s_dot[lane] : 0.0f);
            if (lane == 0) {
                const float inv_x = rsqrtf(vx / (float)dim + rms_eps);
                const float inv_k = rsqrtf(vk / (float)dim + rms_eps);
                const float dot = vd * inv_x * inv_k / sqrtf((float)dim);
                const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
                const float signed_mag = (dot < 0.0f) ? -mag : mag;
                s_gate = 1.0f / (1.0f + expf(-signed_mag));
            }
        }
        __syncthreads();
        const float gate = s_gate;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int d = threadIdx.x + k * blockDim.x;
            if (d < dim4) {
                const float4 xv = cached_x[k];
                const float4 vv = __ldg(val4 + d);
                xh4[d] = make_float4(xv.x + vv.x * gate, xv.y + vv.y * gate, xv.z + vv.z * gate, xv.w + vv.w * gate);
            }
        }
        return;
    }

    float sx = 0.0f, sk = 0.0f, sdot = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float xv = xh[d];
        const float kv = kh[d];
        sx += xv * xv;
        sk += kv * kv;
        sdot += xv * kv * eg[d];
    }
    sx = warp_reduce_sum(sx);
    sk = warp_reduce_sum(sk);
    sdot = warp_reduce_sum(sdot);
    if (lane == 0) {
        s_x[warp] = sx;
        s_k[warp] = sk;
        s_dot[warp] = sdot;
    }
    __syncthreads();

    if (warp == 0) {
        float vx = warp_reduce_sum(lane < nw ? s_x[lane] : 0.0f);
        float vk = warp_reduce_sum(lane < nw ? s_k[lane] : 0.0f);
        float vd = warp_reduce_sum(lane < nw ? s_dot[lane] : 0.0f);
        if (lane == 0) {
            const float inv_x = rsqrtf(vx / (float)dim + rms_eps);
            const float inv_k = rsqrtf(vk / (float)dim + rms_eps);
            const float dot = vd * inv_x * inv_k / sqrtf((float)dim);
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            const float signed_mag = (dot < 0.0f) ? -mag : mag;
            s_gate = 1.0f / (1.0f + expf(-signed_mag));
        }
    }
    __syncthreads();
    const float gate = s_gate;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        xh[d] += val[d] * gate;
    }
}

__global__ void k_swiglu_clamp(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n, float limit
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float silu = fminf(g / (1.0f + expf(-g)), limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    out[i] = silu * u;
}

__global__ void k_swiglu_clamp_f16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__ out,
    int n, float limit
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = i4 << 2;
    if (base + 3 < n) {
        const float4 g = __ldg(reinterpret_cast<const float4*>(gate) + i4);
        const float4 u = __ldg(reinterpret_cast<const float4*>(up) + i4);
        const float r0 = fminf(g.x / (1.0f + expf(-g.x)), limit) * fminf(fmaxf(u.x, -limit), limit);
        const float r1 = fminf(g.y / (1.0f + expf(-g.y)), limit) * fminf(fmaxf(u.y, -limit), limit);
        const float r2 = fminf(g.z / (1.0f + expf(-g.z)), limit) * fminf(fmaxf(u.z, -limit), limit);
        const float r3 = fminf(g.w / (1.0f + expf(-g.w)), limit) * fminf(fmaxf(u.w, -limit), limit);
        const __half2 h01 = __floats2half2_rn(r0, r1);
        const __half2 h23 = __floats2half2_rn(r2, r3);
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h01);
        pack.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(out)[i4] = pack;
    } else {
        for (int i = base; i < n && i < base + 4; ++i) {
            const float g = gate[i];
            const float silu = fminf(g / (1.0f + expf(-g)), limit);
            const float u = fminf(fmaxf(up[i], -limit), limit);
            out[i] = __float2half(silu * u);
        }
    }
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_scale_inplace(float* __restrict__ dst, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= s;
}

__global__ void k_moe_route(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int nt, int n_exp, int top_k, float w_scale
) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    if (t >= nt) return;

    const int n_e = min(n_exp, 512);
    const int tk = min(top_k, 32);
    const float* row = logits + (size_t)t * (size_t)n_exp;
    __shared__ float s_probs[512];
    __shared__ float s_sel[512];
    __shared__ uint32_t s_ids[32];
    __shared__ float s_wts[32];

    for (int e = lane; e < n_e; e += 32) {
        const float lv = row[e];
        const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
        const float pr = sqrtf(sp);
        s_probs[e] = pr;
        s_sel[e] = pr + ((bias != nullptr) ? bias[e] : 0.0f);
    }
    __syncthreads();

    float w_sum = 0.0f;
    for (int k = 0; k < tk; ++k) {
        float best_v = -3.402823466e+38f;
        int best_e = 0x7fffffff;
        for (int e = lane; e < n_e; e += 32) {
            const float v = s_sel[e];
            if (v > best_v) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        __syncthreads();
        if (lane == 0) {
            const int safe_e = ((unsigned)best_e < (unsigned)n_e) ? best_e : 0;
            s_sel[safe_e] = -3.402823466e+38f;
            s_ids[k] = (uint32_t)safe_e;
            const float pr = s_probs[safe_e];
            s_wts[k] = pr;
            w_sum += pr;
        }
        __syncthreads();
    }
    if (lane == 0) {
        const float denom = w_sum + 1e-20f;
        for (int k = 0; k < tk; ++k) {
            out_ids[(size_t)t * (size_t)top_k + (size_t)k] = s_ids[k];
            out_weights[(size_t)t * (size_t)top_k + (size_t)k] = (s_wts[k] / denom) * w_scale;
        }
    }
}

__global__ void k_moe_route_fast(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int nt, int n_exp, int top_k, float w_scale
) {
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tk = min(top_k, 32);

    const float* row = logits + (size_t)t * (size_t)n_exp;
    float pr[4], sel[4];
    int eidx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = tid + i * 128;
        eidx[i] = e;
        if (e < n_exp) {
            const float lv = __ldg(row + e);
            const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
            const float p = sqrtf(sp);
            pr[i] = p;
            sel[i] = p + ((bias != nullptr) ? __ldg(bias + e) : 0.0f);
        } else {
            pr[i] = 0.0f;
            sel[i] = -3.402823466e+38f;
        }
    }

    __shared__ float s_wv[4];
    __shared__ int s_we[4];
    __shared__ float s_wp[4];
    __shared__ int s_best_e;
    __shared__ uint32_t s_ids[32];
    __shared__ float s_wts[32];

    float w_sum = 0.0f;
    for (int k = 0; k < tk; ++k) {
        float best_v = sel[0];
        int best_e = eidx[0];
        float best_p = pr[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (sel[i] > best_v) {
                best_v = sel[i];
                best_e = eidx[i];
                best_p = pr[i];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float op = __shfl_xor_sync(0xffffffffu, best_p, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
                best_p = op;
            }
        }
        if (lane == 0) {
            s_wv[warp] = best_v;
            s_we[warp] = best_e;
            s_wp[warp] = best_p;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0];
            int ge = s_we[0];
            float gp = s_wp[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_we[w] < ge)) {
                    gv = s_wv[w];
                    ge = s_we[w];
                    gp = s_wp[w];
                }
            }
            const int safe_ge = ((unsigned)ge < (unsigned)n_exp) ? ge : 0;
            s_best_e = safe_ge;
            s_ids[k] = (uint32_t)safe_ge;
            s_wts[k] = gp;
            w_sum += gp;
        }
        __syncthreads();
        const int picked = s_best_e;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (eidx[i] == picked) sel[i] = -3.402823466e+38f;
        }
    }
    if (tid == 0) {
        const float denom = w_sum + 1e-20f;
        for (int k = 0; k < tk; ++k) {
            out_ids[(size_t)t * (size_t)top_k + (size_t)k] = s_ids[k];
            out_weights[(size_t)t * (size_t)top_k + (size_t)k] = (s_wts[k] / denom) * w_scale;
        }
    }
}

}

template <int EPL, bool STEER>
__device__ __forceinline__ void moe_route_warp_impl(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    int steer_in_logit_space,
    float* __restrict__ warp_probs,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int row, int n_exp, int top_k, float w_scale
) {
    const int lane = (int)threadIdx.x & 31;
    const float* lg = logits + (size_t)row * (size_t)n_exp;
    const float ss = (STEER && steer_bias != nullptr && row_steer_scales != nullptr)
        ? __ldg(row_steer_scales + row)
        : 0.0f;
    float sel[EPL];
    #pragma unroll
    for (int i = 0; i < EPL; ++i) {
        const int e = i * 32 + lane;
        if (e < n_exp) {
            const float lv_raw = __ldg(lg + e);
            const float sb = (STEER && ss != 0.0f) ? (ss * __ldg(steer_bias + e)) : 0.0f;
            const float lv = (STEER && ss != 0.0f && steer_in_logit_space != 0) ? (lv_raw + sb) : lv_raw;
            const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
            const float p = sqrtf(sp);
            warp_probs[e] = p;
            const float base_sel = p + ((bias != nullptr) ? __ldg(bias + e) : 0.0f);
            sel[i] = (STEER && ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
        } else {
            sel[i] = -3.402823466e+38f;
        }
    }

    uint32_t my_id = 0u;
    float my_p = 0.0f;
    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -3.402823466e+38f;
        int best_e = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < EPL; ++i) {
            const int e = i * 32 + lane;
            if (e < n_exp && (sel[i] > best_v || (sel[i] == best_v && e < best_e))) {
                best_v = sel[i];
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int oe = __shfl_down_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        const int win_e = __shfl_sync(0xffffffffu, best_e, 0);
        const int safe_e = ((unsigned)win_e < (unsigned)n_exp) ? win_e : 0;
        const int owner_lane = safe_e & 31;
        const float own_p = (lane == owner_lane) ? warp_probs[safe_e] : 0.0f;
        const float win_p = __shfl_sync(0xffffffffu, own_p, owner_lane);
        w_sum += win_p;
        if (lane == k) {
            my_id = (uint32_t)safe_e;
            my_p = win_p;
        }
        #pragma unroll
        for (int i = 0; i < EPL; ++i) {
            if (i * 32 + lane == safe_e) {
                sel[i] = -3.402823466e+38f;
            }
        }
    }
    if (lane < top_k) {
        const float denom = w_sum + 1e-20f;
        out_ids[(size_t)row * (size_t)top_k + (size_t)lane] = my_id;
        out_weights[(size_t)row * (size_t)top_k + (size_t)lane] = (my_p / denom) * w_scale;
    }
}

template<int EPL>
__device__ __forceinline__ void moe_route_warp_ddio_impl(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    int steer_in_logit_space,
    float* warp_probs,
    uint32_t* __restrict__ dev_out_ids,
    float* __restrict__ dev_out_weights,
    uint32_t* __restrict__ mb_out_ids,
    float* __restrict__ mb_out_weights,
    int row, int n_exp, int top_k, float w_scale
) {
    const int lane = (int)threadIdx.x & 31;
    const float* lg = logits + (size_t)row * (size_t)n_exp;
    const float ss = (steer_bias != nullptr && row_steer_scales != nullptr)
        ? __ldg(row_steer_scales + row)
        : 0.0f;
    float sel[EPL];
    #pragma unroll
    for (int i = 0; i < EPL; ++i) {
        const int e = i * 32 + lane;
        if (e < n_exp) {
            const float lv_raw = __ldg(lg + e);
            const float sb = (ss != 0.0f) ? (ss * __ldg(steer_bias + e)) : 0.0f;
            const float lv = (ss != 0.0f && steer_in_logit_space != 0) ? (lv_raw + sb) : lv_raw;
            const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
            const float p = sqrtf(sp);
            warp_probs[e] = p;
            const float base_sel = p + ((bias != nullptr) ? __ldg(bias + e) : 0.0f);
            sel[i] = (ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
        } else {
            sel[i] = -3.402823466e+38f;
        }
    }

    uint32_t my_id = 0u;
    float my_p = 0.0f;
    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -3.402823466e+38f;
        int best_e = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < EPL; ++i) {
            const int e = i * 32 + lane;
            if (e < n_exp && (sel[i] > best_v || (sel[i] == best_v && e < best_e))) {
                best_v = sel[i];
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int oe = __shfl_down_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        const int win_e = __shfl_sync(0xffffffffu, best_e, 0);
        const int safe_e = ((unsigned)win_e < (unsigned)n_exp) ? win_e : 0;
        const int owner_lane = safe_e & 31;
        const float own_p = (lane == owner_lane) ? warp_probs[safe_e] : 0.0f;
        const float win_p = __shfl_sync(0xffffffffu, own_p, owner_lane);
        w_sum += win_p;
        if (lane == k) {
            my_id = (uint32_t)safe_e;
            my_p = win_p;
        }
        #pragma unroll
        for (int i = 0; i < EPL; ++i) {
            if (i * 32 + lane == safe_e) {
                sel[i] = -3.402823466e+38f;
            }
        }
    }
    if (lane < top_k) {
        const float denom = w_sum + 1e-20f;
        const float wt = (my_p / denom) * w_scale;
        const size_t idx = (size_t)row * (size_t)top_k + (size_t)lane;
        if (dev_out_ids != nullptr) dev_out_ids[idx] = my_id;
        if (dev_out_weights != nullptr) dev_out_weights[idx] = wt;
        if (mb_out_ids != nullptr) mb_out_ids[idx] = my_id;
        if (mb_out_weights != nullptr) mb_out_weights[idx] = wt;
    }
}

extern "C" {

__global__ void __launch_bounds__(128) k_moe_route_warp_ddio(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    const float* __restrict__ cur_f32,
    uint32_t* __restrict__ dev_out_ids,
    float* __restrict__ dev_out_weights,
    uint32_t* __restrict__ mb_out_ids,
    float* __restrict__ mb_out_weights,
    float* __restrict__ mb_cur_f32,
    uint64_t* __restrict__ d_seq_counter,
    uint64_t* __restrict__ d_mailbox_seq,
    int nt, int n_exp, int top_k, int cur_len, float w_scale, int steer_in_logit_space
) {
    __shared__ float s_probs[4][512];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    if (warp < 4) {
        float* wp = &s_probs[warp][0];
        for (int row = warp; row < nt; row += 4) {
            if (n_exp <= 384) {
                moe_route_warp_ddio_impl<12>(
                    logits, bias, steer_bias, row_steer_scales, steer_in_logit_space, wp,
                    dev_out_ids, dev_out_weights, mb_out_ids, mb_out_weights,
                    row, n_exp, top_k, w_scale
                );
            } else {
                moe_route_warp_ddio_impl<16>(
                    logits, bias, steer_bias, row_steer_scales, steer_in_logit_space, wp,
                    dev_out_ids, dev_out_weights, mb_out_ids, mb_out_weights,
                    row, n_exp, top_k, w_scale
                );
            }
        }
    }
    if (cur_f32 != nullptr && mb_cur_f32 != nullptr && cur_len > 0) {
        const bool vec4_ok = ((cur_len & 3) == 0)
            && ((((uintptr_t)cur_f32 | (uintptr_t)mb_cur_f32) & 15u) == 0u);
        if (vec4_ok) {
            const int n4 = cur_len >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(cur_f32);
            float4* d4 = reinterpret_cast<float4*>(mb_cur_f32);
            #pragma unroll 1
            for (int i = tid; i < n4; i += 128) {
                d4[i] = __ldg(s4 + i);
            }
        } else {
            #pragma unroll 1
            for (int i = tid; i < cur_len; i += 128) {
                mb_cur_f32[i] = __ldg(cur_f32 + i);
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && d_mailbox_seq != nullptr) {
        const uint64_t next_seq = (d_seq_counter != nullptr) ? ((*d_seq_counter) + 1ull) : 1ull;
        if (d_seq_counter != nullptr) {
            *d_seq_counter = next_seq;
        }
        uint64_t gaddr;
        asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(gaddr) : "l"((uint64_t)(uintptr_t)d_mailbox_seq));
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(gaddr), "l"(next_seq) : "memory");
    }
}

__global__ void __launch_bounds__(128) k_moe_route_warp(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int nt, int n_exp, int top_k, float w_scale
) {
    __shared__ float s_probs[4][512];
    const int warp = (int)threadIdx.x >> 5;
    const int row = (int)blockIdx.x * ((int)blockDim.x >> 5) + warp;
    if (row >= nt || warp >= 4) return;
    float* wp = &s_probs[warp][0];
    if (n_exp <= 384) {
        moe_route_warp_impl<12, false>(logits, bias, nullptr, nullptr, 0, wp, out_ids, out_weights, row, n_exp, top_k, w_scale);
    } else {
        moe_route_warp_impl<16, false>(logits, bias, nullptr, nullptr, 0, wp, out_ids, out_weights, row, n_exp, top_k, w_scale);
    }
}

__global__ void __launch_bounds__(128) k_moe_route_warp_steer(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int nt, int n_exp, int top_k, float w_scale, int steer_in_logit_space
) {
    __shared__ float s_probs[4][512];
    const int warp = (int)threadIdx.x >> 5;
    const int row = (int)blockIdx.x * ((int)blockDim.x >> 5) + warp;
    if (row >= nt || warp >= 4) return;
    float* wp = &s_probs[warp][0];
    if (n_exp <= 384) {
        moe_route_warp_impl<12, true>(logits, bias, steer_bias, row_steer_scales, steer_in_logit_space, wp, out_ids, out_weights, row, n_exp, top_k, w_scale);
    } else {
        moe_route_warp_impl<16, true>(logits, bias, steer_bias, row_steer_scales, steer_in_logit_space, wp, out_ids, out_weights, row, n_exp, top_k, w_scale);
    }
}

__global__ void k_moe_route_steer(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int nt, int n_exp, int top_k, float w_scale, int steer_in_logit_space
) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    if (t >= nt) return;

    const int n_e = min(n_exp, 512);
    const int tk = min(top_k, 32);
    const float* row = logits + (size_t)t * (size_t)n_exp;
    const float ss = (steer_bias != nullptr && row_steer_scales != nullptr)
        ? __ldg(row_steer_scales + t)
        : 0.0f;
    __shared__ float s_probs[512];
    __shared__ float s_sel[512];
    __shared__ uint32_t s_ids[32];
    __shared__ float s_wts[32];

    for (int e = lane; e < n_e; e += 32) {
        const float lv_raw = row[e];
        const float sb = (ss != 0.0f) ? (ss * __ldg(steer_bias + e)) : 0.0f;
        const float lv = (ss != 0.0f && steer_in_logit_space != 0) ? (lv_raw + sb) : lv_raw;
        const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
        const float pr = sqrtf(sp);
        s_probs[e] = pr;
        const float base_sel = pr + ((bias != nullptr) ? bias[e] : 0.0f);
        s_sel[e] = (ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
    }
    __syncthreads();

    float w_sum = 0.0f;
    for (int k = 0; k < tk; ++k) {
        float best_v = -3.402823466e+38f;
        int best_e = 0x7fffffff;
        for (int e = lane; e < n_e; e += 32) {
            const float v = s_sel[e];
            if (v > best_v) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        __syncthreads();
        if (lane == 0) {
            const int safe_e = ((unsigned)best_e < (unsigned)n_e) ? best_e : 0;
            s_sel[safe_e] = -3.402823466e+38f;
            s_ids[k] = (uint32_t)safe_e;
            const float pr = s_probs[safe_e];
            s_wts[k] = pr;
            w_sum += pr;
        }
        __syncthreads();
    }
    if (lane == 0) {
        const float denom = w_sum + 1e-20f;
        for (int k = 0; k < tk; ++k) {
            out_ids[(size_t)t * (size_t)top_k + (size_t)k] = s_ids[k];
            out_weights[(size_t)t * (size_t)top_k + (size_t)k] = (s_wts[k] / denom) * w_scale;
        }
    }
}

__global__ void k_moe_route_fast_steer(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ steer_bias,
    const float* __restrict__ row_steer_scales,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int nt, int n_exp, int top_k, float w_scale, int steer_in_logit_space
) {
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tk = min(top_k, 32);
    const float ss = (steer_bias != nullptr && row_steer_scales != nullptr)
        ? __ldg(row_steer_scales + t)
        : 0.0f;

    const float* row = logits + (size_t)t * (size_t)n_exp;
    float pr[4], sel[4];
    int eidx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = tid + i * 128;
        eidx[i] = e;
        if (e < n_exp) {
            const float lv_raw = __ldg(row + e);
            const float sb = (ss != 0.0f) ? (ss * __ldg(steer_bias + e)) : 0.0f;
            const float lv = (ss != 0.0f && steer_in_logit_space != 0) ? (lv_raw + sb) : lv_raw;
            const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
            const float p = sqrtf(sp);
            pr[i] = p;
            const float base_sel = p + ((bias != nullptr) ? __ldg(bias + e) : 0.0f);
            sel[i] = (ss != 0.0f && steer_in_logit_space == 0) ? (base_sel + sb) : base_sel;
        } else {
            pr[i] = 0.0f;
            sel[i] = -3.402823466e+38f;
        }
    }

    __shared__ float s_wv[4];
    __shared__ int s_we[4];
    __shared__ float s_wp[4];
    __shared__ int s_best_e;
    __shared__ uint32_t s_ids[32];
    __shared__ float s_wts[32];

    float w_sum = 0.0f;
    for (int k = 0; k < tk; ++k) {
        float best_v = sel[0];
        int best_e = eidx[0];
        float best_p = pr[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (sel[i] > best_v) {
                best_v = sel[i];
                best_e = eidx[i];
                best_p = pr[i];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float op = __shfl_xor_sync(0xffffffffu, best_p, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
                best_p = op;
            }
        }
        if (lane == 0) {
            s_wv[warp] = best_v;
            s_we[warp] = best_e;
            s_wp[warp] = best_p;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0];
            int ge = s_we[0];
            float gp = s_wp[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_we[w] < ge)) {
                    gv = s_wv[w];
                    ge = s_we[w];
                    gp = s_wp[w];
                }
            }
            const int safe_ge = ((unsigned)ge < (unsigned)n_exp) ? ge : 0;
            s_best_e = safe_ge;
            s_ids[k] = (uint32_t)safe_ge;
            s_wts[k] = gp;
            w_sum += gp;
        }
        __syncthreads();
        const int picked = s_best_e;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (eidx[i] == picked) sel[i] = -3.402823466e+38f;
        }
    }
    if (tid == 0) {
        const float denom = w_sum + 1e-20f;
        for (int k = 0; k < tk; ++k) {
            out_ids[(size_t)t * (size_t)top_k + (size_t)k] = s_ids[k];
            out_weights[(size_t)t * (size_t)top_k + (size_t)k] = (s_wts[k] / denom) * w_scale;
        }
    }
}

__global__ void k_dsv41_add_cassette_bias_f32(
    float* __restrict__ logits,
    const float* __restrict__ unit_bias,
    const float* __restrict__ row_betas,
    int nt, int n_exp
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int total = nt * n_exp;
    if (idx >= total) return;
    const int row = idx / n_exp;
    const int e = idx - row * n_exp;
    const float beta = __ldg(row_betas + row);
    if (beta != 0.0f) {
        const float ub = __ldg(unit_bias + e);
        if (ub != 0.0f) {
            float delta = ub * beta;
            if (delta < -10000.0f) delta = -10000.0f;
            if (delta > 10000.0f) delta = 10000.0f;
            logits[idx] += delta;
        }
    }
}

}
