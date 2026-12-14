#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

struct __align__(4) glm53_block_q8_k {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, v, off);
        v = (other > v) ? other : v;
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t glm53_parity_sign8(uint32_t s7) {
    return s7 | (((uint32_t)__popc(s7) & 1u) << 7);
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ int pack_4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    uint32_t u = ((uint32_t)(uint8_t)a)
        | (((uint32_t)(uint8_t)b) << 8)
        | (((uint32_t)(uint8_t)c) << 16)
        | (((uint32_t)(uint8_t)d) << 24);
    return (int)u;
}

extern "C" {

__global__ void k_glm53_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ float s_warp[32];
    __shared__ float s_inv;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int vec_ok = ((n & 3) == 0)
        && ((((uintptr_t)x | (uintptr_t)w | (uintptr_t)out) & 15u) == 0u);

    float local_sq = 0.0f;
    if (vec_ok) {
        const int n4 = n >> 2;
        const float4* x4 = (const float4*)x;
        for (int i = tid; i < n4; i += (int)blockDim.x) {
            const float4 v = __ldg(x4 + i);
            local_sq = fmaf(v.x, v.x, local_sq);
            local_sq = fmaf(v.y, v.y, local_sq);
            local_sq = fmaf(v.z, v.z, local_sq);
            local_sq = fmaf(v.w, v.w, local_sq);
        }
    } else {
        for (int i = tid; i < n; i += (int)blockDim.x) {
            const float v = __ldg(x + i);
            local_sq = fmaf(v, v, local_sq);
        }
    }
    local_sq = warp_reduce_sum_f32(local_sq);
    if (lane == 0) {
        s_warp[wid] = local_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)n) + eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if (vec_ok) {
        const int n4 = n >> 2;
        const float4* x4 = (const float4*)x;
        const float4* w4 = (const float4*)w;
        float4* o4 = (float4*)out;
        for (int i = tid; i < n4; i += (int)blockDim.x) {
            const float4 xv = __ldg(x4 + i);
            const float4 wv = __ldg(w4 + i);
            float4 ov;
            ov.x = xv.x * inv * wv.x;
            ov.y = xv.y * inv * wv.y;
            ov.z = xv.z * inv * wv.z;
            ov.w = xv.w * inv * wv.w;
            o4[i] = ov;
        }
    } else {
        for (int i = tid; i < n; i += (int)blockDim.x) {
            out[i] = __ldg(x + i) * inv * __ldg(w + i);
        }
    }
}

__global__ void k_glm53_layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ double s_warp[32];
    __shared__ double s_mean;
    __shared__ double s_inv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;

    double local_sum = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        local_sum += (double)x[i];
    }
    local_sum = warp_reduce_sum_f64(local_sum);
    if (lane == 0) {
        s_warp[wid] = local_sum;
    }
    __syncthreads();

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_mean = tot / (double)n;
        }
    }
    __syncthreads();

    const double mean = s_mean;
    double local_var = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        double d = (double)x[i] - mean;
        local_var += d * d;
    }
    local_var = warp_reduce_sum_f64(local_var);
    if (lane == 0) {
        s_warp[wid] = local_var;
    }
    __syncthreads();

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_inv = rsqrt((tot / (double)n) + (double)eps);
        }
    }
    __syncthreads();

    const double inv = s_inv;
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = (float)((((double)x[i] - mean) * inv) * (double)w[i] + (double)b[i]);
    }
}

__global__ void k_glm53_swiglu_clamp_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n,
    float limit
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    double g = (double)gate[idx];
    double u = (double)up[idx];
    if (limit > 1e-6f) {
        const double lim = (double)limit;
        if (g > lim) {
            g = lim;
        }
        if (u > lim) {
            u = lim;
        } else if (u < -lim) {
            u = -lim;
        }
    }
    const double sg = g / (1.0 + exp(-g));
    out[idx] = (float)(sg * u);
}

__global__ void k_glm53_kda_step_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ f_plus_dt,
    const float* __restrict__ ssm_a,
    const float* __restrict__ beta,
    const float* __restrict__ g2,
    const float* __restrict__ o_norm,
    float* __restrict__ s_mat,
    float* __restrict__ out,
    int n_heads,
    int s,
    float gate_lower_bound,
    float rms_eps,
    float l2_eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_decay[128];
    __shared__ float s_out[128];
    __shared__ double s_warp[32];

    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (h >= n_heads || s > 128) {
        return;
    }
    const int lane = j & 31;
    const int wid = j >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    const int base = h * s;

    float qv = (j < s) ? q_in[base + j] : 0.0f;
    float kv = (j < s) ? k_in[base + j] : 0.0f;
    if (j < s) {
        s_v[j] = v_in[base + j];
        const double fv = (double)f_plus_dt[base + j];
        const double ah = (double)ssm_a[h];
        double log_g;
        if (isfinite(gate_lower_bound)) {
            const double sig = 1.0 / (1.0 + exp(ah * fv));
            log_g = (double)gate_lower_bound * sig;
        } else {
            const double sp = (fv > 20.0) ? fv : log(1.0 + exp(fv));
            log_g = ah * sp;
        }
        s_decay[j] = (float)exp(log_g);
    }

    double q_sq = warp_reduce_sum_f64((double)qv * (double)qv);
    if (lane == 0) {
        s_warp[wid] = q_sq;
    }
    __syncthreads();
    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_warp[0] = rsqrt(tot + (double)l2_eps);
        }
    }
    __syncthreads();
    if (j < s) {
        s_q[j] = (float)((double)qv * s_warp[0]);
    }
    __syncthreads();

    double k_sq = warp_reduce_sum_f64((double)kv * (double)kv);
    if (lane == 0) {
        s_warp[wid] = k_sq;
    }
    __syncthreads();
    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_warp[0] = rsqrt(tot + (double)l2_eps);
        }
    }
    __syncthreads();
    if (j < s) {
        s_k[j] = (float)((double)kv * s_warp[0]);
    }
    __syncthreads();

    float* sm = s_mat + (size_t)h * (size_t)s * (size_t)s;
    double oj = 0.0;
    if (j < s) {
        double sk = 0.0;
        for (int i = 0; i < s; ++i) {
            double val = (double)sm[i * s + j] * (double)s_decay[i];
            sm[i * s + j] = (float)val;
            sk += val * (double)s_k[i];
        }
        const double delta = ((double)s_v[j] - sk) * (double)beta[h];
        for (int i = 0; i < s; ++i) {
            double val = (double)sm[i * s + j] + (double)s_k[i] * delta;
            sm[i * s + j] = (float)val;
            oj += val * (double)s_q[i];
        }
        s_out[j] = (float)(oj * rsqrt((double)s));
    }
    __syncthreads();

    double o_sq = (j < s) ? ((double)s_out[j] * (double)s_out[j]) : 0.0;
    o_sq = warp_reduce_sum_f64(o_sq);
    if (lane == 0) {
        s_warp[wid] = o_sq;
    }
    __syncthreads();
    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_warp[0] = rsqrt((tot / (double)s) + (double)rms_eps);
        }
    }
    __syncthreads();

    if (j < s) {
        const double normed = (double)s_out[j] * s_warp[0] * (double)o_norm[j];
        const double gate = 1.0 / (1.0 + exp(-(double)g2[base + j]));
        out[base + j] = (float)(normed * gate);
    }
}

__global__ void k_glm53_mhc_sinkhorn_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_comb,
    int iters,
    float eps
) {
    __shared__ double s_c[16];
    const int tid = threadIdx.x;
    const int active = (tid < 16);
    const int src = tid >> 2;
    const int dst = tid & 3;
    const double eps64 = (double)eps;

    if (active) {
        s_c[tid] = (double)logits[tid];
    }
    __syncthreads();

    double e = 0.0;
    if (active) {
        double max_v = s_c[src * 4];
        for (int k = 1; k < 4; ++k) {
            double v = s_c[src * 4 + k];
            if (v > max_v) {
                max_v = v;
            }
        }
        e = exp(s_c[tid] - max_v);
    }
    __syncthreads();
    if (active) {
        s_c[tid] = e;
    }
    __syncthreads();

    double init_v = 0.0;
    if (active) {
        double rsum = s_c[src * 4] + s_c[src * 4 + 1] + s_c[src * 4 + 2] + s_c[src * 4 + 3];
        init_v = e / rsum + eps64;
    }
    __syncthreads();
    if (active) {
        s_c[tid] = init_v;
    }
    __syncthreads();

    double nv = 0.0;
    if (active) {
        double csum = eps64 + s_c[dst] + s_c[4 + dst] + s_c[8 + dst] + s_c[12 + dst];
        nv = s_c[tid] / csum;
    }
    __syncthreads();
    if (active) {
        s_c[tid] = nv;
    }
    __syncthreads();

    for (int it = 1; it < iters; ++it) {
        if (active) {
            double rs = eps64 + s_c[src * 4] + s_c[src * 4 + 1] + s_c[src * 4 + 2] + s_c[src * 4 + 3];
            nv = s_c[tid] / rs;
        }
        __syncthreads();
        if (active) {
            s_c[tid] = nv;
        }
        __syncthreads();

        if (active) {
            double cs = eps64 + s_c[dst] + s_c[4 + dst] + s_c[8 + dst] + s_c[12 + dst];
            nv = s_c[tid] / cs;
        }
        __syncthreads();
        if (active) {
            s_c[tid] = nv;
        }
        __syncthreads();
    }

    if (active) {
        out_comb[tid] = (float)s_c[tid];
    }
}

__global__ void k_glm53_kpool_compress_f32(
    const float* __restrict__ keys,
    const float* __restrict__ gates,
    const float* __restrict__ ape,
    float* __restrict__ pooled_k,
    int n_pools,
    int kpool,
    int head_dim
) {
    const int pool = blockIdx.x;
    const int d = threadIdx.x;
    if (pool >= n_pools || d >= head_dim) {
        return;
    }
    const int start_tok = pool * kpool;
    double max_l = -1.0e300;
    for (int p = 0; p < kpool; ++p) {
        const double v = (double)gates[(start_tok + p) * head_dim + d] + (double)ape[p * head_dim + d];
        if (v > max_l) {
            max_l = v;
        }
    }
    double sum_e = 0.0;
    for (int p = 0; p < kpool; ++p) {
        const double v = (double)gates[(start_tok + p) * head_dim + d] + (double)ape[p * head_dim + d];
        sum_e += exp(v - max_l);
    }
    const double inv = 1.0 / sum_e;
    double acc = 0.0;
    for (int p = 0; p < kpool; ++p) {
        const double v = (double)gates[(start_tok + p) * head_dim + d] + (double)ape[p * head_dim + d];
        const double w = exp(v - max_l) * inv;
        acc += w * (double)keys[(start_tok + p) * head_dim + d];
    }
    pooled_k[pool * head_dim + d] = (float)acc;
}

__global__ void k_glm53_indexer_score_f32(
    const float* __restrict__ q_idx,
    const float* __restrict__ k_items,
    const float* __restrict__ weights_proj,
    float* __restrict__ scores,
    int n_items,
    int n_heads,
    int head_dim
) {
    __shared__ double s_warp[32];
    const int item = blockIdx.x;
    if (item >= n_items) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    const float* ki = k_items + (size_t)item * (size_t)head_dim;
    const double scale = rsqrt((double)(n_heads * head_dim));

    double local_s = 0.0;
    for (int h = tid; h < n_heads; h += blockDim.x) {
        const float* qh = q_idx + (size_t)h * (size_t)head_dim;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            dot += (double)qh[d] * (double)ki[d];
        }
        if (dot > 0.0) {
            local_s += dot * (double)weights_proj[h] * scale;
        }
    }
    local_s = warp_reduce_sum_f64(local_s);
    if (lane == 0) {
        s_warp[wid] = local_s;
    }
    __syncthreads();

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            scores[item] = (float)tot;
        }
    }
}

__global__ void k_glm53_mla_rope_interleaved_f32(
    float* __restrict__ x,
    int n_heads,
    int head_dim,
    int rope_dim,
    int pos,
    float rope_theta
) {
    const int h = blockIdx.x;
    const int pair = threadIdx.x;
    const int half = rope_dim >> 1;
    if (h >= n_heads || pair >= half) {
        return;
    }
    float* head = x + (size_t)h * (size_t)head_dim;
    const double freq = pow((double)rope_theta, -2.0 * (double)pair / (double)rope_dim);
    const double angle = (double)pos * freq;
    const double c = cos(angle);
    const double s = sin(angle);
    const int i0 = 2 * pair;
    const int i1 = i0 + 1;
    const double x0 = (double)head[i0];
    const double x1 = (double)head[i1];
    head[i0] = (float)(x0 * c - x1 * s);
    head[i1] = (float)(x0 * s + x1 * c);
}

__global__ void k_glm53_mla_absorbed_decode_f32(
    const float* __restrict__ q_abs,
    const float* __restrict__ q_pe,
    const float* __restrict__ kv_cache,
    const int* __restrict__ selected_pos,
    int n_selected,
    float* __restrict__ out_latent,
    int n_head,
    int kv_lora_rank,
    int qk_rope_head_dim,
    float kq_scale
) {
    __shared__ float s_warp[32];
    __shared__ float s_score;
    const int h = blockIdx.x;
    if (h >= n_head) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    const int kv_stride = kv_lora_rank + qk_rope_head_dim;
    const float* qa = q_abs + (size_t)h * (size_t)kv_lora_rank;
    const float* qp = q_pe + (size_t)h * (size_t)qk_rope_head_dim;
    float* oh = out_latent + (size_t)h * (size_t)kv_lora_rank;

    float max_s = -1.0e30f;
    for (int si = 0; si < n_selected; ++si) {
        const int t = selected_pos[si];
        const float* ent = kv_cache + (size_t)t * (size_t)kv_stride;
        float dot = 0.0f;
        for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
            dot += qa[r] * ent[r];
        }
        for (int r = tid; r < qk_rope_head_dim; r += blockDim.x) {
            dot += qp[r] * ent[kv_lora_rank + r];
        }
        dot = warp_reduce_sum_f32(dot);
        if (lane == 0) {
            s_warp[wid] = dot;
        }
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) {
                s_score = tot * kq_scale;
            }
        }
        __syncthreads();
        max_s = fmaxf(max_s, s_score);
    }

    for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
        oh[r] = 0.0f;
    }
    __syncthreads();

    float denom = 0.0f;
    for (int si = 0; si < n_selected; ++si) {
        const int t = selected_pos[si];
        const float* ent = kv_cache + (size_t)t * (size_t)kv_stride;
        float dot = 0.0f;
        for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
            dot += qa[r] * ent[r];
        }
        for (int r = tid; r < qk_rope_head_dim; r += blockDim.x) {
            dot += qp[r] * ent[kv_lora_rank + r];
        }
        dot = warp_reduce_sum_f32(dot);
        if (lane == 0) {
            s_warp[wid] = dot;
        }
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) {
                s_score = expf(tot * kq_scale - max_s);
            }
        }
        __syncthreads();
        const float w = s_score;
        denom += w;
        for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
            oh[r] += w * ent[r];
        }
    }

    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
        oh[r] *= inv_d;
    }
}

__global__ void k_glm53_iq3_s_dp4a_f32(
    const uint8_t* __restrict__ w_iq3s,
    const glm53_block_q8_k* __restrict__ y,
    const uint32_t* __restrict__ iq3s_grid,
    float* __restrict__ out,
    int out_rows,
    int in_cols
) {
    __shared__ float s_warp[32];
    const int row = blockIdx.x;
    if (row >= out_rows) {
        return;
    }
    const int nb = in_cols >> 8;
    const uint8_t* row_ptr = w_iq3s + (size_t)row * (size_t)(nb * 110);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;

    float sum = 0.0f;
    for (int b = tid; b < nb * 8; b += blockDim.x) {
        const int blk_idx = b >> 3;
        const int ib32 = b & 7;
        const uint8_t* blk = row_ptr + (size_t)blk_idx * 110;
        const glm53_block_q8_k* yb = y + blk_idx;
        const float d = __half2float(*reinterpret_cast<const half*>(blk)) * yb->d;
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* scales = blk + 106;
        const uint8_t s_nib = ((ib32 & 1) == 0) ? (scales[ib32 >> 1] & 0x0fu) : (scales[ib32 >> 1] >> 4);
        const int ls = 1 + 2 * (int)s_nib;
        const uint32_t qh_b = (uint32_t)qh[ib32];
        const int8_t* q8 = yb->qs + ib32 * 32;

        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = (uint32_t)qs[8 * ib32 + 2 * l] | ((qh_b << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = (uint32_t)qs[8 * ib32 + 2 * l + 1] | ((qh_b << (7 - 2 * l)) & 256u);
            const uint32_t g1 = iq3s_grid[idx1];
            const uint32_t g2 = iq3s_grid[idx2];
            const uint8_t sb = signs[4 * ib32 + l];
            int8_t w1_0 = (int8_t)((g1) & 0xffu);
            int8_t w1_1 = (int8_t)((g1 >> 8) & 0xffu);
            int8_t w1_2 = (int8_t)((g1 >> 16) & 0xffu);
            int8_t w1_3 = (int8_t)((g1 >> 24) & 0xffu);
            if (sb & 1u) w1_0 = -w1_0;
            if (sb & 2u) w1_1 = -w1_1;
            if (sb & 4u) w1_2 = -w1_2;
            if (sb & 8u) w1_3 = -w1_3;
            const int wp1 = pack_4_i8(w1_0, w1_1, w1_2, w1_3);
            const int qp1 = pack_4_i8(q8[l * 8 + 0], q8[l * 8 + 1], q8[l * 8 + 2], q8[l * 8 + 3]);
            sumi = __dp4a(wp1, qp1, sumi);

            int8_t w2_0 = (int8_t)((g2) & 0xffu);
            int8_t w2_1 = (int8_t)((g2 >> 8) & 0xffu);
            int8_t w2_2 = (int8_t)((g2 >> 16) & 0xffu);
            int8_t w2_3 = (int8_t)((g2 >> 24) & 0xffu);
            if (sb & 16u) w2_0 = -w2_0;
            if (sb & 32u) w2_1 = -w2_1;
            if (sb & 64u) w2_2 = -w2_2;
            if (sb & 128u) w2_3 = -w2_3;
            const int wp2 = pack_4_i8(w2_0, w2_1, w2_2, w2_3);
            const int qp2 = pack_4_i8(q8[l * 8 + 4], q8[l * 8 + 5], q8[l * 8 + 6], q8[l * 8 + 7]);
            sumi = __dp4a(wp2, qp2, sumi);
        }
        sum += d * (float)(sumi * ls);
    }

    sum = warp_reduce_sum_f32(sum);
    if (lane == 0) {
        s_warp[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            out[row] = tot;
        }
    }
}

__global__ void k_glm53_iq4_xs_dp4a_f32(
    const uint8_t* __restrict__ w_iq4xs,
    const glm53_block_q8_k* __restrict__ y,
    const int8_t* __restrict__ iq4nl_kvalues,
    float* __restrict__ out,
    int out_rows,
    int in_cols
) {
    __shared__ float s_warp[32];
    const int row = blockIdx.x;
    if (row >= out_rows) {
        return;
    }
    const int nb = in_cols >> 8;
    const uint8_t* row_ptr = w_iq4xs + (size_t)row * (size_t)(nb * 136);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;

    float sum = 0.0f;
    for (int b = tid; b < nb * 8; b += blockDim.x) {
        const int blk_idx = b >> 3;
        const int ib = b & 7;
        const uint8_t* blk = row_ptr + (size_t)blk_idx * 136;
        const glm53_block_q8_k* yb = y + blk_idx;
        const float d = __half2float(*reinterpret_cast<const half*>(blk)) * yb->d;
        const uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* q = blk + 8 + ib * 16;
        const uint16_t ls = (uint16_t)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0fu)
            | (((scales_h >> (2 * ib)) & 3u) << 4);
        const int sc = (int)ls - 32;
        const int8_t* q8 = yb->qs + ib * 32;

        int sumi = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int j0 = g * 4;
            const int wlo = pack_4_i8(
                iq4nl_kvalues[q[j0 + 0] & 0x0fu],
                iq4nl_kvalues[q[j0 + 1] & 0x0fu],
                iq4nl_kvalues[q[j0 + 2] & 0x0fu],
                iq4nl_kvalues[q[j0 + 3] & 0x0fu]
            );
            const int qlo = pack_4_i8(q8[j0 + 0], q8[j0 + 1], q8[j0 + 2], q8[j0 + 3]);
            sumi = __dp4a(wlo, qlo, sumi);

            const int whi = pack_4_i8(
                iq4nl_kvalues[q[j0 + 0] >> 4],
                iq4nl_kvalues[q[j0 + 1] >> 4],
                iq4nl_kvalues[q[j0 + 2] >> 4],
                iq4nl_kvalues[q[j0 + 3] >> 4]
            );
            const int qhi = pack_4_i8(q8[16 + j0 + 0], q8[16 + j0 + 1], q8[16 + j0 + 2], q8[16 + j0 + 3]);
            sumi = __dp4a(whi, qhi, sumi);
        }
        sum += d * (float)(sumi * sc);
    }

    sum = warp_reduce_sum_f32(sum);
    if (lane == 0) {
        s_warp[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            out[row] = tot;
        }
    }
}

__global__ void k_glm53_iq2_xxs_dp4a_f32(
    const uint8_t* __restrict__ w_iq2xxs,
    const glm53_block_q8_k* __restrict__ y,
    const uint64_t* __restrict__ iq2xxs_grid,
    float* __restrict__ out,
    int out_rows,
    int in_cols
) {
    __shared__ float s_warp[32];
    const int row = blockIdx.x;
    if (row >= out_rows) {
        return;
    }
    const int nb = in_cols >> 8;
    const uint8_t* row_ptr = w_iq2xxs + (size_t)row * (size_t)(nb * 66);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;

    float sum = 0.0f;
    for (int b = tid; b < nb * 8; b += blockDim.x) {
        const int blk_idx = b >> 3;
        const int ib32 = b & 7;
        const uint8_t* blk = row_ptr + (size_t)blk_idx * 66;
        const glm53_block_q8_k* yb = y + blk_idx;
        const float d = __half2float(*reinterpret_cast<const half*>(blk)) * yb->d * 0.125f;
        const uint8_t* sub = blk + 2 + ib32 * 8;
        const uint32_t aux0 = load_u32_unaligned(sub);
        const uint32_t aux1 = load_u32_unaligned(sub + 4);
        const int ls = (int)(2u * (aux1 >> 28) + 1u);
        const int8_t* q8 = yb->qs + ib32 * 32;

        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t gidx = (aux0 >> (8 * l)) & 0xffu;
            const uint64_t g64 = iq2xxs_grid[gidx];
            const uint32_t sb = glm53_parity_sign8((aux1 >> (7 * l)) & 127u);

            int8_t w0 = (int8_t)((g64) & 0xffu);
            int8_t w1 = (int8_t)((g64 >> 8) & 0xffu);
            int8_t w2 = (int8_t)((g64 >> 16) & 0xffu);
            int8_t w3 = (int8_t)((g64 >> 24) & 0xffu);
            if (sb & 1u) w0 = -w0;
            if (sb & 2u) w1 = -w1;
            if (sb & 4u) w2 = -w2;
            if (sb & 8u) w3 = -w3;
            sumi = __dp4a(
                pack_4_i8(w0, w1, w2, w3),
                pack_4_i8(q8[l * 8 + 0], q8[l * 8 + 1], q8[l * 8 + 2], q8[l * 8 + 3]),
                sumi
            );

            int8_t w4 = (int8_t)((g64 >> 32) & 0xffu);
            int8_t w5 = (int8_t)((g64 >> 40) & 0xffu);
            int8_t w6 = (int8_t)((g64 >> 48) & 0xffu);
            int8_t w7 = (int8_t)((g64 >> 56) & 0xffu);
            if (sb & 16u) w4 = -w4;
            if (sb & 32u) w5 = -w5;
            if (sb & 64u) w6 = -w6;
            if (sb & 128u) w7 = -w7;
            sumi = __dp4a(
                pack_4_i8(w4, w5, w6, w7),
                pack_4_i8(q8[l * 8 + 4], q8[l * 8 + 5], q8[l * 8 + 6], q8[l * 8 + 7]),
                sumi
            );
        }
        sum += d * (float)(sumi * ls);
    }

    sum = warp_reduce_sum_f32(sum);
    if (lane == 0) {
        s_warp[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            out[row] = tot;
        }
    }
}

__global__ void k_glm53_vec_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < n) {
        dst[idx] += src[idx];
    }
}

__global__ void k_glm53_vec_scale_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float scale,
    int n
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < n) {
        dst[idx] = fmaf(scale, src[idx], dst[idx]);
    }
}

__global__ void k_glm53_vcache_swiglu_scatter(
    const float* __restrict__ expert_outs,
    const float* __restrict__ weights,
    float* __restrict__ out,
    int k_hits,
    int n
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= n) {
        return;
    }
    float acc = out[idx];
    for (int e = 0; e < k_hits; ++e) {
        acc = fmaf(weights[e], expert_outs[(size_t)e * (size_t)n + (size_t)idx], acc);
    }
    out[idx] = acc;
}

__global__ void k_glm53_router_sigmoid_bias_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int n_expert,
    int top_k,
    int norm_topk_prob,
    float routed_scale,
    int* __restrict__ out_ids,
    float* __restrict__ out_weights
) {
    __shared__ float s_probs[256];
    __shared__ float s_wval[8];
    __shared__ int s_widx[8];
    __shared__ int s_picked[16];
    __shared__ int s_best;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    if (n_expert <= 0 || n_expert > 256 || top_k <= 0 || top_k > 16 || top_k > n_expert) {
        return;
    }
    int my_valid = (tid < n_expert) ? 1 : 0;
    float my_sel = -1.0e30f;
    if (my_valid) {
        const float p = 1.0f / (1.0f + expf(-__ldg(logits + tid)));
        s_probs[tid] = p;
        my_sel = (bias != nullptr) ? (p + __ldg(bias + tid)) : p;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float v = my_valid ? my_sel : -1.0e30f;
        int idx = my_valid ? tid : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int oidx = __shfl_down_sync(0xffffffffu, idx, off);
            if (oidx >= 0 && (idx < 0 || ov > v || (ov == v && oidx < idx))) {
                v = ov;
                idx = oidx;
            }
        }
        if (lane == 0) {
            s_wval[wid] = v;
            s_widx[wid] = idx;
        }
        __syncthreads();

        if (wid == 0) {
            float bv = (lane < n_warps) ? s_wval[lane] : -1.0e30f;
            int bidx = (lane < n_warps) ? s_widx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int oidx = __shfl_down_sync(0xffffffffu, bidx, off);
                if (oidx >= 0 && (bidx < 0 || ov > bv || (ov == bv && oidx < bidx))) {
                    bv = ov;
                    bidx = oidx;
                }
            }
            if (lane == 0) {
                const int best = (bidx >= 0) ? bidx : 0;
                s_picked[k] = best;
                s_best = best;
            }
        }
        __syncthreads();

        if (tid == s_best) {
            my_valid = 0;
        }
    }

    if (tid == 0) {
        double prob_sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            prob_sum += (double)s_probs[s_picked[k]];
        }
        const double scale = (norm_topk_prob != 0)
            ? ((double)routed_scale / (prob_sum + 1.0e-20))
            : (double)routed_scale;
        for (int k = 0; k < top_k; ++k) {
            const int eid = s_picked[k];
            out_ids[k] = eid;
            out_weights[k] = (float)((double)s_probs[eid] * scale);
        }
    }
}

__global__ void k_glm53_extract_q_pe_f32(
    const float* __restrict__ q_all,
    float* __restrict__ q_pe,
    int n_head,
    int qk_nope_dim,
    int rope_dim
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int total = n_head * rope_dim;
    if (idx >= total || rope_dim <= 0) {
        return;
    }
    const int h = idx / rope_dim;
    const int r = idx - h * rope_dim;
    const int stride = qk_nope_dim + rope_dim;
    q_pe[idx] = q_all[(size_t)h * (size_t)stride + (size_t)(qk_nope_dim + r)];
}

__global__ void k_glm53_mla_kv_q8_store(
    const float* __restrict__ kv_cmpr,
    const float* __restrict__ k_pe,
    int8_t* __restrict__ kv_q8_cache,
    float* __restrict__ kv_scales,
    float* __restrict__ k_pe_cache,
    int pos,
    int kv_lora_rank,
    int rope_dim
) {
    const int g = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int n_groups = kv_lora_rank >> 5;
    if (g >= n_groups || lane >= 32) {
        return;
    }
    const int c = (g << 5) + lane;
    const float v = kv_cmpr[c];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) {
        qi = 127;
    } else if (qi < -127) {
        qi = -127;
    }
    kv_q8_cache[(size_t)pos * (size_t)kv_lora_rank + (size_t)c] = (int8_t)qi;
    if (lane == 0) {
        kv_scales[(size_t)pos * (size_t)n_groups + (size_t)g] = scale;
    }
    if (g == 0) {
        for (int r = lane; r < rope_dim; r += 32) {
            k_pe_cache[(size_t)pos * (size_t)rope_dim + (size_t)r] = k_pe[r];
        }
    }
}

__global__ void k_glm53_mla_kv_q8_dequant_batch(
    const int8_t* __restrict__ kv_q8_cache,
    const float* __restrict__ kv_scales,
    const int* __restrict__ selected_pos,
    int n_selected,
    float* __restrict__ out_f32,
    int kv_lora_rank
) {
    const int si = (int)blockIdx.x;
    if (si >= n_selected) {
        return;
    }
    const int pos = selected_pos[si];
    const int n_groups = kv_lora_rank >> 5;
    const int8_t* q_src = kv_q8_cache + (size_t)pos * (size_t)kv_lora_rank;
    const float* s_src = kv_scales + (size_t)pos * (size_t)n_groups;
    float* dst = out_f32 + (size_t)si * (size_t)kv_lora_rank;
    for (int r = (int)threadIdx.x; r < kv_lora_rank; r += (int)blockDim.x) {
        dst[r] = (float)q_src[r] * s_src[r >> 5];
    }
}

__global__ void k_glm53_mla_q8_attn_decode(
    const float* __restrict__ q_abs,
    const float* __restrict__ q_pe,
    const int8_t* __restrict__ kv_q8_cache,
    const float* __restrict__ kv_scales,
    const float* __restrict__ k_pe_cache,
    const int* __restrict__ selected_pos,
    int n_selected,
    float* __restrict__ out_latent,
    int n_head,
    int kv_lora_rank,
    int rope_dim,
    float kq_scale
) {
    __shared__ float s_warp[32];
    __shared__ float s_score;
    const int h = (int)blockIdx.x;
    if (h >= n_head) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int n_groups = kv_lora_rank >> 5;
    const float* qa = q_abs + (size_t)h * (size_t)kv_lora_rank;
    const float* qp = q_pe + (size_t)h * (size_t)rope_dim;
    float* oh = out_latent + (size_t)h * (size_t)kv_lora_rank;

    float max_s = -1.0e30f;
    for (int si = 0; si < n_selected; ++si) {
        const int t = selected_pos[si];
        const int8_t* qent = kv_q8_cache + (size_t)t * (size_t)kv_lora_rank;
        const float* sent = kv_scales + (size_t)t * (size_t)n_groups;
        const float* kent = k_pe_cache + (size_t)t * (size_t)rope_dim;
        float dot = 0.0f;
        for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
            dot = fmaf(qa[r], (float)qent[r] * sent[r >> 5], dot);
        }
        for (int r = tid; r < rope_dim; r += (int)blockDim.x) {
            dot = fmaf(qp[r], kent[r], dot);
        }
        dot = warp_reduce_sum_f32(dot);
        if (lane == 0) {
            s_warp[wid] = dot;
        }
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) {
                s_score = tot * kq_scale;
            }
        }
        __syncthreads();
        max_s = fmaxf(max_s, s_score);
    }

    for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
        oh[r] = 0.0f;
    }
    __syncthreads();

    float denom = 0.0f;
    for (int si = 0; si < n_selected; ++si) {
        const int t = selected_pos[si];
        const int8_t* qent = kv_q8_cache + (size_t)t * (size_t)kv_lora_rank;
        const float* sent = kv_scales + (size_t)t * (size_t)n_groups;
        const float* kent = k_pe_cache + (size_t)t * (size_t)rope_dim;
        float dot = 0.0f;
        for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
            dot = fmaf(qa[r], (float)qent[r] * sent[r >> 5], dot);
        }
        for (int r = tid; r < rope_dim; r += (int)blockDim.x) {
            dot = fmaf(qp[r], kent[r], dot);
        }
        dot = warp_reduce_sum_f32(dot);
        if (lane == 0) {
            s_warp[wid] = dot;
        }
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) {
                s_score = expf(tot * kq_scale - max_s);
            }
        }
        __syncthreads();
        const float w = s_score;
        denom += w;
        for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
            oh[r] = fmaf(w, (float)qent[r] * sent[r >> 5], oh[r]);
        }
    }

    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
        oh[r] *= inv_d;
    }
}

__global__ void k_glm53_mla_expanded_attn_decode(
    const float* __restrict__ q_all,
    const float* __restrict__ q_pe,
    const float* __restrict__ sel_kv_expanded,
    const float* __restrict__ k_pe_cache,
    const int* __restrict__ selected_pos,
    int n_selected,
    float* __restrict__ out_concat,
    int n_head,
    int qk_nope_dim,
    int rope_dim,
    int v_head_dim,
    float kq_scale
) {
    __shared__ float s_warp[32];
    __shared__ float s_score;
    const int h = (int)blockIdx.x;
    if (h >= n_head) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int qk_stride = qk_nope_dim + rope_dim;
    const int kv_head_stride = qk_nope_dim + v_head_dim;
    const int kv_tok_stride = n_head * kv_head_stride;
    const float* qn = q_all + (size_t)h * (size_t)qk_stride;
    const float* qp = q_pe + (size_t)h * (size_t)rope_dim;
    float* oh = out_concat + (size_t)h * (size_t)v_head_dim;

    float max_s = -1.0e30f;
    for (int si = 0; si < n_selected; ++si) {
        const int t = selected_pos[si];
        const float* kn = sel_kv_expanded + (size_t)si * (size_t)kv_tok_stride + (size_t)h * (size_t)kv_head_stride;
        const float* kp = k_pe_cache + (size_t)t * (size_t)rope_dim;
        float dot = 0.0f;
        for (int r = tid; r < qk_nope_dim; r += (int)blockDim.x) {
            dot = fmaf(qn[r], kn[r], dot);
        }
        for (int r = tid; r < rope_dim; r += (int)blockDim.x) {
            dot = fmaf(qp[r], kp[r], dot);
        }
        dot = warp_reduce_sum_f32(dot);
        if (lane == 0) {
            s_warp[wid] = dot;
        }
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) {
                s_score = tot * kq_scale;
            }
        }
        __syncthreads();
        max_s = fmaxf(max_s, s_score);
    }

    for (int d = tid; d < v_head_dim; d += (int)blockDim.x) {
        oh[d] = 0.0f;
    }
    __syncthreads();

    float denom = 0.0f;
    for (int si = 0; si < n_selected; ++si) {
        const int t = selected_pos[si];
        const float* kn = sel_kv_expanded + (size_t)si * (size_t)kv_tok_stride + (size_t)h * (size_t)kv_head_stride;
        const float* vv = kn + qk_nope_dim;
        const float* kp = k_pe_cache + (size_t)t * (size_t)rope_dim;
        float dot = 0.0f;
        for (int r = tid; r < qk_nope_dim; r += (int)blockDim.x) {
            dot = fmaf(qn[r], kn[r], dot);
        }
        for (int r = tid; r < rope_dim; r += (int)blockDim.x) {
            dot = fmaf(qp[r], kp[r], dot);
        }
        dot = warp_reduce_sum_f32(dot);
        if (lane == 0) {
            s_warp[wid] = dot;
        }
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) {
                s_score = expf(tot * kq_scale - max_s);
            }
        }
        __syncthreads();
        const float w = s_score;
        denom += w;
        for (int d = tid; d < v_head_dim; d += (int)blockDim.x) {
            oh[d] = fmaf(w, vv[d], oh[d]);
        }
    }

    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int d = tid; d < v_head_dim; d += (int)blockDim.x) {
        oh[d] *= inv_d;
    }
}

__global__ void k_glm53_interleave_kv_split_f32(
    const float* __restrict__ k_nope,
    const float* __restrict__ v_val,
    float* __restrict__ dst_expanded,
    int n_head,
    int qk_nope_dim,
    int v_head_dim
) {
    const int head_stride = qk_nope_dim + v_head_dim;
    const int total = n_head * head_stride;
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int h = idx / head_stride;
    const int off = idx - h * head_stride;
    if (off < qk_nope_dim) {
        dst_expanded[idx] = k_nope[(size_t)h * (size_t)qk_nope_dim + (size_t)off];
    } else {
        dst_expanded[idx] = v_val[(size_t)h * (size_t)v_head_dim + (size_t)(off - qk_nope_dim)];
    }
}

__global__ void k_glm53_mla_kv_q8_f16kpe_store(
    const float* __restrict__ kv_cmpr,
    const float* __restrict__ k_pe,
    int8_t* __restrict__ kv_q8_cache,
    half* __restrict__ kv_scales_f16,
    half* __restrict__ k_pe_f16_cache,
    int pos,
    int kv_lora_rank,
    int rope_dim
) {
    const int g = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int n_groups = kv_lora_rank >> 5;
    if (g >= n_groups || lane >= 32) {
        return;
    }
    const int c = (g << 5) + lane;
    const float v = kv_cmpr[c];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) {
        qi = 127;
    } else if (qi < -127) {
        qi = -127;
    }
    kv_q8_cache[(size_t)pos * (size_t)kv_lora_rank + (size_t)c] = (int8_t)qi;
    if (lane == 0) {
        kv_scales_f16[(size_t)pos * (size_t)n_groups + (size_t)g] = __float2half_rn(scale);
    }
    if (g == 0) {
        for (int r = lane; r < rope_dim; r += 32) {
            k_pe_f16_cache[(size_t)pos * (size_t)rope_dim + (size_t)r] = __float2half_rn(k_pe[r]);
        }
    }
}

__global__ void k_glm53_idx_k_q8_store(
    const float* __restrict__ idx_k_in,
    int8_t* __restrict__ idx_k_q8_cache,
    half* __restrict__ idx_k_scales_f16,
    int pos,
    int head_dim
) {
    const int g = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int n_groups = head_dim >> 5;
    if (g >= n_groups || lane >= 32) {
        return;
    }
    const int c = (g << 5) + lane;
    const float v = idx_k_in[c];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) {
        qi = 127;
    } else if (qi < -127) {
        qi = -127;
    }
    idx_k_q8_cache[(size_t)pos * (size_t)head_dim + (size_t)c] = (int8_t)qi;
    if (lane == 0) {
        idx_k_scales_f16[(size_t)pos * (size_t)n_groups + (size_t)g] = __float2half_rn(scale);
    }
}

__global__ void k_glm53_indexer_score_q8(
    const float* __restrict__ q_idx,
    const int8_t* __restrict__ k_q8_items,
    const half* __restrict__ k_scales_f16,
    const float* __restrict__ weights_proj,
    float* __restrict__ scores,
    int n_items,
    int n_heads,
    int head_dim
) {
    __shared__ double s_warp[32];
    const int item = (int)blockIdx.x;
    if (item >= n_items) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int n_groups = head_dim >> 5;
    const int8_t* kq = k_q8_items + (size_t)item * (size_t)head_dim;
    const half* ks = k_scales_f16 + (size_t)item * (size_t)n_groups;
    const double scale = rsqrt((double)(n_heads * head_dim));

    double local_s = 0.0;
    for (int h = tid; h < n_heads; h += (int)blockDim.x) {
        const float* qh = q_idx + (size_t)h * (size_t)head_dim;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            const double kv = (double)kq[d] * (double)__half2float(ks[d >> 5]);
            dot += (double)qh[d] * kv;
        }
        if (dot > 0.0) {
            local_s += dot * (double)weights_proj[h] * scale;
        }
    }
    local_s = warp_reduce_sum_f64(local_s);
    if (lane == 0) {
        s_warp[wid] = local_s;
    }
    __syncthreads();

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            scores[item] = (float)tot;
        }
    }
}

__global__ void k_glm53_mla_q8_f16kpe_attn_decode(
    const float* __restrict__ q_abs,
    const float* __restrict__ q_pe,
    const int8_t* __restrict__ kv_q8_cache,
    const half* __restrict__ kv_scales_f16,
    const half* __restrict__ k_pe_f16_cache,
    const int* __restrict__ selected_pos,
    int n_selected,
    float* __restrict__ out_latent,
    int n_head,
    int kv_lora_rank,
    int rope_dim,
    float kq_scale
) {
    __shared__ float s_warp[32];
    __shared__ float s_score;
    const int h = (int)blockIdx.x;
    if (h >= n_head) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int n_groups = kv_lora_rank >> 5;
    const float* qa = q_abs + (size_t)h * (size_t)kv_lora_rank;
    const float* qp = q_pe + (size_t)h * (size_t)rope_dim;
    float* oh = out_latent + (size_t)h * (size_t)kv_lora_rank;

    if (n_selected <= 0) {
        for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
            oh[r] = 0.0f;
        }
        return;
    }

    if (kv_lora_rank <= (int)blockDim.x * 8) {
        float acc[8];
        float kv_reg[8];
        int n_reg = 0;
        for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
            acc[n_reg] = 0.0f;
            n_reg += 1;
        }
        float max_s = -1.0e30f;
        float denom = 0.0f;
        for (int si = 0; si < n_selected; ++si) {
            const int t = selected_pos[si];
            const int8_t* qent = kv_q8_cache + (size_t)t * (size_t)kv_lora_rank;
            const half* sent = kv_scales_f16 + (size_t)t * (size_t)n_groups;
            const half* kent = k_pe_f16_cache + (size_t)t * (size_t)rope_dim;
            float dot = 0.0f;
            int k_idx = 0;
            for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
                const float dv = (float)qent[r] * __half2float(sent[r >> 5]);
                kv_reg[k_idx] = dv;
                dot = fmaf(qa[r], dv, dot);
                k_idx += 1;
            }
            for (int r = tid; r < rope_dim; r += (int)blockDim.x) {
                dot = fmaf(qp[r], __half2float(kent[r]), dot);
            }
            dot = warp_reduce_sum_f32(dot);
            if (lane == 0) {
                s_warp[wid] = dot;
            }
            __syncthreads();
            if (wid == 0) {
                float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
                tot = warp_reduce_sum_f32(tot);
                if (lane == 0) {
                    s_score = tot * kq_scale;
                }
            }
            __syncthreads();
            const float sc = s_score;
            __syncthreads();
            const float new_max = (si == 0) ? sc : fmaxf(max_s, sc);
            const float alpha = (si == 0) ? 0.0f : expf(max_s - new_max);
            const float beta = expf(sc - new_max);
            denom = denom * alpha + beta;
            max_s = new_max;
            for (int k = 0; k < n_reg; ++k) {
                acc[k] = fmaf(beta, kv_reg[k], acc[k] * alpha);
            }
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        int k_idx = 0;
        for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
            oh[r] = acc[k_idx] * inv_d;
            k_idx += 1;
        }
        return;
    }

    float max_s = -1.0e30f;
    for (int si = 0; si < n_selected; ++si) {
        const int t = selected_pos[si];
        const int8_t* qent = kv_q8_cache + (size_t)t * (size_t)kv_lora_rank;
        const half* sent = kv_scales_f16 + (size_t)t * (size_t)n_groups;
        const half* kent = k_pe_f16_cache + (size_t)t * (size_t)rope_dim;
        float dot = 0.0f;
        for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
            dot = fmaf(qa[r], (float)qent[r] * __half2float(sent[r >> 5]), dot);
        }
        for (int r = tid; r < rope_dim; r += (int)blockDim.x) {
            dot = fmaf(qp[r], __half2float(kent[r]), dot);
        }
        dot = warp_reduce_sum_f32(dot);
        if (lane == 0) {
            s_warp[wid] = dot;
        }
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) {
                s_score = tot * kq_scale;
            }
        }
        __syncthreads();
        const float sc = s_score;
        __syncthreads();
        max_s = fmaxf(max_s, sc);
    }

    for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
        oh[r] = 0.0f;
    }
    __syncthreads();

    float denom = 0.0f;
    for (int si = 0; si < n_selected; ++si) {
        const int t = selected_pos[si];
        const int8_t* qent = kv_q8_cache + (size_t)t * (size_t)kv_lora_rank;
        const half* sent = kv_scales_f16 + (size_t)t * (size_t)n_groups;
        const half* kent = k_pe_f16_cache + (size_t)t * (size_t)rope_dim;
        float dot = 0.0f;
        for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
            dot = fmaf(qa[r], (float)qent[r] * __half2float(sent[r >> 5]), dot);
        }
        for (int r = tid; r < rope_dim; r += (int)blockDim.x) {
            dot = fmaf(qp[r], __half2float(kent[r]), dot);
        }
        dot = warp_reduce_sum_f32(dot);
        if (lane == 0) {
            s_warp[wid] = dot;
        }
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) {
                s_score = expf(tot * kq_scale - max_s);
            }
        }
        __syncthreads();
        const float w = s_score;
        __syncthreads();
        denom += w;
        for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
            oh[r] = fmaf(w, (float)qent[r] * __half2float(sent[r >> 5]), oh[r]);
        }
    }

    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
        oh[r] *= inv_d;
    }
}

__global__ void k_glm53_mla_absorb_q_f16(
    const float* __restrict__ q_all,
    const half* __restrict__ w_f16_nk,
    float* __restrict__ q_abs_out,
    int n_head,
    int qk_nope_dim,
    int rope_dim,
    int w_head_stride,
    int kv_lora_rank
) {
    __shared__ float s_q[256];
    const int h = (int)blockIdx.x;
    if (h >= n_head) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int r = (int)blockIdx.y * (int)blockDim.x + tid;
    const float* qn = q_all + (size_t)h * (size_t)(qk_nope_dim + rope_dim);
    const int use_smem = (qk_nope_dim <= 256);
    if (use_smem) {
        for (int d = tid; d < qk_nope_dim; d += (int)blockDim.x) {
            s_q[d] = qn[d];
        }
        __syncthreads();
    }
    if (r >= kv_lora_rank) {
        return;
    }
    const half* wh = w_f16_nk + (size_t)h * (size_t)w_head_stride * (size_t)kv_lora_rank;
    float acc = 0.0f;
    for (int d = 0; d < qk_nope_dim; ++d) {
        const float qv = use_smem ? s_q[d] : qn[d];
        acc = fmaf(qv, __half2float(wh[(size_t)d * (size_t)kv_lora_rank + (size_t)r]), acc);
    }
    q_abs_out[(size_t)h * (size_t)kv_lora_rank + (size_t)r] = acc;
}

__global__ void k_glm53_mla_project_v_f16(
    const half* __restrict__ w_f16_nk,
    const float* __restrict__ out_latent,
    float* __restrict__ out_concat,
    int n_head,
    int v_head_dim,
    int w_head_stride,
    int v_row_offset,
    int kv_lora_rank
) {
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v = (int)blockIdx.y * ((int)blockDim.x >> 5) + wid;
    if (h >= n_head || v >= v_head_dim) {
        return;
    }
    const half* wrow = w_f16_nk
        + ((size_t)h * (size_t)w_head_stride + (size_t)v_row_offset + (size_t)v) * (size_t)kv_lora_rank;
    const float* lat = out_latent + (size_t)h * (size_t)kv_lora_rank;
    float acc = 0.0f;
    for (int r = lane; r < kv_lora_rank; r += 32) {
        acc = fmaf(__half2float(wrow[r]), lat[r], acc);
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) {
        out_concat[(size_t)h * (size_t)v_head_dim + (size_t)v] = acc;
    }
}

__global__ void k_glm53_rmsnorm_batch_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int m_batch,
    int n,
    float eps
) {
    __shared__ double s_warp[32];
    const int row = (int)blockIdx.x;
    if (row >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const float* xr = x + (size_t)row * (size_t)n;
    float* orow = out + (size_t)row * (size_t)n;

    double local_sq = 0.0;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        double v = (double)xr[i];
        local_sq += v * v;
    }
    local_sq = warp_reduce_sum_f64(local_sq);
    if (lane == 0) {
        s_warp[wid] = local_sq;
    }
    __syncthreads();

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_warp[0] = rsqrt((tot / (double)n) + (double)eps);
        }
    }
    __syncthreads();

    const double inv = s_warp[0];
    for (int i = tid; i < n; i += (int)blockDim.x) {
        orow[i] = (float)((double)xr[i] * inv * (double)w[i]);
    }
}

__global__ void k_glm53_layernorm_batch_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int m_batch,
    int n,
    float eps
) {
    __shared__ double s_warp[32];
    __shared__ double s_mean;
    __shared__ double s_inv;
    const int row = (int)blockIdx.x;
    if (row >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const float* xr = x + (size_t)row * (size_t)n;
    float* orow = out + (size_t)row * (size_t)n;

    double local_sum = 0.0;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        local_sum += (double)xr[i];
    }
    local_sum = warp_reduce_sum_f64(local_sum);
    if (lane == 0) {
        s_warp[wid] = local_sum;
    }
    __syncthreads();

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_mean = tot / (double)n;
        }
    }
    __syncthreads();

    const double mean = s_mean;
    double local_var = 0.0;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        double d = (double)xr[i] - mean;
        local_var += d * d;
    }
    local_var = warp_reduce_sum_f64(local_var);
    if (lane == 0) {
        s_warp[wid] = local_var;
    }
    __syncthreads();

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_inv = rsqrt((tot / (double)n) + (double)eps);
        }
    }
    __syncthreads();

    const double inv = s_inv;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        orow[i] = (float)((((double)xr[i] - mean) * inv) * (double)w[i] + (double)b[i]);
    }
}

__global__ void k_glm53_router_sigmoid_bias_topk_batch(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int m_batch,
    int n_expert,
    int top_k,
    int norm_topk_prob,
    float routed_scale,
    int* __restrict__ out_ids,
    float* __restrict__ out_weights
) {
    __shared__ float s_probs[256];
    __shared__ float s_sel[256];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (row >= m_batch || n_expert <= 0 || n_expert > 256 || top_k <= 0 || top_k > 16 || top_k > n_expert) {
        return;
    }
    const float* lr = logits + (size_t)row * (size_t)n_expert;
    int* ids_r = out_ids + (size_t)row * (size_t)top_k;
    float* wts_r = out_weights + (size_t)row * (size_t)top_k;

    for (int e = tid; e < n_expert; e += (int)blockDim.x) {
        float p = 1.0f / (1.0f + expf(-lr[e]));
        s_probs[e] = p;
        s_sel[e] = (bias != nullptr) ? (p + bias[e]) : p;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t used[4] = {0ull, 0ull, 0ull, 0ull};
        int picked[16];
        double prob_sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            int best_e = -1;
            float best_s = -1.0e30f;
            for (int e = 0; e < n_expert; ++e) {
                uint64_t mask = 1ull << (e & 63);
                if ((used[e >> 6] & mask) != 0ull) {
                    continue;
                }
                float sv = s_sel[e];
                if (best_e < 0 || sv > best_s) {
                    best_s = sv;
                    best_e = e;
                }
            }
            if (best_e < 0) {
                best_e = 0;
            }
            used[best_e >> 6] |= (1ull << (best_e & 63));
            picked[k] = best_e;
            prob_sum += (double)s_probs[best_e];
        }
        double scale = (norm_topk_prob != 0)
            ? ((double)routed_scale / (prob_sum + 1.0e-20))
            : (double)routed_scale;
        for (int k = 0; k < top_k; ++k) {
            int eid = picked[k];
            ids_r[k] = eid;
            wts_r[k] = (float)((double)s_probs[eid] * scale);
        }
    }
}

__global__ void k_glm53_indexer_score_q8_paged_batch(
    const float* __restrict__ q_idx_batch,
    const int8_t* __restrict__ k_q8_items,
    const half* __restrict__ k_scales_f16,
    const float* __restrict__ weights_proj_batch,
    const int* __restrict__ block_table,
    const int* __restrict__ q_seq_lens,
    float* __restrict__ scores_batch,
    int m_q,
    int max_seq_len,
    int n_heads,
    int head_dim
) {
    __shared__ float s_k[256];
    __shared__ float s_warp[32];
    const int item = (int)blockIdx.x;
    const int qi = (int)blockIdx.y;
    if (qi >= m_q || item >= max_seq_len) {
        return;
    }
    const int seq_len = (q_seq_lens != nullptr) ? __ldg(q_seq_lens + qi) : max_seq_len;
    if (item >= seq_len) {
        return;
    }
    const int phys = (block_table != nullptr)
        ? ((__ldg(block_table + (item >> 4)) << 4) | (item & 15))
        : item;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int n_groups = head_dim >> 5;
    const int8_t* kq = k_q8_items + (size_t)phys * (size_t)head_dim;
    const half* ks = k_scales_f16 + (size_t)phys * (size_t)n_groups;
    const float* q_row = q_idx_batch + (size_t)qi * (size_t)n_heads * (size_t)head_dim;
    const float* wp_row = weights_proj_batch + (size_t)qi * (size_t)n_heads;
    const float scale = rsqrtf((float)(n_heads * head_dim));

    const int use_smem_k = (head_dim <= 256);
    if (use_smem_k) {
        for (int d = tid; d < head_dim; d += (int)blockDim.x) {
            s_k[d] = (float)__ldg(kq + d) * __half2float(__ldg(ks + (d >> 5)));
        }
        __syncthreads();
    }

    float local_s = 0.0f;
    if (use_smem_k && ((head_dim & 3) == 0)) {
        const int hd4 = head_dim >> 2;
        const float4* sk4 = (const float4*)s_k;
        for (int h = tid; h < n_heads; h += (int)blockDim.x) {
            const float4* qh4 = (const float4*)(q_row + (size_t)h * (size_t)head_dim);
            float dot = 0.0f;
            for (int d4 = 0; d4 < hd4; ++d4) {
                const float4 qv = __ldg(qh4 + d4);
                const float4 kv = sk4[d4];
                dot = fmaf(qv.x, kv.x, dot);
                dot = fmaf(qv.y, kv.y, dot);
                dot = fmaf(qv.z, kv.z, dot);
                dot = fmaf(qv.w, kv.w, dot);
            }
            if (dot > 0.0f) {
                local_s = fmaf(dot, __ldg(wp_row + h) * scale, local_s);
            }
        }
    } else if (use_smem_k) {
        for (int h = tid; h < n_heads; h += (int)blockDim.x) {
            const float* qh = q_row + (size_t)h * (size_t)head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot = fmaf(__ldg(qh + d), s_k[d], dot);
            }
            if (dot > 0.0f) {
                local_s = fmaf(dot, __ldg(wp_row + h) * scale, local_s);
            }
        }
    } else {
        for (int h = tid; h < n_heads; h += (int)blockDim.x) {
            const float* qh = q_row + (size_t)h * (size_t)head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                const float kv = (float)__ldg(kq + d) * __half2float(__ldg(ks + (d >> 5)));
                dot = fmaf(__ldg(qh + d), kv, dot);
            }
            if (dot > 0.0f) {
                local_s = fmaf(dot, __ldg(wp_row + h) * scale, local_s);
            }
        }
    }
    local_s = warp_reduce_sum_f32(local_s);
    if (lane == 0) {
        s_warp[wid] = local_s;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            scores_batch[(size_t)qi * (size_t)max_seq_len + (size_t)item] = tot;
        }
    }
}

__global__ void k_glm53_indexer_score_f32_paged_batch(
    const float* __restrict__ q_idx_batch,
    const float* __restrict__ k_items,
    const float* __restrict__ weights_proj_batch,
    const int* __restrict__ block_table,
    const int* __restrict__ q_seq_lens,
    float* __restrict__ scores_batch,
    int m_q,
    int max_seq_len,
    int n_heads,
    int head_dim
) {
    __shared__ float s_k[256];
    __shared__ float s_warp[32];
    const int item = (int)blockIdx.x;
    const int qi = (int)blockIdx.y;
    if (qi >= m_q || item >= max_seq_len) {
        return;
    }
    const int seq_len = (q_seq_lens != nullptr) ? __ldg(q_seq_lens + qi) : max_seq_len;
    if (item >= seq_len) {
        return;
    }
    const int phys = (block_table != nullptr)
        ? ((__ldg(block_table + (item >> 4)) << 4) | (item & 15))
        : item;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const float* ki = k_items + (size_t)phys * (size_t)head_dim;
    const float* q_row = q_idx_batch + (size_t)qi * (size_t)n_heads * (size_t)head_dim;
    const float* wp_row = weights_proj_batch + (size_t)qi * (size_t)n_heads;
    const float scale = rsqrtf((float)(n_heads * head_dim));

    const int use_smem_k = (head_dim <= 256);
    if (use_smem_k) {
        for (int d = tid; d < head_dim; d += (int)blockDim.x) {
            s_k[d] = __ldg(ki + d);
        }
        __syncthreads();
    }

    float local_s = 0.0f;
    if (use_smem_k && ((head_dim & 3) == 0)) {
        const int hd4 = head_dim >> 2;
        const float4* sk4 = (const float4*)s_k;
        for (int h = tid; h < n_heads; h += (int)blockDim.x) {
            const float4* qh4 = (const float4*)(q_row + (size_t)h * (size_t)head_dim);
            float dot = 0.0f;
            for (int d4 = 0; d4 < hd4; ++d4) {
                const float4 qv = __ldg(qh4 + d4);
                const float4 kv = sk4[d4];
                dot = fmaf(qv.x, kv.x, dot);
                dot = fmaf(qv.y, kv.y, dot);
                dot = fmaf(qv.z, kv.z, dot);
                dot = fmaf(qv.w, kv.w, dot);
            }
            if (dot > 0.0f) {
                local_s = fmaf(dot, __ldg(wp_row + h) * scale, local_s);
            }
        }
    } else if (use_smem_k) {
        for (int h = tid; h < n_heads; h += (int)blockDim.x) {
            const float* qh = q_row + (size_t)h * (size_t)head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot = fmaf(__ldg(qh + d), s_k[d], dot);
            }
            if (dot > 0.0f) {
                local_s = fmaf(dot, __ldg(wp_row + h) * scale, local_s);
            }
        }
    } else {
        for (int h = tid; h < n_heads; h += (int)blockDim.x) {
            const float* qh = q_row + (size_t)h * (size_t)head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot = fmaf(__ldg(qh + d), __ldg(ki + d), dot);
            }
            if (dot > 0.0f) {
                local_s = fmaf(dot, __ldg(wp_row + h) * scale, local_s);
            }
        }
    }
    local_s = warp_reduce_sum_f32(local_s);
    if (lane == 0) {
        s_warp[wid] = local_s;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            scores_batch[(size_t)qi * (size_t)max_seq_len + (size_t)item] = tot;
        }
    }
}

__global__ void k_glm53_gather_rows_f32(
    const float* __restrict__ src,
    const int* __restrict__ row_ids,
    float* __restrict__ dst,
    int m_sel,
    int dim
) {
    const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int mi = (int)blockIdx.y;
    if (mi >= m_sel || c >= dim) {
        return;
    }
    const int row = row_ids[mi];
    dst[(size_t)mi * (size_t)dim + (size_t)c] = src[(size_t)row * (size_t)dim + (size_t)c];
}

__global__ void k_glm53_scatter_weighted_add_f32(
    const float* __restrict__ src,
    const int* __restrict__ row_ids,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int m_sel,
    int dim
) {
    const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int mi = (int)blockIdx.y;
    if (mi >= m_sel || c >= dim) {
        return;
    }
    const int row = row_ids[mi];
    const float w = weights[mi];
    const size_t d_idx = (size_t)row * (size_t)dim + (size_t)c;
    dst[d_idx] = fmaf(w, src[(size_t)mi * (size_t)dim + (size_t)c], dst[d_idx]);
}

__global__ void k_glm53_mla_prep_kv_store_q8_batch(
    const float* __restrict__ kv_raw_batch,
    const float* __restrict__ kv_norm_w,
    const int* __restrict__ batch_pos,
    const int* __restrict__ batch_phys,
    int8_t* __restrict__ kv_q8_cache,
    half* __restrict__ kv_scales_f16,
    half* __restrict__ k_pe_f16_cache,
    int m_batch,
    int kv_lora_rank,
    int rope_dim,
    float rms_eps,
    float rope_theta
) {
    __shared__ float s_warp[32];
    __shared__ float s_inv;
    const int q_idx = (int)blockIdx.x;
    if (q_idx >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int kv_raw_dim = kv_lora_rank + rope_dim;
    const float* kv_row = kv_raw_batch + (size_t)q_idx * (size_t)kv_raw_dim;

    float local_sq = 0.0f;
    for (int i = tid; i < kv_lora_rank; i += (int)blockDim.x) {
        const float v = __ldg(kv_row + i);
        local_sq = fmaf(v, v, local_sq);
    }
    local_sq = warp_reduce_sum_f32(local_sq);
    if (lane == 0) {
        s_warp[wid] = local_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            s_inv = rsqrtf((tot / (float)kv_lora_rank) + rms_eps);
        }
    }
    __syncthreads();

    const float inv = s_inv;
    const int phys = __ldg(batch_phys + q_idx);
    const int n_groups = kv_lora_rank >> 5;
    for (int g = wid; g < n_groups; g += n_warps) {
        const int c = (g << 5) + lane;
        const float v = __ldg(kv_row + c) * inv * __ldg(kv_norm_w + c);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * inv_q);
        if (qi > 127) {
            qi = 127;
        } else if (qi < -127) {
            qi = -127;
        }
        kv_q8_cache[(size_t)phys * (size_t)kv_lora_rank + (size_t)c] = (int8_t)qi;
        if (lane == 0) {
            kv_scales_f16[(size_t)phys * (size_t)n_groups + (size_t)g] = __float2half_rn(scale);
        }
    }

    if (rope_dim > 0) {
        const int pos = __ldg(batch_pos + q_idx);
        const int half_r = rope_dim >> 1;
        const float* k_pe = kv_row + kv_lora_rank;
        half* k_pe_dst = k_pe_f16_cache + (size_t)phys * (size_t)rope_dim;
        const double neg_log_step = -2.0 * log((double)rope_theta) / (double)rope_dim;
        for (int pair = tid; pair < half_r; pair += (int)blockDim.x) {
            const double angle = (double)pos * exp((double)pair * neg_log_step);
            float s, c;
            sincosf((float)angle, &s, &c);
            const int i0 = pair << 1;
            const int i1 = i0 + 1;
            const float x0 = __ldg(k_pe + i0);
            const float x1 = __ldg(k_pe + i1);
            k_pe_dst[i0] = __float2half_rn(fmaf(x0, c, -(x1 * s)));
            k_pe_dst[i1] = __float2half_rn(fmaf(x0, s, x1 * c));
        }
    }
}

__global__ void k_glm53_mla_extract_rope_q_pe_batch(
    const float* __restrict__ q_all_batch,
    const int* __restrict__ batch_pos,
    float* __restrict__ q_pe_batch,
    int m_batch,
    int n_head,
    int qk_nope_dim,
    int rope_dim,
    float rope_theta
) {
    __shared__ float s_cos[128];
    __shared__ float s_sin[128];
    const int q_idx = (int)blockIdx.x;
    if (q_idx >= m_batch || rope_dim <= 0) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int pos = __ldg(batch_pos + q_idx);
    const int half_r = rope_dim >> 1;
    const int head_dim = qk_nope_dim + rope_dim;
    const double neg_log_step = -2.0 * log((double)rope_theta) / (double)rope_dim;

    if (half_r <= 128) {
        for (int pair = tid; pair < half_r; pair += (int)blockDim.x) {
            const double angle = (double)pos * exp((double)pair * neg_log_step);
            float s, c;
            sincosf((float)angle, &s, &c);
            s_cos[pair] = c;
            s_sin[pair] = s;
        }
        __syncthreads();

        const int total_pairs = n_head * half_r;
        const size_t q_base = (size_t)q_idx * (size_t)n_head;
        for (int p = tid; p < total_pairs; p += (int)blockDim.x) {
            const int h = p / half_r;
            const int pair = p - h * half_r;
            const float c = s_cos[pair];
            const float s = s_sin[pair];
            const int i0 = pair << 1;
            const float* src = q_all_batch
                + (q_base + (size_t)h) * (size_t)head_dim
                + (size_t)qk_nope_dim
                + (size_t)i0;
            float* dst = q_pe_batch
                + (q_base + (size_t)h) * (size_t)rope_dim
                + (size_t)i0;
            const float x0 = __ldg(src);
            const float x1 = __ldg(src + 1);
            dst[0] = fmaf(x0, c, -(x1 * s));
            dst[1] = fmaf(x0, s, x1 * c);
        }
        return;
    }

    const size_t q_base = (size_t)q_idx * (size_t)n_head;
    for (int h = 0; h < n_head; ++h) {
        const float* src = q_all_batch
            + (q_base + (size_t)h) * (size_t)head_dim
            + (size_t)qk_nope_dim;
        float* dst = q_pe_batch + (q_base + (size_t)h) * (size_t)rope_dim;
        for (int pair = tid; pair < half_r; pair += (int)blockDim.x) {
            const double angle = (double)pos * exp((double)pair * neg_log_step);
            float s, c;
            sincosf((float)angle, &s, &c);
            const int i0 = pair << 1;
            const float x0 = __ldg(src + i0);
            const float x1 = __ldg(src + i0 + 1);
            dst[i0] = fmaf(x0, c, -(x1 * s));
            dst[i0 + 1] = fmaf(x0, s, x1 * c);
        }
    }
}

__global__ void k_glm53_idx_rope_store_q8_batch(
    float* __restrict__ iq_batch,
    float* __restrict__ ik_batch,
    const int* __restrict__ batch_pos,
    const int* __restrict__ batch_phys,
    int8_t* __restrict__ idx_k_q8_cache,
    half* __restrict__ idx_k_scales_f16,
    int m_batch,
    int idx_n_head,
    int idx_head_dim,
    int rope_dim,
    float rope_theta
) {
    __shared__ float s_cos[128];
    __shared__ float s_sin[128];
    const int q_idx = (int)blockIdx.x;
    if (q_idx >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const int pos = __ldg(batch_pos + q_idx);
    const int phys = __ldg(batch_phys + q_idx);
    float* iq_row = iq_batch + (size_t)q_idx * (size_t)idx_n_head * (size_t)idx_head_dim;
    float* ik_row = ik_batch + (size_t)q_idx * (size_t)idx_head_dim;

    if (rope_dim > 0) {
        const int half_r = rope_dim >> 1;
        const double neg_log_step = -2.0 * log((double)rope_theta) / (double)rope_dim;
        if (half_r <= 128) {
            for (int pair = tid; pair < half_r; pair += (int)blockDim.x) {
                const double angle = (double)pos * exp((double)pair * neg_log_step);
                float s, c;
                sincosf((float)angle, &s, &c);
                s_cos[pair] = c;
                s_sin[pair] = s;
            }
            __syncthreads();
            const int total_q_pairs = idx_n_head * half_r;
            for (int p = tid; p < total_q_pairs; p += (int)blockDim.x) {
                const int h = p / half_r;
                const int pair = p - h * half_r;
                const float c = s_cos[pair];
                const float s = s_sin[pair];
                float* head = iq_row + (size_t)h * (size_t)idx_head_dim;
                const int i0 = pair << 1;
                const float x0 = head[i0];
                const float x1 = head[i0 + 1];
                head[i0] = fmaf(x0, c, -(x1 * s));
                head[i0 + 1] = fmaf(x0, s, x1 * c);
            }
            for (int pair = tid; pair < half_r; pair += (int)blockDim.x) {
                const float c = s_cos[pair];
                const float s = s_sin[pair];
                const int i0 = pair << 1;
                const float x0 = ik_row[i0];
                const float x1 = ik_row[i0 + 1];
                ik_row[i0] = fmaf(x0, c, -(x1 * s));
                ik_row[i0 + 1] = fmaf(x0, s, x1 * c);
            }
        } else {
            const int total_q_pairs = idx_n_head * half_r;
            for (int p = tid; p < total_q_pairs; p += (int)blockDim.x) {
                const int h = p / half_r;
                const int pair = p - h * half_r;
                const double angle = (double)pos * exp((double)pair * neg_log_step);
                float s, c;
                sincosf((float)angle, &s, &c);
                float* head = iq_row + (size_t)h * (size_t)idx_head_dim;
                const int i0 = pair << 1;
                const float x0 = head[i0];
                const float x1 = head[i0 + 1];
                head[i0] = fmaf(x0, c, -(x1 * s));
                head[i0 + 1] = fmaf(x0, s, x1 * c);
            }
            for (int pair = tid; pair < half_r; pair += (int)blockDim.x) {
                const double angle = (double)pos * exp((double)pair * neg_log_step);
                float s, c;
                sincosf((float)angle, &s, &c);
                const int i0 = pair << 1;
                const float x0 = ik_row[i0];
                const float x1 = ik_row[i0 + 1];
                ik_row[i0] = fmaf(x0, c, -(x1 * s));
                ik_row[i0 + 1] = fmaf(x0, s, x1 * c);
            }
        }
    }
    __syncthreads();

    const int n_groups = idx_head_dim >> 5;
    for (int g = wid; g < n_groups; g += n_warps) {
        const int c = (g << 5) + lane;
        const float v = ik_row[c];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * inv_q);
        if (qi > 127) {
            qi = 127;
        } else if (qi < -127) {
            qi = -127;
        }
        idx_k_q8_cache[(size_t)phys * (size_t)idx_head_dim + (size_t)c] = (int8_t)qi;
        if (lane == 0) {
            idx_k_scales_f16[(size_t)phys * (size_t)n_groups + (size_t)g] = __float2half_rn(scale);
        }
    }
}

__global__ void k_glm53_mla_absorb_q_f16_batch(
    const float* __restrict__ q_all_batch,
    const half* __restrict__ w_f16_nk,
    float* __restrict__ q_abs_batch,
    int m_batch,
    int n_head,
    int qk_nope_dim,
    int rope_dim,
    int w_head_stride,
    int kv_lora_rank
) {
    __shared__ float s_q[16][64];
    const int h = (int)blockIdx.x;
    const int t0 = (int)blockIdx.z << 4;
    if (h >= n_head || t0 >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int r = (int)blockIdx.y * (int)blockDim.x + tid;
    const int tm = ((m_batch - t0) < 16) ? (m_batch - t0) : 16;
    const int head_dim = qk_nope_dim + rope_dim;
    const size_t q_tok_stride = (size_t)n_head * (size_t)head_dim;
    const float* q_h_base = q_all_batch + (size_t)h * (size_t)head_dim;
    const half* wh = w_f16_nk + (size_t)h * (size_t)w_head_stride * (size_t)kv_lora_rank;

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        acc[t] = 0.0f;
    }

    for (int d0 = 0; d0 < qk_nope_dim; d0 += 64) {
        const int d_lim = ((qk_nope_dim - d0) < 64) ? (qk_nope_dim - d0) : 64;
        const int total_elems = tm << 6;
        for (int idx = tid; idx < total_elems; idx += (int)blockDim.x) {
            const int t = idx >> 6;
            const int dd = idx & 63;
            s_q[t][dd] = (dd < d_lim)
                ? __ldg(q_h_base + (size_t)(t0 + t) * q_tok_stride + (size_t)(d0 + dd))
                : 0.0f;
        }
        __syncthreads();

        if (r < kv_lora_rank) {
            for (int dd = 0; dd < d_lim; ++dd) {
                const float w = __half2float(
                    __ldg(wh + (size_t)(d0 + dd) * (size_t)kv_lora_rank + (size_t)r)
                );
                for (int t = 0; t < tm; ++t) {
                    acc[t] = fmaf(s_q[t][dd], w, acc[t]);
                }
            }
        }
        __syncthreads();
    }

    if (r < kv_lora_rank) {
        const size_t out_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
        float* out_h = q_abs_batch + (size_t)h * (size_t)kv_lora_rank + (size_t)r;
        for (int t = 0; t < tm; ++t) {
            out_h[(size_t)(t0 + t) * out_tok_stride] = acc[t];
        }
    }
}

__global__ void k_glm53_mla_prefill_batch_f32(
    const float* __restrict__ q_abs_batch,
    const float* __restrict__ q_pe_batch,
    const int8_t* __restrict__ kv_q8_cache,
    const half* __restrict__ kv_scales_f16,
    const half* __restrict__ k_pe_f16_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ batch_pos,
    const int* __restrict__ batch_sel_pos,
    const int* __restrict__ batch_sel_len,
    int sel_stride,
    float* __restrict__ out_latent_batch,
    int m_batch,
    int n_head,
    int kv_lora_rank,
    int rope_dim,
    float kq_scale
) {
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_idx = ((int)blockIdx.y << 2) + wid;
    if (h >= n_head || q_idx >= m_batch) {
        return;
    }

    const int n_groups = kv_lora_rank >> 5;
    const size_t lat_off = ((size_t)q_idx * (size_t)n_head + (size_t)h) * (size_t)kv_lora_rank;
    const float* qa = q_abs_batch + lat_off;
    const float* qp = q_pe_batch
        + ((size_t)q_idx * (size_t)n_head + (size_t)h) * (size_t)rope_dim;
    float* oh = out_latent_batch + lat_off;

    const int n_sel_custom = (batch_sel_len != nullptr) ? __ldg(batch_sel_len + q_idx) : 0;
    const int use_indexed = (n_sel_custom > 0);
    const int n_sel = use_indexed ? n_sel_custom : (__ldg(batch_pos + q_idx) + 1);
    if (n_sel <= 0) {
        for (int r = lane; r < kv_lora_rank; r += 32) {
            oh[r] = 0.0f;
        }
        return;
    }
    const int* sel_row = use_indexed
        ? (batch_sel_pos + (size_t)q_idx * (size_t)sel_stride)
        : nullptr;

    if (kv_lora_rank <= 512 && (kv_lora_rank & 127) == 0 && rope_dim <= 64) {
        const int n_passes = kv_lora_rank >> 7;
        float qa_reg[16];
        float acc[16];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p < n_passes) {
                const int r_base = (p << 7) + (lane << 2);
                const float4 qv = __ldg((const float4*)(qa + r_base));
                qa_reg[p * 4 + 0] = qv.x;
                qa_reg[p * 4 + 1] = qv.y;
                qa_reg[p * 4 + 2] = qv.z;
                qa_reg[p * 4 + 3] = qv.w;
            }
            acc[p * 4 + 0] = 0.0f;
            acc[p * 4 + 1] = 0.0f;
            acc[p * 4 + 2] = 0.0f;
            acc[p * 4 + 3] = 0.0f;
        }
        const float qp0 = (lane < rope_dim) ? __ldg(qp + lane) : 0.0f;
        const float qp1 = ((lane + 32) < rope_dim) ? __ldg(qp + lane + 32) : 0.0f;
        const int g_lane = lane >> 3;

        float max_s = -1.0e30f;
        float denom = 0.0f;
        for (int si = 0; si < n_sel; ++si) {
            const int t = use_indexed
                ? __ldg(sel_row + si)
                : (__ldg(block_table + (si >> 4)) * 16 + (si & 15));
            const uint32_t* qent_u32 =
                (const uint32_t*)(kv_q8_cache + (size_t)t * (size_t)kv_lora_rank);
            const half* sent = kv_scales_f16 + (size_t)t * (size_t)n_groups;
            const half* kent = k_pe_f16_cache + (size_t)t * (size_t)rope_dim;

            uint32_t pk[4];
            float sc_arr[4];
            float dot = 0.0f;
            for (int p = 0; p < n_passes; ++p) {
                const uint32_t w4 = __ldg(qent_u32 + (p << 5) + lane);
                const float sc = __half2float(__ldg(sent + (p << 2) + g_lane));
                pk[p] = w4;
                sc_arr[p] = sc;
                const float b0 = (float)(int8_t)(w4 & 0xFFu);
                const float b1 = (float)(int8_t)((w4 >> 8) & 0xFFu);
                const float b2 = (float)(int8_t)((w4 >> 16) & 0xFFu);
                const float b3 = (float)(int8_t)(w4 >> 24);
                const float d4 = fmaf(
                    qa_reg[p * 4 + 0],
                    b0,
                    fmaf(
                        qa_reg[p * 4 + 1],
                        b1,
                        fmaf(qa_reg[p * 4 + 2], b2, qa_reg[p * 4 + 3] * b3)
                    )
                );
                dot = fmaf(d4, sc, dot);
            }
            if (lane < rope_dim) {
                dot = fmaf(qp0, __half2float(__ldg(kent + lane)), dot);
            }
            if ((lane + 32) < rope_dim) {
                dot = fmaf(qp1, __half2float(__ldg(kent + lane + 32)), dot);
            }
            const float sc_val = __shfl_sync(0xffffffffu, warp_reduce_sum_f32(dot), 0) * kq_scale;
            const float new_max = (si == 0) ? sc_val : fmaxf(max_s, sc_val);
            const float alpha = (si == 0) ? 0.0f : expf(max_s - new_max);
            const float beta = expf(sc_val - new_max);
            denom = denom * alpha + beta;
            max_s = new_max;
            for (int p = 0; p < n_passes; ++p) {
                const uint32_t w4 = pk[p];
                const float bsc = beta * sc_arr[p];
                acc[p * 4 + 0] = fmaf(bsc, (float)(int8_t)(w4 & 0xFFu), acc[p * 4 + 0] * alpha);
                acc[p * 4 + 1] = fmaf(bsc, (float)(int8_t)((w4 >> 8) & 0xFFu), acc[p * 4 + 1] * alpha);
                acc[p * 4 + 2] = fmaf(bsc, (float)(int8_t)((w4 >> 16) & 0xFFu), acc[p * 4 + 2] * alpha);
                acc[p * 4 + 3] = fmaf(bsc, (float)(int8_t)(w4 >> 24), acc[p * 4 + 3] * alpha);
            }
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int p = 0; p < n_passes; ++p) {
            const int r_base = (p << 7) + (lane << 2);
            float4 outv;
            outv.x = acc[p * 4 + 0] * inv_d;
            outv.y = acc[p * 4 + 1] * inv_d;
            outv.z = acc[p * 4 + 2] * inv_d;
            outv.w = acc[p * 4 + 3] * inv_d;
            *(float4*)(oh + r_base) = outv;
        }
        return;
    }

    for (int r = lane; r < kv_lora_rank; r += 32) {
        oh[r] = 0.0f;
    }
    float max_s = -1.0e30f;
    float denom = 0.0f;
    for (int si = 0; si < n_sel; ++si) {
        const int t = use_indexed
            ? __ldg(sel_row + si)
            : (__ldg(block_table + (si >> 4)) * 16 + (si & 15));
        const int8_t* qent = kv_q8_cache + (size_t)t * (size_t)kv_lora_rank;
        const half* sent = kv_scales_f16 + (size_t)t * (size_t)n_groups;
        const half* kent = k_pe_f16_cache + (size_t)t * (size_t)rope_dim;
        float dot = 0.0f;
        for (int r = lane; r < kv_lora_rank; r += 32) {
            dot = fmaf(qa[r], (float)qent[r] * __half2float(sent[r >> 5]), dot);
        }
        for (int r = lane; r < rope_dim; r += 32) {
            dot = fmaf(qp[r], __half2float(kent[r]), dot);
        }
        const float sc_val = __shfl_sync(0xffffffffu, warp_reduce_sum_f32(dot), 0) * kq_scale;
        const float new_max = (si == 0) ? sc_val : fmaxf(max_s, sc_val);
        const float alpha = (si == 0) ? 0.0f : expf(max_s - new_max);
        const float beta = expf(sc_val - new_max);
        denom = denom * alpha + beta;
        max_s = new_max;
        for (int r = lane; r < kv_lora_rank; r += 32) {
            const float dv = (float)qent[r] * __half2float(sent[r >> 5]);
            oh[r] = fmaf(beta, dv, oh[r] * alpha);
        }
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int r = lane; r < kv_lora_rank; r += 32) {
        oh[r] *= inv_d;
    }
}

__global__ void k_glm53_mla_project_v_f16_batch(
    const half* __restrict__ w_f16_nk,
    const float* __restrict__ out_latent_batch,
    float* __restrict__ out_concat_batch,
    int m_batch,
    int n_head,
    int v_head_dim,
    int w_head_stride,
    int v_row_offset,
    int kv_lora_rank
) {
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v = (int)blockIdx.y * ((int)blockDim.x >> 5) + wid;
    const int t0 = (int)blockIdx.z << 4;
    if (h >= n_head || v >= v_head_dim || t0 >= m_batch) {
        return;
    }
    const int tm = ((m_batch - t0) < 16) ? (m_batch - t0) : 16;
    const half* wrow = w_f16_nk
        + ((size_t)h * (size_t)w_head_stride + (size_t)v_row_offset + (size_t)v)
        * (size_t)kv_lora_rank;
    const size_t lat_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
    const float* lat_h = out_latent_batch + (size_t)h * (size_t)kv_lora_rank;

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        acc[t] = 0.0f;
    }
    for (int r = lane; r < kv_lora_rank; r += 32) {
        const float w = __half2float(__ldg(wrow + r));
        for (int t = 0; t < tm; ++t) {
            acc[t] = fmaf(w, __ldg(lat_h + (size_t)(t0 + t) * lat_tok_stride + (size_t)r), acc[t]);
        }
    }
    const size_t out_tok_stride = (size_t)n_head * (size_t)v_head_dim;
    float* out_hv = out_concat_batch + (size_t)h * (size_t)v_head_dim + (size_t)v;
    for (int t = 0; t < tm; ++t) {
        const float tot = warp_reduce_sum_f32(acc[t]);
        if (lane == 0) {
            out_hv[(size_t)(t0 + t) * out_tok_stride] = tot;
        }
    }
}

__global__ void k_glm53_mla_absorb_q_int8_g64_batch(
    const float* __restrict__ q_all_batch,
    const int8_t* __restrict__ qweight,
    const half* __restrict__ scales_f16,
    float* __restrict__ q_abs_batch,
    int m_batch,
    int n_head,
    int qk_nope_dim,
    int rope_dim,
    int w_head_stride,
    int kv_lora_rank
) {
    __shared__ float s_q[16][64];
    const int h = (int)blockIdx.x;
    const int t0 = (int)blockIdx.z << 4;
    if (h >= n_head || t0 >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int r = (int)blockIdx.y * (int)blockDim.x + tid;
    const int tm = ((m_batch - t0) < 16) ? (m_batch - t0) : 16;
    const int head_dim = qk_nope_dim + rope_dim;
    const size_t q_tok_stride = (size_t)n_head * (size_t)head_dim;
    const float* q_h_base = q_all_batch + (size_t)h * (size_t)head_dim;
    const int n_groups = kv_lora_rank >> 6;
    const int g = r >> 6;
    const size_t h_row_base = (size_t)h * (size_t)w_head_stride;

    if (tm == 1) {
        if (r < kv_lora_rank) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            const float* q0 = q_h_base + (size_t)t0 * q_tok_stride;
            const int8_t* w_col = qweight + h_row_base * (size_t)kv_lora_rank + (size_t)r;
            const half* s_col = scales_f16 + h_row_base * (size_t)n_groups + (size_t)g;
            const size_t w_stride = (size_t)kv_lora_rank;
            const size_t s_stride = (size_t)n_groups;
            int d = 0;
            for (; d + 3 < qk_nope_dim; d += 4) {
                const float qv0 = __ldg(q0 + d);
                const float qv1 = __ldg(q0 + d + 1);
                const float qv2 = __ldg(q0 + d + 2);
                const float qv3 = __ldg(q0 + d + 3);
                const float sc0 = __half2float(__ldg(s_col + (size_t)d * s_stride));
                const float sc1 = __half2float(__ldg(s_col + (size_t)(d + 1) * s_stride));
                const float sc2 = __half2float(__ldg(s_col + (size_t)(d + 2) * s_stride));
                const float sc3 = __half2float(__ldg(s_col + (size_t)(d + 3) * s_stride));
                const float w0 = (float)__ldg(w_col + (size_t)d * w_stride) * sc0;
                const float w1 = (float)__ldg(w_col + (size_t)(d + 1) * w_stride) * sc1;
                const float w2 = (float)__ldg(w_col + (size_t)(d + 2) * w_stride) * sc2;
                const float w3 = (float)__ldg(w_col + (size_t)(d + 3) * w_stride) * sc3;
                acc0 = fmaf(qv0, w0, acc0);
                acc1 = fmaf(qv1, w1, acc1);
                acc0 = fmaf(qv2, w2, acc0);
                acc1 = fmaf(qv3, w3, acc1);
            }
            for (; d < qk_nope_dim; ++d) {
                const float qv = __ldg(q0 + d);
                const float sc = __half2float(__ldg(s_col + (size_t)d * s_stride));
                const float w = (float)__ldg(w_col + (size_t)d * w_stride) * sc;
                acc0 = fmaf(qv, w, acc0);
            }
            const size_t out_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
            q_abs_batch[(size_t)t0 * out_tok_stride + (size_t)h * (size_t)kv_lora_rank + (size_t)r] = acc0 + acc1;
        }
        return;
    }

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        acc[t] = 0.0f;
    }
    for (int d0 = 0; d0 < qk_nope_dim; d0 += 64) {
        const int d_lim = ((qk_nope_dim - d0) < 64) ? (qk_nope_dim - d0) : 64;
        const int total_elems = tm << 6;
        for (int idx = tid; idx < total_elems; idx += (int)blockDim.x) {
            const int t = idx >> 6;
            const int dd = idx & 63;
            s_q[t][dd] = (dd < d_lim)
                ? __ldg(q_h_base + (size_t)(t0 + t) * q_tok_stride + (size_t)(d0 + dd))
                : 0.0f;
        }
        __syncthreads();
        if (r < kv_lora_rank) {
            for (int dd = 0; dd < d_lim; ++dd) {
                const size_t wr = h_row_base + (size_t)(d0 + dd);
                const float sc = __half2float(__ldg(scales_f16 + wr * (size_t)n_groups + (size_t)g));
                const float w = (float)__ldg(qweight + wr * (size_t)kv_lora_rank + (size_t)r) * sc;
                for (int t = 0; t < tm; ++t) {
                    acc[t] = fmaf(s_q[t][dd], w, acc[t]);
                }
            }
        }
        __syncthreads();
    }
    if (r < kv_lora_rank) {
        const size_t out_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
        float* out_h = q_abs_batch + (size_t)h * (size_t)kv_lora_rank + (size_t)r;
        for (int t = 0; t < tm; ++t) {
            out_h[(size_t)(t0 + t) * out_tok_stride] = acc[t];
        }
    }
}

__global__ void k_glm53_mla_absorb_q_fp8_b128_batch(
    const float* __restrict__ q_all_batch,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scale_inv,
    const float* __restrict__ lut_f32,
    float* __restrict__ q_abs_batch,
    int m_batch,
    int n_head,
    int qk_nope_dim,
    int rope_dim,
    int w_head_stride,
    int kv_lora_rank
) {
    __shared__ float s_q[16][64];
    __shared__ __align__(16) float s_e4m3_f32[256];
    const int h = (int)blockIdx.x;
    const int t0 = (int)blockIdx.z << 4;
    if (h >= n_head || t0 >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    if (tid < 64) {
        const float4* src = (const float4*)(lut_f32 + 2048);
        ((float4*)s_e4m3_f32)[tid] = __ldg(src + tid);
    }
    __syncthreads();

    const int r = (int)blockIdx.y * (int)blockDim.x + tid;
    const int tm = ((m_batch - t0) < 16) ? (m_batch - t0) : 16;
    const int head_dim = qk_nope_dim + rope_dim;
    const size_t q_tok_stride = (size_t)n_head * (size_t)head_dim;
    const float* q_h_base = q_all_batch + (size_t)h * (size_t)head_dim;
    const int scale_cols = (kv_lora_rank + 127) >> 7;
    const int bc = r >> 7;
    const size_t h_row_base = (size_t)h * (size_t)w_head_stride;

    if (tm == 1) {
        float acc0 = 0.0f;
        const float* q0 = q_h_base + (size_t)t0 * q_tok_stride;
        for (int d0 = 0; d0 < qk_nope_dim; d0 += 64) {
            const int d_lim = ((qk_nope_dim - d0) < 64) ? (qk_nope_dim - d0) : 64;
            if (tid < 64) {
                s_q[0][tid] = (tid < d_lim) ? __ldg(q0 + d0 + tid) : 0.0f;
            }
            __syncthreads();
            if (r < kv_lora_rank) {
                for (int dd = 0; dd < d_lim; ++dd) {
                    const size_t wr = h_row_base + (size_t)(d0 + dd);
                    const float sc = __ldg(scale_inv + (wr >> 7) * (size_t)scale_cols + (size_t)bc);
                    const float w = s_e4m3_f32[__ldg(qweight + wr * (size_t)kv_lora_rank + (size_t)r)] * sc;
                    acc0 = fmaf(s_q[0][dd], w, acc0);
                }
            }
            __syncthreads();
        }
        if (r < kv_lora_rank) {
            const size_t out_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
            q_abs_batch[(size_t)t0 * out_tok_stride + (size_t)h * (size_t)kv_lora_rank + (size_t)r] = acc0;
        }
        return;
    }

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        acc[t] = 0.0f;
    }
    for (int d0 = 0; d0 < qk_nope_dim; d0 += 64) {
        const int d_lim = ((qk_nope_dim - d0) < 64) ? (qk_nope_dim - d0) : 64;
        const int total_elems = tm << 6;
        for (int idx = tid; idx < total_elems; idx += (int)blockDim.x) {
            const int t = idx >> 6;
            const int dd = idx & 63;
            s_q[t][dd] = (dd < d_lim)
                ? __ldg(q_h_base + (size_t)(t0 + t) * q_tok_stride + (size_t)(d0 + dd))
                : 0.0f;
        }
        __syncthreads();
        if (r < kv_lora_rank) {
            for (int dd = 0; dd < d_lim; ++dd) {
                const size_t wr = h_row_base + (size_t)(d0 + dd);
                const float sc = __ldg(scale_inv + (wr >> 7) * (size_t)scale_cols + (size_t)bc);
                const float w = s_e4m3_f32[__ldg(qweight + wr * (size_t)kv_lora_rank + (size_t)r)] * sc;
                for (int t = 0; t < tm; ++t) {
                    acc[t] = fmaf(s_q[t][dd], w, acc[t]);
                }
            }
        }
        __syncthreads();
    }
    if (r < kv_lora_rank) {
        const size_t out_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
        float* out_h = q_abs_batch + (size_t)h * (size_t)kv_lora_rank + (size_t)r;
        for (int t = 0; t < tm; ++t) {
            out_h[(size_t)(t0 + t) * out_tok_stride] = acc[t];
        }
    }
}

__global__ void k_glm53_mla_absorb_q_bf16_batch(
    const float* __restrict__ q_all_batch,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ q_abs_batch,
    int m_batch,
    int n_head,
    int qk_nope_dim,
    int rope_dim,
    int w_head_stride,
    int kv_lora_rank
) {
    __shared__ float s_q[16][64];
    const int h = (int)blockIdx.x;
    const int t0 = (int)blockIdx.z << 4;
    if (h >= n_head || t0 >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int r = (int)blockIdx.y * (int)blockDim.x + tid;
    const int tm = ((m_batch - t0) < 16) ? (m_batch - t0) : 16;
    const int head_dim = qk_nope_dim + rope_dim;
    const size_t q_tok_stride = (size_t)n_head * (size_t)head_dim;
    const float* q_h_base = q_all_batch + (size_t)h * (size_t)head_dim;
    const uint16_t* wh = w_bf16 + (size_t)h * (size_t)w_head_stride * (size_t)kv_lora_rank;

    if (tm == 1) {
        float acc0 = 0.0f;
        const float* q0 = q_h_base + (size_t)t0 * q_tok_stride;
        for (int d0 = 0; d0 < qk_nope_dim; d0 += 64) {
            const int d_lim = ((qk_nope_dim - d0) < 64) ? (qk_nope_dim - d0) : 64;
            if (tid < 64) {
                s_q[0][tid] = (tid < d_lim) ? __ldg(q0 + d0 + tid) : 0.0f;
            }
            __syncthreads();
            if (r < kv_lora_rank) {
                for (int dd = 0; dd < d_lim; ++dd) {
                    const float w = __uint_as_float(
                        ((uint32_t)__ldg(wh + (size_t)(d0 + dd) * (size_t)kv_lora_rank + (size_t)r)) << 16
                    );
                    acc0 = fmaf(s_q[0][dd], w, acc0);
                }
            }
            __syncthreads();
        }
        if (r < kv_lora_rank) {
            const size_t out_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
            q_abs_batch[(size_t)t0 * out_tok_stride + (size_t)h * (size_t)kv_lora_rank + (size_t)r] = acc0;
        }
        return;
    }

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        acc[t] = 0.0f;
    }
    for (int d0 = 0; d0 < qk_nope_dim; d0 += 64) {
        const int d_lim = ((qk_nope_dim - d0) < 64) ? (qk_nope_dim - d0) : 64;
        const int total_elems = tm << 6;
        for (int idx = tid; idx < total_elems; idx += (int)blockDim.x) {
            const int t = idx >> 6;
            const int dd = idx & 63;
            s_q[t][dd] = (dd < d_lim)
                ? __ldg(q_h_base + (size_t)(t0 + t) * q_tok_stride + (size_t)(d0 + dd))
                : 0.0f;
        }
        __syncthreads();
        if (r < kv_lora_rank) {
            for (int dd = 0; dd < d_lim; ++dd) {
                const float w = __uint_as_float(
                    ((uint32_t)__ldg(wh + (size_t)(d0 + dd) * (size_t)kv_lora_rank + (size_t)r)) << 16
                );
                for (int t = 0; t < tm; ++t) {
                    acc[t] = fmaf(s_q[t][dd], w, acc[t]);
                }
            }
        }
        __syncthreads();
    }
    if (r < kv_lora_rank) {
        const size_t out_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
        float* out_h = q_abs_batch + (size_t)h * (size_t)kv_lora_rank + (size_t)r;
        for (int t = 0; t < tm; ++t) {
            out_h[(size_t)(t0 + t) * out_tok_stride] = acc[t];
        }
    }
}

__global__ void k_glm53_mla_project_v_int8_g64_batch(
    const int8_t* __restrict__ qweight,
    const half* __restrict__ scales_f16,
    const float* __restrict__ out_latent_batch,
    float* __restrict__ out_concat_batch,
    int m_batch,
    int n_head,
    int v_head_dim,
    int w_head_stride,
    int v_row_offset,
    int kv_lora_rank
) {
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v = (int)blockIdx.y * ((int)blockDim.x >> 5) + wid;
    const int t0 = (int)blockIdx.z << 4;
    if (h >= n_head || v >= v_head_dim || t0 >= m_batch) {
        return;
    }
    const int tm = ((m_batch - t0) < 16) ? (m_batch - t0) : 16;
    const int n_groups = kv_lora_rank >> 6;
    const size_t wr = (size_t)h * (size_t)w_head_stride + (size_t)v_row_offset + (size_t)v;
    const int8_t* wrow = qweight + wr * (size_t)kv_lora_rank;
    const half* srow = scales_f16 + wr * (size_t)n_groups;
    const size_t lat_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
    const float* lat_h = out_latent_batch + (size_t)h * (size_t)kv_lora_rank;
    const size_t out_tok_stride = (size_t)n_head * (size_t)v_head_dim;
    float* out_hv = out_concat_batch + (size_t)h * (size_t)v_head_dim + (size_t)v;
    const int g_off = lane >> 4;
    const int e_off = (lane & 15) << 2;

    if (tm == 1) {
        float acc0 = 0.0f;
        const float* lat0 = lat_h + (size_t)t0 * lat_tok_stride;
        for (int g0 = 0; g0 < n_groups; g0 += 2) {
            const int g = g0 + g_off;
            if (g < n_groups) {
                const float sc = __half2float(__ldg(srow + g));
                const int r = (g << 6) + e_off;
                const uint32_t w4 = __ldg((const uint32_t*)(wrow + r));
                const float4 lv = __ldg((const float4*)(lat0 + r));
                const float d4 = fmaf(
                    (float)(int8_t)(w4 & 0xFFu),
                    lv.x,
                    fmaf(
                        (float)(int8_t)((w4 >> 8) & 0xFFu),
                        lv.y,
                        fmaf(
                            (float)(int8_t)((w4 >> 16) & 0xFFu),
                            lv.z,
                            (float)(int8_t)(w4 >> 24) * lv.w
                        )
                    )
                );
                acc0 = fmaf(d4, sc, acc0);
            }
        }
        const float tot = warp_reduce_sum_f32(acc0);
        if (lane == 0) {
            out_hv[(size_t)t0 * out_tok_stride] = tot;
        }
        return;
    }

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        acc[t] = 0.0f;
    }
    for (int g0 = 0; g0 < n_groups; g0 += 2) {
        const int g = g0 + g_off;
        if (g < n_groups) {
            const float sc = __half2float(__ldg(srow + g));
            const int r = (g << 6) + e_off;
            const uint32_t w4 = __ldg((const uint32_t*)(wrow + r));
            const float b0 = (float)(int8_t)(w4 & 0xFFu) * sc;
            const float b1 = (float)(int8_t)((w4 >> 8) & 0xFFu) * sc;
            const float b2 = (float)(int8_t)((w4 >> 16) & 0xFFu) * sc;
            const float b3 = (float)(int8_t)(w4 >> 24) * sc;
            for (int t = 0; t < tm; ++t) {
                const float4 lv = __ldg((const float4*)(lat_h + (size_t)(t0 + t) * lat_tok_stride + (size_t)r));
                float at = acc[t];
                at = fmaf(b0, lv.x, at);
                at = fmaf(b1, lv.y, at);
                at = fmaf(b2, lv.z, at);
                at = fmaf(b3, lv.w, at);
                acc[t] = at;
            }
        }
    }
    for (int t = 0; t < tm; ++t) {
        const float tot = warp_reduce_sum_f32(acc[t]);
        if (lane == 0) {
            out_hv[(size_t)(t0 + t) * out_tok_stride] = tot;
        }
    }
}

__global__ void k_glm53_mla_project_v_fp8_b128_batch(
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scale_inv,
    const float* __restrict__ lut_f32,
    const float* __restrict__ out_latent_batch,
    float* __restrict__ out_concat_batch,
    int m_batch,
    int n_head,
    int v_head_dim,
    int w_head_stride,
    int v_row_offset,
    int kv_lora_rank
) {
    __shared__ __align__(16) float s_e4m3_f32[256];
    const int h = (int)blockIdx.x;
    const int t0 = (int)blockIdx.z << 4;
    if (h >= n_head || t0 >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    if (tid < 64) {
        const float4* src = (const float4*)(lut_f32 + 2048);
        ((float4*)s_e4m3_f32)[tid] = __ldg(src + tid);
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v = (int)blockIdx.y * ((int)blockDim.x >> 5) + wid;
    if (v >= v_head_dim) {
        return;
    }
    const int tm = ((m_batch - t0) < 16) ? (m_batch - t0) : 16;
    const int scale_cols = (kv_lora_rank + 127) >> 7;
    const size_t wr = (size_t)h * (size_t)w_head_stride + (size_t)v_row_offset + (size_t)v;
    const uint8_t* wrow = qweight + wr * (size_t)kv_lora_rank;
    const float* srow = scale_inv + (wr >> 7) * (size_t)scale_cols;
    const size_t lat_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
    const float* lat_h = out_latent_batch + (size_t)h * (size_t)kv_lora_rank;
    const size_t out_tok_stride = (size_t)n_head * (size_t)v_head_dim;
    float* out_hv = out_concat_batch + (size_t)h * (size_t)v_head_dim + (size_t)v;

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        acc[t] = 0.0f;
    }
    if ((kv_lora_rank & 127) == 0) {
        for (int bc = 0; bc < scale_cols; ++bc) {
            const float sc = __ldg(srow + bc);
            const int r = (bc << 7) + (lane << 2);
            const uint32_t w4 = __ldg((const uint32_t*)(wrow + r));
            const float b0 = s_e4m3_f32[w4 & 0xFFu] * sc;
            const float b1 = s_e4m3_f32[(w4 >> 8) & 0xFFu] * sc;
            const float b2 = s_e4m3_f32[(w4 >> 16) & 0xFFu] * sc;
            const float b3 = s_e4m3_f32[w4 >> 24] * sc;
            for (int t = 0; t < tm; ++t) {
                const float4 lv = __ldg((const float4*)(lat_h + (size_t)(t0 + t) * lat_tok_stride + (size_t)r));
                float at = acc[t];
                at = fmaf(b0, lv.x, at);
                at = fmaf(b1, lv.y, at);
                at = fmaf(b2, lv.z, at);
                at = fmaf(b3, lv.w, at);
                acc[t] = at;
            }
        }
    } else {
        for (int r = lane; r < kv_lora_rank; r += 32) {
            const float w = s_e4m3_f32[__ldg(wrow + r)] * __ldg(srow + (r >> 7));
            for (int t = 0; t < tm; ++t) {
                acc[t] = fmaf(w, __ldg(lat_h + (size_t)(t0 + t) * lat_tok_stride + (size_t)r), acc[t]);
            }
        }
    }
    for (int t = 0; t < tm; ++t) {
        const float tot = warp_reduce_sum_f32(acc[t]);
        if (lane == 0) {
            out_hv[(size_t)(t0 + t) * out_tok_stride] = tot;
        }
    }
}

__global__ void k_glm53_mla_project_v_bf16_batch(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ out_latent_batch,
    float* __restrict__ out_concat_batch,
    int m_batch,
    int n_head,
    int v_head_dim,
    int w_head_stride,
    int v_row_offset,
    int kv_lora_rank
) {
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v = (int)blockIdx.y * ((int)blockDim.x >> 5) + wid;
    const int t0 = (int)blockIdx.z << 4;
    if (h >= n_head || v >= v_head_dim || t0 >= m_batch) {
        return;
    }
    const int tm = ((m_batch - t0) < 16) ? (m_batch - t0) : 16;
    const uint16_t* wrow = w_bf16
        + ((size_t)h * (size_t)w_head_stride + (size_t)v_row_offset + (size_t)v)
        * (size_t)kv_lora_rank;
    const size_t lat_tok_stride = (size_t)n_head * (size_t)kv_lora_rank;
    const float* lat_h = out_latent_batch + (size_t)h * (size_t)kv_lora_rank;
    const size_t out_tok_stride = (size_t)n_head * (size_t)v_head_dim;
    float* out_hv = out_concat_batch + (size_t)h * (size_t)v_head_dim + (size_t)v;

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        acc[t] = 0.0f;
    }
    if ((kv_lora_rank & 7) == 0) {
        const int n_vec = kv_lora_rank >> 3;
        const uint4* wv_ptr = (const uint4*)wrow;
        for (int vi = lane; vi < n_vec; vi += 32) {
            const uint4 w8 = __ldg(wv_ptr + vi);
            const float f0 = __uint_as_float((w8.x & 0xFFFFu) << 16);
            const float f1 = __uint_as_float(w8.x & 0xFFFF0000u);
            const float f2 = __uint_as_float((w8.y & 0xFFFFu) << 16);
            const float f3 = __uint_as_float(w8.y & 0xFFFF0000u);
            const float f4 = __uint_as_float((w8.z & 0xFFFFu) << 16);
            const float f5 = __uint_as_float(w8.z & 0xFFFF0000u);
            const float f6 = __uint_as_float((w8.w & 0xFFFFu) << 16);
            const float f7 = __uint_as_float(w8.w & 0xFFFF0000u);
            const int r = vi << 3;
            for (int t = 0; t < tm; ++t) {
                const float* lt = lat_h + (size_t)(t0 + t) * lat_tok_stride + (size_t)r;
                const float4 la = __ldg((const float4*)lt);
                const float4 lb = __ldg((const float4*)(lt + 4));
                float at = acc[t];
                at = fmaf(f0, la.x, at);
                at = fmaf(f1, la.y, at);
                at = fmaf(f2, la.z, at);
                at = fmaf(f3, la.w, at);
                at = fmaf(f4, lb.x, at);
                at = fmaf(f5, lb.y, at);
                at = fmaf(f6, lb.z, at);
                at = fmaf(f7, lb.w, at);
                acc[t] = at;
            }
        }
    } else {
        for (int r = lane; r < kv_lora_rank; r += 32) {
            const float w = __uint_as_float(((uint32_t)__ldg(wrow + r)) << 16);
            for (int t = 0; t < tm; ++t) {
                acc[t] = fmaf(w, __ldg(lat_h + (size_t)(t0 + t) * lat_tok_stride + (size_t)r), acc[t]);
            }
        }
    }
    for (int t = 0; t < tm; ++t) {
        const float tot = warp_reduce_sum_f32(acc[t]);
        if (lane == 0) {
            out_hv[(size_t)(t0 + t) * out_tok_stride] = tot;
        }
    }
}

__global__ void k_glm53_mla_q8_splitk_f32(
    const float* __restrict__ q_abs,
    const float* __restrict__ q_pe,
    const int8_t* __restrict__ kv_q8_cache,
    const half* __restrict__ kv_scales_f16,
    const half* __restrict__ k_pe_f16_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ d_pos,
    const int* __restrict__ sel_pos,
    const int* __restrict__ d_sel_len,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    float* __restrict__ out_latent,
    int n_head,
    int n_splits,
    int kv_lora_rank,
    int rope_dim,
    float kq_scale
) {
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int sp = ((int)blockIdx.y << 2) + (tid >> 5);
    const int lane = tid & 31;
    if (h >= n_head || sp >= n_splits) {
        return;
    }

    const int n_sel_custom = (d_sel_len != nullptr) ? __ldg(d_sel_len) : 0;
    const int use_indexed = (n_sel_custom > 0);
    const int n_sel = use_indexed ? n_sel_custom : (__ldg(d_pos) + 1);
    const size_t sp_idx = (size_t)h * (size_t)n_splits + (size_t)sp;
    if (n_sel <= 0) {
        if (lane == 0) {
            partial_lse[sp_idx] = -1.0e30f;
        }
        return;
    }
    const int direct_single = (n_sel <= 128 && out_latent != nullptr);
    if (direct_single && sp > 0) {
        return;
    }
    const int chunk = (n_splits == 8) ? ((n_sel + 7) >> 3) : ((n_sel + n_splits - 1) / n_splits);
    const int si_start = direct_single ? 0 : (sp * chunk);
    const int si_end = direct_single
        ? n_sel
        : (((si_start + chunk) < n_sel) ? (si_start + chunk) : n_sel);
    if (si_start >= si_end) {
        if (lane == 0) {
            partial_lse[sp_idx] = -1.0e30f;
        }
        return;
    }

    const int n_groups = kv_lora_rank >> 5;
    const float* qa = q_abs + (size_t)h * (size_t)kv_lora_rank;
    const float* qp = q_pe + (size_t)h * (size_t)rope_dim;
    float* oh = direct_single
        ? (out_latent + (size_t)h * (size_t)kv_lora_rank)
        : (partial_out + sp_idx * (size_t)kv_lora_rank);

    if (kv_lora_rank <= 512 && (kv_lora_rank & 127) == 0 && rope_dim <= 64) {
        const int n_passes = kv_lora_rank >> 7;
        float qa_reg[16];
        float acc[16];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p < n_passes) {
                const int r_base = (p << 7) + (lane << 2);
                const float4 qv = __ldg((const float4*)(qa + r_base));
                qa_reg[p * 4 + 0] = qv.x;
                qa_reg[p * 4 + 1] = qv.y;
                qa_reg[p * 4 + 2] = qv.z;
                qa_reg[p * 4 + 3] = qv.w;
            }
            acc[p * 4 + 0] = 0.0f;
            acc[p * 4 + 1] = 0.0f;
            acc[p * 4 + 2] = 0.0f;
            acc[p * 4 + 3] = 0.0f;
        }
        const float qp0 = (lane < rope_dim) ? __ldg(qp + lane) : 0.0f;
        const float qp1 = ((lane + 32) < rope_dim) ? __ldg(qp + lane + 32) : 0.0f;
        const int g_lane = lane >> 3;

        float max_s = -1.0e30f;
        float denom = 0.0f;
        for (int si = si_start; si < si_end; ++si) {
            const int t = use_indexed
                ? __ldg(sel_pos + si)
                : (__ldg(block_table + (si >> 4)) * 16 + (si & 15));
            const uint32_t* qent_u32 =
                (const uint32_t*)(kv_q8_cache + (size_t)t * (size_t)kv_lora_rank);
            const half* sent = kv_scales_f16 + (size_t)t * (size_t)n_groups;
            const half* kent = k_pe_f16_cache + (size_t)t * (size_t)rope_dim;

            uint32_t pk[4];
            float sc_arr[4];
            float dot = 0.0f;
            for (int p = 0; p < n_passes; ++p) {
                const uint32_t w4 = __ldg(qent_u32 + (p << 5) + lane);
                const float sc = __half2float(__ldg(sent + (p << 2) + g_lane));
                pk[p] = w4;
                sc_arr[p] = sc;
                const float b0 = (float)(int8_t)(w4 & 0xFFu);
                const float b1 = (float)(int8_t)((w4 >> 8) & 0xFFu);
                const float b2 = (float)(int8_t)((w4 >> 16) & 0xFFu);
                const float b3 = (float)(int8_t)(w4 >> 24);
                const float d4 = fmaf(
                    qa_reg[p * 4 + 0],
                    b0,
                    fmaf(
                        qa_reg[p * 4 + 1],
                        b1,
                        fmaf(qa_reg[p * 4 + 2], b2, qa_reg[p * 4 + 3] * b3)
                    )
                );
                dot = fmaf(d4, sc, dot);
            }
            if (lane < rope_dim) {
                dot = fmaf(qp0, __half2float(__ldg(kent + lane)), dot);
            }
            if ((lane + 32) < rope_dim) {
                dot = fmaf(qp1, __half2float(__ldg(kent + lane + 32)), dot);
            }
            const float sc_val = __shfl_sync(0xffffffffu, warp_reduce_sum_f32(dot), 0) * kq_scale;
            const int is_first = (si == si_start);
            const float new_max = is_first ? sc_val : fmaxf(max_s, sc_val);
            const float alpha = is_first ? 0.0f : expf(max_s - new_max);
            const float beta = expf(sc_val - new_max);
            denom = denom * alpha + beta;
            max_s = new_max;
            for (int p = 0; p < n_passes; ++p) {
                const uint32_t w4 = pk[p];
                const float bsc = beta * sc_arr[p];
                acc[p * 4 + 0] = fmaf(bsc, (float)(int8_t)(w4 & 0xFFu), acc[p * 4 + 0] * alpha);
                acc[p * 4 + 1] = fmaf(bsc, (float)(int8_t)((w4 >> 8) & 0xFFu), acc[p * 4 + 1] * alpha);
                acc[p * 4 + 2] = fmaf(bsc, (float)(int8_t)((w4 >> 16) & 0xFFu), acc[p * 4 + 2] * alpha);
                acc[p * 4 + 3] = fmaf(bsc, (float)(int8_t)(w4 >> 24), acc[p * 4 + 3] * alpha);
            }
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int p = 0; p < n_passes; ++p) {
            const int r_base = (p << 7) + (lane << 2);
            float4 outv;
            outv.x = acc[p * 4 + 0] * inv_d;
            outv.y = acc[p * 4 + 1] * inv_d;
            outv.z = acc[p * 4 + 2] * inv_d;
            outv.w = acc[p * 4 + 3] * inv_d;
            *(float4*)(oh + r_base) = outv;
        }
        if (lane == 0) {
            partial_lse[sp_idx] = direct_single ? -2.0e30f : (max_s + logf(denom));
        }
        return;
    }

    for (int r = lane; r < kv_lora_rank; r += 32) {
        oh[r] = 0.0f;
    }
    float max_s = -1.0e30f;
    float denom = 0.0f;
    for (int si = si_start; si < si_end; ++si) {
        const int t = use_indexed
            ? __ldg(sel_pos + si)
            : (__ldg(block_table + (si >> 4)) * 16 + (si & 15));
        const int8_t* qent = kv_q8_cache + (size_t)t * (size_t)kv_lora_rank;
        const half* sent = kv_scales_f16 + (size_t)t * (size_t)n_groups;
        const half* kent = k_pe_f16_cache + (size_t)t * (size_t)rope_dim;
        float dot = 0.0f;
        for (int r = lane; r < kv_lora_rank; r += 32) {
            dot = fmaf(qa[r], (float)qent[r] * __half2float(sent[r >> 5]), dot);
        }
        for (int r = lane; r < rope_dim; r += 32) {
            dot = fmaf(qp[r], __half2float(kent[r]), dot);
        }
        const float sc_val = __shfl_sync(0xffffffffu, warp_reduce_sum_f32(dot), 0) * kq_scale;
        const int is_first = (si == si_start);
        const float new_max = is_first ? sc_val : fmaxf(max_s, sc_val);
        const float alpha = is_first ? 0.0f : expf(max_s - new_max);
        const float beta = expf(sc_val - new_max);
        denom = denom * alpha + beta;
        max_s = new_max;
        for (int r = lane; r < kv_lora_rank; r += 32) {
            const float dv = (float)qent[r] * __half2float(sent[r >> 5]);
            oh[r] = fmaf(beta, dv, oh[r] * alpha);
        }
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int r = lane; r < kv_lora_rank; r += 32) {
        oh[r] *= inv_d;
    }
    if (lane == 0) {
        partial_lse[sp_idx] = direct_single ? -2.0e30f : (max_s + logf(denom));
    }
}

__global__ void k_glm53_mla_q8_splitk_combine_f32(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    float* __restrict__ out_latent,
    int n_head,
    int n_splits,
    int kv_lora_rank
) {
    const int h = (int)blockIdx.x;
    if (h >= n_head) {
        return;
    }
    const size_t h_base = (size_t)h * (size_t)n_splits;
    if (__ldg(partial_lse + h_base) < -1.5e30f) {
        return;
    }
    const int tid = (int)threadIdx.x;
    float lse[16];
    float max_lse = -1.0e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float v = __ldg(partial_lse + h_base + (size_t)s);
        lse[s] = v;
        if (v > max_lse) {
            max_lse = v;
        }
    }
    float w[16];
    float sum_w = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ws = (lse[s] > -1.0e29f) ? expf(lse[s] - max_lse) : 0.0f;
        w[s] = ws;
        sum_w += ws;
    }
    const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    float* dst = out_latent + (size_t)h * (size_t)kv_lora_rank;
    for (int r = tid; r < kv_lora_rank; r += (int)blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            if (w[s] > 0.0f) {
                acc = fmaf(
                    w[s],
                    __ldg(partial_out + (h_base + (size_t)s) * (size_t)kv_lora_rank + (size_t)r),
                    acc
                );
            }
        }
        dst[r] = acc * inv_w;
    }
}

__global__ void k_glm53_vec_add2_f32(
    float* __restrict__ dst,
    const float* __restrict__ src_a,
    const float* __restrict__ src_b,
    int n
) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < n) {
        dst[idx] += src_a[idx] + src_b[idx];
    }
}

__global__ void k_glm53_idx_k_q8_paged_dequant_f16(
    const int8_t* __restrict__ k_q8_items,
    const half* __restrict__ k_scales_f16,
    const int* __restrict__ block_table,
    half* __restrict__ out_k_f16,
    int item_start,
    int cur_bk,
    int cur_bk_pad,
    int head_dim
) {
    const int idx = (int)blockIdx.x;
    if (idx >= cur_bk_pad) {
        return;
    }
    const int tid = (int)threadIdx.x;
    half* dst = out_k_f16 + (size_t)idx * (size_t)head_dim;
    if (idx >= cur_bk) {
        const half z = __float2half(0.0f);
        for (int d = tid; d < head_dim; d += (int)blockDim.x) {
            dst[d] = z;
        }
        return;
    }
    const int item = item_start + idx;
    const int phys = (block_table != nullptr)
        ? ((__ldg(block_table + (item >> 4)) << 4) | (item & 15))
        : item;
    const int n_groups = head_dim >> 5;
    const int8_t* kq = k_q8_items + (size_t)phys * (size_t)head_dim;
    const half* ks = k_scales_f16 + (size_t)phys * (size_t)n_groups;
    for (int d = tid; d < head_dim; d += (int)blockDim.x) {
        const float v = (float)__ldg(kq + d) * __half2float(__ldg(ks + (d >> 5)));
        dst[d] = __float2half(v);
    }
}

__global__ void k_glm53_idx_relu_reduce_f32(
    const float* __restrict__ dots_f32,
    const float* __restrict__ weights_proj_batch,
    const int* __restrict__ q_seq_lens,
    float* __restrict__ scores_batch,
    int m_q,
    int n_heads,
    int head_dim,
    int max_seq_len,
    int item_start,
    int cur_bk,
    int dot_stride
) {
    __shared__ float s_wp[64];
    const int qi = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int j = (int)blockIdx.x * (int)blockDim.x + tid;
    if (qi >= m_q) {
        return;
    }
    const float scale = rsqrtf((float)(n_heads * head_dim));
    const float* wp_row = weights_proj_batch + (size_t)qi * (size_t)n_heads;
    const int use_smem_wp = (n_heads <= 64);
    if (use_smem_wp) {
        if (tid < n_heads) {
            s_wp[tid] = __ldg(wp_row + tid) * scale;
        }
        __syncthreads();
    }
    if (j >= cur_bk) {
        return;
    }
    const int item = item_start + j;
    const int seq_len = (q_seq_lens != nullptr) ? __ldg(q_seq_lens + qi) : max_seq_len;
    if (item >= seq_len || item >= max_seq_len) {
        return;
    }
    const float* d_base = dots_f32 + (size_t)qi * (size_t)n_heads * (size_t)dot_stride + (size_t)j;
    float acc = 0.0f;
    if (use_smem_wp) {
        for (int h = 0; h < n_heads; ++h) {
            const float dv = __ldg(d_base + (size_t)h * (size_t)dot_stride);
            if (dv > 0.0f) {
                acc = fmaf(dv, s_wp[h], acc);
            }
        }
    } else {
        for (int h = 0; h < n_heads; ++h) {
            const float dv = __ldg(d_base + (size_t)h * (size_t)dot_stride);
            if (dv > 0.0f) {
                acc = fmaf(dv, __ldg(wp_row + h) * scale, acc);
            }
        }
    }
    scores_batch[(size_t)qi * (size_t)max_seq_len + (size_t)item] = acc;
}

__global__ void k_glm53_mla_pack_q_f16(
    const float* __restrict__ q_abs_batch,
    const float* __restrict__ q_pe_batch,
    half* __restrict__ out_q_pack_f16,
    int m_batch,
    int n_head,
    int kv_lora_rank,
    int rope_dim
) {
    const int h = (int)blockIdx.x;
    const int q_idx = (int)blockIdx.y;
    if (h >= n_head || q_idx >= m_batch) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const size_t qh = (size_t)q_idx * (size_t)n_head + (size_t)h;
    const int qk_lat = kv_lora_rank + rope_dim;
    const float* qa = q_abs_batch + qh * (size_t)kv_lora_rank;
    const float* qp = q_pe_batch + qh * (size_t)rope_dim;
    half* dst = out_q_pack_f16 + qh * (size_t)qk_lat;
    for (int d = tid; d < kv_lora_rank; d += (int)blockDim.x) {
        dst[d] = __float2half(__ldg(qa + d));
    }
    for (int d = tid; d < rope_dim; d += (int)blockDim.x) {
        dst[kv_lora_rank + d] = __float2half(__ldg(qp + d));
    }
}

__global__ void k_glm53_mla_dequant_kv_pack_vt_f16(
    const int8_t* __restrict__ kv_q8_cache,
    const half* __restrict__ kv_scales_f16,
    const half* __restrict__ k_pe_f16_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ batch_sel_pos,
    const int* __restrict__ batch_sel_len,
    int sel_stride,
    int use_indexed,
    int n_kv_causal,
    half* __restrict__ out_k_pack_f16,
    half* __restrict__ out_v_t_f16,
    int batch_b,
    int s_pad,
    int kv_lora_rank,
    int rope_dim
) {
    __shared__ int s_phys[16];
    __shared__ half s_tile[128][17];
    const int j0 = (int)blockIdx.x << 4;
    const int b = (int)blockIdx.y;
    if (b >= batch_b || j0 >= s_pad) {
        return;
    }
    const int tid = (int)threadIdx.x;
    const int n_valid = use_indexed ? __ldg(batch_sel_len + b) : n_kv_causal;
    if (tid < 16) {
        const int j = j0 + tid;
        if (j < n_valid && j < s_pad) {
            if (use_indexed) {
                s_phys[tid] = __ldg(batch_sel_pos + (size_t)b * (size_t)sel_stride + (size_t)j);
            } else {
                s_phys[tid] = (block_table != nullptr)
                    ? ((__ldg(block_table + (j >> 4)) << 4) | (j & 15))
                    : j;
            }
        } else {
            s_phys[tid] = -1;
        }
    }
    __syncthreads();

    const int qk_lat = kv_lora_rank + rope_dim;
    const int n_groups = kv_lora_rank >> 5;
    half* k_base = out_k_pack_f16 + (size_t)b * (size_t)s_pad * (size_t)qk_lat;
    half* vt_base = out_v_t_f16 + (size_t)b * (size_t)kv_lora_rank * (size_t)s_pad;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dr = lane << 2;
    const int col_j = tid & 15;
    const int row_base = tid >> 4;
    const half z = __float2half(0.0f);

    for (int r0 = 0; r0 < kv_lora_rank; r0 += 128) {
        const int r_lim = ((kv_lora_rank - r0) < 128) ? (kv_lora_rank - r0) : 128;
        if (dr < r_lim) {
            for (int pass = 0; pass < 2; ++pass) {
                const int lj = wid + (pass << 3);
                const int j = j0 + lj;
                const int phys = s_phys[lj];
                half h0 = z;
                half h1 = z;
                half h2 = z;
                half h3 = z;
                if (phys >= 0) {
                    const int r = r0 + dr;
                    const uint32_t w4 = __ldg(
                        (const uint32_t*)(kv_q8_cache + (size_t)phys * (size_t)kv_lora_rank + (size_t)r)
                    );
                    const float sc = __half2float(
                        __ldg(kv_scales_f16 + (size_t)phys * (size_t)n_groups + (size_t)(r >> 5))
                    );
                    h0 = __float2half((float)(int8_t)(w4 & 0xFFu) * sc);
                    h1 = __float2half((float)(int8_t)((w4 >> 8) & 0xFFu) * sc);
                    h2 = __float2half((float)(int8_t)((w4 >> 16) & 0xFFu) * sc);
                    h3 = __float2half((float)(int8_t)(w4 >> 24) * sc);
                }
                if (j < s_pad) {
                    half* kdst = k_base + (size_t)j * (size_t)qk_lat + (size_t)(r0 + dr);
                    kdst[0] = h0;
                    kdst[1] = h1;
                    kdst[2] = h2;
                    kdst[3] = h3;
                }
                s_tile[dr + 0][lj] = h0;
                s_tile[dr + 1][lj] = h1;
                s_tile[dr + 2][lj] = h2;
                s_tile[dr + 3][lj] = h3;
            }
        }
        __syncthreads();
        const int j_out = j0 + col_j;
        if (j_out < s_pad) {
            for (int r_in = row_base; r_in < r_lim; r_in += 16) {
                vt_base[(size_t)(r0 + r_in) * (size_t)s_pad + (size_t)j_out] = s_tile[r_in][col_j];
            }
        }
        __syncthreads();
    }

    if (rope_dim > 0) {
        for (int lj = wid; lj < 16; lj += 8) {
            const int j = j0 + lj;
            if (j < s_pad) {
                const int phys = s_phys[lj];
                half* kdst = k_base + (size_t)j * (size_t)qk_lat + (size_t)kv_lora_rank;
                if (phys >= 0) {
                    const half* kpe = k_pe_f16_cache + (size_t)phys * (size_t)rope_dim;
                    for (int d = lane; d < rope_dim; d += 32) {
                        kdst[d] = __ldg(kpe + d);
                    }
                } else {
                    for (int d = lane; d < rope_dim; d += 32) {
                        kdst[d] = z;
                    }
                }
            }
        }
    }
}

__global__ void k_glm53_mla_softmax_f32_to_f16(
    float* __restrict__ scores_f32,
    half* __restrict__ probs_f16,
    const int* __restrict__ batch_pos,
    const int* __restrict__ batch_sel_len,
    int m_tokens,
    int n_head,
    int s_pad,
    float kq_scale,
    int use_indexed
) {
    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_bcast_max;
    __shared__ float s_bcast_inv;
    const int row = (int)blockIdx.x;
    const int total_rows = m_tokens * n_head;
    if (row >= total_rows) {
        return;
    }
    const int ti = row / n_head;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    int v_len = use_indexed
        ? __ldg(batch_sel_len + ti)
        : (__ldg(batch_pos + ti) + 1);
    if (v_len < 0) {
        v_len = 0;
    }
    if (v_len > s_pad) {
        v_len = s_pad;
    }
    float* s_row = scores_f32 + (size_t)row * (size_t)s_pad;
    half* p_row = probs_f16 + (size_t)row * (size_t)s_pad;
    const half z = __float2half(0.0f);
    if (v_len == 0) {
        for (int j = tid; j < s_pad; j += 128) {
            p_row[j] = z;
        }
        return;
    }

    float local_max = -1.0e30f;
    for (int j = tid; j < v_len; j += 128) {
        const float sv = s_row[j] * kq_scale;
        if (sv > local_max) {
            local_max = sv;
        }
    }
    local_max = warp_reduce_max_f32(local_max);
    if (lane == 0) {
        s_max[wid] = local_max;
    }
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 4) ? s_max[lane] : -1.0e30f;
        m = warp_reduce_max_f32(m);
        if (lane == 0) {
            s_bcast_max = m;
        }
    }
    __syncthreads();

    const float row_max = s_bcast_max;
    float local_sum = 0.0f;
    for (int j = tid; j < v_len; j += 128) {
        const float e = expf(s_row[j] * kq_scale - row_max);
        s_row[j] = e;
        local_sum += e;
    }
    local_sum = warp_reduce_sum_f32(local_sum);
    if (lane == 0) {
        s_sum[wid] = local_sum;
    }
    __syncthreads();
    if (wid == 0) {
        float sm = (lane < 4) ? s_sum[lane] : 0.0f;
        sm = warp_reduce_sum_f32(sm);
        if (lane == 0) {
            s_bcast_inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_d = s_bcast_inv;
    for (int j = tid; j < s_pad; j += 128) {
        p_row[j] = (j < v_len) ? __float2half(s_row[j] * inv_d) : z;
    }
}

__device__ __forceinline__ uint32_t glm53_f32_total_order_u32(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__global__ void k_glm53_idx_topk_radix_i32(
    const float* __restrict__ scores_batch,
    const int* __restrict__ q_seq_lens,
    const int* __restrict__ block_table,
    int* __restrict__ out_sel_pos,
    int m_q,
    int max_seq_len,
    int sel_lim,
    int sel_stride
) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_eq[8];
    __shared__ uint32_t s_warp_keep[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_out_pos;
    __shared__ uint32_t s_eq_left;

    const int qi = (int)blockIdx.x;
    if (qi >= m_q || max_seq_len <= 0 || sel_lim <= 0 || sel_stride <= 0) {
        return;
    }
    int seq_len = (q_seq_lens != nullptr) ? __ldg(q_seq_lens + qi) : max_seq_len;
    if (seq_len < 0) {
        seq_len = 0;
    }
    if (seq_len > max_seq_len) {
        seq_len = max_seq_len;
    }
    int take = (seq_len < sel_lim) ? seq_len : sel_lim;
    if (take > sel_stride) {
        take = sel_stride;
    }
    if (take <= 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    int* out_row = out_sel_pos + (size_t)qi * (size_t)sel_stride;

    if (seq_len <= take) {
        for (int t = tid; t < take; t += 256) {
            const int phys = (block_table != nullptr)
                ? ((__ldg(block_table + (t >> 4)) << 4) | (t & 15))
                : t;
            out_row[t] = phys;
        }
        return;
    }

    const float* row_sc = scores_batch + (size_t)qi * (size_t)max_seq_len;
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)take;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - (pass << 3);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t cur_prefix = s_prefix;
        const uint32_t cur_rem = s_rem;
        s_hist[tid] = 0u;
        __syncthreads();

        for (int t = tid; t < seq_len; t += 256) {
            const uint32_t k = glm53_f32_total_order_u32(__ldg(row_sc + t));
            if ((k & mask) == cur_prefix) {
                const uint32_t b = (k >> shift) & 0xFFu;
                const uint32_t active = __activemask();
                const uint32_t peers = __match_any_sync(active, b);
                if ((__ffs((int)peers) - 1) == lane) {
                    atomicAdd(&s_hist[b], (uint32_t)__popc(peers));
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t cum = 0u;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (cum + c >= cur_rem) {
                    chosen = (uint32_t)b;
                    break;
                }
                cum += c;
            }
            s_prefix = cur_prefix | (chosen << shift);
            s_rem = cur_rem - cum;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const uint32_t eq_need = s_rem;
    if (tid == 0) {
        s_out_pos = 0u;
        s_eq_left = eq_need;
    }
    __syncthreads();

    const uint32_t lane_mask = (1u << lane) - 1u;
    for (int t0 = 0; t0 < seq_len; t0 += 256) {
        const uint32_t base_out = s_out_pos;
        const uint32_t cur_eq_left = s_eq_left;
        __syncthreads();
        if (base_out >= (uint32_t)take) {
            break;
        }

        const int t = t0 + tid;
        int is_gt = 0;
        int is_eq = 0;
        if (t < seq_len) {
            const uint32_t k = glm53_f32_total_order_u32(__ldg(row_sc + t));
            is_gt = (k > thresh) ? 1 : 0;
            is_eq = (k == thresh) ? 1 : 0;
        }

        const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq != 0);
        const uint32_t eq_in_warp = (uint32_t)__popc(eq_ballot & lane_mask);
        if (lane == 0) {
            s_warp_eq[wid] = (uint32_t)__popc(eq_ballot);
        }
        __syncthreads();

        uint32_t eq_warp_base = 0u;
        uint32_t eq_block_tot = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t wc = s_warp_eq[w];
            if (w < wid) {
                eq_warp_base += wc;
            }
            eq_block_tot += wc;
        }
        const uint32_t eq_rank = eq_warp_base + eq_in_warp;
        const int keep = is_gt || (is_eq && (eq_rank < cur_eq_left));

        const uint32_t keep_ballot = __ballot_sync(0xFFFFFFFFu, keep != 0);
        const uint32_t keep_in_warp = (uint32_t)__popc(keep_ballot & lane_mask);
        if (lane == 0) {
            s_warp_keep[wid] = (uint32_t)__popc(keep_ballot);
        }
        __syncthreads();

        uint32_t keep_warp_base = 0u;
        uint32_t keep_block_tot = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t wc = s_warp_keep[w];
            if (w < wid) {
                keep_warp_base += wc;
            }
            keep_block_tot += wc;
        }
        if (keep) {
            const uint32_t out_idx = base_out + keep_warp_base + keep_in_warp;
            if (out_idx < (uint32_t)take) {
                const int phys = (block_table != nullptr)
                    ? ((__ldg(block_table + (t >> 4)) << 4) | (t & 15))
                    : t;
                out_row[out_idx] = phys;
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_out_pos = base_out + keep_block_tot;
            s_eq_left = (cur_eq_left > eq_block_tot) ? (cur_eq_left - eq_block_tot) : 0u;
        }
        __syncthreads();
    }
}

}
