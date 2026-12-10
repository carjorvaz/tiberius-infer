#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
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

__device__ __forceinline__ uint32_t ergo_parity_sign8(uint32_t s7) {
    return s7 | (((uint32_t)__popc(s7) & 1u) << 7);
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

extern "C" {

__global__ void k_ergo_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ double s_warp[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;

    double local_sq = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        double v = (double)x[i];
        local_sq += v * v;
    }
    local_sq = warp_reduce_sum_f64(local_sq);
    if (lane == 0) {
        s_warp[wid] = local_sq;
    }
    __syncthreads();

    double total_sq = 0.0;
    if (wid == 0) {
        total_sq = (lane < n_warps) ? s_warp[lane] : 0.0;
        total_sq = warp_reduce_sum_f64(total_sq);
        if (lane == 0) {
            s_warp[0] = rsqrt((total_sq / (double)n) + (double)eps);
        }
    }
    __syncthreads();

    const double inv = s_warp[0];
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = (float)((double)x[i] * inv * (double)w[i]);
    }
}

__global__ void k_ergo_qk_norm_rope_f32(
    float* __restrict__ x,
    const float* __restrict__ w,
    int n_heads,
    int head_dim,
    int pos,
    float rope_theta,
    float eps,
    int apply_rope
) {
    __shared__ double s_warp[32];
    const int h = blockIdx.x;
    if (h >= n_heads) {
        return;
    }
    float* head = x + (size_t)h * (size_t)head_dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;

    double local_sq = 0.0;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        double v = (double)head[i];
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
            s_warp[0] = rsqrt((tot / (double)head_dim) + (double)eps);
        }
    }
    __syncthreads();

    const double inv = s_warp[0];
    for (int i = tid; i < head_dim; i += blockDim.x) {
        head[i] = (float)((double)head[i] * inv * (double)w[i]);
    }
    __syncthreads();

    if (apply_rope != 0) {
        const int half = head_dim >> 1;
        for (int pair = tid; pair < half; pair += blockDim.x) {
            const double freq = pow((double)rope_theta, -2.0 * (double)pair / (double)head_dim);
            const double angle = (double)pos * freq;
            const double c = cos(angle);
            const double s = sin(angle);
            const double x0 = (double)head[pair];
            const double x1 = (double)head[pair + half];
            head[pair] = (float)(x0 * c - x1 * s);
            head[pair + half] = (float)(x0 * s + x1 * c);
        }
    }
}

__global__ void k_ergo_gated_residual_f32(
    float* __restrict__ h,
    const float* __restrict__ post_x,
    const float* __restrict__ gate_s,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const double s = (double)gate_s[idx];
    const double sig = 1.0 / (1.0 + exp(-s));
    const double rem = fmax(0.0, 1.0 - sig * sig);
    const double keep = sqrt(rem);
    h[idx] = (float)(sig * (double)post_x[idx] + keep * (double)h[idx]);
}

__global__ void k_ergo_gqa_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int pos,
    int window,
    int kv_ring_len
) {
    const int h = blockIdx.x;
    if (h >= n_head) {
        return;
    }
    const int g = n_head / n_head_kv;
    const int kvh = h / g;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    const float* qh = q + (size_t)h * (size_t)head_dim;
    float* oh = out + (size_t)h * (size_t)head_dim;
    const int kv_stride = n_head_kv * head_dim;
    const int start_t = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
    const float scale = rsqrtf((float)head_dim);

    __shared__ float s_warp[32];
    __shared__ float s_score;
    float max_score = -1.0e30f;

    for (int t = start_t; t <= pos; ++t) {
        const int slot = (window > 0) ? (t % kv_ring_len) : t;
        const float* kh = k_cache + (size_t)slot * (size_t)kv_stride + (size_t)kvh * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot += qh[d] * kh[d];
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
                s_score = tot * scale;
            }
        }
        __syncthreads();
        max_score = fmaxf(max_score, s_score);
    }

    float denom = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        oh[d] = 0.0f;
    }
    __syncthreads();

    for (int t = start_t; t <= pos; ++t) {
        const int slot = (window > 0) ? (t % kv_ring_len) : t;
        const float* kh = k_cache + (size_t)slot * (size_t)kv_stride + (size_t)kvh * (size_t)head_dim;
        const float* vh = v_cache + (size_t)slot * (size_t)kv_stride + (size_t)kvh * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot += qh[d] * kh[d];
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
                s_score = expf(tot * scale - max_score);
            }
        }
        __syncthreads();
        const float w = s_score;
        denom += w;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            oh[d] += w * vh[d];
        }
    }

    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        oh[d] *= inv_d;
    }
}

__global__ void k_ergo_iq2_xxs_wup_relu2_f32(
    const uint8_t* __restrict__ w_iq2xxs,
    const float* __restrict__ x,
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
        const uint8_t* blk = row_ptr + blk_idx * 66;
        const float d = __half2float(*reinterpret_cast<const half*>(blk));
        const uint8_t* sub = blk + 2 + ib32 * 8;
        const uint32_t aux0 = load_u32_unaligned(sub);
        const uint32_t aux1 = load_u32_unaligned(sub + 4);
        const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const int x_base = blk_idx * 256 + ib32 * 32;
        float sub_sum = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t gidx = (aux0 >> (8 * l)) & 0xffu;
            const uint64_t g64 = iq2xxs_grid[gidx];
            const uint32_t signs = ergo_parity_sign8((aux1 >> (7 * l)) & 127u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = (float)((g64 >> (8 * j)) & 0xffu);
                const float s = ((signs >> j) & 1u) ? -1.0f : 1.0f;
                sub_sum += (gv * s) * x[x_base + l * 8 + j];
            }
        }
        sum += db * sub_sum;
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
            const float r = fmaxf(tot, 0.0f);
            out[row] = r * r;
        }
    }
}

__global__ void k_ergo_col_wdown_sparse_f32(
    const float* __restrict__ w_col_major,
    const float* __restrict__ h,
    const int* __restrict__ active_cols,
    int n_active,
    float* __restrict__ out,
    int out_dim
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= out_dim) {
        return;
    }
    float acc = 0.0f;
    for (int idx = 0; idx < n_active; ++idx) {
        const int c = active_cols[idx];
        const float hj = h[c];
        acc += hj * w_col_major[(size_t)c * (size_t)out_dim + (size_t)r];
    }
    out[r] = acc;
}

__global__ void k_ergo_markov_bias_f32(
    const float* __restrict__ base_logits,
    const float* __restrict__ w1_row,
    const float* __restrict__ w2,
    float* __restrict__ out_logits,
    int vocab_size,
    int rank,
    float alpha
) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab_size) {
        return;
    }
    const float* w2_row = w2 + (size_t)v * (size_t)rank;
    float dot = 0.0f;
    for (int r = 0; r < rank; ++r) {
        dot += w1_row[r] * w2_row[r];
    }
    out_logits[v] = base_logits[v] + alpha * dot;
}

}
