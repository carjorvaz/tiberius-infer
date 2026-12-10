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

extern "C" {

__global__ void k_inkling2_rmsnorm_f32(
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

    if (wid == 0) {
        double tot = (lane < n_warps) ? s_warp[lane] : 0.0;
        tot = warp_reduce_sum_f64(tot);
        if (lane == 0) {
            s_warp[0] = rsqrt((tot / (double)n) + (double)eps);
        }
    }
    __syncthreads();

    const double inv = s_warp[0];
    if (w != nullptr) {
        for (int i = tid; i < n; i += blockDim.x) {
            out[i] = (float)((double)x[i] * inv * (double)w[i]);
        }
    } else {
        for (int i = tid; i < n; i += blockDim.x) {
            out[i] = (float)((double)x[i] * inv);
        }
    }
}

__global__ void k_inkling2_l2_clip_f32(
    float* __restrict__ x,
    const float* __restrict__ scale,
    int n_heads,
    int head_dim,
    float threshold
) {
    __shared__ double s_warp[32];
    const int h = blockIdx.x;
    if (h >= n_heads) {
        return;
    }
    float* head = x + (size_t)h * (size_t)head_dim;
    const float* sc = (scale != nullptr) ? (scale + (size_t)h * (size_t)head_dim) : nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;

    double local_sq = 0.0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        double v = (double)head[d];
        if (sc != nullptr) {
            v *= (double)sc[d];
            head[d] = (float)v;
        }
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
            double norm = sqrt(tot);
            double thr = (double)threshold;
            s_warp[0] = (norm > thr && norm > 0.0) ? (thr / norm) : 1.0;
        }
    }
    __syncthreads();

    const double factor = s_warp[0];
    if (factor < 1.0) {
        for (int d = tid; d < head_dim; d += blockDim.x) {
            head[d] = (float)((double)head[d] * factor);
        }
    }
}

__global__ void k_inkling2_sconv4_f32(
    const float* __restrict__ cur,
    float* __restrict__ history,
    const float* __restrict__ static_w,
    const float* __restrict__ dyn_taps,
    float* __restrict__ out,
    int n_ch,
    int n_heads,
    int has_dynamic
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_ch) {
        return;
    }
    float* h = history + (size_t)c * 3;
    const float* w = static_w + (size_t)c * 4;
    const float h0 = h[0];
    const float h1 = h[1];
    const float h2 = h[2];
    const float x0 = cur[c];

    double acc = (double)h0 * (double)w[0]
        + (double)h1 * (double)w[1]
        + (double)h2 * (double)w[2]
        + (double)x0 * (double)w[3];

    double denom = 2.23606797749978969641;
    if (has_dynamic != 0 && dyn_taps != nullptr && n_heads > 0) {
        const int hd = n_ch / n_heads;
        const int head_id = c / hd;
        const float* dt = dyn_taps + (size_t)head_id * 4;
        acc += (double)dt[0] * (double)x0
            + (double)dt[1] * (double)h2
            + (double)dt[2] * (double)h1
            + (double)dt[3] * (double)h0;
        denom = 3.0;
    }

    out[c] = (float)(((double)x0 + acc) / denom);
    h[0] = h1;
    h[1] = h2;
    h[2] = x0;
}

__global__ void k_inkling2_gqa_rel_sink_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const float* __restrict__ bias_table,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int pos,
    int window,
    int n_extent
) {
    const int h = blockIdx.x;
    if (h >= n_head) {
        return;
    }
    const int group = n_head / n_head_kv;
    const int kvh = h / group;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    const float* qh = q + (size_t)h * (size_t)head_dim;
    const float* bh = bias_table + (size_t)h * (size_t)(n_extent + 1);
    float* oh = out + (size_t)h * (size_t)head_dim;
    const int kv_stride = n_head_kv * head_dim;
    const int start_t = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
    const float scale = rsqrtf((float)head_dim);

    __shared__ float s_warp[32];
    __shared__ float s_score;
    float max_score = 0.0f;

    for (int t = start_t; t <= pos; ++t) {
        const float* kh = k_cache + (size_t)t * (size_t)kv_stride + (size_t)kvh * (size_t)head_dim;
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
                const int dist = pos - t;
                const int b_idx = (dist < n_extent) ? dist : n_extent;
                s_score = tot * scale + bh[b_idx];
            }
        }
        __syncthreads();
        max_score = fmaxf(max_score, s_score);
    }

    float denom = expf(-max_score);
    for (int d = tid; d < head_dim; d += blockDim.x) {
        oh[d] = 0.0f;
    }
    __syncthreads();

    for (int t = start_t; t <= pos; ++t) {
        const float* kh = k_cache + (size_t)t * (size_t)kv_stride + (size_t)kvh * (size_t)head_dim;
        const float* vh = v_cache + (size_t)t * (size_t)kv_stride + (size_t)kvh * (size_t)head_dim;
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
                const int dist = pos - t;
                const int b_idx = (dist < n_extent) ? dist : n_extent;
                s_score = expf((tot * scale + bh[b_idx]) - max_score);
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

__global__ void k_inkling2_situ_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n,
    float beta,
    float linear_beta
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const double g = (double)gate[idx];
    const double u = (double)up[idx];
    const double b = (double)beta;
    const double sig = 1.0 / (1.0 + exp(-g));
    const double act = b * tanh(g / b) * sig;
    double uc = u;
    if (linear_beta > 0.0f) {
        const double lb = (double)linear_beta;
        uc = lb * tanh(u / lb);
    }
    out[idx] = (float)(act * uc);
}

__global__ void __launch_bounds__(128) k_inkling2_gemv_det_kt576_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
    constexpr int KT = 576;
    constexpr int TILE_M = 4;
    __shared__ float s_x[TILE_M][KT];
    __shared__ float s_warp[TILE_M][32];

    const int row = blockIdx.x;
    const int m0 = blockIdx.y * TILE_M;
    if (row >= N || m0 >= M) {
        return;
    }
    const int m_cnt = ((M - m0) < TILE_M) ? (M - m0) : TILE_M;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    const float* w_row = w + (size_t)row * (size_t)K;

    float acc[TILE_M];
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        acc[tm] = 0.0f;
    }

    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = ((K - k0) < KT) ? (K - k0) : KT;
        for (int tm = 0; tm < m_cnt; ++tm) {
            const float* xm = x + (size_t)(m0 + tm) * (size_t)K + (size_t)k0;
            for (int j = tid; j < kl; j += blockDim.x) {
                s_x[tm][j] = xm[j];
            }
        }
        __syncthreads();

        for (int j = tid; j < kl; j += blockDim.x) {
            const float wv = w_row[k0 + j];
            #pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < m_cnt) {
                    acc[tm] += wv * s_x[tm][j];
                }
            }
        }
        __syncthreads();
    }

    for (int tm = 0; tm < m_cnt; ++tm) {
        const float ws = warp_reduce_sum_f32(acc[tm]);
        if (lane == 0) {
            s_warp[tm][wid] = ws;
        }
    }
    __syncthreads();

    if (wid == 0) {
        for (int tm = 0; tm < m_cnt; ++tm) {
            float tot = (lane < n_warps) ? s_warp[tm][lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) {
                out[(size_t)(m0 + tm) * (size_t)N + (size_t)row] = tot;
            }
        }
    }
}

__global__ void k_inkling2_dspark_rnn_step_f32(
    const float* __restrict__ z,
    float* __restrict__ state,
    float* __restrict__ markov,
    int rank
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rank) {
        return;
    }
    const double g = 1.0 / (1.0 + exp(-(double)z[r]));
    const double cand = tanh((double)z[rank + r]);
    const double prev = (double)state[r];
    state[r] = (float)(g * prev + (1.0 - g) * cand);
    markov[r] = (float)tanh((double)z[2 * rank + r]);
}

__global__ void k_inkling2_dspark_markov_logits_f32(
    const float* __restrict__ base_logits,
    const float* __restrict__ markov,
    const float* __restrict__ w2,
    const float* __restrict__ w2_b,
    float* __restrict__ out_logits,
    int vocab_size,
    int rank,
    float softcap
) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab_size) {
        return;
    }
    const float* w2_row = w2 + (size_t)v * (size_t)rank;
    double dot = (w2_b != nullptr) ? (double)w2_b[v] : 0.0;
    for (int r = 0; r < rank; ++r) {
        dot += (double)markov[r] * (double)w2_row[r];
    }
    double val = (double)base_logits[v] + dot;
    if (softcap > 0.0f) {
        const double sc = (double)softcap;
        val = sc * tanh(val / sc);
    }
    out_logits[v] = (float)val;
}

}
