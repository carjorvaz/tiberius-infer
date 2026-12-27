extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dfly21_fuse012_prep_q8(
    const float* __restrict__ embed0,
    const float* __restrict__ target_h,
    const float* __restrict__ enorm,
    const float* __restrict__ hnorm,
    float* __restrict__ cat_f32_opt,
    uint8_t* __restrict__ cat_q8_1,
    int D,
    float eps
) {
    __shared__ float sh_e[8];
    __shared__ float sh_h[8];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_u = ti_u32_uniform(D);
    const int nb = d_u >> 5;

    float sse = 0.0f;
    float ssh = 0.0f;
    for (int i = tid; i < d_u; i += 256) {
        const float ve = __ldg(embed0 + i);
        const float vh = __ldg(target_h + i);
        sse += ve * ve;
        ssh += vh * vh;
    }
    sse = hy4g_warp_sum_f32(sse);
    ssh = hy4g_warp_sum_f32(ssh);
    if (lane == 0) {
        sh_e[warp] = sse;
        sh_h[warp] = ssh;
    }
    __syncthreads();
    float re = (lane < 8) ? sh_e[lane] : 0.0f;
    float rh = (lane < 8) ? sh_h[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        re += __shfl_xor_sync(0xffffffffu, re, off);
        rh += __shfl_xor_sync(0xffffffffu, rh, off);
    }
    const float inv_e = rsqrtf(__shfl_sync(0xffffffffu, re, 0) / (float)d_u + eps);
    const float inv_h = rsqrtf(__shfl_sync(0xffffffffu, rh, 0) / (float)d_u + eps);

    hy4g_block_q8_1* qb = reinterpret_cast<hy4g_block_q8_1*>(cat_q8_1);
    for (int b = warp; b < nb; b += 8) {
        const int col = b * 32 + lane;
        const float ve = __ldg(embed0 + col) * inv_e * __ldg(enorm + col);
        if (cat_f32_opt) cat_f32_opt[col] = ve;
        hy4g_quantize_q8_1_warp32(ve, qb + b, lane);
    }
    for (int b = warp; b < nb; b += 8) {
        const int col = b * 32 + lane;
        const float vh = __ldg(target_h + col) * inv_h * __ldg(hnorm + col);
        if (cat_f32_opt) cat_f32_opt[d_u + col] = vh;
        hy4g_quantize_q8_1_warp32(vh, qb + nb + b, lane);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dfly21_fuse012_add(
    float* __restrict__ blocks,
    const float* __restrict__ fused,
    const float* __restrict__ gate0,
    const float* __restrict__ gate1,
    const float* __restrict__ gate2,
    int B,
    int D
) {
    const int d = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (d >= D) return;
    const float f = __ldg(fused + d);
    if (B > 0) blocks[d] += __ldg(gate0 + d) * f;
    if (B > 1) blocks[(size_t)D + d] += __ldg(gate1 + d) * f;
    if (B > 2) blocks[(size_t)2u * (size_t)D + d] += __ldg(gate2 + d) * f;
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dfly21_lc_cat_rmsnorm_q8(
    const float* __restrict__ h_slot,
    const float* __restrict__ embed_prev,
    const float* __restrict__ hidden_norm,
    const float* __restrict__ embed_norm,
    float* __restrict__ cat_f32_opt,
    uint8_t* __restrict__ cat_q8_1,
    int D,
    float eps
) {
    __shared__ float sh_h[8];
    __shared__ float sh_e[8];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_u = ti_u32_uniform(D);
    const int nb = d_u >> 5;

    float ssh = 0.0f;
    float sse = 0.0f;
    for (int i = tid; i < d_u; i += 256) {
        const float vh = __ldg(h_slot + i);
        const float ve = __ldg(embed_prev + i);
        ssh += vh * vh;
        sse += ve * ve;
    }
    ssh = hy4g_warp_sum_f32(ssh);
    sse = hy4g_warp_sum_f32(sse);
    if (lane == 0) {
        sh_h[warp] = ssh;
        sh_e[warp] = sse;
    }
    __syncthreads();
    float rh = (lane < 8) ? sh_h[lane] : 0.0f;
    float re = (lane < 8) ? sh_e[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        rh += __shfl_xor_sync(0xffffffffu, rh, off);
        re += __shfl_xor_sync(0xffffffffu, re, off);
    }
    const float inv_h = rsqrtf(__shfl_sync(0xffffffffu, rh, 0) / (float)d_u + eps);
    const float inv_e = rsqrtf(__shfl_sync(0xffffffffu, re, 0) / (float)d_u + eps);

    hy4g_block_q8_1* qb = reinterpret_cast<hy4g_block_q8_1*>(cat_q8_1);
    for (int b = warp; b < nb; b += 8) {
        const int col = b * 32 + lane;
        const float vh = __ldg(h_slot + col) * inv_h * __ldg(hidden_norm + col);
        if (cat_f32_opt) cat_f32_opt[col] = vh;
        hy4g_quantize_q8_1_warp32(vh, qb + b, lane);
    }
    for (int b = warp; b < nb; b += 8) {
        const int col = b * 32 + lane;
        const float ve = __ldg(embed_prev + col) * inv_e * __ldg(embed_norm + col);
        if (cat_f32_opt) cat_f32_opt[d_u + col] = ve;
        hy4g_quantize_q8_1_warp32(ve, qb + nb + b, lane);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_hy4g_dfly21_lc_scale_q8(
    float* __restrict__ lc_low,
    uint8_t* __restrict__ lc_low_q8_1,
    float slot_scale,
    int rank
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = ti_u32_uniform(rank >> 5);
    if (warp >= nb) return;
    const int idx = warp * 32 + lane;
    const float v = lc_low[idx] * slot_scale;
    lc_low[idx] = v;
    hy4g_quantize_q8_1_warp32(v, reinterpret_cast<hy4g_block_q8_1*>(lc_low_q8_1) + warp, lane);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dfly21_conf_lc_f32(
    const float* __restrict__ h_slot,
    const float* __restrict__ lc_low,
    const float* __restrict__ conf_w,
    float conf_b,
    float* __restrict__ conf_out,
    int D,
    int rank
) {
    __shared__ float sh[8];
    const int tid = (int)threadIdx.x;
    const int d_u = ti_u32_uniform(D);
    const int r_u = ti_u32_uniform(rank);
    float acc = 0.0f;
    for (int i = tid; i < d_u; i += 256) {
        acc = fmaf(__ldg(conf_w + i), __ldg(h_slot + i), acc);
    }
    for (int i = tid; i < r_u; i += 256) {
        acc = fmaf(__ldg(conf_w + d_u + i), __ldg(lc_low + i), acc);
    }
    const float tot = hy4g_block_sum_256(acc, sh) + conf_b;
    if (tid == 0) {
        conf_out[0] = hy4g_sigmoidf(tot);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dfly21_add_out_proj_q8_0(
    const float* __restrict__ base_logits,
    const uint8_t* __restrict__ out_proj_q8_0,
    const uint8_t* __restrict__ lc_low_q8_1,
    float* __restrict__ out_logits,
    int V,
    int rank
) {
    const int tid = (int)threadIdx.x;
    const int row_in_blk = tid >> 2;
    const int lane4 = tid & 3;
    const int v = (int)blockIdx.x * 64 + row_in_blk;
    if (v >= V) return;
    const int nb = ti_u32_uniform(rank >> 5);
    const uint8_t* wr = out_proj_q8_0 + (size_t)v * (size_t)nb * 34u;
    const hy4g_block_q8_1* xb = reinterpret_cast<const hy4g_block_q8_1*>(lc_low_q8_1);

    float acc = 0.0f;
    #pragma unroll 1
    for (int b = lane4; b < nb; b += 4) {
        const uint8_t* blk = wr + (size_t)b * 34u;
        const float dw = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
        const hy4g_block_q8_1* yb = xb + b;
        const float dy = __ldg(&yb->ds.x);
        const int* qp = reinterpret_cast<const int*>(yb->qs);
        int dp = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int w4 = (int)hy4g_load_u32_a2_ldg(blk + 2 + k * 4);
            dp = __dp4a(w4, __ldg(qp + k), dp);
        }
        acc = fmaf(dw * dy, (float)dp, acc);
    }
    const float delta = hy4g_warp_sum4_f32(acc);
    if (lane4 == 0) {
        out_logits[v] = __ldg(base_logits + v) + delta;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_dfly21_add_out_proj_generic(
    const float* __restrict__ base_logits,
    const uint8_t* __restrict__ out_proj_raw,
    const float* __restrict__ lc_low,
    float* __restrict__ out_logits,
    int V,
    int rank,
    int dtype_kind
) {
    const int tid = (int)threadIdx.x;
    const int row_in_blk = tid >> 2;
    const int lane4 = tid & 3;
    const int v = (int)blockIdx.x * 64 + row_in_blk;
    if (v >= V) return;
    const int r_u = ti_u32_uniform(rank);
    const size_t eb = (dtype_kind == 0) ? 4u : 2u;
    const uint8_t* wr = out_proj_raw + (size_t)v * (size_t)r_u * eb;
    float acc = 0.0f;
    for (int k = lane4; k < r_u; k += 4) {
        float wv;
        if (dtype_kind == 0) {
            wv = __ldg(reinterpret_cast<const float*>(wr) + k);
        } else if (dtype_kind == 1) {
            wv = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(wr) + k);
        } else {
            wv = hy4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(wr) + k));
        }
        acc = fmaf(wv, __ldg(lc_low + k), acc);
    }
    const float delta = hy4g_warp_sum4_f32(acc);
    if (lane4 == 0) {
        out_logits[v] = __ldg(base_logits + v) + delta;
    }
}

__device__ __forceinline__ bool hy4g_logit_better(float va, int ia, float vb, int ib) {
    return (va > vb) || ((va == vb) && (ia < ib));
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_argmax_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals_opt,
    int V,
    int M
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + (size_t)m * (size_t)V;
    float bv = -INFINITY;
    int bi = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = __ldg(row + i);
        if (hy4g_logit_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (hy4g_logit_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = bv;
        s_id[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float tv = (lane < 8) ? s_val[lane] : -INFINITY;
        int ti = (lane < 8) ? s_id[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, tv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, ti, off);
            if (hy4g_logit_better(ov, oi, tv, ti)) {
                tv = ov;
                ti = oi;
            }
        }
        if (lane == 0) {
            out_ids[m] = ti;
            if (out_vals_opt) out_vals_opt[m] = tv;
        }
    }
}

#define HY4G_TOPK64_PARTS 64
#define HY4G_HIST1024_PARTS 64
#define HY4G_HIST1024_BINS 1024
#define HY4G_HIST1024_MAX_CANDS 2048
#define HY4G_HIST1024_RANGE 16.0f

extern "C" __global__ __launch_bounds__(256, 2) void k_hy4g_logits_topk64_z_s1(
    const float* __restrict__ logits,
    const float* __restrict__ inv_temps_opt,
    float scalar_inv_temp,
    float* __restrict__ part_max,
    double* __restrict__ part_sum,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int M,
    int V
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ float s_max_b;
    __shared__ double s_sum[8];

    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (m >= M || p >= HY4G_TOPK64_PARTS) return;

    const float inv_t = (inv_temps_opt != nullptr) ? __ldg(inv_temps_opt + m) : scalar_inv_temp;
    const float* row = logits + (size_t)m * (size_t)V;
    const int start = (int)(((int64_t)p * (int64_t)V) / HY4G_TOPK64_PARTS);
    const int end = (int)(((int64_t)(p + 1) * (int64_t)V) / HY4G_TOPK64_PARTS);

    float lmax = -INFINITY;
    for (int i = start + tid; i < end; i += 256) {
        const float v = __ldg(row + i);
        if (v > lmax) lmax = v;
    }
    lmax = hy4g_warp_max_f32(lmax);
    if (lane == 0) s_val[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float mx = s_val[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > mx) mx = s_val[w];
        }
        s_max_b = mx;
    }
    __syncthreads();
    const float bmax = s_max_b;

    double lsum = 0.0;
    float top_v[2] = { -INFINITY, -INFINITY };
    int32_t top_i[2] = { -1, -1 };
    for (int i = start + tid; i < end; i += 256) {
        const float v = __ldg(row + i);
        if (isfinite(bmax) && isfinite(v)) {
            lsum += exp((double)(v - bmax) * (double)inv_t);
        }
        if (hy4g_logit_better(v, i, top_v[0], top_i[0])) {
            top_v[1] = top_v[0];
            top_i[1] = top_i[0];
            top_v[0] = v;
            top_i[0] = i;
        } else if (hy4g_logit_better(v, i, top_v[1], top_i[1])) {
            top_v[1] = v;
            top_i[1] = i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0) s_sum[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        part_max[(size_t)m * HY4G_TOPK64_PARTS + p] = bmax;
        part_sum[(size_t)m * HY4G_TOPK64_PARTS + p] = tot;
    }
    __syncthreads();

    int32_t* out_i = part_ids + ((size_t)m * HY4G_TOPK64_PARTS + p) * 64u;
    float* out_v = part_vals + ((size_t)m * HY4G_TOPK64_PARTS + p) * 64u;
    s_val[tid] = top_v[0];
    s_id[tid] = top_i[0];
    __syncthreads();

    #pragma unroll 1
    for (int k = 0; k < 64; ++k) {
        float bv = s_val[tid];
        int32_t bi = s_id[tid];
        int32_t bslot = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int32_t os = __shfl_xor_sync(0xffffffffu, bslot, off);
            if (hy4g_logit_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bslot = os;
            }
        }
        __syncthreads();
        if (lane == 0) {
            s_val[warp] = bv;
            s_id[warp] = bi;
            s_sum[warp] = (double)bslot;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_val[0];
            int32_t gi = s_id[0];
            int32_t gs = (int32_t)s_sum[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (hy4g_logit_better(s_val[w], s_id[w], gv, gi)) {
                    gv = s_val[w];
                    gi = s_id[w];
                    gs = (int32_t)s_sum[w];
                }
            }
            out_i[k] = gi;
            out_v[k] = gv;
            s_id[0] = gs;
        }
        __syncthreads();
        const int32_t win = s_id[0];
        if (tid == win) {
            top_v[0] = top_v[1];
            top_i[0] = top_i[1];
            top_v[1] = -INFINITY;
            top_i[1] = -1;
        }
        __syncthreads();
        s_val[tid] = top_v[0];
        s_id[tid] = top_i[0];
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_hy4g_logits_topk64_z_s2(
    const float* __restrict__ part_max,
    const double* __restrict__ part_sum,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    const float* __restrict__ inv_temps_opt,
    float scalar_inv_temp,
    Hy4gCompactTopK64WireDevice* __restrict__ out_wires,
    int M
) {
    __shared__ float s_val[64];
    __shared__ int32_t s_id[64];
    __shared__ int32_t s_cur[64];
    __shared__ float s_wval[8];
    __shared__ int32_t s_wid[8];
    __shared__ int32_t s_wsrc[8];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;

    const float inv_t = (inv_temps_opt != nullptr) ? __ldg(inv_temps_opt + m) : scalar_inv_temp;
    const float* pm = part_max + (size_t)m * HY4G_TOPK64_PARTS;
    const double* ps = part_sum + (size_t)m * HY4G_TOPK64_PARTS;
    const int32_t* pi = part_ids + (size_t)m * HY4G_TOPK64_PARTS * 64u;
    const float* pv = part_vals + (size_t)m * HY4G_TOPK64_PARTS * 64u;

    if (tid == 0) {
        float gmax = -INFINITY;
        for (int p = 0; p < HY4G_TOPK64_PARTS; ++p) {
            const float v = __ldg(pm + p);
            if (v > gmax) gmax = v;
        }
        double gz = 0.0;
        if (isfinite(gmax)) {
            for (int p = 0; p < HY4G_TOPK64_PARTS; ++p) {
                const float bm = __ldg(pm + p);
                const double bs = __ldg(ps + p);
                if (isfinite(bm) && bs > 0.0) {
                    gz += bs * exp((double)(bm - gmax) * (double)inv_t);
                }
            }
        }
        out_wires[m].max_logit = gmax;
        out_wires[m].sum_exp_all = gz;
        out_wires[m].count = 0;
    }

    if (tid < 64) {
        s_cur[tid] = 0;
        s_val[tid] = __ldg(pv + (size_t)tid * 64u);
        s_id[tid] = __ldg(pi + (size_t)tid * 64u);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll 1
    for (int k = 0; k < 64; ++k) {
        float bv = (tid < 64) ? s_val[tid] : -INFINITY;
        int32_t bi = (tid < 64) ? s_id[tid] : -1;
        int32_t bs = (tid < 64) ? tid : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int32_t os = __shfl_xor_sync(0xffffffffu, bs, off);
            if (hy4g_logit_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        if (lane == 0 && warp < 2) {
            s_wval[warp] = bv;
            s_wid[warp] = bi;
            s_wsrc[warp] = bs;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wval[0];
            int32_t gi = s_wid[0];
            int32_t gs = s_wsrc[0];
            if (hy4g_logit_better(s_wval[1], s_wid[1], gv, gi)) {
                gv = s_wval[1];
                gi = s_wid[1];
                gs = s_wsrc[1];
            }
            if (gi >= 0 && isfinite(gv)) {
                out_wires[m].ids[k] = gi;
                out_wires[m].vals[k] = gv;
                out_wires[m].count = k + 1;
                const int nxt = s_cur[gs] + 1;
                s_cur[gs] = nxt;
                if (nxt < 64) {
                    s_val[gs] = __ldg(pv + (size_t)gs * 64u + nxt);
                    s_id[gs] = __ldg(pi + (size_t)gs * 64u + nxt);
                } else {
                    s_val[gs] = -INFINITY;
                    s_id[gs] = -1;
                }
            } else {
                out_wires[m].ids[k] = -1;
                out_wires[m].vals[k] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_logits_hist1024_s1(
    const float* __restrict__ logits,
    const float* __restrict__ inv_temps_opt,
    float scalar_inv_temp,
    float* __restrict__ part_max,
    double* __restrict__ part_sum,
    int M,
    int V
) {
    __shared__ float s_wmax[8];
    __shared__ float s_bmax;
    __shared__ double s_wsum[8];

    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (m >= M || p >= HY4G_HIST1024_PARTS) return;

    const float inv_t = (inv_temps_opt != nullptr) ? __ldg(inv_temps_opt + m) : scalar_inv_temp;
    const float* row = logits + (size_t)m * (size_t)V;
    const int start = (int)(((int64_t)p * (int64_t)V) / HY4G_HIST1024_PARTS);
    const int end = (int)(((int64_t)(p + 1) * (int64_t)V) / HY4G_HIST1024_PARTS);

    float lmax = -INFINITY;
    for (int i = start + tid; i < end; i += 256) {
        const float v = __ldg(row + i);
        if (v > lmax) lmax = v;
    }
    lmax = hy4g_warp_max_f32(lmax);
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float mx = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_wmax[w] > mx) mx = s_wmax[w];
        }
        s_bmax = mx;
    }
    __syncthreads();
    const float bmax = s_bmax;

    double lsum = 0.0;
    if (isfinite(bmax)) {
        for (int i = start + tid; i < end; i += 256) {
            const float v = __ldg(row + i);
            if (isfinite(v)) {
                lsum += exp((double)(v - bmax) * (double)inv_t);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0) s_wsum[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        part_max[(size_t)m * HY4G_HIST1024_PARTS + p] = bmax;
        part_sum[(size_t)m * HY4G_HIST1024_PARTS + p] = tot;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_hy4g_logits_hist1024_s2(
    const float* __restrict__ logits,
    const float* __restrict__ part_max,
    const double* __restrict__ part_sum,
    const float* __restrict__ inv_temps_opt,
    const float* __restrict__ top_ps_opt,
    const uint32_t* __restrict__ top_ks_opt,
    float scalar_inv_temp,
    float scalar_top_p,
    uint32_t scalar_top_k,
    Hy4gHist1024WireDevice* __restrict__ out_wires,
    int M,
    int V
) {
    __shared__ uint32_t s_hist[HY4G_HIST1024_BINS];
    __shared__ float s_bin_sum[HY4G_HIST1024_BINS];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;

    const float inv_t = (inv_temps_opt != nullptr) ? __ldg(inv_temps_opt + m) : scalar_inv_temp;
    const float top_p = (top_ps_opt != nullptr) ? __ldg(top_ps_opt + m) : scalar_top_p;
    const uint32_t top_k = (top_ks_opt != nullptr) ? __ldg(top_ks_opt + m) : scalar_top_k;
    const float* row = logits + (size_t)m * (size_t)V;
    const float* pm = part_max + (size_t)m * HY4G_HIST1024_PARTS;
    const double* ps = part_sum + (size_t)m * HY4G_HIST1024_PARTS;
    Hy4gHist1024WireDevice* w = out_wires + m;

    if (tid == 0) {
        float gmax = -INFINITY;
        for (int p = 0; p < HY4G_HIST1024_PARTS; ++p) {
            const float bm = __ldg(pm + p);
            if (bm > gmax) gmax = bm;
        }
        double gz = 0.0;
        if (isfinite(gmax)) {
            for (int p = 0; p < HY4G_HIST1024_PARTS; ++p) {
                const float bm = __ldg(pm + p);
                const double bs = __ldg(ps + p);
                if (isfinite(bm) && bs > 0.0) {
                    gz += bs * exp((double)(bm - gmax) * (double)inv_t);
                }
            }
        }
        w->max_logit = gmax;
        w->sum_exp_all = gz;
        w->log_z = (isfinite(gmax) && gz > 0.0) ? ((double)gmax * (double)inv_t + log(gz)) : 0.0;
        w->count = 0u;
        w->overflow = 0u;
        w->pad0 = 0u;
        s_bin_sum[0] = gmax;
        s_bin_sum[1] = (float)gz;
    }
    __syncthreads();
    const float gmax = s_bin_sum[0];
    const float gz_f = s_bin_sum[1];
    __syncthreads();

    if (!isfinite(gmax) || !(gz_f > 0.0f)) {
        if (tid == 0) w->overflow = 1u;
        return;
    }

    for (int i = tid; i < HY4G_HIST1024_BINS; i += 256) {
        s_hist[i] = 0u;
        s_bin_sum[i] = 0.0f;
    }
    __syncthreads();

    const float scale_bin = (float)(HY4G_HIST1024_BINS - 1) / HY4G_HIST1024_RANGE;
    for (int i = tid; i < V; i += 256) {
        const float v = __ldg(row + i);
        if (isfinite(v)) {
            const float diff = (v - gmax) * inv_t;
            int bin = (int)floorf((diff + HY4G_HIST1024_RANGE) * scale_bin);
            if (bin < 0) bin = 0;
            if (bin >= HY4G_HIST1024_BINS) bin = HY4G_HIST1024_BINS - 1;
            atomicAdd(&s_hist[bin], 1u);
            if (diff > -80.0f) {
                atomicAdd(&s_bin_sum[bin], __expf(diff));
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const double tp_d = fmin(fmax((double)top_p, 1e-6), 1.0);
        const double target_mass = fmin(tp_d + 5e-4, 0.99995) * (double)gz_f;
        uint32_t acc_cnt = 0u;
        double acc_mass = 0.0;
        int cut_bin = HY4G_HIST1024_BINS - 1;
        uint32_t over = 0u;
        for (int b = HY4G_HIST1024_BINS - 1; b >= 0; --b) {
            acc_cnt += s_hist[b];
            acc_mass += (double)s_bin_sum[b];
            cut_bin = b;
            const bool k_ok = (top_k == 0u) || (acc_cnt >= top_k);
            const bool p_ok = (top_k > 0u) || (acc_mass >= target_mass);
            if (k_ok && p_ok) {
                break;
            }
        }
        if (acc_cnt == 0u || acc_cnt > HY4G_HIST1024_MAX_CANDS || cut_bin == 0) {
            over = 1u;
        }
        s_hist[0] = (uint32_t)cut_bin;
        s_hist[1] = over;
        s_hist[2] = 0u;
    }
    __syncthreads();
    const int cut_bin = (int)s_hist[0];
    const uint32_t over = s_hist[1];
    __syncthreads();

    if (over != 0u) {
        if (tid == 0) {
            w->count = 0u;
            w->overflow = 1u;
        }
        return;
    }

    for (int i = tid; i < V; i += 256) {
        const float v = __ldg(row + i);
        if (isfinite(v)) {
            const float diff = (v - gmax) * inv_t;
            int bin = (int)floorf((diff + HY4G_HIST1024_RANGE) * scale_bin);
            if (bin < 0) bin = 0;
            if (bin >= HY4G_HIST1024_BINS) bin = HY4G_HIST1024_BINS - 1;
            if (bin >= cut_bin) {
                const uint32_t pos = atomicAdd(&s_hist[2], 1u);
                if (pos < HY4G_HIST1024_MAX_CANDS) {
                    w->ids[pos] = i;
                    w->vals[pos] = v;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t emitted = s_hist[2];
        if (emitted == 0u || emitted > HY4G_HIST1024_MAX_CANDS) {
            w->count = 0u;
            w->overflow = 1u;
        } else {
            w->count = emitted;
            w->overflow = 0u;
        }
    }
}
