extern "C" {

__global__ void __launch_bounds__(256, 4) k_fwht256_inplace(
    float* __restrict__ x,
    int n_vecs
) {
    __shared__ float s[256];
    const int v = blockIdx.x;
    if (v >= n_vecs) return;
    const int tid = threadIdx.x;
    float* row = x + (size_t)v * 256;
    s[tid] = row[tid];
    __syncthreads();
    fwht256_smem(s, tid);
    row[tid] = s[tid];
}

__device__ __forceinline__ void pow2_scale_from_max(float mx, float& up, float& down) {
    if (mx > 0.0f) {
        int e = 0;
        frexpf(mx, &e);
        const int bias = (e > -115) ? 8 : 0;
        up = ldexpf(1.0f, bias - e);
        down = ldexpf(1.0f, e - bias);
    } else {
        up = 0.0f;
        down = 0.0f;
    }
}

__global__ void __launch_bounds__(128, 3) k_gdn_chunk_prep_32(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    float* __restrict__ W_out,
    float* __restrict__ U_out,
    float* __restrict__ g_cs_out,
    float* __restrict__ qk_mask_out,
    int M, int H_k, int H_v, int conv_ch
) {
    __shared__ union {
        __half r32[32][136];
        __half r128[128][34];
    } s_k;
    __shared__ union {
        __half q[32][136];
        struct {
            float A[32][33];
            __half Ah[32][34];
        } a;
    } s_u;
    __shared__ float s_g[32];
    __shared__ float s_b[32];
    __shared__ float s_eg[32];
    __shared__ float s_wmax[8];

    const int cid = blockIdx.x;
    const int hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    if (hv >= H_v) return;
    const int c0 = cid * 32;
    const int cl = min(32, M - c0);
    if (cl <= 0) return;
    const int hk = hv % H_k;

    if (tid < 32) {
        const int t = c0 + tid;
        s_g[tid] = (tid < cl) ? g_arr[(size_t)t * H_v + hv] : 0.0f;
        s_b[tid] = (tid < cl) ? beta_arr[(size_t)t * H_v + hv] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 32; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
            s_eg[i] = expf(acc);
            g_cs_out[((size_t)cid * H_v + hv) * 32 + i] = acc;
        }
    }

    float k_dn;
    {
        float4 kt[8];
        float km = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                kv = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + i) * conv_ch + (size_t)(H_k + hk) * 128 + c4 * 4);
            }
            kt[p] = kv;
            km = fmaxf(km, fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w))));
        }
        km = warp_reduce_max(km);
        if (lane == 0) s_wmax[warp] = km;
        __syncthreads();
        const float k_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float k_up;
        pow2_scale_from_max(k_all, k_up, k_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(kt[p].x * k_up, kt[p].y * k_up);
            h[1] = __floats2half2_rn(kt[p].z * k_up, kt[p].w * k_up);
            *reinterpret_cast<uint2*>(&s_k.r32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
    }

    float q_dn;
    {
        float4 qt[8];
        float qm = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + i) * conv_ch + (size_t)hk * 128 + c4 * 4);
                qv = make_float4(
                    raw.x * 0.08838834764831845f, raw.y * 0.08838834764831845f,
                    raw.z * 0.08838834764831845f, raw.w * 0.08838834764831845f);
            }
            qt[p] = qv;
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        qm = warp_reduce_max(qm);
        if (lane == 0) s_wmax[4 + warp] = qm;
        __syncthreads();
        const float q_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float q_up;
        pow2_scale_from_max(q_all, q_up, q_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(qt[p].x * q_up, qt[p].y * q_up);
            h[1] = __floats2half2_rn(qt[p].z * q_up, qt[p].w * q_up);
            *reinterpret_cast<uint2*>(&s_u.q[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();
    }

    float kk_acc[2][4];
    float qk_acc[2][4];
    {
        const int r0 = wm * 16;
        const float kk_sc = k_dn * k_dn;
        const float qk_sc = q_dn * k_dn;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = wn * 16 + nt * 8;
            float kd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float qd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k.r32[col0 + gid][k0]);
                const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&s_k.r32[r0 + gid][k0]);
                const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&s_k.r32[r0 + gid + 8][k0]);
                mma1688_f32_f16_sm75(kd, ka0, ka1, b0);
                const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&s_u.q[r0 + gid][k0]);
                const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&s_u.q[r0 + gid + 8][k0]);
                mma1688_f32_f16_sm75(qd, qa0, qa1, b0);
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                kk_acc[nt][r] = kk_sc * kd[r];
                qk_acc[nt][r] = qk_sc * qd[r];
            }
        }
    }
    __syncthreads();

    const size_t qk_base = ((size_t)cid * H_v + hv) * 1024;
    const int r_lo = wm * 16 + gid;
    const int r_hi = r_lo + 8;
    const float g_lo = s_g[r_lo];
    const float g_hi = s_g[r_hi];
    const float b_lo = s_b[r_lo];
    const float b_hi = s_b[r_hi];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = wn * 16 + nt * 8 + 2 * tig;
        const int col1 = col0 + 1;
        const float gc0 = s_g[col0];
        const float gc1 = s_g[col1];
        const float e00 = (col0 <= r_lo) ? expf(g_lo - gc0) : 0.0f;
        const float e01 = (col1 <= r_lo) ? expf(g_lo - gc1) : 0.0f;
        const float e10 = (col0 <= r_hi) ? expf(g_hi - gc0) : 0.0f;
        const float e11 = (col1 <= r_hi) ? expf(g_hi - gc1) : 0.0f;
        *reinterpret_cast<float2*>(&qk_mask_out[qk_base + r_lo * 32 + col0]) = make_float2(
            (r_lo < cl && col0 <= r_lo) ? (qk_acc[nt][0] * e00) : 0.0f,
            (r_lo < cl && col1 <= r_lo) ? (qk_acc[nt][1] * e01) : 0.0f);
        *reinterpret_cast<float2*>(&qk_mask_out[qk_base + r_hi * 32 + col0]) = make_float2(
            (r_hi < cl && col0 <= r_hi) ? (qk_acc[nt][2] * e10) : 0.0f,
            (r_hi < cl && col1 <= r_hi) ? (qk_acc[nt][3] * e11) : 0.0f);
        s_u.a.A[r_lo][col0] = (col0 < r_lo) ? (kk_acc[nt][0] * b_lo * e00) : ((col0 == r_lo) ? 1.0f : 0.0f);
        s_u.a.A[r_lo][col1] = (col1 < r_lo) ? (kk_acc[nt][1] * b_lo * e01) : ((col1 == r_lo) ? 1.0f : 0.0f);
        s_u.a.A[r_hi][col0] = (col0 < r_hi) ? (kk_acc[nt][2] * b_hi * e10) : ((col0 == r_hi) ? 1.0f : 0.0f);
        s_u.a.A[r_hi][col1] = (col1 < r_hi) ? (kk_acc[nt][3] * b_hi * e11) : ((col1 == r_hi) ? 1.0f : 0.0f);
    }
    __syncthreads();

    if (warp == 0) {
        for (int i = 1; i < 32; ++i) {
            float val = 0.0f;
            if (lane < i) {
                val = -s_u.a.A[i][lane];
                for (int m = lane + 1; m < i; ++m) {
                    val = fmaf(-s_u.a.A[i][m], s_u.a.A[m][lane], val);
                }
            }
            __syncwarp();
            if (lane < i) s_u.a.A[i][lane] = val;
            __syncwarp();
        }
    }
    __syncthreads();

    const size_t wu_base = ((size_t)cid * H_v + hv) * 32 * 128;

    {
        float at[8];
        float am = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = p * 128 + tid;
            const int i = idx >> 5;
            const int m = idx & 31;
            const float v = (i < cl && m <= i) ? (s_u.a.A[i][m] * s_b[m] * s_eg[m]) : 0.0f;
            at[p] = v;
            am = fmaxf(am, fabsf(v));
        }
        am = warp_reduce_max(am);
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads();
        const float a_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float a_up, a_dn;
        pow2_scale_from_max(a_all, a_up, a_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = p * 128 + tid;
            s_u.a.Ah[idx >> 5][idx & 31] = __float2half_rn(at[p] * a_up);
        }
        __syncthreads();

        const float sc = a_dn * k_dn;
        const int r0 = wm * 16;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = wn * 64 + nt * 8;
            float wd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_u.a.Ah[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_u.a.Ah[r0 + gid + 8][k0]);
                const __half2 bh = __halves2half2(s_k.r32[k0][col0 + gid], s_k.r32[k0 + 1][col0 + gid]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh);
                mma1688_f32_f16_sm75(wd, a0, a1, b0);
            }
            const int dc = col0 + 2 * tig;
            *reinterpret_cast<float2*>(&W_out[wu_base + (size_t)r_lo * 128 + dc]) = (r_lo < cl)
                ? make_float2(sc * wd[0], sc * wd[1]) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&W_out[wu_base + (size_t)r_hi * 128 + dc]) = (r_hi < cl)
                ? make_float2(sc * wd[2], sc * wd[3]) : make_float2(0.0f, 0.0f);
        }
        __syncthreads();
    }

    {
        float at[8];
        float am = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = p * 128 + tid;
            const int i = idx >> 5;
            const int m = idx & 31;
            const float v = (i < cl && m <= i) ? (s_u.a.A[i][m] * s_b[m]) : 0.0f;
            at[p] = v;
            am = fmaxf(am, fabsf(v));
        }
        am = warp_reduce_max(am);
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads();
        const float a_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float a_up, a_dn;
        pow2_scale_from_max(a_all, a_up, a_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = p * 128 + tid;
            s_u.a.Ah[idx >> 5][idx & 31] = __float2half_rn(at[p] * a_up);
        }

        float4 vt[8];
        float vm = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < cl) {
                vv = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + t) * conv_ch + (size_t)(2 * H_k + hv) * 128 + c4 * 4);
            }
            vt[p] = vv;
            vm = fmaxf(vm, fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w))));
        }
        vm = warp_reduce_max(vm);
        if (lane == 0) s_wmax[4 + warp] = vm;
        __syncthreads();
        const float v_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float v_up, v_dn;
        pow2_scale_from_max(v_all, v_up, v_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t = idx4 >> 5;
            const int d0 = (idx4 & 31) * 4;
            s_k.r128[d0][t] = __float2half_rn(vt[p].x * v_up);
            s_k.r128[d0 + 1][t] = __float2half_rn(vt[p].y * v_up);
            s_k.r128[d0 + 2][t] = __float2half_rn(vt[p].z * v_up);
            s_k.r128[d0 + 3][t] = __float2half_rn(vt[p].w * v_up);
        }
        __syncthreads();

        const float sc = a_dn * v_dn;
        const int r0 = wm * 16;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = wn * 64 + nt * 8;
            float ud[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_u.a.Ah[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_u.a.Ah[r0 + gid + 8][k0]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k.r128[col0 + gid][k0]);
                mma1688_f32_f16_sm75(ud, a0, a1, b0);
            }
            const int dc = col0 + 2 * tig;
            *reinterpret_cast<float2*>(&U_out[wu_base + (size_t)r_lo * 128 + dc]) = (r_lo < cl)
                ? make_float2(sc * ud[0], sc * ud[1]) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&U_out[wu_base + (size_t)r_hi * 128 + dc]) = (r_hi < cl)
                ? make_float2(sc * ud[2], sc * ud[3]) : make_float2(0.0f, 0.0f);
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_gdn_chunk_scan_32(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ W_in,
    const float* __restrict__ U_in,
    const float* __restrict__ g_cs_in,
    const float* __restrict__ qk_mask_in,
    float* __restrict__ S_state,
    float* __restrict__ o_out,
    int M, int H_k, int H_v, int conv_ch
) {
    __shared__ union {
        __half s16[16][136];
        struct {
            __half vn[16][34];
            __half qk[32][34];
        } vq;
    } s_S;
    __shared__ union {
        __half m32[32][136];
        __half m128[128][34];
    } s_M;
    __shared__ float s_g[32];
    __shared__ float s_eg[32];
    __shared__ float s_eg_rev[32];
    __shared__ float s_wmax[8];

    const int hv = blockIdx.x;
    const int vt = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    if (hv >= H_v || vt >= 8) return;
    const int hk = hv % H_k;
    const int v0 = vt * 16;

    float* S_h = S_state + (size_t)hv * 16384 + v0;
    float s_acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = nt * 8 + 2 * tig;
            const float2 f0 = *reinterpret_cast<const float2*>(&S_h[(size_t)r0 * 128 + c0]);
            const float2 f1 = *reinterpret_cast<const float2*>(&S_h[(size_t)r1 * 128 + c0]);
            s_acc[mt][nt][0] = f0.x;
            s_acc[mt][nt][1] = f0.y;
            s_acc[mt][nt][2] = f1.x;
            s_acc[mt][nt][3] = f1.y;
        }
    }

    const int n_chunks = (M + 31) >> 5;
    for (int cid = 0; cid < n_chunks; ++cid) {
        const int c0 = cid * 32;
        const int cl = min(32, M - c0);
        const size_t wu_base = ((size_t)cid * H_v + hv) * 32 * 128;

        if (tid < 32) {
            const float g = g_cs_in[((size_t)cid * H_v + hv) * 32 + tid];
            s_g[tid] = g;
            s_eg[tid] = expf(g);
        }

        float sm = 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sm = fmaxf(sm, fmaxf(fmaxf(fabsf(s_acc[mt][nt][0]), fabsf(s_acc[mt][nt][1])),
                                     fmaxf(fabsf(s_acc[mt][nt][2]), fabsf(s_acc[mt][nt][3]))));
            }
        }
        sm = warp_reduce_max(sm);

        float4 wt[8];
        float wm_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                wv = *reinterpret_cast<const float4*>(&W_in[wu_base + (size_t)i * 128 + c4 * 4]);
            }
            wt[p] = wv;
            wm_v = fmaxf(wm_v, fmaxf(fmaxf(fabsf(wv.x), fabsf(wv.y)), fmaxf(fabsf(wv.z), fabsf(wv.w))));
        }
        wm_v = warp_reduce_max(wm_v);
        if (lane == 0) {
            s_wmax[warp] = sm;
            s_wmax[4 + warp] = wm_v;
        }
        __syncthreads();

        const float g_last = s_g[cl - 1];
        if (tid < 32) {
            s_eg_rev[tid] = (tid < cl) ? expf(g_last - s_g[tid]) : 0.0f;
        }
        const float s_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float w_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float s_up, s_dn, w_up, w_dn;
        pow2_scale_from_max(s_all, s_up, s_dn);
        pow2_scale_from_max(w_all, w_up, w_dn);

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int kr0 = warp * 32 + mt * 16 + gid;
            const int kr1 = kr0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc0 = nt * 8 + 2 * tig;
                s_S.s16[vc0][kr0] = __float2half_rn(s_acc[mt][nt][0] * s_up);
                s_S.s16[vc0 + 1][kr0] = __float2half_rn(s_acc[mt][nt][1] * s_up);
                s_S.s16[vc0][kr1] = __float2half_rn(s_acc[mt][nt][2] * s_up);
                s_S.s16[vc0 + 1][kr1] = __float2half_rn(s_acc[mt][nt][3] * s_up);
            }
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(wt[p].x * w_up, wt[p].y * w_up);
            h[1] = __floats2half2_rn(wt[p].z * w_up, wt[p].w * w_up);
            *reinterpret_cast<uint2*>(&s_M.m32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();

        float ws_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int r0 = wm * 16;
            const int col0 = wn * 8;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid + 8][k0]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.s16[col0 + gid][k0]);
                mma1688_f32_f16_sm75(ws_acc, a0, a1, b0);
            }
            const float sc = w_dn * s_dn;
            ws_acc[0] *= sc;
            ws_acc[1] *= sc;
            ws_acc[2] *= sc;
            ws_acc[3] *= sc;
        }

        float4 qt[8];
        float qm_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                const float sc_q = 0.08838834764831845f * s_eg[i];
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + i) * conv_ch + (size_t)hk * 128 + c4 * 4);
                qv = make_float4(raw.x * sc_q, raw.y * sc_q, raw.z * sc_q, raw.w * sc_q);
            }
            qt[p] = qv;
            qm_v = fmaxf(qm_v, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        qm_v = warp_reduce_max(qm_v);
        if (lane == 0) s_wmax[warp] = qm_v;
        __syncthreads();

        const float q_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float q_up, q_dn;
        pow2_scale_from_max(q_all, q_up, q_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(qt[p].x * q_up, qt[p].y * q_up);
            h[1] = __floats2half2_rn(qt[p].z * q_up, qt[p].w * q_up);
            *reinterpret_cast<uint2*>(&s_M.m32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();

        float oi_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int r0 = wm * 16;
            const int col0 = wn * 8;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid + 8][k0]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.s16[col0 + gid][k0]);
                mma1688_f32_f16_sm75(oi_acc, a0, a1, b0);
            }
            const float sc = q_dn * s_dn;
            oi_acc[0] *= sc;
            oi_acc[1] *= sc;
            oi_acc[2] *= sc;
            oi_acc[3] *= sc;
        }

        const int r_lo = wm * 16 + gid;
        const int r_hi = r_lo + 8;
        const int vc0 = wn * 8 + 2 * tig;
        const int vc1 = vc0 + 1;
        const float2 u_lo = (r_lo < cl)
            ? *reinterpret_cast<const float2*>(&U_in[wu_base + (size_t)r_lo * 128 + v0 + vc0])
            : make_float2(0.0f, 0.0f);
        const float2 u_hi = (r_hi < cl)
            ? *reinterpret_cast<const float2*>(&U_in[wu_base + (size_t)r_hi * 128 + v0 + vc0])
            : make_float2(0.0f, 0.0f);
        const float vn0 = (r_lo < cl) ? (u_lo.x - ws_acc[0]) : 0.0f;
        const float vn1 = (r_lo < cl) ? (u_lo.y - ws_acc[1]) : 0.0f;
        const float vn2 = (r_hi < cl) ? (u_hi.x - ws_acc[2]) : 0.0f;
        const float vn3 = (r_hi < cl) ? (u_hi.y - ws_acc[3]) : 0.0f;
        float vm = fmaxf(fmaxf(fabsf(vn0), fabsf(vn1)), fmaxf(fabsf(vn2), fabsf(vn3)));

        const float* qk_src = qk_mask_in + ((size_t)cid * H_v + hv) * 1024;
        float4 qkt[2];
        float qkm = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx4 = p * 128 + tid;
            const float4 qv = *reinterpret_cast<const float4*>(&qk_src[idx4 * 4]);
            qkt[p] = qv;
            qkm = fmaxf(qkm, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        vm = warp_reduce_max(vm);
        qkm = warp_reduce_max(qkm);
        if (lane == 0) {
            s_wmax[warp] = vm;
            s_wmax[4 + warp] = qkm;
        }
        __syncthreads();

        const float v_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float qk_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float v_up, v_dn, qk_up, qk_dn;
        pow2_scale_from_max(v_all, v_up, v_dn);
        pow2_scale_from_max(qk_all, qk_up, qk_dn);

        s_S.vq.vn[vc0][r_lo] = __float2half_rn(vn0 * v_up);
        s_S.vq.vn[vc1][r_lo] = __float2half_rn(vn1 * v_up);
        s_S.vq.vn[vc0][r_hi] = __float2half_rn(vn2 * v_up);
        s_S.vq.vn[vc1][r_hi] = __float2half_rn(vn3 * v_up);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 3;
            const int j0 = (idx4 & 7) * 4;
            *reinterpret_cast<__half2*>(&s_S.vq.qk[i][j0]) =
                __floats2half2_rn(qkt[p].x * qk_up, qkt[p].y * qk_up);
            *reinterpret_cast<__half2*>(&s_S.vq.qk[i][j0 + 2]) =
                __floats2half2_rn(qkt[p].z * qk_up, qkt[p].w * qk_up);
        }
        __syncthreads();

        {
            const int r0 = wm * 16;
            const int col0 = wn * 8;
            float od[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.qk[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_S.vq.qk[r0 + gid + 8][k0]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.vn[col0 + gid][k0]);
                mma1688_f32_f16_sm75(od, a0, a1, b0);
            }
            const float sc = qk_dn * v_dn;
            if (r_lo < cl) {
                const size_t ob = (size_t)(c0 + r_lo) * (size_t)H_v * 128 + (size_t)hv * 128 + v0;
                *reinterpret_cast<float2*>(&o_out[ob + vc0]) =
                    make_float2(fmaf(sc, od[0], oi_acc[0]), fmaf(sc, od[1], oi_acc[1]));
            }
            if (r_hi < cl) {
                const size_t ob = (size_t)(c0 + r_hi) * (size_t)H_v * 128 + (size_t)hv * 128 + v0;
                *reinterpret_cast<float2*>(&o_out[ob + vc0]) =
                    make_float2(fmaf(sc, od[2], oi_acc[2]), fmaf(sc, od[3], oi_acc[3]));
            }
        }

        const float decay = s_eg[cl - 1];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                s_acc[mt][nt][0] *= decay;
                s_acc[mt][nt][1] *= decay;
                s_acc[mt][nt][2] *= decay;
                s_acc[mt][nt][3] *= decay;
            }
        }

        float4 kg[8];
        float km_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t_glb = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t_glb < cl) {
                const float er = s_eg_rev[t_glb];
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + t_glb) * conv_ch + (size_t)(H_k + hk) * 128 + c4 * 4);
                kv = make_float4(raw.x * er, raw.y * er, raw.z * er, raw.w * er);
            }
            kg[p] = kv;
            km_v = fmaxf(km_v, fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w))));
        }
        km_v = warp_reduce_max(km_v);
        if (lane == 0) s_wmax[warp] = km_v;
        __syncthreads();

        const float k_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float k_up, k_dn;
        pow2_scale_from_max(k_all, k_up, k_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t_glb = idx4 >> 5;
            const int d0 = (idx4 & 31) * 4;
            s_M.m128[d0][t_glb] = __float2half_rn(kg[p].x * k_up);
            s_M.m128[d0 + 1][t_glb] = __float2half_rn(kg[p].y * k_up);
            s_M.m128[d0 + 2][t_glb] = __float2half_rn(kg[p].z * k_up);
            s_M.m128[d0 + 3][t_glb] = __float2half_rn(kg[p].w * k_up);
        }
        __syncthreads();

        const float sc_u = k_dn * v_dn;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8;
                float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m128[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m128[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.vn[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(sd, a0, a1, b0);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_acc[mt][nt][r] = fmaf(sc_u, sd[r], s_acc[mt][nt][r]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = nt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&S_h[(size_t)r0 * 128 + c0]) =
                make_float2(s_acc[mt][nt][0], s_acc[mt][nt][1]);
            *reinterpret_cast<float2*>(&S_h[(size_t)r1 * 128 + c0]) =
                make_float2(s_acc[mt][nt][2], s_acc[mt][nt][3]);
        }
    }
}

__global__ void __launch_bounds__(128, 3) k_gdn_chunk_scan_32_v32(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ W_in,
    const float* __restrict__ U_in,
    const float* __restrict__ g_cs_in,
    const float* __restrict__ qk_mask_in,
    float* __restrict__ S_state,
    float* __restrict__ o_out,
    int M, int H_k, int H_v, int conv_ch
) {
    __shared__ union {
        __half s32[32][136];
        struct {
            __half vn[32][34];
            __half qk[32][34];
        } vq;
    } s_S;
    __shared__ union {
        __half m32[32][136];
        __half m128[128][34];
    } s_M;
    __shared__ float s_g[32];
    __shared__ float s_eg[32];
    __shared__ float s_eg_rev[32];
    __shared__ float s_wmax[8];

    const int hv = blockIdx.x;
    const int vt = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    if (hv >= H_v || vt >= 4) return;
    const int hk = hv % H_k;
    const int v0 = vt * 32;

    float* S_h = S_state + (size_t)hv * 16384 + v0;
    float s_acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * tig;
            const float2 f0 = *reinterpret_cast<const float2*>(&S_h[(size_t)r0 * 128 + c0]);
            const float2 f1 = *reinterpret_cast<const float2*>(&S_h[(size_t)r1 * 128 + c0]);
            s_acc[mt][nt][0] = f0.x;
            s_acc[mt][nt][1] = f0.y;
            s_acc[mt][nt][2] = f1.x;
            s_acc[mt][nt][3] = f1.y;
        }
    }

    const int n_chunks = (M + 31) >> 5;
    for (int cid = 0; cid < n_chunks; ++cid) {
        const int c0 = cid * 32;
        const int cl = min(32, M - c0);
        const size_t wu_base = ((size_t)cid * H_v + hv) * 32 * 128;

        if (tid < 32) {
            const float g = g_cs_in[((size_t)cid * H_v + hv) * 32 + tid];
            s_g[tid] = g;
            s_eg[tid] = expf(g);
        }

        float sm = 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sm = fmaxf(sm, fmaxf(fmaxf(fabsf(s_acc[mt][nt][0]), fabsf(s_acc[mt][nt][1])),
                                     fmaxf(fabsf(s_acc[mt][nt][2]), fabsf(s_acc[mt][nt][3]))));
            }
        }
        sm = warp_reduce_max(sm);

        float4 wt[8];
        float wm_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                wv = *reinterpret_cast<const float4*>(&W_in[wu_base + (size_t)i * 128 + c4 * 4]);
            }
            wt[p] = wv;
            wm_v = fmaxf(wm_v, fmaxf(fmaxf(fabsf(wv.x), fabsf(wv.y)), fmaxf(fabsf(wv.z), fabsf(wv.w))));
        }
        wm_v = warp_reduce_max(wm_v);
        if (lane == 0) {
            s_wmax[warp] = sm;
            s_wmax[4 + warp] = wm_v;
        }
        __syncthreads();

        const float g_last = s_g[cl - 1];
        if (tid < 32) {
            s_eg_rev[tid] = (tid < cl) ? expf(g_last - s_g[tid]) : 0.0f;
        }
        const float s_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float w_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float s_up, s_dn, w_up, w_dn;
        pow2_scale_from_max(s_all, s_up, s_dn);
        pow2_scale_from_max(w_all, w_up, w_dn);

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int kr0 = warp * 32 + mt * 16 + gid;
            const int kr1 = kr0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc0 = nt * 8 + 2 * tig;
                s_S.s32[vc0][kr0] = __float2half_rn(s_acc[mt][nt][0] * s_up);
                s_S.s32[vc0 + 1][kr0] = __float2half_rn(s_acc[mt][nt][1] * s_up);
                s_S.s32[vc0][kr1] = __float2half_rn(s_acc[mt][nt][2] * s_up);
                s_S.s32[vc0 + 1][kr1] = __float2half_rn(s_acc[mt][nt][3] * s_up);
            }
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(wt[p].x * w_up, wt[p].y * w_up);
            h[1] = __floats2half2_rn(wt[p].z * w_up, wt[p].w * w_up);
            *reinterpret_cast<uint2*>(&s_M.m32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();

        float ws_acc[2][4];
        {
            const int r0 = wm * 16;
            const float sc = w_dn * s_dn;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = wn * 16 + nt * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.s32[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(d, a0, a1, b0);
                }
                ws_acc[nt][0] = sc * d[0];
                ws_acc[nt][1] = sc * d[1];
                ws_acc[nt][2] = sc * d[2];
                ws_acc[nt][3] = sc * d[3];
            }
        }

        float4 qt[8];
        float qm_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                const float sc_q = 0.08838834764831845f * s_eg[i];
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + i) * conv_ch + (size_t)hk * 128 + c4 * 4);
                qv = make_float4(raw.x * sc_q, raw.y * sc_q, raw.z * sc_q, raw.w * sc_q);
            }
            qt[p] = qv;
            qm_v = fmaxf(qm_v, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        qm_v = warp_reduce_max(qm_v);
        if (lane == 0) s_wmax[warp] = qm_v;
        __syncthreads();

        const float q_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float q_up, q_dn;
        pow2_scale_from_max(q_all, q_up, q_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(qt[p].x * q_up, qt[p].y * q_up);
            h[1] = __floats2half2_rn(qt[p].z * q_up, qt[p].w * q_up);
            *reinterpret_cast<uint2*>(&s_M.m32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();

        float oi_acc[2][4];
        {
            const int r0 = wm * 16;
            const float sc = q_dn * s_dn;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = wn * 16 + nt * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.s32[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(d, a0, a1, b0);
                }
                oi_acc[nt][0] = sc * d[0];
                oi_acc[nt][1] = sc * d[1];
                oi_acc[nt][2] = sc * d[2];
                oi_acc[nt][3] = sc * d[3];
            }
        }

        const int r_lo = wm * 16 + gid;
        const int r_hi = r_lo + 8;
        float vn[2][4];
        float vm = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int vc0 = wn * 16 + nt * 8 + 2 * tig;
            const float2 u_lo = (r_lo < cl)
                ? *reinterpret_cast<const float2*>(&U_in[wu_base + (size_t)r_lo * 128 + v0 + vc0])
                : make_float2(0.0f, 0.0f);
            const float2 u_hi = (r_hi < cl)
                ? *reinterpret_cast<const float2*>(&U_in[wu_base + (size_t)r_hi * 128 + v0 + vc0])
                : make_float2(0.0f, 0.0f);
            vn[nt][0] = (r_lo < cl) ? (u_lo.x - ws_acc[nt][0]) : 0.0f;
            vn[nt][1] = (r_lo < cl) ? (u_lo.y - ws_acc[nt][1]) : 0.0f;
            vn[nt][2] = (r_hi < cl) ? (u_hi.x - ws_acc[nt][2]) : 0.0f;
            vn[nt][3] = (r_hi < cl) ? (u_hi.y - ws_acc[nt][3]) : 0.0f;
            vm = fmaxf(vm, fmaxf(fmaxf(fabsf(vn[nt][0]), fabsf(vn[nt][1])),
                                 fmaxf(fabsf(vn[nt][2]), fabsf(vn[nt][3]))));
        }

        const float* qk_src = qk_mask_in + ((size_t)cid * H_v + hv) * 1024;
        float4 qkt[2];
        float qkm = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx4 = p * 128 + tid;
            const float4 qv = *reinterpret_cast<const float4*>(&qk_src[idx4 * 4]);
            qkt[p] = qv;
            qkm = fmaxf(qkm, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        vm = warp_reduce_max(vm);
        qkm = warp_reduce_max(qkm);
        if (lane == 0) {
            s_wmax[warp] = vm;
            s_wmax[4 + warp] = qkm;
        }
        __syncthreads();

        const float v_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float qk_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float v_up, v_dn, qk_up, qk_dn;
        pow2_scale_from_max(v_all, v_up, v_dn);
        pow2_scale_from_max(qk_all, qk_up, qk_dn);

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int vc0 = wn * 16 + nt * 8 + 2 * tig;
            const int vc1 = vc0 + 1;
            s_S.vq.vn[vc0][r_lo] = __float2half_rn(vn[nt][0] * v_up);
            s_S.vq.vn[vc1][r_lo] = __float2half_rn(vn[nt][1] * v_up);
            s_S.vq.vn[vc0][r_hi] = __float2half_rn(vn[nt][2] * v_up);
            s_S.vq.vn[vc1][r_hi] = __float2half_rn(vn[nt][3] * v_up);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 3;
            const int j0 = (idx4 & 7) * 4;
            *reinterpret_cast<__half2*>(&s_S.vq.qk[i][j0]) =
                __floats2half2_rn(qkt[p].x * qk_up, qkt[p].y * qk_up);
            *reinterpret_cast<__half2*>(&s_S.vq.qk[i][j0 + 2]) =
                __floats2half2_rn(qkt[p].z * qk_up, qkt[p].w * qk_up);
        }
        __syncthreads();

        {
            const int r0 = wm * 16;
            const float sc = qk_dn * v_dn;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = wn * 16 + nt * 8;
                float od[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.qk[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_S.vq.qk[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.vn[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(od, a0, a1, b0);
                }
                const int vc0 = col0 + 2 * tig;
                if (r_lo < cl) {
                    const size_t ob = (size_t)(c0 + r_lo) * (size_t)H_v * 128 + (size_t)hv * 128 + v0;
                    *reinterpret_cast<float2*>(&o_out[ob + vc0]) =
                        make_float2(fmaf(sc, od[0], oi_acc[nt][0]), fmaf(sc, od[1], oi_acc[nt][1]));
                }
                if (r_hi < cl) {
                    const size_t ob = (size_t)(c0 + r_hi) * (size_t)H_v * 128 + (size_t)hv * 128 + v0;
                    *reinterpret_cast<float2*>(&o_out[ob + vc0]) =
                        make_float2(fmaf(sc, od[2], oi_acc[nt][2]), fmaf(sc, od[3], oi_acc[nt][3]));
                }
            }
        }

        const float decay = s_eg[cl - 1];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[mt][nt][0] *= decay;
                s_acc[mt][nt][1] *= decay;
                s_acc[mt][nt][2] *= decay;
                s_acc[mt][nt][3] *= decay;
            }
        }

        float4 kg[8];
        float km_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t_glb = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t_glb < cl) {
                const float er = s_eg_rev[t_glb];
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + t_glb) * conv_ch + (size_t)(H_k + hk) * 128 + c4 * 4);
                kv = make_float4(raw.x * er, raw.y * er, raw.z * er, raw.w * er);
            }
            kg[p] = kv;
            km_v = fmaxf(km_v, fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w))));
        }
        km_v = warp_reduce_max(km_v);
        if (lane == 0) s_wmax[warp] = km_v;
        __syncthreads();

        const float k_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float k_up, k_dn;
        pow2_scale_from_max(k_all, k_up, k_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t_glb = idx4 >> 5;
            const int d0 = (idx4 & 31) * 4;
            s_M.m128[d0][t_glb] = __float2half_rn(kg[p].x * k_up);
            s_M.m128[d0 + 1][t_glb] = __float2half_rn(kg[p].y * k_up);
            s_M.m128[d0 + 2][t_glb] = __float2half_rn(kg[p].z * k_up);
            s_M.m128[d0 + 3][t_glb] = __float2half_rn(kg[p].w * k_up);
        }
        __syncthreads();

        const float sc_u = k_dn * v_dn;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col0 = nt * 8;
                float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m128[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m128[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.vn[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(sd, a0, a1, b0);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_acc[mt][nt][r] = fmaf(sc_u, sd[r], s_acc[mt][nt][r]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&S_h[(size_t)r0 * 128 + c0]) =
                make_float2(s_acc[mt][nt][0], s_acc[mt][nt][1]);
            *reinterpret_cast<float2*>(&S_h[(size_t)r1 * 128 + c0]) =
                make_float2(s_acc[mt][nt][2], s_acc[mt][nt][3]);
        }
    }
}


}
