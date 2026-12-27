extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_mla_prep_q_q8_0(
    const float* __restrict__ q_b,
    const uint8_t* __restrict__ k_b_q8_0,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ q_abs,
    int M,
    int NH,
    int qk_nope,
    int kv_lora,
    float theta
) {
    __shared__ hy4g_block_q8_1 s_q8[8];
    const int h = ti_u32_uniform((int)blockIdx.x);
    const int m = ti_u32_uniform((int)blockIdx.y);
    if (h >= NH || m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qn_u = ti_u32_uniform(qk_nope);
    const int kvl_u = ti_u32_uniform(kv_lora);
    const int nb = qn_u >> 5;
    const int head_in_dim = qn_u + 64;
    const float* q_row = q_b + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)head_in_dim;
    float* dst_row = q_abs + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)(kvl_u + 64);

    if (warp < nb) {
        const float v = __ldg(q_row + warp * 32 + lane);
        hy4g_quantize_q8_1_warp32(v, &s_q8[warp], lane);
    }
    __syncthreads();

    const uint8_t* kb_h = k_b_q8_0 + (size_t)h * (size_t)kvl_u * (size_t)nb * 34u;
    const int b_off = lane >> 3;
    const int q_off = lane & 7;
    #pragma unroll 1
    for (int r = warp; r < kvl_u; r += 8) {
        const uint8_t* w_row = kb_h + (size_t)r * (size_t)nb * 34u;
        float acc = 0.0f;
        #pragma unroll 1
        for (int b = b_off; b < nb; b += 4) {
            const uint8_t* blk = w_row + (size_t)b * 34u;
            const float dw = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
            const int w4 = (int)hy4g_load_u32_a2_ldg(blk + 2 + q_off * 4);
            const int y4 = reinterpret_cast<const int*>(s_q8[b].qs)[q_off];
            acc = fmaf(dw * s_q8[b].ds.x, (float)__dp4a(w4, y4, 0), acc);
        }
        const float v = hy4g_warp_sum_f32(acc);
        if (lane == 0) dst_row[r] = v;
    }

    if (tid < 32) {
        const int pos = __ldg(pos_arr + m);
        float sn, cs;
        hy4g_rope_sincos_f64(pos, tid, theta, sn, cs);
        const float x0 = __ldg(q_row + qn_u + 2 * tid);
        const float x1 = __ldg(q_row + qn_u + 2 * tid + 1);
        dst_row[kvl_u + 2 * tid] = x0 * cs - x1 * sn;
        dst_row[kvl_u + 2 * tid + 1] = x0 * sn + x1 * cs;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_mla_prep_q_generic(
    const float* __restrict__ q_b,
    const uint8_t* __restrict__ k_b_raw,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ q_abs,
    int M,
    int NH,
    int qk_nope,
    int kv_lora,
    float theta,
    int dtype_kind
) {
    __shared__ float s_q[256];
    const int h = ti_u32_uniform((int)blockIdx.x);
    const int m = ti_u32_uniform((int)blockIdx.y);
    if (h >= NH || m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qn_u = ti_u32_uniform(qk_nope);
    const int kvl_u = ti_u32_uniform(kv_lora);
    const float* q_row = q_b + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)(qn_u + 64);
    float* dst_row = q_abs + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)(kvl_u + 64);

    if (tid < qn_u) s_q[tid] = __ldg(q_row + tid);
    __syncthreads();

    const size_t elem_b = (dtype_kind == 0) ? 4u : 2u;
    const uint8_t* kb_h = k_b_raw + (size_t)h * (size_t)kvl_u * (size_t)qn_u * elem_b;
    #pragma unroll 1
    for (int r = warp; r < kvl_u; r += 8) {
        float acc = 0.0f;
        const uint8_t* wr = kb_h + (size_t)r * (size_t)qn_u * elem_b;
        for (int k = lane; k < qn_u; k += 32) {
            float wv;
            if (dtype_kind == 0) {
                wv = __ldg(reinterpret_cast<const float*>(wr) + k);
            } else if (dtype_kind == 1) {
                wv = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(wr) + k);
            } else {
                wv = hy4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(wr) + k));
            }
            acc = fmaf(wv, s_q[k], acc);
        }
        const float v = hy4g_warp_sum_f32(acc);
        if (lane == 0) dst_row[r] = v;
    }

    if (tid < 32) {
        const int pos = __ldg(pos_arr + m);
        float sn, cs;
        hy4g_rope_sincos_f64(pos, tid, theta, sn, cs);
        const float x0 = __ldg(q_row + qn_u + 2 * tid);
        const float x1 = __ldg(q_row + qn_u + 2 * tid + 1);
        dst_row[kvl_u + 2 * tid] = x0 * cs - x1 * sn;
        dst_row[kvl_u + 2 * tid + 1] = x0 * sn + x1 * cs;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_mla_vup_gate_q8_0(
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ v_b_q8_0,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int M,
    int NH,
    int v_head,
    int kv_lora
) {
    __shared__ hy4g_block_q8_1 s_ctx[16];
    const int h = ti_u32_uniform((int)blockIdx.x);
    const int m = ti_u32_uniform((int)blockIdx.y);
    if (h >= NH || m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vh_u = ti_u32_uniform(v_head);
    const int kvl_u = ti_u32_uniform(kv_lora);
    const int nb = kvl_u >> 5;
    const float* c_row = ctx + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)kvl_u;
    const float* g_row = gate + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)vh_u;
    float* o_row = out + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)vh_u;

    for (int b = warp; b < nb; b += 8) {
        const float v = __ldg(c_row + b * 32 + lane);
        hy4g_quantize_q8_1_warp32(v, &s_ctx[b], lane);
    }
    __syncthreads();

    const uint8_t* vb_h = v_b_q8_0 + (size_t)h * (size_t)vh_u * (size_t)nb * 34u;
    const int b_off = lane >> 3;
    const int q_off = lane & 7;
    #pragma unroll 1
    for (int r = warp; r < vh_u; r += 8) {
        const uint8_t* w_row = vb_h + (size_t)r * (size_t)nb * 34u;
        float acc = 0.0f;
        #pragma unroll 1
        for (int b = b_off; b < nb; b += 4) {
            const uint8_t* blk = w_row + (size_t)b * 34u;
            const float dw = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(blk));
            const int w4 = (int)hy4g_load_u32_a2_ldg(blk + 2 + q_off * 4);
            const int y4 = reinterpret_cast<const int*>(s_ctx[b].qs)[q_off];
            acc = fmaf(dw * s_ctx[b].ds.x, (float)__dp4a(w4, y4, 0), acc);
        }
        const float v = hy4g_warp_sum_f32(acc);
        if (lane == 0) {
            o_row[r] = v * hy4g_sigmoidf(__ldg(g_row + r));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_mla_vup_gate_q4_k(
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ v_b_q4_k,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int M,
    int NH,
    int v_head,
    int kv_lora
) {
    __shared__ hy4g_block_q8_1 s_ctx[16];
    const int h = ti_u32_uniform((int)blockIdx.x);
    const int m = ti_u32_uniform((int)blockIdx.y);
    if (h >= NH || m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vh_u = ti_u32_uniform(v_head);
    const int kvl_u = ti_u32_uniform(kv_lora);
    const int nb32 = kvl_u >> 5;
    const int nb256 = kvl_u >> 8;
    const float* c_row = ctx + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)kvl_u;
    const float* g_row = gate + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)vh_u;
    float* o_row = out + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)vh_u;

    for (int b = warp; b < nb32; b += 8) {
        const float v = __ldg(c_row + b * 32 + lane);
        hy4g_quantize_q8_1_warp32(v, &s_ctx[b], lane);
    }
    __syncthreads();

    const uint8_t* vb_h = v_b_q4_k + (size_t)h * (size_t)vh_u * (size_t)nb256 * 144u;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    #pragma unroll 1
    for (int r = warp; r < vh_u; r += 8) {
        const uint8_t* wr = vb_h + (size_t)r * (size_t)nb256 * 144u;
        float acc = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < nb256; ++b) {
            const uint8_t* blk = wr + (size_t)b * 144u;
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            uint8_t sc, mn;
            hy4g_get_scale_min_k4_u32(ib, hdr.y, hdr.z, hdr.w, sc, mn);
            const float dl = dd.x * (float)sc;
            const float ml = (sub == 0) ? -(dd.y * (float)mn) : 0.0f;
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(blk + 16 + grp64 * 32 + sub * 8));
            const int w0 = (int)((is_hi ? (qv.x >> 4) : qv.x) & 0x0f0f0f0fu);
            const int w1 = (int)((is_hi ? (qv.y >> 4) : qv.y) & 0x0f0f0f0fu);
            const hy4g_block_q8_1& yb = s_ctx[b * 8 + ib];
            const int2 q8 = reinterpret_cast<const int2*>(yb.qs)[sub];
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc = fmaf(ml, yb.ds.y, fmaf(dl * yb.ds.x, (float)dp, acc));
        }
        const float v = hy4g_warp_sum_f32(acc);
        if (lane == 0) {
            o_row[r] = v * hy4g_sigmoidf(__ldg(g_row + r));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_mla_vup_gate_generic(
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ v_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int M,
    int NH,
    int v_head,
    int kv_lora,
    int dtype_kind
) {
    __shared__ float s_c[512];
    const int h = ti_u32_uniform((int)blockIdx.x);
    const int m = ti_u32_uniform((int)blockIdx.y);
    if (h >= NH || m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vh_u = ti_u32_uniform(v_head);
    const int kvl_u = ti_u32_uniform(kv_lora);
    const float* c_row = ctx + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)kvl_u;
    const float* g_row = gate + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)vh_u;
    float* o_row = out + ((size_t)m * (size_t)NH + (size_t)h) * (size_t)vh_u;

    for (int i = tid; i < kvl_u; i += 256) s_c[i] = __ldg(c_row + i);
    __syncthreads();

    const size_t elem_b = (dtype_kind == 0) ? 4u : 2u;
    const uint8_t* vb_h = v_b_raw + (size_t)h * (size_t)vh_u * (size_t)kvl_u * elem_b;
    #pragma unroll 1
    for (int r = warp; r < vh_u; r += 8) {
        const uint8_t* wr = vb_h + (size_t)r * (size_t)kvl_u * elem_b;
        float acc = 0.0f;
        for (int k = lane; k < kvl_u; k += 32) {
            float wv;
            if (dtype_kind == 0) {
                wv = __ldg(reinterpret_cast<const float*>(wr) + k);
            } else if (dtype_kind == 1) {
                wv = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(wr) + k);
            } else {
                wv = hy4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(wr) + k));
            }
            acc = fmaf(wv, s_c[k], acc);
        }
        const float v = hy4g_warp_sum_f32(acc);
        if (lane == 0) {
            o_row[r] = v * hy4g_sigmoidf(__ldg(g_row + r));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_engram_rows_f32(
    const float* __restrict__ raw_f32,
    const float* __restrict__ lnw,
    const uint8_t* __restrict__ valid,
    float* __restrict__ er_out,
    int M,
    int n_cols,
    int ple_dim
) {
    const int m = ti_u32_uniform((int)blockIdx.x);
    if (m >= M) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nc_u = ti_u32_uniform(n_cols);
    const int pd_u = ti_u32_uniform(ple_dim);
    const int stride = nc_u * pd_u;

    for (int c = warp; c < nc_u; c += 8) {
        const float* src = raw_f32 + ((size_t)m * (size_t)nc_u + (size_t)c) * (size_t)pd_u;
        float* dst = er_out + (size_t)m * (size_t)stride + (size_t)c * (size_t)pd_u;
        const float* w = lnw + (size_t)c * (size_t)pd_u;
        const float vm = __ldg(valid + (size_t)m * (size_t)nc_u + (size_t)c) ? 1.0f : 0.0f;
        float ss = 0.0f;
        for (int col = lane; col < pd_u; col += 32) {
            const float v = __ldg(src + col);
            ss += v * v;
        }
        ss = hy4g_warp_sum_f32(ss);
        const float inv = rsqrtf(ss / (float)pd_u + 1.1920929e-7f);
        for (int col = lane; col < pd_u; col += 32) {
            dst[col] = __ldg(src + col) * inv * __ldg(w + col) * vm;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4g_engram_apply_f32(
    float* __restrict__ x,
    const float* __restrict__ kv_tok_major,
    const float* __restrict__ kvb,
    const float* __restrict__ egate,
    const float* __restrict__ pre_gamma,
    const float* __restrict__ hcs,
    const uint8_t* __restrict__ valid,
    int M,
    int HID,
    int n_cols
) {
    __shared__ float sh4[4][8];
    __shared__ float s_res[4];
    const int m = ti_u32_uniform((int)blockIdx.x);
    const int j = ti_u32_uniform((int)blockIdx.y);
    const int tid = (int)threadIdx.x;
    if (m >= M || j >= 4) return;
    const float EPS = 1.1920929e-7f;

    int anyv = 0;
    for (int c = 0; c < n_cols; ++c) {
        anyv |= __ldg(valid + (size_t)m * (size_t)n_cols + c) ? 1 : 0;
    }
    if (!anyv) return;

    const int hid_u = ti_u32_uniform(HID);
    float* xs = x + ((size_t)m * 4u + (size_t)j) * (size_t)hid_u;
    const float* key = kv_tok_major + ((size_t)m * 5u + (size_t)j) * (size_t)hid_u;
    const float* val = kv_tok_major + ((size_t)m * 5u + 4u) * (size_t)hid_u;

    if (hid_u == 3072) {
        float4* xs4 = reinterpret_cast<float4*>(xs);
        const float4* key4 = reinterpret_cast<const float4*>(key);
        const float4* val4 = reinterpret_cast<const float4*>(val);
        const float4* kb4 = reinterpret_cast<const float4*>(kvb + (size_t)j * 3072u);
        const float4* vb4 = reinterpret_cast<const float4*>(kvb + 4u * 3072u);
        const float4* eg4 = reinterpret_cast<const float4*>(egate + (size_t)j * 3072u);
        const float4* pg4 = reinterpret_cast<const float4*>(pre_gamma);
        const float4* hc4 = reinterpret_cast<const float4*>(hcs + (size_t)j * 3072u);

        float4 va[3];
        float4 vv[3];
        float sx = 0.0f, sk = 0.0f, sv = 0.0f, rdot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int idx = tid + i * 256;
            const float4 a = __ldg(xs4 + idx);
            const float4 k0 = __ldg(key4 + idx);
            const float4 kb = __ldg(kb4 + idx);
            const float4 k = make_float4(k0.x + kb.x, k0.y + kb.y, k0.z + kb.z, k0.w + kb.w);
            const float4 v0 = __ldg(val4 + idx);
            const float4 vb = __ldg(vb4 + idx);
            const float4 v = make_float4(v0.x + vb.x, v0.y + vb.y, v0.z + vb.z, v0.w + vb.w);
            const float4 eg = __ldg(eg4 + idx);
            va[i] = a;
            vv[i] = v;
            sx += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            sk += k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w;
            sv += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            rdot += a.x * k.x * eg.x + a.y * k.y * eg.y + a.z * k.z * eg.z + a.w * k.w * eg.w;
        }
        sx = hy4g_warp_sum_f32(sx);
        sk = hy4g_warp_sum_f32(sk);
        sv = hy4g_warp_sum_f32(sv);
        rdot = hy4g_warp_sum_f32(rdot);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) {
            sh4[0][warp] = sx;
            sh4[1][warp] = sk;
            sh4[2][warp] = sv;
            sh4[3][warp] = rdot;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh4[tid][w];
            s_res[tid] = sum;
        }
        __syncthreads();
        const float xi = rsqrtf(s_res[0] * (1.0f / 3072.0f) + EPS);
        const float ki = rsqrtf(s_res[1] * (1.0f / 3072.0f) + EPS);
        const float vi = rsqrtf(s_res[2] * (1.0f / 3072.0f) + EPS);
        const float dot = (s_res[3] * xi * ki) * rsqrtf(3072.0f);
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float gate = hy4g_sigmoidf(dot < 0.0f ? -mag : mag);
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int idx = tid + i * 256;
            const float4 pg = __ldg(pg4 + idx);
            const float4 hc = __ldg(hc4 + idx);
            float4 a = va[i];
            const float4 v = vv[i];
            a.x += (v.x * vi * pg.x) * (gate + hc.x);
            a.y += (v.y * vi * pg.y) * (gate + hc.y);
            a.z += (v.z * vi * pg.z) * (gate + hc.z);
            a.w += (v.w * vi * pg.w) * (gate + hc.w);
            xs4[idx] = a;
        }
        return;
    }

    float sx = 0.0f, sk = 0.0f, sv = 0.0f, rdot = 0.0f;
    for (int d = tid; d < hid_u; d += 256) {
        const float a = xs[d];
        const float k = key[d] + kvb[(size_t)j * (size_t)hid_u + d];
        const float v = val[d] + kvb[4u * (size_t)hid_u + d];
        sx += a * a;
        sk += k * k;
        sv += v * v;
        rdot += a * k * egate[(size_t)j * (size_t)hid_u + d];
    }
    sx = hy4g_warp_sum_f32(sx);
    sk = hy4g_warp_sum_f32(sk);
    sv = hy4g_warp_sum_f32(sv);
    rdot = hy4g_warp_sum_f32(rdot);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sh4[0][warp] = sx;
        sh4[1][warp] = sk;
        sh4[2][warp] = sv;
        sh4[3][warp] = rdot;
    }
    __syncthreads();
    if (tid < 4) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sh4[tid][w];
        s_res[tid] = sum;
    }
    __syncthreads();
    const float xi = rsqrtf(s_res[0] / (float)hid_u + EPS);
    const float ki = rsqrtf(s_res[1] / (float)hid_u + EPS);
    const float vi = rsqrtf(s_res[2] / (float)hid_u + EPS);
    const float dot = (s_res[3] * xi * ki) * rsqrtf((float)hid_u);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float gate = hy4g_sigmoidf(dot < 0.0f ? -mag : mag);
    for (int d = tid; d < hid_u; d += 256) {
        const float v = val[d] + kvb[4u * (size_t)hid_u + d];
        xs[d] += (v * vi * pre_gamma[d]) * (gate + hcs[(size_t)j * (size_t)hid_u + d]);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_hy4g_idx_kvg_pool_write_f32(
    const float* __restrict__ ik_f,
    const float* __restrict__ tk_nw,
    const float* __restrict__ w_kv_f32,
    const float* __restrict__ w_kg_f32,
    const float* __restrict__ ape,
    const float* __restrict__ knw,
    const int32_t* __restrict__ phys_dsa,
    uint8_t* __restrict__ kpool_dst,
    int g_tok0,
    int n_grp,
    int p0,
    float theta,
    float eps,
    int kpool_q8
) {
    __shared__ float s_ikh[4][128];
    __shared__ float s_acc[128];
    __shared__ float s_red[4];

    const int g_idx = ti_u32_uniform((int)blockIdx.x);
    const int tid = (int)threadIdx.x;
    if (g_idx >= n_grp) return;

    const int tok0 = g_tok0 + g_idx * 4;
    const int pos0 = p0 + tok0;
    const int phys_grp = __ldg(phys_dsa + tok0) >> 2;
    const float tw = __ldg(tk_nw + tid);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = __ldg(ik_f + (size_t)(tok0 + j) * 128u + tid);
        const float ss = hy4g_block_sum_128(x * x, s_red);
        s_ikh[j][tid] = x * rsqrtf(ss * (1.0f / 128.0f) + eps) * tw;
    }
    __syncthreads();

    const float4* wv4 = reinterpret_cast<const float4*>(w_kv_f32 + (size_t)tid * 128u);
    const float4* wg4 = reinterpret_cast<const float4*>(w_kg_f32 + (size_t)tid * 128u);
    float iv0 = 0.0f, iv1 = 0.0f, iv2 = 0.0f, iv3 = 0.0f;
    float ig0 = 0.0f, ig1 = 0.0f, ig2 = 0.0f, ig3 = 0.0f;

    #pragma unroll 1
    for (int k4 = 0; k4 < 32; ++k4) {
        const float4 wv = __ldg(wv4 + k4);
        const float4 wg = __ldg(wg4 + k4);
        const int k = k4 << 2;
        const float4 x0 = *reinterpret_cast<const float4*>(&s_ikh[0][k]);
        iv0 = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x0.z, fmaf(wv.w, x0.w, iv0))));
        ig0 = fmaf(wg.x, x0.x, fmaf(wg.y, x0.y, fmaf(wg.z, x0.z, fmaf(wg.w, x0.w, ig0))));
        const float4 x1 = *reinterpret_cast<const float4*>(&s_ikh[1][k]);
        iv1 = fmaf(wv.x, x1.x, fmaf(wv.y, x1.y, fmaf(wv.z, x1.z, fmaf(wv.w, x1.w, iv1))));
        ig1 = fmaf(wg.x, x1.x, fmaf(wg.y, x1.y, fmaf(wg.z, x1.z, fmaf(wg.w, x1.w, ig1))));
        const float4 x2 = *reinterpret_cast<const float4*>(&s_ikh[2][k]);
        iv2 = fmaf(wv.x, x2.x, fmaf(wv.y, x2.y, fmaf(wv.z, x2.z, fmaf(wv.w, x2.w, iv2))));
        ig2 = fmaf(wg.x, x2.x, fmaf(wg.y, x2.y, fmaf(wg.z, x2.z, fmaf(wg.w, x2.w, ig2))));
        const float4 x3 = *reinterpret_cast<const float4*>(&s_ikh[3][k]);
        iv3 = fmaf(wv.x, x3.x, fmaf(wv.y, x3.y, fmaf(wv.z, x3.z, fmaf(wv.w, x3.w, iv3))));
        ig3 = fmaf(wg.x, x3.x, fmaf(wg.y, x3.y, fmaf(wg.z, x3.z, fmaf(wg.w, x3.w, ig3))));
    }

    const float l0 = ig0 + __ldg(ape + 0 * 128 + tid);
    const float l1 = ig1 + __ldg(ape + 1 * 128 + tid);
    const float l2 = ig2 + __ldg(ape + 2 * 128 + tid);
    const float l3 = ig3 + __ldg(ape + 3 * 128 + tid);
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));
    const float wv_sum = ((e0 * iv0 + e1 * iv1) + (e2 * iv2 + e3 * iv3)) * inv_s;

    const float ss = hy4g_block_sum_128(wv_sum * wv_sum, s_red);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    s_acc[tid] = wv_sum * inv * __ldg(knw + tid);
    __syncthreads();
    if (tid < 32) {
        float sn, cs;
        hy4g_rope_sincos_f64(pos0, tid, theta, sn, cs);
        const int p = 64 + tid * 2;
        const float x0 = s_acc[p];
        const float x1 = s_acc[p + 1];
        s_acc[p] = x0 * cs - x1 * sn;
        s_acc[p + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    if (kpool_q8) {
        const float v = s_acc[tid];
        const float amax = hy4g_warp_max_f32(fabsf(v));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float isc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        uint8_t* dst = kpool_dst + (size_t)phys_grp * 136u;
        reinterpret_cast<int8_t*>(dst)[tid] = (int8_t)max(-127, min(127, __float2int_rn(v * isc)));
        if ((tid & 31) == 0) {
            reinterpret_cast<uint16_t*>(dst + 128)[tid >> 5] = __half_as_ushort(__float2half(sc));
        }
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(kpool_dst) + (size_t)phys_grp * 128u;
        dst[tid] = __half_as_ushort(__float2half(s_acc[tid]));
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_hy4g_idx_ivg_write_f32(
    const float* __restrict__ ik_f,
    const float* __restrict__ tk_nw,
    const float* __restrict__ w_kv_f32,
    const float* __restrict__ w_kg_f32,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ swa_rings,
    float* __restrict__ ivg_tail,
    int M,
    float eps
) {
    __shared__ float s_ikh[128];
    __shared__ float s_red[4];

    const int m = ti_u32_uniform((int)blockIdx.x);
    const int tid = (int)threadIdx.x;
    if (m >= M) return;

    const float x = __ldg(ik_f + (size_t)m * 128u + tid);
    const float ss = hy4g_block_sum_128(x * x, s_red);
    s_ikh[tid] = x * rsqrtf(ss * (1.0f / 128.0f) + eps) * __ldg(tk_nw + tid);
    __syncthreads();

    const float4* wv4 = reinterpret_cast<const float4*>(w_kv_f32 + (size_t)tid * 128u);
    const float4* wg4 = reinterpret_cast<const float4*>(w_kg_f32 + (size_t)tid * 128u);
    float iv = 0.0f;
    float ig = 0.0f;
    #pragma unroll 1
    for (int k4 = 0; k4 < 32; ++k4) {
        const float4 xv = *reinterpret_cast<const float4*>(&s_ikh[k4 << 2]);
        const float4 wv = __ldg(wv4 + k4);
        const float4 wg = __ldg(wg4 + k4);
        iv = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, iv))));
        ig = fmaf(wg.x, xv.x, fmaf(wg.y, xv.y, fmaf(wg.z, xv.z, fmaf(wg.w, xv.w, ig))));
    }
    const int pos = __ldg(pos_arr + m);
    const int ring = __ldg(swa_rings + m);
    const size_t dst_off = ((size_t)ring * 16u + (size_t)(pos & 15)) * 256u;
    ivg_tail[dst_off + tid] = iv;
    ivg_tail[dst_off + 128u + tid] = ig;
}

__device__ __forceinline__ uint32_t hy4g_pack_f32x2_to_h2_u32(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t hy4g_pack_h16x2_to_u32(__half a, __half b) {
    return ((uint32_t)__half_as_ushort(a)) | (((uint32_t)__half_as_ushort(b)) << 16);
}

__device__ __forceinline__ uint4 hy4g_pack_8_f32_to_h2_u4(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7
) {
    return make_uint4(
        hy4g_pack_f32x2_to_h2_u32(f0, f1),
        hy4g_pack_f32x2_to_h2_u32(f2, f3),
        hy4g_pack_f32x2_to_h2_u32(f4, f5),
        hy4g_pack_f32x2_to_h2_u32(f6, f7)
    );
}

__device__ __forceinline__ void hy4g_load_kv_slot_to_smem(
    __half* dst_row,
    const uint8_t* __restrict__ row,
    int kv_q8,
    int lane
) {
    if (kv_q8) {
        const int4 raw = __ldg(reinterpret_cast<const int4*>(row) + lane);
        const float sc = hy4g_load_f16_as_f32_ldg(reinterpret_cast<const uint16_t*>(row + 512) + (lane >> 2));
        uint4* d4 = reinterpret_cast<uint4*>(dst_row);
        d4[lane * 2] = hy4g_pack_8_f32_to_h2_u4(
            (float)(int8_t)(raw.x & 0xFF) * sc,
            (float)(int8_t)((raw.x >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.x >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.x >> 24) * sc,
            (float)(int8_t)(raw.y & 0xFF) * sc,
            (float)(int8_t)((raw.y >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.y >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.y >> 24) * sc
        );
        d4[lane * 2 + 1] = hy4g_pack_8_f32_to_h2_u4(
            (float)(int8_t)(raw.z & 0xFF) * sc,
            (float)(int8_t)((raw.z >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.z >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.z >> 24) * sc,
            (float)(int8_t)(raw.w & 0xFF) * sc,
            (float)(int8_t)((raw.w >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.w >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.w >> 24) * sc
        );
        reinterpret_cast<uint32_t*>(dst_row + 512)[lane] =
            __ldg(reinterpret_cast<const uint32_t*>(row + 528) + lane);
    } else {
        const uint4* s4 = reinterpret_cast<const uint4*>(row);
        uint4* d4 = reinterpret_cast<uint4*>(dst_row);
        d4[lane * 2] = __ldg(s4 + lane * 2);
        d4[lane * 2 + 1] = __ldg(s4 + lane * 2 + 1);
        reinterpret_cast<uint32_t*>(dst_row + 512)[lane] =
            __ldg(reinterpret_cast<const uint32_t*>(row + 1024) + lane);
    }
}

__device__ __forceinline__ void hy4g_zero_kv_smem_row(__half* dst_row, int lane) {
    uint4* d4 = reinterpret_cast<uint4*>(dst_row);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    d4[lane * 2] = z;
    d4[lane * 2 + 1] = z;
    reinterpret_cast<uint32_t*>(dst_row + 512)[lane] = 0u;
}

extern "C" __global__ __launch_bounds__(256, 2) void k_hy4g_mla_swa_attn_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ swa_rings,
    const int32_t* __restrict__ seq_lens,
    int window,
    int ring_cap,
    int kv_q8,
    int fp16_round,
    int NH,
    int M,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= M || h_base >= NH || split_id >= split_kv) return;

    const int slen = __ldg(seq_lens + m);
    const int pos = slen - 1;
    const int lo = max(0, pos + 1 - window);
    const int n_total = (pos >= lo) ? (pos - lo + 1) : 0;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = lo + split_id * chunk;
    const int k_end = min(pos + 1, k_begin + chunk);

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576u;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576u + col));
            q_frag[u][0] = hy4g_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576u + col));
            q_frag[u][1] = hy4g_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576u + col_pe));
            q_frag[8][0] = hy4g_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576u + col_pe));
            q_frag[8][1] = hy4g_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? __ldg(sinks + h0) : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? __ldg(sinks + h1) : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int swa_ring = swa_rings ? __ldg(swa_rings + m) : 0;
    const int rmask = ring_cap - 1;
    const bool rpow2 = (ring_cap > 0) && ((ring_cap & rmask) == 0);
    const int swa_base = swa_ring * ring_cap;
    const size_t slot_bytes = kv_q8 ? 656u : 1152u;

    #pragma unroll 1
    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int kp = k0 + warp;
            const int slot = swa_base + (rpow2 ? (kp & rmask) : (kp % ring_cap));
            if (lane == 0) s_valid[warp] = 1u;
            hy4g_load_kv_slot_to_smem(&s_kv[warp][0], cache + (size_t)slot * slot_bytes, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            hy4g_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[groupID][d_base + u * 8 + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(q_frag[u][0]), "r"(q_frag[u][1]), "r"(b0)
            );
        }
        {
            const uint32_t b_pe = *reinterpret_cast<const uint32_t*>(&s_kv[groupID][512 + warp * 8 + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(q_frag[8][0]), "r"(q_frag[8][1]), "r"(b_pe)
            );
        }

        s_scores[warp][groupID][tid * 2] = s0;
        s_scores[warp][groupID][tid * 2 + 1] = s1;
        s_scores[warp][groupID + 8][tid * 2] = s2;
        s_scores[warp][groupID + 8][tid * 2 + 1] = s3;
        __syncthreads();

        float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f, ts3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ts0 += s_scores[w][groupID][tid * 2];
            ts1 += s_scores[w][groupID][tid * 2 + 1];
            ts2 += s_scores[w][groupID + 8][tid * 2];
            ts3 += s_scores[w][groupID + 8][tid * 2 + 1];
        }
        const bool v_even = (tid * 2 < k_cnt) && (s_valid[tid * 2] != 0);
        const bool v_odd = (tid * 2 + 1 < k_cnt) && (s_valid[tid * 2 + 1] != 0);
        const float kq_scale = 0.0625f;
        ts0 = v_even ? (ts0 * kq_scale) : -INFINITY;
        ts1 = v_odd ? (ts1 * kq_scale) : -INFINITY;
        ts2 = v_even ? (ts2 * kq_scale) : -INFINITY;
        ts3 = v_odd ? (ts3 * kq_scale) : -INFINITY;

        float tm0 = fmaxf(ts0, ts1);
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        const float m0_new = fmaxf(m0, tm0);
        const float exp_m0 = (l0 > 0.0f && m0_new > -1e30f) ? expf(m0 - m0_new) : 0.0f;
        const float p0 = (v_even && m0_new > -1e30f) ? expf(ts0 - m0_new) : 0.0f;
        const float p1 = (v_odd && m0_new > -1e30f) ? expf(ts1 - m0_new) : 0.0f;
        float tl0 = p0 + p1;
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        l0 = l0 * exp_m0 + tl0;
        m0 = m0_new;

        float tm1 = fmaxf(ts2, ts3);
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
        const float m1_new = fmaxf(m1, tm1);
        const float exp_m1 = (l1 > 0.0f && m1_new > -1e30f) ? expf(m1 - m1_new) : 0.0f;
        const float p2 = (v_even && m1_new > -1e30f) ? expf(ts2 - m1_new) : 0.0f;
        const float p3 = (v_odd && m1_new > -1e30f) ? expf(ts3 - m1_new) : 0.0f;
        float tl1 = p2 + p3;
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l1 = l1 * exp_m1 + tl1;
        m1 = m1_new;

        const uint32_t a0 = hy4g_pack_f32x2_to_h2_u32(p0, p1);
        const uint32_t a1 = hy4g_pack_f32x2_to_h2_u32(p2, p3);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            acc[u][0] *= exp_m0;
            acc[u][1] *= exp_m0;
            acc[u][2] *= exp_m1;
            acc[u][3] *= exp_m1;
            const int col_v = d_base + u * 8 + groupID;
            const uint32_t bv = hy4g_pack_h16x2_to_u32(s_kv[tid * 2][col_v], s_kv[tid * 2 + 1][col_v]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(acc[u][0]), "+f"(acc[u][1]), "+f"(acc[u][2]), "+f"(acc[u][3])
                : "r"(a0), "r"(a1), "r"(bv)
            );
        }
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * (size_t)NH + (size_t)h0) * 512u;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) {
                    c0 = __half2float(__float2half_rn(c0));
                    c1 = __half2float(__float2half_rn(c1));
                }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * (size_t)NH + (size_t)h1) * 512u;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) {
                    c0 = __half2float(__float2half_rn(c0));
                    c1 = __half2float(__float2half_rn(c1));
                }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * (size_t)NH + (size_t)h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512u;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * (size_t)NH + (size_t)h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512u;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}
