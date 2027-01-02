use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::cublas::CublasHandle;
use ti_cuda::{CudaContext, CudaStream};
use ti_engram::graft::apply_engram_gate_inject_f64;
use ti_format::gguf::GgmlType;
use ti_format::router_steer::RouterSteerSpace;
use ti_moe::dax_throttle::apply_cache_prior_rerank;
use ti_nemochonk::config::{
    greedy_argmax_readout_eligible, sparse_wdown_enabled_for_matrix, ExpertGatingFunc,
    NemoChonkConfig, NemoChonkKvQuant, NemoChonkRuntimeConfig, NemoChonkTensorMap, RouterBiasSpace,
    WDownMatrixKind, NEMOCHONK_DEFAULT_L2_EPS, NEMOCHONK_RELU2_TANH_CLAMP,
};
use ti_nemochonk::cpu_moe::{
    route_nemochonk_topk_vec, AsyncCpuMoeRunner, BatchExpertRoute, CpuMoePrecision,
};
use ti_nemochonk::forward_cpu::{
    forward_token_cpu_with_lora, forward_token_cpu_with_opts, gdp_step_cpu, mqa_dsa_step_cpu,
    route_nemochonk_topk_steered, wide_residual_read, wide_residual_write, CpuFfnWeights,
    CpuLoraPair, CpuMixerWeights, GdpCpuWeights, LatentMoeCpuWeights, LayerCpuLora,
    MqaDsaCpuWeights, MtpCpuWeights, NemoChonkCpuModel, RawWeightMatrix, RoutedExpertsStorage,
    TrunkCpuLayer, WideResFfnWeights,
};
use ti_nemochonk::ptx::{
    validate_smem_caps, MoePlanPublishGrouped4Args, MoePlanPublishGrouped8Args, Mxfp4WeightLayout,
    NcCompactLogitsWire, NcMoeGroup4Desc, NcMoeGroup8Desc, NcMoeTopKDesc, NemoChonkPtx,
    SpanExpertTcSpec, NC_BLOCK_Q8_1_BYTES, NC_COMPACT_LOGITS_PARTS, NC_LOGITS_TOPK_MAX,
    NC_MOE_GROUP8_MAX, NC_Q4_K_BLOCK_BYTES,
};
use ti_nemochonk::quants::{
    bf16_to_f32, dequantize_row_q4_k, dequantize_row_q8_0, f32_to_bf16, layernorm_f32,
    quantize_row_q4_k, quantize_row_q8_0, quantize_row_q8_1_scalar, relu2_tanh_clamp_f32,
    rmsnorm_f32, BlockQ8_1, BLOCK_MXFP4_BYTES, BLOCK_Q8_0_BYTES, QK8_0, QK_K, QK_MXFP4,
};
use ti_nemochonk::repack_r4::{
    build_relu2_sparse_masks_f32, col_major_bf16_bytes, col_major_mxfp4_bytes, col_major_q4_k_bytes,
    col_major_q8_0_bytes, moe_mid_sparse_alias_layout, r4_matrix_bytes,
    repack_bf16_to_col_major_into, repack_mxfp4_to_r4_bytes, repack_mxfp4_wdown_to_col_major_into,
    repack_q4_k_to_col_major_into, repack_q8_0_to_col_major_into, ColMajorBF16,
    ColMajorMxfp4WDown, ColMajorQ4_K, ColMajorQ8_0, Mxfp4R4Matrix, NemochonkCpuArena,
};
use ti_nemochonk::runtime::span_prefill::SpanPrefillConfig;
use ti_nemochonk::runtime::NemoChonkRuntime;
use ti_nemochonk::state::{GdpLayerState, MqaDsaLayerCache, NemoChonkState};

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let u = (bits as f32) * (1.0 / ((1u32 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }

    fn bf16_matrix(&mut self, rows: usize, cols: usize, scale: f32) -> RawWeightMatrix {
        let mut raw = Vec::with_capacity(rows * cols * 2);
        for _ in 0..(rows * cols) {
            let h = f32_to_bf16(self.next_f32(scale));
            raw.extend_from_slice(&h.to_le_bytes());
        }
        RawWeightMatrix {
            ty: GgmlType::BF16,
            rows,
            cols,
            row_bytes: cols * 2,
            raw,
        }
    }

    fn f32_matrix(&mut self, rows: usize, cols: usize, scale: f32) -> RawWeightMatrix {
        let mut raw = Vec::with_capacity(rows * cols * 4);
        for _ in 0..(rows * cols) {
            let v = self.next_f32(scale);
            raw.extend_from_slice(&v.to_le_bytes());
        }
        RawWeightMatrix {
            ty: GgmlType::F32,
            rows,
            cols,
            row_bytes: cols * 4,
            raw,
        }
    }

    fn mxfp4_raw(&mut self, rows: usize, cols: usize) -> Vec<u8> {
        let nb = cols / QK_MXFP4;
        let mut out = vec![0u8; rows * nb * BLOCK_MXFP4_BYTES];
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * BLOCK_MXFP4_BYTES;
                out[off] = 123 + ((self.next_u64() % 4) as u8);
                for j in 0..16 {
                    out[off + 1 + j] = (self.next_u64() & 0xff) as u8;
                }
            }
        }
        out
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> Result<f64, String> {
    if a.len() != b.len() {
        return Err(format!("rel_l2 len mismatch {} vs {}", a.len(), b.len()));
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("non-finite value in parity comparison: x={x} y={y}"));
        }
        let d = (x as f64) - (y as f64);
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    Ok(num.sqrt() / den.sqrt().max(1e-6))
}

fn check_rel_l2(label: &str, got: &[f32], expected: &[f32], tol: f64) -> Result<(), String> {
    let err = rel_l2(got, expected)?;
    if err > tol {
        return Err(format!("{label} rel_l2={err:.6e} > tol={tol:.6e}"));
    }
    Ok(())
}

fn test_norms_and_wide_res(ctx: &CudaContext, ptx: &NemoChonkPtx, stream: &CudaStream) -> Result<(), String> {
    let mut rng = Lcg(0x1111_2222_3333_4444);
    let d = 256usize;
    let s_cnt = 3usize;
    let eps = 1e-5f32;
    let ln_eps = 1e-6f32;

    let emb = rng.vec_f32(d, 0.5);
    let hc_read = vec![0.4f32, 0.35, 0.25];
    let norm_w = rng.vec_f32(d, 1.0);
    let hc_mix = vec![0.8f32, 0.1, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.8];
    let hc_write = vec![0.5f32, -0.25, 0.75];
    let u_in = rng.vec_f32(d, 0.3);

    let mut cpu_streams = vec![0.0f32; s_cnt * d];
    for s in 0..s_cnt {
        cpu_streams[s * d..(s + 1) * d].copy_from_slice(&emb);
    }
    let mut cpu_tmp = vec![0.0f32; d];
    let mut cpu_read = vec![0.0f32; d];
    wide_residual_read(&cpu_streams, s_cnt, d, &hc_read, &norm_w, eps, &mut cpu_tmp, &mut cpu_read)?;

    let mut cpu_scratch = vec![0.0f32; s_cnt * d];
    wide_residual_write(&mut cpu_streams, &mut cpu_scratch, s_cnt, d, &hc_mix, &hc_write, &u_in)?;

    let d_emb = ctx.alloc_bytes(d * 4)?;
    let d_streams = ctx.alloc_bytes(s_cnt * d * 4)?;
    let d_hr = ctx.alloc_bytes(s_cnt * 4)?;
    let d_nw = ctx.alloc_bytes(d * 4)?;
    let d_out = ctx.alloc_bytes(d * 4)?;
    let d_hm = ctx.alloc_bytes(s_cnt * s_cnt * 4)?;
    let d_hw = ctx.alloc_bytes(s_cnt * 4)?;
    let d_u = ctx.alloc_bytes(d * 4)?;

    d_emb.upload_async(&emb, stream)?;
    d_hr.upload_async(&hc_read, stream)?;
    d_nw.upload_async(&norm_w, stream)?;
    d_hm.upload_async(&hc_mix, stream)?;
    d_hw.upload_async(&hc_write, stream)?;
    d_u.upload_async(&u_in, stream)?;

    ptx.embed_broadcast_streams(d_emb.as_device_ptr(), d_streams.as_device_ptr(), 1, d, s_cnt, stream)?;
    ptx.hc_read_rmsnorm(
        d_streams.as_device_ptr(),
        d_hr.as_device_ptr(),
        d_nw.as_device_ptr(),
        d_out.as_device_ptr(),
        0,
        1,
        d,
        s_cnt,
        eps,
        stream,
    )?;
    let mut gpu_read = vec![0.0f32; d];
    d_out.download_async(&mut gpu_read, stream)?;

    ptx.hc_write_mix(
        d_streams.as_device_ptr(),
        d_hm.as_device_ptr(),
        d_hw.as_device_ptr(),
        d_u.as_device_ptr(),
        1,
        d,
        s_cnt,
        stream,
    )?;
    let mut gpu_streams = vec![0.0f32; s_cnt * d];
    d_streams.download_async(&mut gpu_streams, stream)?;
    stream.synchronize()?;

    check_rel_l2("hc_read_rmsnorm", &gpu_read, &cpu_read, 1e-4)?;
    check_rel_l2("hc_write_mix", &gpu_streams, &cpu_streams, 1e-4)?;

    let ln_x = rng.vec_f32(d, 0.8);
    let ln_w = rng.vec_f32(d, 1.0);
    let ln_b = rng.vec_f32(d, 0.2);
    let mut cpu_ln = vec![0.0f32; d];
    layernorm_f32(&ln_x, &ln_w, &ln_b, ln_eps, &mut cpu_ln)?;
    d_emb.upload_async(&ln_x, stream)?;
    d_nw.upload_async(&ln_w, stream)?;
    d_u.upload_async(&ln_b, stream)?;
    ptx.layernorm_f32(
        d_emb.as_device_ptr(),
        d_nw.as_device_ptr(),
        d_u.as_device_ptr(),
        d_out.as_device_ptr(),
        1,
        d,
        ln_eps,
        stream,
    )?;
    let mut gpu_ln = vec![0.0f32; d];
    d_out.download_async(&mut gpu_ln, stream)?;
    stream.synchronize()?;
    check_rel_l2("layernorm_f32", &gpu_ln, &cpu_ln, 1e-4)?;

    let mut cpu_act = vec![0.0f32; d];
    for i in 0..d {
        cpu_act[i] = relu2_tanh_clamp_f32(ln_x[i] * 4.0, NEMOCHONK_RELU2_TANH_CLAMP);
    }
    let act_in: Vec<f32> = ln_x.iter().map(|v| v * 4.0).collect();
    d_emb.upload_async(&act_in, stream)?;
    ptx.relu2_tanh16_f32(
        d_emb.as_device_ptr(),
        d_out.as_device_ptr(),
        d,
        NEMOCHONK_RELU2_TANH_CLAMP,
        stream,
    )?;
    let mut gpu_act = vec![0.0f32; d];
    d_out.download_async(&mut gpu_act, stream)?;
    stream.synchronize()?;
    check_rel_l2("relu2_tanh16_f32", &gpu_act, &cpu_act, 1e-4)?;
    Ok(())
}

fn test_gdp_fused_r3(ctx: &CudaContext, ptx: &NemoChonkPtx, stream: &CudaStream) -> Result<(), String> {
    let mut rng = Lcg(0x5555_6666_7777_8888);
    let d = 256usize;
    let h = 2usize;
    let dk = 128usize;
    let dv = 64usize;
    let r = 3usize;
    let d_conv = 4usize;
    let inner = h * dv;
    let q_dim = h * dk;
    let k_dim = r * h * dk;
    let v_dim = r * h * dv;
    let ch = q_dim + k_dim + v_dim;

    let mut cfg = NemoChonkConfig::official_nano_95b();
    cfg.n_layer = 1;
    cfg.n_layer_nextn = 0;
    cfg.n_embd = d;
    cfg.ssm_group_count = h;
    cfg.ssm_time_step_rank = h;
    cfg.ssm_state_size = dk;
    cfg.ssm_inner_size = inner;
    cfg.ssm_num_householder = r;
    cfg.ssm_conv_kernel = d_conv;
    cfg.ssm_decay_min = -20.0;
    cfg.n_head_kv_per_layer = vec![0];
    cfg.feed_forward_length = vec![0];
    cfg.expert_feed_forward_length = vec![0];

    let w_cpu = GdpCpuWeights {
        attn_q: rng.bf16_matrix(q_dim, d, 0.08),
        attn_k: rng.bf16_matrix(k_dim, d, 0.08),
        attn_v: rng.bf16_matrix(v_dim, d, 0.08),
        attn_output: rng.bf16_matrix(d, inner, 0.08),
        attn_gate: rng.bf16_matrix(inner, d, 0.08),
        ssm_conv1d: rng.vec_f32(d_conv * ch, 0.15),
        ssm_alpha: rng.bf16_matrix(h, d, 0.08),
        ssm_beta: rng.bf16_matrix(r * h, d, 0.08),
        ssm_a: vec![-0.35, -0.55],
        ssm_dt_bias: vec![0.2, -0.1],
        ssm_norm: rng.vec_f32(inner, 0.5),
    };

    let mut cpu_st = GdpLayerState::new(h, dk, dv, d_conv, ch)?;
    let d_wq = ctx.alloc_bytes(w_cpu.attn_q.raw.len())?;
    let d_wk = ctx.alloc_bytes(w_cpu.attn_k.raw.len())?;
    let d_wv = ctx.alloc_bytes(w_cpu.attn_v.raw.len())?;
    let d_wo = ctx.alloc_bytes(w_cpu.attn_output.raw.len())?;
    let d_wg = ctx.alloc_bytes(w_cpu.attn_gate.raw.len())?;
    let d_wa = ctx.alloc_bytes(w_cpu.ssm_alpha.raw.len())?;
    let d_wb = ctx.alloc_bytes(w_cpu.ssm_beta.raw.len())?;
    let d_cw = ctx.alloc_bytes(w_cpu.ssm_conv1d.len() * 4)?;
    let d_sa = ctx.alloc_bytes(w_cpu.ssm_a.len() * 4)?;
    let d_dt = ctx.alloc_bytes(w_cpu.ssm_dt_bias.len() * 4)?;
    let d_sn = ctx.alloc_bytes(w_cpu.ssm_norm.len() * 4)?;
    d_wq.upload_async(&w_cpu.attn_q.raw, stream)?;
    d_wk.upload_async(&w_cpu.attn_k.raw, stream)?;
    d_wv.upload_async(&w_cpu.attn_v.raw, stream)?;
    d_wo.upload_async(&w_cpu.attn_output.raw, stream)?;
    d_wg.upload_async(&w_cpu.attn_gate.raw, stream)?;
    d_wa.upload_async(&w_cpu.ssm_alpha.raw, stream)?;
    d_wb.upload_async(&w_cpu.ssm_beta.raw, stream)?;
    d_cw.upload_async(&w_cpu.ssm_conv1d, stream)?;
    d_sa.upload_async(&w_cpu.ssm_a, stream)?;
    d_dt.upload_async(&w_cpu.ssm_dt_bias, stream)?;
    d_sn.upload_async(&w_cpu.ssm_norm, stream)?;

    let d_conv_st = ctx.alloc_bytes((d_conv - 1) * ch * 4)?;
    let d_s_st = ctx.alloc_bytes(h * dv * dk * 4)?;
    d_conv_st.memset_zero_async(0, d_conv_st.bytes(), stream)?;
    d_s_st.memset_zero_async(0, d_s_st.bytes(), stream)?;

    let d_x = ctx.alloc_bytes(d * 4)?;
    let d_q = ctx.alloc_bytes(q_dim * 4)?;
    let d_k = ctx.alloc_bytes(k_dim * 4)?;
    let d_v = ctx.alloc_bytes(v_dim * 4)?;
    let d_mixed = ctx.alloc_bytes(ch * 4)?;
    let d_a = ctx.alloc_bytes(h * 4)?;
    let d_b = ctx.alloc_bytes(r * h * 4)?;
    let d_g = ctx.alloc_bytes(inner * 4)?;
    let d_go = ctx.alloc_bytes(inner * 4)?;
    let d_out = ctx.alloc_bytes(d * 4)?;

    for step in 0..4 {
        let x = rng.vec_f32(d, 0.35);
        let mut cpu_out = vec![0.0f32; d];
        gdp_step_cpu(&cfg, &w_cpu, &mut cpu_st, &x, &mut cpu_out)?;

        d_x.upload_async(&x, stream)?;
        ptx.gemv_bf16(d_wq.as_device_ptr(), d_x.as_device_ptr(), d_q.as_device_ptr(), 1, q_dim, d, stream)?;
        ptx.gemv_bf16(d_wk.as_device_ptr(), d_x.as_device_ptr(), d_k.as_device_ptr(), 1, k_dim, d, stream)?;
        ptx.gemv_bf16(d_wv.as_device_ptr(), d_x.as_device_ptr(), d_v.as_device_ptr(), 1, v_dim, d, stream)?;
        ptx.gemv_bf16(d_wa.as_device_ptr(), d_x.as_device_ptr(), d_a.as_device_ptr(), 1, h, d, stream)?;
        ptx.gemv_bf16(d_wb.as_device_ptr(), d_x.as_device_ptr(), d_b.as_device_ptr(), 1, r * h, d, stream)?;
        ptx.gemv_bf16(d_wg.as_device_ptr(), d_x.as_device_ptr(), d_g.as_device_ptr(), 1, inner, d, stream)?;
        ptx.gdp_conv1d_silu(
            d_q.as_device_ptr(),
            d_k.as_device_ptr(),
            d_v.as_device_ptr(),
            d_cw.as_device_ptr(),
            d_conv_st.as_device_ptr(),
            d_mixed.as_device_ptr(),
            0,
            1,
            1,
            q_dim,
            k_dim,
            v_dim,
            stream,
        )?;
        ptx.gdp_step_fused(
            d_mixed.as_device_ptr(),
            d_a.as_device_ptr(),
            d_b.as_device_ptr(),
            d_dt.as_device_ptr(),
            d_sa.as_device_ptr(),
            d_g.as_device_ptr(),
            d_sn.as_device_ptr(),
            d_s_st.as_device_ptr(),
            d_go.as_device_ptr(),
            0,
            1,
            1,
            h,
            dk,
            dv,
            r,
            cfg.ssm_decay_min,
            NEMOCHONK_DEFAULT_L2_EPS,
            cfg.rms_eps,
            stream,
        )?;
        ptx.gemv_bf16(d_wo.as_device_ptr(), d_go.as_device_ptr(), d_out.as_device_ptr(), 1, d, inner, stream)?;
        let mut gpu_out = vec![0.0f32; d];
        d_out.download_async(&mut gpu_out, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("gdp_step_fused[step={step}]"), &gpu_out, &cpu_out, 5e-4)?;
    }
    Ok(())
}

fn test_mqa_dsa_sparse(ctx: &CudaContext, ptx: &NemoChonkPtx, stream: &CudaStream) -> Result<(), String> {
    let mut rng = Lcg(0x9999_aaaa_bbbb_cccc);
    let d = 256usize;
    let nh = 4usize;
    let hd = 256usize;
    let ih = 4usize;
    let id = 128usize;
    let top_k = 4usize;
    let max_ctx = 16usize;

    let mut cfg = NemoChonkConfig::official_nano_95b();
    cfg.n_layer = 1;
    cfg.n_layer_nextn = 0;
    cfg.n_embd = d;
    cfg.n_head = nh;
    cfg.head_dim = hd;
    cfg.value_head_dim = hd;
    cfg.indexer_n_head = ih;
    cfg.indexer_head_dim = id;
    cfg.indexer_top_k = top_k;
    cfg.n_head_kv_per_layer = vec![1];
    cfg.feed_forward_length = vec![0];
    cfg.expert_feed_forward_length = vec![0];

    let w = MqaDsaCpuWeights {
        attn_q: rng.bf16_matrix(nh * hd, d, 0.08),
        attn_k: rng.bf16_matrix(hd, d, 0.08),
        attn_v: rng.bf16_matrix(hd, d, 0.08),
        attn_output: rng.bf16_matrix(d, nh * hd, 0.08),
        idx_q_norm_w: rng.vec_f32(d, 0.8),
        idx_q_norm_b: rng.vec_f32(d, 0.1),
        idx_k_norm_w: rng.vec_f32(id, 0.8),
        idx_k_norm_b: rng.vec_f32(id, 0.1),
        idx_attn_q_b: rng.bf16_matrix(ih * id, d, 0.08),
        idx_attn_k: rng.bf16_matrix(id, d, 0.08),
        idx_proj: rng.f32_matrix(ih, d, 0.1),
    };

    let mut cpu_cache = MqaDsaLayerCache::new(max_ctx, 1, hd, hd, id)?;
    let d_wq = ctx.alloc_bytes(w.attn_q.raw.len())?;
    let d_wk = ctx.alloc_bytes(w.attn_k.raw.len())?;
    let d_wv = ctx.alloc_bytes(w.attn_v.raw.len())?;
    let d_wo = ctx.alloc_bytes(w.attn_output.raw.len())?;
    let d_iqw = ctx.alloc_bytes(d * 4)?;
    let d_iqb = ctx.alloc_bytes(d * 4)?;
    let d_ikw = ctx.alloc_bytes(id * 4)?;
    let d_ikb = ctx.alloc_bytes(id * 4)?;
    let d_iq = ctx.alloc_bytes(w.idx_attn_q_b.raw.len())?;
    let d_ik = ctx.alloc_bytes(w.idx_attn_k.raw.len())?;
    let d_ip = ctx.alloc_bytes(w.idx_proj.raw.len())?;
    d_wq.upload_async(&w.attn_q.raw, stream)?;
    d_wk.upload_async(&w.attn_k.raw, stream)?;
    d_wv.upload_async(&w.attn_v.raw, stream)?;
    d_wo.upload_async(&w.attn_output.raw, stream)?;
    d_iqw.upload_async(&w.idx_q_norm_w, stream)?;
    d_iqb.upload_async(&w.idx_q_norm_b, stream)?;
    d_ikw.upload_async(&w.idx_k_norm_w, stream)?;
    d_ikb.upload_async(&w.idx_k_norm_b, stream)?;
    d_iq.upload_async(&w.idx_attn_q_b.raw, stream)?;
    d_ik.upload_async(&w.idx_attn_k.raw, stream)?;
    d_ip.upload_async(&w.idx_proj.raw, stream)?;

    let d_kc = ctx.alloc_bytes(max_ctx * hd * 2)?;
    let d_vc = ctx.alloc_bytes(max_ctx * hd * 2)?;
    let d_ic = ctx.alloc_bytes(max_ctx * id * 2)?;
    let d_x = ctx.alloc_bytes(d * 4)?;
    let d_q = ctx.alloc_bytes(nh * hd * 4)?;
    let d_k = ctx.alloc_bytes(hd * 4)?;
    let d_v = ctx.alloc_bytes(hd * 4)?;
    let d_iqln = ctx.alloc_bytes(d * 4)?;
    let d_iqo = ctx.alloc_bytes(ih * id * 4)?;
    let d_iko = ctx.alloc_bytes(id * 4)?;
    let d_ikln = ctx.alloc_bytes(id * 4)?;
    let d_iw = ctx.alloc_bytes(ih * 4)?;
    let d_sc = ctx.alloc_bytes(max_ctx * 4)?;
    let d_tk = ctx.alloc_bytes(top_k * 4)?;
    let d_mo = ctx.alloc_bytes(nh * hd * 4)?;
    let d_pm = ctx.alloc_bytes(nh * 4 * 4)?;
    let d_pl = ctx.alloc_bytes(nh * 4 * 4)?;
    let d_po = ctx.alloc_bytes(nh * 4 * hd * 4)?;
    let d_out = ctx.alloc_bytes(d * 4)?;
    let d_pos = ctx.alloc_bytes(4)?;

    for step in 0..8usize {
        let x = rng.vec_f32(d, 0.3);
        let mut cpu_out = vec![0.0f32; d];
        mqa_dsa_step_cpu(&cfg, &w, &mut cpu_cache, &x, &mut cpu_out)?;

        let pos_arr = [step as i32];
        d_pos.upload_async(&pos_arr, stream)?;
        d_x.upload_async(&x, stream)?;
        ptx.gemv_bf16(d_wq.as_device_ptr(), d_x.as_device_ptr(), d_q.as_device_ptr(), 1, nh * hd, d, stream)?;
        ptx.gemv_bf16(d_wk.as_device_ptr(), d_x.as_device_ptr(), d_k.as_device_ptr(), 1, hd, d, stream)?;
        ptx.gemv_bf16(d_wv.as_device_ptr(), d_x.as_device_ptr(), d_v.as_device_ptr(), 1, hd, d, stream)?;
        ptx.gemv_bf16(d_ik.as_device_ptr(), d_x.as_device_ptr(), d_iko.as_device_ptr(), 1, id, d, stream)?;
        ptx.layernorm_f32(d_iko.as_device_ptr(), d_ikw.as_device_ptr(), d_ikb.as_device_ptr(), d_ikln.as_device_ptr(), 1, id, cfg.ln_eps, stream)?;
        ptx.kv_append_f16(d_k.as_device_ptr(), d_v.as_device_ptr(), d_kc.as_device_ptr(), d_vc.as_device_ptr(), d_pos.as_device_ptr(), 1, hd, stream)?;
        ptx.kv_append_f16(d_ikln.as_device_ptr(), 0, d_ic.as_device_ptr(), 0, d_pos.as_device_ptr(), 1, id, stream)?;

        let n_kv = step + 1;
        let tk_ptr = if n_kv > top_k {
            ptx.layernorm_f32(d_x.as_device_ptr(), d_iqw.as_device_ptr(), d_iqb.as_device_ptr(), d_iqln.as_device_ptr(), 1, d, cfg.ln_eps, stream)?;
            ptx.gemv_bf16(d_iq.as_device_ptr(), d_iqln.as_device_ptr(), d_iqo.as_device_ptr(), 1, ih * id, d, stream)?;
            ptx.gemv_f32(d_ip.as_device_ptr(), d_x.as_device_ptr(), d_iw.as_device_ptr(), 1, ih, d, stream)?;
            ptx.dsa_indexer_score_f16(d_iqo.as_device_ptr(), d_ic.as_device_ptr(), d_iw.as_device_ptr(), d_pos.as_device_ptr(), d_sc.as_device_ptr(), 1, n_kv, ih, id, stream)?;
            ptx.dsa_topk_select(d_sc.as_device_ptr(), d_pos.as_device_ptr(), d_tk.as_device_ptr(), 1, n_kv, top_k, stream)?;
            d_tk.as_device_ptr()
        } else {
            0
        };
        let n_splits = if step >= 5 { 2 } else { 1 };
        ptx.mqa_attn_f16(
            d_q.as_device_ptr(),
            d_kc.as_device_ptr(),
            d_vc.as_device_ptr(),
            d_pos.as_device_ptr(),
            tk_ptr,
            d_mo.as_device_ptr(),
            d_pm.as_device_ptr(),
            d_pl.as_device_ptr(),
            d_po.as_device_ptr(),
            1,
            nh,
            hd,
            top_k,
            n_splits,
            stream,
        )?;
        ptx.gemv_bf16(d_wo.as_device_ptr(), d_mo.as_device_ptr(), d_out.as_device_ptr(), 1, d, nh * hd, stream)?;
        let mut gpu_out = vec![0.0f32; d];
        d_out.download_async(&mut gpu_out, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("mqa_dsa_f16[step={step}]"), &gpu_out, &cpu_out, 2e-3)?;
    }
    Ok(())
}

fn test_moe_router_and_mxfp4_soa16(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0xdead_beef_cafe_1234);
    let dl = 256usize;
    let fe = 512usize;
    let n_exp = 16usize;
    let top_k = 4usize;

    let logits = rng.vec_f32(n_exp, 2.0);
    let bias = rng.vec_f32(n_exp, 0.3);
    for space in [RouterBiasSpace::Score, RouterBiasSpace::Logit] {
        let cpu_top = route_nemochonk_topk_vec(&logits, &bias, space, top_k, true, 3.16)?;
        let d_l = ctx.alloc_bytes(n_exp * 4)?;
        let d_b = ctx.alloc_bytes(n_exp * 4)?;
        let d_ids = ctx.alloc_bytes(top_k * 4)?;
        let d_ws = ctx.alloc_bytes(top_k * 4)?;
        d_l.upload_async(&logits, stream)?;
        d_b.upload_async(&bias, stream)?;
        ptx.moe_router_topk(
            d_l.as_device_ptr(),
            d_b.as_device_ptr(),
            d_ids.as_device_ptr(),
            d_ws.as_device_ptr(),
            1,
            n_exp,
            top_k,
            space,
            true,
            3.16,
            stream,
        )?;
        let mut g_ids = vec![0i32; top_k];
        let mut g_ws = vec![0.0f32; top_k];
        d_ids.download_async(&mut g_ids, stream)?;
        d_ws.download_async(&mut g_ws, stream)?;
        stream.synchronize()?;
        for j in 0..top_k {
            if g_ids[j] as usize != cpu_top[j].0 {
                return Err(format!(
                    "moe_router_topk ({space:?}) id[{j}] mismatch: gpu={} cpu={}",
                    g_ids[j], cpu_top[j].0
                ));
            }
            if (g_ws[j] - cpu_top[j].1).abs() > 1e-4 {
                return Err(format!(
                    "moe_router_topk ({space:?}) w[{j}] mismatch: gpu={} cpu={}",
                    g_ws[j], cpu_top[j].1
                ));
            }
        }
    }

    let z = rng.vec_f32(dl, 0.6);
    let raw_up = rng.mxfp4_raw(fe, dl);
    let raw_dn = rng.mxfp4_raw(dl, fe);
    let routed_norm = rng.vec_f32(dl, 0.8);

    let r4_up = Mxfp4R4Matrix::from_row_major(&raw_up, fe, dl)?;
    let cm_dn = ColMajorMxfp4WDown::from_row_major(&raw_dn, dl, fe)?;
    let mut q8_z = vec![ti_nemochonk::quants::BlockQ8_1::default(); dl / QK_MXFP4];
    quantize_row_q8_1_scalar(&z, &mut q8_z)?;
    let mut inter = vec![0.0f32; fe];
    r4_up.matvec_q8_1(&q8_z, &mut inter)?;
    for v in &mut inter {
        *v = relu2_tanh_clamp_f32(*v, NEMOCHONK_RELU2_TANH_CLAMP);
    }
    let mut cpu_y = vec![0.0f32; dl];
    let _ = cm_dn.sparse_matvec_accumulate(&inter, 1.5, &mut cpu_y)?;
    let mut cpu_normed = vec![0.0f32; dl];
    rmsnorm_f32(&cpu_y, &routed_norm, 1e-5, &mut cpu_normed)?;

    let d_z = ctx.alloc_bytes(dl * 4)?;
    let d_zq8 = ctx.alloc_bytes((dl / 32) * NC_BLOCK_Q8_1_BYTES)?;
    let d_up_raw = ctx.alloc_bytes(raw_up.len())?;
    let d_dn_raw = ctx.alloc_bytes(raw_dn.len())?;
    let d_up_soa = ctx.alloc_bytes(raw_up.len())?;
    let d_dn_soa = ctx.alloc_bytes(raw_dn.len())?;
    let d_desc = ctx.alloc_bytes(core::mem::size_of::<NcMoeTopKDesc>())?;
    let d_mid = ctx.alloc_bytes((fe / 32) * NC_BLOCK_Q8_1_BYTES)?;
    let d_tmp = ctx.alloc_bytes(dl * 4)?;
    let d_rn = ctx.alloc_bytes(dl * 4)?;
    let d_yout = ctx.alloc_bytes(dl * 4)?;

    d_z.upload_async(&z, stream)?;
    d_up_raw.upload_async(&raw_up, stream)?;
    d_dn_raw.upload_async(&raw_dn, stream)?;
    d_rn.upload_async(&routed_norm, stream)?;
    ptx.quantize_q8_1(d_z.as_device_ptr(), d_zq8.as_device_ptr(), 1, dl, stream)?;
    ptx.repack_mxfp4_soa16(d_up_raw.as_device_ptr(), d_up_soa.as_device_ptr(), fe, dl, stream)?;
    ptx.repack_mxfp4_soa16(d_dn_raw.as_device_ptr(), d_dn_soa.as_device_ptr(), dl, fe, stream)?;

    for soa16 in [false, true] {
        let mut desc = NcMoeTopKDesc::default();
        desc.n_hits = 1;
        desc.up_ptrs[0] = if soa16 {
            d_up_soa.as_device_ptr()
        } else {
            d_up_raw.as_device_ptr()
        };
        desc.down_ptrs[0] = if soa16 {
            d_dn_soa.as_device_ptr()
        } else {
            d_dn_raw.as_device_ptr()
        };
        desc.weights[0] = 1.5;
        d_desc.upload_async(&[desc], stream)?;
        ptx.moe_topk_mxfp4_up_relu2_q8(
            d_desc.as_device_ptr(),
            d_zq8.as_device_ptr(),
            d_mid.as_device_ptr(),
            1,
            fe,
            dl,
            NEMOCHONK_RELU2_TANH_CLAMP,
            soa16,
            stream,
        )?;
        ptx.moe_topk_mxfp4_down_p4(
            d_desc.as_device_ptr(),
            d_mid.as_device_ptr(),
            d_tmp.as_device_ptr(),
            1,
            dl,
            fe,
            soa16,
            stream,
        )?;
        ptx.moe_reduce_routed_norm_f32(
            d_tmp.as_device_ptr(),
            0,
            d_rn.as_device_ptr(),
            d_yout.as_device_ptr(),
            1,
            dl,
            1e-5,
            stream,
        )?;
        let mut gpu_y = vec![0.0f32; dl];
        d_yout.download_async(&mut gpu_y, stream)?;
        stream.synchronize()?;
        check_rel_l2(
            if soa16 { "moe_mxfp4_soa16" } else { "moe_mxfp4_raw" },
            &gpu_y,
            &cpu_normed,
            2.5e-2,
        )?;
    }
    Ok(())
}

pub(crate) fn build_synthetic_e2e_model() -> Result<NemoChonkCpuModel, String> {
    let mut rng = Lcg(0x2026_1218_cafe_babe);
    let d = 256usize;
    let vocab = 512usize;
    let s_cnt = 3usize;
    let h = 2usize;
    let dk = 128usize;
    let dv = 64usize;
    let r = 3usize;
    let d_conv = 4usize;
    let inner = h * dv;
    let q_dim = h * dk;
    let k_dim = r * h * dk;
    let v_dim = r * h * dv;
    let ch = q_dim + k_dim + v_dim;
    let nh = 4usize;
    let hd = 256usize;
    let ih = 4usize;
    let id = 128usize;
    let dense_ff = 256usize;
    let dl = 256usize;
    let fe = 512usize;
    let n_exp = 8usize;
    let top_k = 2usize;

    let cfg = NemoChonkConfig {
        n_layer: 4,
        n_layer_nextn: 1,
        context_length: 1024,
        n_embd: d,
        vocab_size: vocab,
        feed_forward_length: vec![dense_ff, 0, 0, 0, 0],
        expert_feed_forward_length: vec![0, 0, fe, fe, fe],
        n_head: nh,
        n_head_kv_per_layer: vec![0, 0, 1, 0, 1],
        head_dim: hd,
        value_head_dim: hd,
        rope_freq_base: 10000.0,
        rms_eps: 1e-5,
        ln_eps: 1e-6,
        indexer_n_head: ih,
        indexer_head_dim: id,
        indexer_top_k: 4,
        ssm_conv_kernel: d_conv,
        ssm_group_count: h,
        ssm_state_size: dk,
        ssm_time_step_rank: h,
        ssm_inner_size: inner,
        ssm_num_householder: r,
        ssm_decay_min: 0.0,
        wide_stream_count: s_cnt,
        n_expert: n_exp,
        n_expert_used: top_k,
        n_expert_shared: 1,
        moe_latent_size: dl,
        routed_scaling_factor: 3.16,
        norm_topk_prob: true,
        expert_gating_func: ExpertGatingFunc::Sigmoid,
        router_bias_space: RouterBiasSpace::Score,
        relu2_tanh_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
        mtp_has_shortcut: true,
        tokenizer_pre: "tekken-num3".to_string(),
        bos_token_id: 1,
        eos_token_id: 2,
        unk_token_id: 0,
        pad_token_id: 11,
    };
    cfg.validate()?;

    let per_exp = (r4_matrix_bytes(fe, dl)? + 63) & !63;
    let per_dn = (col_major_mxfp4_bytes(dl, fe)? + 63) & !63;
    let arena_cap = (per_exp + per_dn) * n_exp * 3 + 4096;
    let mut arena = NemochonkCpuArena::new_indexed(arena_cap, 5, n_exp, false)?;

    let make_gdp = |rng: &mut Lcg| GdpCpuWeights {
        attn_q: rng.bf16_matrix(q_dim, d, 0.04),
        attn_k: rng.bf16_matrix(k_dim, d, 0.04),
        attn_v: rng.bf16_matrix(v_dim, d, 0.04),
        attn_output: rng.bf16_matrix(d, inner, 0.04),
        attn_gate: rng.bf16_matrix(inner, d, 0.04),
        ssm_conv1d: rng.vec_f32(d_conv * ch, 0.1),
        ssm_alpha: rng.bf16_matrix(h, d, 0.04),
        ssm_beta: rng.bf16_matrix(r * h, d, 0.04),
        ssm_a: vec![-0.4, -0.5],
        ssm_dt_bias: vec![0.1, -0.1],
        ssm_norm: rng.vec_f32(inner, 0.5),
    };
    let make_mqa = |rng: &mut Lcg| MqaDsaCpuWeights {
        attn_q: rng.bf16_matrix(nh * hd, d, 0.04),
        attn_k: rng.bf16_matrix(hd, d, 0.04),
        attn_v: rng.bf16_matrix(hd, d, 0.04),
        attn_output: rng.bf16_matrix(d, nh * hd, 0.04),
        idx_q_norm_w: rng.vec_f32(d, 0.8),
        idx_q_norm_b: rng.vec_f32(d, 0.05),
        idx_k_norm_w: rng.vec_f32(id, 0.8),
        idx_k_norm_b: rng.vec_f32(id, 0.05),
        idx_attn_q_b: rng.bf16_matrix(ih * id, d, 0.04),
        idx_attn_k: rng.bf16_matrix(id, d, 0.04),
        idx_proj: rng.f32_matrix(ih, d, 0.08),
    };
    let make_moe = |rng: &mut Lcg, arena: &mut NemochonkCpuArena, il: usize| -> Result<LatentMoeCpuWeights, String> {
        for eid in 0..n_exp {
            let up = rng.mxfp4_raw(fe, dl);
            let dn = rng.mxfp4_raw(dl, fe);
            arena.insert_expert_mxfp4(il, eid, dl, fe, &up, &dn)?;
        }
        Ok(LatentMoeCpuWeights {
            layer_idx: il,
            expert_ff: fe,
            ffn_norm: rng.vec_f32(d, 0.8),
            ffn_pre_exp_norm: Some(rng.vec_f32(d, 0.8)),
            ffn_gate_inp: rng.f32_matrix(n_exp, d, 0.08),
            exp_probs_b: rng.vec_f32(n_exp, 0.05),
            ffn_latent_down: rng.bf16_matrix(dl, d, 0.04),
            ffn_latent_up: rng.bf16_matrix(d, dl, 0.04),
            ffn_routed_norm: rng.vec_f32(dl, 0.8),
            routed_storage: RoutedExpertsStorage::ArenaMxfp4,
            ffn_up_shexp: rng.bf16_matrix(fe, d, 0.04),
            ffn_down_shexp: rng.bf16_matrix(d, fe, 0.04),
        })
    };

    let hc_id = vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let layers = vec![
        TrunkCpuLayer {
            layer_idx: 0,
            attn_norm: rng.vec_f32(d, 0.8),
            hc_attn_read: vec![0.4, 0.3, 0.3],
            hc_attn_write: vec![0.5, 0.25, 0.25],
            hc_attn_mix: hc_id.clone(),
            hc_ffn: Some(WideResFfnWeights {
                hc_ffn_read: vec![0.3, 0.4, 0.3],
                hc_ffn_write: vec![0.3, 0.4, 0.3],
                hc_ffn_mix: hc_id.clone(),
            }),
            hc_moe_read: None,
            mixer: CpuMixerWeights::Gdp(make_gdp(&mut rng)),
            ffn: CpuFfnWeights::Dense {
                inter_dim: dense_ff,
                ffn_norm: rng.vec_f32(d, 0.8),
                ffn_up: rng.bf16_matrix(dense_ff, d, 0.04),
                ffn_down: rng.bf16_matrix(d, dense_ff, 0.04),
            },
        },
        TrunkCpuLayer {
            layer_idx: 1,
            attn_norm: rng.vec_f32(d, 0.8),
            hc_attn_read: vec![0.3, 0.4, 0.3],
            hc_attn_write: vec![0.25, 0.5, 0.25],
            hc_attn_mix: hc_id.clone(),
            hc_ffn: None,
            hc_moe_read: None,
            mixer: CpuMixerWeights::Gdp(make_gdp(&mut rng)),
            ffn: CpuFfnWeights::None,
        },
        TrunkCpuLayer {
            layer_idx: 2,
            attn_norm: rng.vec_f32(d, 0.8),
            hc_attn_read: vec![0.3, 0.3, 0.4],
            hc_attn_write: vec![0.25, 0.25, 0.5],
            hc_attn_mix: hc_id.clone(),
            hc_ffn: Some(WideResFfnWeights {
                hc_ffn_read: vec![0.4, 0.3, 0.3],
                hc_ffn_write: vec![0.4, 0.3, 0.3],
                hc_ffn_mix: hc_id.clone(),
            }),
            hc_moe_read: Some(vec![0.35, 0.35, 0.30]),
            mixer: CpuMixerWeights::MqaDsa(make_mqa(&mut rng)),
            ffn: CpuFfnWeights::LatentMoE(make_moe(&mut rng, &mut arena, 2)?),
        },
        TrunkCpuLayer {
            layer_idx: 3,
            attn_norm: rng.vec_f32(d, 0.8),
            hc_attn_read: vec![0.35, 0.35, 0.30],
            hc_attn_write: vec![0.35, 0.30, 0.35],
            hc_attn_mix: hc_id.clone(),
            hc_ffn: Some(WideResFfnWeights {
                hc_ffn_read: vec![0.3, 0.4, 0.3],
                hc_ffn_write: vec![0.3, 0.3, 0.4],
                hc_ffn_mix: hc_id.clone(),
            }),
            hc_moe_read: Some(vec![0.30, 0.35, 0.35]),
            mixer: CpuMixerWeights::Gdp(make_gdp(&mut rng)),
            ffn: CpuFfnWeights::LatentMoE(make_moe(&mut rng, &mut arena, 3)?),
        },
    ];

    let mtp = MtpCpuWeights {
        layer_idx: 4,
        nextn_eh_proj: rng.bf16_matrix(d, 2 * d, 0.04),
        nextn_enorm: rng.vec_f32(d, 0.8),
        nextn_hnorm: rng.vec_f32(d, 0.8),
        nextn_shared_head_norm: rng.vec_f32(d, 0.8),
        attn_norm: rng.vec_f32(d, 0.8),
        mixer: make_mqa(&mut rng),
        moe: make_moe(&mut rng, &mut arena, 4)?,
    };

    let empty_spec = ti_nemochonk::config::NemoChonkTensorSpec {
        name: String::new(),
        ty: GgmlType::F32,
        dims: Vec::new(),
        nbytes: 0,
    };

    Ok(NemoChonkCpuModel {
        cfg,
        tensor_map: NemoChonkTensorMap {
            token_embd: empty_spec.clone(),
            output: empty_spec.clone(),
            output_norm: empty_spec.clone(),
            hc_head_read: empty_spec,
            layers: Vec::new(),
            token_embd_bytes: 0,
            output_bytes: 0,
            trunk_dense_bytes: 0,
            mtp_dense_bytes: 0,
            total_vram_dense_bytes: 0,
            total_routed_bytes: 0,
            total_tensor_count: 0,
        },
        token_embd: rng.bf16_matrix(vocab, d, 0.1),
        output: rng.bf16_matrix(vocab, d, 0.05),
        output_norm: rng.vec_f32(d, 0.8),
        hc_head_read: vec![0.4, 0.3, 0.3],
        layers,
        mtp: Some(mtp),
        arena: Some(arena),
        lora_layers: vec![LayerCpuLora::default(); 4],
        lora_hash: 0,
        lora_pair_count: 0,
    })
}

fn diag_batch_vs_single(
    gpu_rt: &mut NemoChonkRuntime,
    n_layer: usize,
    prompt: &[i32],
) -> Result<String, String> {
    let mut s_ckpts: std::collections::BTreeMap<String, Vec<f32>> =
        std::collections::BTreeMap::new();
    gpu_rt.reset_slot(0)?;
    for &tok in prompt {
        let tr = gpu_rt.forward_token_with_trace(0, tok as u32, true)?;
        for (k, v) in tr.checkpoints {
            if k == "result_output" {
                s_ckpts.insert(k, v);
            } else {
                s_ckpts.entry(k).or_default().extend_from_slice(&v);
            }
        }
    }
    let prompt_u32: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
    let b_out = gpu_rt.prefill_batch_with_checkpoints(0, &prompt_u32)?;
    let mut diag = Vec::new();
    let m = prompt.len();
    for il in 0..n_layer {
        let key = format!("l_out-{il}");
        if let (Some(bv), Some(sv)) = (b_out.checkpoints.get(&key), s_ckpts.get(&key)) {
            if bv.len() == sv.len() && bv.len() % m == 0 {
                let stride = bv.len() / m;
                for t in 0..m {
                    let r = rel_l2(
                        &bv[t * stride..(t + 1) * stride],
                        &sv[t * stride..(t + 1) * stride],
                    )?;
                    if r > 1e-4 {
                        diag.push(format!("{key}[tok={t}]: rel_l2={r:.6e}"));
                        break;
                    }
                }
            }
        }
    }
    if let (Some(bv), Some(sv)) = (
        b_out.checkpoints.get("result_norm"),
        s_ckpts.get("result_norm"),
    ) {
        let stride = bv.len() / m;
        for t in 0..m {
            let r = rel_l2(
                &bv[t * stride..(t + 1) * stride],
                &sv[t * stride..(t + 1) * stride],
            )?;
            if r > 1e-4 {
                diag.push(format!("result_norm[tok={t}]: rel_l2={r:.6e}"));
                break;
            }
        }
    }
    if let (Some(bv), Some(sv)) = (
        b_out.checkpoints.get("result_output"),
        s_ckpts.get("result_output"),
    ) {
        let r = rel_l2(bv, sv)?;
        diag.push(format!("result_output: rel_l2={r:.6e}"));
    }
    Ok(diag.join("; "))
}

fn test_synthetic_e2e_gpu_vs_cpu() -> Result<(), String> {
    let cpu_model = build_synthetic_e2e_model()?;
    let rt_cfg = NemoChonkRuntimeConfig {
        deterministic: true,
        cpu_threads: 2,
        max_context: 64,
        max_slots: 2,
        mtp_draft_depth: 3,
        kv_quant: NemoChonkKvQuant::F16,
        ..NemoChonkRuntimeConfig::default()
    };

    let mut gpu_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, rt_cfg)?;
    let mut cpu_st = NemoChonkState::new(&cpu_model.cfg, 64)?;
    let prompt = [1i32, 7, 42, 13, 99, 5];
    let mut single_last_logits = Vec::new();

    for (idx, &tok) in prompt.iter().enumerate() {
        let cpu_out = forward_token_cpu_with_opts(
            &cpu_model,
            &mut cpu_st,
            tok as u32,
            CpuMoePrecision::FastQ8_1,
            None,
        )?;
        let gpu_out = gpu_rt.forward_token_with_trace(0, tok as u32, false)?;
        check_rel_l2(
            &format!("e2e_h_final[tok={idx}]"),
            &gpu_out.h_final,
            &cpu_out.h_final,
            2.5e-2,
        )?;
        check_rel_l2(
            &format!("e2e_logits[tok={idx}]"),
            &gpu_out.logits,
            &cpu_out.logits,
            2.5e-2,
        )?;
        if idx + 1 == prompt.len() {
            single_last_logits = gpu_out.logits;
        }
    }

    let base_run = gpu_rt.generate_greedy_mtp(0, &prompt, 8, false, 0)?;
    if let Err(orig_err) = check_rel_l2(
        "e2e_batched_prefill_vs_single",
        &base_run.step0_logits,
        &single_last_logits,
        1e-3,
    ) {
        let diag = diag_batch_vs_single(&mut gpu_rt, cpu_model.cfg.n_layer, &prompt)?;
        return Err(format!("{orig_err} | xray={diag}"));
    }

    let base_run2 = gpu_rt.generate_greedy_mtp(0, &prompt, 8, false, 0)?;
    let max_rep_diff = base_run
        .step0_logits
        .iter()
        .zip(base_run2.step0_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if max_rep_diff > 0.0 || base_run.output_ids != base_run2.output_ids {
        return Err(format!(
            "GPU batched repeatability FAILED: max_diff={max_rep_diff:.6e}"
        ));
    }

    let prompt_tc: Vec<i32> = (0..20usize)
        .map(|i| ((i * 23 + 7) % (cpu_model.cfg.vocab_size - 2) + 1) as i32)
        .collect();
    gpu_rt.reset_slot(0)?;
    let mut single_tc_logits = Vec::new();
    for (idx, &tok) in prompt_tc.iter().enumerate() {
        let tr = gpu_rt.forward_token_with_trace(0, tok as u32, false)?;
        if idx + 1 == prompt_tc.len() {
            single_tc_logits = tr.logits;
        }
    }
    let tc_run = gpu_rt.generate_greedy_mtp(0, &prompt_tc, 4, false, 0)?;
    if let Err(orig_err) = check_rel_l2(
        "e2e_batched_prefill_tc_m20_vs_single",
        &tc_run.step0_logits,
        &single_tc_logits,
        1e-3,
    ) {
        let diag = diag_batch_vs_single(&mut gpu_rt, cpu_model.cfg.n_layer, &prompt_tc)?;
        return Err(format!("{orig_err} | xray={diag}"));
    }

    let mtp_run = gpu_rt.generate_greedy_mtp(0, &prompt, 8, true, 3)?;
    if base_run.output_ids != mtp_run.output_ids {
        return Err(format!(
            "GPU batched MTP-3 SpecVerify greedy invariance FAILED: base={:?} vs mtp={:?}",
            base_run.output_ids, mtp_run.output_ids
        ));
    }

    let prompt_a = [1i32, 7, 42, 13];
    let prompt_b = [1i32, 19, 3, 88, 25, 4];
    let dec_a = 17i32;
    let dec_b = 31i32;

    gpu_rt.reset_slot(0)?;
    for &t in &prompt_a {
        let _ = gpu_rt.forward_token_with_trace(0, t as u32, false)?;
    }
    let ref_a = gpu_rt.forward_token_with_trace(0, dec_a as u32, false)?.logits;

    gpu_rt.reset_slot(0)?;
    for &t in &prompt_b {
        let _ = gpu_rt.forward_token_with_trace(0, t as u32, false)?;
    }
    let ref_b = gpu_rt.forward_token_with_trace(0, dec_b as u32, false)?.logits;

    let mut seq_a = gpu_rt.allocate_seq(&[])?;
    let mut seq_b = gpu_rt.allocate_seq(&[])?;
    let pos_a: Vec<i32> = (0..prompt_a.len()).map(|i| i as i32).collect();
    let pos_b: Vec<i32> = (0..prompt_b.len()).map(|i| i as i32).collect();
    let _ = gpu_rt.reserve_positions(&mut seq_a, prompt_a.len())?;
    let _ = gpu_rt.reserve_positions(&mut seq_b, prompt_b.len())?;
    let sa_refs: Vec<&ti_kv::SeqKvState> = vec![&seq_a; prompt_a.len()];
    let sb_refs: Vec<&ti_kv::SeqKvState> = vec![&seq_b; prompt_b.len()];
    let _ = gpu_rt.step_batch(&prompt_a, &pos_a, &sa_refs, &[], &[prompt_a.len() - 1])?;
    let _ = gpu_rt.step_batch(&prompt_b, &pos_b, &sb_refs, &[], &[prompt_b.len() - 1])?;

    let _ = gpu_rt.reserve_positions(&mut seq_a, 1)?;
    let _ = gpu_rt.reserve_positions(&mut seq_b, 1)?;
    let multi_logits = gpu_rt.step_batch(
        &[dec_a, dec_b],
        &[prompt_a.len() as i32, prompt_b.len() as i32],
        &[&seq_a, &seq_b],
        &[],
        &[0, 1],
    )?;
    let vocab = cpu_model.cfg.vocab_size;
    check_rel_l2("e2e_multislot_c2_slot_a", &multi_logits[0..vocab], &ref_a, 1e-3)?;
    check_rel_l2(
        "e2e_multislot_c2_slot_b",
        &multi_logits[vocab..2 * vocab],
        &ref_b,
        1e-3,
    )?;
    gpu_rt.free_seq(seq_a);
    gpu_rt.free_seq(seq_b);
    drop(gpu_rt);

    let fast_cfg = NemoChonkRuntimeConfig {
        deterministic: false,
        vcache_max_swaps: 0,
        cpu_threads: 2,
        max_context: 64,
        max_slots: 1,
        mtp_draft_depth: 3,
        kv_quant: NemoChonkKvQuant::F16,
        ..NemoChonkRuntimeConfig::default()
    };
    let mut fast_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, fast_cfg)?;
    let _ = fast_rt.set_vcache_swaps_frozen(true);
    let prompt_m9 = [1i32, 7, 42, 13, 99, 5, 17, 31, 64];
    for (tag, p) in [("m9", prompt_m9.as_slice()), ("m20", prompt_tc.as_slice())] {
        fast_rt.reset_slot(0)?;
        let mut s_last = Vec::new();
        for (idx, &tok) in p.iter().enumerate() {
            let tr = fast_rt.forward_token_with_trace(0, tok as u32, false)?;
            if idx + 1 == p.len() {
                s_last = tr.logits;
            }
        }
        let b1 = fast_rt.generate_greedy_mtp(0, p, 6, false, 0)?;
        let b2 = fast_rt.generate_greedy_mtp(0, p, 6, false, 0)?;
        let bm = fast_rt.generate_greedy_mtp(0, p, 6, true, 3)?;
        check_rel_l2(
            &format!("e2e_fastq8_hybrid_{tag}_vs_single"),
            &b1.step0_logits,
            &s_last,
            1e-3,
        )?;
        let rep_diff = b1
            .step0_logits
            .iter()
            .zip(b2.step0_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if rep_diff > 0.0 || b1.output_ids != b2.output_ids {
            return Err(format!(
                "e2e_fastq8_hybrid_{tag} repeatability FAILED: max_diff={rep_diff:.6e}"
            ));
        }
        if b1.output_ids != bm.output_ids {
            return Err(format!(
                "e2e_fastq8_hybrid_{tag} MTP invariance FAILED: base={:?} vs mtp={:?}",
                b1.output_ids, bm.output_ids
            ));
        }
    }
    if fast_rt.cuda_graph_count() == 0 {
        return Err("e2e_fastq8_hybrid expected captured CUDA graphs > 0".to_string());
    }
    let g_mtp = fast_rt.generate_greedy_mtp(0, &prompt_m9, 6, true, 3)?;
    drop(fast_rt);
    let eager_cfg = NemoChonkRuntimeConfig {
        deterministic: false,
        vcache_max_swaps: 0,
        cpu_threads: 2,
        max_context: 64,
        max_slots: 1,
        mtp_draft_depth: 3,
        kv_quant: NemoChonkKvQuant::F16,
        use_cuda_graphs: false,
        ..NemoChonkRuntimeConfig::default()
    };
    let mut eager_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, eager_cfg)?;
    let _ = eager_rt.set_vcache_swaps_frozen(true);
    let e_mtp = eager_rt.generate_greedy_mtp(0, &prompt_m9, 6, true, 3)?;
    if eager_rt.cuda_graph_count() != 0 {
        return Err("eager_rt with use_cuda_graphs=false captured graphs".to_string());
    }
    drop(eager_rt);
    if g_mtp.output_ids != e_mtp.output_ids {
        return Err(format!(
            "cuda_graphs vs eager MTP output mismatch: graph={:?} vs eager={:?}",
            g_mtp.output_ids, e_mtp.output_ids
        ));
    }
    for (i, (&a, &b)) in g_mtp
        .step0_logits
        .iter()
        .zip(e_mtp.step0_logits.iter())
        .enumerate()
    {
        if a.to_bits() != b.to_bits() {
            return Err(format!(
                "cuda_graphs vs eager logit[{i}] not bit-exact: {a} vs {b}"
            ));
        }
    }
    Ok(())
}

fn test_batched_kernels_vs_m1(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0x3141_5926_5358_9793);

    for &m in &[6usize, 9usize] {
        let d = 256usize;
        let s_cnt = 3usize;
        let emb = rng.vec_f32(m * d, 0.4);
        let hc_r = vec![0.4f32, 0.3, 0.3];
        let hc_w = vec![0.5f32, 0.25, 0.25];
        let hc_mix = vec![0.8f32, 0.1, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.8];
        let norm_w = rng.vec_f32(d, 0.8);
        let ln_b = rng.vec_f32(d, 0.05);
        let u_in = rng.vec_f32(m * d, 0.3);

        let d_emb = ctx.alloc_bytes(m * d * 4)?;
        let d_st_b = ctx.alloc_bytes(m * s_cnt * d * 4)?;
        let d_st_s = ctx.alloc_bytes(m * s_cnt * d * 4)?;
        let d_hr = ctx.alloc_bytes(s_cnt * 4)?;
        let d_hw = ctx.alloc_bytes(s_cnt * 4)?;
        let d_hm = ctx.alloc_bytes(s_cnt * s_cnt * 4)?;
        let d_nw = ctx.alloc_bytes(d * 4)?;
        let d_lb = ctx.alloc_bytes(d * 4)?;
        let d_u = ctx.alloc_bytes(m * d * 4)?;
        let d_out_b = ctx.alloc_bytes(m * d * 4)?;
        let d_out_s = ctx.alloc_bytes(m * d * 4)?;
        let d_ln_b = ctx.alloc_bytes(m * d * 4)?;
        let d_ln_s = ctx.alloc_bytes(m * d * 4)?;
        d_emb.upload_async(&emb, stream)?;
        d_hr.upload_async(&hc_r, stream)?;
        d_hw.upload_async(&hc_w, stream)?;
        d_hm.upload_async(&hc_mix, stream)?;
        d_nw.upload_async(&norm_w, stream)?;
        d_lb.upload_async(&ln_b, stream)?;
        d_u.upload_async(&u_in, stream)?;

        ptx.embed_broadcast_streams(d_emb.as_device_ptr(), d_st_b.as_device_ptr(), m, d, s_cnt, stream)?;
        ptx.hc_write_mix(d_st_b.as_device_ptr(), d_hm.as_device_ptr(), d_hw.as_device_ptr(), d_u.as_device_ptr(), m, d, s_cnt, stream)?;
        ptx.hc_read_rmsnorm(d_st_b.as_device_ptr(), d_hr.as_device_ptr(), d_nw.as_device_ptr(), d_out_b.as_device_ptr(), 0, m, d, s_cnt, 1e-5, stream)?;
        ptx.layernorm_f32(d_out_b.as_device_ptr(), d_nw.as_device_ptr(), d_lb.as_device_ptr(), d_ln_b.as_device_ptr(), m, d, 1e-6, stream)?;

        for t in 0..m {
            let e_p = d_emb.as_device_ptr() + (t * d * 4) as u64;
            let s_p = d_st_s.as_device_ptr() + (t * s_cnt * d * 4) as u64;
            let u_p = d_u.as_device_ptr() + (t * d * 4) as u64;
            let o_p = d_out_s.as_device_ptr() + (t * d * 4) as u64;
            let l_p = d_ln_s.as_device_ptr() + (t * d * 4) as u64;
            ptx.embed_broadcast_streams(e_p, s_p, 1, d, s_cnt, stream)?;
            ptx.hc_write_mix(s_p, d_hm.as_device_ptr(), d_hw.as_device_ptr(), u_p, 1, d, s_cnt, stream)?;
            ptx.hc_read_rmsnorm(s_p, d_hr.as_device_ptr(), d_nw.as_device_ptr(), o_p, 0, 1, d, s_cnt, 1e-5, stream)?;
            ptx.layernorm_f32(o_p, d_nw.as_device_ptr(), d_lb.as_device_ptr(), l_p, 1, d, 1e-6, stream)?;
        }

        let mut ob = vec![0.0f32; m * d];
        let mut os = vec![0.0f32; m * d];
        let mut lb_v = vec![0.0f32; m * d];
        let mut ls_v = vec![0.0f32; m * d];
        d_out_b.download_async(&mut ob, stream)?;
        d_out_s.download_async(&mut os, stream)?;
        d_ln_b.download_async(&mut lb_v, stream)?;
        d_ln_s.download_async(&mut ls_v, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("batched_hc_read_write[m={m}]"), &ob, &os, 1e-5)?;
        check_rel_l2(&format!("batched_layernorm[m={m}]"), &lb_v, &ls_v, 1e-5)?;
    }

    for &(m, n, k) in &[
        (6usize, 2usize, 256usize),
        (6, 6, 256),
        (6, 128, 256),
        (6, 256, 256),
        (6, 512, 256),
        (6, 768, 256),
        (9, 64, 256),
        (9, 256, 512),
        (9, 512, 256),
    ] {
        let w = rng.bf16_matrix(n, k, 0.05);
        let x = rng.vec_f32(m * k, 0.4);
        let d_w = ctx.alloc_bytes(w.raw.len())?;
        let d_x = ctx.alloc_bytes(m * k * 4)?;
        let d_y_b = ctx.alloc_bytes(m * n * 4)?;
        let d_y_s = ctx.alloc_bytes(m * n * 4)?;
        d_w.upload_async(&w.raw, stream)?;
        d_x.upload_async(&x, stream)?;
        ptx.gemv_bf16(d_w.as_device_ptr(), d_x.as_device_ptr(), d_y_b.as_device_ptr(), m, n, k, stream)?;
        for t in 0..m {
            ptx.gemv_bf16(
                d_w.as_device_ptr(),
                d_x.as_device_ptr() + (t * k * 4) as u64,
                d_y_s.as_device_ptr() + (t * n * 4) as u64,
                1,
                n,
                k,
                stream,
            )?;
        }
        let mut yb = vec![0.0f32; m * n];
        let mut ys = vec![0.0f32; m * n];
        d_y_b.download_async(&mut yb, stream)?;
        d_y_s.download_async(&mut ys, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("batched_gemv_bf16[m={m},n={n},k={k}]"), &yb, &ys, 1e-5)?;
    }

    for &(m, n, k) in &[(6usize, 256usize, 256usize), (9, 512, 256)] {
        let w = rng.bf16_matrix(n, k, 0.05);
        let x = rng.vec_f32(m * k, 0.4);
        let d_w = ctx.alloc_bytes(w.raw.len())?;
        let d_x = ctx.alloc_bytes(m * k * 4)?;
        let d_y_b = ctx.alloc_bytes(m * n * 4)?;
        let d_y_s = ctx.alloc_bytes(m * n * 4)?;
        d_w.upload_async(&w.raw, stream)?;
        d_x.upload_async(&x, stream)?;
        ptx.gemv_bf16_relu2(
            d_w.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y_b.as_device_ptr(),
            m,
            n,
            k,
            NEMOCHONK_RELU2_TANH_CLAMP,
            stream,
        )?;
        for t in 0..m {
            ptx.gemv_bf16_relu2(
                d_w.as_device_ptr(),
                d_x.as_device_ptr() + (t * k * 4) as u64,
                d_y_s.as_device_ptr() + (t * n * 4) as u64,
                1,
                n,
                k,
                NEMOCHONK_RELU2_TANH_CLAMP,
                stream,
            )?;
        }
        let mut yb = vec![0.0f32; m * n];
        let mut ys = vec![0.0f32; m * n];
        d_y_b.download_async(&mut yb, stream)?;
        d_y_s.download_async(&mut ys, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("batched_gemv_bf16_relu2[m={m},n={n},k={k}]"), &yb, &ys, 1e-5)?;
    }

    for &(m, n, k) in &[(6usize, 4usize, 256usize), (6, 64, 256), (9, 8, 256), (9, 256, 256)] {
        let w = rng.f32_matrix(n, k, 0.05);
        let x = rng.vec_f32(m * k, 0.4);
        let d_w = ctx.alloc_bytes(w.raw.len())?;
        let d_x = ctx.alloc_bytes(m * k * 4)?;
        let d_y_b = ctx.alloc_bytes(m * n * 4)?;
        let d_y_s = ctx.alloc_bytes(m * n * 4)?;
        d_w.upload_async(&w.raw, stream)?;
        d_x.upload_async(&x, stream)?;
        ptx.gemv_f32(d_w.as_device_ptr(), d_x.as_device_ptr(), d_y_b.as_device_ptr(), m, n, k, stream)?;
        for t in 0..m {
            ptx.gemv_f32(
                d_w.as_device_ptr(),
                d_x.as_device_ptr() + (t * k * 4) as u64,
                d_y_s.as_device_ptr() + (t * n * 4) as u64,
                1,
                n,
                k,
                stream,
            )?;
        }
        let mut yb = vec![0.0f32; m * n];
        let mut ys = vec![0.0f32; m * n];
        d_y_b.download_async(&mut yb, stream)?;
        d_y_s.download_async(&mut ys, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("batched_gemv_f32[m={m},n={n},k={k}]"), &yb, &ys, 1e-5)?;
    }

    for &m in &[6usize, 9usize] {
        let h = 2usize;
        let dk = 128usize;
        let dv = 64usize;
        let r = 3usize;
        let d_conv = 4usize;
        let inner = h * dv;
        let q_dim = h * dk;
        let k_dim = r * h * dk;
        let v_dim = r * h * dv;
        let ch = q_dim + k_dim + v_dim;

        let q = rng.vec_f32(m * q_dim, 0.3);
        let k = rng.vec_f32(m * k_dim, 0.3);
        let v = rng.vec_f32(m * v_dim, 0.3);
        let cw = rng.vec_f32(d_conv * ch, 0.15);
        let alpha = rng.vec_f32(m * h, 0.3);
        let beta = rng.vec_f32(m * r * h, 0.3);
        let dt_b = vec![0.2f32, -0.1];
        let ssm_a = vec![-0.35f32, -0.55];
        let gate = rng.vec_f32(m * inner, 0.3);
        let norm = rng.vec_f32(inner, 0.5);

        let d_q = ctx.alloc_bytes(q.len() * 4)?;
        let d_k = ctx.alloc_bytes(k.len() * 4)?;
        let d_v = ctx.alloc_bytes(v.len() * 4)?;
        let d_cw = ctx.alloc_bytes(cw.len() * 4)?;
        let d_a = ctx.alloc_bytes(alpha.len() * 4)?;
        let d_b = ctx.alloc_bytes(beta.len() * 4)?;
        let d_dt = ctx.alloc_bytes(dt_b.len() * 4)?;
        let d_sa = ctx.alloc_bytes(ssm_a.len() * 4)?;
        let d_g = ctx.alloc_bytes(gate.len() * 4)?;
        let d_sn = ctx.alloc_bytes(norm.len() * 4)?;
        d_q.upload_async(&q, stream)?;
        d_k.upload_async(&k, stream)?;
        d_v.upload_async(&v, stream)?;
        d_cw.upload_async(&cw, stream)?;
        d_a.upload_async(&alpha, stream)?;
        d_b.upload_async(&beta, stream)?;
        d_dt.upload_async(&dt_b, stream)?;
        d_sa.upload_async(&ssm_a, stream)?;
        d_g.upload_async(&gate, stream)?;
        d_sn.upload_async(&norm, stream)?;

        let conv_bytes = (d_conv - 1) * ch * 4;
        let s_bytes = h * dv * dk * 4;
        let d_cb = ctx.alloc_bytes(conv_bytes)?;
        let d_sb = ctx.alloc_bytes(s_bytes)?;
        let d_cs = ctx.alloc_bytes(conv_bytes)?;
        let d_ss = ctx.alloc_bytes(s_bytes)?;
        d_cb.memset_zero_async(0, conv_bytes, stream)?;
        d_sb.memset_zero_async(0, s_bytes, stream)?;
        d_cs.memset_zero_async(0, conv_bytes, stream)?;
        d_ss.memset_zero_async(0, s_bytes, stream)?;

        let d_cp_b = ctx.alloc_bytes(8)?;
        let d_sp_b = ctx.alloc_bytes(8)?;
        let d_cp_s = ctx.alloc_bytes(8)?;
        let d_sp_s = ctx.alloc_bytes(8)?;
        d_cp_b.upload_async(&[d_cb.as_device_ptr()], stream)?;
        d_sp_b.upload_async(&[d_sb.as_device_ptr()], stream)?;
        d_cp_s.upload_async(&[d_cs.as_device_ptr()], stream)?;
        d_sp_s.upload_async(&[d_ss.as_device_ptr()], stream)?;

        let d_off = ctx.alloc_bytes(4)?;
        let d_cnt = ctx.alloc_bytes(4)?;
        let d_out_b = ctx.alloc_bytes(m * inner * 4)?;
        let d_out_s = ctx.alloc_bytes(m * inner * 4)?;

        d_off.upload_async(&[0i32], stream)?;
        d_cnt.upload_async(&[m as i32], stream)?;
        ptx.gdp_conv_step_fused_ragged(
            d_q.as_device_ptr(),
            d_k.as_device_ptr(),
            d_v.as_device_ptr(),
            d_cw.as_device_ptr(),
            d_a.as_device_ptr(),
            d_b.as_device_ptr(),
            d_dt.as_device_ptr(),
            d_sa.as_device_ptr(),
            d_g.as_device_ptr(),
            d_sn.as_device_ptr(),
            d_cp_b.as_device_ptr(),
            d_sp_b.as_device_ptr(),
            d_out_b.as_device_ptr(),
            d_off.as_device_ptr(),
            d_cnt.as_device_ptr(),
            0,
            0,
            1,
            0,
            h,
            0.0,
            NEMOCHONK_DEFAULT_L2_EPS,
            1e-5,
            stream,
        )?;

        d_off.upload_async(&[0i32], stream)?;
        d_cnt.upload_async(&[1i32], stream)?;
        for t in 0..m {
            ptx.gdp_conv_step_fused_ragged(
                d_q.as_device_ptr() + (t * q_dim * 4) as u64,
                d_k.as_device_ptr() + (t * k_dim * 4) as u64,
                d_v.as_device_ptr() + (t * v_dim * 4) as u64,
                d_cw.as_device_ptr(),
                d_a.as_device_ptr() + (t * h * 4) as u64,
                d_b.as_device_ptr() + (t * r * h * 4) as u64,
                d_dt.as_device_ptr(),
                d_sa.as_device_ptr(),
                d_g.as_device_ptr() + (t * inner * 4) as u64,
                d_sn.as_device_ptr(),
                d_cp_s.as_device_ptr(),
                d_sp_s.as_device_ptr(),
                d_out_s.as_device_ptr() + (t * inner * 4) as u64,
                d_off.as_device_ptr(),
                d_cnt.as_device_ptr(),
                0,
                0,
                1,
                0,
                h,
                0.0,
                NEMOCHONK_DEFAULT_L2_EPS,
                1e-5,
                stream,
            )?;
        }

        let mut ob = vec![0.0f32; m * inner];
        let mut os = vec![0.0f32; m * inner];
        let mut cb_h = vec![0.0f32; (d_conv - 1) * ch];
        let mut cs_h = vec![0.0f32; (d_conv - 1) * ch];
        let mut sb_h = vec![0.0f32; h * dv * dk];
        let mut ss_h = vec![0.0f32; h * dv * dk];
        d_out_b.download_async(&mut ob, stream)?;
        d_out_s.download_async(&mut os, stream)?;
        d_cb.download_async(&mut cb_h, stream)?;
        d_cs.download_async(&mut cs_h, stream)?;
        d_sb.download_async(&mut sb_h, stream)?;
        d_ss.download_async(&mut ss_h, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("batched_gdp_fused_out[m={m}]"), &ob, &os, 1e-5)?;
        check_rel_l2(&format!("batched_gdp_fused_conv[m={m}]"), &cb_h, &cs_h, 1e-5)?;
        check_rel_l2(&format!("batched_gdp_fused_s[m={m}]"), &sb_h, &ss_h, 1e-5)?;
    }

    for &(m, nh, top_k_idx) in &[(6usize, 4usize, 4usize), (9, 8, 2048), (9, 32, 2048)] {
        let hd = 256usize;
        let ih = 4usize;
        let id = 128usize;
        let max_ctx = 16usize;
        let q = rng.vec_f32(m * nh * hd, 0.3);
        let k = rng.vec_f32(m * hd, 0.3);
        let v = rng.vec_f32(m * hd, 0.3);
        let iq = rng.vec_f32(m * ih * id, 0.3);
        let ik = rng.vec_f32(m * id, 0.3);
        let iw = rng.vec_f32(m * ih, 0.3);

        let d_q = ctx.alloc_bytes(q.len() * 4)?;
        let d_k = ctx.alloc_bytes(k.len() * 4)?;
        let d_v = ctx.alloc_bytes(v.len() * 4)?;
        let d_iq = ctx.alloc_bytes(iq.len() * 4)?;
        let d_ik = ctx.alloc_bytes(ik.len() * 4)?;
        let d_iw = ctx.alloc_bytes(iw.len() * 4)?;
        d_q.upload_async(&q, stream)?;
        d_k.upload_async(&k, stream)?;
        d_v.upload_async(&v, stream)?;
        d_iq.upload_async(&iq, stream)?;
        d_ik.upload_async(&ik, stream)?;
        d_iw.upload_async(&iw, stream)?;

        let d_kc_b = ctx.alloc_bytes(max_ctx * hd * 2)?;
        let d_vc_b = ctx.alloc_bytes(max_ctx * hd * 2)?;
        let d_ic_b = ctx.alloc_bytes(max_ctx * id * 2)?;
        let d_kc_s = ctx.alloc_bytes(max_ctx * hd * 2)?;
        let d_vc_s = ctx.alloc_bytes(max_ctx * hd * 2)?;
        let d_ic_s = ctx.alloc_bytes(max_ctx * id * 2)?;
        let d_pos = ctx.alloc_bytes(m * 4)?;
        let d_sc = ctx.alloc_bytes(m * max_ctx * 4)?;
        let d_tk = ctx.alloc_bytes(m * top_k_idx.min(max_ctx) * 4)?;
        let d_out_b = ctx.alloc_bytes(m * nh * hd * 4)?;
        let d_out_s = ctx.alloc_bytes(m * nh * hd * 4)?;
        let d_pm = ctx.alloc_bytes(m * nh * 4)?;
        let d_pl = ctx.alloc_bytes(m * nh * 4)?;
        let d_po = ctx.alloc_bytes(m * nh * hd * 4)?;

        let pos_all: Vec<i32> = (0..m as i32).collect();
        d_pos.upload_async(&pos_all, stream)?;
        ptx.kv_append_f16(d_k.as_device_ptr(), d_v.as_device_ptr(), d_kc_b.as_device_ptr(), d_vc_b.as_device_ptr(), d_pos.as_device_ptr(), m, hd, stream)?;
        ptx.kv_append_f16(d_ik.as_device_ptr(), 0, d_ic_b.as_device_ptr(), 0, d_pos.as_device_ptr(), m, id, stream)?;
        let tk_b = if m > top_k_idx {
            ptx.dsa_indexer_score_f16(d_iq.as_device_ptr(), d_ic_b.as_device_ptr(), d_iw.as_device_ptr(), d_pos.as_device_ptr(), d_sc.as_device_ptr(), m, m, ih, id, stream)?;
            ptx.dsa_topk_select(d_sc.as_device_ptr(), d_pos.as_device_ptr(), d_tk.as_device_ptr(), m, m, top_k_idx, stream)?;
            d_tk.as_device_ptr()
        } else {
            0
        };
        ptx.mqa_attn_f16(
            d_q.as_device_ptr(),
            d_kc_b.as_device_ptr(),
            d_vc_b.as_device_ptr(),
            d_pos.as_device_ptr(),
            tk_b,
            d_out_b.as_device_ptr(),
            d_pm.as_device_ptr(),
            d_pl.as_device_ptr(),
            d_po.as_device_ptr(),
            m,
            nh,
            hd,
            top_k_idx,
            1,
            stream,
        )?;

        for t in 0..m {
            let p_ptr = d_pos.as_device_ptr() + (t * 4) as u64;
            ptx.kv_append_f16(
                d_k.as_device_ptr() + (t * hd * 4) as u64,
                d_v.as_device_ptr() + (t * hd * 4) as u64,
                d_kc_s.as_device_ptr(),
                d_vc_s.as_device_ptr(),
                p_ptr,
                1,
                hd,
                stream,
            )?;
            ptx.kv_append_f16(
                d_ik.as_device_ptr() + (t * id * 4) as u64,
                0,
                d_ic_s.as_device_ptr(),
                0,
                p_ptr,
                1,
                id,
                stream,
            )?;
            let n_kv = t + 1;
            let tk_s = if n_kv > top_k_idx {
                ptx.dsa_indexer_score_f16(
                    d_iq.as_device_ptr() + (t * ih * id * 4) as u64,
                    d_ic_s.as_device_ptr(),
                    d_iw.as_device_ptr() + (t * ih * 4) as u64,
                    p_ptr,
                    d_sc.as_device_ptr(),
                    1,
                    n_kv,
                    ih,
                    id,
                    stream,
                )?;
                ptx.dsa_topk_select(d_sc.as_device_ptr(), p_ptr, d_tk.as_device_ptr(), 1, n_kv, top_k_idx, stream)?;
                d_tk.as_device_ptr()
            } else {
                0
            };
            ptx.mqa_attn_f16(
                d_q.as_device_ptr() + (t * nh * hd * 4) as u64,
                d_kc_s.as_device_ptr(),
                d_vc_s.as_device_ptr(),
                p_ptr,
                tk_s,
                d_out_s.as_device_ptr() + (t * nh * hd * 4) as u64,
                d_pm.as_device_ptr(),
                d_pl.as_device_ptr(),
                d_po.as_device_ptr(),
                1,
                nh,
                hd,
                top_k_idx,
                1,
                stream,
            )?;
        }

        let mut ob = vec![0.0f32; m * nh * hd];
        let mut os = vec![0.0f32; m * nh * hd];
        d_out_b.download_async(&mut ob, stream)?;
        d_out_s.download_async(&mut os, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("batched_mqa_dsa[m={m},nh={nh},tk={top_k_idx}]"), &ob, &os, 1e-5)?;
    }

    for &m in &[6usize, 9usize] {
        let dl = 256usize;
        let fe = 512usize;
        let n_exp = 8usize;
        let top_k = 2usize;
        let d = 256usize;
        let gate_w = rng.f32_matrix(n_exp, d, 0.08);
        let bias = rng.vec_f32(n_exp, 0.05);
        let x_rt = rng.vec_f32(m * d, 0.4);
        let z_lat = rng.vec_f32(m * dl, 0.5);
        let routed_norm = rng.vec_f32(dl, 0.8);
        let cpu_miss = rng.vec_f32(m * dl, 0.25);

        let d_gw = ctx.alloc_bytes(gate_w.raw.len())?;
        let d_bias = ctx.alloc_bytes(n_exp * 4)?;
        let d_xrt = ctx.alloc_bytes(m * d * 4)?;
        let d_ids_b = ctx.alloc_bytes(m * top_k * 4)?;
        let d_ws_b = ctx.alloc_bytes(m * top_k * 4)?;
        let d_ids_s = ctx.alloc_bytes(m * top_k * 4)?;
        let d_ws_s = ctx.alloc_bytes(m * top_k * 4)?;
        d_gw.upload_async(&gate_w.raw, stream)?;
        d_bias.upload_async(&bias, stream)?;
        d_xrt.upload_async(&x_rt, stream)?;

        ptx.moe_router_gemv_topk(
            d_gw.as_device_ptr(),
            d_xrt.as_device_ptr(),
            d_bias.as_device_ptr(),
            d_ids_b.as_device_ptr(),
            d_ws_b.as_device_ptr(),
            m,
            d,
            n_exp,
            top_k,
            RouterBiasSpace::Score,
            true,
            3.16,
            stream,
        )?;
        for t in 0..m {
            ptx.moe_router_gemv_topk(
                d_gw.as_device_ptr(),
                d_xrt.as_device_ptr() + (t * d * 4) as u64,
                d_bias.as_device_ptr(),
                d_ids_s.as_device_ptr() + (t * top_k * 4) as u64,
                d_ws_s.as_device_ptr() + (t * top_k * 4) as u64,
                1,
                d,
                n_exp,
                top_k,
                RouterBiasSpace::Score,
                true,
                3.16,
                stream,
            )?;
        }
        let mut ids_b = vec![0i32; m * top_k];
        let mut ws_b = vec![0.0f32; m * top_k];
        let mut ids_s = vec![0i32; m * top_k];
        let mut ws_s = vec![0.0f32; m * top_k];
        d_ids_b.download_async(&mut ids_b, stream)?;
        d_ws_b.download_async(&mut ws_b, stream)?;
        d_ids_s.download_async(&mut ids_s, stream)?;
        d_ws_s.download_async(&mut ws_s, stream)?;
        stream.synchronize()?;
        if ids_b != ids_s {
            return Err(format!("batched_moe_router[m={m}] ids mismatch: {ids_b:?} vs {ids_s:?}"));
        }
        check_rel_l2(&format!("batched_moe_router_w[m={m}]"), &ws_b, &ws_s, 1e-5)?;

        let mut up_raws = Vec::with_capacity(4);
        let mut dn_raws = Vec::with_capacity(4);
        let mut d_up_raw = Vec::with_capacity(4);
        let mut d_dn_raw = Vec::with_capacity(4);
        let mut d_up_soa = Vec::with_capacity(4);
        let mut d_dn_soa = Vec::with_capacity(4);
        for _ in 0..4 {
            let ur = rng.mxfp4_raw(fe, dl);
            let dr = rng.mxfp4_raw(dl, fe);
            let bur = ctx.alloc_bytes(ur.len())?;
            let bdr = ctx.alloc_bytes(dr.len())?;
            let bus = ctx.alloc_bytes(ur.len())?;
            let bds = ctx.alloc_bytes(dr.len())?;
            bur.upload_async(&ur, stream)?;
            bdr.upload_async(&dr, stream)?;
            ptx.repack_mxfp4_soa16(bur.as_device_ptr(), bus.as_device_ptr(), fe, dl, stream)?;
            ptx.repack_mxfp4_soa16(bdr.as_device_ptr(), bds.as_device_ptr(), dl, fe, stream)?;
            up_raws.push(ur);
            dn_raws.push(dr);
            d_up_raw.push(bur);
            d_dn_raw.push(bdr);
            d_up_soa.push(bus);
            d_dn_soa.push(bds);
        }

        let d_z = ctx.alloc_bytes(m * dl * 4)?;
        let d_zq8_b = ctx.alloc_bytes(m * (dl / 32) * NC_BLOCK_Q8_1_BYTES)?;
        let d_zq8_s = ctx.alloc_bytes(m * (dl / 32) * NC_BLOCK_Q8_1_BYTES)?;
        let d_cm = ctx.alloc_bytes(m * dl * 4)?;
        let d_rn = ctx.alloc_bytes(dl * 4)?;
        d_z.upload_async(&z_lat, stream)?;
        d_cm.upload_async(&cpu_miss, stream)?;
        d_rn.upload_async(&routed_norm, stream)?;
        ptx.quantize_q8_1(d_z.as_device_ptr(), d_zq8_b.as_device_ptr(), m, dl, stream)?;
        for t in 0..m {
            ptx.quantize_q8_1(
                d_z.as_device_ptr() + (t * dl * 4) as u64,
                d_zq8_s.as_device_ptr() + (t * (dl / 32) * NC_BLOCK_Q8_1_BYTES) as u64,
                1,
                dl,
                stream,
            )?;
        }

        let max_slots = m * top_k;
        let d_gdesc = ctx.alloc_bytes(max_slots * core::mem::size_of::<NcMoeGroup8Desc>())?;
        let d_hmask = ctx.alloc_bytes(m * 4)?;
        let d_tdesc = ctx.alloc_bytes(core::mem::size_of::<NcMoeTopKDesc>())?;
        let d_mid = ctx.alloc_bytes(max_slots * (fe / 32) * NC_BLOCK_Q8_1_BYTES)?;
        let d_tmp_b = ctx.alloc_bytes(max_slots * dl * 4)?;
        let d_tmp_s = ctx.alloc_bytes(top_k * dl * 4)?;
        let d_yb = ctx.alloc_bytes(m * dl * 4)?;
        let d_ys = ctx.alloc_bytes(m * dl * 4)?;

        for soa16 in [false, true] {
            let mut hit_masks = vec![0u32; m];
            let mut hits: Vec<(usize, i32, i32, f32, u64, u64)> = Vec::new();
            for t in 0..m {
                let mut mask = 0u32;
                for j in 0..top_k {
                    let eid = ids_b[t * top_k + j] as usize;
                    let wt = ws_b[t * top_k + j];
                    if eid < 4 {
                        mask |= 1u32 << j;
                        let up_p = if soa16 {
                            d_up_soa[eid].as_device_ptr()
                        } else {
                            d_up_raw[eid].as_device_ptr()
                        };
                        let dn_p = if soa16 {
                            d_dn_soa[eid].as_device_ptr()
                        } else {
                            d_dn_raw[eid].as_device_ptr()
                        };
                        hits.push((eid, t as i32, j as i32, wt, up_p, dn_p));
                    }
                }
                hit_masks[t] = mask;
            }
            hits.sort_unstable_by_key(|&(eid, tid, sid, _, _, _)| (eid, tid, sid));
            let mut descs = Vec::new();
            let mut mid_base = 0i32;
            let mut idx = 0usize;
            while idx < hits.len() {
                let (eid, _, _, _, up_p, dn_p) = hits[idx];
                let mut gd = NcMoeGroup8Desc {
                    up_ptr: up_p,
                    down_ptr: dn_p,
                    m_cnt: 0,
                    mid_base,
                    tok_ids: [0; NC_MOE_GROUP8_MAX],
                    slot_ids: [0; NC_MOE_GROUP8_MAX],
                    weights: [0.0; NC_MOE_GROUP8_MAX],
                };
                let mut cnt = 0usize;
                while idx < hits.len() && hits[idx].0 == eid && cnt < NC_MOE_GROUP8_MAX {
                    gd.tok_ids[cnt] = hits[idx].1;
                    gd.slot_ids[cnt] = hits[idx].2;
                    gd.weights[cnt] = hits[idx].3;
                    cnt += 1;
                    idx += 1;
                }
                gd.m_cnt = cnt as i32;
                mid_base += cnt as i32;
                descs.push(gd);
            }
            d_hmask.upload_async(&hit_masks, stream)?;
            if !descs.is_empty() {
                d_gdesc.upload_at_async(0, &descs, stream)?;
                ptx.moe_grouped8_mxfp4_up_relu2_q8(
                    d_gdesc.as_device_ptr(),
                    d_zq8_b.as_device_ptr(),
                    d_mid.as_device_ptr(),
                    descs.len(),
                    fe,
                    dl,
                    NEMOCHONK_RELU2_TANH_CLAMP,
                    soa16,
                    stream,
                )?;
                ptx.moe_grouped8_mxfp4_down_det(
                    d_gdesc.as_device_ptr(),
                    d_mid.as_device_ptr(),
                    d_tmp_b.as_device_ptr(),
                    descs.len(),
                    top_k,
                    dl,
                    fe,
                    soa16,
                    stream,
                )?;
            }
            ptx.moe_reduce_routed_norm_batched_f32(
                d_tmp_b.as_device_ptr(),
                d_hmask.as_device_ptr(),
                d_cm.as_device_ptr(),
                d_rn.as_device_ptr(),
                d_yb.as_device_ptr(),
                m,
                top_k,
                dl,
                1e-5,
                stream,
            )?;

            for t in 0..m {
                let mut td = NcMoeTopKDesc::default();
                for j in 0..top_k {
                    let eid = ids_s[t * top_k + j] as usize;
                    let wt = ws_s[t * top_k + j];
                    if eid < 4 {
                        let hi = td.n_hits as usize;
                        td.up_ptrs[hi] = if soa16 {
                            d_up_soa[eid].as_device_ptr()
                        } else {
                            d_up_raw[eid].as_device_ptr()
                        };
                        td.down_ptrs[hi] = if soa16 {
                            d_dn_soa[eid].as_device_ptr()
                        } else {
                            d_dn_raw[eid].as_device_ptr()
                        };
                        td.weights[hi] = wt;
                        td.n_hits += 1;
                    }
                }
                let nh = td.n_hits as usize;
                if nh > 0 {
                    d_tdesc.upload_async(&[td], stream)?;
                    ptx.moe_topk_mxfp4_up_relu2_q8(
                        d_tdesc.as_device_ptr(),
                        d_zq8_s.as_device_ptr() + (t * (dl / 32) * NC_BLOCK_Q8_1_BYTES) as u64,
                        d_mid.as_device_ptr(),
                        nh,
                        fe,
                        dl,
                        NEMOCHONK_RELU2_TANH_CLAMP,
                        soa16,
                        stream,
                    )?;
                    ptx.moe_topk_mxfp4_down_p4(
                        d_tdesc.as_device_ptr(),
                        d_mid.as_device_ptr(),
                        d_tmp_s.as_device_ptr(),
                        nh,
                        dl,
                        fe,
                        soa16,
                        stream,
                    )?;
                }
                ptx.moe_reduce_routed_norm_f32(
                    d_tmp_s.as_device_ptr(),
                    d_cm.as_device_ptr() + (t * dl * 4) as u64,
                    d_rn.as_device_ptr(),
                    d_ys.as_device_ptr() + (t * dl * 4) as u64,
                    nh,
                    dl,
                    1e-5,
                    stream,
                )?;
            }
            let mut yb = vec![0.0f32; m * dl];
            let mut ys = vec![0.0f32; m * dl];
            d_yb.download_async(&mut yb, stream)?;
            d_ys.download_async(&mut ys, stream)?;
            stream.synchronize()?;
            check_rel_l2(
                &format!("batched_moe_grouped8[m={m},soa16={soa16}]"),
                &yb,
                &ys,
                1e-5,
            )?;
        }

        let per_up = (r4_matrix_bytes(fe, dl)? + 63) & !63;
        let per_dn = (col_major_mxfp4_bytes(dl, fe)? + 63) & !63;
        let mut arena = NemochonkCpuArena::new_indexed((per_up + per_dn) * 4 + 4096, 1, 4, false)?;
        for eid in 0..4 {
            arena.insert_expert_mxfp4(0, eid, dl, fe, &up_raws[eid], &dn_raws[eid])?;
        }
        let pool = PinnedWorkerPool::new(2);
        let mut runner = AsyncCpuMoeRunner::new(dl, fe, top_k, m)?;
        let mut routes = Vec::new();
        for t in 0..m {
            for j in 0..top_k {
                let eid = (ids_b[t * top_k + j] as usize) % 4;
                routes.push(BatchExpertRoute {
                    token_idx: t,
                    slot_idx: j,
                    expert_id: eid,
                    weight: ws_b[t * top_k + j],
                });
            }
        }
        for prec in [
            CpuMoePrecision::ExactF32,
            CpuMoePrecision::FastQ8_1,
            CpuMoePrecision::FastQ8_1Mid,
        ] {
            let mut out_b = vec![0.0f32; m * dl];
            let g_b = runner.spawn_async_batch_grouped(
                &arena,
                Some(&pool),
                0,
                &z_lat,
                m,
                &routes,
                prec,
                NEMOCHONK_RELU2_TANH_CLAMP,
            )?;
            let _ = g_b.join_into(&mut out_b, false)?;

            let mut out_s = vec![0.0f32; m * dl];
            for t in 0..m {
                let mut exps = Vec::new();
                for j in 0..top_k {
                    let eid = (ids_b[t * top_k + j] as usize) % 4;
                    exps.push((eid, ws_b[t * top_k + j]));
                }
                let g_s = runner.spawn_async_m1(
                    &arena,
                    Some(&pool),
                    0,
                    &z_lat[t * dl..(t + 1) * dl],
                    &exps,
                    prec,
                    NEMOCHONK_RELU2_TANH_CLAMP,
                )?;
                let _ = g_s.join_into(&mut out_s[t * dl..(t + 1) * dl], false)?;
            }
            check_rel_l2(&format!("batched_cpu_moe_async[m={m},prec={prec:?}]"), &out_b, &out_s, 1e-5)?;
        }
    }
    Ok(())
}

fn cpu_f64_matmul_bf16(w_raw: &[u8], x: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for t in 0..m {
        let xr = &x[t * k..(t + 1) * k];
        for r in 0..n {
            let wr = &w_raw[r * k * 2..(r + 1) * k * 2];
            let mut acc = 0.0f64;
            for c in 0..k {
                let b = u16::from_le_bytes([wr[c * 2], wr[c * 2 + 1]]);
                acc += (bf16_to_f32(b) as f64) * (xr[c] as f64);
            }
            out[t * n + r] = acc as f32;
        }
    }
    out
}

fn cpu_f64_matmul_f32(w_raw: &[u8], x: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for t in 0..m {
        let xr = &x[t * k..(t + 1) * k];
        for r in 0..n {
            let wr = &w_raw[r * k * 4..(r + 1) * k * 4];
            let mut acc = 0.0f64;
            for c in 0..k {
                let wv = f32::from_le_bytes([
                    wr[c * 4],
                    wr[c * 4 + 1],
                    wr[c * 4 + 2],
                    wr[c * 4 + 3],
                ]);
                acc += (wv as f64) * (xr[c] as f64);
            }
            out[t * n + r] = acc as f32;
        }
    }
    out
}

fn test_gemv_k3072_vs_cpu_f64(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    let k = 3072usize;
    let m = 9usize;
    let x = rng.vec_f32(m * k, 0.35);
    let d_x = ctx.alloc_bytes(m * k * 4)?;
    d_x.upload_async(&x, stream)?;

    for &n in &[24usize, 72, 128, 256, 512, 768] {
        let w = rng.bf16_matrix(n, k, 0.05);
        let cpu_ref = cpu_f64_matmul_bf16(&w.raw, &x, m, n, k);
        let d_w = ctx.alloc_bytes(w.raw.len())?;
        let d_y_b = ctx.alloc_bytes(m * n * 4)?;
        let d_y_s = ctx.alloc_bytes(m * n * 4)?;
        d_w.upload_async(&w.raw, stream)?;
        ptx.gemv_bf16(d_w.as_device_ptr(), d_x.as_device_ptr(), d_y_b.as_device_ptr(), m, n, k, stream)?;
        for t in 0..m {
            ptx.gemv_bf16(
                d_w.as_device_ptr(),
                d_x.as_device_ptr() + (t * k * 4) as u64,
                d_y_s.as_device_ptr() + (t * n * 4) as u64,
                1,
                n,
                k,
                stream,
            )?;
        }
        let mut yb = vec![0.0f32; m * n];
        let mut ys = vec![0.0f32; m * n];
        d_y_b.download_async(&mut yb, stream)?;
        d_y_s.download_async(&mut ys, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("gemv_bf16_k3072_m1_vs_f64[n={n}]"), &ys, &cpu_ref, 1e-5)?;
        check_rel_l2(&format!("gemv_bf16_k3072_m9_vs_f64[n={n}]"), &yb, &cpu_ref, 1e-5)?;
        check_rel_l2(&format!("gemv_bf16_k3072_m9_vs_m1[n={n}]"), &yb, &ys, 1e-6)?;
    }

    for &n in &[4usize, 24, 72, 256, 512] {
        let w = rng.f32_matrix(n, k, 0.05);
        let cpu_ref = cpu_f64_matmul_f32(&w.raw, &x, m, n, k);
        let d_w = ctx.alloc_bytes(w.raw.len())?;
        let d_y_b = ctx.alloc_bytes(m * n * 4)?;
        let d_y_s = ctx.alloc_bytes(m * n * 4)?;
        d_w.upload_async(&w.raw, stream)?;
        ptx.gemv_f32(d_w.as_device_ptr(), d_x.as_device_ptr(), d_y_b.as_device_ptr(), m, n, k, stream)?;
        for t in 0..m {
            ptx.gemv_f32(
                d_w.as_device_ptr(),
                d_x.as_device_ptr() + (t * k * 4) as u64,
                d_y_s.as_device_ptr() + (t * n * 4) as u64,
                1,
                n,
                k,
                stream,
            )?;
        }
        let mut yb = vec![0.0f32; m * n];
        let mut ys = vec![0.0f32; m * n];
        d_y_b.download_async(&mut yb, stream)?;
        d_y_s.download_async(&mut ys, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("gemv_f32_k3072_m1_vs_f64[n={n}]"), &ys, &cpu_ref, 1e-5)?;
        check_rel_l2(&format!("gemv_f32_k3072_m9_vs_f64[n={n}]"), &yb, &cpu_ref, 1e-5)?;
        check_rel_l2(&format!("gemv_f32_k3072_m9_vs_m1[n={n}]"), &yb, &ys, 1e-6)?;
    }
    Ok(())
}

fn test_cublas_tc_split2_m32(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let cublas = CublasHandle::new()?;
    let mut rng = Lcg(0xc0de_f00d_1337_5150);
    let m = 32usize;
    let k = 3072usize;
    let x = rng.vec_f32(m * k, 0.4);
    let d_x = ctx.alloc_bytes(m * k * 4)?;
    d_x.upload_async(&x, stream)?;

    let x_elems = m * k;
    let x_lo_off = (x_elems + 7) & !7usize;
    let d_x_f16 = ctx.alloc_bytes((x_lo_off + x_elems) * 2)?;

    for &(n, w_stage_elems, tag) in &[
        (72usize, 72 * k + x_lo_off, "untiled_n72"),
        (256, 256 * k + x_lo_off, "untiled_n256"),
        (768, 300 * k + x_lo_off, "tiled_n768"),
    ] {
        let w = rng.bf16_matrix(n, k, 0.05);
        let d_w = ctx.alloc_bytes(w.raw.len())?;
        let d_w_stage = ctx.alloc_bytes(w_stage_elems * 2)?;
        let d_y_tc = ctx.alloc_bytes(m * n * 4)?;
        let d_y_s = ctx.alloc_bytes(m * n * 4)?;
        d_w.upload_async(&w.raw, stream)?;

        ptx.gemm_bf16_tc(
            &cublas,
            d_w.as_device_ptr(),
            d_x.as_device_ptr(),
            d_x_f16.as_device_ptr(),
            d_w_stage.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )?;
        for t in 0..m {
            ptx.gemv_bf16(
                d_w.as_device_ptr(),
                d_x.as_device_ptr() + (t * k * 4) as u64,
                d_y_s.as_device_ptr() + (t * n * 4) as u64,
                1,
                n,
                k,
                stream,
            )?;
        }
        let mut y_tc = vec![0.0f32; m * n];
        let mut y_s = vec![0.0f32; m * n];
        d_y_tc.download_async(&mut y_tc, stream)?;
        d_y_s.download_async(&mut y_s, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("tc_bf16_split2_{tag}_vs_m1"), &y_tc, &y_s, 1e-5)?;
        let cpu_ref = cpu_f64_matmul_bf16(&w.raw, &x, m, n, k);
        check_rel_l2(&format!("tc_bf16_split2_{tag}_vs_f64"), &y_tc, &cpu_ref, 1e-5)?;

        let x_hi = d_x_f16.as_device_ptr();
        let x_lo = x_hi + (x_lo_off * 2) as u64;
        ptx.f32_to_f16_split2(d_x.as_device_ptr(), x_hi, x_lo, x_elems as u64, stream)?;
        ptx.gemm_bf16_tc_split2_from_f16_x(
            &cublas,
            d_w.as_device_ptr(),
            x_hi,
            x_lo,
            d_w_stage.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            m,
            n,
            k,
            w_stage_elems.min(300 * k),
            stream,
        )?;
        d_y_tc.download_async(&mut y_tc, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("tc_bf16_split2_shared_{tag}_vs_m1"), &y_tc, &y_s, 1e-5)?;
    }

    {
        let n = 512usize;
        let w_stage_elems = 200 * k + x_lo_off;
        let w = rng.bf16_matrix(n, k, 0.05);
        let d_w = ctx.alloc_bytes(w.raw.len())?;
        let d_w_stage = ctx.alloc_bytes(w_stage_elems * 2)?;
        let d_y_tc = ctx.alloc_bytes(m * n * 4)?;
        let d_y_s = ctx.alloc_bytes(m * n * 4)?;
        d_w.upload_async(&w.raw, stream)?;
        ptx.gemm_bf16_relu2_tc(
            &cublas,
            d_w.as_device_ptr(),
            d_x.as_device_ptr(),
            d_x_f16.as_device_ptr(),
            d_w_stage.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            m,
            n,
            k,
            NEMOCHONK_RELU2_TANH_CLAMP,
            w_stage_elems,
            stream,
        )?;
        for t in 0..m {
            ptx.gemv_bf16_relu2(
                d_w.as_device_ptr(),
                d_x.as_device_ptr() + (t * k * 4) as u64,
                d_y_s.as_device_ptr() + (t * n * 4) as u64,
                1,
                n,
                k,
                NEMOCHONK_RELU2_TANH_CLAMP,
                stream,
            )?;
        }
        let mut y_tc = vec![0.0f32; m * n];
        let mut y_s = vec![0.0f32; m * n];
        d_y_tc.download_async(&mut y_tc, stream)?;
        d_y_s.download_async(&mut y_s, stream)?;
        stream.synchronize()?;
        check_rel_l2("tc_bf16_relu2_split2_tiled_vs_m1", &y_tc, &y_s, 1e-5)?;
    }

    {
        let n = 256usize;
        let w_stage_elems = 128 * k + x_lo_off;
        let w = rng.bf16_matrix(n, k, 0.05);
        let mut x_big = vec![0.0f32; m * k];
        for v in &mut x_big {
            let pick = rng.next_u64() % 100;
            if pick < 14 {
                *v = rng.next_f32(1.0).abs() * 256.0;
            } else if pick == 99 {
                *v = rng.next_f32(100_000.0);
            }
        }
        let d_xb = ctx.alloc_bytes(x_big.len() * 4)?;
        let d_w = ctx.alloc_bytes(w.raw.len())?;
        let d_w_stage = ctx.alloc_bytes(w_stage_elems * 2)?;
        let d_y_tc = ctx.alloc_bytes(m * n * 4)?;
        let d_y_s = ctx.alloc_bytes(m * n * 4)?;
        d_xb.upload_async(&x_big, stream)?;
        d_w.upload_async(&w.raw, stream)?;
        ptx.gemm_bf16_tc(
            &cublas,
            d_w.as_device_ptr(),
            d_xb.as_device_ptr(),
            d_x_f16.as_device_ptr(),
            d_w_stage.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )?;
        for t in 0..m {
            ptx.gemv_bf16(
                d_w.as_device_ptr(),
                d_xb.as_device_ptr() + (t * k * 4) as u64,
                d_y_s.as_device_ptr() + (t * n * 4) as u64,
                1,
                n,
                k,
                stream,
            )?;
        }
        let mut y_tc = vec![0.0f32; m * n];
        let mut y_s = vec![0.0f32; m * n];
        d_y_tc.download_async(&mut y_tc, stream)?;
        d_y_s.download_async(&mut y_s, stream)?;
        stream.synchronize()?;
        check_rel_l2("tc_bf16_split2_large_range_vs_m1", &y_tc, &y_s, 1e-5)?;
    }

    {
        let n = 320usize;
        let kq = 512usize;
        let xq = rng.vec_f32(m * kq, 0.4);
        let row_bytes = (kq / QK8_0) * BLOCK_Q8_0_BYTES;
        let mut w_q8 = vec![0u8; n * row_bytes];
        let mut w_deq = vec![0.0f32; n * kq];
        for r in 0..n {
            let row = rng.vec_f32(kq, 0.08);
            quantize_row_q8_0(&row, &mut w_q8[r * row_bytes..(r + 1) * row_bytes])?;
            dequantize_row_q8_0(
                &w_q8[r * row_bytes..(r + 1) * row_bytes],
                &mut w_deq[r * kq..(r + 1) * kq],
            )?;
        }
        let mut cpu_ref = vec![0.0f32; m * n];
        for t in 0..m {
            for r in 0..n {
                let mut acc = 0.0f64;
                for c in 0..kq {
                    acc += (w_deq[r * kq + c] as f64) * (xq[t * kq + c] as f64);
                }
                cpu_ref[t * n + r] = acc as f32;
            }
        }
        let xq_elems = m * kq;
        let xq_lo_off = (xq_elems + 7) & !7usize;
        let w_stage_elems = 128 * kq + xq_lo_off;
        let d_wq = ctx.alloc_bytes(w_q8.len())?;
        let d_xq = ctx.alloc_bytes(xq.len() * 4)?;
        let d_xq_f16 = ctx.alloc_bytes((xq_lo_off + xq_elems) * 2)?;
        let d_w_stage = ctx.alloc_bytes(w_stage_elems * 2)?;
        let d_y_tc = ctx.alloc_bytes(m * n * 4)?;
        d_wq.upload_async(&w_q8, stream)?;
        d_xq.upload_async(&xq, stream)?;

        ptx.gemm_q8_0_tc(
            &cublas,
            d_wq.as_device_ptr(),
            d_xq.as_device_ptr(),
            d_xq_f16.as_device_ptr(),
            d_w_stage.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            m,
            n,
            kq,
            w_stage_elems,
            stream,
        )?;
        let mut y_tc = vec![0.0f32; m * n];
        d_y_tc.download_async(&mut y_tc, stream)?;
        stream.synchronize()?;
        check_rel_l2("tc_q8_0_split2_tiled_vs_f64", &y_tc, &cpu_ref, 1e-3)?;

        let x_hi = d_xq_f16.as_device_ptr();
        let x_lo = x_hi + (xq_lo_off * 2) as u64;
        ptx.f32_to_f16_split2(d_xq.as_device_ptr(), x_hi, x_lo, xq_elems as u64, stream)?;
        ptx.gemm_q8_0_tc_split2_from_f16_x(
            &cublas,
            d_wq.as_device_ptr(),
            x_hi,
            x_lo,
            d_w_stage.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            m,
            n,
            kq,
            128 * kq,
            stream,
        )?;
        d_y_tc.download_async(&mut y_tc, stream)?;
        stream.synchronize()?;
        check_rel_l2("tc_q8_0_split2_shared_vs_f64", &y_tc, &cpu_ref, 1e-3)?;

        ptx.gemm_q8_0_tc_1pass(
            &cublas,
            d_wq.as_device_ptr(),
            d_xq.as_device_ptr(),
            d_xq_f16.as_device_ptr(),
            d_w_stage.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            m,
            n,
            kq,
            w_stage_elems,
            stream,
        )?;
        d_y_tc.download_async(&mut y_tc, stream)?;
        stream.synchronize()?;
        check_rel_l2("tc_q8_0_1pass_vs_f64", &y_tc, &cpu_ref, 2e-3)?;

        ptx.f32_to_f16(d_xq.as_device_ptr(), d_xq_f16.as_device_ptr(), xq_elems as u64, stream)?;
        ptx.gemm_q8_0_tc_1pass_from_f16_x(
            &cublas,
            d_wq.as_device_ptr(),
            d_xq_f16.as_device_ptr(),
            d_w_stage.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            m,
            n,
            kq,
            128 * kq,
            stream,
        )?;
        d_y_tc.download_async(&mut y_tc, stream)?;
        stream.synchronize()?;
        check_rel_l2("tc_q8_0_1pass_shared_vs_f64", &y_tc, &cpu_ref, 2e-3)?;

        let d_xq8_1 = ctx.alloc_bytes(4 * (kq / 32) * NC_BLOCK_Q8_1_BYTES)?;
        ptx.quantize_q8_1(d_xq.as_device_ptr(), d_xq8_1.as_device_ptr(), 4, kq, stream)?;
        ptx.gemv_q8_0_from_q8_1(
            d_wq.as_device_ptr(),
            d_xq8_1.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            4,
            n,
            kq,
            stream,
        )?;
        let mut y_gemv = vec![0.0f32; 4 * n];
        d_y_tc.download_at_async(0, &mut y_gemv, stream)?;
        stream.synchronize()?;
        check_rel_l2("gemv_q8_0_coalesced_m4_vs_f64", &y_gemv, &cpu_ref[..4 * n], 1.5e-2)?;

        let n_small = 128usize;
        ptx.gemv_q8_0_from_q8_1(
            d_wq.as_device_ptr(),
            d_xq8_1.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            4,
            n_small,
            kq,
            stream,
        )?;
        let mut y_small = vec![0.0f32; 4 * n_small];
        d_y_tc.download_at_async(0, &mut y_small, stream)?;
        stream.synchronize()?;
        let mut ref_small = Vec::with_capacity(4 * n_small);
        for t in 0..4 {
            ref_small.extend_from_slice(&cpu_ref[t * n..t * n + n_small]);
        }
        check_rel_l2("gemv_q8_0_small_n_m4_vs_f64", &y_small, &ref_small, 1.5e-2)?;
    }

    {
        let n = 300usize;
        let kf = 512usize;
        let wf = rng.f32_matrix(n, kf, 0.06);
        let xf = rng.vec_f32(m * kf, 0.4);
        let d_wf = ctx.alloc_bytes(wf.raw.len())?;
        let d_xf = ctx.alloc_bytes(xf.len() * 4)?;
        let d_y_tc = ctx.alloc_bytes(m * n * 4)?;
        let d_y_s = ctx.alloc_bytes(m * n * 4)?;
        d_wf.upload_async(&wf.raw, stream)?;
        d_xf.upload_async(&xf, stream)?;
        ptx.gemm_f32_tc(
            &cublas,
            d_wf.as_device_ptr(),
            d_xf.as_device_ptr(),
            d_x_f16.as_device_ptr(),
            d_x_f16.as_device_ptr(),
            d_y_tc.as_device_ptr(),
            m,
            n,
            kf,
            128 * kf,
            stream,
        )?;
        for t in 0..m {
            ptx.gemv_f32(
                d_wf.as_device_ptr(),
                d_xf.as_device_ptr() + (t * kf * 4) as u64,
                d_y_s.as_device_ptr() + (t * n * 4) as u64,
                1,
                n,
                kf,
                stream,
            )?;
        }
        let mut y_tc = vec![0.0f32; m * n];
        let mut y_s = vec![0.0f32; m * n];
        d_y_tc.download_async(&mut y_tc, stream)?;
        d_y_s.download_async(&mut y_s, stream)?;
        stream.synchronize()?;
        check_rel_l2("tc_f32_exact_fallback_vs_m1", &y_tc, &y_s, 1e-5)?;
    }

    Ok(())
}

fn test_lora_r8_kernels(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0x705a_8811_2233_4455);
    let cases: &[(usize, usize, usize, usize)] = &[
        (4, 128, 256, 1),
        (4, 384, 3072, 3),
        (4, 256, 6400, 8),
        (16, 160, 512, 3),
    ];
    for &(m, in_dim, out_dim, rank) in cases {
        let a = rng.vec_f32(rank * in_dim, 0.25);
        let b_t = rng.vec_f32(rank * out_dim, 0.25);
        let x = rng.vec_f32(m * in_dim, 0.6);
        let y_init = rng.vec_f32(m * out_dim, 0.4);
        let mut scales = vec![0.0f32; m];
        for t in 0..m {
            scales[t] = match t % 4 {
                0 => 0.0,
                1 => 1.0,
                2 => 0.5,
                _ => 0.0,
            };
        }

        let mut y_ref = y_init.clone();
        for t in 0..m {
            let sc = scales[t];
            if sc == 0.0 {
                continue;
            }
            let mut h = [0.0f64; 8];
            for r in 0..rank {
                let mut acc = 0.0f64;
                for k in 0..in_dim {
                    acc += (a[r * in_dim + k] as f64) * (x[t * in_dim + k] as f64);
                }
                h[r] = acc * (sc as f64);
            }
            for o in 0..out_dim {
                let mut delta = 0.0f64;
                for r in 0..rank {
                    delta += h[r] * (b_t[r * out_dim + o] as f64);
                }
                y_ref[t * out_dim + o] = ((y_ref[t * out_dim + o] as f64) + delta) as f32;
            }
        }

        let d_a = ctx.alloc_bytes(a.len() * 4)?;
        let d_bt = ctx.alloc_bytes(b_t.len() * 4)?;
        let d_x = ctx.alloc_bytes(x.len() * 4)?;
        let d_x_f16 = ctx.alloc_bytes(x.len() * 2)?;
        let d_x_q8 = ctx.alloc_bytes(m * (in_dim / 32) * NC_BLOCK_Q8_1_BYTES)?;
        let d_y = ctx.alloc_bytes(y_init.len() * 4)?;
        let d_sc = ctx.alloc_bytes(m * 4)?;
        d_a.upload_async(&a, stream)?;
        d_bt.upload_async(&b_t, stream)?;
        d_x.upload_async(&x, stream)?;
        d_sc.upload_async(&scales, stream)?;

        d_y.upload_async(&y_init, stream)?;
        ptx.lora_add_r8_f32(
            d_a.as_device_ptr(),
            d_bt.as_device_ptr(),
            d_x.as_device_ptr(),
            d_y.as_device_ptr(),
            d_sc.as_device_ptr(),
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )?;
        let mut y_f32 = vec![0.0f32; m * out_dim];
        d_y.download_async(&mut y_f32, stream)?;
        stream.synchronize()?;
        for t in 0..m {
            let row_out = &y_f32[t * out_dim..(t + 1) * out_dim];
            let row_ref = &y_ref[t * out_dim..(t + 1) * out_dim];
            if scales[t] == 0.0 {
                let row_orig = &y_init[t * out_dim..(t + 1) * out_dim];
                if row_out.iter().zip(row_orig.iter()).any(|(u, v)| u.to_bits() != v.to_bits()) {
                    return Err(format!(
                        "lora_add_r8_f32 row {t} (scale=0.0) was modified (m={m} r={rank} out={out_dim})"
                    ));
                }
            } else {
                check_rel_l2("lora_add_r8_f32_active", row_out, row_ref, 1e-5)?;
            }
        }

        ptx.f32_to_f16(d_x.as_device_ptr(), d_x_f16.as_device_ptr(), x.len() as u64, stream)?;
        d_y.upload_async(&y_init, stream)?;
        ptx.lora_add_r8_f16(
            d_a.as_device_ptr(),
            d_bt.as_device_ptr(),
            d_x_f16.as_device_ptr(),
            d_y.as_device_ptr(),
            d_sc.as_device_ptr(),
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )?;
        let mut y_f16 = vec![0.0f32; m * out_dim];
        d_y.download_async(&mut y_f16, stream)?;
        stream.synchronize()?;
        for t in 0..m {
            let row_out = &y_f16[t * out_dim..(t + 1) * out_dim];
            let row_ref = &y_ref[t * out_dim..(t + 1) * out_dim];
            if scales[t] == 0.0 {
                let row_orig = &y_init[t * out_dim..(t + 1) * out_dim];
                if row_out.iter().zip(row_orig.iter()).any(|(u, v)| u.to_bits() != v.to_bits()) {
                    return Err(format!(
                        "lora_add_r8_f16 row {t} (scale=0.0) was modified (m={m} r={rank} out={out_dim})"
                    ));
                }
            } else {
                check_rel_l2("lora_add_r8_f16_active", row_out, row_ref, 3e-3)?;
            }
        }

        ptx.quantize_q8_1(d_x.as_device_ptr(), d_x_q8.as_device_ptr(), m, in_dim, stream)?;
        d_y.upload_async(&y_init, stream)?;
        ptx.lora_add_r8_q8_1(
            d_a.as_device_ptr(),
            d_bt.as_device_ptr(),
            d_x_q8.as_device_ptr(),
            d_y.as_device_ptr(),
            d_sc.as_device_ptr(),
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )?;
        let mut y_q8 = vec![0.0f32; m * out_dim];
        d_y.download_async(&mut y_q8, stream)?;
        stream.synchronize()?;
        for t in 0..m {
            let row_out = &y_q8[t * out_dim..(t + 1) * out_dim];
            let row_ref = &y_ref[t * out_dim..(t + 1) * out_dim];
            if scales[t] == 0.0 {
                let row_orig = &y_init[t * out_dim..(t + 1) * out_dim];
                if row_out.iter().zip(row_orig.iter()).any(|(u, v)| u.to_bits() != v.to_bits()) {
                    return Err(format!(
                        "lora_add_r8_q8_1 row {t} (scale=0.0) was modified (m={m} r={rank} out={out_dim})"
                    ));
                }
            } else {
                check_rel_l2("lora_add_r8_q8_1_active", row_out, row_ref, 1.5e-2)?;
            }
        }
    }
    Ok(())
}

fn test_synthetic_e2e_lora_gpu_vs_cpu() -> Result<(), String> {
    let mut cpu_model = build_synthetic_e2e_model()?;
    let rt_cfg = NemoChonkRuntimeConfig {
        deterministic: true,
        vcache_max_swaps: 0,
        cpu_threads: 2,
        max_context: 64,
        max_slots: 2,
        mtp_draft_depth: 0,
        kv_quant: NemoChonkKvQuant::F16,
        use_cuda_graphs: true,
        ..NemoChonkRuntimeConfig::default()
    };

    let prompt = [1i32, 9, 27, 4];
    let mut base_gpu = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, rt_cfg.clone())?;
    let mut base_gpu_logits = Vec::new();
    for &tok in &prompt {
        base_gpu_logits = base_gpu.forward_token_with_trace(0, tok as u32, false)?.logits;
    }
    drop(base_gpu);

    let mut rng = Lcg(0x105a_e2e0_9988_7766);
    let mut pair_cnt = 0usize;
    let rank = 3usize;
    for (il, layer) in cpu_model.layers.iter().enumerate() {
        let (attn_in, attn_out) = match &layer.mixer {
            CpuMixerWeights::Gdp(w) => (w.attn_output.cols, w.attn_output.rows),
            CpuMixerWeights::MqaDsa(w) => (w.attn_output.cols, w.attn_output.rows),
        };
        cpu_model.lora_layers[il].attn_output = Some(CpuLoraPair::new(
            rank,
            attn_in,
            attn_out,
            rng.vec_f32(rank * attn_in, 0.15),
            rng.vec_f32(rank * attn_out, 0.15),
        )?);
        pair_cnt += 1;
        if let CpuFfnWeights::LatentMoE(moe) = &layer.ffn {
            let sh_in = moe.ffn_down_shexp.cols;
            let sh_out = moe.ffn_down_shexp.rows;
            let lat_in = moe.ffn_latent_up.cols;
            let lat_out = moe.ffn_latent_up.rows;
            cpu_model.lora_layers[il].ffn_down_shexp = Some(CpuLoraPair::new(
                rank,
                sh_in,
                sh_out,
                rng.vec_f32(rank * sh_in, 0.15),
                rng.vec_f32(rank * sh_out, 0.15),
            )?);
            cpu_model.lora_layers[il].ffn_latent_up = Some(CpuLoraPair::new(
                rank,
                lat_in,
                lat_out,
                rng.vec_f32(rank * lat_in, 0.15),
                rng.vec_f32(rank * lat_out, 0.15),
            )?);
            pair_cnt += 2;
        }
    }
    cpu_model.lora_hash = 0x55aa_1234_9876_fedcu64;
    cpu_model.lora_pair_count = pair_cnt;

    let mut lora_gpu = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, rt_cfg)?;

    let mut gpu_s0_logits = Vec::new();
    for &tok in &prompt {
        gpu_s0_logits = lora_gpu
            .forward_token_with_trace_and_lora(0, tok as u32, 0.0, false)?
            .logits;
    }
    if gpu_s0_logits
        .iter()
        .zip(base_gpu_logits.iter())
        .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err("e2e_lora_scale_0_not_bit_exact vs no-LoRA baseline".to_string());
    }

    let mut cpu_base_st = NemoChonkState::new(&cpu_model.cfg, 64)?;
    let mut cpu_base_logits = Vec::new();
    for &tok in &prompt {
        cpu_base_logits = forward_token_cpu_with_lora(
            &cpu_model,
            &mut cpu_base_st,
            tok as u32,
            CpuMoePrecision::FastQ8_1,
            None,
            0.0,
        )?
        .logits;
    }

    for &scale in &[1.0f32, 0.5f32] {
        let mut cpu_st = NemoChonkState::new(&cpu_model.cfg, 64)?;
        let mut cpu_h_final = Vec::new();
        let mut cpu_logits = Vec::new();
        for &tok in &prompt {
            let out = forward_token_cpu_with_lora(
                &cpu_model,
                &mut cpu_st,
                tok as u32,
                CpuMoePrecision::FastQ8_1,
                None,
                scale,
            )?;
            cpu_h_final = out.h_final;
            cpu_logits = out.logits;
        }

        lora_gpu.reset_slot(0)?;
        let mut gpu_h_final = Vec::new();
        let mut gpu_logits = Vec::new();
        for &tok in &prompt {
            let out = lora_gpu.forward_token_with_trace_and_lora(0, tok as u32, scale, false)?;
            gpu_h_final = out.h_final;
            gpu_logits = out.logits;
        }
        check_rel_l2("e2e_lora_h_final_gpu_vs_cpu", &gpu_h_final, &cpu_h_final, 2.5e-2)?;
        check_rel_l2("e2e_lora_gpu_vs_cpu", &gpu_logits, &cpu_logits, 2.5e-2)?;
        let gpu_delta: Vec<f32> = gpu_logits
            .iter()
            .zip(base_gpu_logits.iter())
            .map(|(a, b)| a - b)
            .collect();
        let cpu_delta: Vec<f32> = cpu_logits
            .iter()
            .zip(cpu_base_logits.iter())
            .map(|(a, b)| a - b)
            .collect();
        let diff_vs_base: f32 = gpu_delta.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        if diff_vs_base < 1e-4 {
            return Err(format!(
                "e2e_lora scale={scale} had negligible effect vs base (max_diff={diff_vs_base})"
            ));
        }
        check_rel_l2("e2e_lora_delta_gpu_vs_cpu", &gpu_delta, &cpu_delta, 5e-2)?;

        lora_gpu.reset_slot(0)?;
        let mut gpu_logits_rep = Vec::new();
        for &tok in &prompt {
            gpu_logits_rep = lora_gpu
                .forward_token_with_trace_and_lora(0, tok as u32, scale, false)?
                .logits;
        }
        if gpu_logits
            .iter()
            .zip(gpu_logits_rep.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!("e2e_lora CUDA graph replay mismatch at scale={scale}"));
        }

        lora_gpu.reset_slot(0)?;
        lora_gpu.set_slot_lora_scale(0, scale)?;
        let batch_run = lora_gpu.generate_greedy_mtp(0, &prompt, 1, false, 0)?;
        check_rel_l2(
            "e2e_lora_batched_prefill_vs_single",
            &batch_run.step0_logits,
            &gpu_logits,
            1e-3,
        )?;
        lora_gpu.set_slot_lora_scale(0, 0.0)?;
    }

    let vocab = cpu_model.cfg.vocab_size;
    let dec_tok = 17i32;
    lora_gpu.reset_slot(0)?;
    for &t in &prompt {
        let _ = lora_gpu.forward_token_with_trace_and_lora(0, t as u32, 0.0, false)?;
    }
    let ref_off = lora_gpu
        .forward_token_with_trace_and_lora(0, dec_tok as u32, 0.0, false)?
        .logits;
    lora_gpu.reset_slot(0)?;
    for &t in &prompt {
        let _ = lora_gpu.forward_token_with_trace_and_lora(0, t as u32, 1.0, false)?;
    }
    let ref_lora = lora_gpu
        .forward_token_with_trace_and_lora(0, dec_tok as u32, 1.0, false)?
        .logits;

    let mut seq0 = lora_gpu.allocate_seq_with_adapter(&[], 0)?;
    let mut seq1 = lora_gpu.allocate_seq_with_adapter(&[], 42)?;
    let pos_p: Vec<i32> = (0..prompt.len()).map(|i| i as i32).collect();
    let _ = lora_gpu.reserve_positions(&mut seq0, prompt.len())?;
    let _ = lora_gpu.reserve_positions(&mut seq1, prompt.len())?;
    lora_gpu.set_batch_lora_scales(&vec![0.0f32; prompt.len()]);
    let _ = lora_gpu.step_batch(&prompt, &pos_p, &vec![&seq0; prompt.len()], &[], &[prompt.len() - 1])?;
    lora_gpu.set_batch_lora_scales(&vec![1.0f32; prompt.len()]);
    let _ = lora_gpu.step_batch(&prompt, &pos_p, &vec![&seq1; prompt.len()], &[], &[prompt.len() - 1])?;
    let _ = lora_gpu.reserve_positions(&mut seq0, 1)?;
    let _ = lora_gpu.reserve_positions(&mut seq1, 1)?;
    lora_gpu.set_batch_lora_scales(&[0.0, 1.0]);
    let mixed = lora_gpu.step_batch(
        &[dec_tok, dec_tok],
        &[prompt.len() as i32, prompt.len() as i32],
        &[&seq0, &seq1],
        &[],
        &[0, 1],
    )?;
    check_rel_l2("e2e_lora_mixed_batch_slot0_off", &mixed[0..vocab], &ref_off, 1e-3)?;
    check_rel_l2("e2e_lora_mixed_batch_slot1_on", &mixed[vocab..2 * vocab], &ref_lora, 1e-3)?;
    lora_gpu.free_seq(seq0);
    lora_gpu.free_seq(seq1);
    Ok(())
}

fn argmax_idx(v: &[f32]) -> Result<usize, String> {
    if v.is_empty() {
        return Err("argmax_idx on empty slice".to_string());
    }
    let mut best_i = 0usize;
    let mut best_v = v[0];
    for (i, &val) in v.iter().enumerate().skip(1) {
        if val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    Ok(best_i)
}

fn test_layer_major_span_vs_chunk() -> Result<(), String> {
    let cpu_model = build_synthetic_e2e_model()?;
    let prompt: Vec<i32> = (0..64usize)
        .map(|i| ((i * 29 + 11) % (cpu_model.cfg.vocab_size - 2) + 1) as i32)
        .collect();
    let dec_tok = 23u32;

    let mut cpu_st = NemoChonkState::new(&cpu_model.cfg, 128)?;
    let mut cpu_exact_logits = Vec::new();
    for (idx, &tok) in prompt.iter().enumerate() {
        let out = forward_token_cpu_with_opts(
            &cpu_model,
            &mut cpu_st,
            tok as u32,
            CpuMoePrecision::ExactF32,
            None,
        )?;
        if idx + 1 == prompt.len() {
            cpu_exact_logits = out.logits;
        }
    }
    let cpu_exact_dec_logits = forward_token_cpu_with_opts(
        &cpu_model,
        &mut cpu_st,
        dec_tok,
        CpuMoePrecision::ExactF32,
        None,
    )?
    .logits;
    let top_exact = argmax_idx(&cpu_exact_logits)?;

    let span_cfg = SpanPrefillConfig {
        span_tokens: 64,
        min_tokens: 16,
        gpu_tc_min_toks: 2,
        pcie_tc_min_toks: 4,
        borrow_slots: 2,
    };

    let det_cfg = NemoChonkRuntimeConfig {
        deterministic: true,
        vcache_max_swaps: 0,
        cpu_threads: 2,
        max_context: 128,
        max_slots: 2,
        mtp_draft_depth: 0,
        kv_quant: NemoChonkKvQuant::F16,
        use_cuda_graphs: false,
        ..NemoChonkRuntimeConfig::default()
    };
    let mut det_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, det_cfg)?;
    if !det_rt.has_cublas() {
        println!("[self-test] layer_major_span_vs_chunk SKIPPED (cuBLAS unavailable)");
        return Ok(());
    }
    let _ = det_rt.set_layer_major_prefill_enabled(true);
    det_rt.set_span_prefill_config(span_cfg)?;
    let span_exact_logits = det_rt.prefill_single_seq_tokens(0, &prompt)?;
    if det_rt.span_borrow_active_count() != 0 {
        return Err(format!(
            "layer_major_span_exact leaked {} borrowed VRAM slots",
            det_rt.span_borrow_active_count()
        ));
    }
    let (det_b, det_r) = det_rt.span_borrow_totals();
    if det_b == 0 || det_b != det_r {
        return Err(format!(
            "layer_major_span_exact borrow/restore mismatch: borrows={det_b} restores={det_r}"
        ));
    }
    check_rel_l2(
        "layer_major_span_vs_exact_f32",
        &span_exact_logits,
        &cpu_exact_logits,
        3e-3,
    )?;
    let top_span_exact = argmax_idx(&span_exact_logits)?;
    if top_span_exact != top_exact {
        return Err(format!(
            "layer_major_span_vs_exact_f32 top-1 mismatch: span={top_span_exact} != exact={top_exact}"
        ));
    }
    let span_exact_dec = det_rt.forward_token_with_trace(0, dec_tok, false)?.logits;
    check_rel_l2(
        "layer_major_span_post_decode_vs_exact_f32",
        &span_exact_dec,
        &cpu_exact_dec_logits,
        2.5e-2,
    )?;
    drop(det_rt);

    let rt_cfg = NemoChonkRuntimeConfig {
        deterministic: false,
        vcache_max_swaps: 0,
        cpu_threads: 2,
        max_context: 128,
        max_slots: 2,
        mtp_draft_depth: 0,
        kv_quant: NemoChonkKvQuant::F16,
        use_cuda_graphs: false,
        ..NemoChonkRuntimeConfig::default()
    };
    let mut rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, rt_cfg)?;
    let _ = rt.set_vcache_swaps_frozen(true);

    let _ = rt.set_layer_major_prefill_enabled(false);
    let chunk_logits = rt.prefill_single_seq_tokens(0, &prompt)?;
    let chunk_dec_logits = rt.forward_token_with_trace(0, dec_tok, false)?.logits;

    let _ = rt.set_layer_major_prefill_enabled(true);
    rt.set_span_prefill_config(span_cfg)?;
    let span_logits = rt.prefill_single_seq_tokens(0, &prompt)?;
    if rt.span_borrow_active_count() != 0 {
        return Err(format!(
            "layer_major_span_vs_chunk leaked {} borrowed VRAM slots",
            rt.span_borrow_active_count()
        ));
    }
    let (tot_b, tot_r) = rt.span_borrow_totals();
    if tot_b == 0 || tot_b != tot_r {
        return Err(format!(
            "layer_major_span_vs_chunk borrow/restore mismatch: borrows={tot_b} restores={tot_r}"
        ));
    }
    check_rel_l2(
        "layer_major_span_fast_vs_exact_f32",
        &span_logits,
        &cpu_exact_logits,
        1.2e-2,
    )?;
    check_rel_l2(
        "layer_major_span_vs_chunk_q8",
        &span_logits,
        &chunk_logits,
        1.5e-2,
    )?;
    let top_chunk = argmax_idx(&chunk_logits)?;
    let top_span = argmax_idx(&span_logits)?;
    if top_span != top_chunk {
        return Err(format!(
            "layer_major_span_vs_chunk top-1 mismatch: span={top_span} != chunk={top_chunk}"
        ));
    }

    let span_dec_logits = rt.forward_token_with_trace(0, dec_tok, false)?.logits;
    check_rel_l2(
        "layer_major_span_post_decode_vs_chunk_q8",
        &span_dec_logits,
        &chunk_dec_logits,
        1.5e-2,
    )?;
    let top_dec_chunk = argmax_idx(&chunk_dec_logits)?;
    let top_dec_span = argmax_idx(&span_dec_logits)?;
    if top_dec_span != top_dec_chunk {
        return Err(format!(
            "layer_major_span_post_decode top-1 mismatch: span={top_dec_span} != chunk={top_dec_chunk}"
        ));
    }
    Ok(())
}

fn test_whole_graph_vs_eager() -> Result<(), String> {
    let cpu_model = build_synthetic_e2e_model()?;
    let eager_cfg = NemoChonkRuntimeConfig {
        deterministic: false,
        vcache_max_swaps: 0,
        cpu_threads: 2,
        max_context: 64,
        max_slots: 2,
        mtp_draft_depth: 3,
        kv_quant: NemoChonkKvQuant::F16,
        use_cuda_graphs: false,
        ..NemoChonkRuntimeConfig::default()
    };
    let graph_cfg = NemoChonkRuntimeConfig {
        use_cuda_graphs: true,
        ..eager_cfg.clone()
    };

    let mut graph_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, graph_cfg)?;
    let _ = graph_rt.set_vcache_swaps_frozen(true);
    let _ = graph_rt.try_enable_whole_graph()?;
    if !graph_rt.whole_graph_enabled() {
        println!(
            "[self-test] whole_graph_vs_eager SKIPPED (probe_stream_mem_ops_graph_safe=false)"
        );
        return Ok(());
    }
    let mut eager_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, eager_cfg)?;
    let _ = eager_rt.set_vcache_swaps_frozen(true);

    let seq_toks = [1u32, 7, 42, 13, 99, 5, 17, 31];
    for (step, &tok) in seq_toks.iter().enumerate() {
        let e = eager_rt.forward_token_with_trace(0, tok, false)?;
        let g = graph_rt.forward_token_with_trace(0, tok, false)?;
        let max_h_diff = e
            .h_final
            .iter()
            .zip(g.h_final.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_l_diff = e
            .logits
            .iter()
            .zip(g.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_h_diff > 0.0 || max_l_diff > 0.0 {
            return Err(format!(
                "whole_graph_vs_eager M=1 step={step} not bit-exact: max_h_diff={max_h_diff:.6e} max_l_diff={max_l_diff:.6e}"
            ));
        }
    }
    if graph_rt.whole_graph_count() == 0 {
        return Err("whole_graph_vs_eager M=1 captured 0 whole-step graphs".to_string());
    }

    let prompt = [1i32, 7, 42, 13, 99, 5];
    let e_mtp = eager_rt.generate_greedy_mtp(0, &prompt, 6, true, 3)?;
    let g_mtp = graph_rt.generate_greedy_mtp(0, &prompt, 6, true, 3)?;
    let mtp_diff = e_mtp
        .step0_logits
        .iter()
        .zip(g_mtp.step0_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if mtp_diff > 0.0 || e_mtp.output_ids != g_mtp.output_ids {
        return Err(format!(
            "whole_graph_vs_eager SpecVerify mismatch: diff={mtp_diff:.6e} eager={:?} graph={:?}",
            e_mtp.output_ids, g_mtp.output_ids
        ));
    }

    let dec_a = 19i32;
    let dec_b = 37i32;
    let mut ea = eager_rt.allocate_seq(&[])?;
    let mut eb = eager_rt.allocate_seq(&[])?;
    let mut ga = graph_rt.allocate_seq(&[])?;
    let mut gb = graph_rt.allocate_seq(&[])?;
    let pos_p: Vec<i32> = (0..prompt.len()).map(|i| i as i32).collect();
    let _ = eager_rt.reserve_positions(&mut ea, prompt.len())?;
    let _ = eager_rt.reserve_positions(&mut eb, prompt.len())?;
    let _ = graph_rt.reserve_positions(&mut ga, prompt.len())?;
    let _ = graph_rt.reserve_positions(&mut gb, prompt.len())?;
    let _ = eager_rt.step_batch(&prompt, &pos_p, &vec![&ea; prompt.len()], &[], &[prompt.len() - 1])?;
    let _ = eager_rt.step_batch(&prompt, &pos_p, &vec![&eb; prompt.len()], &[], &[prompt.len() - 1])?;
    let _ = graph_rt.step_batch(&prompt, &pos_p, &vec![&ga; prompt.len()], &[], &[prompt.len() - 1])?;
    let _ = graph_rt.step_batch(&prompt, &pos_p, &vec![&gb; prompt.len()], &[], &[prompt.len() - 1])?;
    for step in 0..2usize {
        let p = (prompt.len() + step) as i32;
        let _ = eager_rt.reserve_positions(&mut ea, 1)?;
        let _ = eager_rt.reserve_positions(&mut eb, 1)?;
        let _ = graph_rt.reserve_positions(&mut ga, 1)?;
        let _ = graph_rt.reserve_positions(&mut gb, 1)?;
        let el = eager_rt.step_batch(&[dec_a, dec_b], &[p, p], &[&ea, &eb], &[], &[0, 1])?;
        let gl = graph_rt.step_batch(&[dec_a, dec_b], &[p, p], &[&ga, &gb], &[], &[0, 1])?;
        let max_d = el
            .iter()
            .zip(gl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_d > 0.0 {
            return Err(format!(
                "whole_graph_vs_eager MultiSlotDecode c=2 step={step} not bit-exact: max_diff={max_d:.6e}"
            ));
        }
    }
    eager_rt.free_seq(ea);
    eager_rt.free_seq(eb);
    graph_rt.free_seq(ga);
    graph_rt.free_seq(gb);
    Ok(())
}

fn cpu_f64_matmul_q4_k(w_q4k: &[u8], x: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>, String> {
    let row_bytes = (k / QK_K) * NC_Q4_K_BLOCK_BYTES;
    let mut w_deq = vec![0.0f32; n * k];
    for r in 0..n {
        dequantize_row_q4_k(&w_q4k[r * row_bytes..(r + 1) * row_bytes], &mut w_deq[r * k..(r + 1) * k])?;
    }
    let mut out = vec![0.0f32; m * n];
    for t in 0..m {
        let xr = &x[t * k..(t + 1) * k];
        for r in 0..n {
            let wr = &w_deq[r * k..(r + 1) * k];
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += (wr[c] as f64) * (xr[c] as f64);
            }
            out[t * n + r] = acc as f32;
        }
    }
    Ok(out)
}

fn test_wave_a4_q4_k_and_shortlist(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    cublas: &CublasHandle,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0x4a4a_0001_beef_cafe);
    let k = 512usize;
    let row_bytes_q4k = (k / QK_K) * NC_Q4_K_BLOCK_BYTES;
    let row_bytes_q8 = (k / QK8_0) * BLOCK_Q8_0_BYTES;

    for &(n, m) in &[(64usize, 1usize), (64, 4), (320, 1), (320, 4)] {
        let w_f32 = rng.vec_f32(n * k, 0.5);
        let mut w_q4k = vec![0u8; n * row_bytes_q4k];
        for r in 0..n {
            quantize_row_q4_k(
                &w_f32[r * k..(r + 1) * k],
                &mut w_q4k[r * row_bytes_q4k..(r + 1) * row_bytes_q4k],
            )?;
        }
        let x = rng.vec_f32(m * k, 0.6);
        let cpu_y = cpu_f64_matmul_q4_k(&w_q4k, &x, m, n, k)?;

        let d_w = ctx.alloc_bytes(w_q4k.len())?;
        let d_x = ctx.alloc_bytes(x.len() * 4)?;
        let d_xq8 = ctx.alloc_bytes(m * (k / 32) * NC_BLOCK_Q8_1_BYTES)?;
        let d_y = ctx.alloc_bytes(m * n * 4)?;
        d_w.upload_async(&w_q4k, stream)?;
        d_x.upload_async(&x, stream)?;
        ptx.quantize_q8_1(d_x.as_device_ptr(), d_xq8.as_device_ptr(), m, k, stream)?;
        ptx.gemv_q4_k(d_w.as_device_ptr(), d_xq8.as_device_ptr(), d_y.as_device_ptr(), m, n, k, stream)?;
        let mut gpu_y = vec![0.0f32; m * n];
        d_y.download_async(&mut gpu_y, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("wave_a4_gemv_q4_k[n={n},m={m}]"), &gpu_y, &cpu_y, 1.5e-2)?;

        if n > 256 {
            ptx.gemv_q4_k_relu2(
                d_w.as_device_ptr(),
                d_xq8.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n,
                k,
                NEMOCHONK_RELU2_TANH_CLAMP,
                stream,
            )?;
            let mut gpu_r2 = vec![0.0f32; m * n];
            d_y.download_async(&mut gpu_r2, stream)?;
            stream.synchronize()?;
            let cpu_r2: Vec<f32> = cpu_y
                .iter()
                .map(|&v| relu2_tanh_clamp_f32(v, NEMOCHONK_RELU2_TANH_CLAMP))
                .collect();
            check_rel_l2(&format!("wave_a4_gemv_q4_k_relu2[n={n},m={m}]"), &gpu_r2, &cpu_r2, 2.5e-2)?;
        }
    }

    let m_tc = 16usize;
    let n_tc = 320usize;
    let w_f32_tc = rng.vec_f32(n_tc * k, 0.5);
    let mut w_q4k_tc = vec![0u8; n_tc * row_bytes_q4k];
    for r in 0..n_tc {
        quantize_row_q4_k(
            &w_f32_tc[r * k..(r + 1) * k],
            &mut w_q4k_tc[r * row_bytes_q4k..(r + 1) * row_bytes_q4k],
        )?;
    }
    let x_tc = rng.vec_f32(m_tc * k, 0.6);
    let cpu_tc = cpu_f64_matmul_q4_k(&w_q4k_tc, &x_tc, m_tc, n_tc, k)?;
    let d_w_tc = ctx.alloc_bytes(w_q4k_tc.len())?;
    let d_x_tc = ctx.alloc_bytes(x_tc.len() * 4)?;
    let d_xf16 = ctx.alloc_bytes(m_tc * k * 2)?;
    let w_stage_elems = 128 * k;
    let d_wf16 = ctx.alloc_bytes(w_stage_elems * 2)?;
    let d_y_tc = ctx.alloc_bytes(m_tc * n_tc * 4)?;
    d_w_tc.upload_async(&w_q4k_tc, stream)?;
    d_x_tc.upload_async(&x_tc, stream)?;

    ptx.gemm_q4_k_tc(
        cublas,
        d_w_tc.as_device_ptr(),
        d_x_tc.as_device_ptr(),
        d_xf16.as_device_ptr(),
        d_wf16.as_device_ptr(),
        d_y_tc.as_device_ptr(),
        m_tc,
        n_tc,
        k,
        w_stage_elems,
        stream,
    )?;
    let mut gpu_tc = vec![0.0f32; m_tc * n_tc];
    d_y_tc.download_async(&mut gpu_tc, stream)?;
    stream.synchronize()?;
    check_rel_l2("wave_a4_gemm_q4_k_tc_split2", &gpu_tc, &cpu_tc, 3e-3)?;

    ptx.gemm_q4_k_relu2_tc_1pass(
        cublas,
        d_w_tc.as_device_ptr(),
        d_x_tc.as_device_ptr(),
        d_xf16.as_device_ptr(),
        d_wf16.as_device_ptr(),
        d_y_tc.as_device_ptr(),
        m_tc,
        n_tc,
        k,
        NEMOCHONK_RELU2_TANH_CLAMP,
        w_stage_elems,
        stream,
    )?;
    let mut gpu_tc_r2 = vec![0.0f32; m_tc * n_tc];
    d_y_tc.download_async(&mut gpu_tc_r2, stream)?;
    stream.synchronize()?;
    let cpu_tc_r2: Vec<f32> = cpu_tc
        .iter()
        .map(|&v| relu2_tanh_clamp_f32(v, NEMOCHONK_RELU2_TANH_CLAMP))
        .collect();
    check_rel_l2("wave_a4_gemm_q4_k_relu2_tc_1pass", &gpu_tc_r2, &cpu_tc_r2, 5e-3)?;

    let vocab_full = 64usize;
    let m_sl = 3usize;
    let sl_ids: Vec<i32> = vec![17, 3, 63, -1, 64, 0, 42, 12, 55];
    let sl_n = sl_ids.len();
    let x_sl = rng.vec_f32(m_sl * k, 0.5);
    let w_f32_sl = rng.f32_matrix(vocab_full, k, 0.4);
    let w_bf16_sl = rng.bf16_matrix(vocab_full, k, 0.4);
    let mut w_q8_sl = vec![0u8; vocab_full * row_bytes_q8];
    let mut w_q4k_sl = vec![0u8; vocab_full * row_bytes_q4k];
    for r in 0..vocab_full {
        let row_f = rng.vec_f32(k, 0.4);
        quantize_row_q8_0(&row_f, &mut w_q8_sl[r * row_bytes_q8..(r + 1) * row_bytes_q8])?;
        quantize_row_q4_k(&row_f, &mut w_q4k_sl[r * row_bytes_q4k..(r + 1) * row_bytes_q4k])?;
    }

    let d_x_sl = ctx.alloc_bytes(x_sl.len() * 4)?;
    let d_xq8_sl = ctx.alloc_bytes(m_sl * (k / 32) * NC_BLOCK_Q8_1_BYTES)?;
    let d_sl_ids = ctx.alloc_bytes(sl_n * 4)?;
    let d_y_sl = ctx.alloc_bytes(m_sl * sl_n * 4)?;
    let d_y_full = ctx.alloc_bytes(m_sl * vocab_full * 4)?;
    d_x_sl.upload_async(&x_sl, stream)?;
    d_sl_ids.upload_async(&sl_ids, stream)?;
    ptx.quantize_q8_1(d_x_sl.as_device_ptr(), d_xq8_sl.as_device_ptr(), m_sl, k, stream)?;

    let d_wq8 = ctx.alloc_bytes(w_q8_sl.len())?;
    d_wq8.upload_async(&w_q8_sl, stream)?;
    ptx.gemv_q8_0(d_wq8.as_device_ptr(), d_xq8_sl.as_device_ptr(), d_y_full.as_device_ptr(), m_sl, vocab_full, k, stream)?;
    ptx.lm_head_shortlist_q8_0(
        d_wq8.as_device_ptr(),
        d_xq8_sl.as_device_ptr(),
        d_sl_ids.as_device_ptr(),
        d_y_sl.as_device_ptr(),
        m_sl,
        sl_n,
        vocab_full,
        k,
        stream,
    )?;
    let mut y_full = vec![0.0f32; m_sl * vocab_full];
    let mut y_sl = vec![0.0f32; m_sl * sl_n];
    d_y_full.download_async(&mut y_full, stream)?;
    d_y_sl.download_async(&mut y_sl, stream)?;
    stream.synchronize()?;
    verify_shortlist_outputs("shortlist_q8_0", &sl_ids, vocab_full, m_sl, &y_full, &y_sl)?;

    let d_wq4k = ctx.alloc_bytes(w_q4k_sl.len())?;
    d_wq4k.upload_async(&w_q4k_sl, stream)?;
    ptx.gemv_q4_k(d_wq4k.as_device_ptr(), d_xq8_sl.as_device_ptr(), d_y_full.as_device_ptr(), m_sl, vocab_full, k, stream)?;
    ptx.lm_head_shortlist_q4_k(
        d_wq4k.as_device_ptr(),
        d_xq8_sl.as_device_ptr(),
        d_sl_ids.as_device_ptr(),
        d_y_sl.as_device_ptr(),
        m_sl,
        sl_n,
        vocab_full,
        k,
        stream,
    )?;
    d_y_full.download_async(&mut y_full, stream)?;
    d_y_sl.download_async(&mut y_sl, stream)?;
    stream.synchronize()?;
    verify_shortlist_outputs("shortlist_q4_k", &sl_ids, vocab_full, m_sl, &y_full, &y_sl)?;

    let d_wbf = ctx.alloc_bytes(w_bf16_sl.raw.len())?;
    d_wbf.upload_async(&w_bf16_sl.raw, stream)?;
    ptx.gemv_bf16(d_wbf.as_device_ptr(), d_x_sl.as_device_ptr(), d_y_full.as_device_ptr(), m_sl, vocab_full, k, stream)?;
    ptx.lm_head_shortlist_bf16(
        d_wbf.as_device_ptr(),
        d_x_sl.as_device_ptr(),
        d_sl_ids.as_device_ptr(),
        d_y_sl.as_device_ptr(),
        m_sl,
        sl_n,
        vocab_full,
        k,
        stream,
    )?;
    d_y_full.download_async(&mut y_full, stream)?;
    d_y_sl.download_async(&mut y_sl, stream)?;
    stream.synchronize()?;
    verify_shortlist_outputs("shortlist_bf16", &sl_ids, vocab_full, m_sl, &y_full, &y_sl)?;

    let d_wf32 = ctx.alloc_bytes(w_f32_sl.raw.len())?;
    d_wf32.upload_async(&w_f32_sl.raw, stream)?;
    ptx.gemv_f32(d_wf32.as_device_ptr(), d_x_sl.as_device_ptr(), d_y_full.as_device_ptr(), m_sl, vocab_full, k, stream)?;
    ptx.lm_head_shortlist_f32(
        d_wf32.as_device_ptr(),
        d_x_sl.as_device_ptr(),
        d_sl_ids.as_device_ptr(),
        d_y_sl.as_device_ptr(),
        m_sl,
        sl_n,
        vocab_full,
        k,
        stream,
    )?;
    d_y_full.download_async(&mut y_full, stream)?;
    d_y_sl.download_async(&mut y_sl, stream)?;
    stream.synchronize()?;
    verify_shortlist_outputs("shortlist_f32", &sl_ids, vocab_full, m_sl, &y_full, &y_sl)?;

    Ok(())
}

fn verify_shortlist_outputs(
    label: &str,
    sl_ids: &[i32],
    vocab_full: usize,
    m: usize,
    y_full: &[f32],
    y_sl: &[f32],
) -> Result<(), String> {
    let sl_n = sl_ids.len();
    for t in 0..m {
        for (j, &id) in sl_ids.iter().enumerate() {
            let got = y_sl[t * sl_n + j];
            if id < 0 || (id as usize) >= vocab_full {
                if got != f32::NEG_INFINITY {
                    return Err(format!(
                        "{label}[t={t},j={j},id={id}] expected -inf for OOB, got {got}"
                    ));
                }
            } else {
                let want = y_full[t * vocab_full + id as usize];
                if (got - want).abs() > 1e-4 {
                    return Err(format!(
                        "{label}[t={t},j={j},id={id}] mismatch: got={got} want={want}"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn test_wave_a4_router_grouped4_coexec_span(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    cublas: &CublasHandle,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0x4a4a_0002_1234_5678);

    let n_exp = 128usize;
    let top_k = 10usize;
    let prot_k = 2usize;
    let d_rtr = 256usize;
    let m_rtr = 2usize;
    let w_gate = rng.vec_f32(n_exp * d_rtr, 0.25);
    let x_rtr = rng.vec_f32(m_rtr * d_rtr, 0.5);
    let bias = rng.vec_f32(n_exp, 0.2);
    let mut res_bits = [0u32; 16];
    for e in (0..n_exp).step_by(3) {
        res_bits[e >> 5] |= 1u32 << (e & 31);
    }
    let mut logits = vec![0.0f32; m_rtr * n_exp];
    for t in 0..m_rtr {
        for e in 0..n_exp {
            let mut acc = 0.0f64;
            for c in 0..d_rtr {
                acc += (w_gate[e * d_rtr + c] as f64) * (x_rtr[t * d_rtr + c] as f64);
            }
            logits[t * n_exp + e] = acc as f32;
        }
    }
    let d_wg = ctx.alloc_bytes(w_gate.len() * 4)?;
    let d_xr = ctx.alloc_bytes(x_rtr.len() * 4)?;
    let d_lg = ctx.alloc_bytes(logits.len() * 4)?;
    let d_bs = ctx.alloc_bytes(bias.len() * 4)?;
    let d_rb = ctx.alloc_bytes(res_bits.len() * 4)?;
    let d_ids_cp = ctx.alloc_bytes(m_rtr * top_k * 4)?;
    let d_ws_cp = ctx.alloc_bytes(m_rtr * top_k * 4)?;
    let d_ids_g = ctx.alloc_bytes(m_rtr * top_k * 4)?;
    let d_ws_g = ctx.alloc_bytes(m_rtr * top_k * 4)?;
    d_wg.upload_async(&w_gate, stream)?;
    d_xr.upload_async(&x_rtr, stream)?;
    d_lg.upload_async(&logits, stream)?;
    d_bs.upload_async(&bias, stream)?;
    d_rb.upload_async(&res_bits, stream)?;

    for space in [RouterBiasSpace::Score, RouterBiasSpace::Logit] {
        ptx.moe_router_topk_cache_prior(
            d_lg.as_device_ptr(),
            d_bs.as_device_ptr(),
            d_rb.as_device_ptr(),
            d_ids_cp.as_device_ptr(),
            d_ws_cp.as_device_ptr(),
            m_rtr,
            n_exp,
            top_k,
            prot_k,
            20_000,
            space,
            true,
            3.16,
            stream,
        )?;
        ptx.moe_router_gemv_topk_cache_prior(
            d_wg.as_device_ptr(),
            d_xr.as_device_ptr(),
            d_bs.as_device_ptr(),
            d_rb.as_device_ptr(),
            d_ids_g.as_device_ptr(),
            d_ws_g.as_device_ptr(),
            m_rtr,
            d_rtr,
            n_exp,
            top_k,
            prot_k,
            20_000,
            space,
            true,
            3.16,
            stream,
        )?;
        let mut g_ids_cp = vec![0i32; m_rtr * top_k];
        let mut g_ws_cp = vec![0.0f32; m_rtr * top_k];
        let mut g_ids_g = vec![0i32; m_rtr * top_k];
        let mut g_ws_g = vec![0.0f32; m_rtr * top_k];
        d_ids_cp.download_async(&mut g_ids_cp, stream)?;
        d_ws_cp.download_async(&mut g_ws_cp, stream)?;
        d_ids_g.download_async(&mut g_ids_g, stream)?;
        d_ws_g.download_async(&mut g_ws_g, stream)?;
        stream.synchronize()?;

        for t in 0..m_rtr {
            let (ref_ids, ref_ws) = apply_cache_prior_rerank(
                &logits[t * n_exp..(t + 1) * n_exp],
                Some(&bias),
                matches!(space, RouterBiasSpace::Logit),
                &res_bits,
                top_k,
                prot_k,
                20_000,
                true,
                3.16,
            )?;
            for j in 0..top_k {
                let off = t * top_k + j;
                if g_ids_cp[off] as usize != ref_ids[j] || g_ids_g[off] as usize != ref_ids[j] {
                    return Err(format!(
                        "cache_prior({space:?}) t={t} j={j} id mismatch: topk={} gemv={} ref={}",
                        g_ids_cp[off], g_ids_g[off], ref_ids[j]
                    ));
                }
                if (g_ws_cp[off] - ref_ws[j]).abs() > 1e-4 || (g_ws_g[off] - ref_ws[j]).abs() > 1e-4 {
                    return Err(format!(
                        "cache_prior({space:?}) t={t} j={j} weight mismatch: topk={} gemv={} ref={}",
                        g_ws_cp[off], g_ws_g[off], ref_ws[j]
                    ));
                }
            }
        }
    }

    let dl = 256usize;
    let fe = 512usize;
    let n_moe_e = 12usize;
    let tk_g = 6usize;
    let up_bytes = (fe * (dl / 32) * BLOCK_MXFP4_BYTES) as u64;
    let dn_bytes = (dl * (fe / 32) * BLOCK_MXFP4_BYTES) as u64;
    let exp_stride = up_bytes + dn_bytes;
    let mut raw_exps = Vec::with_capacity(n_moe_e);
    let mut d_exp_raw = Vec::with_capacity(n_moe_e);
    let mut d_exp_soa = Vec::with_capacity(n_moe_e);
    for _ in 0..n_moe_e {
        let up = rng.mxfp4_raw(fe, dl);
        let dn = rng.mxfp4_raw(dl, fe);
        let d_raw = ctx.alloc_bytes(exp_stride as usize)?;
        let d_soa = ctx.alloc_bytes(exp_stride as usize)?;
        let mut combined = Vec::with_capacity(exp_stride as usize);
        combined.extend_from_slice(&up);
        combined.extend_from_slice(&dn);
        d_raw.upload_async(&combined, stream)?;
        ptx.repack_mxfp4_soa16(d_raw.as_device_ptr(), d_soa.as_device_ptr(), fe, dl, stream)?;
        ptx.repack_mxfp4_soa16(
            d_raw.as_device_ptr() + up_bytes,
            d_soa.as_device_ptr() + up_bytes,
            dl,
            fe,
            stream,
        )?;
        raw_exps.push((up, dn));
        d_exp_raw.push(d_raw);
        d_exp_soa.push(d_soa);
    }

    for soa16 in [true, false] {
        let mut vram_tbl = vec![0u64; n_moe_e];
        for e in 0..8 {
            vram_tbl[e] = if soa16 {
                d_exp_soa[e].as_device_ptr()
            } else {
                d_exp_raw[e].as_device_ptr()
            };
        }
        let d_tbl = ctx.alloc_bytes(n_moe_e * 8)?;
        d_tbl.upload_async(&vram_tbl, stream)?;

        for m in 1..=4usize {
            let z = rng.vec_f32(m * dl, 0.5);
            let mut moe_ids = vec![0i32; m * tk_g];
            let mut moe_wts = vec![0.0f32; m * tk_g];
            for t in 0..m {
                let row_eids = [0i32, 1, (2 + (t % 2)) as i32, (4 + t) as i32, 9, 11];
                for j in 0..tk_g {
                    moe_ids[t * tk_g + j] = row_eids[j];
                    moe_wts[t * tk_g + j] = 0.25 + 0.07 * (j as f32) + 0.03 * (t as f32);
                }
            }
            let d_z = ctx.alloc_bytes(m * dl * 4)?;
            let d_zq8 = ctx.alloc_bytes(m * (dl / 32) * NC_BLOCK_Q8_1_BYTES)?;
            let d_ids = ctx.alloc_bytes(m * tk_g * 4)?;
            let d_wts = ctx.alloc_bytes(m * tk_g * 4)?;
            let d_g4 = ctx.alloc_bytes(m * tk_g * core::mem::size_of::<NcMoeGroup4Desc>())?;
            let d_g8 = ctx.alloc_bytes(m * tk_g * core::mem::size_of::<NcMoeGroup8Desc>())?;
            let d_nd4 = ctx.alloc_bytes(4)?;
            let d_nd8 = ctx.alloc_bytes(4)?;
            let d_hm4 = ctx.alloc_bytes(m * 4)?;
            let d_hm8 = ctx.alloc_bytes(m * 4)?;
            let d_hc4 = ctx.alloc_bytes(4)?;
            let d_hc8 = ctx.alloc_bytes(4)?;
            let d_io_z4 = ctx.alloc_bytes(m * dl * 4)?;
            let d_io_z8 = ctx.alloc_bytes(m * dl * 4)?;
            let d_io_e4 = ctx.alloc_bytes(m * tk_g * 4)?;
            let d_io_e8 = ctx.alloc_bytes(m * tk_g * 4)?;
            let d_io_t4 = ctx.alloc_bytes(m * tk_g * 4)?;
            let d_io_t8 = ctx.alloc_bytes(m * tk_g * 4)?;
            let d_io_w4 = ctx.alloc_bytes(m * tk_g * 4)?;
            let d_io_w8 = ctx.alloc_bytes(m * tk_g * 4)?;
            let d_io_nm4 = ctx.alloc_bytes(4)?;
            let d_io_nm8 = ctx.alloc_bytes(4)?;
            let d_io_r4 = ctx.alloc_bytes(8)?;
            let d_io_r8 = ctx.alloc_bytes(8)?;
            let d_io_d4 = ctx.alloc_bytes(8)?;
            let d_io_d8 = ctx.alloc_bytes(8)?;
            let d_mid4 = ctx.alloc_bytes(m * tk_g * (fe / 32) * NC_BLOCK_Q8_1_BYTES)?;
            let d_mid8 = ctx.alloc_bytes(m * tk_g * (fe / 32) * NC_BLOCK_Q8_1_BYTES)?;
            let d_tmp4 = ctx.alloc_bytes(m * tk_g * dl * 4)?;
            let d_tmp8 = ctx.alloc_bytes(m * tk_g * dl * 4)?;
            d_z.upload_async(&z, stream)?;
            d_ids.upload_async(&moe_ids, stream)?;
            d_wts.upload_async(&moe_wts, stream)?;
            d_tmp4.memset_zero_async(0, d_tmp4.bytes(), stream)?;
            d_tmp8.memset_zero_async(0, d_tmp8.bytes(), stream)?;
            ptx.quantize_q8_1(d_z.as_device_ptr(), d_zq8.as_device_ptr(), m, dl, stream)?;

            ptx.moe_plan_and_publish_grouped4(
                &MoePlanPublishGrouped4Args {
                    d_moe_ids: d_ids.as_device_ptr(),
                    d_moe_weights: d_wts.as_device_ptr(),
                    d_z_lat: d_z.as_device_ptr(),
                    d_vram_layer_table: d_tbl.as_device_ptr(),
                    d_group4_descs: d_g4.as_device_ptr(),
                    d_n_descs: d_nd4.as_device_ptr(),
                    d_hit_masks: d_hm4.as_device_ptr(),
                    d_has_cpu: d_hc4.as_device_ptr(),
                    io_z_lat: d_io_z4.as_device_ptr(),
                    io_miss_eids: d_io_e4.as_device_ptr(),
                    io_miss_toks: d_io_t4.as_device_ptr(),
                    io_miss_weights: d_io_w4.as_device_ptr(),
                    io_n_misses: d_io_nm4.as_device_ptr(),
                    io_ready: d_io_r4.as_device_ptr(),
                    io_done: d_io_d4.as_device_ptr(),
                    up_bytes,
                    task_tag: 0x0010_0000_0000_0000,
                    m,
                    top_k: tk_g,
                    n_expert: n_moe_e,
                    dl,
                },
                stream,
            )?;
            ptx.moe_plan_and_publish_grouped8(
                &MoePlanPublishGrouped8Args {
                    d_moe_ids: d_ids.as_device_ptr(),
                    d_moe_weights: d_wts.as_device_ptr(),
                    d_z_lat: d_z.as_device_ptr(),
                    d_vram_layer_table: d_tbl.as_device_ptr(),
                    d_group8_descs: d_g8.as_device_ptr(),
                    d_n_descs: d_nd8.as_device_ptr(),
                    d_hit_masks: d_hm8.as_device_ptr(),
                    d_has_cpu: d_hc8.as_device_ptr(),
                    io_z_lat: d_io_z8.as_device_ptr(),
                    io_miss_eids: d_io_e8.as_device_ptr(),
                    io_miss_toks: d_io_t8.as_device_ptr(),
                    io_miss_weights: d_io_w8.as_device_ptr(),
                    io_n_misses: d_io_nm8.as_device_ptr(),
                    io_ready: d_io_r8.as_device_ptr(),
                    io_done: d_io_d8.as_device_ptr(),
                    up_bytes,
                    task_tag: 0x0010_0000_0000_0000,
                    m,
                    top_k: tk_g,
                    n_expert: n_moe_e,
                    dl,
                },
                stream,
            )?;
            ptx.moe_grouped4_mxfp4_up_relu2_q8_devcount(
                d_g4.as_device_ptr(),
                d_zq8.as_device_ptr(),
                d_mid4.as_device_ptr(),
                d_nd4.as_device_ptr(),
                m * tk_g,
                fe,
                dl,
                NEMOCHONK_RELU2_TANH_CLAMP,
                soa16,
                stream,
            )?;
            ptx.moe_grouped4_mxfp4_down_det_devcount(
                d_g4.as_device_ptr(),
                d_mid4.as_device_ptr(),
                d_tmp4.as_device_ptr(),
                d_nd4.as_device_ptr(),
                m * tk_g,
                tk_g,
                dl,
                fe,
                soa16,
                stream,
            )?;
            ptx.moe_grouped8_mxfp4_up_relu2_q8_devcount(
                d_g8.as_device_ptr(),
                d_zq8.as_device_ptr(),
                d_mid8.as_device_ptr(),
                d_nd8.as_device_ptr(),
                m * tk_g,
                fe,
                dl,
                NEMOCHONK_RELU2_TANH_CLAMP,
                soa16,
                stream,
            )?;
            ptx.moe_grouped8_mxfp4_down_det_devcount(
                d_g8.as_device_ptr(),
                d_mid8.as_device_ptr(),
                d_tmp8.as_device_ptr(),
                d_nd8.as_device_ptr(),
                m * tk_g,
                tk_g,
                dl,
                fe,
                soa16,
                stream,
            )?;

            let mut hm4 = vec![0u32; m];
            let mut hm8 = vec![0u32; m];
            let mut nd4 = [0i32; 1];
            let mut nd8 = [0i32; 1];
            let mut nm4 = [0i32; 1];
            let mut nm8 = [0i32; 1];
            let mut tmp4 = vec![0.0f32; m * tk_g * dl];
            let mut tmp8 = vec![0.0f32; m * tk_g * dl];
            d_hm4.download_async(&mut hm4, stream)?;
            d_hm8.download_async(&mut hm8, stream)?;
            d_nd4.download_async(&mut nd4, stream)?;
            d_nd8.download_async(&mut nd8, stream)?;
            d_io_nm4.download_async(&mut nm4, stream)?;
            d_io_nm8.download_async(&mut nm8, stream)?;
            d_tmp4.download_async(&mut tmp4, stream)?;
            d_tmp8.download_async(&mut tmp8, stream)?;
            stream.synchronize()?;

            if hm4 != hm8 || nd4 != nd8 || nm4 != nm8 {
                return Err(format!(
                    "grouped4_vs_grouped8[soa16={soa16},m={m}] plan mismatch: hm={hm4:?}/{hm8:?} nd={nd4:?}/{nd8:?} nm={nm4:?}/{nm8:?}"
                ));
            }
            let max_diff = tmp4
                .iter()
                .zip(tmp8.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if max_diff > 0.0 {
                return Err(format!(
                    "grouped4_vs_grouped8[soa16={soa16},m={m}] tmp_down not bit-exact: max_diff={max_diff:.6e}"
                ));
            }
        }
    }

    let mut r4_up_bytes = vec![0u8; r4_matrix_bytes(fe, dl)?];
    let mut col_dn_bytes = vec![0u8; col_major_mxfp4_bytes(dl, fe)?];
    repack_mxfp4_to_r4_bytes(&raw_exps[0].0, fe, dl, &mut r4_up_bytes)?;
    repack_mxfp4_wdown_to_col_major_into(&raw_exps[0].1, dl, fe, &mut col_dn_bytes)?;
    let r4_up_cpu = Mxfp4R4Matrix::from_row_major(&raw_exps[0].0, fe, dl)?;
    let col_dn_cpu = ColMajorMxfp4WDown::from_row_major(&raw_exps[0].1, dl, fe)?;

    let m_co = 6usize;
    let z_co = rng.vec_f32(m_co * dl, 0.55);
    let co_toks: Vec<i32> = vec![4, 1, 5, 0, 3, 2];
    let co_wts: Vec<f32> = vec![0.4, 0.7, 0.25, 0.9, 0.55, 0.35];
    let mut cpu_co_y = vec![0.0f32; m_co * dl];
    let mut q8_buf = vec![ti_nemochonk::quants::BlockQ8_1::default(); dl / QK_MXFP4];
    let mut inter_buf = vec![0.0f32; fe];
    for i in 0..m_co {
        let tok = co_toks[i] as usize;
        quantize_row_q8_1_scalar(&z_co[tok * dl..(tok + 1) * dl], &mut q8_buf)?;
        r4_up_cpu.matvec_q8_1(&q8_buf, &mut inter_buf)?;
        for v in &mut inter_buf {
            *v = relu2_tanh_clamp_f32(*v, NEMOCHONK_RELU2_TANH_CLAMP);
        }
        let _ = col_dn_cpu.sparse_matvec_accumulate(
            &inter_buf,
            co_wts[i],
            &mut cpu_co_y[tok * dl..(tok + 1) * dl],
        )?;
        let _ = col_dn_cpu.sparse_matvec_accumulate(
            &inter_buf,
            co_wts[i],
            &mut cpu_co_y[tok * dl..(tok + 1) * dl],
        )?;
    }

    let d_r4_up = ctx.alloc_bytes(r4_up_bytes.len())?;
    let d_col_dn = ctx.alloc_bytes(col_dn_bytes.len())?;
    let d_z_co = ctx.alloc_bytes(m_co * dl * 4)?;
    let d_zq8_co = ctx.alloc_bytes(m_co * (dl / 32) * NC_BLOCK_Q8_1_BYTES)?;
    let d_co_toks = ctx.alloc_bytes(m_co * 4)?;
    let d_co_wts = ctx.alloc_bytes(m_co * 4)?;
    let d_mid_co = ctx.alloc_bytes(m_co * (fe / 32) * NC_BLOCK_Q8_1_BYTES)?;
    let d_y_co = ctx.alloc_bytes(m_co * dl * 4)?;
    d_r4_up.upload_async(&r4_up_bytes, stream)?;
    d_col_dn.upload_async(&col_dn_bytes, stream)?;
    d_z_co.upload_async(&z_co, stream)?;
    d_co_toks.upload_async(&co_toks, stream)?;
    d_co_wts.upload_async(&co_wts, stream)?;
    d_y_co.memset_zero_async(0, d_y_co.bytes(), stream)?;
    ptx.quantize_q8_1(d_z_co.as_device_ptr(), d_zq8_co.as_device_ptr(), m_co, dl, stream)?;
    ptx.moe_coexec_r4_up_relu2_q8(
        d_r4_up.as_device_ptr(),
        d_zq8_co.as_device_ptr(),
        d_co_toks.as_device_ptr(),
        d_mid_co.as_device_ptr(),
        m_co,
        fe,
        dl,
        NEMOCHONK_RELU2_TANH_CLAMP,
        stream,
    )?;
    ptx.moe_coexec_col_down_det(
        d_col_dn.as_device_ptr(),
        d_mid_co.as_device_ptr(),
        d_co_wts.as_device_ptr(),
        d_co_toks.as_device_ptr(),
        d_y_co.as_device_ptr(),
        m_co,
        dl,
        fe,
        false,
        stream,
    )?;
    ptx.moe_coexec_col_down_det(
        d_col_dn.as_device_ptr(),
        d_mid_co.as_device_ptr(),
        d_co_wts.as_device_ptr(),
        d_co_toks.as_device_ptr(),
        d_y_co.as_device_ptr(),
        m_co,
        dl,
        fe,
        true,
        stream,
    )?;
    let mut gpu_co_y = vec![0.0f32; m_co * dl];
    d_y_co.download_async(&mut gpu_co_y, stream)?;
    stream.synchronize()?;
    check_rel_l2("wave_a4_coexec_r4_col_m6_accum", &gpu_co_y, &cpu_co_y, 2e-2)?;

    let dl_tail = 138usize;
    let fe_tail = 256usize;
    let m_tail = 2usize;
    let raw_dn_tail = rng.mxfp4_raw(dl_tail, fe_tail);
    let mut col_dn_tail = vec![0u8; col_major_mxfp4_bytes(dl_tail, fe_tail)?];
    repack_mxfp4_wdown_to_col_major_into(&raw_dn_tail, dl_tail, fe_tail, &mut col_dn_tail)?;
    let col_tail_cpu = ColMajorMxfp4WDown::from_row_major(&raw_dn_tail, dl_tail, fe_tail)?;
    let mid_tail_f32 = rng.vec_f32(m_tail * fe_tail, 0.5);
    let mut cpu_tail_y = vec![0.0f32; m_tail * dl_tail];
    for t in 0..m_tail {
        let _ = col_tail_cpu.sparse_matvec_accumulate(
            &mid_tail_f32[t * fe_tail..(t + 1) * fe_tail],
            1.0,
            &mut cpu_tail_y[t * dl_tail..(t + 1) * dl_tail],
        )?;
    }
    let d_col_tail = ctx.alloc_bytes(col_dn_tail.len())?;
    let d_mid_tail_f32 = ctx.alloc_bytes(mid_tail_f32.len() * 4)?;
    let d_mid_tail_q8 = ctx.alloc_bytes(m_tail * (fe_tail / 32) * NC_BLOCK_Q8_1_BYTES)?;
    let d_y_tail = ctx.alloc_bytes(m_tail * dl_tail * 4)?;
    d_col_tail.upload_async(&col_dn_tail, stream)?;
    d_mid_tail_f32.upload_async(&mid_tail_f32, stream)?;
    ptx.quantize_q8_1(
        d_mid_tail_f32.as_device_ptr(),
        d_mid_tail_q8.as_device_ptr(),
        m_tail,
        fe_tail,
        stream,
    )?;
    ptx.moe_coexec_col_down_det(
        d_col_tail.as_device_ptr(),
        d_mid_tail_q8.as_device_ptr(),
        0,
        0,
        d_y_tail.as_device_ptr(),
        m_tail,
        dl_tail,
        fe_tail,
        false,
        stream,
    )?;
    let mut gpu_tail_y = vec![0.0f32; m_tail * dl_tail];
    d_y_tail.download_async(&mut gpu_tail_y, stream)?;
    stream.synchronize()?;
    check_rel_l2("wave_a4_coexec_col_tail_dl138", &gpu_tail_y, &cpu_tail_y, 1.5e-2)?;

    let n_span = 8usize;
    let z_span = rng.vec_f32(n_span * dl, 0.5);
    let span_rids: Vec<i32> = (0..n_span as i32).collect();
    let span_wts: Vec<f32> = (0..n_span).map(|i| 0.3 + 0.05 * i as f32).collect();
    let d_span_z = ctx.alloc_bytes(n_span * dl * 4)?;
    let d_span_rids = ctx.alloc_bytes(n_span * 4)?;
    let d_span_wts = ctx.alloc_bytes(n_span * 4)?;
    let d_span_y_mono = ctx.alloc_bytes(n_span * dl * 4)?;
    let d_span_y_split = ctx.alloc_bytes(n_span * dl * 4)?;
    let d_ze_f16 = ctx.alloc_bytes(n_span * dl * 2)?;
    let d_wf16_s = ctx.alloc_bytes(fe * dl * 2)?;
    let d_mid_f32 = ctx.alloc_bytes(n_span * fe * 4)?;
    let d_mid_f16 = ctx.alloc_bytes(n_span * fe * 2)?;
    let d_out_f32 = ctx.alloc_bytes(n_span * dl * 4)?;
    d_span_z.upload_async(&z_span, stream)?;
    d_span_rids.upload_async(&span_rids, stream)?;
    d_span_wts.upload_async(&span_wts, stream)?;
    d_span_y_mono.memset_zero_async(0, d_span_y_mono.bytes(), stream)?;
    d_span_y_split.memset_zero_async(0, d_span_y_split.bytes(), stream)?;

    let spec_mono = SpanExpertTcSpec {
        up_layout: Mxfp4WeightLayout::R4,
        down_layout: Mxfp4WeightLayout::ColMajor,
        d_w_up: d_r4_up.as_device_ptr(),
        d_w_down: d_col_dn.as_device_ptr(),
        d_span_z: d_span_z.as_device_ptr(),
        span_z_is_f16: false,
        d_row_ids: d_span_rids.as_device_ptr(),
        d_weights: d_span_wts.as_device_ptr(),
        d_span_y_lat: d_span_y_mono.as_device_ptr(),
        d_z_e_f16: d_ze_f16.as_device_ptr(),
        d_w_f16: d_wf16_s.as_device_ptr(),
        d_mid_f32: d_mid_f32.as_device_ptr(),
        d_mid_f16: d_mid_f16.as_device_ptr(),
        d_out_e_f32: d_out_f32.as_device_ptr(),
        n_tok: n_span,
        dl,
        fe,
        relu2_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
    };
    ptx.moe_span_expert_tc_f16(cublas, &spec_mono, stream)?;
    let mut spec_split = spec_mono;
    spec_split.d_span_y_lat = d_span_y_split.as_device_ptr();
    ptx.moe_span_expert_tc_up_f16(cublas, &spec_split, stream)?;
    ptx.moe_span_expert_tc_down_f16(cublas, &spec_split, stream)?;

    let mut y_mono = vec![0.0f32; n_span * dl];
    let mut y_split = vec![0.0f32; n_span * dl];
    d_span_y_mono.download_async(&mut y_mono, stream)?;
    d_span_y_split.download_async(&mut y_split, stream)?;
    stream.synchronize()?;
    let span_diff = y_mono
        .iter()
        .zip(y_split.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if span_diff > 0.0 {
        return Err(format!(
            "wave_a4_span_tc_split_vs_mono not bit-exact: max_diff={span_diff:.6e}"
        ));
    }

    Ok(())
}

fn test_wave_a9_engram_gate_inject(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0xA9_E1_64A3);
    let n_streams = 3usize;
    let rms_eps = 1e-5f32;
    let tau = 0.05f32;

    for &(m, d, shared_key, smooth_temp) in &[
        (1usize, 256usize, true, 0.0f32),
        (4, 256, true, 0.0),
        (4, 256, false, 0.01),
        (17, 256, true, 0.0),
        (4, 130, true, 0.01),
    ] {
        let kv_blocks = if shared_key { 2 } else { n_streams + 1 };
        let kv_stride = kv_blocks * d;
        let smask = if shared_key {
            vec![0.0f32, 0.0f32, 1.0f32]
        } else {
            vec![0.5f32, 0.0f32, 1.0f32]
        };
        let mut streams = rng.vec_f32(m * n_streams * d, 0.6);
        let mut kv_out = rng.vec_f32(m * kv_stride, 0.5);
        let mut w_gate = rng.vec_f32(n_streams * d, 0.8);
        let mut keep = vec![1.0f32; m];
        let mut alphas = vec![0.8f32; m];

        if m >= 4 {
            alphas[0] = 0.0;
            keep[1] = 0.0;
            let k2_off = 2 * kv_stride + if shared_key { 0 } else { 2 * d };
            for i in 0..d {
                kv_out[k2_off + i] = 0.0;
            }
            let x3_off = (3 * n_streams + 2) * d;
            let k3_off = 3 * kv_stride + if shared_key { 0 } else { 2 * d };
            for i in 0..d {
                streams[x3_off + i] = 1.0;
                kv_out[k3_off + i] = -1.0;
                w_gate[2 * d + i] = 4.0;
            }
        }

        let orig_streams = streams.clone();
        let mut ref_streams_f64: Vec<f64> = streams.iter().map(|&v| v as f64).collect();
        let kv_f64: Vec<f64> = kv_out.iter().map(|&v| v as f64).collect();
        let wg_f64: Vec<f64> = w_gate.iter().map(|&v| v as f64).collect();
        let sm_f64: Vec<f64> = smask.iter().map(|&v| v as f64).collect();
        for t in 0..m {
            apply_engram_gate_inject_f64(
                &mut ref_streams_f64[t * n_streams * d..(t + 1) * n_streams * d],
                &kv_f64[t * kv_stride..(t + 1) * kv_stride],
                &wg_f64,
                &sm_f64,
                keep[t] as f64,
                alphas[t] as f64,
                d,
                n_streams,
                shared_key,
                rms_eps as f64,
                tau as f64,
                smooth_temp as f64,
            )?;
        }

        let d_streams = ctx.alloc_bytes(streams.len() * 4)?;
        let d_kv = ctx.alloc_bytes(kv_out.len() * 4)?;
        let d_wg = ctx.alloc_bytes(w_gate.len() * 4)?;
        let d_sm = ctx.alloc_bytes(smask.len() * 4)?;
        let d_keep = ctx.alloc_bytes(keep.len() * 4)?;
        let d_alpha = ctx.alloc_bytes(alphas.len() * 4)?;
        d_streams.upload_async(&streams, stream)?;
        d_kv.upload_async(&kv_out, stream)?;
        d_wg.upload_async(&w_gate, stream)?;
        d_sm.upload_async(&smask, stream)?;
        d_keep.upload_async(&keep, stream)?;
        d_alpha.upload_async(&alphas, stream)?;

        ptx.engram_gate_inject_f32(
            d_streams.as_device_ptr(),
            d_kv.as_device_ptr(),
            d_wg.as_device_ptr(),
            d_sm.as_device_ptr(),
            d_keep.as_device_ptr(),
            d_alpha.as_device_ptr(),
            m,
            d,
            n_streams,
            shared_key,
            rms_eps,
            tau,
            smooth_temp,
            stream,
        )?;
        let mut gpu_streams = vec![0.0f32; streams.len()];
        d_streams.download_async(&mut gpu_streams, stream)?;
        stream.synchronize()?;

        if m >= 4 {
            for &noop_row in &[0usize, 1usize] {
                let off = noop_row * n_streams * d;
                for i in 0..(n_streams * d) {
                    if gpu_streams[off + i].to_bits() != orig_streams[off + i].to_bits() {
                        return Err(format!(
                            "engram_gate_inject noop row={noop_row} (m={m},d={d},sk={shared_key}) not bit-exact at {i}"
                        ));
                    }
                }
            }
            if smooth_temp == 0.0 {
                let s2_off = (3 * n_streams + 2) * d;
                for i in 0..d {
                    if gpu_streams[s2_off + i].to_bits() != orig_streams[s2_off + i].to_bits() {
                        return Err(format!(
                            "engram_gate_inject sparse-skip row=3 (m={m},d={d},sk={shared_key}) not bit-exact at {i}"
                        ));
                    }
                }
            }
        }

        let mut max_err = 0.0f64;
        for i in 0..gpu_streams.len() {
            let g = gpu_streams[i];
            if !g.is_finite() {
                return Err(format!(
                    "engram_gate_inject non-finite output at {i} (m={m},d={d},sk={shared_key})"
                ));
            }
            let err = (g as f64 - ref_streams_f64[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        if max_err > 1e-5 {
            return Err(format!(
                "engram_gate_inject (m={m},d={d},sk={shared_key},st={smooth_temp}) max_err={max_err:.6e} > 1e-5"
            ));
        }
    }
    Ok(())
}

fn test_wave_a9_compact_logits_z(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0xA9_C0_1199);
    let vocab = 16_389usize;
    for &(m, greedy_only) in &[(1usize, true), (4, true), (1, false), (4, false)] {
        let mut logits = rng.vec_f32(m * vocab, 3.0);
        for r in 0..m {
            logits[r * vocab + (r * 313 + 7) % vocab] = 9.5 + r as f32;
            logits[r * vocab + (r * 733 + 19) % vocab] = 8.2 + r as f32;
        }
        let inv_temps: Vec<f32> = if greedy_only {
            vec![0.0f32; m]
        } else {
            (0..m)
                .map(|r| match r % 3 {
                    0 => 1.0f32 / 0.7f32,
                    1 => 1.0f32,
                    _ => 0.0f32,
                })
                .collect()
        };
        let top_k = if greedy_only { 1 } else { NC_LOGITS_TOPK_MAX };

        let d_logits = ctx.alloc_bytes(logits.len() * 4)?;
        let d_inv = ctx.alloc_bytes(m * 4)?;
        let d_pmax = ctx.alloc_bytes(m * NC_COMPACT_LOGITS_PARTS * 4)?;
        let d_psum = ctx.alloc_bytes(m * NC_COMPACT_LOGITS_PARTS * 4)?;
        let d_pids = ctx.alloc_bytes(m * NC_COMPACT_LOGITS_PARTS * NC_LOGITS_TOPK_MAX * 4)?;
        let d_pvals = ctx.alloc_bytes(m * NC_COMPACT_LOGITS_PARTS * NC_LOGITS_TOPK_MAX * 4)?;
        let d_out = ctx.alloc_bytes(m * core::mem::size_of::<NcCompactLogitsWire>())?;
        d_logits.upload_async(&logits, stream)?;
        d_inv.upload_async(&inv_temps, stream)?;

        ptx.logits_topk64_z(
            d_logits.as_device_ptr(),
            d_inv.as_device_ptr(),
            0.0,
            top_k,
            d_pmax.as_device_ptr(),
            d_psum.as_device_ptr(),
            d_pids.as_device_ptr(),
            d_pvals.as_device_ptr(),
            d_out.as_device_ptr(),
            m,
            vocab,
            NC_COMPACT_LOGITS_PARTS,
            stream,
        )?;
        let mut wires = vec![NcCompactLogitsWire::default(); m];
        d_out.download_async(&mut wires, stream)?;
        stream.synchronize()?;

        for r in 0..m {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mut sorted: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let (pairs, z_gpu) = wires[r].to_pairs_and_z(vocab);
            let inv_t = inv_temps[r];
            let exp_k = if inv_t <= 0.0 || top_k <= 1 { 1 } else { top_k };
            if pairs.len() != exp_k {
                return Err(format!(
                    "compact_logits_z (m={m},r={r}) pairs len {} != {exp_k}",
                    pairs.len()
                ));
            }
            for j in 0..exp_k {
                if pairs[j].0 != sorted[j].0 || pairs[j].1.to_bits() != sorted[j].1.to_bits() {
                    return Err(format!(
                        "compact_logits_z (m={m},r={r}) rank {j} mismatch: got {:?} vs ref {:?}",
                        pairs[j], sorted[j]
                    ));
                }
            }
            if inv_t > 0.0 && exp_k > 1 {
                let max_l = sorted[0].1 as f64;
                let mut z_ref = 0.0f64;
                for &v in row {
                    let d_val = ((v as f64) - max_l) * (inv_t as f64);
                    if d_val > -60.0 {
                        z_ref += d_val.exp();
                    }
                }
                let rel = (z_gpu - z_ref).abs() / z_ref.max(1e-12);
                if rel > 1e-4 {
                    return Err(format!(
                        "compact_logits_z (m={m},r={r}) sum_exp rel_err={rel:.6e} > 1e-4 (gpu={z_gpu}, ref={z_ref})"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn test_wave_a9_steer_moe_router(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0xA9_57_EE12);
    let m = 4usize;
    let d = 256usize;
    let n_exp = 64usize;
    let top_k = 6usize;
    let scale = 3.16f32;
    let gate_w = rng.f32_matrix(n_exp, d, 0.12);
    let x_rt = rng.vec_f32(m * d, 0.45);
    let bias = rng.vec_f32(n_exp, 0.08);
    let steer_bias = rng.vec_f32(n_exp, 0.35);
    let steer_scales = vec![0.0f32, 0.5, 1.0, 2.5];

    let mut logits = vec![0.0f32; m * n_exp];
    for t in 0..m {
        for e in 0..n_exp {
            let mut acc = 0.0f64;
            for c in 0..d {
                let off = (e * d + c) * 4;
                let w = f32::from_le_bytes([
                    gate_w.raw[off],
                    gate_w.raw[off + 1],
                    gate_w.raw[off + 2],
                    gate_w.raw[off + 3],
                ]);
                acc += (w as f64) * (x_rt[t * d + c] as f64);
            }
            logits[t * n_exp + e] = acc as f32;
        }
    }

    let d_gw = ctx.alloc_bytes(gate_w.raw.len())?;
    let d_x = ctx.alloc_bytes(x_rt.len() * 4)?;
    let d_logits = ctx.alloc_bytes(logits.len() * 4)?;
    let d_bias = ctx.alloc_bytes(bias.len() * 4)?;
    let d_sb = ctx.alloc_bytes(steer_bias.len() * 4)?;
    let d_ss = ctx.alloc_bytes(steer_scales.len() * 4)?;
    let d_ids_base = ctx.alloc_bytes(m * top_k * 4)?;
    let d_ws_base = ctx.alloc_bytes(m * top_k * 4)?;
    let d_ids_st = ctx.alloc_bytes(m * top_k * 4)?;
    let d_ws_st = ctx.alloc_bytes(m * top_k * 4)?;
    let d_ids_gm = ctx.alloc_bytes(m * top_k * 4)?;
    let d_ws_gm = ctx.alloc_bytes(m * top_k * 4)?;
    d_gw.upload_async(&gate_w.raw, stream)?;
    d_x.upload_async(&x_rt, stream)?;
    d_logits.upload_async(&logits, stream)?;
    d_bias.upload_async(&bias, stream)?;
    d_sb.upload_async(&steer_bias, stream)?;
    d_ss.upload_async(&steer_scales, stream)?;

    for &space in &[RouterSteerSpace::Selection, RouterSteerSpace::Logit] {
        ptx.moe_router_topk(
            d_logits.as_device_ptr(),
            d_bias.as_device_ptr(),
            d_ids_base.as_device_ptr(),
            d_ws_base.as_device_ptr(),
            m,
            n_exp,
            top_k,
            RouterBiasSpace::Score,
            true,
            scale,
            stream,
        )?;
        ptx.moe_router_topk_steered(
            d_logits.as_device_ptr(),
            d_bias.as_device_ptr(),
            d_ids_st.as_device_ptr(),
            d_ws_st.as_device_ptr(),
            m,
            n_exp,
            top_k,
            RouterBiasSpace::Score,
            true,
            scale,
            d_sb.as_device_ptr(),
            d_ss.as_device_ptr(),
            space.is_logit_space(),
            stream,
        )?;
        ptx.moe_router_gemv_topk_steered(
            d_gw.as_device_ptr(),
            d_x.as_device_ptr(),
            d_bias.as_device_ptr(),
            d_ids_gm.as_device_ptr(),
            d_ws_gm.as_device_ptr(),
            m,
            d,
            n_exp,
            top_k,
            RouterBiasSpace::Score,
            true,
            scale,
            d_sb.as_device_ptr(),
            d_ss.as_device_ptr(),
            space.is_logit_space(),
            stream,
        )?;
        let mut ids_b = vec![0i32; m * top_k];
        let mut ws_b = vec![0.0f32; m * top_k];
        let mut ids_s = vec![0i32; m * top_k];
        let mut ws_s = vec![0.0f32; m * top_k];
        let mut ids_g = vec![0i32; m * top_k];
        let mut ws_g = vec![0.0f32; m * top_k];
        d_ids_base.download_async(&mut ids_b, stream)?;
        d_ws_base.download_async(&mut ws_b, stream)?;
        d_ids_st.download_async(&mut ids_s, stream)?;
        d_ws_st.download_async(&mut ws_s, stream)?;
        d_ids_gm.download_async(&mut ids_g, stream)?;
        d_ws_gm.download_async(&mut ws_g, stream)?;
        stream.synchronize()?;

        for j in 0..top_k {
            if ids_s[j] != ids_b[j] || ws_s[j].to_bits() != ws_b[j].to_bits() {
                return Err(format!(
                    "steer_moe_router row=0 (s=0.0, space={space:?}) not bit-exact at slot {j}"
                ));
            }
        }
        let mut ref_out = vec![(0usize, 0.0f32); top_k];
        for t in 0..m {
            route_nemochonk_topk_steered(
                &logits[t * n_exp..(t + 1) * n_exp],
                &bias,
                RouterBiasSpace::Score,
                Some(&steer_bias),
                steer_scales[t],
                space,
                top_k,
                true,
                scale,
                &mut ref_out,
            )?;
            for j in 0..top_k {
                let idx = t * top_k + j;
                if ids_s[idx] != ref_out[j].0 as i32
                    || (ws_s[idx] - ref_out[j].1).abs() > 1e-4
                {
                    return Err(format!(
                        "steer_moe_router topk mismatch (space={space:?},t={t},j={j}): gpu=({},{}) ref={:?}",
                        ids_s[idx], ws_s[idx], ref_out[j]
                    ));
                }
                if ids_g[idx] != ref_out[j].0 as i32
                    || (ws_g[idx] - ref_out[j].1).abs() > 1e-4
                {
                    return Err(format!(
                        "steer_moe_router gemv mismatch (space={space:?},t={t},j={j}): gpu=({},{}) ref={:?}",
                        ids_g[idx], ws_g[idx], ref_out[j]
                    ));
                }
            }
        }
    }
    Ok(())
}

fn test_wave_a10_hist1024(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    use ti_nemochonk::ptx::{NcHist1024Wire, NC_HIST1024_MAX_CANDS, NC_HIST1024_PARTS};

    let vocab = 8192usize;
    let m = 4usize;
    let mut logits = vec![-25.0f32; m * vocab];
    let mut rng = 0xa10c_1570_cafe_1234u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for pos in 0..vocab {
        let u = ((next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        logits[pos] = -12.0 + 4.0 * u;
        logits[vocab + pos] = -8.0 + 3.0 * u;
        logits[2 * vocab + pos] = -10.0 + 6.0 * u;
        logits[3 * vocab + pos] = if pos < 4096 { 2.0f32 } else { -30.0f32 };
    }
    for k in 0..24 {
        logits[k * 137] = 6.0 - (k as f32) * 0.18;
    }
    logits[vocab + 3131] = 8.75f32;
    for k in 0..160 {
        logits[2 * vocab + k * 41] = 8.0 - (k as f32) * 0.035;
    }

    let inv_temps = [1.0f32 / 0.7f32, 0.0f32, 1.0f32 / 0.8f32, 1.0f32];
    let top_ps = [0.90f32, 1.0f32, 1.0f32, 0.95f32];
    let top_ks = [0u32, 1u32, 128u32, 0u32];

    let d_logits = ctx.alloc_bytes(m * vocab * 4)?;
    let d_inv = ctx.alloc_bytes(m * 4)?;
    let d_tp = ctx.alloc_bytes(m * 4)?;
    let d_tk = ctx.alloc_bytes(m * 4)?;
    let d_pm = ctx.alloc_bytes(m * NC_HIST1024_PARTS * 4)?;
    let d_ps = ctx.alloc_bytes(m * NC_HIST1024_PARTS * 8)?;
    let d_pbi = ctx.alloc_bytes(m * NC_HIST1024_PARTS * 4)?;
    let d_out = ctx.alloc_bytes(m * core::mem::size_of::<NcHist1024Wire>())?;
    d_logits.upload_async(&logits, stream)?;
    d_inv.upload_async(&inv_temps, stream)?;
    d_tp.upload_async(&top_ps, stream)?;
    d_tk.upload_async(&top_ks, stream)?;

    ptx.logits_hist1024(
        d_logits.as_device_ptr(),
        d_inv.as_device_ptr(),
        d_tp.as_device_ptr(),
        d_tk.as_device_ptr(),
        0.0,
        1.0,
        0,
        d_pm.as_device_ptr(),
        d_ps.as_device_ptr(),
        d_pbi.as_device_ptr(),
        d_out.as_device_ptr(),
        m,
        vocab,
        NC_HIST1024_PARTS,
        stream,
    )?;
    let mut out = vec![NcHist1024Wire::default(); m];
    d_out.download_async(&mut out, stream)?;
    stream.synchronize()?;

    let (mut p0, z0) = out[0]
        .to_pairs_and_z(vocab)
        .ok_or("nc hist1024 row 0 unexpectedly overflowed")?;
    p0.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max0 = logits[..vocab]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let ref_z0: f64 = logits[..vocab]
        .iter()
        .map(|&v| (((v as f64) - (max0 as f64)) * (inv_temps[0] as f64)).exp())
        .sum();
    if ((z0 - ref_z0).abs() / ref_z0.max(1e-12)) > 1e-6 {
        return Err(format!("nc hist1024 row 0 Z mismatch: gpu={z0} ref={ref_z0}"));
    }
    let kept0: f64 = p0
        .iter()
        .map(|&(_, v)| (((v as f64) - (max0 as f64)) * (inv_temps[0] as f64)).exp())
        .sum();
    if kept0 < 0.9001f64 * ref_z0 || p0[0].0 != 0 {
        return Err(format!("nc hist1024 row 0 coverage fail: kept={kept0} ref={ref_z0}"));
    }

    let (p1, _) = out[1]
        .to_pairs_and_z(vocab)
        .ok_or("nc hist1024 row 1 greedy failed")?;
    if p1.len() != 1 || p1[0].0 != 3131 || p1[0].1.to_bits() != 8.75f32.to_bits() {
        return Err(format!("nc hist1024 row 1 greedy mismatch: {p1:?}"));
    }

    let (mut p2, _) = out[2]
        .to_pairs_and_z(vocab)
        .ok_or("nc hist1024 row 2 top_k=128 overflowed")?;
    if p2.len() < 128 || p2.len() > NC_HIST1024_MAX_CANDS {
        return Err(format!("nc hist1024 row 2 bad count {}", p2.len()));
    }
    p2.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut ref2: Vec<(usize, f32)> = logits[2 * vocab..3 * vocab]
        .iter()
        .copied()
        .enumerate()
        .collect();
    ref2.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for k in 0..128 {
        if p2[k].0 != ref2[k].0 || p2[k].1.to_bits() != ref2[k].1.to_bits() {
            return Err(format!("nc hist1024 row 2 top_k mismatch at {k}"));
        }
    }

    if !out[3].is_overflow() || out[3].to_pairs_and_z(vocab).is_some() {
        return Err("nc hist1024 row 3 expected overflow".to_string());
    }
    Ok(())
}

fn fill_sparse_relu2_vec(rng: &mut Lcg, n: usize, zero_pct: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for v in &mut out {
        let bucket = (rng.next_u64() % 100) as usize;
        if bucket >= zero_pct {
            let mag = (rng.next_f32(1.5).abs()).max(0.05);
            *v = relu2_tanh_clamp_f32(mag, NEMOCHONK_RELU2_TANH_CLAMP);
        }
    }
    out
}

fn check_sparse_vec(
    label: &str,
    got: &[f32],
    expected: &[f32],
    zero_pct: usize,
    tol: f64,
) -> Result<(), String> {
    if zero_pct >= 100 {
        let max_abs = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_abs > 1e-6 {
            return Err(format!("{label} 100%-sparse max_abs={max_abs:.6e} > 1e-6"));
        }
        return Ok(());
    }
    check_rel_l2(label, got, expected, tol)
}

fn test_wave_a12_sparse_wdown(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    cublas: &CublasHandle,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut rng = Lcg(0xa120_59a5_e001_beef);

    for &(dl, fe) in &[(256usize, 512usize), (138usize, 256usize)] {
        let raw = rng.mxfp4_raw(dl, fe);
        let col_b = col_major_mxfp4_bytes(dl, fe)?;
        let mut cpu_col = vec![0u8; col_b];
        repack_mxfp4_wdown_to_col_major_into(&raw, dl, fe, &mut cpu_col)?;
        let d_raw = ctx.alloc_bytes(raw.len())?;
        let d_col = ctx.alloc_bytes(col_b)?;
        d_raw.upload_async(&raw, stream)?;
        ptx.repack_mxfp4_col_major(d_raw.as_device_ptr(), d_col.as_device_ptr(), dl, fe, stream)?;
        let mut gpu_col = vec![0u8; col_b];
        d_col.download_async(&mut gpu_col, stream)?;
        stream.synchronize()?;
        if gpu_col != cpu_col {
            return Err(format!(
                "wave_a12 repack_mxfp4_col_major mismatch for dl={dl} fe={fe}"
            ));
        }
    }

    let k_shexp = 512usize;
    let n_shexp = 192usize;
    let nb32_shexp = k_shexp / 32;
    let w_f32 = rng.vec_f32(n_shexp * k_shexp, 0.45);
    let mut w_q8_raw = vec![0u8; n_shexp * (k_shexp / QK8_0) * BLOCK_Q8_0_BYTES];
    let mut w_q4k_raw = vec![0u8; n_shexp * (k_shexp / QK_K) * NC_Q4_K_BLOCK_BYTES];
    let mut w_bf16_raw = Vec::with_capacity(n_shexp * k_shexp * 2);
    for r in 0..n_shexp {
        let row = &w_f32[r * k_shexp..(r + 1) * k_shexp];
        quantize_row_q8_0(
            row,
            &mut w_q8_raw[r * (k_shexp / QK8_0) * BLOCK_Q8_0_BYTES
                ..(r + 1) * (k_shexp / QK8_0) * BLOCK_Q8_0_BYTES],
        )?;
        quantize_row_q4_k(
            row,
            &mut w_q4k_raw[r * (k_shexp / QK_K) * NC_Q4_K_BLOCK_BYTES
                ..(r + 1) * (k_shexp / QK_K) * NC_Q4_K_BLOCK_BYTES],
        )?;
        for &v in row {
            w_bf16_raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    }
    let mut w_q8_col = vec![0u8; col_major_q8_0_bytes(n_shexp, k_shexp)?];
    repack_q8_0_to_col_major_into(&w_q8_raw, n_shexp, k_shexp, &mut w_q8_col)?;
    let mut w_q4k_col = vec![0u8; col_major_q4_k_bytes(n_shexp, k_shexp)?];
    repack_q4_k_to_col_major_into(&w_q4k_raw, n_shexp, k_shexp, &mut w_q4k_col)?;
    let mut w_bf16_col = vec![0u8; col_major_bf16_bytes(n_shexp, k_shexp)?];
    repack_bf16_to_col_major_into(&w_bf16_raw, n_shexp, k_shexp, &mut w_bf16_col)?;

    let cm_q8 = ColMajorQ8_0::from_bytes(w_q8_col.clone(), n_shexp, k_shexp)?;
    let cm_q4k = ColMajorQ4_K::from_bytes(w_q4k_col.clone(), n_shexp, k_shexp)?;
    let cm_bf16 = ColMajorBF16::from_bytes(w_bf16_col.clone(), n_shexp, k_shexp)?;

    let d_wq8 = ctx.alloc_bytes(w_q8_col.len())?;
    let d_wq4k = ctx.alloc_bytes(w_q4k_col.len())?;
    let d_wbf16 = ctx.alloc_bytes(w_bf16_col.len())?;
    d_wq8.upload_async(&w_q8_col, stream)?;
    d_wq4k.upload_async(&w_q4k_col, stream)?;
    d_wbf16.upload_async(&w_bf16_col, stream)?;

    let d_x = ctx.alloc_bytes(20 * k_shexp * 4)?;
    let d_mid_mask = ctx.alloc_bytes(8 * nb32_shexp * 4)?;
    let d_union_mask = ctx.alloc_bytes(nb32_shexp * 4)?;
    let d_sum_y = ctx.alloc_bytes(8 * nb32_shexp * 4)?;
    let d_y = ctx.alloc_bytes(20 * n_shexp * 4)?;

    for &zero_pct in &[0usize, 50, 87, 100] {
        for &m in &[1usize, 4, 8] {
            let x = fill_sparse_relu2_vec(&mut rng, m * k_shexp, zero_pct);
            let mut cpu_mm = vec![0u32; m * nb32_shexp];
            let mut cpu_um = vec![0u32; nb32_shexp];
            let mut cpu_sum = vec![0.0f32; m * nb32_shexp];
            build_relu2_sparse_masks_f32(
                &x,
                m,
                k_shexp,
                &mut cpu_mm,
                &mut cpu_um,
                Some(&mut cpu_sum),
            )?;

            d_x.upload_at_async(0, &x, stream)?;
            ptx.relu2_build_mask_f32(
                d_x.as_device_ptr(),
                d_mid_mask.as_device_ptr(),
                d_union_mask.as_device_ptr(),
                d_sum_y.as_device_ptr(),
                m,
                k_shexp,
                stream,
            )?;
            let mut gpu_mm = vec![0u32; m * nb32_shexp];
            let mut gpu_um = vec![0u32; nb32_shexp];
            let mut gpu_sum = vec![0.0f32; m * nb32_shexp];
            d_mid_mask.download_at_async(0, &mut gpu_mm, stream)?;
            d_union_mask.download_at_async(0, &mut gpu_um, stream)?;
            d_sum_y.download_at_async(0, &mut gpu_sum, stream)?;
            stream.synchronize()?;
            if gpu_mm != cpu_mm || gpu_um != cpu_um {
                return Err(format!(
                    "wave_a12 relu2_build_mask mismatch zero_pct={zero_pct} m={m}"
                ));
            }
            check_sparse_vec(
                &format!("wave_a12_relu2_sum_y[z={zero_pct},m={m}]"),
                &gpu_sum,
                &cpu_sum,
                zero_pct,
                1e-5,
            )?;

            let mut ref_q8 = vec![0.0f32; m * n_shexp];
            let _ = cm_q8.sparse_matmul_into_batch(&x, m, &mut ref_q8)?;
            ptx.gemv_col_q8_0_sparse_f32(
                d_wq8.as_device_ptr(),
                d_x.as_device_ptr(),
                d_union_mask.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n_shexp,
                k_shexp,
                stream,
            )?;
            let mut got_q8 = vec![0.0f32; m * n_shexp];
            d_y.download_at_async(0, &mut got_q8, stream)?;
            stream.synchronize()?;
            check_sparse_vec(
                &format!("wave_a12_col_q8_0_sparse[z={zero_pct},m={m}]"),
                &got_q8,
                &ref_q8,
                zero_pct,
                1e-4,
            )?;

            let mut ref_q4k = vec![0.0f32; m * n_shexp];
            let _ = cm_q4k.sparse_matmul_into_batch(&x, m, &mut ref_q4k)?;
            ptx.gemv_col_q4_k_sparse_f32(
                d_wq4k.as_device_ptr(),
                d_x.as_device_ptr(),
                d_union_mask.as_device_ptr(),
                d_sum_y.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n_shexp,
                k_shexp,
                stream,
            )?;
            let mut got_q4k = vec![0.0f32; m * n_shexp];
            d_y.download_at_async(0, &mut got_q4k, stream)?;
            stream.synchronize()?;
            check_sparse_vec(
                &format!("wave_a12_col_q4_k_sparse[z={zero_pct},m={m}]"),
                &got_q4k,
                &ref_q4k,
                zero_pct,
                1e-4,
            )?;

            let mut ref_bf16 = vec![0.0f32; m * n_shexp];
            let _ = cm_bf16.sparse_matmul_into_batch(&x, m, &mut ref_bf16)?;
            ptx.gemv_col_bf16_sparse_f32(
                d_wbf16.as_device_ptr(),
                d_x.as_device_ptr(),
                d_union_mask.as_device_ptr(),
                d_y.as_device_ptr(),
                m,
                n_shexp,
                k_shexp,
                stream,
            )?;
            let mut got_bf16 = vec![0.0f32; m * n_shexp];
            d_y.download_at_async(0, &mut got_bf16, stream)?;
            stream.synchronize()?;
            check_sparse_vec(
                &format!("wave_a12_col_bf16_sparse[z={zero_pct},m={m}]"),
                &got_bf16,
                &ref_bf16,
                zero_pct,
                1e-4,
            )?;
        }
    }

    let m_tc = 20usize;
    let x_tc = fill_sparse_relu2_vec(&mut rng, m_tc * k_shexp, 65);
    d_x.upload_at_async(0, &x_tc, stream)?;
    let d_xf16 = ctx.alloc_bytes(m_tc * k_shexp * 2)?;
    let w_stage_elems = 64 * k_shexp;
    let d_wf16 = ctx.alloc_bytes(w_stage_elems * 2)?;

    let mut ref_tc_q8 = vec![0.0f32; m_tc * n_shexp];
    let _ = cm_q8.sparse_matmul_into_batch(&x_tc, m_tc, &mut ref_tc_q8)?;
    ptx.gemm_col_q8_0_tc_1pass(
        cublas,
        d_wq8.as_device_ptr(),
        d_x.as_device_ptr(),
        d_xf16.as_device_ptr(),
        d_wf16.as_device_ptr(),
        d_y.as_device_ptr(),
        m_tc,
        n_shexp,
        k_shexp,
        w_stage_elems,
        stream,
    )?;
    let mut got_tc_q8 = vec![0.0f32; m_tc * n_shexp];
    d_y.download_at_async(0, &mut got_tc_q8, stream)?;
    stream.synchronize()?;
    check_rel_l2("wave_a12_col_q8_0_tc_tiled", &got_tc_q8, &ref_tc_q8, 3e-3)?;

    let mut ref_tc_q4k = vec![0.0f32; m_tc * n_shexp];
    let _ = cm_q4k.sparse_matmul_into_batch(&x_tc, m_tc, &mut ref_tc_q4k)?;
    ptx.gemm_col_q4_k_tc_1pass(
        cublas,
        d_wq4k.as_device_ptr(),
        d_x.as_device_ptr(),
        d_xf16.as_device_ptr(),
        d_wf16.as_device_ptr(),
        d_y.as_device_ptr(),
        m_tc,
        n_shexp,
        k_shexp,
        w_stage_elems,
        stream,
    )?;
    let mut got_tc_q4k = vec![0.0f32; m_tc * n_shexp];
    d_y.download_at_async(0, &mut got_tc_q4k, stream)?;
    stream.synchronize()?;
    check_rel_l2("wave_a12_col_q4_k_tc_tiled", &got_tc_q4k, &ref_tc_q4k, 3e-3)?;

    let mut ref_tc_bf16 = vec![0.0f32; m_tc * n_shexp];
    let _ = cm_bf16.sparse_matmul_into_batch(&x_tc, m_tc, &mut ref_tc_bf16)?;
    ptx.gemm_col_bf16_tc(
        cublas,
        d_wbf16.as_device_ptr(),
        d_x.as_device_ptr(),
        d_xf16.as_device_ptr(),
        d_wf16.as_device_ptr(),
        d_y.as_device_ptr(),
        m_tc,
        n_shexp,
        k_shexp,
        w_stage_elems,
        stream,
    )?;
    let mut got_tc_bf16 = vec![0.0f32; m_tc * n_shexp];
    d_y.download_at_async(0, &mut got_tc_bf16, stream)?;
    stream.synchronize()?;
    check_rel_l2("wave_a12_col_bf16_tc_tiled", &got_tc_bf16, &ref_tc_bf16, 3e-3)?;

    let dl = 256usize;
    let fe = 512usize;
    let nb_fe = fe / 32;
    let up_raw = rng.mxfp4_raw(fe, dl);
    let dn_raw = rng.mxfp4_raw(dl, fe);
    let mut up_r4 = vec![0u8; r4_matrix_bytes(fe, dl)?];
    repack_mxfp4_to_r4_bytes(&up_raw, fe, dl, &mut up_r4)?;
    let cm_dn = ColMajorMxfp4WDown::from_row_major(&dn_raw, dl, fe)?;

    let d_up_raw = ctx.alloc_bytes(up_raw.len())?;
    let d_up_soa = ctx.alloc_bytes(up_raw.len())?;
    let d_up_r4 = ctx.alloc_bytes(up_r4.len())?;
    let d_dn_col = ctx.alloc_bytes(cm_dn.data.len())?;
    d_up_raw.upload_async(&up_raw, stream)?;
    ptx.repack_mxfp4_soa16(d_up_raw.as_device_ptr(), d_up_soa.as_device_ptr(), fe, dl, stream)?;
    d_up_r4.upload_async(&up_r4, stream)?;
    d_dn_col.upload_async(&cm_dn.data, stream)?;

    let max_slots = 8usize;
    let alias_bytes = max_slots * fe * 4 + 512 + max_slots * nb_fe * 4;
    let d_mid_alias = ctx.alloc_bytes(alias_bytes)?;
    let (mask_off_8, _) = moe_mid_sparse_alias_layout(max_slots, fe, d_mid_alias.bytes())
        .ok_or("wave_a12 alias layout failed")?;
    let d_mid_f32 = d_mid_alias.as_device_ptr();
    let d_mid_msk = d_mid_f32 + mask_off_8 as u64;
    let d_tmp_down = ctx.alloc_bytes(max_slots * 2 * dl * 4)?;
    let d_desc_m1 = ctx.alloc_bytes(core::mem::size_of::<NcMoeTopKDesc>())?;
    let d_desc_g4 = ctx.alloc_bytes(core::mem::size_of::<NcMoeGroup4Desc>())?;
    let d_desc_g8 = ctx.alloc_bytes(core::mem::size_of::<NcMoeGroup8Desc>())?;
    let d_nd = ctx.alloc_bytes(4)?;
    d_nd.upload_async(&[1i32], stream)?;

    for &zero_pct in &[0usize, 50, 87, 100] {
        let mid_host = fill_sparse_relu2_vec(&mut rng, 8 * fe, zero_pct);
        let mut mask_host = vec![0u32; 8 * nb_fe];
        let mut union_tmp = vec![0u32; nb_fe];
        build_relu2_sparse_masks_f32(&mid_host, 8, fe, &mut mask_host, &mut union_tmp, None)?;
        d_mid_alias.upload_at_async(0, &mid_host, stream)?;
        d_mid_alias.upload_at_async(mask_off_8, &mask_host, stream)?;

        let mut d1 = NcMoeTopKDesc::default();
        d1.n_hits = 2;
        d1.up_ptrs[0] = d_up_soa.as_device_ptr();
        d1.up_ptrs[1] = d_up_raw.as_device_ptr();
        d1.down_ptrs[0] = d_dn_col.as_device_ptr();
        d1.down_ptrs[1] = d_dn_col.as_device_ptr();
        d1.weights[0] = 0.7;
        d1.weights[1] = 0.3;
        d_desc_m1.upload_async(&[d1], stream)?;
        ptx.moe_topk_mxfp4_col_sparse_down(
            d_desc_m1.as_device_ptr(),
            d_mid_f32,
            d_mid_msk,
            d_tmp_down.as_device_ptr(),
            2,
            dl,
            fe,
            stream,
        )?;
        let mut got_m1 = vec![0.0f32; 2 * dl];
        d_tmp_down.download_at_async(0, &mut got_m1, stream)?;
        stream.synchronize()?;
        let mut ref_m1 = vec![0.0f32; 2 * dl];
        for h in 0..2 {
            let mut row = vec![0.0f32; dl];
            let _ = cm_dn.sparse_matvec_into(&mid_host[h * fe..(h + 1) * fe], &mut row)?;
            for i in 0..dl {
                ref_m1[h * dl + i] = row[i] * d1.weights[h];
            }
        }
        check_sparse_vec(
            &format!("wave_a12_m1_col_sparse_down[z={zero_pct}]"),
            &got_m1,
            &ref_m1,
            zero_pct,
            1e-4,
        )?;

        let mut g4 = NcMoeGroup4Desc::default();
        g4.up_ptr = d_up_soa.as_device_ptr();
        g4.down_ptr = d_dn_col.as_device_ptr();
        g4.m_cnt = 4;
        g4.mid_base = 0;
        for m in 0..4 {
            g4.tok_ids[m] = m as i32;
            g4.slot_ids[m] = (m & 1) as i32;
            g4.weights[m] = 0.25 + 0.1 * (m as f32);
        }
        d_desc_g4.upload_async(&[g4], stream)?;
        d_tmp_down.memset_zero_async(0, 8 * dl * 4, stream)?;
        ptx.moe_grouped4_mxfp4_col_sparse_down_devcount(
            d_desc_g4.as_device_ptr(),
            d_mid_f32,
            d_mid_msk,
            d_tmp_down.as_device_ptr(),
            d_nd.as_device_ptr(),
            1,
            2,
            dl,
            fe,
            stream,
        )?;
        let mut got_g4 = vec![0.0f32; 8 * dl];
        d_tmp_down.download_at_async(0, &mut got_g4, stream)?;
        stream.synchronize()?;
        let mut ref_g4 = vec![0.0f32; 8 * dl];
        for m in 0..4 {
            let mut row = vec![0.0f32; dl];
            let _ = cm_dn.sparse_matvec_into(&mid_host[m * fe..(m + 1) * fe], &mut row)?;
            let dst_slot = (g4.tok_ids[m] as usize) * 2 + (g4.slot_ids[m] as usize);
            for i in 0..dl {
                ref_g4[dst_slot * dl + i] = row[i] * g4.weights[m];
            }
        }
        check_sparse_vec(
            &format!("wave_a12_g4_col_sparse_down_devcount[z={zero_pct}]"),
            &got_g4,
            &ref_g4,
            zero_pct,
            1e-4,
        )?;

        let mut g8 = NcMoeGroup8Desc::default();
        g8.up_ptr = d_up_soa.as_device_ptr();
        g8.down_ptr = d_dn_col.as_device_ptr();
        g8.m_cnt = 7;
        g8.mid_base = 0;
        for m in 0..7 {
            g8.tok_ids[m] = m as i32;
            g8.slot_ids[m] = (m & 1) as i32;
            g8.weights[m] = 0.2 + 0.08 * (m as f32);
        }
        d_desc_g8.upload_async(&[g8], stream)?;
        d_tmp_down.memset_zero_async(0, 14 * dl * 4, stream)?;
        ptx.moe_grouped8_mxfp4_col_sparse_down_devcount(
            d_desc_g8.as_device_ptr(),
            d_mid_f32,
            d_mid_msk,
            d_tmp_down.as_device_ptr(),
            d_nd.as_device_ptr(),
            1,
            2,
            dl,
            fe,
            stream,
        )?;
        let mut got_g8 = vec![0.0f32; 14 * dl];
        d_tmp_down.download_at_async(0, &mut got_g8, stream)?;
        stream.synchronize()?;
        let mut ref_g8 = vec![0.0f32; 14 * dl];
        for m in 0..7 {
            let mut row = vec![0.0f32; dl];
            let _ = cm_dn.sparse_matvec_into(&mid_host[m * fe..(m + 1) * fe], &mut row)?;
            let dst_slot = (g8.tok_ids[m] as usize) * 2 + (g8.slot_ids[m] as usize);
            for i in 0..dl {
                ref_g8[dst_slot * dl + i] = row[i] * g8.weights[m];
            }
        }
        check_sparse_vec(
            &format!("wave_a12_g8_col_sparse_down_devcount[z={zero_pct}]"),
            &got_g8,
            &ref_g8,
            zero_pct,
            1e-4,
        )?;
    }

    let z_m8 = rng.vec_f32(8 * dl, 0.5);
    let d_z = ctx.alloc_bytes(8 * dl * 4)?;
    let d_z_q8 = ctx.alloc_bytes(8 * (dl / 32) * NC_BLOCK_Q8_1_BYTES)?;
    d_z.upload_async(&z_m8, stream)?;
    ptx.quantize_q8_1(d_z.as_device_ptr(), d_z_q8.as_device_ptr(), 8, dl, stream)?;
    let up_r4_mat = Mxfp4R4Matrix::from_row_major(&up_raw, fe, dl)?;

    let mut g8_q8 = NcMoeGroup8Desc::default();
    g8_q8.up_ptr = d_up_soa.as_device_ptr();
    g8_q8.down_ptr = d_dn_col.as_device_ptr();
    g8_q8.m_cnt = 6;
    g8_q8.mid_base = 0;
    for m in 0..6 {
        g8_q8.tok_ids[m] = m as i32;
        g8_q8.slot_ids[m] = 0;
        g8_q8.weights[m] = 0.5;
    }
    d_desc_g8.upload_async(&[g8_q8], stream)?;
    let d_mid_q8 = ctx.alloc_bytes(8 * nb_fe * NC_BLOCK_Q8_1_BYTES)?;
    ptx.moe_grouped8_mxfp4_up_relu2_q8(
        d_desc_g8.as_device_ptr(),
        d_z_q8.as_device_ptr(),
        d_mid_q8.as_device_ptr(),
        1,
        fe,
        dl,
        NEMOCHONK_RELU2_TANH_CLAMP,
        true,
        stream,
    )?;
    d_tmp_down.memset_zero_async(0, 6 * dl * 4, stream)?;
    ptx.moe_grouped8_mxfp4_col_down_q8_det(
        d_desc_g8.as_device_ptr(),
        d_mid_q8.as_device_ptr(),
        d_tmp_down.as_device_ptr(),
        1,
        1,
        dl,
        fe,
        stream,
    )?;
    let mut got_g8_q8 = vec![0.0f32; 6 * dl];
    d_tmp_down.download_at_async(0, &mut got_g8_q8, stream)?;
    ptx.moe_grouped8_mxfp4_up_relu2_sparse(
        d_desc_g8.as_device_ptr(),
        d_z_q8.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        1,
        fe,
        dl,
        NEMOCHONK_RELU2_TANH_CLAMP,
        true,
        stream,
    )?;
    d_tmp_down.memset_zero_async(0, 6 * dl * 4, stream)?;
    ptx.moe_grouped8_mxfp4_col_sparse_down(
        d_desc_g8.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        d_tmp_down.as_device_ptr(),
        1,
        1,
        dl,
        fe,
        stream,
    )?;
    let mut got_g8_sp = vec![0.0f32; 6 * dl];
    d_tmp_down.download_at_async(0, &mut got_g8_sp, stream)?;
    stream.synchronize()?;

    let mut d1_chain = NcMoeTopKDesc::default();
    d1_chain.n_hits = 1;
    d1_chain.up_ptrs[0] = d_up_soa.as_device_ptr();
    d1_chain.down_ptrs[0] = d_dn_col.as_device_ptr();
    d1_chain.weights[0] = 0.5;
    d_desc_m1.upload_async(&[d1_chain], stream)?;
    ptx.moe_topk_mxfp4_up_relu2_sparse(
        d_desc_m1.as_device_ptr(),
        d_z_q8.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        1,
        fe,
        dl,
        NEMOCHONK_RELU2_TANH_CLAMP,
        true,
        stream,
    )?;
    ptx.moe_topk_mxfp4_col_sparse_down(
        d_desc_m1.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        d_tmp_down.as_device_ptr(),
        1,
        dl,
        fe,
        stream,
    )?;
    let mut got_m1_soa_chain = vec![0.0f32; dl];
    d_tmp_down.download_at_async(0, &mut got_m1_soa_chain, stream)?;
    d1_chain.up_ptrs[0] = d_up_raw.as_device_ptr();
    d_desc_m1.upload_async(&[d1_chain], stream)?;
    ptx.moe_topk_mxfp4_up_relu2_sparse(
        d_desc_m1.as_device_ptr(),
        d_z_q8.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        1,
        fe,
        dl,
        NEMOCHONK_RELU2_TANH_CLAMP,
        false,
        stream,
    )?;
    ptx.moe_topk_mxfp4_col_sparse_down(
        d_desc_m1.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        d_tmp_down.as_device_ptr(),
        1,
        dl,
        fe,
        stream,
    )?;
    let mut got_m1_raw_chain = vec![0.0f32; dl];
    d_tmp_down.download_at_async(0, &mut got_m1_raw_chain, stream)?;

    let mut g4_chain = NcMoeGroup4Desc::default();
    g4_chain.up_ptr = d_up_soa.as_device_ptr();
    g4_chain.down_ptr = d_dn_col.as_device_ptr();
    g4_chain.m_cnt = 4;
    g4_chain.mid_base = 0;
    for m in 0..4 {
        g4_chain.tok_ids[m] = m as i32;
        g4_chain.slot_ids[m] = 0;
        g4_chain.weights[m] = 0.5;
    }
    d_desc_g4.upload_async(&[g4_chain], stream)?;
    ptx.moe_grouped4_mxfp4_up_relu2_sparse_devcount(
        d_desc_g4.as_device_ptr(),
        d_z_q8.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        d_nd.as_device_ptr(),
        1,
        fe,
        dl,
        NEMOCHONK_RELU2_TANH_CLAMP,
        true,
        stream,
    )?;
    d_tmp_down.memset_zero_async(0, 4 * dl * 4, stream)?;
    ptx.moe_grouped4_mxfp4_col_sparse_down(
        d_desc_g4.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        d_tmp_down.as_device_ptr(),
        1,
        1,
        dl,
        fe,
        stream,
    )?;
    let mut got_g4_soa_chain = vec![0.0f32; 4 * dl];
    d_tmp_down.download_at_async(0, &mut got_g4_soa_chain, stream)?;
    g4_chain.up_ptr = d_up_raw.as_device_ptr();
    d_desc_g4.upload_async(&[g4_chain], stream)?;
    ptx.moe_grouped4_mxfp4_up_relu2_sparse(
        d_desc_g4.as_device_ptr(),
        d_z_q8.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        1,
        fe,
        dl,
        NEMOCHONK_RELU2_TANH_CLAMP,
        false,
        stream,
    )?;
    d_tmp_down.memset_zero_async(0, 4 * dl * 4, stream)?;
    ptx.moe_grouped4_mxfp4_col_sparse_down_devcount(
        d_desc_g4.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        d_tmp_down.as_device_ptr(),
        d_nd.as_device_ptr(),
        1,
        1,
        dl,
        fe,
        stream,
    )?;
    let mut got_g4_raw_chain = vec![0.0f32; 4 * dl];
    d_tmp_down.download_at_async(0, &mut got_g4_raw_chain, stream)?;

    g8_q8.up_ptr = d_up_raw.as_device_ptr();
    d_desc_g8.upload_async(&[g8_q8], stream)?;
    ptx.moe_grouped8_mxfp4_up_relu2_sparse_devcount(
        d_desc_g8.as_device_ptr(),
        d_z_q8.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        d_nd.as_device_ptr(),
        1,
        fe,
        dl,
        NEMOCHONK_RELU2_TANH_CLAMP,
        false,
        stream,
    )?;
    d_tmp_down.memset_zero_async(0, 6 * dl * 4, stream)?;
    ptx.moe_grouped8_mxfp4_col_sparse_down_devcount(
        d_desc_g8.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        d_tmp_down.as_device_ptr(),
        d_nd.as_device_ptr(),
        1,
        1,
        dl,
        fe,
        stream,
    )?;
    let mut got_g8_raw_chain = vec![0.0f32; 6 * dl];
    d_tmp_down.download_at_async(0, &mut got_g8_raw_chain, stream)?;
    stream.synchronize()?;

    let mut ref_g8_chain = vec![0.0f32; 6 * dl];
    let mut z_q8_buf = vec![BlockQ8_1::default(); dl / 32];
    let mut mid_cpu = vec![0.0f32; fe];
    let mut dn_cpu = vec![0.0f32; dl];
    for m in 0..6 {
        quantize_row_q8_1_scalar(&z_m8[m * dl..(m + 1) * dl], &mut z_q8_buf)?;
        up_r4_mat.matvec_q8_1(&z_q8_buf, &mut mid_cpu)?;
        for v in &mut mid_cpu {
            *v = relu2_tanh_clamp_f32(*v, NEMOCHONK_RELU2_TANH_CLAMP);
        }
        let _ = cm_dn.sparse_matvec_into(&mid_cpu, &mut dn_cpu)?;
        for i in 0..dl {
            ref_g8_chain[m * dl + i] = dn_cpu[i] * 0.5;
        }
    }
    check_rel_l2("wave_a12_m1_soa_sparse_chain_vs_cpu", &got_m1_soa_chain, &ref_g8_chain[..dl], 3e-3)?;
    check_rel_l2("wave_a12_m1_raw_sparse_chain_vs_cpu", &got_m1_raw_chain, &ref_g8_chain[..dl], 3e-3)?;
    check_rel_l2("wave_a12_g4_soa_sparse_chain_vs_cpu", &got_g4_soa_chain, &ref_g8_chain[..4 * dl], 3e-3)?;
    check_rel_l2("wave_a12_g4_raw_sparse_chain_vs_cpu", &got_g4_raw_chain, &ref_g8_chain[..4 * dl], 3e-3)?;
    check_rel_l2("wave_a12_g8_soa_sparse_chain_vs_cpu", &got_g8_sp, &ref_g8_chain, 3e-3)?;
    check_rel_l2("wave_a12_g8_raw_sparse_chain_vs_cpu", &got_g8_raw_chain, &ref_g8_chain, 3e-3)?;
    check_rel_l2("wave_a12_g8_col_down_q8_det_vs_cpu", &got_g8_q8, &ref_g8_chain, 2e-2)?;

    let co_toks = [0i32, 2, 3, 5, 7];
    let co_wts = [0.6f32, 0.4, 0.5, 0.3, 0.7];
    let d_co_toks = ctx.alloc_bytes(co_toks.len() * 4)?;
    let d_co_wts = ctx.alloc_bytes(co_wts.len() * 4)?;
    let d_co_y = ctx.alloc_bytes(8 * dl * 4)?;
    d_co_toks.upload_async(&co_toks, stream)?;
    d_co_wts.upload_async(&co_wts, stream)?;
    let init_y = rng.vec_f32(8 * dl, 0.2);
    d_co_y.upload_async(&init_y, stream)?;
    ptx.moe_coexec_r4_up_relu2_sparse(
        d_up_r4.as_device_ptr(),
        d_z_q8.as_device_ptr(),
        d_co_toks.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        co_toks.len(),
        fe,
        dl,
        NEMOCHONK_RELU2_TANH_CLAMP,
        stream,
    )?;
    ptx.moe_coexec_col_sparse_down_det(
        d_dn_col.as_device_ptr(),
        d_mid_f32,
        d_mid_msk,
        d_co_wts.as_device_ptr(),
        d_co_toks.as_device_ptr(),
        d_co_y.as_device_ptr(),
        co_toks.len(),
        dl,
        fe,
        true,
        stream,
    )?;
    let mut got_co = vec![0.0f32; 8 * dl];
    d_co_y.download_async(&mut got_co, stream)?;
    stream.synchronize()?;
    let mut ref_co = init_y;
    for (idx, &t) in co_toks.iter().enumerate() {
        let tu = t as usize;
        quantize_row_q8_1_scalar(&z_m8[tu * dl..(tu + 1) * dl], &mut z_q8_buf)?;
        up_r4_mat.matvec_q8_1(&z_q8_buf, &mut mid_cpu)?;
        for v in &mut mid_cpu {
            *v = relu2_tanh_clamp_f32(*v, NEMOCHONK_RELU2_TANH_CLAMP);
        }
        let _ = cm_dn.sparse_matvec_into(&mid_cpu, &mut dn_cpu)?;
        for i in 0..dl {
            ref_co[tu * dl + i] += dn_cpu[i] * co_wts[idx];
        }
    }
    check_rel_l2("wave_a12_coexec_r4_col_sparse_down_add", &got_co, &ref_co, 3e-3)?;

    let g_d = 128usize;
    let g_h = 2usize;
    let g_dk = 64usize;
    let g_dv = 32usize;
    let g_r = 2usize;
    let g_dconv = 4usize;
    let g_inner = g_h * g_dv;
    let g_q = g_h * g_dk;
    let g_k = g_r * g_h * g_dk;
    let g_v = g_r * g_h * g_dv;
    let g_ch = g_q + g_k + g_v;
    let mut g_cfg = NemoChonkConfig::official_nano_95b();
    g_cfg.n_layer = 1;
    g_cfg.n_layer_nextn = 0;
    g_cfg.n_embd = g_d;
    g_cfg.ssm_group_count = g_h;
    g_cfg.ssm_time_step_rank = g_h;
    g_cfg.ssm_state_size = g_dk;
    g_cfg.ssm_inner_size = g_inner;
    g_cfg.ssm_num_householder = g_r;
    g_cfg.ssm_conv_kernel = g_dconv;
    g_cfg.ssm_decay_min = -20.0;
    g_cfg.n_head_kv_per_layer = vec![0];
    g_cfg.feed_forward_length = vec![0];
    g_cfg.expert_feed_forward_length = vec![0];
    let gw = GdpCpuWeights {
        attn_q: rng.bf16_matrix(g_q, g_d, 0.08),
        attn_k: rng.bf16_matrix(g_k, g_d, 0.08),
        attn_v: rng.bf16_matrix(g_v, g_d, 0.08),
        attn_output: rng.bf16_matrix(g_d, g_inner, 0.08),
        attn_gate: rng.bf16_matrix(g_inner, g_d, 0.08),
        ssm_conv1d: rng.vec_f32(g_dconv * g_ch, 0.15),
        ssm_alpha: rng.bf16_matrix(g_h, g_d, 0.08),
        ssm_beta: rng.bf16_matrix(g_r * g_h, g_d, 0.08),
        ssm_a: vec![-0.4, -0.6],
        ssm_dt_bias: vec![0.15, -0.05],
        ssm_norm: rng.vec_f32(g_inner, 0.5),
    };
    let mut g_cpu_st = GdpLayerState::new(g_h, g_dk, g_dv, g_dconv, g_ch)?;
    let d_gwq = ctx.alloc_bytes(gw.attn_q.raw.len())?;
    let d_gwk = ctx.alloc_bytes(gw.attn_k.raw.len())?;
    let d_gwv = ctx.alloc_bytes(gw.attn_v.raw.len())?;
    let d_gwo = ctx.alloc_bytes(gw.attn_output.raw.len())?;
    let d_gwg = ctx.alloc_bytes(gw.attn_gate.raw.len())?;
    let d_gwa = ctx.alloc_bytes(gw.ssm_alpha.raw.len())?;
    let d_gwb = ctx.alloc_bytes(gw.ssm_beta.raw.len())?;
    let d_gcw = ctx.alloc_bytes(gw.ssm_conv1d.len() * 4)?;
    let d_gsa = ctx.alloc_bytes(gw.ssm_a.len() * 4)?;
    let d_gdt = ctx.alloc_bytes(gw.ssm_dt_bias.len() * 4)?;
    let d_gsn = ctx.alloc_bytes(gw.ssm_norm.len() * 4)?;
    d_gwq.upload_async(&gw.attn_q.raw, stream)?;
    d_gwk.upload_async(&gw.attn_k.raw, stream)?;
    d_gwv.upload_async(&gw.attn_v.raw, stream)?;
    d_gwo.upload_async(&gw.attn_output.raw, stream)?;
    d_gwg.upload_async(&gw.attn_gate.raw, stream)?;
    d_gwa.upload_async(&gw.ssm_alpha.raw, stream)?;
    d_gwb.upload_async(&gw.ssm_beta.raw, stream)?;
    d_gcw.upload_async(&gw.ssm_conv1d, stream)?;
    d_gsa.upload_async(&gw.ssm_a, stream)?;
    d_gdt.upload_async(&gw.ssm_dt_bias, stream)?;
    d_gsn.upload_async(&gw.ssm_norm, stream)?;
    let d_gcst = ctx.alloc_bytes((g_dconv - 1) * g_ch * 4)?;
    let d_gsst = ctx.alloc_bytes(g_h * g_dv * g_dk * 4)?;
    d_gcst.memset_zero_async(0, d_gcst.bytes(), stream)?;
    d_gsst.memset_zero_async(0, d_gsst.bytes(), stream)?;
    let d_gx = ctx.alloc_bytes(g_d * 4)?;
    let d_gq = ctx.alloc_bytes(g_q * 4)?;
    let d_gk = ctx.alloc_bytes(g_k * 4)?;
    let d_gv = ctx.alloc_bytes(g_v * 4)?;
    let d_gmix = ctx.alloc_bytes(g_ch * 4)?;
    let d_ga = ctx.alloc_bytes(g_h * 4)?;
    let d_gb = ctx.alloc_bytes(g_r * g_h * 4)?;
    let d_gg = ctx.alloc_bytes(g_inner * 4)?;
    let d_ggo = ctx.alloc_bytes(g_inner * 4)?;
    let d_gout = ctx.alloc_bytes(g_d * 4)?;
    for step in 0..3usize {
        let x = rng.vec_f32(g_d, 0.35);
        let mut cpu_o = vec![0.0f32; g_d];
        gdp_step_cpu(&g_cfg, &gw, &mut g_cpu_st, &x, &mut cpu_o)?;
        d_gx.upload_async(&x, stream)?;
        ptx.gemv_bf16(d_gwq.as_device_ptr(), d_gx.as_device_ptr(), d_gq.as_device_ptr(), 1, g_q, g_d, stream)?;
        ptx.gemv_bf16(d_gwk.as_device_ptr(), d_gx.as_device_ptr(), d_gk.as_device_ptr(), 1, g_k, g_d, stream)?;
        ptx.gemv_bf16(d_gwv.as_device_ptr(), d_gx.as_device_ptr(), d_gv.as_device_ptr(), 1, g_v, g_d, stream)?;
        ptx.gemv_bf16(d_gwa.as_device_ptr(), d_gx.as_device_ptr(), d_ga.as_device_ptr(), 1, g_h, g_d, stream)?;
        ptx.gemv_bf16(d_gwb.as_device_ptr(), d_gx.as_device_ptr(), d_gb.as_device_ptr(), 1, g_r * g_h, g_d, stream)?;
        ptx.gemv_bf16(d_gwg.as_device_ptr(), d_gx.as_device_ptr(), d_gg.as_device_ptr(), 1, g_inner, g_d, stream)?;
        ptx.gdp_conv1d_silu(
            d_gq.as_device_ptr(),
            d_gk.as_device_ptr(),
            d_gv.as_device_ptr(),
            d_gcw.as_device_ptr(),
            d_gcst.as_device_ptr(),
            d_gmix.as_device_ptr(),
            0,
            1,
            1,
            g_q,
            g_k,
            g_v,
            stream,
        )?;
        ptx.gdp_step_fused(
            d_gmix.as_device_ptr(),
            d_ga.as_device_ptr(),
            d_gb.as_device_ptr(),
            d_gdt.as_device_ptr(),
            d_gsa.as_device_ptr(),
            d_gg.as_device_ptr(),
            d_gsn.as_device_ptr(),
            d_gsst.as_device_ptr(),
            d_ggo.as_device_ptr(),
            0,
            1,
            1,
            g_h,
            g_dk,
            g_dv,
            g_r,
            g_cfg.ssm_decay_min,
            NEMOCHONK_DEFAULT_L2_EPS,
            g_cfg.rms_eps,
            stream,
        )?;
        ptx.gemv_bf16(d_gwo.as_device_ptr(), d_ggo.as_device_ptr(), d_gout.as_device_ptr(), 1, g_d, g_inner, stream)?;
        let mut gpu_o = vec![0.0f32; g_d];
        d_gout.download_async(&mut gpu_o, stream)?;
        stream.synchronize()?;
        check_rel_l2(&format!("wave_a12_gdp_generic_inv_dv[step={step}]"), &gpu_o, &cpu_o, 5e-4)?;
    }

    Ok(())
}

fn test_wave_a12_legacy_ab_toggle() -> Result<(), String> {
    let cpu_model = build_synthetic_e2e_model()?;
    let legacy_cfg = NemoChonkRuntimeConfig {
        deterministic: true,
        vcache_max_swaps: 0,
        cpu_threads: 2,
        max_context: 64,
        max_slots: 2,
        mtp_draft_depth: 0,
        kv_quant: NemoChonkKvQuant::F16,
        use_cuda_graphs: false,
        sparse_wdown: false,
        ..NemoChonkRuntimeConfig::default()
    };
    let sparse_cfg = NemoChonkRuntimeConfig {
        sparse_wdown: true,
        ..legacy_cfg.clone()
    };
    let mut legacy_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, legacy_cfg)?;
    let mut sparse_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, sparse_cfg)?;
    let _ = legacy_rt.set_vcache_swaps_frozen(true);
    let _ = sparse_rt.set_vcache_swaps_frozen(true);
    let mut cpu_st = NemoChonkState::new(&cpu_model.cfg, 64)?;
    for (step, &tok) in [3u32, 11, 29, 7].iter().enumerate() {
        let cpu_res = forward_token_cpu_with_opts(
            &cpu_model,
            &mut cpu_st,
            tok,
            CpuMoePrecision::ExactF32,
            None,
        )?;
        let leg_res = legacy_rt.forward_token_with_trace(0, tok, false)?;
        let sp_res = sparse_rt.forward_token_with_trace(0, tok, false)?;
        check_rel_l2(
            &format!("wave_a12_ab_legacy_vs_cpu[step={step}]"),
            &leg_res.logits,
            &cpu_res.logits,
            2.5e-2,
        )?;
        check_rel_l2(
            &format!("wave_a12_ab_sparse_vs_cpu[step={step}]"),
            &sp_res.logits,
            &cpu_res.logits,
            2.5e-2,
        )?;
        check_rel_l2(
            &format!("wave_a12_ab_sparse_vs_legacy[step={step}]"),
            &sp_res.logits,
            &leg_res.logits,
            2.5e-2,
        )?;
    }
    Ok(())
}

fn test_wave_a13a_greedy_argmax_kernel(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    stream: &CudaStream,
) -> Result<(), String> {
    if !sparse_wdown_enabled_for_matrix(true, WDownMatrixKind::RoutedExpertMxfp4, GgmlType::MXFP4, 256, 128)
        || sparse_wdown_enabled_for_matrix(false, WDownMatrixKind::RoutedExpertMxfp4, GgmlType::MXFP4, 256, 128)
        || sparse_wdown_enabled_for_matrix(true, WDownMatrixKind::SharedExpert, GgmlType::Q8_0, 256, 128)
        || sparse_wdown_enabled_for_matrix(true, WDownMatrixKind::SharedExpert, GgmlType::MXFP4, 256, 128)
        || sparse_wdown_enabled_for_matrix(true, WDownMatrixKind::DenseFfn, GgmlType::Q8_0, 256, 128)
        || sparse_wdown_enabled_for_matrix(true, WDownMatrixKind::DenseFfn, GgmlType::BF16, 256, 128)
    {
        return Err("wave_a13a sparse_wdown_enabled_for_matrix violated routed-MXFP4-only contract".to_string());
    }
    if !greedy_argmax_readout_eligible(true, 0.0, 0, false, false)
        || !greedy_argmax_readout_eligible(true, 0.7, 1, false, false)
        || greedy_argmax_readout_eligible(false, 0.0, 0, false, false)
        || greedy_argmax_readout_eligible(true, 0.7, 40, false, false)
        || greedy_argmax_readout_eligible(true, 0.0, 0, true, false)
        || greedy_argmax_readout_eligible(true, 0.0, 0, false, true)
    {
        return Err("wave_a13a greedy_argmax_readout_eligible contract failed".to_string());
    }

    let vocab = 4096usize;
    let n_blocks = vocab.div_ceil(2048).clamp(1, 64);
    let mut rng = Lcg(0xA13A_4B01_CAFE_BABEu64);
    for m in [1usize, 4usize] {
        let mut h_logits = rng.vec_f32(m * vocab, 4.0);
        h_logits[17] = 10.0;
        h_logits[2049] = 10.0;
        h_logits[3] = f32::NAN;
        if m == 4 {
            h_logits[vocab + 4095] = 12.5;
            h_logits[2 * vocab + 1024] = 11.25;
            h_logits[2 * vocab + 3072] = 11.25;
            h_logits[3 * vocab] = 9.75;
        }
        let d_logits = ctx.alloc_bytes(h_logits.len() * 4)?;
        let d_pv = ctx.alloc_bytes(m * n_blocks * 4)?;
        let d_pi = ctx.alloc_bytes(m * n_blocks * 4)?;
        let d_out = ctx.alloc_bytes(m * 4)?;
        d_logits.upload_async(&h_logits, stream)?;
        ptx.argmax_logits(
            d_logits.as_device_ptr(),
            d_pv.as_device_ptr(),
            d_pi.as_device_ptr(),
            d_out.as_device_ptr(),
            0,
            m,
            vocab,
            n_blocks,
            stream,
        )?;
        let mut h_out = vec![-1i32; m];
        d_out.download_async(&mut h_out, stream)?;
        stream.synchronize()?;
        for r in 0..m {
            let row = &h_logits[r * vocab..(r + 1) * vocab];
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if !v.is_nan() && (v > best_v || (v == best_v && i < best_i)) {
                    best_v = v;
                    best_i = i;
                }
            }
            if h_out[r] != best_i as i32 {
                return Err(format!(
                    "wave_a13a argmax_logits M={m} row={r}: got {} != expected {best_i}",
                    h_out[r]
                ));
            }
        }
    }
    Ok(())
}

fn test_wave_a13a_greedy_argmax_e2e() -> Result<(), String> {
    let cpu_model = build_synthetic_e2e_model()?;
    let full_cfg = NemoChonkRuntimeConfig {
        deterministic: true,
        vcache_max_swaps: 0,
        cpu_threads: 2,
        max_context: 64,
        max_slots: 1,
        mtp_draft_depth: 3,
        kv_quant: NemoChonkKvQuant::F16,
        use_cuda_graphs: false,
        gpu_greedy_argmax: false,
        ..NemoChonkRuntimeConfig::default()
    };
    let fast_cfg = NemoChonkRuntimeConfig {
        gpu_greedy_argmax: true,
        ..full_cfg.clone()
    };
    let mut full_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, full_cfg)?;
    let mut fast_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, fast_cfg)?;
    let _ = full_rt.set_vcache_swaps_frozen(true);
    let _ = fast_rt.set_vcache_swaps_frozen(true);
    let prompt = [3i32, 11, 29, 7];

    let full_d0 = full_rt.generate_greedy_mtp(0, &prompt, 6, false, 0)?;
    let fast_d0 = fast_rt.generate_greedy_mtp(0, &prompt, 6, false, 0)?;
    if full_d0.output_ids != fast_d0.output_ids {
        return Err(format!(
            "wave_a13a greedy argmax E2E d0 mismatch: full={:?} vs fast={:?}",
            full_d0.output_ids, fast_d0.output_ids
        ));
    }

    full_rt.reset_slot(0)?;
    fast_rt.reset_slot(0)?;
    let full_d3 = full_rt.generate_greedy_mtp(0, &prompt, 6, true, 3)?;
    let fast_d3 = fast_rt.generate_greedy_mtp(0, &prompt, 6, true, 3)?;
    if full_d3.output_ids != fast_d3.output_ids {
        return Err(format!(
            "wave_a13a greedy argmax E2E mtp3 mismatch: full={:?} vs fast={:?}",
            full_d3.output_ids, fast_d3.output_ids
        ));
    }
    Ok(())
}

pub fn run_kernel_self_test(device_id: i32) -> Result<(), String> {
    validate_smem_caps()?;
    let info = {
        let ctx = CudaContext::new(device_id)?;
        let info = ctx.device_info(device_id)?;
        let ptx = NemoChonkPtx::load(&ctx)?;
        let cublas = CublasHandle::new()?;
        let stream = ctx.new_stream()?;

        test_norms_and_wide_res(&ctx, &ptx, &stream)?;
        test_gdp_fused_r3(&ctx, &ptx, &stream)?;
        test_mqa_dsa_sparse(&ctx, &ptx, &stream)?;
        test_moe_router_and_mxfp4_soa16(&ctx, &ptx, &stream)?;
        test_batched_kernels_vs_m1(&ctx, &ptx, &stream)?;
        test_gemv_k3072_vs_cpu_f64(&ctx, &ptx, &stream)?;
        test_cublas_tc_split2_m32(&ctx, &ptx, &stream)?;
        test_lora_r8_kernels(&ctx, &ptx, &stream)?;
        test_wave_a4_q4_k_and_shortlist(&ctx, &ptx, &cublas, &stream)?;
        test_wave_a4_router_grouped4_coexec_span(&ctx, &ptx, &cublas, &stream)?;
        test_wave_a9_engram_gate_inject(&ctx, &ptx, &stream)?;
        test_wave_a9_compact_logits_z(&ctx, &ptx, &stream)?;
        test_wave_a9_steer_moe_router(&ctx, &ptx, &stream)?;
        test_wave_a10_hist1024(&ctx, &ptx, &stream)?;
        test_wave_a12_sparse_wdown(&ctx, &ptx, &cublas, &stream)?;
        test_wave_a13a_greedy_argmax_kernel(&ctx, &ptx, &stream)?;
        stream.synchronize()?;
        info
    };
    test_synthetic_e2e_gpu_vs_cpu()?;
    test_synthetic_e2e_lora_gpu_vs_cpu()?;
    test_layer_major_span_vs_chunk()?;
    test_whole_graph_vs_eager()?;
    test_wave_a12_legacy_ab_toggle()?;
    test_wave_a13a_greedy_argmax_e2e()?;

    println!(
        "NEMOCHONK_KERNEL_SELF_TEST_OK device={} cc={}.{} sms={} checks=norms_hc+gdp_r3+mqa_dsa+moe_soa16+batched_kernels_m6_m9+gemv_k3072_f64+cublas_tc_split2_m32+lora_r8+wave_a4_q4k_shortlist_cache_prior_grouped4_coexec_span+wave_a9_engram_gate_inject+wave_a9_compact_logits_z+wave_a9_steer_moe_router+wave_a10_hist1024+wave_a12_sparse_wdown+wave_a13a_greedy_argmax_4b+e2e_gpu_cpu+e2e_lora_mixed_c2+batched_prefill_m6_m20+fastq8_hybrid_m9_m20+multislot_c2+mtp_spec_verify+layer_major_span_vs_chunk+whole_graph_vs_eager+wave_a12_ab_toggle+wave_a13a_greedy_argmax_e2e",
        info.name, info.cc_major, info.cc_minor, info.sms
    );
    Ok(())
}
