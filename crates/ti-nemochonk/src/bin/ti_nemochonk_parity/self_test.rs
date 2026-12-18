use ti_cuda::{CudaContext, CudaStream};
use ti_format::gguf::GgmlType;
use ti_nemochonk::config::{
    ExpertGatingFunc, NemoChonkConfig, NemoChonkKvQuant, NemoChonkRuntimeConfig,
    NemoChonkTensorMap, RouterBiasSpace, NEMOCHONK_DEFAULT_L2_EPS, NEMOCHONK_RELU2_TANH_CLAMP,
};
use ti_nemochonk::cpu_moe::{route_nemochonk_topk_vec, CpuMoePrecision};
use ti_nemochonk::forward_cpu::{
    forward_token_cpu_with_opts, gdp_step_cpu, mqa_dsa_step_cpu, wide_residual_read,
    wide_residual_write, CpuFfnWeights, CpuMixerWeights, GdpCpuWeights, LatentMoeCpuWeights,
    MqaDsaCpuWeights, MtpCpuWeights, NemoChonkCpuModel, RawWeightMatrix, RoutedExpertsStorage,
    TrunkCpuLayer, WideResFfnWeights,
};
use ti_nemochonk::ptx::{
    validate_smem_caps, NcMoeTopKDesc, NemoChonkPtx, NC_BLOCK_Q8_1_BYTES,
};
use ti_nemochonk::quants::{
    f32_to_bf16, layernorm_f32, quantize_row_q8_1_scalar, relu2_tanh_clamp_f32, rmsnorm_f32,
    BLOCK_MXFP4_BYTES, QK_MXFP4,
};
use ti_nemochonk::repack_r4::{
    col_major_mxfp4_bytes, r4_matrix_bytes, ColMajorMxfp4WDown, Mxfp4R4Matrix, NemochonkCpuArena,
};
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

fn build_synthetic_e2e_model() -> Result<NemoChonkCpuModel, String> {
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
    })
}

fn test_synthetic_e2e_gpu_vs_cpu() -> Result<(), String> {
    let cpu_model = build_synthetic_e2e_model()?;
    let rt_cfg = NemoChonkRuntimeConfig {
        deterministic: true,
        cpu_threads: 2,
        max_context: 64,
        max_slots: 1,
        mtp_draft_depth: 3,
        kv_quant: NemoChonkKvQuant::F16,
        ..NemoChonkRuntimeConfig::default()
    };

    let mut gpu_rt = NemoChonkRuntime::from_cpu_model_gpu(&cpu_model, rt_cfg.clone())?;
    let mut cpu_st = NemoChonkState::new(&cpu_model.cfg, 64)?;
    let prompt = [1i32, 7, 42, 13, 99, 5];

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
    }

    let base_run = gpu_rt.generate_greedy_mtp(0, &prompt, 8, false, 0)?;
    let mtp_run = gpu_rt.generate_greedy_mtp(0, &prompt, 8, true, 3)?;
    if base_run.output_ids != mtp_run.output_ids {
        return Err(format!(
            "GPU MTP greedy invariance FAILED: base={:?} vs mtp={:?}",
            base_run.output_ids, mtp_run.output_ids
        ));
    }
    Ok(())
}

pub fn run_kernel_self_test(device_id: i32) -> Result<(), String> {
    validate_smem_caps()?;
    let ctx = CudaContext::new(device_id)?;
    let info = ctx.device_info(device_id)?;
    let ptx = NemoChonkPtx::load(&ctx)?;
    let stream = ctx.new_stream()?;

    test_norms_and_wide_res(&ctx, &ptx, &stream)?;
    test_gdp_fused_r3(&ctx, &ptx, &stream)?;
    test_mqa_dsa_sparse(&ctx, &ptx, &stream)?;
    test_moe_router_and_mxfp4_soa16(&ctx, &ptx, &stream)?;
    test_synthetic_e2e_gpu_vs_cpu()?;

    println!(
        "NEMOCHONK_KERNEL_SELF_TEST_OK device={} cc={}.{} sms={} checks=norms_hc+gdp_r3+mqa_dsa+moe_soa16+e2e_gpu_cpu+mtp_invariance",
        info.name, info.cc_major, info.cc_minor, info.sms
    );
    Ok(())
}
