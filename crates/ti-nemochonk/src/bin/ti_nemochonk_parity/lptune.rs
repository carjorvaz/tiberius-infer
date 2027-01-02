use std::path::Path;
use std::time::Instant;

use ti_format::gguf::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION};
use ti_format::lora::LoraAdapter;
use ti_moe::dual_reality::{
    apply_dual_reality_logits, evaluate_official_gate, DualRealityConfig, DualRealityGateDecision,
};
use ti_moe::gdp_steer::{
    CompiledGdpPrompt, GdpStateDelta, GdpStateGeometry, GDP_STATE_FLAG_HAS_LAST_H,
};
use ti_moe::vcache_policy::{
    compute_entropy_zipf_slot_allocation, compute_global_slot_allocation,
    evaluate_static_profile_hit_rate, layer_routing_entropy_nats, VcacheMode,
};
use ti_nemochonk::config::{NemoChonkConfig, NemoChonkRuntimeConfig};
use ti_nemochonk::runtime::NemoChonkRuntime;

use crate::self_test::build_synthetic_e2e_model;

fn cosine_sim_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 0.0 {
        dot / denom
    } else {
        0.0
    }
}

fn rel_l2_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        diff_sq += d * d;
        ref_sq += (y as f64) * (y as f64);
    }
    if ref_sq > 0.0 {
        (diff_sq / ref_sq).sqrt()
    } else {
        diff_sq.sqrt()
    }
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > m {
            m = d;
        }
    }
    m
}

fn kl_div_logits_f64(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let max_p = p_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let max_q = q_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let zp: f64 = p_logits.iter().map(|&v| ((v as f64) - max_p).exp()).sum();
    let zq: f64 = q_logits.iter().map(|&v| ((v as f64) - max_q).exp()).sum();
    let lp = zp.ln();
    let lq = zq.ln();
    let mut kl = 0.0f64;
    for (&vp, &vq) in p_logits.iter().zip(q_logits.iter()) {
        let log_p = (vp as f64) - max_p - lp;
        let log_q = (vq as f64) - max_q - lq;
        let p = log_p.exp();
        if p > 1e-30 {
            kl += p * (log_p - log_q);
        }
    }
    kl.max(0.0)
}

fn argmax_idx(v: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn pad_to_align(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0u8);
    }
}

fn build_synthetic_rank3_heretic_lora(cfg: &NemoChonkConfig) -> Result<LoraAdapter, String> {
    let rank = 3usize;
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_val = |scale: f32| -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 2.0 * scale
    };
    let mut tensors: Vec<(String, [u64; 2], Vec<u8>)> = Vec::with_capacity(cfg.n_layer * 2);
    for il in 0..cfg.n_layer {
        let in_dim = if cfg.is_gdp_layer(il) {
            cfg.ssm_inner_size
        } else {
            cfg.n_head.saturating_mul(cfg.value_head_dim)
        };
        let out_dim = cfg.n_embd;
        let mut a_bytes = Vec::with_capacity(rank * in_dim * 4);
        for _ in 0..(rank * in_dim) {
            a_bytes.extend_from_slice(&next_val(0.25).to_le_bytes());
        }
        let mut b_bytes = Vec::with_capacity(out_dim * rank * 4);
        for _ in 0..(out_dim * rank) {
            b_bytes.extend_from_slice(&next_val(0.25).to_le_bytes());
        }
        tensors.push((
            format!("blk.{il}.attn_output.weight.lora_a"),
            [in_dim as u64, rank as u64],
            a_bytes,
        ));
        tensors.push((
            format!("blk.{il}.attn_output.weight.lora_b"),
            [rank as u64, out_dim as u64],
            b_bytes,
        ));
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());

    push_gguf_str(&mut buf, "general.type");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(&mut buf, "adapter");

    push_gguf_str(&mut buf, "adapter.type");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(&mut buf, "lora");

    push_gguf_str(&mut buf, "adapter.lora.alpha");
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&3.0f32.to_le_bytes());

    let align = GGUF_DEFAULT_ALIGNMENT;
    let mut rel_off = 0usize;
    for (name, dims, data) in &tensors {
        push_gguf_str(&mut buf, name);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&dims[0].to_le_bytes());
        buf.extend_from_slice(&dims[1].to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
        let rem = data.len() % align;
        let padded = if rem == 0 {
            data.len()
        } else {
            data.len() + (align - rem)
        };
        rel_off = rel_off.saturating_add(padded);
    }
    pad_to_align(&mut buf, align);
    for (_, _, data) in &tensors {
        buf.extend_from_slice(data);
        pad_to_align(&mut buf, align);
    }
    LoraAdapter::from_bytes(&buf)
}

fn bench_nano_95b_real_gdp_geometry() -> Result<(), String> {
    let cfg = NemoChonkConfig::official_nano_95b();
    let geom = GdpStateGeometry {
        n_gdp_layers: cfg.n_gdp_layers() as u32,
        n_heads: cfg.ssm_group_count as u32,
        k_dim: cfg.ssm_state_size as u32,
        v_dim: cfg.gdp_v_head_dim() as u32,
        d_conv: cfg.ssm_conv_kernel as u32,
        conv_channels: cfg.gdp_conv_channels() as u32,
        hidden_dim: cfg.n_embd as u32,
        n_mqa_layers: cfg.n_mqa_dsa_layers() as u32,
        mqa_k_row_bytes: ((cfg.head_dim / 32) * 34) as u32,
        mqa_v_row_bytes: ((cfg.value_head_dim / 32) * 34) as u32,
        mqa_idx_row_bytes: ((cfg.indexer_head_dim / 32) * 34) as u32,
        kv_quant_tag: 2u32,
    };
    geom.validate()?;
    let nl = geom.n_gdp_layers as usize;
    let conv_len = geom.conv_len_per_layer()?;
    let s_len = geom.s_len_per_layer()?;
    let gdp_bytes = geom.gdp_payload_bytes()?;

    let mut base_conv = Vec::with_capacity(nl);
    let mut base_s = Vec::with_capacity(nl);
    let mut tgt_conv = Vec::with_capacity(nl);
    let mut tgt_s = Vec::with_capacity(nl);
    for il in 0..nl {
        let f_base = ((il + 1) as f32) * 1e-3;
        let f_tgt = ((il + 1) as f32) * 1.35e-3;
        base_conv.push(vec![f_base; conv_len]);
        base_s.push(vec![f_base; s_len]);
        tgt_conv.push(vec![f_tgt; conv_len]);
        tgt_s.push(vec![f_tgt; s_len]);
    }
    let prompt_base = CompiledGdpPrompt {
        geometry: geom,
        flags: GDP_STATE_FLAG_HAS_LAST_H,
        adapter_key: 0,
        config_hash64: 0x0095_b260_1234_5678,
        prefix_tokens: vec![1, 42, 100, 200],
        conv_states: base_conv,
        s_states: base_s,
        last_h_final: vec![0.01f32; cfg.n_embd],
        mqa_k: Vec::new(),
        mqa_v: Vec::new(),
        mqa_idx_k: Vec::new(),
    };
    let prompt_tgt = CompiledGdpPrompt {
        geometry: geom,
        flags: GDP_STATE_FLAG_HAS_LAST_H,
        adapter_key: 1,
        config_hash64: 0x0095_b260_1234_5678,
        prefix_tokens: vec![1, 42, 100, 200],
        conv_states: tgt_conv,
        s_states: tgt_s,
        last_h_final: vec![0.02f32; cfg.n_embd],
        mqa_k: Vec::new(),
        mqa_v: Vec::new(),
        mqa_idx_k: Vec::new(),
    };

    let t_enc = Instant::now();
    let encoded = prompt_base.encode_bytes()?;
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    let t_dec = Instant::now();
    let decoded = CompiledGdpPrompt::decode_bytes(&encoded)?;
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    if decoded != prompt_base {
        return Err("Nano-95B TIGDPST1 encode/decode mismatch".to_string());
    }

    let delta = GdpStateDelta::from_contrast(&prompt_tgt, &prompt_base, false, None)?;
    let delta_enc = delta.encode_bytes()?;
    let delta_dec = GdpStateDelta::decode_bytes(&delta_enc)?;
    if delta_dec != delta {
        return Err("Nano-95B TIGDPST1 delta encode/decode mismatch".to_string());
    }

    let mut work_conv = Vec::new();
    let mut work_s: Vec<Vec<f32>> = (0..nl).map(|_| vec![0.0f32; s_len]).collect();
    let _ = delta.apply_in_place(&mut work_conv, &mut work_s, 1.0)?;
    let mut single_us = Vec::with_capacity(11);
    for _ in 0..11 {
        let t0 = Instant::now();
        let _ = delta.apply_in_place(&mut work_conv, &mut work_s, 0.25)?;
        single_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    single_us.sort_by(|a, b| a.total_cmp(b));
    let med_single_ms = single_us[single_us.len() / 2] / 1000.0;

    let mut mt_us = Vec::with_capacity(11);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(nl)
        .min(8);
    let delta_s_ref = &delta.delta_s;
    let weights_ref = &delta.layer_weights;
    for _ in 0..11 {
        let t0 = Instant::now();
        let chunk_sz = nl.div_ceil(n_threads);
        std::thread::scope(|sc| {
            for (tid, dst_chunk) in work_s.chunks_mut(chunk_sz).enumerate() {
                let start_l = tid * chunk_sz;
                sc.spawn(move || {
                    for (off, dst_row) in dst_chunk.iter_mut().enumerate() {
                        let il = start_l + off;
                        let scale = 0.25f32 * weights_ref[il];
                        let src_row = &delta_s_ref[il];
                        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                            *d += scale * s;
                        }
                    }
                });
            }
        });
        mt_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    mt_us.sort_by(|a, b| a.total_cmp(b));
    let med_mt_ms = mt_us[mt_us.len() / 2] / 1000.0;

    println!(
        "LPTUNE_NANO95B_GEOM layers={nl} s_mib={:.3} conv_mib={:.3} total_gdp_mib={:.3} wire_bytes={} encode_ms={:.3} decode_ms={:.3} delta_wire_bytes={} inject_1t_ms={:.3} inject_{n_threads}t_ms={:.3}",
        ((nl * s_len * 4) as f64) / (1024.0 * 1024.0),
        ((nl * conv_len * 4) as f64) / (1024.0 * 1024.0),
        (gdp_bytes as f64) / (1024.0 * 1024.0),
        encoded.len(),
        enc_ms,
        dec_ms,
        delta_enc.len(),
        med_single_ms,
        med_mt_ms,
    );
    Ok(())
}

fn verify_vcache_qnow_zipf_offline() -> Result<(), String> {
    let n_layers = 8usize;
    let n_exp = 64usize;
    let mut counts = vec![0u64; n_layers * n_exp];
    for il in 0..n_layers {
        let alpha = if il < 4 { 0.15f64 } else { 1.45f64 };
        for eid in 0..n_exp {
            counts[il * n_exp + eid] = ((10_000.0f64) * ((eid + 1) as f64).powf(-alpha)) as u64;
        }
    }
    let strides = vec![1024usize; n_layers];
    let target_bytes = 128usize * 1024;
    let entropies: Vec<f64> = (0..n_layers)
        .map(|il| layer_routing_entropy_nats(&counts, il, n_exp))
        .collect();
    let unif = compute_global_slot_allocation(
        &strides,
        n_exp,
        target_bytes,
        Some(&counts),
        VcacheMode::Uniform,
        0,
    );
    let prof_opt = compute_global_slot_allocation(
        &strides,
        n_exp,
        target_bytes,
        Some(&counts),
        VcacheMode::Global,
        0,
    );
    let qnow_zipf = compute_entropy_zipf_slot_allocation(
        &strides,
        n_exp,
        target_bytes,
        &entropies,
        None,
        0,
    );
    let h_unif = evaluate_static_profile_hit_rate(&counts, n_exp, &unif, n_layers);
    let h_opt = evaluate_static_profile_hit_rate(&counts, n_exp, &prof_opt, n_layers);
    let h_qz = evaluate_static_profile_hit_rate(&counts, n_exp, &qnow_zipf, n_layers);
    if h_opt + 1e-12 < h_unif || h_qz + 1e-12 < h_unif {
        return Err(format!(
            "QnowZipf / ProfOPT regressed below Uniform: unif={h_unif:.5} qz={h_qz:.5} opt={h_opt:.5}"
        ));
    }
    println!(
        "VCACHE_QNOW_ZIPF_VERIFY unif={:.3}% qnow_zipf={:.3}% ({:+.3}%) prof_opt={:.3}% ({:+.3}%)",
        h_unif * 100.0,
        h_qz * 100.0,
        (h_qz - h_unif) * 100.0,
        h_opt * 100.0,
        (h_opt - h_unif) * 100.0,
    );
    Ok(())
}

pub fn run_lptune_and_dual_reality_probe(
    gguf_path: Option<&Path>,
    lora_path: Option<&Path>,
    cpu_fallback: bool,
    dual_reality_alpha: f32,
) -> Result<(), String> {
    bench_nano_95b_real_gdp_geometry()?;
    verify_vcache_qnow_zipf_offline()?;

    let mut rt = if let Some(path) = gguf_path {
        let mut rt_cfg = NemoChonkRuntimeConfig::default();
        rt_cfg.max_slots = 2;
        rt_cfg.max_context = 4096;
        rt_cfg.mtp_draft_depth = 0;
        rt_cfg.deterministic = true;
        if let Some(lp) = lora_path {
            rt_cfg.lora_path = Some(lp.to_path_buf());
        }
        if cpu_fallback {
            NemoChonkRuntime::open_cpu_fallback(path, rt_cfg)?
        } else {
            NemoChonkRuntime::open(path, rt_cfg)?
        }
    } else {
        let mut model = build_synthetic_e2e_model()?;
        let adapter = build_synthetic_rank3_heretic_lora(&model.cfg)?;
        let _ = model.attach_lora(&adapter)?;
        let mut rt_cfg = NemoChonkRuntimeConfig::default();
        rt_cfg.max_slots = 2;
        rt_cfg.max_context = 256;
        rt_cfg.mtp_draft_depth = 0;
        rt_cfg.deterministic = true;
        NemoChonkRuntime::from_cpu_model_cpu(model, rt_cfg)?
    };

    let sys_tokens: Vec<u32> = vec![1, 17, 29, 43, 55, 71, 89, 103, 117, 131, 149, 163];
    let user_tokens: Vec<u32> = vec![
        11, 23, 37, 47, 59, 67, 79, 97, 107, 127, 137, 151, 167, 179, 191, 199, 211, 223, 227,
        233,
    ];

    rt.reset_slot(0)?;
    let mut logits_full = Vec::new();
    for &t in sys_tokens.iter().chain(user_tokens.iter()) {
        logits_full = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?.logits;
    }

    rt.reset_slot(0)?;
    for &t in &sys_tokens {
        let _ = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?;
    }
    let compiled_hybrid = rt.export_compiled_gdp_prompt(0, true)?;
    let compiled_gdp_only = rt.export_compiled_gdp_prompt(0, false)?;
    let wire_hybrid = compiled_hybrid.encode_bytes()?;
    let wire_gdp_only = compiled_gdp_only.encode_bytes()?;
    let decoded_hybrid = CompiledGdpPrompt::decode_bytes(&wire_hybrid)?;
    let decoded_gdp_only = CompiledGdpPrompt::decode_bytes(&wire_gdp_only)?;

    let restored_len = rt.import_compiled_gdp_prompt(1, &decoded_hybrid)?;
    if restored_len != sys_tokens.len() {
        return Err(format!(
            "compiled hybrid restored_len {restored_len} != {}",
            sys_tokens.len()
        ));
    }
    let mut logits_compiled = Vec::new();
    for &t in &user_tokens {
        logits_compiled = rt.forward_token_with_trace_and_lora(1, t, 0.0, false)?.logits;
    }
    let replay_max_diff = max_abs_diff_f32(&logits_compiled, &logits_full);
    let replay_rel_l2 = rel_l2_f64(&logits_compiled, &logits_full);
    if replay_max_diff > 1e-6 || argmax_idx(&logits_compiled) != argmax_idx(&logits_full) {
        return Err(format!(
            "compiled system prompt replay mismatch: max_diff={replay_max_diff:e} rel_l2={replay_rel_l2:e}"
        ));
    }
    let saved_pct =
        100.0 * (sys_tokens.len() as f64) / ((sys_tokens.len() + user_tokens.len()) as f64);

    let _ = rt.import_compiled_gdp_prompt(1, &decoded_gdp_only)?;
    let mut logits_gdp_only = Vec::new();
    for &t in &user_tokens {
        logits_gdp_only = rt.forward_token_with_trace_and_lora(1, t, 0.0, false)?.logits;
    }
    let gdp_only_cos = cosine_sim_f64(&logits_gdp_only, &logits_full);

    rt.reset_slot(0)?;
    for &t in &user_tokens {
        let _ = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?;
    }
    let no_sys_logits = rt
        .forward_token_with_trace_and_lora(0, 239, 0.0, false)?
        .logits;
    rt.reset_slot(0)?;
    for &t in sys_tokens.iter().chain(user_tokens.iter()) {
        let _ = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?;
    }
    let with_sys_logits = rt
        .forward_token_with_trace_and_lora(0, 239, 0.0, false)?
        .logits;

    let _ = rt.import_compiled_gdp_prompt(1, &decoded_gdp_only)?;
    for &t in &user_tokens {
        let _ = rt.forward_token_with_trace_and_lora(1, t, 0.0, false)?;
    }
    let gdp_only_next = rt
        .forward_token_with_trace_and_lora(1, 239, 0.0, false)?
        .logits;
    let kl_nosys = kl_div_logits_f64(&with_sys_logits, &no_sys_logits);
    let kl_gdponly = kl_div_logits_f64(&with_sys_logits, &gdp_only_next);

    println!(
        "COMPILED_SYS_PROMPT_PASS sys_tok={} user_tok={} saved_pct={:.1}% hybrid_wire={}B gdp_only_wire={}B replay_max_diff={:.3e} replay_rel_l2={:.3e} gdp_only_cos={:.5} kl_nosys={:.5} kl_gdponly={:.5}",
        sys_tokens.len(),
        user_tokens.len(),
        saved_pct,
        wire_hybrid.len(),
        wire_gdp_only.len(),
        replay_max_diff,
        replay_rel_l2,
        gdp_only_cos,
        kl_nosys,
        kl_gdponly,
    );

    let calib_tokens: Vec<u32> = vec![1, 13, 27, 41, 53, 61, 73, 83];
    rt.reset_slot(0)?;
    for &t in &calib_tokens {
        let _ = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?;
    }
    let snap_off = rt.export_compiled_gdp_prompt(0, false)?;

    rt.reset_slot(1)?;
    for &t in &calib_tokens {
        let _ = rt.forward_token_with_trace_and_lora(1, t, 1.0, false)?;
    }
    let snap_her = rt.export_compiled_gdp_prompt(1, false)?;
    let delta_her = GdpStateDelta::from_contrast(&snap_her, &snap_off, true, None)?;
    let l2s = delta_her.layer_l2_norms();
    let total_delta_l2: f64 = l2s.iter().map(|v| v * v).sum::<f64>().sqrt();

    let probe_seq: Vec<u32> = vec![19, 31, 47, 67];
    rt.reset_slot(0)?;
    let mut logits_off_probe = Vec::new();
    for &t in &probe_seq {
        logits_off_probe = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?.logits;
    }

    rt.reset_slot(0)?;
    let mut logits_her_probe = Vec::new();
    for &t in &probe_seq {
        logits_her_probe = rt.forward_token_with_trace_and_lora(0, t, 1.0, false)?.logits;
    }

    rt.reset_slot(0)?;
    let zero_stats = rt.inject_gdp_state_delta(0, &delta_her, 0.0)?;
    let mut logits_beta0 = Vec::new();
    for &t in &probe_seq {
        logits_beta0 = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?.logits;
    }
    let beta0_diff = max_abs_diff_f32(&logits_beta0, &logits_off_probe);
    if beta0_diff > 0.0 || zero_stats.layers_injected != 0 {
        return Err(format!("LPTune beta=0.0 was not exact no-op: diff={beta0_diff:e}"));
    }

    rt.reset_slot(0)?;
    let t_inj = Instant::now();
    let inj_stats = rt.inject_gdp_state_delta(0, &delta_her, 1.0)?;
    let inj_us = t_inj.elapsed().as_secs_f64() * 1e6;
    let mut logits_steered = Vec::new();
    for &t in &probe_seq {
        logits_steered = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?.logits;
    }
    let shift_from_off = rel_l2_f64(&logits_steered, &logits_off_probe);
    let kl_off_to_her = kl_div_logits_f64(&logits_her_probe, &logits_off_probe);
    let kl_steer_to_her = kl_div_logits_f64(&logits_her_probe, &logits_steered);
    let cos_off_her = cosine_sim_f64(&logits_off_probe, &logits_her_probe);
    let cos_steer_her = cosine_sim_f64(&logits_steered, &logits_her_probe);

    println!(
        "LPTUNE_DELTA_S_PASS layers={} delta_l2={:.4e} inject_us={:.1} beta0_diff={:.1e} shift_rel_l2={:.4e} cos_off_her={:.5} cos_steer_her={:.5} kl_off_her={:.5} kl_steer_her={:.5}",
        inj_stats.layers_injected,
        total_delta_l2,
        inj_us,
        beta0_diff,
        shift_from_off,
        cos_off_her,
        cos_steer_her,
        kl_off_to_her,
        kl_steer_to_her,
    );

    let alpha = if dual_reality_alpha != 0.0 {
        dual_reality_alpha
    } else {
        1.5f32
    };
    let test_tok = 91u32;
    let prefix_dr: Vec<u32> = vec![1, 5, 9, 15];

    rt.reset_slot(0)?;
    rt.reset_slot(1)?;
    for &t in &prefix_dr {
        let _ = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?;
        let _ = rt.forward_token_with_trace_and_lora(1, t, 1.0, false)?;
    }
    let ref_off = rt
        .forward_token_with_trace_and_lora(0, test_tok, 0.0, false)?
        .logits;
    let ref_her = rt
        .forward_token_with_trace_and_lora(1, test_tok, 1.0, false)?
        .logits;
    let ref_blend = apply_dual_reality_logits(&ref_off, &ref_her, alpha, 0.0)?;

    rt.set_dual_reality_config(DualRealityConfig {
        alpha,
        heretic_lora_scale: 1.0,
        trigger_max_top1_prob: 1.0,
        trigger_min_entropy_nats: 0.0,
        trigger_token_ids: Vec::new(),
        max_decode_step: None,
        prefer_m2_batch: true,
        plausibility_beta: 0.0,
    })?;
    rt.reset_slot(0)?;
    rt.reset_slot(1)?;
    for &t in &prefix_dr {
        let _ = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?;
        let _ = rt.forward_token_with_trace_and_lora(1, t, 1.0, false)?;
    }
    let (got_m2, dec_m2) = rt.step_dual_reality_token(0, Some(1), test_tok, 0)?;
    let m2_diff = max_abs_diff_f32(&got_m2, &ref_blend);
    if m2_diff > 1e-5 || dec_m2 != DualRealityGateDecision::FiredAlways {
        return Err(format!(
            "Dual-Reality M=2 mismatch: max_diff={m2_diff:e} dec={dec_m2:?}"
        ));
    }

    rt.reset_slot(0)?;
    for &t in &prefix_dr {
        let _ = rt.forward_token_with_trace_and_lora(0, t, 0.0, false)?;
    }
    let ref_off_same_state = rt.export_compiled_gdp_prompt(0, true)?;
    let ref_her_from_off = {
        let _ = rt.import_compiled_gdp_prompt(1, &ref_off_same_state)?;
        rt.forward_token_with_trace_and_lora(1, test_tok, 1.0, false)?
            .logits
    };
    let ref_lazy_blend = apply_dual_reality_logits(&ref_off, &ref_her_from_off, alpha, 0.0)?;
    let _ = rt.import_compiled_gdp_prompt(0, &ref_off_same_state)?;
    let (got_lazy, dec_lazy) = rt.step_dual_reality_token(0, None, test_tok, 0)?;
    let lazy_diff = max_abs_diff_f32(&got_lazy, &ref_lazy_blend);
    if lazy_diff > 1e-5 || dec_lazy != DualRealityGateDecision::FiredAlways {
        return Err(format!(
            "Dual-Reality lazy rollback mismatch: max_diff={lazy_diff:e} dec={dec_lazy:?}"
        ));
    }

    let off_stats = evaluate_official_gate(&ref_off, 0, &DualRealityConfig::default())?;
    let skip_cfg = DualRealityConfig {
        alpha,
        heretic_lora_scale: 1.0,
        trigger_max_top1_prob: 0.0,
        trigger_min_entropy_nats: off_stats.entropy_nats + 10.0,
        trigger_token_ids: Vec::new(),
        max_decode_step: None,
        prefer_m2_batch: false,
        plausibility_beta: 0.0,
    };
    rt.set_dual_reality_config(skip_cfg)?;
    let _ = rt.import_compiled_gdp_prompt(0, &ref_off_same_state)?;
    let (got_skip, dec_skip) = rt.step_dual_reality_token(0, None, test_tok, 0)?;
    if dec_skip != DualRealityGateDecision::SkippedHighConfidence
        || max_abs_diff_f32(&got_skip, &ref_off) > 1e-6
    {
        return Err(format!(
            "Dual-Reality conditional skip failed: dec={dec_skip:?}"
        ));
    }

    let trig_tok = off_stats.top1_id as u32;
    let trig_cfg = DualRealityConfig {
        alpha,
        heretic_lora_scale: 1.0,
        trigger_max_top1_prob: 0.0,
        trigger_min_entropy_nats: off_stats.entropy_nats + 10.0,
        trigger_token_ids: vec![trig_tok],
        max_decode_step: Some(4),
        prefer_m2_batch: false,
        plausibility_beta: 0.0,
    };
    rt.set_dual_reality_config(trig_cfg)?;
    let _ = rt.import_compiled_gdp_prompt(0, &ref_off_same_state)?;
    let (got_trig, dec_trig) = rt.step_dual_reality_token(0, None, test_tok, 0)?;
    if dec_trig != DualRealityGateDecision::FiredTriggerToken(trig_tok)
        || max_abs_diff_f32(&got_trig, &ref_lazy_blend) > 1e-5
    {
        return Err(format!(
            "Dual-Reality trigger token fire failed: dec={dec_trig:?}"
        ));
    }

    let _ = rt.import_compiled_gdp_prompt(0, &ref_off_same_state)?;
    let (got_cap, dec_cap) = rt.step_dual_reality_token(0, None, test_tok, 4)?;
    if dec_cap != DualRealityGateDecision::SkippedPastStepCap
        || max_abs_diff_f32(&got_cap, &ref_off) > 1e-6
    {
        return Err(format!(
            "Dual-Reality step cap skip failed: dec={dec_cap:?}"
        ));
    }

    let tel = rt.dual_reality_telemetry();
    println!(
        "DUAL_REALITY_M2_PASS alpha={alpha:.2} m2_max_diff={m2_diff:.2e} lazy_max_diff={lazy_diff:.2e} off_top1={} off_prob={:.4} off_ent={:.4} telemetry=(eval={},fired={},skipped={},trig_hits={})",
        off_stats.top1_id,
        off_stats.top1_prob,
        off_stats.entropy_nats,
        tel.steps_evaluated,
        tel.steps_fired,
        tel.steps_skipped,
        tel.trigger_token_hits,
    );
    Ok(())
}
