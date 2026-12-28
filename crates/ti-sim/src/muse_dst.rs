use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use ti_format::gguf::{GgmlType, GgufModel};
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_muse::config::{
    plan_muse_vram_budget, trim_trailing_unit_dims, DFlash2Config, DFlash2LayerTensors,
    DFlash2TensorMap, MuseConfig, MuseKvQuant, MuseLayerTensors, MuseRuntimeConfig, MuseTensorMap,
    MuseTensorSpec, DFLASH2_DEFAULT_BLOCK_SIZE, DFLASH2_DEFAULT_CONV_GROUP,
    DFLASH2_DEFAULT_CONV_KERNEL, DFLASH2_DEFAULT_HEADS, DFLASH2_DEFAULT_KV_HEADS,
    DFLASH2_DEFAULT_LAYERS, DFLASH2_DEFAULT_MASK_TOKEN_ID, DFLASH2_DEFAULT_SELECTOR_RANK,
    DFLASH2_DEFAULT_SELECTOR_TOP_K, DFLASH2_DEFAULT_TARGET_LAYERS, MUSE_BOS_TOKEN_ID,
    MUSE_DEFAULT_FFN, MUSE_DEFAULT_HEADS, MUSE_DEFAULT_HEAD_DIM, MUSE_DEFAULT_HIDDEN,
    MUSE_DEFAULT_KV_HEADS, MUSE_DEFAULT_LAYERS, MUSE_DEFAULT_LOGIT_SCALE,
    MUSE_DEFAULT_MAX_CONTEXT, MUSE_DEFAULT_RMS_EPS, MUSE_DEFAULT_ROPE_FREQ_BASE,
    MUSE_DEFAULT_SOFTCAP, MUSE_DEFAULT_SWA, MUSE_DEFAULT_VOCAB, MUSE_EOM_TOKEN_ID,
    MUSE_EOS_TOKEN_ID, MUSE_EOT_TOKEN_ID, MUSE_MESSAGE_TOKEN_ID, MUSE_PAD_TOKEN_ID,
    MUSE_POST_NORM_EPS, MUSE_START_TOKEN_ID, MUSE_VRAM_HARD_CAP_MIB, MUSE_VRAM_TARGET_CAP_MIB,
};
use ti_muse::tokenizer_gpt4o::{
    parse_muse_assistant_output, parse_muse_assistant_output_with_arg_unwrap,
    render_muse_chat_prompt, split_gpt4o, MuseChatMessage, MuseChatTemplateOptions,
    MuseReasoningEffort, MuseTokenizer, MuseToolCall, MuseToolDef, MUSE_BOS_STR, MUSE_EOM_STR,
    MUSE_EOS_STR, MUSE_EOT_STR, MUSE_MESSAGE_STR, MUSE_PAD_STR, MUSE_START_STR,
};
use ti_sched::{
    DraftCandidate, EngineMetrics, FinishReason, ModelRunner, Priority, RequestSubmission,
    SamplingParams, Scheduler, SchedulerConfig, StepDelta, DEFAULT_STEP_CHANNEL_CAP,
    DEFAULT_THINK_WRAP_FRAC,
};
use ti_server::http::{
    build_think_guard, build_think_guard_rules, MUSE_THINK_WRAP_SUFFIX, THINK_WRAP_PROMPT_TEXT,
};
use ti_server::tokenizer::{
    json_escape, parse_muse_completion_with_tools, ChatDialect, Hy4Tokenizer, ToolSpec,
};

use crate::diff_muse::{
    build_synth_dflash2_gguf_bytes, build_synth_muse_gguf_bytes, MINI_DFLASH2_LAYERS,
    MINI_MUSE_LAYERS,
};
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
    TempFileGuard,
};

pub const SUITE: &str = "muse_dst";

#[inline]
fn fold_trace(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

fn spec_1d(name: &str, ty: GgmlType, len: usize) -> MuseTensorSpec {
    MuseTensorSpec {
        name: name.to_string(),
        ggml_type: ty,
        dims: vec![len as u64],
        nbytes: ty.nbytes(len).unwrap_or(0),
        rows: 1,
        cols: len,
    }
}

fn spec_2d(name: &str, ty: GgmlType, cols: usize, rows: usize) -> MuseTensorSpec {
    let row_bytes = ty.nbytes(cols).unwrap_or(0);
    MuseTensorSpec {
        name: name.to_string(),
        ggml_type: ty,
        dims: vec![cols as u64, rows as u64],
        nbytes: row_bytes.saturating_mul(rows),
        rows,
        cols,
    }
}

fn spec_3d(name: &str, ty: GgmlType, ne0: usize, ne1: usize, ne2: usize) -> MuseTensorSpec {
    let row_bytes = ty.nbytes(ne0).unwrap_or(0);
    MuseTensorSpec {
        name: name.to_string(),
        ggml_type: ty,
        dims: vec![ne0 as u64, ne1 as u64, ne2 as u64],
        nbytes: row_bytes.saturating_mul(ne1).saturating_mul(ne2),
        rows: ne1.saturating_mul(ne2),
        cols: ne0,
    }
}

fn build_official_30b_tensor_maps(
    cfg: &MuseConfig,
    dcfg: &DFlash2Config,
) -> (MuseTensorMap, DFlash2TensorMap) {
    let d = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let hd = cfg.head_dim;
    let ff = cfg.ffn_size;
    let vocab = cfg.vocab_size;

    let token_embd = spec_2d("token_embd.weight", GgmlType::Q4_K, d, vocab);
    let output = spec_2d("output.weight", GgmlType::Q4_K, d, vocab);
    let output_norm = spec_1d("output_norm.weight", GgmlType::F32, d);
    let mut layers = Vec::with_capacity(cfg.n_layers);
    let mut total_bytes = token_embd.nbytes + output.nbytes + output_norm.nbytes;
    for il in 0..cfg.n_layers {
        let p = format!("blk.{il}");
        let layer = MuseLayerTensors {
            layer_idx: il,
            is_swa: cfg.is_swa_layer(il),
            attn_norm: spec_1d(&format!("{p}.attn_norm.weight"), GgmlType::F32, d),
            post_attention_norm: spec_1d(&format!("{p}.post_attention_norm.weight"), GgmlType::F32, d),
            attn_q: spec_2d(&format!("{p}.attn_q.weight"), GgmlType::Q4_K, d, qd),
            attn_k: spec_2d(&format!("{p}.attn_k.weight"), GgmlType::Q4_K, d, kvd),
            attn_v: spec_2d(&format!("{p}.attn_v.weight"), GgmlType::Q4_K, d, kvd),
            attn_gate: spec_2d(&format!("{p}.attn_gate.weight"), GgmlType::Q4_K, d, qd),
            attn_output: spec_2d(&format!("{p}.attn_output.weight"), GgmlType::Q4_K, qd, d),
            attn_q_norm: spec_1d(&format!("{p}.attn_q_norm.weight"), GgmlType::F32, hd),
            attn_k_norm: spec_1d(&format!("{p}.attn_k_norm.weight"), GgmlType::F32, hd),
            ffn_norm: spec_1d(&format!("{p}.ffn_norm.weight"), GgmlType::F32, d),
            post_ffw_norm: spec_1d(&format!("{p}.post_ffw_norm.weight"), GgmlType::F32, d),
            ffn_gate: spec_2d(&format!("{p}.ffn_gate.weight"), GgmlType::Q4_K, d, ff),
            ffn_up: spec_2d(&format!("{p}.ffn_up.weight"), GgmlType::Q4_K, d, ff),
            ffn_down: spec_2d(&format!("{p}.ffn_down.weight"), GgmlType::Q4_K, ff, d),
        };
        total_bytes += layer.total_bytes();
        layers.push(layer);
    }
    let tmap = MuseTensorMap {
        token_embd,
        output,
        output_norm,
        layers,
        total_tensor_count: 3 + cfg.n_layers * 14,
        total_bytes,
    };

    let dq = dcfg.q_dim();
    let dk = dcfg.kv_dim();
    let dhd = dcfg.head_dim;
    let dff = dcfg.ffn_size;
    let rank = dcfg.selector_rank;
    let fc_in = dcfg.target_layers.len() * d;
    let conv_proj_dim = dcfg.conv_proj_dim();

    let enc_output_norm = spec_1d("enc.output_norm.weight", GgmlType::F32, d);
    let d_output_norm = spec_1d("output_norm.weight", GgmlType::F32, d);
    let fc = spec_2d("fc.weight", GgmlType::Q4_0, fc_in, d);
    let selector_hidden = spec_2d("selector_hidden.weight", GgmlType::Q4_0, d, rank);
    let selector_predecessor = spec_2d("selector_predecessor.weight", GgmlType::Q4_0, rank, vocab);
    let selector_successor = spec_2d("selector_successor.weight", GgmlType::Q4_0, rank, vocab);
    let mut d_layers = Vec::with_capacity(dcfg.n_layers);
    let mut d_total = enc_output_norm.nbytes
        + d_output_norm.nbytes
        + fc.nbytes
        + selector_hidden.nbytes
        + selector_predecessor.nbytes
        + selector_successor.nbytes;
    for il in 0..dcfg.n_layers {
        let p = format!("blk.{il}");
        let layer = DFlash2LayerTensors {
            layer_idx: il,
            attn_norm: spec_1d(&format!("{p}.attn_norm.weight"), GgmlType::F32, d),
            ffn_norm: spec_1d(&format!("{p}.ffn_norm.weight"), GgmlType::F32, d),
            attn_q_norm: spec_1d(&format!("{p}.attn_q_norm.weight"), GgmlType::F32, dhd),
            attn_k_norm: spec_1d(&format!("{p}.attn_k_norm.weight"), GgmlType::F32, dhd),
            attn_q: spec_2d(&format!("{p}.attn_q.weight"), GgmlType::Q4_0, d, dq),
            attn_k: spec_2d(&format!("{p}.attn_k.weight"), GgmlType::Q4_0, d, dk),
            attn_v: spec_2d(&format!("{p}.attn_v.weight"), GgmlType::Q4_0, d, dk),
            attn_output: spec_2d(&format!("{p}.attn_output.weight"), GgmlType::Q4_0, dq, d),
            attn_conv_base: spec_3d(
                &format!("{p}.attn_conv_base"),
                GgmlType::F32,
                d,
                dcfg.conv_kernel_size,
                2,
            ),
            attn_conv_proj: spec_2d(
                &format!("{p}.attn_conv_proj.weight"),
                GgmlType::Q4_0,
                d,
                conv_proj_dim,
            ),
            ffn_gate: spec_2d(&format!("{p}.ffn_gate.weight"), GgmlType::Q4_0, d, dff),
            ffn_up: spec_2d(&format!("{p}.ffn_up.weight"), GgmlType::Q4_0, d, dff),
            ffn_down: spec_2d(&format!("{p}.ffn_down.weight"), GgmlType::Q4_0, dff, d),
            ffn_conv_base: spec_3d(
                &format!("{p}.ffn_conv_base"),
                GgmlType::F32,
                d,
                dcfg.conv_kernel_size,
                2,
            ),
            ffn_conv_proj: spec_2d(
                &format!("{p}.ffn_conv_proj.weight"),
                GgmlType::Q4_0,
                d,
                conv_proj_dim,
            ),
        };
        d_total += layer.total_bytes();
        d_layers.push(layer);
    }
    let dmap = DFlash2TensorMap {
        enc_output_norm,
        output_norm: d_output_norm,
        fc,
        selector_hidden,
        selector_predecessor,
        selector_successor,
        layers: d_layers,
        total_tensor_count: 6 + dcfg.n_layers * 15,
        total_bytes: d_total,
    };
    (tmap, dmap)
}

fn run_static_config_and_vram_invariants() -> Result<u64, SimFailure> {
    let scenario = "muse_config_and_vram_budget";
    let seed = 0u64;
    let mut checks = 0u64;

    let cfg = MuseConfig::official_30b();
    let dcfg = DFlash2Config::official_muse_30b();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        cfg.validate().is_ok()
            && dcfg.validate(&cfg).is_ok()
            && cfg.n_layers == MUSE_DEFAULT_LAYERS
            && cfg.hidden_size == MUSE_DEFAULT_HIDDEN
            && cfg.ffn_size == MUSE_DEFAULT_FFN
            && cfg.n_heads == MUSE_DEFAULT_HEADS
            && cfg.n_kv_heads == MUSE_DEFAULT_KV_HEADS
            && cfg.head_dim == MUSE_DEFAULT_HEAD_DIM
            && cfg.vocab_size == MUSE_DEFAULT_VOCAB
            && cfg.max_context == MUSE_DEFAULT_MAX_CONTEXT
            && cfg.sliding_window == MUSE_DEFAULT_SWA
            && cfg.num_swa_layers() == 39
            && cfg.num_full_layers() == 13
            && cfg.gqa_ratio() == 16
            && (cfg.rms_eps - MUSE_DEFAULT_RMS_EPS).abs() == 0.0
            && (cfg.post_norm_eps - MUSE_POST_NORM_EPS).abs() == 0.0
            && (cfg.rope_freq_base - MUSE_DEFAULT_ROPE_FREQ_BASE).abs() == 0.0
            && (cfg.logit_scale - MUSE_DEFAULT_LOGIT_SCALE).abs() == 0.0
            && (cfg.final_logit_softcapping - MUSE_DEFAULT_SOFTCAP).abs() == 0.0
            && cfg.bos_token_id == MUSE_BOS_TOKEN_ID
            && cfg.eos_token_id == MUSE_EOS_TOKEN_ID
            && cfg.eom_token_id == MUSE_EOM_TOKEN_ID
            && cfg.eot_token_id == MUSE_EOT_TOKEN_ID
            && cfg.pad_token_id == MUSE_PAD_TOKEN_ID
            && cfg.start_token_id == MUSE_START_TOKEN_ID
            && cfg.message_token_id == MUSE_MESSAGE_TOKEN_ID
            && cfg.is_stop_token(MUSE_EOS_TOKEN_ID)
            && cfg.is_stop_token(MUSE_EOT_TOKEN_ID)
            && !cfg.is_stop_token(MUSE_EOM_TOKEN_ID),
        "MuseConfig::official_30b matches 52L 3:1 SWA/Full-NoPE contract",
        || format!("cfg={cfg:?}"),
    )?;
    checks += 1;

    for il in 0..cfg.n_layers {
        let expect_swa = il % 4 != 3;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1 + il as u64,
            cfg.is_swa_layer(il) == expect_swa && cfg.has_rope_layer(il) == expect_swa,
            "3:1 SWA-RoPE / Full-NoPE interleaving matches il % 4 != 3",
            || format!("il={il} is_swa={}", cfg.is_swa_layer(il)),
        )?;
    }
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        seed,
        60,
        dcfg.n_layers == DFLASH2_DEFAULT_LAYERS
            && dcfg.n_heads == DFLASH2_DEFAULT_HEADS
            && dcfg.n_kv_heads == DFLASH2_DEFAULT_KV_HEADS
            && dcfg.block_size == DFLASH2_DEFAULT_BLOCK_SIZE
            && dcfg.max_draft_tokens() == DFLASH2_DEFAULT_BLOCK_SIZE - 1
            && dcfg.conv_kernel_size == DFLASH2_DEFAULT_CONV_KERNEL
            && dcfg.conv_group_size == DFLASH2_DEFAULT_CONV_GROUP
            && dcfg.n_conv_groups() == 416
            && dcfg.conv_proj_dim() == 1664
            && dcfg.selector_rank == DFLASH2_DEFAULT_SELECTOR_RANK
            && dcfg.selector_top_k == DFLASH2_DEFAULT_SELECTOR_TOP_K
            && dcfg.target_layers == DFLASH2_DEFAULT_TARGET_LAYERS
            && dcfg.mask_token_id == DFLASH2_DEFAULT_MASK_TOKEN_ID
            && !dcfg.causal
            && (0..dcfg.n_layers).all(|il| dcfg.is_swa_layer(il)),
        "DFlash2Config::official_muse_30b matches verified 5L assistant schema",
        || format!("dcfg={dcfg:?}"),
    )?;
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        seed,
        61,
        MuseKvQuant::parse("f16") == Ok(MuseKvQuant::F16)
            && MuseKvQuant::parse("FP16") == Ok(MuseKvQuant::F16)
            && MuseKvQuant::parse("q8_0") == Ok(MuseKvQuant::Q8_0)
            && MuseKvQuant::parse("Q8") == Ok(MuseKvQuant::Q8_0)
            && MuseKvQuant::parse("q4").is_err()
            && MuseKvQuant::F16.as_str() == "f16"
            && MuseKvQuant::Q8_0.as_str() == "q8_0"
            && MuseKvQuant::F16.bytes_per_head_token(128) == Ok(256)
            && MuseKvQuant::Q8_0.bytes_per_head_token(128) == Ok(136)
            && MuseKvQuant::Q8_0.bytes_per_head_token(48).is_err()
            && trim_trailing_unit_dims(&[256, 32, 1, 1]) == vec![256, 32]
            && trim_trailing_unit_dims(&[256, 1, 1, 1]) == vec![256]
            && trim_trailing_unit_dims(&[1, 1, 1, 1]) == vec![1],
        "MuseKvQuant parsing/sizing and trim_trailing_unit_dims match invariants",
        || "MuseKvQuant or trim_trailing_unit_dims mismatch".to_string(),
    )?;
    checks += 1;

    let mut bad_arch = cfg.clone();
    bad_arch.arch = "llama".to_string();
    let mut bad_layers = cfg.clone();
    bad_layers.n_layers = 0;
    let mut bad_pat = cfg.clone();
    bad_pat.sliding_window_pattern.pop();
    let mut bad_eps = cfg.clone();
    bad_eps.post_norm_eps = 0.0;
    let mut bad_cap = cfg.clone();
    bad_cap.final_logit_softcapping = -1.0;
    let mut bad_df_tl = dcfg.clone();
    bad_df_tl.target_layers.push(52);
    let mut bad_df_h = dcfg.clone();
    bad_df_h.hidden_size = 512;
    let mut bad_df_mask = dcfg.clone();
    bad_df_mask.mask_token_id = cfg.vocab_size as i32;
    let mut bad_rt = MuseRuntimeConfig::default();
    bad_rt.dflash2_n_max = 0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        62,
        bad_arch.validate().is_err()
            && bad_layers.validate().is_err()
            && bad_pat.validate().is_err()
            && bad_eps.validate().is_err()
            && bad_cap.validate().is_err()
            && bad_df_tl.validate(&cfg).is_err()
            && bad_df_h.validate(&cfg).is_err()
            && bad_df_mask.validate_standalone().is_err()
            && bad_rt.validate(&cfg).is_err(),
        "malformed MuseConfig/DFlash2Config/MuseRuntimeConfig fail explicitly",
        || "expected Err on malformed muse configs".to_string(),
    )?;
    checks += 1;

    let (tmap, dmap) = build_official_30b_tensor_maps(&cfg, &dcfg);
    check_invariant(
        SUITE,
        scenario,
        seed,
        63,
        tmap.total_tensor_count == 731
            && dmap.total_tensor_count == 81
            && tmap.active_vram_weight_bytes(true) + tmap.token_embd.nbytes == tmap.total_bytes
            && tmap.active_vram_weight_bytes(false) == tmap.total_bytes,
        "official 30B + DFlash2 tensor maps have exact 731 / 81 tensor counts and host-stage embd math",
        || format!("t={} d={}", tmap.total_tensor_count, dmap.total_tensor_count),
    )?;
    checks += 1;

    let budget_cases = [
        (32_768usize, 4usize, MuseKvQuant::Q8_0, true, true),
        (131_072usize, 4usize, MuseKvQuant::Q8_0, true, true),
        (262_144usize, 1usize, MuseKvQuant::Q8_0, true, true),
        (32_768usize, 4usize, MuseKvQuant::F16, true, true),
        (32_768usize, 4usize, MuseKvQuant::Q8_0, false, false),
    ];
    for (ci, &(max_ctx, slots, kv_q, host_embd, use_df)) in budget_cases.iter().enumerate() {
        let rt = MuseRuntimeConfig {
            max_context: max_ctx,
            max_slots: slots,
            kv_quant: kv_q,
            host_stage_token_embd: host_embd,
            enable_dflash2: use_df,
            dflash2_n_max: if use_df { 15 } else { 0 },
            enable_hybridspec: use_df,
            enable_cuda_graphs: true,
            deterministic: false,
            hist1024_sampling: true,
            ..MuseRuntimeConfig::default()
        };
        let b = plan_muse_vram_budget(
            &cfg,
            &tmap,
            if use_df { Some(&dcfg) } else { None },
            if use_df { Some(&dmap) } else { None },
            &rt,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 70 + ci as u64, "vram_budget", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            80 + ci as u64,
            b.fits_target_cap
                && b.fits_hard_cap
                && b.total_vram_mib <= MUSE_VRAM_TARGET_CAP_MIB
                && b.total_vram_mib <= MUSE_VRAM_HARD_CAP_MIB
                && b.zone_b_bytes == 0
                && b.optane_dax_bytes == 0
                && (b.host_staged_embd_bytes == if host_embd { tmap.token_embd.nbytes } else { 0 })
                && ((b.dflash2_weights_bytes > 0) == use_df)
                && ((b.dflash2_kv_bytes > 0) == use_df),
            "official 30B pure-VRAM budget clears <= 21,000 MiB with 0 Zone-B and 0 Optane",
            || format!("case={ci} budget={b:?}"),
        )?;
        checks += 1;
    }

    let rt_over = MuseRuntimeConfig {
        max_context: MUSE_DEFAULT_MAX_CONTEXT,
        max_slots: 8,
        kv_quant: MuseKvQuant::F16,
        host_stage_token_embd: false,
        enable_dflash2: true,
        dflash2_n_max: 15,
        enable_hybridspec: true,
        enable_cuda_graphs: true,
        deterministic: false,
        hist1024_sampling: true,
        ..MuseRuntimeConfig::default()
    };
    let over_err = plan_muse_vram_budget(&cfg, &tmap, Some(&dcfg), Some(&dmap), &rt_over).is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        over_err,
        "VRAM budget exceeding 21,504 MiB hard cap fails explicitly",
        || "expected VRAM hard-cap overflow Err".to_string(),
    )?;
    checks += 1;

    Ok(checks)
}

fn build_synthetic_muse_tokenizer(pre_name: &str, ignore_merges: bool) -> Result<MuseTokenizer, String> {
    let mut keep = [false; 256];
    for b in 33u8..=126 {
        keep[b as usize] = true;
    }
    for b in 161u8..=172 {
        keep[b as usize] = true;
    }
    for b in 174u8..=255 {
        keep[b as usize] = true;
    }
    let mut tokens: Vec<String> = Vec::with_capacity(280);
    let mut token_types: Vec<i32> = Vec::with_capacity(280);
    let mut next_extra = 0u32;
    let mut byte_chars = ['\0'; 256];
    for b in 0..=255u16 {
        let ch = if keep[b as usize] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(256 + next_extra).unwrap_or('\u{0100}');
            next_extra += 1;
            c
        };
        byte_chars[b as usize] = ch;
        tokens.push(ch.to_string());
        token_types.push(1);
    }

    let space_ch = byte_chars[b' ' as usize];
    let merged_pieces = [
        "he".to_string(),
        "ll".to_string(),
        "lo".to_string(),
        "hello".to_string(),
        format!("{space_ch}world"),
        format!("{space_ch}wo"),
        "rld".to_string(),
        "'re".to_string(),
        "don".to_string(),
        "'t".to_string(),
    ];
    for p in merged_pieces {
        tokens.push(p);
        token_types.push(1);
    }

    let bos_id = tokens.len() as i32;
    tokens.push(MUSE_BOS_STR.to_string());
    token_types.push(3);
    let eos_id = tokens.len() as i32;
    tokens.push(MUSE_EOS_STR.to_string());
    token_types.push(3);
    tokens.push(MUSE_EOM_STR.to_string());
    token_types.push(3);
    let eot_id = tokens.len() as i32;
    tokens.push(MUSE_EOT_STR.to_string());
    token_types.push(3);
    let pad_id = tokens.len() as i32;
    tokens.push(MUSE_PAD_STR.to_string());
    token_types.push(3);
    tokens.push(MUSE_START_STR.to_string());
    token_types.push(3);
    tokens.push(MUSE_MESSAGE_STR.to_string());
    token_types.push(3);

    let merges = vec![
        "h e".to_string(),
        "l l".to_string(),
        "l o".to_string(),
        "he llo".to_string(),
        format!("{space_ch} w"),
        format!("{space_ch}w o"),
        "r l".to_string(),
        "rl d".to_string(),
        format!("{space_ch}wo rld"),
        "' r".to_string(),
        "'r e".to_string(),
        "' t".to_string(),
    ];

    MuseTokenizer::from_parts(
        tokens,
        merges,
        token_types,
        pre_name.to_string(),
        bos_id,
        eos_id,
        eot_id,
        pad_id,
        true,
        ignore_merges,
    )
}

fn run_tokenizer_and_atem_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "muse_tokenizer_and_atem";
    let mut rng = SimRng::new(seed ^ 0x4154_454D_0001);
    let mut checks = 0u64;
    let mut digest = 0u64;

    let tok_ink = build_synthetic_muse_tokenizer("inkling2", true)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "tok_ink", e))?;
    let tok_l4 = build_synthetic_muse_tokenizer("llama4", false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "tok_l4", e))?;

    let corpus = [
        "hello world! don't panic, we're at 1234567890.",
        "I'll test THEY'RE & We've   with   spaces\n\nand tabs\t!",
        "JSON: {\"a\": [12, 345, 6789], \"ok\": true}",
        "e\u{0301}cole caf\u{00e9} 2026-02-28",
    ];
    for (ci, &sample) in corpus.iter().enumerate() {
        let chunks = split_gpt4o(sample);
        let rejoined: String = chunks.concat();
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            rejoined == sample && !chunks.is_empty(),
            "split_gpt4o partitions input without dropping or reordering bytes",
            || format!("sample={sample:?} chunks={chunks:?}"),
        )?;
        for (ti, tok) in [&tok_ink, &tok_l4].iter().enumerate() {
            let ids = tok.encode(sample, false, false);
            let dec = tok.decode(&ids, true);
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + (ci * 2 + ti) as u64,
                dec == sample && !ids.is_empty(),
                "MuseTokenizer GPT-4o encode/decode roundtrips exact UTF-8",
                || format!("pre={} sample={sample:?} dec={dec:?}", tok.pre_name),
            )?;
            for &id in &ids {
                fold_trace(&mut digest, id as u64);
            }
        }
        checks += 1;
    }

    let words = ["hello", "world", "don't", "we're", "12345", "  \n", "foo_bar", "7890"];
    let mut rand_text = String::new();
    for _ in 0..10 {
        rand_text.push_str(words[rng.next_usize(words.len())]);
        if rng.chance(1, 2) {
            rand_text.push(' ');
        }
    }
    let rand_chunks = split_gpt4o(&rand_text);
    let rand_ids = tok_ink.encode(&rand_text, false, false);
    let rand_dec = tok_ink.decode(&rand_ids, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        rand_chunks.concat() == rand_text && rand_dec == rand_text,
        "seeded randomized text roundtrips split_gpt4o and MuseTokenizer",
        || format!("text={rand_text:?} dec={rand_dec:?}"),
    )?;
    checks += 1;

    let special_sample = format!(
        "{MUSE_START_STR}user{MUSE_MESSAGE_STR}hello world{MUSE_EOT_STR}{MUSE_START_STR}assistant to=self{MUSE_MESSAGE_STR}plan{MUSE_EOM_STR}"
    );
    let sp_ids = tok_ink.encode(&special_sample, true, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        41,
        sp_ids.first().copied() == Some(tok_ink.bos_id)
            && sp_ids.contains(&tok_ink.start_id)
            && sp_ids.contains(&tok_ink.message_id)
            && sp_ids.contains(&tok_ink.eot_id)
            && sp_ids.contains(&tok_ink.eom_id)
            && tok_ink.is_control_token(tok_ink.bos_id)
            && tok_ink.is_control_token(tok_ink.eot_id)
            && tok_ink.is_stop_token(tok_ink.eos_id)
            && tok_ink.is_stop_token(tok_ink.eot_id)
            && !tok_ink.is_stop_token(tok_ink.eom_id)
            && tok_ink.decode(&sp_ids, false) == format!("{MUSE_BOS_STR}{special_sample}")
            && !tok_ink.decode(&sp_ids, true).contains(MUSE_START_STR),
        "special control tokens encode/decode and honor skip_control_tokens + stop predicates",
        || format!("sp_ids={sp_ids:?}"),
    )?;
    checks += 1;

    let efforts = [
        ("low", MuseReasoningEffort::Low, 8usize),
        ("medium", MuseReasoningEffort::Medium, 32usize),
        ("high", MuseReasoningEffort::High, 256usize),
        ("xhigh", MuseReasoningEffort::XHigh, 512usize),
    ];
    for (ei, &(name, expected, budget)) in efforts.iter().enumerate() {
        let parsed = MuseReasoningEffort::parse(name);
        check_invariant(
            SUITE,
            scenario,
            seed,
            50 + ei as u64,
            parsed == Ok(expected) && expected.strength_budget() == budget,
            "MuseReasoningEffort parse & strength budget match spec",
            || format!("name={name} parsed={parsed:?}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        55,
        MuseReasoningEffort::parse("ultra").is_err(),
        "invalid reasoning_effort fails explicitly",
        || "expected Err".to_string(),
    )?;
    checks += 1;

    let tools = vec![MuseToolDef {
        name: "search_docs".to_string(),
        description: "Look up <docs> & specs".to_string(),
        parameters_json: "{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}".to_string(),
    }];
    let msgs = vec![
        MuseChatMessage {
            role: "system".to_string(),
            content: "Keep Reasoning effort concise; escape <|eot|> safely.".to_string(),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        },
        MuseChatMessage {
            role: "user".to_string(),
            content: "Find Muse SWA window".to_string(),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        },
        MuseChatMessage {
            role: "assistant".to_string(),
            content: "Checking docs now.".to_string(),
            reasoning_content: Some("Need to call search_docs.".to_string()),
            name: None,
            tool_call_id: None,
            tool_calls: vec![MuseToolCall {
                id: "call_0".to_string(),
                name: "search_docs".to_string(),
                arguments_json: "{\"q\":\"swa\"}".to_string(),
            }],
        },
        MuseChatMessage {
            role: "tool".to_string(),
            content: "swa=2048".to_string(),
            reasoning_content: None,
            name: Some("search_docs".to_string()),
            tool_call_id: Some("call_0".to_string()),
            tool_calls: Vec::new(),
        },
    ];
    let effort_choice = efforts[rng.next_usize(efforts.len())].1;
    let opts = MuseChatTemplateOptions {
        reasoning_effort: effort_choice,
        cutoff_date: "2026-02-28".to_string(),
        current_date: Some("2026-06-01".to_string()),
        add_generation_prompt: true,
    };
    let prompt = render_muse_chat_prompt(&msgs, &tools, &opts);
    check_invariant(
        SUITE,
        scenario,
        seed,
        60,
        prompt.starts_with(MUSE_BOS_STR)
            && prompt.contains(&format!("Reasoning strength: {}.", effort_choice.strength_budget()))
            && prompt.contains("Reasoning strength concise; escape < |eot|> safely.")
            && prompt.contains("Current date: 2026-06-01.")
            && prompt.contains("assistant to=self<|message|>Need to call search_docs.<|eom|>")
            && prompt.contains("assistant to=commentary<|message|>Checking docs now.<|eom|>")
            && prompt.contains("assistant to=search_docs<|message|><atem:function_calls>")
            && prompt.contains("<atem:parameter name=\"q\">swa</atem:parameter>")
            && !prompt.contains("<atem:parameter name=\"arguments\">")
            && prompt.contains("<tool_output name=\"search_docs\">\nswa=2048\n</tool_output>")
            && prompt.ends_with("<|start|>assistant"),
        "render_muse_chat_prompt emits flat <atem:parameter> tags without synthetic arguments wrapper",
        || format!("prompt={prompt}"),
    )?;
    checks += 1;

    let arg_val = format!("query_{}", rng.next_u32() % 1000);
    let raw_out = format!(
        " to=self{MUSE_MESSAGE_STR}step 1 &lt;plan&gt;{MUSE_EOM_STR}\
         {MUSE_START_STR}assistant to=commentary{MUSE_MESSAGE_STR}Looking it up.{MUSE_EOM_STR}\
         {MUSE_START_STR}assistant to=search_docs{MUSE_MESSAGE_STR}\
         <atem:function_calls>\n\
         <atem:invoke name=\"search_docs\">\n\
         <atem:parameter name=\"q\">{arg_val}</atem:parameter>\n\
         <atem:parameter name=\"limit\">true</atem:parameter>\n\
         <atem:parameter name=\"tags\">[\"swa\",\"nope\"]</atem:parameter>\n\
         </atem:invoke>\n\
         </atem:function_calls>{MUSE_EOM_STR}\
         {MUSE_START_STR}assistant to=calc_fn{MUSE_MESSAGE_STR}\
         <atem:function_calls><atem:invoke><atem:parameter name=\"x\">42</atem:parameter></atem:invoke></atem:function_calls>{MUSE_EOM_STR}\
         {MUSE_START_STR}assistant to=user{MUSE_MESSAGE_STR}Final answer: 2048.{MUSE_EOT_STR}"
    );
    let parsed = parse_muse_assistant_output(&raw_out);
    let plain_parsed = parse_muse_assistant_output("plain answer<|eot|><|eom|>");
    check_invariant(
        SUITE,
        scenario,
        seed,
        61,
        parsed.reasoning_content == "step 1 &lt;plan&gt;"
            && parsed.commentary == "Looking it up."
            && parsed.content == "Final answer: 2048."
            && parsed.tool_calls.len() == 2
            && parsed.tool_calls[0].id == "call_muse_0"
            && parsed.tool_calls[0].name == "search_docs"
            && parsed.tool_calls[0].arguments_json
                == format!("{{\"q\":\"{arg_val}\",\"limit\":true,\"tags\":[\"swa\",\"nope\"]}}")
            && parsed.tool_calls[1].id == "call_muse_1"
            && parsed.tool_calls[1].name == "calc_fn"
            && parsed.tool_calls[1].arguments_json == "{\"x\":\"42\"}"
            && plain_parsed.content == "plain answer"
            && plain_parsed.tool_calls.is_empty(),
        "parse_muse_assistant_output separates to=self, to=commentary, <atem:function_calls>, and to=user",
        || format!("parsed={parsed:?} plain={plain_parsed:?}"),
    )?;
    fold_trace(&mut digest, parsed.tool_calls.len() as u64);
    checks += 1;

    let wrapped_raw = format!(
        " to=self{MUSE_MESSAGE_STR}inspect files{MUSE_EOM_STR}\
         {MUSE_START_STR}assistant to=read_file{MUSE_MESSAGE_STR}\
         <atem:function_calls><atem:invoke name=\"read_file\">\
         <atem:parameter name=\"arguments\">{{\"path\":\"data/overrides.json\",\"max_lines\":\"42\"}}</atem:parameter>\
         </atem:invoke></atem:function_calls>{MUSE_EOM_STR}\
         {MUSE_START_STR}assistant to=read_file{MUSE_MESSAGE_STR}\
         <atem:function_calls><atem:invoke name=\"read_file\">\
         <atem:parameter name=\"path\">data/{arg_val}.json</atem:parameter>\
         <atem:parameter name=\"max_lines\">17</atem:parameter>\
         </atem:invoke></atem:function_calls>{MUSE_EOM_STR}\
         {MUSE_START_STR}assistant to=run_cli{MUSE_MESSAGE_STR}\
         <atem:function_calls><atem:invoke name=\"run_cli\">\
         <atem:parameter name=\"arguments\">{{\"verbose\":true}}</atem:parameter>\
         </atem:invoke></atem:function_calls>{MUSE_EOT_STR}"
    );
    let unwrapped_default = parse_muse_assistant_output(&wrapped_raw);
    let selective_keep =
        parse_muse_assistant_output_with_arg_unwrap(&wrapped_raw, |name| name == "run_cli");
    let srv_tools = vec![
        ToolSpec {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters_json: "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"max_lines\":{\"type\":\"integer\"}}}".to_string(),
        },
        ToolSpec {
            name: "run_cli".to_string(),
            description: "Invoke CLI with explicit arguments object".to_string(),
            parameters_json: "{\"type\":\"object\",\"properties\":{\"arguments\":{\"type\":\"object\"}}}".to_string(),
        },
    ];
    let srv_parsed = parse_muse_completion_with_tools(&wrapped_raw, true, &srv_tools);
    check_invariant(
        SUITE,
        scenario,
        seed,
        62,
        unwrapped_default.tool_calls.len() == 3
            && !unwrapped_default.tool_calls[0].arguments_json.contains("\"arguments\"")
            && unwrapped_default.tool_calls[0].arguments_json
                == "{\"max_lines\":\"42\",\"path\":\"data/overrides.json\"}"
            && unwrapped_default.tool_calls[2].arguments_json == "{\"verbose\":true}"
            && selective_keep.tool_calls.len() == 3
            && selective_keep.tool_calls[0].arguments_json
                == "{\"max_lines\":\"42\",\"path\":\"data/overrides.json\"}"
            && selective_keep.tool_calls[2].arguments_json
                == "{\"arguments\":{\"verbose\":true}}"
            && srv_parsed.tool_calls.len() == 3
            && srv_parsed.tool_calls[0].arguments_json
                == "{\"max_lines\":42,\"path\":\"data/overrides.json\"}"
            && srv_parsed.tool_calls[1].arguments_json
                == format!("{{\"max_lines\":17,\"path\":\"data/{arg_val}.json\"}}")
            && srv_parsed.tool_calls[2].arguments_json == "{\"arguments\":{\"verbose\":true}}",
        "Muse <atem:> tool parser never double-wraps arguments unless tool schema declares an arguments param, and coerces schema types",
        || {
            format!(
                "default={:?} keep={:?} srv={:?}",
                unwrapped_default.tool_calls, selective_keep.tool_calls, srv_parsed.tool_calls
            )
        },
    )?;
    fold_trace(&mut digest, srv_parsed.tool_calls.len() as u64);
    checks += 1;

    Ok((checks, digest))
}

fn run_gguf_config_roundtrip_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "muse_gguf_config_roundtrip";
    let mut checks = 0u64;
    let mut digest = 0u64;

    for (mi, &trailing_unit_dims) in [false, true].iter().enumerate() {
        let target_bytes = build_synth_muse_gguf_bytes(seed ^ (mi as u64), trailing_unit_dims);
        let draft_bytes = build_synth_dflash2_gguf_bytes(seed ^ (mi as u64), trailing_unit_dims);
        let t_guard = TempFileGuard::new(
            if trailing_unit_dims {
                "muse_dst_t_nd4"
            } else {
                "muse_dst_t"
            },
            seed,
            "gguf",
        );
        let d_guard = TempFileGuard::new(
            if trailing_unit_dims {
                "muse_dst_d_nd4"
            } else {
                "muse_dst_d"
            },
            seed,
            "gguf",
        );
        std::fs::write(t_guard.path(), &target_bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mi as u64, "write_t", e.to_string()))?;
        std::fs::write(d_guard.path(), &draft_bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mi as u64, "write_d", e.to_string()))?;

        let t_gguf = GgufModel::open(t_guard.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mi as u64, "open_t", e.to_string()))?;
        let d_gguf = GgufModel::open(d_guard.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mi as u64, "open_d", e.to_string()))?;

        let cfg = MuseConfig::from_gguf(&t_gguf)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mi as u64, "cfg_t", e))?;
        let tmap = MuseTensorMap::from_gguf(&t_gguf, &cfg)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mi as u64, "tmap_t", e))?;
        let dcfg = DFlash2Config::from_gguf(&d_gguf)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mi as u64, "cfg_d", e))?;
        let dmap = DFlash2TensorMap::from_gguf(&d_gguf, &dcfg)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mi as u64, "dmap_d", e))?;

        let rt = MuseRuntimeConfig {
            max_context: cfg.max_context,
            max_slots: 4,
            kv_quant: MuseKvQuant::Q8_0,
            host_stage_token_embd: true,
            enable_dflash2: true,
            dflash2_n_max: dcfg.max_draft_tokens(),
            enable_hybridspec: true,
            enable_cuda_graphs: true,
            deterministic: false,
            hist1024_sampling: true,
            ..MuseRuntimeConfig::default()
        };
        let budget = plan_muse_vram_budget(&cfg, &tmap, Some(&dcfg), Some(&dmap), &rt)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mi as u64, "budget", e))?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + mi as u64,
            dcfg.validate(&cfg).is_ok()
                && cfg.n_layers == MINI_MUSE_LAYERS
                && cfg.num_swa_layers() == 3
                && cfg.num_full_layers() == 1
                && tmap.total_tensor_count == 3 + MINI_MUSE_LAYERS * 14
                && dcfg.n_layers == MINI_DFLASH2_LAYERS
                && dmap.total_tensor_count == 6 + MINI_DFLASH2_LAYERS * 15
                && budget.fits_target_cap
                && budget.zone_b_bytes == 0
                && budget.optane_dax_bytes == 0,
            "synthetic Muse + DFlash2 GGUF roundtrips config, nd=4 tensor map, and pure-VRAM budget",
            || format!("nd4={trailing_unit_dims} budget={budget:?}"),
        )?;
        fold_trace(&mut digest, tmap.total_bytes as u64);
        fold_trace(&mut digest, dmap.total_bytes as u64);
        checks += 1;
    }

    Ok((checks, digest))
}

const DST_VOCAB: usize = 32;
const DST_EOS: i32 = 31;
const DST_MAX_BLOCKS: usize = 12;
const DST_MAX_RINGS: usize = 4;
const DST_SWA_WINDOW: usize = 32;

struct MuseSimRunner {
    pool: PagedKvPool,
    rng: SimRng,
    prefix_hits: u64,
    spec_rounds: u64,
    spec_rollbacks: u64,
    inject_oom_every: u64,
    step_counter: u64,
}

impl MuseSimRunner {
    fn new(seed: u64) -> Self {
        let swa_pattern: Vec<bool> = (0..12).map(|il| il % 4 != 3).collect();
        let mut pool = PagedKvPool::new(
            swa_pattern,
            DST_SWA_WINDOW,
            KvDtype::Q8,
            DST_MAX_BLOCKS,
            DST_MAX_RINGS,
        );
        pool.radix.set_max_swa_cache_bytes(256);
        Self {
            pool,
            rng: SimRng::new(seed ^ 0x4D55_5345_5343_4844),
            prefix_hits: 0,
            spec_rounds: 0,
            spec_rollbacks: 0,
            inject_oom_every: 19,
            step_counter: 0,
        }
    }

    fn next_expected_token(hist: &[i32]) -> i32 {
        let mut h = 0x517C_C1B7_2722_0A95u64;
        for &t in hist {
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(t as u64 + 1);
        }
        if hist.len() >= 40 && (h & 3) == 0 {
            DST_EOS
        } else {
            ((h >> 8) as usize % (DST_VOCAB - 2)) as i32 + 1
        }
    }
}

impl ModelRunner for MuseSimRunner {
    fn kv_window(&self) -> usize {
        self.pool.window
    }

    fn vocab_size(&self) -> usize {
        DST_VOCAB
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        let (seq, _swa_snaps) = self.pool.allocate_seq(prompt_tokens)?;
        if seq.cached_tokens > 0 {
            self.prefix_hits += 1;
        }
        Ok(seq)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.step_counter += 1;
        if self.inject_oom_every > 0
            && self.step_counter % self.inject_oom_every == 0
            && add_tokens > 1
        {
            return Err("muse_dst injected transient spec reserve OOM".to_string());
        }
        self.pool.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let n_blocks = full_tokens.len() / KV_BLOCK_SIZE;
        let snaps: Vec<(usize, Arc<Vec<u8>>)> = (0..n_blocks)
            .map(|bi| (bi, Arc::new(vec![(bi & 0xff) as u8; 16])))
            .collect();
        self.pool.commit_prefix(seq, full_tokens, &snaps);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.pool.free_seq(seq);
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        _anchor_pos: usize,
        _seq: &SeqKvState,
        max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        if max_draft == 0 {
            return Ok(Vec::new());
        }
        self.spec_rounds += 1;
        let k = max_draft.min(4);
        let mut out = Vec::with_capacity(k);
        let mut cur = anchor_tok;
        for j in 0..k {
            let tok = if self.rng.chance(2, 3) {
                ((cur.wrapping_mul(3) + j as i32 + 1).rem_euclid((DST_VOCAB - 2) as i32)) + 1
            } else {
                DST_EOS - 1
            };
            out.push(DraftCandidate {
                token_id: tok,
                q_dist: Vec::new(),
            });
            cur = tok;
        }
        Ok(out)
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        if new_len < seq.seq_len {
            self.spec_rollbacks += 1;
        }
        self.pool.rollback_seq(seq, new_len);
        Ok(())
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let mut logits = vec![-10.0f32; logit_rows.len() * DST_VOCAB];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let expected = Self::next_expected_token(tok_histories[bi]);
            logits[out_i * DST_VOCAB + expected as usize] = 10.0;
        }
        Ok(logits)
    }
}

struct ReqTracker {
    rx: Receiver<StepDelta>,
    prompt: Vec<i32>,
    generated: Vec<i32>,
    max_tokens: usize,
    finished: Option<FinishReason>,
    cancelled: bool,
}

fn run_multi_slot_sched_radix_seed(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "muse_multi_slot_sched_radix";
    let mut rng = SimRng::new(seed ^ 0x5241_4449_5833_3042);
    let mut checks = 0u64;
    let mut digest = 0u64;

    let sched_cfg = SchedulerConfig {
        max_slots: DST_MAX_RINGS,
        max_batch_tokens: 16,
        prefill_chunk_size: 16,
        interactive_batch_prefill_cap: 8,
        max_pending: 8,
        ..Default::default()
    };
    let mut sched = Scheduler::new(
        MuseSimRunner::new(seed),
        sched_cfg,
        Arc::new(EngineMetrics::default()),
    );

    let shared_prefix_a: Vec<i32> = (0..(KV_BLOCK_SIZE * 2)).map(|i| (i % 13) as i32 + 1).collect();
    let shared_prefix_b: Vec<i32> = (0..KV_BLOCK_SIZE).map(|i| (i % 7) as i32 + 10).collect();

    let mut next_req_id = 1u64;
    let mut trackers: Vec<ReqTracker> = Vec::new();
    let total_steps = ticks.clamp(48, 220);

    for step in 0..total_steps {
        let allow_submit = if step == 0 || step == 6 {
            true
        } else {
            step > 6
                && step < total_steps.saturating_sub(24)
                && trackers.len() < 14
                && rng.chance(1, 3)
        };
        if allow_submit {
            let mode = if step == 0 || step == 6 {
                0
            } else {
                rng.next_usize(4)
            };
            let mut prompt = match mode {
                0 => shared_prefix_a.clone(),
                1 => {
                    let mut p = shared_prefix_a.clone();
                    p.push(20 + rng.range_i32(0, 5));
                    p
                }
                2 => {
                    let mut p = shared_prefix_b.clone();
                    p.extend_from_slice(&[5, 6, 7]);
                    p
                }
                _ => (0..rng.range_usize(4, KV_BLOCK_SIZE + 5))
                    .map(|_| rng.range_i32(1, 25))
                    .collect(),
            };
            if prompt.is_empty() {
                prompt.push(1);
            }
            let max_tokens = if step == 0 { 8 } else { rng.range_usize(3, 12) };
            let priority = if rng.chance(2, 3) {
                Priority::Interactive
            } else {
                Priority::Batch
            };
            let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
            let req_id = next_req_id;
            let res = sched.submit(RequestSubmission {
                req_id,
                priority,
                prompt_tokens: prompt.clone(),
                sampling: SamplingParams {
                    max_tokens,
                    stop_tokens: vec![DST_EOS],
                    ..Default::default()
                },
                tx,
            });
            if res.is_ok() {
                next_req_id += 1;
                trackers.push(ReqTracker {
                    rx,
                    prompt,
                    generated: Vec::new(),
                    max_tokens,
                    finished: None,
                    cancelled: false,
                });
            }
        }

        if step > 10 && step % 17 == 0 {
            if let Some(idx) = trackers
                .iter()
                .position(|t| t.finished.is_none() && !t.cancelled && !t.generated.is_empty())
            {
                let rid = (idx + 1) as u64;
                let _ = sched.cancel_request(rid);
                trackers[idx].cancelled = true;
            }
        }

        if sched.has_work() {
            if let Err(err) = sched.step() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step,
                    err.contains("injected transient"),
                    "scheduler step only errors on injected transient reserve OOM and rolls back cleanly",
                    || format!("unexpected sched_step error: {err}"),
                )?;
            }
        }

        for (ti, tr) in trackers.iter_mut().enumerate() {
            for delta in tr.rx.try_iter() {
                if let Some(tok) = delta.token_id() {
                    let mut hist = tr.prompt.clone();
                    hist.extend_from_slice(&tr.generated);
                    let exp_tok = MuseSimRunner::next_expected_token(&hist);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        tok == exp_tok,
                        "multi-slot speculative decode emits exact lossless greedy token",
                        || format!("req={ti} got={tok} exp={exp_tok} len={}", tr.generated.len()),
                    )?;
                    tr.generated.push(tok);
                    fold_trace(&mut digest, tok as u64);
                }
                if let Some(fr) = delta.finish_reason() {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        tr.finished.is_none() && tr.generated.len() <= tr.max_tokens,
                        "request finishes at most once within max_tokens",
                        || format!("req={ti} fr={fr:?} gen={}", tr.generated.len()),
                    )?;
                    tr.finished = Some(fr);
                }
            }
        }

        let pool = &sched.runner.pool;
        pool.check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "pool_invariants", e))?;
        let conserved = pool.free_dsa_blocks() + pool.active_dsa_blocks() + pool.cached_idle_dsa_blocks();
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            conserved == DST_MAX_BLOCKS && sched.running_len() <= DST_MAX_RINGS,
            "3:1 SWA/Full PagedKvPool conserves all blocks and respects slot cap",
            || format!("conserved={conserved} run={}", sched.running_len()),
        )?;
        checks += 1;
    }

    sched.runner.inject_oom_every = 0;
    let mut drain_guard = 0u64;
    while sched.has_work() && drain_guard < 256 {
        let _ = sched
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, total_steps + drain_guard, "drain", e))?;
        for tr in &mut trackers {
            for delta in tr.rx.try_iter() {
                if let Some(tok) = delta.token_id() {
                    tr.generated.push(tok);
                    fold_trace(&mut digest, tok as u64);
                }
                if let Some(fr) = delta.finish_reason() {
                    tr.finished = Some(fr);
                }
            }
        }
        drain_guard += 1;
    }

    let pool = &sched.runner.pool;
    pool.check_invariants()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, total_steps + drain_guard, "final_pool", e))?;
    let all_done = trackers
        .iter()
        .all(|t| t.cancelled || t.finished.is_some());
    fold_trace(&mut digest, sched.runner.spec_rounds);
    fold_trace(&mut digest, sched.runner.spec_rollbacks);
    check_invariant(
        SUITE,
        scenario,
        seed,
        total_steps + drain_guard,
        !sched.has_work()
            && pool.active_dsa_blocks() == 0
            && pool.free_swa_rings() == DST_MAX_RINGS
            && pool.free_dsa_blocks() + pool.cached_idle_dsa_blocks() == DST_MAX_BLOCKS
            && all_done
            && sched.runner.prefix_hits > 0
            && sched.runner.spec_rounds > 0,
        "drained Muse multi-slot scheduler leaks 0 blocks/0 rings and exercises radix prefix hits + spec rounds",
        || {
            format!(
                "has_work={} act={} free_rings={} hits={} spec_rounds={} rollbacks={} all_done={all_done}",
                sched.has_work(),
                pool.active_dsa_blocks(),
                pool.free_swa_rings(),
                sched.runner.prefix_hits,
                sched.runner.spec_rounds,
                sched.runner.spec_rollbacks
            )
        },
    )?;
    checks += 1;

    Ok((checks, digest))
}

fn build_synthetic_muse_hy4_tokenizer() -> Result<Hy4Tokenizer, String> {
    let mut keep = [false; 256];
    for b in 33u8..=126 {
        keep[b as usize] = true;
    }
    for b in 161u8..=172 {
        keep[b as usize] = true;
    }
    for b in 174u8..=255 {
        keep[b as usize] = true;
    }
    let mut vocab_entries = Vec::with_capacity(256);
    let mut next_extra = 0u32;
    for b in 0..=255u16 {
        let ch = if keep[b as usize] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(256 + next_extra).unwrap_or('\u{0100}');
            next_extra += 1;
            c
        };
        let s = ch.to_string();
        vocab_entries.push(format!("{}:{b}", json_escape(&s)));
    }
    let specials = [
        (256, MUSE_BOS_STR),
        (257, MUSE_EOS_STR),
        (258, MUSE_EOM_STR),
        (259, MUSE_EOT_STR),
        (260, MUSE_PAD_STR),
        (261, MUSE_START_STR),
        (262, MUSE_MESSAGE_STR),
    ];
    let added_entries: Vec<String> = specials
        .iter()
        .map(|(id, content)| {
            format!(
                "{{\"id\":{id},\"content\":{},\"special\":true}}",
                json_escape(content)
            )
        })
        .collect();
    let json = format!(
        "{{\"model\":{{\"vocab\":{{{}}},\"merges\":[]}},\"added_tokens\":[{}]}}",
        vocab_entries.join(","),
        added_entries.join(",")
    );
    Hy4Tokenizer::from_hf_tokenizer_json(&json, None)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MuseTgScriptMode {
    LongThinkUntilWrap,
    NaturalFinishToUser,
    PrematureEotInThink,
}

struct MuseThinkGuardRunner {
    pool: PagedKvPool,
    vocab: usize,
    mode: MuseTgScriptMode,
    prompt_len: usize,
    prefix: Vec<i32>,
    wrap_suffix: Vec<i32>,
    after_wrap: Vec<i32>,
    alnum: Vec<i32>,
    eot_id: i32,
}

impl MuseThinkGuardRunner {
    fn new(
        tok: &Hy4Tokenizer,
        mode: MuseTgScriptMode,
        prompt_len: usize,
        prefix: Vec<i32>,
        after_wrap: Vec<i32>,
        eot_id: i32,
    ) -> Self {
        let pool = PagedKvPool::new(vec![false], 256, KvDtype::Q8, 256, 4);
        let wrap_suffix = tok.encode_segment(MUSE_THINK_WRAP_SUFFIX, true);
        let alnum = tok.encode_segment("abcdefghijklnpqruvwxyz0123456789", false);
        Self {
            pool,
            vocab: tok.vocab_size(),
            mode,
            prompt_len,
            prefix,
            wrap_suffix,
            after_wrap,
            alnum,
            eot_id,
        }
    }

    fn pick_token(&self, hist: &[i32]) -> i32 {
        let gen_pos = hist.len().saturating_sub(self.prompt_len);
        let wrap_end = if self.wrap_suffix.is_empty() {
            None
        } else {
            hist.windows(self.wrap_suffix.len())
                .rposition(|w| w == self.wrap_suffix.as_slice())
                .map(|p| p + self.wrap_suffix.len())
        };
        match self.mode {
            MuseTgScriptMode::NaturalFinishToUser => {
                self.prefix.get(gen_pos).copied().unwrap_or(self.eot_id)
            }
            MuseTgScriptMode::LongThinkUntilWrap => {
                if let Some(we) = wrap_end {
                    let after_pos = hist.len().saturating_sub(we);
                    return self.after_wrap.get(after_pos).copied().unwrap_or(self.eot_id);
                }
                if gen_pos < self.prefix.len() {
                    return self.prefix[gen_pos];
                }
                let mut z = (hist.len() as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                self.alnum[(z as usize) % self.alnum.len()]
            }
            MuseTgScriptMode::PrematureEotInThink => {
                if let Some(we) = wrap_end {
                    let after_pos = hist.len().saturating_sub(we);
                    return self.after_wrap.get(after_pos).copied().unwrap_or(self.eot_id);
                }
                self.prefix.get(gen_pos).copied().unwrap_or(self.eot_id)
            }
        }
    }
}

impl ModelRunner for MuseThinkGuardRunner {
    fn kv_window(&self) -> usize {
        self.pool.window
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        Ok(self.pool.allocate_seq(prompt_tokens)?.0)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.pool.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.pool.free_seq(seq);
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let mut logits = vec![-10.0f32; logit_rows.len() * self.vocab];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let tid = self.pick_token(tok_histories[bi]).clamp(0, self.vocab as i32 - 1) as usize;
            logits[out_i * self.vocab + tid] = 20.0;
        }
        Ok(logits)
    }
}

fn run_muse_think_guard_case(
    tok: &Hy4Tokenizer,
    mode: MuseTgScriptMode,
    prefix: &str,
    after_wrap: &str,
    max_tokens: usize,
    think_budget_tokens: Option<usize>,
    step_limit: usize,
) -> Result<(Vec<i32>, Option<FinishReason>, Arc<EngineMetrics>), String> {
    let tg = build_think_guard(tok, DEFAULT_THINK_WRAP_FRAC)
        .ok_or_else(|| "build_think_guard returned None for Muse".to_string())?;
    let rules = build_think_guard_rules(tok);
    let eot_id = tok.encode_segment(MUSE_EOT_STR, true)[0];
    let prompt_tokens = tok.encode_segment("<|bos|><|start|>user<|message|>hi<|eot|><|start|>assistant", true);
    let runner = MuseThinkGuardRunner::new(
        tok,
        mode,
        prompt_tokens.len(),
        tok.encode_segment(prefix, true),
        tok.encode_segment(after_wrap, false),
        eot_id,
    );
    let metrics = Arc::new(EngineMetrics::default());
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 128,
            prefill_chunk_size: 128,
            interactive_batch_prefill_cap: 16,
            max_pending: 4,
            ..Default::default()
        },
        Arc::clone(&metrics),
    )
    .with_think_guard(tg)
    .with_think_guard_rules(rules);

    let (tx, rx) = mpsc::sync_channel(4096);
    sched.submit_with_think_budget(
        RequestSubmission {
            req_id: 1,
            priority: Priority::Interactive,
            prompt_tokens,
            sampling: SamplingParams {
                max_tokens,
                stop_tokens: tok.stop_tokens.clone(),
                ..Default::default()
            },
            tx,
        },
        think_budget_tokens,
    )?;

    let mut generated = Vec::new();
    let mut finish = None;
    for _ in 0..step_limit {
        if !sched.has_work() {
            break;
        }
        let _ = sched.step()?;
        for delta in rx.try_iter() {
            if let Some(tid) = delta.token_id() {
                generated.push(tid);
            }
            if let Some(fr) = delta.finish_reason() {
                finish = Some(fr);
            }
        }
    }
    Ok((generated, finish, metrics))
}

fn run_muse_think_guard_regression() -> Result<u64, SimFailure> {
    let scenario = "muse_think_guard_channel_transition";
    let seed = 0u64;
    let mut checks = 0u64;

    let tok = build_synthetic_muse_hy4_tokenizer()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "muse_hy4_tok", e))?;
    let tg = build_think_guard(&tok, DEFAULT_THINK_WRAP_FRAC)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 1, "build_think_guard", "None"))?;
    let rules = build_think_guard_rules(&tok);
    let wrap_str = tok.decode(&tg.wrap_tokens, false);
    let retry_str = tok.decode(&rules.eos_retry_tokens, false);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        tok.dialect == ChatDialect::Muse
            && tg.think_open_id.is_none()
            && tg.think_close_id == Some(258)
            && wrap_str.contains(THINK_WRAP_PROMPT_TEXT)
            && wrap_str.contains(MUSE_EOM_STR)
            && wrap_str.ends_with(MUSE_THINK_WRAP_SUFFIX)
            && !wrap_str.contains("</think>")
            && !rules.open_seqs.is_empty()
            && retry_str == format!("{MUSE_EOM_STR}{MUSE_THINK_WRAP_SUFFIX}"),
        "Muse ThinkGuard configures open_seqs, think_open_id=None, and <|eom|><|start|>assistant to=user<|message|> transition (never </think>)",
        || format!("wrap={wrap_str:?} retry={retry_str:?}"),
    )?;
    checks += 1;

    let (gen_auto, fin_auto, met_auto) = run_muse_think_guard_case(
        &tok,
        MuseTgScriptMode::LongThinkUntilWrap,
        " to=self<|message|>",
        "42",
        2048,
        None,
        2100,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "auto_wrap_case", e))?;
    let raw_auto = tok.decode(&gen_auto, false);
    let parsed_auto = parse_muse_completion_with_tools(&raw_auto, false, &[]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        11,
        fin_auto == Some(FinishReason::Stop)
            && met_auto.think_soft_closed_total.load(Ordering::Relaxed) == 1
            && met_auto.think_loop_broken_total.load(Ordering::Relaxed) == 0
            && met_auto.think_close_retried_total.load(Ordering::Relaxed) == 0
            && raw_auto.contains(&format!("{MUSE_EOM_STR}{MUSE_THINK_WRAP_SUFFIX}"))
            && !raw_auto.contains("</think>")
            && !parsed_auto.reasoning_content.is_empty()
            && parsed_auto.content == "42",
        "think_wrap=0.80 cleanly closes Muse to=self into to=user with non-empty final content",
        || {
            format!(
                "fin={fin_auto:?} soft={} loop={} retry={} content={:?}",
                met_auto.think_soft_closed_total.load(Ordering::Relaxed),
                met_auto.think_loop_broken_total.load(Ordering::Relaxed),
                met_auto.think_close_retried_total.load(Ordering::Relaxed),
                parsed_auto.content
            )
        },
    )?;
    checks += 1;

    let (gen_bud, fin_bud, met_bud) = run_muse_think_guard_case(
        &tok,
        MuseTgScriptMode::LongThinkUntilWrap,
        " to=self<|message|>",
        "budget_ok",
        256,
        Some(36),
        300,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "budget_case", e))?;
    let raw_bud = tok.decode(&gen_bud, false);
    let parsed_bud = parse_muse_completion_with_tools(&raw_bud, false, &[]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        21,
        fin_bud == Some(FinishReason::Stop)
            && met_bud.think_soft_closed_total.load(Ordering::Relaxed) == 1
            && met_bud.think_close_retried_total.load(Ordering::Relaxed) == 0
            && raw_bud.contains(&format!("{MUSE_EOM_STR}{MUSE_THINK_WRAP_SUFFIX}"))
            && !raw_bud.contains("</think>")
            && !parsed_bud.reasoning_content.is_empty()
            && parsed_bud.content == "budget_ok",
        "explicit reasoning_budget_tokens closes Muse to=self into to=user cleanly",
        || format!("fin={fin_bud:?} content={:?}", parsed_bud.content),
    )?;
    checks += 1;

    let natural_answer =
        "Clean long user answer past explicit budget without false re-entry or EOT intercept 0123456789.";
    let natural_script = format!(
        " to=self<|message|>brief thought{MUSE_EOM_STR}{MUSE_THINK_WRAP_SUFFIX}{natural_answer}"
    );
    let (gen_nat, fin_nat, met_nat) = run_muse_think_guard_case(
        &tok,
        MuseTgScriptMode::NaturalFinishToUser,
        &natural_script,
        "",
        256,
        Some(32),
        300,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "natural_case", e))?;
    let raw_nat = tok.decode(&gen_nat, false);
    let parsed_nat = parse_muse_completion_with_tools(&raw_nat, false, &[]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        31,
        fin_nat == Some(FinishReason::Stop)
            && met_nat.think_soft_closed_total.load(Ordering::Relaxed) == 0
            && met_nat.think_loop_broken_total.load(Ordering::Relaxed) == 0
            && met_nat.think_close_retried_total.load(Ordering::Relaxed) == 0
            && !raw_nat.contains(THINK_WRAP_PROMPT_TEXT)
            && parsed_nat.reasoning_content == "brief thought"
            && parsed_nat.content == natural_answer,
        "natural Muse to=self -> to=user -> <|eot|> never re-enters InThink, never wraps mid-answer, and never intercepts <|eot|>",
        || {
            format!(
                "fin={fin_nat:?} soft={} retry={} content={:?}",
                met_nat.think_soft_closed_total.load(Ordering::Relaxed),
                met_nat.think_close_retried_total.load(Ordering::Relaxed),
                parsed_nat.content
            )
        },
    )?;
    checks += 1;

    let (gen_eot, fin_eot, met_eot) = run_muse_think_guard_case(
        &tok,
        MuseTgScriptMode::PrematureEotInThink,
        " to=self<|message|>half_thought",
        "recovered",
        256,
        None,
        300,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40, "premature_eot_case", e))?;
    let raw_eot = tok.decode(&gen_eot, false);
    let parsed_eot = parse_muse_completion_with_tools(&raw_eot, false, &[]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        41,
        fin_eot == Some(FinishReason::Stop)
            && met_eot.think_close_retried_total.load(Ordering::Relaxed) == 1
            && raw_eot.contains(&format!("{MUSE_EOM_STR}{MUSE_THINK_WRAP_SUFFIX}"))
            && parsed_eot.reasoning_content == "half_thought"
            && parsed_eot.content == "recovered",
        "premature <|eot|> inside Muse to=self injects full <|eom|><|start|>assistant to=user<|message|> recovery sequence",
        || {
            format!(
                "fin={fin_eot:?} retry={} reason={:?} content={:?}",
                met_eot.think_close_retried_total.load(Ordering::Relaxed),
                parsed_eot.reasoning_content,
                parsed_eot.content
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    report.checks_passed += run_static_config_and_vram_invariants()?;
    report.checks_passed += run_muse_think_guard_regression()?;

    let ticks = cfg.ticks;
    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |_idx, seed| {
        let (c1, d1) = run_tokenizer_and_atem_seed(seed)?;
        let (c2, d2) = run_multi_slot_sched_radix_seed(seed, ticks)?;
        let mut combined = 0u64;
        fold_trace(&mut combined, d1);
        fold_trace(&mut combined, d2);
        Ok((c1 + c2, combined))
    })?;

    for &(c, _) in &per_seed {
        report.seeds_run += 1;
        report.ticks_total += ticks;
        report.checks_passed += c;
    }

    if let Some((&seed0, &(_, exp_digest))) = cfg.seeds.first().zip(per_seed.first()) {
        let (_, r1) = run_tokenizer_and_atem_seed(seed0)?;
        let (_, r2) = run_multi_slot_sched_radix_seed(seed0, ticks)?;
        let mut replay = 0u64;
        fold_trace(&mut replay, r1);
        fold_trace(&mut replay, r2);
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed0,
            0,
            replay == exp_digest,
            "muse_dst deterministic replay digest matches bit-exact",
            || format!("replay=0x{replay:016x} exp=0x{exp_digest:016x}"),
        )?;
        report.checks_passed += 1;
    }

    for &seed in cfg.heavy_seeds() {
        let (cg, _) = run_gguf_config_roundtrip_seed(seed)?;
        report.checks_passed += cg;
    }

    Ok(report)
}
