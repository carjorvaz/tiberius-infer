use std::collections::{BTreeMap, BTreeSet};

use ti_moe::dax_throttle::{
    DaxThrottleConfig, DEFAULT_DAX_MAX_READ_MB_PER_S, DEFAULT_DAX_THROTTLE_TEMP_C,
};
use ti_moe::gguf_config::{GgufMetaVal, SliceMetaSource};
use ti_moe::vcache_policy::VcachePolicyConfig;
use ti_nemochonk::config::{
    parse_hybrid_layer_pattern, plan_nemochonk_memory_budget, ExpertGatingFunc,
    NemoChonkBlockRole, NemoChonkBudgetInput, NemoChonkConfig, NemoChonkFfnKind, NemoChonkKvQuant,
    NemoChonkMixerKind, NemoChonkRuntimeConfig, NemoChonkTierTopology, NemoChonkTrack,
    NemoChonkVariant, RouterBiasSpace, NEMOCHONK_CUDA_SLAB_BYTES,
    NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB, NEMOCHONK_FLASH_DECAY_MIN, NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
    NEMOCHONK_SYS_RAM_HARD_CAP_MIB, NEMOCHONK_VRAM_HARD_CAP_MIB, NEMOCHONK_ZONE_A_CAP_MIB,
};
use ti_nemochonk::runtime::span_prefill::{
    build_span_expert_buckets, plan_span_layer_moe, select_borrow_candidates, BorrowedVramSlot,
    SpanPrefillConfig, VcacheBorrowState,
};
use ti_nemochonk::vcache::NemoChonkVcache;

use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
};

const SUITE: &str = "nemochonk_dst";

#[inline]
fn fold_trace(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

fn config_to_u32_vec(v: &[usize]) -> Vec<u32> {
    v.iter().map(|&x| x as u32).collect()
}

fn roundtrip_meta_source(cfg: &NemoChonkConfig) -> Result<NemoChonkConfig, String> {
    let kv_u32 = config_to_u32_vec(&cfg.n_head_kv_per_layer);
    let ff_u32 = config_to_u32_vec(&cfg.feed_forward_length);
    let exp_ff_u32 = config_to_u32_vec(&cfg.expert_feed_forward_length);
    let bias_str = cfg.router_bias_space.as_str();
    let mut entries: Vec<(&str, GgufMetaVal<'_>)> = vec![
        ("general.architecture", GgufMetaVal::Str("nemochonk")),
        ("nemochonk.block_count", GgufMetaVal::U32(cfg.block_count() as u32)),
        (
            "nemochonk.nextn_predict_layers",
            GgufMetaVal::U32(cfg.n_layer_nextn as u32),
        ),
        (
            "nemochonk.context_length",
            GgufMetaVal::U32(cfg.context_length as u32),
        ),
        (
            "nemochonk.embedding_length",
            GgufMetaVal::U32(cfg.n_embd as u32),
        ),
        ("nemochonk.vocab_size", GgufMetaVal::U32(cfg.vocab_size as u32)),
        ("nemochonk.feed_forward_length", GgufMetaVal::U32Array(&ff_u32)),
        (
            "nemochonk.expert_feed_forward_length",
            GgufMetaVal::U32Array(&exp_ff_u32),
        ),
        (
            "nemochonk.attention.head_count",
            GgufMetaVal::U32(cfg.n_head as u32),
        ),
        (
            "nemochonk.attention.head_count_kv",
            GgufMetaVal::U32Array(&kv_u32),
        ),
        (
            "nemochonk.attention.key_length",
            GgufMetaVal::U32(cfg.head_dim as u32),
        ),
        (
            "nemochonk.attention.value_length",
            GgufMetaVal::U32(cfg.value_head_dim as u32),
        ),
        ("nemochonk.rope.freq_base", GgufMetaVal::F32(cfg.rope_freq_base)),
        (
            "nemochonk.attention.layer_norm_rms_epsilon",
            GgufMetaVal::F32(cfg.rms_eps),
        ),
        (
            "nemochonk.attention.layer_norm_epsilon",
            GgufMetaVal::F32(cfg.ln_eps),
        ),
        (
            "nemochonk.attention.indexer.head_count",
            GgufMetaVal::U32(cfg.indexer_n_head as u32),
        ),
        (
            "nemochonk.attention.indexer.key_length",
            GgufMetaVal::U32(cfg.indexer_head_dim as u32),
        ),
        (
            "nemochonk.attention.indexer.top_k",
            GgufMetaVal::U32(cfg.indexer_top_k as u32),
        ),
        (
            "nemochonk.ssm.conv_kernel",
            GgufMetaVal::U32(cfg.ssm_conv_kernel as u32),
        ),
        (
            "nemochonk.ssm.group_count",
            GgufMetaVal::U32(cfg.ssm_group_count as u32),
        ),
        (
            "nemochonk.ssm.state_size",
            GgufMetaVal::U32(cfg.ssm_state_size as u32),
        ),
        (
            "nemochonk.ssm.time_step_rank",
            GgufMetaVal::U32(cfg.ssm_time_step_rank as u32),
        ),
        (
            "nemochonk.ssm.inner_size",
            GgufMetaVal::U32(cfg.ssm_inner_size as u32),
        ),
        (
            "nemochonk.hyper_connection.count",
            GgufMetaVal::U32(cfg.wide_stream_count as u32),
        ),
        ("nemochonk.expert_count", GgufMetaVal::U32(cfg.n_expert as u32)),
        (
            "nemochonk.expert_used_count",
            GgufMetaVal::U32(cfg.n_expert_used as u32),
        ),
        (
            "nemochonk.expert_shared_count",
            GgufMetaVal::U32(cfg.n_expert_shared as u32),
        ),
        (
            "nemochonk.moe_latent_size",
            GgufMetaVal::U32(cfg.moe_latent_size as u32),
        ),
        (
            "nemochonk.expert_weights_scale",
            GgufMetaVal::F32(cfg.routed_scaling_factor),
        ),
        (
            "nemochonk.expert_weights_norm",
            GgufMetaVal::Bool(cfg.norm_topk_prob),
        ),
        (
            "nemochonk.expert_gating_func",
            GgufMetaVal::U32(cfg.expert_gating_func.as_u32()),
        ),
        ("nemochonk.router_bias_space", GgufMetaVal::Str(bias_str)),
        (
            "tokenizer.ggml.pre",
            GgufMetaVal::Str(cfg.tokenizer_pre.as_str()),
        ),
        ("tokenizer.ggml.bos_token_id", GgufMetaVal::U32(cfg.bos_token_id)),
        ("tokenizer.ggml.eos_token_id", GgufMetaVal::U32(cfg.eos_token_id)),
        (
            "tokenizer.ggml.unknown_token_id",
            GgufMetaVal::U32(cfg.unk_token_id),
        ),
        (
            "tokenizer.ggml.padding_token_id",
            GgufMetaVal::U32(cfg.pad_token_id),
        ),
    ];
    if cfg.ssm_decay_min < 0.0 {
        entries.push(("nemochonk.ssm.decay_min", GgufMetaVal::F32(cfg.ssm_decay_min)));
    }
    let src = SliceMetaSource(&entries);
    NemoChonkConfig::from_meta_source(&src, None, Some(cfg.mtp_has_shortcut))
        .map_err(|e| e.to_string())
}

fn run_static_invariants_once() -> Result<u64, SimFailure> {
    let scenario = "nemochonk_static_invariants";
    let seed = 0u64;
    let mut checks = 0u64;

    let nano = NemoChonkConfig::official_nano_95b();
    let nano_dense: Vec<usize> = (0..nano.n_layer)
        .filter(|&il| nano.is_dense_layer(il))
        .collect();
    let nano_none: Vec<usize> = (0..nano.n_layer)
        .filter(|&il| nano.is_ffn_none_layer(il))
        .collect();
    let nano_attn: Vec<usize> = (0..nano.n_layer)
        .filter(|&il| nano.is_mqa_dsa_layer(il))
        .collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        nano.validate().is_ok()
            && nano.variant() == NemoChonkVariant::Nano95B
            && nano.block_count() == 41
            && nano.n_layer == 40
            && nano.n_layer_nextn == 1
            && nano.n_gdp_layers() == 32
            && nano.n_mqa_dsa_layers() == 8
            && nano.n_total_mqa_dsa_layers() == 9
            && nano.n_dense_layers() == 4
            && nano.n_ffn_none_layers() == 8
            && nano.n_trunk_moe_layers() == 28
            && nano.n_total_moe_layers() == 29
            && nano_dense == [0, 1, 38, 39]
            && nano_none == [2, 6, 11, 16, 21, 26, 31, 35]
            && nano_attn == [3, 7, 12, 17, 22, 27, 32, 36]
            && nano.router_bias_space == RouterBiasSpace::Score
            && nano.ssm_decay_min == 0.0
            && nano.mtp_has_shortcut
            && nano.gdp_conv_channels() == 16_896
            && nano.gdp_state_bytes_per_seq_f32() == 31_653_888
            && nano.kv_and_indexer_bytes_per_tok(NemoChonkKvQuant::F16) == 11_520
            && nano.mxfp4_expert_bytes(3) == Some(3_342_336),
        "NemoChonk Nano-95B geometry and byte footprints match verified GGUF spec",
        || format!("nano={nano:?}"),
    )?;
    checks += 1;

    let flash = NemoChonkConfig::official_flash_422b();
    let flash_dense: Vec<usize> = (0..flash.n_layer)
        .filter(|&il| flash.is_dense_layer(il))
        .collect();
    let flash_none: Vec<usize> = (0..flash.n_layer)
        .filter(|&il| flash.is_ffn_none_layer(il))
        .collect();
    let flash_attn: Vec<usize> = (0..flash.n_layer)
        .filter(|&il| flash.is_mqa_dsa_layer(il))
        .collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        flash.validate().is_ok()
            && flash.variant() == NemoChonkVariant::Flash422B
            && flash.block_count() == 53
            && flash.n_layer == 52
            && flash.n_layer_nextn == 1
            && flash.n_gdp_layers() == 40
            && flash.n_mqa_dsa_layers() == 12
            && flash.n_total_mqa_dsa_layers() == 13
            && flash.n_dense_layers() == 4
            && flash.n_ffn_none_layers() == 12
            && flash.n_trunk_moe_layers() == 36
            && flash.n_total_moe_layers() == 37
            && flash_dense == [0, 1, 50, 51]
            && flash_none == [2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47]
            && flash_attn == [3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48]
            && flash.router_bias_space == RouterBiasSpace::Logit
            && flash.ssm_decay_min == NEMOCHONK_FLASH_DECAY_MIN
            && !flash.mtp_has_shortcut
            && flash.gdp_conv_channels() == 28_160
            && flash.gdp_state_bytes_per_seq_f32() == 65_945_600
            && flash.kv_and_indexer_bytes_per_tok(NemoChonkKvQuant::F16) == 16_640
            && flash.mxfp4_expert_bytes(3) == Some(11_698_176),
        "NemoChonk Flash-422B geometry and byte footprints match verified GGUF spec",
        || format!("flash={flash:?}"),
    )?;
    checks += 1;

    let nano_rt = roundtrip_meta_source(&nano)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "Nano GGUF meta roundtrip", e))?;
    let flash_rt = roundtrip_meta_source(&flash)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "Flash GGUF meta roundtrip", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        nano_rt == nano && flash_rt == flash,
        "GGUF metadata source roundtrip reproduces official Nano and Flash configs bit-exact",
        || "meta source mismatch".to_string(),
    )?;
    checks += 1;

    let nano_mtp = nano.block_spec(40);
    let flash_mtp = flash.block_spec(52);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        matches!(
            nano_mtp,
            Some(b) if b.role == NemoChonkBlockRole::Mtp { mtp_index: 0 }
                && b.mixer == NemoChonkMixerKind::SparseMqaDsa
                && b.ffn == NemoChonkFfnKind::LatentMoE { expert_ff: 4096, shortcut: true }
        ) && matches!(
            flash_mtp,
            Some(b) if b.role == NemoChonkBlockRole::Mtp { mtp_index: 0 }
                && b.mixer == NemoChonkMixerKind::SparseMqaDsa
                && b.ffn == NemoChonkFfnKind::LatentMoE { expert_ff: 7168, shortcut: false }
        ),
        "MTP typestate block specs distinguish Nano shortcut MoE vs Flash standard MoE",
        || format!("nano_mtp={nano_mtp:?} flash_mtp={flash_mtp:?}"),
    )?;
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        parse_hybrid_layer_pattern("", 128, 64, 3).is_err()
            && parse_hybrid_layer_pattern("-M", 128, 64, 3).is_err()
            && parse_hybrid_layer_pattern("M--", 128, 64, 3).is_err()
            && parse_hybrid_layer_pattern("MX", 128, 64, 3).is_err()
            && RouterBiasSpace::parse("invalid").is_err()
            && ExpertGatingFunc::from_gguf_u32(1).is_err()
            && NemoChonkTrack::parse("nemochonk-nano-mxfp4-mtp") == Ok(NemoChonkTrack::NanoMxfp4Mtp)
            && NemoChonkTrack::parse("nemochonk-flash-mxfp4") == Ok(NemoChonkTrack::FlashMxfp4)
            && !NemoChonkTrack::NanoMxfp4.allows_optane_dax()
            && NemoChonkTrack::FlashMxfp4.allows_optane_dax(),
        "pattern, bias space, gating func, and track parsers enforce strict typestate",
        || "parser check failed".to_string(),
    )?;
    checks += 1;

    let mut env_ok = BTreeMap::new();
    env_ok.insert("TI_NEMOCHONK_THREADS", "12");
    env_ok.insert("TI_NEMOCHONK_VRAM_CAP_MIB", "21504");
    env_ok.insert("TI_NEMOCHONK_ZONE_A_CAP_MIB", "130048");
    env_ok.insert("TI_NEMOCHONK_OPTANE_MAX_MB_S", "11000");
    env_ok.insert("TI_NEMOCHONK_OPTANE_THROTTLE_C", "72");
    env_ok.insert("TI_NEMOCHONK_KV_QUANT", "f16");
    env_ok.insert("TI_NEMOCHONK_MTP_DEPTH", "3");
    env_ok.insert("TI_NEMOCHONK_VCACHE_MODE", "global");
    let parsed_ok =
        NemoChonkRuntimeConfig::parse_from(|k| env_ok.get(k).map(|s| (*s).to_string()));
    let mut env_bad_vram = env_ok.clone();
    env_bad_vram.insert("TI_NEMOCHONK_VRAM_CAP_MIB", "22000");
    let mut env_bad_mtp = env_ok.clone();
    env_bad_mtp.insert("TI_NEMOCHONK_MTP_DEPTH", "4");
    let mut env_bad_temp = env_ok.clone();
    env_bad_temp.insert("TI_NEMOCHONK_OPTANE_THROTTLE_C", "75");
    let mut env_bad_bw = env_ok;
    env_bad_bw.insert("TI_NEMOCHONK_OPTANE_MAX_MB_S", "15000");
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        parsed_ok
            .as_ref()
            .is_ok_and(|c| c.dax_throttle_config().is_ok())
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_vram.get(k).map(|s| (*s).to_string()))
                .is_err()
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_mtp.get(k).map(|s| (*s).to_string()))
                .is_err()
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_temp.get(k).map(|s| (*s).to_string()))
                .is_err()
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_bw.get(k).map(|s| (*s).to_string()))
                .is_err(),
        "NemoChonkRuntimeConfig parses valid env and rejects cap/MTP/thermal violations",
        || format!("parsed_ok={parsed_ok:?}"),
    )?;
    checks += 1;

    let nano_exp = nano.mxfp4_expert_bytes(3).unwrap_or(0);
    let nano_inp = NemoChonkBudgetInput {
        dense_vram_bytes: 8_245 * 1024 * 1024,
        token_embd_host_bytes: 1_536 * 1024 * 1024,
        total_routed_bytes: nano.n_total_moe_layers() * nano.n_expert * nano_exp,
        mean_expert_bytes: nano_exp,
        max_context: 32_768,
        max_slots: 4,
        kv_quant: NemoChonkKvQuant::F16,
        mtp_draft_depth: 3,
        vram_cap_bytes: NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_cap_bytes: NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024,
        sys_ram_cap_bytes: NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
        scratch_vram_bytes: 512 * 1024 * 1024,
        cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
        target_decode_tok_s: 35.0,
        hot_hit_rate: 1.0,
        optane_max_read_mb_s: 0,
        allow_optane_dax: false,
    };
    let nano_plan = plan_nemochonk_memory_budget(&nano, &nano_inp).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 6, "Nano-95B VRAM+Zone-A plan must succeed", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        nano_plan.topology == NemoChonkTierTopology::VramPlusZoneA
            && nano_plan.zone_b_spill_bytes == 0
            && nano_plan.total_vram_bytes <= NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024
            && nano_plan.total_sys_ram_bytes <= NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024
            && nano_plan.vcache_slots > 2000
            && nano_plan.vcache_slots + nano_plan.zone_a_expert_slots
                == nano.n_total_moe_layers() * nano.n_expert,
        "Nano-95B fits 100% in VRAM + Zone-A with >2000 VRAM hot experts and 0 Optane/Zone-B spill",
        || format!("nano_plan={nano_plan:?}"),
    )?;
    checks += 1;

    let flash_exp = flash.mxfp4_expert_bytes(3).unwrap_or(0);
    let flash_bf16_too_big = NemoChonkBudgetInput {
        dense_vram_bytes: 29_112 * 1024 * 1024,
        token_embd_host_bytes: 2_816 * 1024 * 1024,
        total_routed_bytes: flash.n_total_moe_layers() * flash.n_expert * flash_exp,
        mean_expert_bytes: flash_exp,
        max_context: 32_768,
        max_slots: 1,
        kv_quant: NemoChonkKvQuant::Q8_0,
        mtp_draft_depth: 3,
        vram_cap_bytes: NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_cap_bytes: NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024,
        sys_ram_cap_bytes: NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
        scratch_vram_bytes: 512 * 1024 * 1024,
        cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
        target_decode_tok_s: 10.0,
        hot_hit_rate: 0.85,
        optane_max_read_mb_s: NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
        allow_optane_dax: true,
    };
    let mut flash_q_trunk = flash_bf16_too_big.clone();
    flash_q_trunk.dense_vram_bytes = 10_240 * 1024 * 1024;
    let flash_plan = plan_nemochonk_memory_budget(&flash, &flash_q_trunk).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 7, "Flash-422B 3-tier plan must succeed", e)
    })?;
    let mut flash_no_dax = flash_q_trunk.clone();
    flash_no_dax.allow_optane_dax = false;
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        plan_nemochonk_memory_budget(&flash, &flash_bf16_too_big).is_err()
            && plan_nemochonk_memory_budget(&flash, &flash_no_dax).is_err()
            && matches!(
                flash_plan.topology,
                NemoChonkTierTopology::ThreeTierOptaneDax {
                    optane_cold_experts,
                    projected_optane_mb_s,
                    ..
                } if optane_cold_experts > 0
                    && projected_optane_mb_s <= NEMOCHONK_FLASH_OPTANE_MAX_MB_S as f64
            )
            && flash_plan.zone_b_spill_bytes == 0
            && flash_plan.vcache_slots
                + flash_plan.zone_a_expert_slots
                + flash_plan.optane_cold_experts()
                == flash.n_total_moe_layers() * flash.n_expert,
        "Flash-422B rejects >21GiB BF16 trunk & disallowed DAX, and conserves experts in 3-tier DAX",
        || format!("flash_plan={flash_plan:?}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_pattern_and_config_fuzz_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemochonk_pattern_config_fuzz";
    let mut rng = SimRng::new(seed ^ 0x4E43_C0DE_0001);
    let mut checks = 0u64;
    let mut trace = 0u64;
    let iters = (ticks / 16).clamp(4, 32);

    for step in 0..iters {
        let n_blocks = rng.range_usize(2, 16);
        let mut pat = String::with_capacity(n_blocks * 2);
        let mut exp_gdp = 0usize;
        let mut exp_mqa = 0usize;
        let mut exp_dense = 0usize;
        let mut exp_moe = 0usize;
        let mut exp_none = 0usize;
        for _ in 0..n_blocks {
            if rng.chance(3, 4) {
                pat.push('M');
                exp_gdp += 1;
            } else {
                pat.push('*');
                exp_mqa += 1;
            }
            match rng.next_usize(3) {
                0 => {
                    pat.push('-');
                    exp_dense += 1;
                }
                1 => {
                    pat.push('E');
                    exp_moe += 1;
                }
                _ => {
                    exp_none += 1;
                }
            }
        }
        let blocks = parse_hybrid_layer_pattern(&pat, 256, 128, 3).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, step, "valid random pattern must parse", e)
        })?;
        let got_gdp = blocks
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::GatedDeltaProduct)
            .count();
        let got_mqa = blocks
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::SparseMqaDsa)
            .count();
        let got_dense = blocks
            .iter()
            .filter(|b| matches!(b.ffn, NemoChonkFfnKind::Dense { .. }))
            .count();
        let got_moe = blocks
            .iter()
            .filter(|b| matches!(b.ffn, NemoChonkFfnKind::LatentMoE { .. }))
            .count();
        let got_none = blocks
            .iter()
            .filter(|b| b.ffn == NemoChonkFfnKind::None)
            .count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            blocks.len() == n_blocks
                && got_gdp == exp_gdp
                && got_mqa == exp_mqa
                && got_dense == exp_dense
                && got_moe == exp_moe
                && got_none == exp_none,
            "parsed hybrid block counts match generated sublayer pattern",
            || format!("pat={pat} len={} exp={n_blocks}", blocks.len()),
        )?;

        let with_mtp = rng.chance(1, 2);
        let mut kv: Vec<usize> = blocks
            .iter()
            .map(|b| match b.mixer {
                NemoChonkMixerKind::GatedDeltaProduct => 0,
                NemoChonkMixerKind::SparseMqaDsa => 1,
            })
            .collect();
        let mut ff: Vec<usize> = blocks
            .iter()
            .map(|b| match b.ffn {
                NemoChonkFfnKind::Dense { intermediate } => intermediate,
                _ => 0,
            })
            .collect();
        let mut exp_ff: Vec<usize> = blocks
            .iter()
            .map(|b| match b.ffn {
                NemoChonkFfnKind::LatentMoE { expert_ff, .. } => expert_ff,
                _ => 0,
            })
            .collect();
        if with_mtp {
            kv.push(1);
            ff.push(0);
            exp_ff.push(128);
        }

        let mut cfg = NemoChonkConfig::official_nano_95b();
        cfg.n_layer = n_blocks;
        cfg.n_layer_nextn = usize::from(with_mtp);
        cfg.n_embd = 256;
        cfg.vocab_size = 512;
        cfg.context_length = 4096;
        cfg.n_head = 4;
        cfg.n_head_kv_per_layer = kv;
        cfg.feed_forward_length = ff;
        cfg.expert_feed_forward_length = exp_ff;
        cfg.ssm_group_count = 4;
        cfg.ssm_time_step_rank = 4;
        cfg.ssm_inner_size = 256;
        cfg.n_expert = 16;
        cfg.n_expert_used = 4;
        cfg.moe_latent_size = 64;
        cfg.router_bias_space = if rng.chance(1, 2) {
            RouterBiasSpace::Score
        } else {
            RouterBiasSpace::Logit
        };
        cfg.ssm_decay_min = if rng.chance(1, 2) { 0.0 } else { -12.0 };
        cfg.mtp_has_shortcut = with_mtp && rng.chance(1, 2);

        let rt = roundtrip_meta_source(&cfg).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, step, "fuzzed config meta roundtrip", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            rt == cfg && rt.variant() == NemoChonkVariant::Custom,
            "fuzzed NemoChonkConfig roundtrips cleanly through GgufMetaSource",
            || format!("cfg={cfg:?}"),
        )?;

        let mut bad_dual = cfg.clone();
        bad_dual.feed_forward_length[0] = 256;
        bad_dual.expert_feed_forward_length[0] = 128;
        let mut bad_decay = cfg.clone();
        bad_decay.ssm_decay_min = 0.5;
        let mut bad_mtp = cfg.clone();
        if with_mtp {
            bad_mtp.n_head_kv_per_layer[n_blocks] = 0;
        }
        let decay_check = if cfg.n_gdp_layers() > 0 {
            bad_decay.validate().is_err()
        } else {
            bad_decay.validate().is_ok()
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            bad_dual.validate().is_err()
                && decay_check
                && (!with_mtp || bad_mtp.validate().is_err()),
            "mutated invalid NemoChonkConfig variants are rejected by validate()",
            || format!("step={step} gdp={} mtp={with_mtp}", cfg.n_gdp_layers()),
        )?;

        fold_trace(&mut trace, blocks.len() as u64);
        fold_trace(&mut trace, (got_gdp as u64) << 16 | (got_moe as u64));
        fold_trace(&mut trace, u64::from(with_mtp));
        checks += 3;
    }
    Ok((checks, trace))
}

fn run_budget_fuzz_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemochonk_budget_fuzz";
    let mut rng = SimRng::new(seed ^ 0x4E43_B0D6_0002);
    let nano = NemoChonkConfig::official_nano_95b();
    let flash = NemoChonkConfig::official_flash_422b();
    let nano_exp = nano.mxfp4_expert_bytes(3).unwrap_or(3_342_336);
    let flash_exp = flash.mxfp4_expert_bytes(3).unwrap_or(11_698_176);
    let mut checks = 0u64;
    let mut trace = 0u64;
    let iters = (ticks / 16).clamp(4, 32);

    for step in 0..iters {
        let use_flash = rng.chance(1, 2);
        let cfg = if use_flash { &flash } else { &nano };
        let mean_exp = if use_flash { flash_exp } else { nano_exp };
        let total_routed = cfg.n_total_moe_layers() * cfg.n_expert * mean_exp;
        let dense_mib = if use_flash {
            rng.range_usize(8_500, 14_500)
        } else {
            rng.range_usize(6_500, 10_500)
        };
        let tok_embd_mib = if use_flash { 2_816 } else { 1_536 };
        let max_slots = rng.range_usize(1, 8);
        let max_context = 1usize << rng.range_usize(12, 16);
        let kv_quant = match rng.next_usize(3) {
            0 => NemoChonkKvQuant::F16,
            1 => NemoChonkKvQuant::Q8_0,
            _ => NemoChonkKvQuant::Int8,
        };
        let mtp_depth = rng.range_usize(0, 3);
        let inp = NemoChonkBudgetInput {
            dense_vram_bytes: dense_mib * 1024 * 1024,
            token_embd_host_bytes: tok_embd_mib * 1024 * 1024,
            total_routed_bytes: total_routed,
            mean_expert_bytes: mean_exp,
            max_context,
            max_slots,
            kv_quant,
            mtp_draft_depth: mtp_depth,
            vram_cap_bytes: NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_cap_bytes: NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024,
            sys_ram_cap_bytes: NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
            scratch_vram_bytes: 512 * 1024 * 1024,
            cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
            target_decode_tok_s: 4.0 + 25.0 * rng.next_f64(),
            hot_hit_rate: 0.55 + 0.44 * rng.next_f64(),
            optane_max_read_mb_s: if use_flash {
                NEMOCHONK_FLASH_OPTANE_MAX_MB_S
            } else {
                DEFAULT_DAX_MAX_READ_MB_PER_S
            },
            allow_optane_dax: use_flash,
        };

        if let Ok(plan) = plan_nemochonk_memory_budget(cfg, &inp) {
            let total_experts = cfg.n_total_moe_layers() * cfg.n_expert;
            check_invariant(
                SUITE,
                scenario,
                seed,
                step,
                plan.total_vram_bytes <= inp.vram_cap_bytes
                    && plan.zone_b_spill_bytes == 0
                    && plan.total_sys_ram_bytes <= inp.sys_ram_cap_bytes
                    && plan.dense_vram_bytes % NEMOCHONK_CUDA_SLAB_BYTES == 0
                    && plan.kv_indexer_vram_bytes % NEMOCHONK_CUDA_SLAB_BYTES == 0
                    && plan.gdp_state_vram_bytes % NEMOCHONK_CUDA_SLAB_BYTES == 0
                    && plan.vcache_vram_bytes % NEMOCHONK_CUDA_SLAB_BYTES == 0
                    && plan.vcache_slots + plan.zone_a_expert_slots + plan.optane_cold_experts()
                        == total_experts
                    && (use_flash || plan.topology == NemoChonkTierTopology::VramPlusZoneA)
                    && plan.projected_optane_mb_s() <= inp.optane_max_read_mb_s as f64,
                "every accepted NemoChonk memory plan upholds hard caps, 2MiB alignment, and expert conservation",
                || format!("plan={plan:?}"),
            )?;
            fold_trace(&mut trace, plan.vcache_slots as u64);
            fold_trace(&mut trace, plan.zone_a_expert_slots as u64);
            fold_trace(&mut trace, plan.optane_cold_experts() as u64);
            checks += 1;
        } else {
            fold_trace(&mut trace, 0xFFFF_0000 | step);
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        iters,
        DEFAULT_DAX_THROTTLE_TEMP_C == 72,
        "NemoChonk DAX thermal throttle constant pinned at 72 C",
        || format!("temp={DEFAULT_DAX_THROTTLE_TEMP_C}"),
    )?;
    checks += 1;
    Ok((checks, trace))
}

fn run_span_prefill_and_vcache_borrow_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemochonk_span_prefill_vcache_borrow";
    let mut rng = SimRng::new(seed ^ 0x4E43_5350_414E);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let bad_cfgs = [
        SpanPrefillConfig {
            span_tokens: 0,
            ..SpanPrefillConfig::default()
        },
        SpanPrefillConfig {
            min_tokens: 0,
            ..SpanPrefillConfig::default()
        },
        SpanPrefillConfig {
            gpu_tc_min_toks: 0,
            ..SpanPrefillConfig::default()
        },
        SpanPrefillConfig {
            pcie_tc_min_toks: 0,
            ..SpanPrefillConfig::default()
        },
    ];
    for (ci, bc) in bad_cfgs.iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            ci as u64,
            bc.validate().is_err(),
            "invalid SpanPrefillConfig fails validate() explicitly",
            || format!("case={ci} cfg={bc:?}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        build_span_expert_buckets(2, 2, 0, &[0, 1, 0, 1], &[0.5; 4]).is_err()
            && build_span_expert_buckets(2, 2, 4, &[0, 1, 0], &[0.5; 4]).is_err()
            && build_span_expert_buckets(2, 2, 4, &[-1, 1, 0, 1], &[0.5; 4]).is_err()
            && build_span_expert_buckets(2, 2, 4, &[0, 4, 0, 1], &[0.5; 4]).is_err()
            && build_span_expert_buckets(2, 2, 4, &[0, 1, 0, 1], &[0.5, f32::NAN, 0.5, 0.5])
                .is_err()
            && build_span_expert_buckets(2, 2, 4, &[0, 1, 0, 1], &[0.5, f32::INFINITY, 0.5, 0.5])
                .is_err(),
        "build_span_expert_buckets rejects zero experts, length mismatches, OOB eids, and non-finite weights",
        || "expected Err on malformed bucket inputs".to_string(),
    )?;
    checks += 2;

    let n_moe_layers = 4usize;
    let n_exp_vc = 16usize;
    let slot_stride = 1024usize;
    let strides = vec![slot_stride; n_moe_layers];
    let mut profile = vec![1u64; n_moe_layers * n_exp_vc];
    for il in 0..n_moe_layers {
        for e in 0..n_exp_vc {
            profile[il * n_exp_vc + e] = ((n_exp_vc - e) * 17 + (il * 5) + 1) as u64;
        }
    }
    let vcache = NemoChonkVcache::new(
        &strides,
        n_exp_vc,
        24 * slot_stride,
        n_exp_vc,
        false,
        Some(&profile),
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "NemoChonkVcache::new", e))?;

    let mut orig_vram_owners: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
    for il in 0..n_moe_layers {
        for e in 0..n_exp_vc {
            if let Some((p, s)) = vcache.lookup_vram_slot(il, e) {
                orig_vram_owners.insert((p, s), (il, e));
            }
        }
    }
    let mut live_vram_owners = orig_vram_owners.clone();
    let mut borrow_state = VcacheBorrowState::new();

    let dup_cand = BorrowedVramSlot {
        pool_idx: 0,
        slot: 0,
        owner_moe_idx: 0,
        owner_eid: 0,
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        borrow_state.acquire(&[dup_cand, dup_cand]).is_err()
            && borrow_state.active_borrowed() == 0
            && borrow_state.total_borrows() == 0
            && borrow_state.total_restores() == 0,
        "VcacheBorrowState::acquire rejects duplicate slot candidates cleanly without leaking",
        || format!("state={borrow_state:?}"),
    )?;
    checks += 1;

    let iters = (ticks / 16).clamp(4, 24);
    for step in 0..iters {
        let span_len = rng.range_usize(48, 160);
        let n_expert = n_exp_vc;
        let top_k = rng.range_usize(4, 8);
        let moe_il = rng.next_usize(n_moe_layers);
        let gpu_tc_min = rng.range_usize(4, 12);
        let pcie_tc_min = rng.range_usize(8, 20);
        let borrow_slots = if step % 5 == 0 {
            0
        } else {
            rng.range_usize(1, 5)
        };
        let sp_cfg = SpanPrefillConfig {
            span_tokens: span_len,
            min_tokens: 16,
            gpu_tc_min_toks: gpu_tc_min,
            pcie_tc_min_toks: pcie_tc_min,
            borrow_slots,
        };

        let mut topk_eids = Vec::with_capacity(span_len * top_k);
        let mut topk_weights = Vec::with_capacity(span_len * top_k);
        for _ in 0..span_len {
            let mut chosen: BTreeSet<usize> = BTreeSet::new();
            let mut raw_w = Vec::with_capacity(top_k);
            let mut w_sum = 0.0f32;
            while chosen.len() < top_k {
                let eid = if rng.chance(3, 4) {
                    rng.next_usize(n_expert / 2)
                } else {
                    rng.next_usize(n_expert)
                };
                if chosen.insert(eid) {
                    let w = 0.1 + rng.next_f32();
                    w_sum += w;
                    raw_w.push((eid, w));
                }
            }
            for (eid, w) in raw_w {
                topk_eids.push(eid as i32);
                topk_weights.push(w / w_sum);
            }
        }

        let plan = plan_span_layer_moe(
            span_len,
            top_k,
            n_expert,
            &topk_eids,
            &topk_weights,
            &sp_cfg,
            |eid| vcache.lookup_vram_slot(moe_il, eid).is_some(),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + step, "plan_span_layer_moe", e))?;

        let mut tier_union: BTreeSet<usize> = BTreeSet::new();
        let mut disjoint_ok = true;
        for &e in plan
            .vram_tc_eids
            .iter()
            .chain(plan.vram_gemv_eids.iter())
            .chain(plan.miss_pcie_tc_eids.iter())
            .chain(plan.miss_cpu_eids.iter())
        {
            if !tier_union.insert(e) {
                disjoint_ok = false;
            }
        }
        let non_empty_eids: BTreeSet<usize> = plan
            .buckets
            .iter()
            .filter(|b| !b.is_empty())
            .map(|b| b.eid)
            .collect();
        let class_ok = plan.vram_tc_eids.iter().all(|&e| {
            vcache.lookup_vram_slot(moe_il, e).is_some() && plan.buckets[e].len() >= gpu_tc_min
        }) && plan.vram_gemv_eids.iter().all(|&e| {
            vcache.lookup_vram_slot(moe_il, e).is_some()
                && !plan.buckets[e].is_empty()
                && plan.buckets[e].len() < gpu_tc_min
        }) && plan.miss_pcie_tc_eids.iter().all(|&e| {
            vcache.lookup_vram_slot(moe_il, e).is_none()
                && borrow_slots > 0
                && plan.buckets[e].len() >= pcie_tc_min
        }) && plan.miss_cpu_eids.iter().all(|&e| {
            vcache.lookup_vram_slot(moe_il, e).is_none()
                && !plan.buckets[e].is_empty()
                && (borrow_slots == 0 || plan.buckets[e].len() < pcie_tc_min)
        });
        let sorted_desc_ok = plan.vram_tc_eids.windows(2).all(|w| {
            let la = plan.buckets[w[0]].len();
            let lb = plan.buckets[w[1]].len();
            la > lb || (la == lb && w[0] < w[1])
        }) && plan.miss_pcie_tc_eids.windows(2).all(|w| {
            let la = plan.buckets[w[0]].len();
            let lb = plan.buckets[w[1]].len();
            la > lb || (la == lb && w[0] < w[1])
        });

        let chunk_sz = rng.range_usize(8, 24);
        let mut chunk_pairs: Vec<(u32, usize, u32)> = Vec::with_capacity(span_len * top_k);
        let mut chunk_cold_loads = 0usize;
        let mut c_start = 0usize;
        while c_start < span_len {
            let c_end = (c_start + chunk_sz).min(span_len);
            let mut chunk_misses: BTreeSet<usize> = BTreeSet::new();
            for t in c_start..c_end {
                for k in 0..top_k {
                    let eid = topk_eids[t * top_k + k] as usize;
                    let wb = topk_weights[t * top_k + k].to_bits();
                    chunk_pairs.push((t as u32, eid, wb));
                    if vcache.lookup_vram_slot(moe_il, eid).is_none() {
                        chunk_misses.insert(eid);
                    }
                }
            }
            chunk_cold_loads += chunk_misses.len();
            c_start = c_end;
        }
        let mut span_pairs: Vec<(u32, usize, u32)> = Vec::with_capacity(span_len * top_k);
        let mut mono_ok = true;
        for b in &plan.buckets {
            if b.tok_indices.len() != b.weights.len() {
                mono_ok = false;
            }
            if !b.tok_indices.windows(2).all(|w| w[0] < w[1]) {
                mono_ok = false;
            }
            for (&t, &w) in b.tok_indices.iter().zip(b.weights.iter()) {
                span_pairs.push((t, b.eid, w.to_bits()));
            }
        }
        chunk_pairs.sort_unstable();
        span_pairs.sort_unstable();
        let span_cold_loads = plan.miss_pcie_tc_eids.len() + plan.miss_cpu_eids.len();

        let dim = 4usize;
        let x_span: Vec<f64> = (0..(span_len * dim))
            .map(|_| rng.signed_f32(1.0) as f64)
            .collect();
        let exp_scales: Vec<f64> = (0..n_expert)
            .map(|e| 0.25 + ((e as f64) + 1.0) * 0.07)
            .collect();
        let mut y_chunk = vec![0.0f64; span_len * dim];
        for t in 0..span_len {
            for k in 0..top_k {
                let eid = topk_eids[t * top_k + k] as usize;
                let w = topk_weights[t * top_k + k] as f64;
                let es = exp_scales[eid];
                for d in 0..dim {
                    y_chunk[t * dim + d] += w * es * x_span[t * dim + d];
                }
            }
        }
        let mut y_span = vec![0.0f64; span_len * dim];
        for &eid in plan
            .vram_tc_eids
            .iter()
            .chain(plan.vram_gemv_eids.iter())
            .chain(plan.miss_pcie_tc_eids.iter())
            .chain(plan.miss_cpu_eids.iter())
        {
            let b = &plan.buckets[eid];
            let es = exp_scales[eid];
            for (&tok_u32, &w_f32) in b.tok_indices.iter().zip(b.weights.iter()) {
                let t = tok_u32 as usize;
                let w = w_f32 as f64;
                for d in 0..dim {
                    y_span[t * dim + d] += w * es * x_span[t * dim + d];
                }
            }
        }
        let max_num_diff = y_chunk
            .iter()
            .zip(y_span.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);

        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + step,
            plan.total_assignments == span_len * top_k
                && plan.active_expert_count() == non_empty_eids.len()
                && disjoint_ok
                && tier_union == non_empty_eids
                && class_ok
                && sorted_desc_ok
                && mono_ok
                && chunk_pairs == span_pairs
                && span_cold_loads <= chunk_cold_loads
                && max_num_diff <= 1e-12,
            "Layer-Major Span Prefill grouping is bijectively bit-equivalent to chunked routing with disjoint tiers and <= cold reads",
            || {
                format!(
                    "step={step} disj={disjoint_ok} class={class_ok} sort={sorted_desc_ok} mono={mono_ok} cold={span_cold_loads}/{chunk_cold_loads} diff={max_num_diff:.3e}"
                )
            },
        )?;

        let cands = select_borrow_candidates(&vcache, moe_il, borrow_slots);
        let mut seen_cand_slots: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut saw_same_layer = false;
        let mut prefer_other_ok = true;
        let mut cand_valid_ok = cands.len() <= borrow_slots;
        for c in &cands {
            if !seen_cand_slots.insert((c.pool_idx, c.slot)) {
                cand_valid_ok = false;
            }
            if vcache.lookup_vram_slot(c.owner_moe_idx, c.owner_eid) != Some((c.pool_idx, c.slot)) {
                cand_valid_ok = false;
            }
            if c.owner_moe_idx == moe_il {
                saw_same_layer = true;
            } else if saw_same_layer {
                prefer_other_ok = false;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            60 + step,
            cand_valid_ok && prefer_other_ok,
            "select_borrow_candidates returns distinct live VRAM slots prioritizing other layers",
            || format!("step={step} cands={cands:?}"),
        )?;

        let mode = step % 3;
        match mode {
            0 => {
                let guard = borrow_state.acquire(&cands).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 100 + step, "acquire normal", e)
                })?;
                let active_during = guard.len();
                for &s in guard.slots() {
                    live_vram_owners.insert((s.pool_idx, s.slot), (moe_il, 999));
                }
                let restored = guard
                    .restore_with(|s| {
                        live_vram_owners
                            .insert((s.pool_idx, s.slot), (s.owner_moe_idx, s.owner_eid));
                        Ok(())
                    })
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 100 + step, "restore_with ok", e)
                    })?;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    100 + step,
                    active_during == cands.len()
                        && restored == cands.len()
                        && borrow_state.active_borrowed() == 0
                        && borrow_state.total_borrows() == borrow_state.total_restores()
                        && live_vram_owners == orig_vram_owners,
                    "VcacheBorrowGuard normal restore_with restores 100% of borrowed VRAM slots with 0 leaks",
                    || format!("step={step} restored={restored}/{}", cands.len()),
                )?;
            }
            1 => {
                let guard = borrow_state.acquire(&cands).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 100 + step, "acquire err", e)
                })?;
                let err_target = if cands.is_empty() {
                    0
                } else {
                    (step as usize) % cands.len()
                };
                let mut visited_cnt = 0usize;
                let res = guard.restore_with(|s| {
                    let cur = visited_cnt;
                    visited_cnt += 1;
                    live_vram_owners.insert((s.pool_idx, s.slot), (s.owner_moe_idx, s.owner_eid));
                    if cur == err_target {
                        Err("injected restore fault".to_string())
                    } else {
                        Ok(())
                    }
                });
                let err_ok = if cands.is_empty() {
                    res == Ok(0)
                } else {
                    res.is_err()
                };
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    100 + step,
                    err_ok
                        && visited_cnt == cands.len()
                        && borrow_state.active_borrowed() == 0
                        && borrow_state.total_borrows() == borrow_state.total_restores()
                        && live_vram_owners == orig_vram_owners,
                    "VcacheBorrowGuard restore_with error path visits every slot and leaks 0 borrowed slots",
                    || format!("step={step} visited={visited_cnt}/{} res={res:?}", cands.len()),
                )?;
            }
            _ => {
                let mut during_ok = true;
                {
                    let guard = borrow_state.acquire(&cands).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 100 + step, "acquire drop", e)
                    })?;
                    if guard.len() != cands.len() || guard.is_empty() != cands.is_empty() {
                        during_ok = false;
                    }
                    drop(guard);
                }
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    100 + step,
                    during_ok
                        && borrow_state.active_borrowed() == 0
                        && borrow_state.total_borrows() == borrow_state.total_restores(),
                    "VcacheBorrowGuard RAII Drop on early abort releases 100% of borrowed slots with 0 leaks",
                    || format!("step={step} state={borrow_state:?}"),
                )?;
            }
        }

        fold_trace(&mut trace, plan.active_expert_count() as u64);
        fold_trace(&mut trace, plan.miss_pcie_tc_eids.len() as u64);
        fold_trace(&mut trace, borrow_state.total_restores());
        checks += 3;
    }

    Ok((checks, trace))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    report.checks_passed += run_static_invariants_once()?;

    let ticks = cfg.ticks.max(32);
    let mut first_seed_hash: Option<(u64, u64)> = None;
    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let (c1, h1) = run_pattern_and_config_fuzz_dst(seed, ticks)?;
        let (c2, h2) = run_budget_fuzz_dst(seed, ticks)?;
        let (c3, h3) = run_span_prefill_and_vcache_borrow_dst(seed, ticks)?;
        let mut h = 0u64;
        fold_trace(&mut h, h1);
        fold_trace(&mut h, h2);
        fold_trace(&mut h, h3);
        Ok((seed, c1 + c2 + c3, h))
    })?;
    for (seed, checks, h) in per_seed {
        if first_seed_hash.is_none() {
            first_seed_hash = Some((seed, h));
        }
        report.seeds_run += 1;
        report.ticks_total += ticks;
        report.checks_passed += checks;
    }

    if let Some((seed0, exp_hash)) = first_seed_hash {
        let (_, r1) = run_pattern_and_config_fuzz_dst(seed0, ticks)?;
        let (_, r2) = run_budget_fuzz_dst(seed0, ticks)?;
        let (_, r3) = run_span_prefill_and_vcache_borrow_dst(seed0, ticks)?;
        let mut replay = 0u64;
        fold_trace(&mut replay, r1);
        fold_trace(&mut replay, r2);
        fold_trace(&mut replay, r3);
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed0,
            0,
            replay == exp_hash,
            "nemochonk_dst deterministic replay hash matches bit-exact",
            || format!("replay=0x{replay:016x} exp=0x{exp_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
