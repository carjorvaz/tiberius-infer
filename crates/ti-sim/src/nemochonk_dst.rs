use std::collections::{BTreeMap, BTreeSet};

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_moe::dax_throttle::{
    apply_cache_prior_rerank, DaxCachePriorConfig, DaxThrottleConfig, DaxThrottleMode,
    DaxThrottleState, DEFAULT_DAX_MAX_READ_MB_PER_S, DEFAULT_DAX_THROTTLE_TEMP_C,
};
use ti_moe::gguf_config::{GgufMetaVal, SliceMetaSource};
use ti_moe::vcache_policy::{
    compute_global_slot_allocation_weighted, VcacheMode, VcachePolicyConfig,
};
use ti_nemochonk::config::{
    parse_hybrid_layer_pattern, parse_nemochonk_shortlist_text, plan_nemochonk_memory_budget,
    ExpertGatingFunc, NemoChonkBlockRole, NemoChonkBudgetInput, NemoChonkCachePriorMode,
    NemoChonkConfig, NemoChonkFfnKind, NemoChonkKvQuant, NemoChonkMixerKind,
    NemoChonkRuntimeConfig, NemoChonkTierTopology, NemoChonkTrack, NemoChonkTrunkQuant,
    NemoChonkVariant, RouterBiasSpace, NEMOCHONK_CUDA_SLAB_BYTES,
    NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB, NEMOCHONK_DEFAULT_ROUTED_SCALE,
    NEMOCHONK_DEFAULT_ZONE_A_RESERVE_MIB, NEMOCHONK_FLASH_DECAY_MIN,
    NEMOCHONK_FLASH_OPTANE_MAX_MB_S, NEMOCHONK_MAX_ZONE_A_RESERVE_MIB,
    NEMOCHONK_MIN_ZONE_A_RESERVE_MIB, NEMOCHONK_RELU2_TANH_CLAMP, NEMOCHONK_SYS_RAM_HARD_CAP_MIB,
    NEMOCHONK_VRAM_HARD_CAP_MIB, NEMOCHONK_ZONE_A_CAP_MIB,
};
use ti_nemochonk::cpu_moe::{
    plan_miss_coexec, split_miss_experts_by_multiplicity, BatchExpertRoute, CpuMoeBatchScratch,
    CpuMoePrecision, CpuMoeScratch, NemochonkCpuMoeDispatcher,
};
use ti_nemochonk::mtp::verify_stochastic_draft;
use ti_nemochonk::quants::{BLOCK_MXFP4_BYTES, QK_MXFP4};
use ti_nemochonk::repack_r4::{
    col_major_mxfp4_bytes, default_dax_throttle_config, r4_matrix_bytes, ColdDaxLayerInit,
    NemochonkCpuArena, OptaneDaxDirectStore,
};
use ti_nemochonk::runtime::span_prefill::{
    build_span_expert_buckets, partition_span_misses_for_borrowed_owners, plan_span_layer_moe,
    select_borrow_candidates, select_span_borrow_candidates, BorrowedVramSlot, SpanPrefillConfig,
    VcacheBorrowState, DEFAULT_SPAN_BORROW_SLOTS,
};
use ti_nemochonk::runtime::{
    build_nemochonk_layer_weights, parse_mtp_vram_weight_env, resolve_vcache_min_floor_slots,
};
use ti_nemochonk::thermal::{
    parse_ndctl_list_dh_json, parse_optane_temp_millic, parse_sysfs_optane_entries,
    parse_thermal_poll_interval_ms, OptaneThermalSample, DEFAULT_THERMAL_POLL_INTERVAL_MS,
};
use ti_nemochonk::vcache::{NemoChonkExpertTier, NemoChonkVcache};

use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, with_pinned_pool, SimConfig, SimFailure,
    SimReport, SimRng,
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
    let mut env_bad_bw = env_ok.clone();
    env_bad_bw.insert("TI_NEMOCHONK_OPTANE_MAX_MB_S", "15000");
    let mut env_a4 = env_ok.clone();
    env_a4.insert("TI_NEMOCHONK_TRUNK_QUANT", "q4k");
    env_a4.insert("TI_NEMOCHONK_TRUNK_Q4K_HEAD", "1");
    env_a4.insert("TI_NEMOCHONK_ARENA_EXCL", "1");
    env_a4.insert("TI_NEMOCHONK_CACHE_PRIOR", "2/2");
    env_a4.insert("TI_NEMOCHONK_MTP_SHORTLIST", "32768");
    env_a4.insert("TI_NEMOCHONK_DRAFT_SHORTLIST", "/tmp/nc_shortlist.txt");
    env_a4.insert("TI_NEMOCHONK_LAYER_MAJOR_PREFILL", "1");
    env_a4.insert("TI_NEMOCHONK_MISS_COEXEC", "1");
    let parsed_a4 =
        NemoChonkRuntimeConfig::parse_from(|k| env_a4.get(k).map(|s| (*s).to_string()));
    let mut env_bad_sl = env_ok.clone();
    env_bad_sl.insert("TI_NEMOCHONK_MTP_SHORTLIST", "32");
    let mut env_bad_tq = env_ok.clone();
    env_bad_tq.insert("TI_NEMOCHONK_TRUNK_QUANT", "iq2");
    let mut env_bad_cp = env_ok;
    env_bad_cp.insert("TI_NEMOCHONK_CACHE_PRIOR", "bogus");
    let a4_ok = parsed_a4.as_ref().is_ok_and(|c| {
        c.effective_trunk_quant() == NemoChonkTrunkQuant::Q4K
            && c.trunk_q4k_head
            && c.resolve_arena_exclusive(false)
            && c.resolve_arena_exclusive(true)
            && c.cache_prior == NemoChonkCachePriorMode::Force2Of2
            && c.mtp_shortlist_vocab == 32_768
            && c.draft_shortlist_path.is_some()
            && c.layer_major_prefill
            && c.miss_coexec
    }) && parsed_ok.as_ref().is_ok_and(|c| {
        c.effective_trunk_quant() == NemoChonkTrunkQuant::Bf16
            && !c.resolve_arena_exclusive(false)
            && c.resolve_arena_exclusive(true)
            && c.cache_prior == NemoChonkCachePriorMode::Auto
            && c.mtp_shortlist_vocab == 0
            && !c.layer_major_prefill
            && !c.miss_coexec
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        parsed_ok
            .as_ref()
            .is_ok_and(|c| c.dax_throttle_config().is_ok())
            && a4_ok
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_vram.get(k).map(|s| (*s).to_string()))
                .is_err()
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_mtp.get(k).map(|s| (*s).to_string()))
                .is_err()
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_temp.get(k).map(|s| (*s).to_string()))
                .is_err()
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_bw.get(k).map(|s| (*s).to_string()))
                .is_err()
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_sl.get(k).map(|s| (*s).to_string()))
                .is_err()
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_tq.get(k).map(|s| (*s).to_string()))
                .is_err()
            && NemoChonkRuntimeConfig::parse_from(|k| env_bad_cp.get(k).map(|s| (*s).to_string()))
                .is_err(),
        "NemoChonkRuntimeConfig parses valid baseline + Wave A4 env vars and rejects cap/MTP/thermal/shortlist/quant/cache_prior violations",
        || format!("parsed_ok={parsed_ok:?} parsed_a4={parsed_a4:?}"),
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

fn run_wave_a4_span_radix_and_borrow_dst(
    seed: u64,
    _ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemochonk_wave_a4_span_radix_borrow";
    let mut rng = SimRng::new(seed ^ 0x4E43_4134_5350);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let n_moe = 4usize;
    let n_exp = 16usize;
    let stride = 1024usize;
    let strides = vec![stride; n_moe];
    let vcache = NemoChonkVcache::new_with_global_zone_a(
        &strides,
        n_exp,
        24 * stride,
        n_moe * n_exp - 24,
        false,
        true,
        None,
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::disabled(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "NemoChonkVcache::new_with_global_zone_a", e))?;

    let sp_def = SpanPrefillConfig::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        sp_def.borrow_slots == DEFAULT_SPAN_BORROW_SLOTS
            && DEFAULT_SPAN_BORROW_SLOTS == 4
            && sp_def.min_tokens == 512
            && sp_def.span_tokens == 4096,
        "SpanPrefillConfig Wave A4 defaults pin 4 borrow slots and 512..4096 span radix bounds",
        || format!("sp_def={sp_def:?}"),
    )?;
    checks += 1;

    let mut borrow_state = VcacheBorrowState::new();
    let boundaries = [511usize, 512, 1024, 2048, 4096];
    let top_k = 4usize;

    for (bi, &prompt_len) in boundaries.iter().enumerate() {
        let use_span = prompt_len >= sp_def.min_tokens;
        let span_len = if prompt_len > 256 {
            64 + (prompt_len % 63)
        } else {
            prompt_len
        };
        let cands = select_span_borrow_candidates(&vcache, sp_def.borrow_slots);
        let guard = borrow_state
            .acquire(&cands)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + bi as u64, "acquire span", e))?;

        for moe_il in 0..n_moe {
            let mut topk_eids = Vec::with_capacity(span_len * top_k);
            let mut topk_w = Vec::with_capacity(span_len * top_k);
            for _ in 0..span_len {
                let mut seen: BTreeSet<usize> = BTreeSet::new();
                while seen.len() < top_k {
                    let e = if rng.chance(3, 4) {
                        rng.next_usize(n_exp / 2)
                    } else {
                        rng.next_usize(n_exp)
                    };
                    if seen.insert(e) {
                        topk_eids.push(e as i32);
                        topk_w.push(0.25);
                    }
                }
            }
            let plan = plan_span_layer_moe(
                span_len,
                top_k,
                n_exp,
                &topk_eids,
                &topk_w,
                &sp_def,
                |eid| {
                    vcache.lookup_vram_slot(moe_il, eid).is_some()
                        && !guard.is_owner_borrowed(moe_il, eid)
                },
            )
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 20 + bi as u64, "plan_span_layer_moe", e)
            })?;

            let no_borrowed_vram_hit = plan
                .vram_tc_eids
                .iter()
                .chain(plan.vram_gemv_eids.iter())
                .all(|&e| !guard.is_owner_borrowed(moe_il, e));
            let (forced_backup_gpu, non_backup_pcie, non_backup_cpu) =
                partition_span_misses_for_borrowed_owners(
                    moe_il,
                    guard.slots(),
                    &plan.miss_pcie_tc_eids,
                    &plan.miss_cpu_eids,
                );
            let backup_partition_ok = forced_backup_gpu
                .iter()
                .all(|&e| guard.is_owner_borrowed(moe_il, e))
                && non_backup_pcie.iter().chain(non_backup_cpu.iter()).all(|&e| {
                    !guard.is_owner_borrowed(moe_il, e)
                        && vcache.lookup_tier(moe_il, e) == NemoChonkExpertTier::ZoneAR4
                })
                && forced_backup_gpu.len() + non_backup_pcie.len() + non_backup_cpu.len()
                    == plan.miss_pcie_tc_eids.len() + plan.miss_cpu_eids.len();
            let mut sum_chunk = vec![0.0f64; span_len];
            for t in 0..span_len {
                for k in 0..top_k {
                    let e = topk_eids[t * top_k + k] as usize;
                    let w = topk_w[t * top_k + k] as f64;
                    sum_chunk[t] += w * ((e + 1) as f64);
                }
            }
            let mut sum_span = vec![0.0f64; span_len];
            for &e in plan
                .vram_tc_eids
                .iter()
                .chain(plan.vram_gemv_eids.iter())
                .chain(forced_backup_gpu.iter())
                .chain(non_backup_pcie.iter())
                .chain(non_backup_cpu.iter())
            {
                let b = &plan.buckets[e];
                for (&t_u32, &w) in b.tok_indices.iter().zip(b.weights.iter()) {
                    sum_span[t_u32 as usize] += (w as f64) * ((e + 1) as f64);
                }
            }
            let max_diff = sum_chunk
                .iter()
                .zip(sum_span.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            check_invariant(
                SUITE,
                scenario,
                seed,
                30 + (bi * n_moe + moe_il) as u64,
                no_borrowed_vram_hit
                    && backup_partition_ok
                    && plan.total_assignments == span_len * top_k
                    && max_diff <= 1e-12
                    && (use_span == (prompt_len >= 512)),
                "span-scoped 4-slot borrow + partition_span_misses_for_borrowed_owners keeps all non-backup misses Zone-A backed under ARENA_EXCL and conserves exact span MoE sums",
                || format!("bi={bi} il={moe_il} excl={no_borrowed_vram_hit} part={backup_partition_ok} diff={max_diff:.3e}"),
            )?;
            fold_trace(&mut trace, plan.active_expert_count() as u64);
            checks += 1;
        }

        match bi % 3 {
            0 => {
                let n = guard
                    .restore_with(|_| Ok(()))
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 80, "restore ok", e))?;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    80 + bi as u64,
                    n == cands.len() && borrow_state.active_borrowed() == 0,
                    "span borrow Ok restore clears active_borrowed",
                    || format!("n={n} active={}", borrow_state.active_borrowed()),
                )?;
            }
            1 => {
                let mut seen_cnt = 0usize;
                let res = guard.restore_with(|_| {
                    seen_cnt += 1;
                    if seen_cnt == 2 {
                        Err("fault".to_string())
                    } else {
                        Ok(())
                    }
                });
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    80 + bi as u64,
                    res.is_err() && seen_cnt == cands.len() && borrow_state.active_borrowed() == 0,
                    "span borrow Err restore visits all 4 slots and leaks 0",
                    || format!("seen={seen_cnt} active={}", borrow_state.active_borrowed()),
                )?;
            }
            _ => {
                drop(guard);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    80 + bi as u64,
                    borrow_state.active_borrowed() == 0,
                    "span borrow early Drop leaks 0 slots",
                    || format!("active={}", borrow_state.active_borrowed()),
                )?;
            }
        }
        fold_trace(&mut trace, borrow_state.total_restores());
        checks += 1;
    }

    Ok((checks, trace))
}

fn run_wave_a4_zipf_arena_excl_and_cache_prior_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemochonk_wave_a4_zipf_arena_excl_cache_prior";
    let mut rng = SimRng::new(seed ^ 0x4E43_4134_5A50);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let n_moe = 4usize;
    let n_exp = 16usize;
    let total = n_moe * n_exp;
    let latent = 32usize;
    let inter = 32usize;
    let raw_up_bytes = inter * (latent / QK_MXFP4) * BLOCK_MXFP4_BYTES;
    let raw_dn_bytes = latent * (inter / QK_MXFP4) * BLOCK_MXFP4_BYTES;

    let mut raw_up: Vec<Vec<u8>> = Vec::with_capacity(total);
    let mut raw_dn: Vec<Vec<u8>> = Vec::with_capacity(total);
    for idx in 0..total {
        let mut up = vec![0u8; raw_up_bytes];
        let mut dn = vec![0u8; raw_dn_bytes];
        rng.fill_bytes(&mut up);
        rng.fill_bytes(&mut dn);
        for b in 0..(raw_up_bytes / BLOCK_MXFP4_BYTES) {
            up[b * BLOCK_MXFP4_BYTES] = 123u8.wrapping_add((idx as u8) & 3);
        }
        for b in 0..(raw_dn_bytes / BLOCK_MXFP4_BYTES) {
            dn[b * BLOCK_MXFP4_BYTES] = 123u8.wrapping_add((idx as u8) & 3);
        }
        raw_up.push(up);
        raw_dn.push(dn);
    }

    let mut profile = vec![1u64; total];
    for il in 0..n_moe {
        for e in 0..n_exp {
            profile[il * n_exp + e] = ((n_moe - il) * 50 + (n_exp - e) * 11) as u64;
        }
    }

    let stride = 1024usize;
    let strides = vec![stride; n_moe];
    let vram_target = 12usize;
    let za_target = 24usize;
    let mut vcache = NemoChonkVcache::new_with_global_zone_a(
        &strides,
        n_exp,
        vram_target * stride,
        za_target,
        true,
        true,
        Some(&profile),
        VcachePolicyConfig {
            mode: VcacheMode::Global,
            max_swaps_per_layer: 2,
            ..VcachePolicyConfig::default()
        },
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "new_with_global_zone_a", e))?;

    let r4_b = r4_matrix_bytes(inter, latent)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "r4_matrix_bytes", e))?;
    let col_b = col_major_mxfp4_bytes(latent, inter)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "col_major_mxfp4_bytes", e))?;
    let per_exp = (r4_b + 63) / 64 * 64 + (col_b + 63) / 64 * 64 + 128;
    let mut arena = NemochonkCpuArena::new_indexed(za_target * per_exp, n_moe, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "NemochonkCpuArena::new_indexed", e))?;

    for il in 0..n_moe {
        for e in 0..n_exp {
            if vcache.lookup_tier(il, e) == NemoChonkExpertTier::ZoneAR4 {
                let idx = il * n_exp + e;
                arena
                    .insert_expert_mxfp4(il, e, latent, inter, &raw_up[idx], &raw_dn[idx])
                    .map_err(|err| {
                        SimFailure::new(SUITE, scenario, seed, 5, "insert_expert_mxfp4", err)
                    })?;
            }
        }
    }
    let init_used = arena.used_bytes();
    let (v0, z0, o0) = vcache.count_tiers();
    let n_steps = (ticks.max(1000) as usize).min(1200);
    let temp_wave = [65i32, 68, 70, 71, 72, 74, 77, 70, 68, 67];

    for step in 0..n_steps {
        let il = step % n_moe;
        let phase = (step * temp_wave.len()) / n_steps;
        let temp_c = temp_wave[phase.min(temp_wave.len() - 1)];

        let mut logits = vec![0.0f32; n_exp];
        for (e, lg) in logits.iter_mut().enumerate() {
            let zipf_bias = 2.0 / ((e as f32) + 1.0);
            *lg = zipf_bias + rng.signed_f32(1.4);
        }
        let cp_dec = vcache.cache_prior_decision_for_step(false, il);
        let cp_prefill = vcache.cache_prior_decision_for_step(true, il);
        let bitset = vcache.resident_bitset_u32_words(il);
        let (eids, weights) = if cp_dec.cache_prior_active {
            apply_cache_prior_rerank(
                &logits,
                None,
                true,
                &bitset,
                4,
                cp_dec.protected_top_k as usize,
                cp_dec.cache_prior_bonus_bps,
                true,
                NEMOCHONK_DEFAULT_ROUTED_SCALE,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + step as u64, "rerank", e))?
        } else {
            apply_cache_prior_rerank(
                &logits,
                None,
                true,
                &bitset,
                4,
                2,
                10_000,
                true,
                NEMOCHONK_DEFAULT_ROUTED_SCALE,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + step as u64, "rerank base", e))?
        };

        let w_sum: f64 = weights.iter().map(|&w| w as f64).sum();
        let skip_ok = !cp_prefill.cache_prior_active
            && (il >= 2 || !cp_dec.cache_prior_active)
            && (w_sum - (NEMOCHONK_DEFAULT_ROUTED_SCALE as f64)).abs() <= 1e-4;
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + step as u64,
            skip_ok,
            "CachePrior is always disabled on prefill and skip layers 0..2 and preserves routed weight sum",
            || format!("step={step} il={il} cp={cp_dec:?} prefill={cp_prefill:?} w_sum={w_sum}"),
        )?;

        let (cmds, _dec) = vcache.record_step(il, &eids, 10_000_000, 25, temp_c, true, 2, 0.92, 1.15);
        for cmd in cmds {
            let was_za = vcache.lookup_tier(cmd.new_il, cmd.new_eid) == NemoChonkExpertTier::ZoneAR4;
            vcache.complete_promotion(cmd);
            if was_za {
                let v_idx = cmd.victim_il * n_exp + cmd.victim_eid;
                let rep = arena
                    .replace_expert_slot_from_raw(
                        cmd.new_il,
                        cmd.new_eid,
                        cmd.victim_il,
                        cmd.victim_eid,
                        &raw_up[v_idx],
                        &raw_dn[v_idx],
                        latent,
                        inter,
                        None,
                    )
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 100 + step as u64, "replace_slot", e)
                    })?;
                let rec = vcache.mark_zone_a_recycle(
                    cmd.new_il,
                    cmd.new_eid,
                    cmd.victim_il,
                    cmd.victim_eid,
                );
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    100 + step as u64,
                    rep && rec,
                    "Zone-A promotion recycles arena slot and vcache metadata in lockstep",
                    || format!("step={step} rep={rep} rec={rec}"),
                )?;
            }
        }

        if step % 25 == 0 || step + 1 == n_steps {
            let (vt, zt, ot) = vcache.count_tiers();
            let mut lockstep_ok = true;
            let mut bitset_ok = true;
            for chk_il in 0..n_moe {
                let words = vcache.resident_bitset_u32_words(chk_il);
                for chk_e in 0..n_exp {
                    let tier = vcache.lookup_tier(chk_il, chk_e);
                    if arena.contains_expert(chk_il, chk_e) != (tier == NemoChonkExpertTier::ZoneAR4)
                    {
                        lockstep_ok = false;
                    }
                    let bit = (words[chk_e >> 5] & (1u32 << (chk_e & 31))) != 0;
                    if bit != (tier != NemoChonkExpertTier::OptaneDax) {
                        bitset_ok = false;
                    }
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + step as u64,
                skip_ok
                    && vcache.verify_invariants().is_ok()
                    && vt == v0
                    && zt == z0
                    && ot == o0
                    && vt + zt + ot == total
                    && vcache.zone_a_resident_count() == zt
                    && arena.used_bytes() == init_used
                    && arena.zone_b_spill_bytes() == 0
                    && lockstep_ok
                    && bitset_ok,
                "1000-step Zipf ARENA_EXCL + CachePrior conserves VRAM/Zone-A/Optane, keeps arena used_bytes constant with 0 Zone-B spill, and maintains lockstep bitsets",
                || {
                    format!(
                        "step={step} tiers=({vt},{zt},{ot}) used={}/{init_used} lock={lockstep_ok} bits={bitset_ok}",
                        arena.used_bytes()
                    )
                },
            )?;
            fold_trace(&mut trace, vcache.swaps_total());
            fold_trace(&mut trace, vcache.dax_throttle().cache_prior_epochs());
            checks += 1;
        }
    }

    let _ = vcache.record_step(2, &[0, 1, 2, 3], 0, 25, 71, true, 0, 0.92, 1.15);
    let active_before_det = vcache.cache_prior_decision_for_step(false, 2).cache_prior_active;
    vcache.set_deterministic(true);
    let inactive_in_det = !vcache.cache_prior_decision_for_step(false, 2).cache_prior_active;
    check_invariant(
        SUITE,
        scenario,
        seed,
        9999,
        active_before_det && inactive_in_det,
        "deterministic mode forces CachePrior off even at 71C on non-skip decode layer",
        || format!("before={active_before_det} det_off={inactive_in_det}"),
    )?;
    checks += 1;

    Ok((checks, trace))
}

fn run_wave_a4_miss_coexec_and_shortlist_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemochonk_wave_a4_miss_coexec_shortlist";
    let mut rng = SimRng::new(seed ^ 0x4E43_4134_4358);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let n_exp = 32usize;
    let vram_eids: BTreeSet<usize> = (0..8).collect();
    let zone_a_eids: BTreeSet<usize> = (8..20).collect();
    let optane_eids: BTreeSet<usize> = (20..n_exp).collect();

    let iters = (ticks / 4).clamp(8, 32);
    for step in 0..iters {
        let m1_zone_a_counts: Vec<(usize, usize)> = (0..4)
            .map(|k| (8 + ((step as usize + k) % 12), 1usize))
            .collect();
        let m1_eligible: Vec<(usize, usize)> = m1_zone_a_counts
            .iter()
            .copied()
            .filter(|&(_, cnt)| cnt >= 2)
            .collect();
        let dec_m1 = plan_miss_coexec(m1_eligible.len(), 11.5, 45.0, 4_386_816);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            m1_eligible.is_empty() && dec_m1.n_gpu == 0 && dec_m1.n_cpu == 0,
            "M=1 decode has zero m>=2 eligible misses so miss-coexec never transfers over PCIe",
            || format!("dec_m1={dec_m1:?}"),
        )?;

        let m_batch = 4usize;
        let top_k = 6usize;
        let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
        let mut ref_total = 0.0f64;
        for _ in 0..m_batch {
            let mut chosen: BTreeSet<usize> = BTreeSet::new();
            while chosen.len() < top_k {
                let e = if rng.chance(2, 3) {
                    8 + rng.next_usize(12)
                } else {
                    rng.next_usize(n_exp)
                };
                if chosen.insert(e) {
                    *counts.entry(e).or_insert(0) += 1;
                    ref_total += (e + 1) as f64;
                }
            }
        }
        let zone_a_misses: Vec<(usize, usize)> = counts
            .iter()
            .filter(|&(&e, &c)| zone_a_eids.contains(&e) && c >= 2)
            .map(|(&e, &c)| (e, c))
            .collect();
        let dec = plan_miss_coexec(zone_a_misses.len(), 11.5, 45.0, 4_386_816);
        let (gpu_eids, cpu_eids) = split_miss_experts_by_multiplicity(&zone_a_misses, &dec);
        let gpu_set: BTreeSet<usize> = gpu_eids.iter().copied().collect();
        let cpu_set: BTreeSet<usize> = cpu_eids.iter().copied().collect();
        let no_optane_on_gpu = gpu_eids.iter().all(|e| zone_a_eids.contains(e) && !optane_eids.contains(e) && !vram_eids.contains(e));
        let min_gpu_m = gpu_eids.iter().map(|e| counts[e]).min().unwrap_or(usize::MAX);
        let max_cpu_m = cpu_eids.iter().map(|e| counts[e]).max().unwrap_or(0);

        let mut split_total = 0.0f64;
        for (&e, &c) in &counts {
            if vram_eids.contains(&e)
                || optane_eids.contains(&e)
                || gpu_set.contains(&e)
                || cpu_set.contains(&e)
                || (zone_a_eids.contains(&e) && c < 2)
            {
                split_total += (c as f64) * ((e + 1) as f64);
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + step,
            dec.n_gpu + dec.n_cpu == zone_a_misses.len()
                && gpu_eids.len() == dec.n_gpu
                && cpu_eids.len() == dec.n_cpu
                && gpu_set.is_disjoint(&cpu_set)
                && no_optane_on_gpu
                && min_gpu_m >= max_cpu_m
                && (split_total - ref_total).abs() <= 1e-12,
            "M=4 FreeToken miss-coexec partitions Zone-A m>=2 misses to GPU by highest multiplicity, excludes Optane, and conserves totals",
            || format!("step={step} dec={dec:?} gpu={gpu_eids:?} cpu={cpu_eids:?}"),
        )?;
        fold_trace(&mut trace, dec.n_gpu as u64);
        checks += 2;
    }

    let vocab = 64usize;
    let mut sl_ids: Vec<u32> = (0..16u32).collect();
    let extra = 16 + (rng.next_usize(vocab - 16) as u32);
    sl_ids.push(extra);
    let mut sl_text = String::from("# wave a4 shortlist\n");
    for (i, id) in sl_ids.iter().enumerate() {
        if i % 5 == 0 {
            sl_text.push_str(&format!("{id}, "));
        } else {
            sl_text.push_str(&format!("{id}\n"));
        }
    }
    let parsed = parse_nemochonk_shortlist_text(&sl_text, vocab)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 500, "parse shortlist", e))?;
    let mut dup_text = sl_text.clone();
    dup_text.push_str(&format!("{}\n", sl_ids[0]));
    let mut oob_text = sl_text;
    oob_text.push_str(&format!("{vocab}\n"));

    let mut p_target = vec![0.0f64; vocab];
    let mut p_sum = 0.0f64;
    for v in 0..vocab {
        let lv = rng.signed_f32(2.0) as f64;
        p_target[v] = lv.exp();
        p_sum += p_target[v];
    }
    for v in &mut p_target {
        *v /= p_sum;
    }
    let mut q_short = vec![0.0f64; vocab];
    let mut q_sum = 0.0f64;
    for &id in &parsed {
        let idx = id as usize;
        q_short[idx] = p_target[idx] * (0.75 + 0.5 * (rng.next_f32() as f64));
        q_sum += q_short[idx];
    }
    for v in &mut q_short {
        *v /= q_sum;
    }

    let mut p_acc = 0.0f64;
    let mut res_sum = 0.0f64;
    for i in 0..vocab {
        if q_short[i] > 0.0 {
            p_acc += q_short[i] * (p_target[i] / q_short[i]).min(1.0);
        }
        res_sum += (p_target[i] - q_short[i]).max(0.0);
    }
    let p_rej = (1.0 - p_acc).max(0.0);
    let mut max_marg_err = 0.0f64;
    for i in 0..vocab {
        let acc_i = if q_short[i] > 0.0 {
            q_short[i] * (p_target[i] / q_short[i]).min(1.0)
        } else {
            0.0
        };
        let res_i = if res_sum > 0.0 {
            p_rej * ((p_target[i] - q_short[i]).max(0.0) / res_sum)
        } else {
            0.0
        };
        max_marg_err = max_marg_err.max((acc_i + res_i - p_target[i]).abs());
    }

    let d0 = parsed[0] as usize;
    let d1 = parsed[1] as usize;
    let d2 = parsed[2] as usize;
    let draft_toks = [d0 as i32, d1 as i32, d2 as i32];
    let draft_p = [q_short[d0] as f32, q_short[d1] as f32, q_short[d2] as f32];
    let targ_p = [p_target[d0] as f32, p_target[d1] as f32, p_target[d2] as f32];
    let draws = [0.0f64, 0.999_999, 0.5];
    let resampled = [0i32, (vocab - 1) as i32, 0];
    let (n_acc, next_tok, emitted, n_emit) =
        verify_stochastic_draft(&draft_toks, &draft_p, &targ_p, &draws, &resampled, 7)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 501, "verify_stochastic_draft", e))?;
    let verify_ok = n_acc <= 3 && n_emit == n_acc + 1 && emitted[n_emit - 1] == next_tok;

    check_invariant(
        SUITE,
        scenario,
        seed,
        502,
        parsed == sl_ids
            && parse_nemochonk_shortlist_text(&dup_text, vocab).is_err()
            && parse_nemochonk_shortlist_text(&oob_text, vocab).is_err()
            && max_marg_err <= 1e-12
            && verify_ok,
        "MTP-3 shortlist parser validates custom/contiguous lists and rejection sampling is lossless (marginal err <= 1e-12)",
        || format!("max_marg_err={max_marg_err:.3e} n_acc={n_acc} n_emit={n_emit}"),
    )?;
    fold_trace(&mut trace, parsed.len() as u64);
    checks += 1;

    Ok((checks, trace))
}

fn run_wave_a4_optane_thermal_poller_dst(
    seed: u64,
    _ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemochonk_wave_a4_optane_thermal_poller";
    let mut rng = SimRng::new(seed ^ 0x4E43_5448_524D);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let poll_cfg_ok = parse_thermal_poll_interval_ms(None) == Ok(DEFAULT_THERMAL_POLL_INTERVAL_MS)
        && parse_thermal_poll_interval_ms(Some("")) == Ok(DEFAULT_THERMAL_POLL_INTERVAL_MS)
        && parse_thermal_poll_interval_ms(Some("  ")) == Ok(DEFAULT_THERMAL_POLL_INTERVAL_MS)
        && parse_thermal_poll_interval_ms(Some("250")) == Ok(250)
        && parse_thermal_poll_interval_ms(Some("2000")) == Ok(2000)
        && parse_thermal_poll_interval_ms(Some("30000")) == Ok(30_000)
        && parse_thermal_poll_interval_ms(Some("249")).is_err()
        && parse_thermal_poll_interval_ms(Some("30001")).is_err()
        && parse_thermal_poll_interval_ms(Some("abc")).is_err()
        && parse_thermal_poll_interval_ms(Some("-5")).is_err();
    let millic_ok = parse_optane_temp_millic("68500") == Some(68)
        && parse_optane_temp_millic("72000\n") == Some(72)
        && parse_optane_temp_millic("70") == Some(70)
        && parse_optane_temp_millic("-10") == Some(-10)
        && parse_optane_temp_millic("150") == Some(150)
        && parse_optane_temp_millic("").is_none()
        && parse_optane_temp_millic("abc").is_none()
        && parse_optane_temp_millic("200").is_none()
        && parse_optane_temp_millic("200000").is_none();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        poll_cfg_ok && millic_ok,
        "thermal poll interval and millidegree parsers enforce exact bounds",
        || format!("poll={poll_cfg_ok} millic={millic_ok}"),
    )?;
    checks += 1;

    let mut dimm_temps = [0i32; 5];
    let mut expected_max = i32::MIN;
    for t in &mut dimm_temps {
        let v = 54 + (rng.next_usize(22) as i32);
        *t = v;
        if v > expected_max {
            expected_max = v;
        }
    }
    let dimm_names = ["nmem0", "nmem1", "nmem3", "nmem4", "nmem5"];
    let mut ndctl_json = String::from("[");
    for (i, (&name, &tc)) in dimm_names.iter().zip(dimm_temps.iter()).enumerate() {
        if i > 0 {
            ndctl_json.push(',');
        }
        let ctrl_c = tc + 9;
        ndctl_json.push_str(&format!(
            "{{\"dev\":\"{name}\",\"id\":\"8089-a2-1834-000{i}\",\"health\":{{\"health_state\":\"ok\",\"temperature_celsius\":{tc}.0,\"controller_temperature_celsius\":{ctrl_c}.0}}}}"
        ));
    }
    ndctl_json.push_str(",{\"dev\":\"nmem2\",\"state\":\"disabled\",\"health\":{\"health_state\":\"fatal\",\"temperature_celsius\":99.0,\"controller_temperature_celsius\":105.0}}]");
    let parsed_5 = parse_ndctl_list_dh_json(ndctl_json.as_bytes());
    let single_obj = format!(
        "{{\"dev\":\"nmem1\",\"health\":{{\"health_state\":\"non-critical\",\"temperature_celsius\":{expected_max}.0,\"controller_temperature_celsius\":95.0}}}}"
    );
    let parsed_unhealthy = parse_ndctl_list_dh_json(single_obj.as_bytes());
    let malformed_none = parse_ndctl_list_dh_json(b"").is_none()
        && parse_ndctl_list_dh_json(b"{truncated").is_none()
        && parse_ndctl_list_dh_json(b"[]").is_none()
        && parse_ndctl_list_dh_json(b"null").is_none()
        && parse_ndctl_list_dh_json(b"123").is_none()
        && parse_ndctl_list_dh_json(b"[{\"dev\":\"nmem0\"}]").is_none()
        && parse_ndctl_list_dh_json(
            b"[{\"dev\":\"nmem0\",\"health\":{\"health_state\":\"ok\",\"controller_temperature_celsius\":82.0}}]",
        )
        .is_none()
        && parse_ndctl_list_dh_json(
            b"[{\"dev\":\"nmem0\",\"health\":{\"health_state\":\"ok\",\"temperature_celsius\":999.0}}]",
        )
        .is_none();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        parsed_5
            == Some(OptaneThermalSample {
                max_temp_c: expected_max,
                dimm_count: 5,
                media_all_ok: true,
                live_sensor: true,
            })
            && parsed_unhealthy
                == Some(OptaneThermalSample {
                    max_temp_c: expected_max,
                    dimm_count: 1,
                    media_all_ok: false,
                    live_sensor: true,
                })
            && malformed_none,
        "parse_ndctl_list_dh_json reads media temperature_celsius (not controller), skips disabled DIMMs, detects non-ok health, and rejects malformed JSON",
        || format!("p5={parsed_5:?} exp={expected_max} un={parsed_unhealthy:?} bad={malformed_none}"),
    )?;
    fold_trace(&mut trace, expected_max as u64);
    checks += 1;

    let sys_ok = parse_sysfs_optane_entries(&[
        ("ndbus0", None, None, Some("99000")),
        ("nmem0", Some("active"), Some("save_fail"), Some("64000")),
        ("nmem1", Some("active"), Some("none"), Some("71000")),
        ("nmem2", Some("disabled"), Some("smart_event"), Some("95000")),
        ("nmem3", Some("active"), Some("map_fail"), Some("96000")),
    ]);
    let sys_bad_health = parse_sysfs_optane_entries(&[
        ("nmem0", Some("active"), Some("smart_event"), Some("62000")),
    ]);
    let sys_empty = parse_sysfs_optane_entries(&[("nmem0", Some("disabled"), None, Some("65000"))]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        sys_ok
            == Some(OptaneThermalSample {
                max_temp_c: 71,
                dimm_count: 2,
                media_all_ok: true,
                live_sensor: true,
            })
            && sys_bad_health
                == Some(OptaneThermalSample {
                    max_temp_c: 62,
                    dimm_count: 1,
                    media_all_ok: false,
                    live_sensor: true,
                })
            && sys_empty.is_none(),
        "parse_sysfs_optane_entries filters non-nmem/disabled/map_fail and flags smart_event health faults",
        || format!("ok={sys_ok:?} bad={sys_bad_health:?} empty={sys_empty:?}"),
    )?;
    checks += 1;

    let strides = [1024usize; 4];
    let mut flash_vc = NemoChonkVcache::new_with_global_zone_a(
        &strides,
        8,
        4 * 1024,
        12,
        true,
        true,
        None,
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "flash_vc", e))?;

    let ramp_seq: [(i32, bool, DaxThrottleState, DaxThrottleMode, bool); 11] = [
        (65, true, DaxThrottleState::Nominal, DaxThrottleMode::Nominal, false),
        (70, true, DaxThrottleState::CachePrior, DaxThrottleMode::Nominal, true),
        (71, true, DaxThrottleState::CachePrior, DaxThrottleMode::Nominal, true),
        (72, true, DaxThrottleState::ThermalThrottled, DaxThrottleMode::ThermalThrottled, true),
        (76, true, DaxThrottleState::ThermalThrottled, DaxThrottleMode::ThermalThrottled, true),
        (77, true, DaxThrottleState::ThermalHalt, DaxThrottleMode::ThermalHalt, false),
        (76, true, DaxThrottleState::ThermalThrottled, DaxThrottleMode::ThermalThrottled, true),
        (70, true, DaxThrottleState::ThermalThrottled, DaxThrottleMode::ThermalThrottled, true),
        (68, true, DaxThrottleState::CachePrior, DaxThrottleMode::Nominal, true),
        (67, true, DaxThrottleState::Nominal, DaxThrottleMode::Nominal, false),
        (55, false, DaxThrottleState::ThermalHalt, DaxThrottleMode::ThermalHalt, false),
    ];

    for (ri, &(tc, media_ok, exp_state, exp_mode, exp_cp_l2)) in ramp_seq.iter().enumerate() {
        let health_s = if media_ok { "ok" } else { "fatal" };
        let cooler = tc - 4;
        let payload = format!(
            "[{{\"dev\":\"nmem0\",\"health\":{{\"health_state\":\"ok\",\"temperature_celsius\":{cooler}.0,\"controller_temperature_celsius\":88.0}}}},{{\"dev\":\"nmem1\",\"health\":{{\"health_state\":\"{health_s}\",\"temperature_celsius\":{tc}.0,\"controller_temperature_celsius\":92.0}}}}]"
        );
        let sample = parse_ndctl_list_dh_json(payload.as_bytes()).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 10 + ri as u64, "parse ramp payload", payload)
        })?;
        let dec = flash_vc.observe_dax_epoch(50_000_000, 25, sample.max_temp_c, sample.media_all_ok);
        let live_t = flash_vc.dax_throttle().last_temp_c();
        let live_ok = flash_vc.dax_throttle().media_all_ok();
        let _ = flash_vc.record_step(2, &[0, 1, 2, 3], 0, 25, live_t, live_ok, 0, 0.9, 1.15);

        let st_now = flash_vc.dax_throttle().state();
        let dec_l2 = flash_vc.cache_prior_decision_for_step(false, 2);
        let dec_l0 = flash_vc.cache_prior_decision_for_step(false, 0);
        let dec_prefill = flash_vc.cache_prior_decision_for_step(true, 2);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ri as u64,
            sample.max_temp_c == tc
                && sample.media_all_ok == media_ok
                && dec.mode == exp_mode
                && st_now == exp_state
                && flash_vc.dax_throttle().last_temp_c() == tc
                && dec_l2.cache_prior_active == exp_cp_l2
                && !dec_l0.cache_prior_active
                && !dec_prefill.cache_prior_active
                && flash_vc.verify_invariants().is_ok(),
            "ndctl JSON -> observe_dax_epoch -> record_step preserves live temp and drives exact Nominal/CachePrior/ThermalThrottled/ThermalHalt transitions",
            || {
                format!(
                    "ri={ri} tc={tc} ok={media_ok} mode={:?}/{exp_mode:?} st={st_now:?}/{exp_state:?} cp_l2={}/{exp_cp_l2}",
                    dec.mode, dec_l2.cache_prior_active
                )
            },
        )?;
        fold_trace(&mut trace, (st_now as u64) ^ ((dec_l2.cache_prior_active as u64) << 4));
        checks += 1;
    }

    let _ = flash_vc.observe_dax_epoch(0, 25, 71, true);
    let active_non_det = flash_vc.cache_prior_decision_for_step(false, 3).cache_prior_active;
    flash_vc.set_deterministic(true);
    let off_in_det = !flash_vc.cache_prior_decision_for_step(false, 3).cache_prior_active;

    let mut nano_vc = NemoChonkVcache::new_with_global_zone_a(
        &strides,
        8,
        16 * 1024,
        16,
        false,
        true,
        None,
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "nano_vc", e))?;
    let _ = nano_vc.observe_dax_epoch(500_000_000, 25, 71, true);
    let nano_cp_off = !nano_vc.cache_prior_decision_for_step(false, 3).cache_prior_active
        && nano_vc.dax_throttle().window_bytes() == 0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        31,
        active_non_det && off_in_det && nano_cp_off,
        "CachePrior activates on non-det Flash at 71C and stays strictly OFF under deterministic=true or allow_optane_dax=false",
        || format!("non_det={active_non_det} det_off={off_in_det} nano_off={nano_cp_off}"),
    )?;
    checks += 1;

    Ok((checks, trace))
}

fn run_wave_a5_reserve_and_optane_schedule_dst(
    seed: u64,
    ticks: u64,
    pool: Option<&PinnedWorkerPool>,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemochonk_wave_a5_reserve_optane_schedule";
    let mut rng = SimRng::new(seed ^ 0x4E43_4135_5343);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let def_cfg = NemoChonkRuntimeConfig::default();
    let mut env_min = BTreeMap::new();
    env_min.insert("TI_NEMOCHONK_ZONE_A_RESERVE_MIB", "4096");
    let mut env_flash = BTreeMap::new();
    env_flash.insert("TI_NEMOCHONK_ZONE_A_CAP_MIB", "121856");
    env_flash.insert("TI_NEMOCHONK_ZONE_A_RESERVE_MIB", "8192");
    let mut env_max = BTreeMap::new();
    env_max.insert("TI_NEMOCHONK_ZONE_A_RESERVE_MIB", "32768");
    let mut env_low = BTreeMap::new();
    env_low.insert("TI_NEMOCHONK_ZONE_A_RESERVE_MIB", "4095");
    let mut env_high = BTreeMap::new();
    env_high.insert("TI_NEMOCHONK_ZONE_A_RESERVE_MIB", "32769");
    let mut env_bad = BTreeMap::new();
    env_bad.insert("TI_NEMOCHONK_ZONE_A_RESERVE_MIB", "not_a_number");

    let parse_map = |m: &BTreeMap<&str, &str>| {
        NemoChonkRuntimeConfig::parse_from(|k| m.get(k).map(|s| (*s).to_string()))
    };
    let res_ok = def_cfg.zone_a_reserve_mib == NEMOCHONK_DEFAULT_ZONE_A_RESERVE_MIB
        && NEMOCHONK_MIN_ZONE_A_RESERVE_MIB == 4_096
        && NEMOCHONK_DEFAULT_ZONE_A_RESERVE_MIB == 16_384
        && NEMOCHONK_MAX_ZONE_A_RESERVE_MIB == 32_768
        && parse_map(&env_min).is_ok_and(|c| c.zone_a_reserve_mib == 4_096)
        && parse_map(&env_flash)
            .is_ok_and(|c| c.zone_a_cap_mib == 121_856 && c.zone_a_reserve_mib == 8_192)
        && parse_map(&env_max).is_ok_and(|c| c.zone_a_reserve_mib == 32_768)
        && parse_map(&env_low).is_err()
        && parse_map(&env_high).is_err()
        && parse_map(&env_bad).is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        res_ok,
        "TI_NEMOCHONK_ZONE_A_RESERVE_MIB enforces 4096..=32768 bounds and default 16384 MiB",
        || format!("res_ok={res_ok}"),
    )?;
    checks += 1;

    let flash = NemoChonkConfig::official_flash_422b();
    let flash_exp = flash.mxfp4_expert_bytes(3).unwrap_or(11_698_176);
    let make_fl_inp = |reserve_mib: usize| NemoChonkBudgetInput {
        dense_vram_bytes: 10_240 * 1024 * 1024,
        token_embd_host_bytes: 1_536 * 1024 * 1024,
        total_routed_bytes: flash.n_total_moe_layers() * flash.n_expert * flash_exp,
        mean_expert_bytes: flash_exp,
        max_context: 32_768,
        max_slots: 1,
        kv_quant: NemoChonkKvQuant::F16,
        mtp_draft_depth: 3,
        vram_cap_bytes: NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_cap_bytes: 121_856 * 1024 * 1024,
        sys_ram_cap_bytes: NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_reserve_bytes: reserve_mib * 1024 * 1024,
        scratch_vram_bytes: 512 * 1024 * 1024,
        cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
        target_decode_tok_s: 10.0,
        hot_hit_rate: 0.90,
        optane_max_read_mb_s: NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
        allow_optane_dax: true,
    };
    let p16 = plan_nemochonk_memory_budget(&flash, &make_fl_inp(16_384))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "plan 16g", e))?;
    let p8 = plan_nemochonk_memory_budget(&flash, &make_fl_inp(8_192))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "plan 8g", e))?;
    let extra_za = p8.zone_a_expert_slots.saturating_sub(p16.zone_a_expert_slots);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        extra_za >= 500
            && p8.zone_b_spill_bytes == 0
            && p8.total_vram_bytes <= NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024
            && p8.total_sys_ram_bytes <= NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
        "lowering zone_a_reserve_mib 16384 -> 8192 adds >= 500 Flash Zone-A expert slots with 0 Zone-B spill",
        || format!("p16_za={} p8_za={} gain={extra_za}", p16.zone_a_expert_slots, p8.zone_a_expert_slots),
    )?;
    fold_trace(&mut trace, extra_za as u64);
    checks += 1;

    let dl = 64usize;
    let fe = 128usize;
    let n_exp = 8usize;
    let raw_up_b = fe * (dl / QK_MXFP4) * BLOCK_MXFP4_BYTES;
    let raw_dn_b = dl * (fe / QK_MXFP4) * BLOCK_MXFP4_BYTES;
    let mut raw_ups = Vec::with_capacity(n_exp);
    let mut raw_dns = Vec::with_capacity(n_exp);
    for eid in 0..n_exp {
        let mut u = vec![0u8; raw_up_b];
        let mut d = vec![0u8; raw_dn_b];
        rng.fill_bytes(&mut u);
        rng.fill_bytes(&mut d);
        for b in 0..(raw_up_b / BLOCK_MXFP4_BYTES) {
            u[b * BLOCK_MXFP4_BYTES] = 122u8.wrapping_add((eid as u8) & 3);
        }
        for b in 0..(raw_dn_b / BLOCK_MXFP4_BYTES) {
            d[b * BLOCK_MXFP4_BYTES] = 122u8.wrapping_add((eid as u8) & 3);
        }
        raw_ups.push(u);
        raw_dns.push(d);
    }

    let r4_b = r4_matrix_bytes(fe, dl)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "r4_matrix_bytes", e))?;
    let col_b = col_major_mxfp4_bytes(dl, fe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "col_major_mxfp4_bytes", e))?;
    let per_exp = (r4_b + 63) / 64 * 64 + (col_b + 63) / 64 * 64 + 128;
    let mut arena = NemochonkCpuArena::new_indexed(4 * per_exp, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "arena", e))?;
    for eid in 0..4usize {
        arena
            .insert_expert_mxfp4(0, eid, dl, fe, &raw_ups[eid], &raw_dns[eid])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "insert arena", e))?;
    }
    let mut cu = Vec::with_capacity(n_exp * raw_up_b);
    let mut cd = Vec::with_capacity(n_exp * raw_dn_b);
    for eid in 0..n_exp {
        cu.extend_from_slice(&raw_ups[eid]);
        cd.extend_from_slice(&raw_dns[eid]);
    }
    let dax = OptaneDaxDirectStore::from_raw_layers(
        1,
        vec![ColdDaxLayerInit {
            layer_idx: 0,
            n_expert: n_exp,
            latent_dim: dl,
            inter_dim: fe,
            all_up_raw: cu,
            all_down_raw: cd,
        }],
        default_dax_throttle_config(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "dax", e))?;

    let disp = NemochonkCpuMoeDispatcher::new(CpuMoePrecision::FastQ8_1, NEMOCHONK_RELU2_TANH_CLAMP);
    let mut m1_sc = CpuMoeScratch::new(dl, fe, 6)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "m1_sc", e))?;
    let mut b_sc = CpuMoeBatchScratch::new(dl, fe, 4, 24)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "b_sc", e))?;

    let iters = (ticks / 8).clamp(4, 16);
    for step in 0..iters {
        let mut perm: Vec<usize> = (0..n_exp).collect();
        rng.shuffle(&mut perm);
        let chosen: Vec<(usize, f32)> = perm[..6]
            .iter()
            .map(|&e| (e, 0.1 + 0.2 * rng.next_f32()))
            .collect();
        let z: Vec<f32> = (0..dl).map(|_| rng.signed_f32(1.0)).collect();
        let mut y = vec![0.0f32; dl];
        let _ = disp
            .dispatch_m1_tiered(
                Some(&arena),
                Some(&dax),
                0,
                &z,
                &chosen,
                &mut y,
                false,
                &mut m1_sc,
                pool,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + step, "dispatch_m1_tiered", e))?;

        let sched = m1_sc.last_m1_schedule_slots();
        if pool.is_some() {
            let mut saw_zone_a_m1 = false;
            let mut optane_first_m1 = !sched.is_empty();
            let mut slot_rows: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
            for &(slot, r0, r1) in &sched {
                let eid = chosen[slot].0;
                let is_optane = !arena.contains_expert(0, eid);
                if is_optane {
                    if saw_zone_a_m1 {
                        optane_first_m1 = false;
                    }
                } else {
                    saw_zone_a_m1 = true;
                }
                slot_rows.entry(slot).or_default().push((r0, r1));
            }
            let mut cover_ok = slot_rows.len() == chosen.len();
            for ranges in slot_rows.values_mut() {
                ranges.sort_unstable();
                let mut cur = 0usize;
                for &(r0, r1) in ranges.iter() {
                    if r0 != cur || r1 <= r0 {
                        cover_ok = false;
                    }
                    cur = r1;
                }
                if cur != fe {
                    cover_ok = false;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + step,
                optane_first_m1 && cover_ok,
                "dispatch_m1_tiered schedules all Optane tiles strictly before Zone-A tiles and covers 0..fe contiguously",
                || format!("step={step} opt_first={optane_first_m1} cover={cover_ok} sched={sched:?}"),
            )?;
            checks += 1;
        } else {
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + step,
                sched.is_empty(),
                "serial dispatch_m1_tiered (pool=None) bypasses row-tile task queue",
                || format!("step={step} sched={sched:?}"),
            )?;
            checks += 1;
        }

        let m_b = 4usize;
        let zb: Vec<f32> = (0..m_b * dl).map(|_| rng.signed_f32(1.0)).collect();
        let mut yb = vec![0.0f32; m_b * dl];
        let routes = vec![
            BatchExpertRoute { token_idx: 0, slot_idx: 0, expert_id: 0, weight: 0.4 },
            BatchExpertRoute { token_idx: 1, slot_idx: 0, expert_id: 0, weight: 0.4 },
            BatchExpertRoute { token_idx: 2, slot_idx: 0, expert_id: 0, weight: 0.4 },
            BatchExpertRoute { token_idx: 3, slot_idx: 0, expert_id: 0, weight: 0.4 },
            BatchExpertRoute { token_idx: 0, slot_idx: 1, expert_id: 1, weight: 0.3 },
            BatchExpertRoute { token_idx: 1, slot_idx: 1, expert_id: 1, weight: 0.3 },
            BatchExpertRoute { token_idx: 2, slot_idx: 1, expert_id: 5, weight: 0.3 },
            BatchExpertRoute { token_idx: 3, slot_idx: 1, expert_id: 6, weight: 0.3 },
            BatchExpertRoute { token_idx: 0, slot_idx: 2, expert_id: 4, weight: 0.3 },
            BatchExpertRoute { token_idx: 1, slot_idx: 2, expert_id: 4, weight: 0.3 },
        ];
        let _ = disp
            .dispatch_batch_grouped_tiered(
                Some(&arena),
                Some(&dax),
                0,
                &zb,
                m_b,
                &routes,
                &mut yb,
                false,
                &mut b_sc,
                pool,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60 + step, "dispatch_batch", e))?;
        let grp_sched = b_sc.last_group_schedule_eids();
        let mut saw_za_grp = false;
        let mut grp_opt_first = !grp_sched.is_empty();
        for &(eid, is_opt) in &grp_sched {
            let exp_opt = !arena.contains_expert(0, eid);
            if is_opt != exp_opt {
                grp_opt_first = false;
            }
            if is_opt {
                if saw_za_grp {
                    grp_opt_first = false;
                }
            } else {
                saw_za_grp = true;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            60 + step,
            grp_opt_first && grp_sched.len() == 5,
            "dispatch_batch_grouped_tiered schedules all Optane groups strictly before higher-multiplicity Zone-A groups",
            || format!("step={step} grp_sched={grp_sched:?}"),
        )?;
        fold_trace(&mut trace, grp_sched.len() as u64);
        checks += 1;
    }

    Ok((checks, trace))
}

fn run_wave_a6_flash_official_mtp_pinning_once() -> Result<u64, SimFailure> {
    let scenario = "nemochonk_wave_a6_official_flash_mtp_pinning";
    let seed = 0u64;
    let mut checks = 0u64;

    let flash = NemoChonkConfig::official_flash_422b();
    let n_moe = flash.n_total_moe_layers();
    let mtp_moe = n_moe - 1;
    let n_exp = flash.n_expert;
    let exp_bytes = flash.mxfp4_expert_bytes(3).unwrap_or(11_698_176);

    let inp = NemoChonkBudgetInput {
        dense_vram_bytes: 10_240 * 1024 * 1024,
        token_embd_host_bytes: 1_536 * 1024 * 1024,
        total_routed_bytes: n_moe * n_exp * exp_bytes,
        mean_expert_bytes: exp_bytes,
        max_context: 32_768,
        max_slots: 1,
        kv_quant: NemoChonkKvQuant::F16,
        mtp_draft_depth: 3,
        vram_cap_bytes: NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_cap_bytes: 121_856 * 1024 * 1024,
        sys_ram_cap_bytes: NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_reserve_bytes: 8_192 * 1024 * 1024,
        scratch_vram_bytes: 512 * 1024 * 1024,
        cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
        target_decode_tok_s: 10.0,
        hot_hit_rate: 0.90,
        optane_max_read_mb_s: NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
        allow_optane_dax: true,
    };
    let plan = plan_nemochonk_memory_budget(&flash, &inp)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "flash plan", e))?;

    let mut strides_w = vec![exp_bytes; n_moe];
    strides_w[mtp_moe] = exp_bytes.saturating_add(64);
    let strides_0 = vec![exp_bytes; n_moe];
    let mut profile = vec![0u64; n_moe * n_exp];
    for il in 0..n_moe {
        for e in 0..n_exp {
            profile[il * n_exp + e] = if il == mtp_moe && e >= 400 {
                0
            } else {
                20_000 / ((e as u64) + 1)
            };
        }
    }

    let w1 = build_nemochonk_layer_weights(&flash, 1.0);
    let w3 = build_nemochonk_layer_weights(&flash, 3.0);
    let w0 = build_nemochonk_layer_weights(&flash, 0.0);

    let floor_w1 = resolve_vcache_min_floor_slots(n_exp, n_moe, plan.vcache_vram_bytes, exp_bytes, false);
    let floor_w3 = resolve_vcache_min_floor_slots(n_exp, n_moe, plan.vcache_vram_bytes, exp_bytes, true);
    let floor_w0 = resolve_vcache_min_floor_slots(n_exp, n_moe - 1, plan.vcache_vram_bytes, exp_bytes, true);

    let mut cfg1 = VcachePolicyConfig::default();
    cfg1.min_floor_slots = floor_w1;
    let mut cfg3 = VcachePolicyConfig::default();
    cfg3.min_floor_slots = floor_w3;
    let mut cfg0 = VcachePolicyConfig::default();
    cfg0.min_floor_slots = floor_w0;

    let vc1 = NemoChonkVcache::new_with_global_zone_a_weighted(
        &strides_w,
        n_exp,
        plan.vcache_vram_bytes,
        plan.zone_a_expert_slots,
        true,
        true,
        Some(&profile),
        Some(&w1),
        cfg1,
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "vc_w1", e))?;
    let vc3 = NemoChonkVcache::new_with_global_zone_a_weighted(
        &strides_w,
        n_exp,
        plan.vcache_vram_bytes,
        plan.zone_a_expert_slots,
        true,
        true,
        Some(&profile),
        Some(&w3),
        cfg3,
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "vc_w3", e))?;
    let vc0 = NemoChonkVcache::new_with_global_zone_a_weighted(
        &strides_0,
        n_exp,
        plan.vcache_vram_bytes,
        plan.zone_a_expert_slots,
        true,
        true,
        Some(&profile),
        Some(&w0),
        cfg0,
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "vc_w0", e))?;

    let (m1_v, _m1_z, _m1_o) = vc1.count_layer_tiers(mtp_moe);
    let (m3_v, m3_z, m3_o) = vc3.count_layer_tiers(mtp_moe);
    let (m0_v, _m0_z, _m0_o) = vc0.count_layer_tiers(mtp_moe);
    let (t3_v, t3_z, t3_o) = vc3.count_tiers();
    let total_exp = n_moe * n_exp;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        vc1.verify_invariants().is_ok()
            && vc3.verify_invariants().is_ok()
            && vc0.verify_invariants().is_ok()
            && m3_o == 0
            && m3_v + m3_z == n_exp
            && m3_v > m1_v
            && m0_v == 0
            && t3_v + t3_z + t3_o == total_exp,
        "official Flash-422B blk.52 weighted pinning achieves 0 Optane spill, strictly more VRAM at w=3.0 than w=1.0, and 0 VRAM at K=0 (w=0.0)",
        || {
            format!(
                "m1_v={m1_v} m3=({m3_v},{m3_z},{m3_o}) m0_v={m0_v} tot=({t3_v},{t3_z},{t3_o})/{total_exp}"
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

fn run_wave_a6_mtp_pinning_and_shortlist_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "nemochonk_wave_a6_mtp_pinning_shortlist";
    let mut rng = SimRng::new(seed ^ 0x4E43_4136_5742);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let n_layers = 12usize;
    let mtp_l = n_layers - 1;
    let n_exp = 64usize;
    let stride = 4_096usize;
    let strides = vec![stride; n_layers];
    let target_bytes = (n_layers * 14) * stride;
    let zone_a_slots = n_layers * 36;

    let mut profile = vec![0u64; n_layers * n_exp];
    for il in 0..n_layers {
        let shift = (rng.next_u32() as usize) % n_exp;
        for rank in 0..n_exp {
            let eid = (rank + shift) % n_exp;
            let count = if il == mtp_l && rank >= 48 {
                0
            } else {
                let jitter = 1 + (rng.next_u64() % 5);
                (10_000 / ((rank as u64) + 1)).saturating_add(jitter)
            };
            profile[il * n_exp + eid] = count;
        }
    }

    let w_grid = [0.0f64, 1.0, 3.0, 6.0];
    let mut prev_v = 0usize;
    let mut v_at_1 = 0usize;
    let mut v_at_3 = 0usize;
    for (wi, &wm) in w_grid.iter().enumerate() {
        let mut lw = vec![1.0f64; n_layers];
        lw[mtp_l] = wm;
        let alloc = compute_global_slot_allocation_weighted(
            &strides,
            n_exp,
            target_bytes,
            Some(&profile),
            Some(&lw),
            VcacheMode::Global,
            4,
        );
        let used: usize = alloc.iter().zip(strides.iter()).map(|(s, st)| s * st).sum();
        if wi == 1 {
            v_at_1 = alloc[mtp_l];
        } else if wi == 2 {
            v_at_3 = alloc[mtp_l];
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            wi as u64,
            alloc[mtp_l] >= prev_v && used <= target_bytes && (wm > 0.0 || alloc[mtp_l] == 0),
            "seeded Zipf weighted VRAM allocation is monotonic in MTP weight and bounded by target_bytes",
            || format!("wm={wm} prev={prev_v} got={} used={used}/{target_bytes}", alloc[mtp_l]),
        )?;
        prev_v = alloc[mtp_l];
        fold_trace(&mut trace, alloc[mtp_l] as u64);
        checks += 1;
    }

    let mut lw3 = vec![1.0f64; n_layers];
    lw3[mtp_l] = parse_mtp_vram_weight_env(None, 3)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "parse_w3", e))?;
    let mut vcfg = VcachePolicyConfig::default();
    vcfg.min_floor_slots = 4;
    let mut vc = NemoChonkVcache::new_with_global_zone_a_weighted(
        &strides,
        n_exp,
        target_bytes,
        zone_a_slots,
        true,
        true,
        Some(&profile),
        Some(&lw3),
        vcfg,
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "vc_dst", e))?;
    let (mtp_v, mtp_z, mtp_o) = vc.count_layer_tiers(mtp_l);
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        v_at_3 >= v_at_1 && mtp_o == 0 && mtp_v + mtp_z == n_exp && vc.verify_invariants().is_ok(),
        "seeded Zipf weighted NemoChonkVcache pins 100% of MTP experts in VRAM+Zone-A with 0 Optane spill",
        || format!("v1={v_at_1} v3={v_at_3} mtp=({mtp_v},{mtp_z},{mtp_o})"),
    )?;
    checks += 1;

    let n_steps = ticks.min(24);
    for t in 0..n_steps {
        let il = (rng.next_u32() as usize) % n_layers;
        let eids: [usize; 4] = [
            (rng.next_u32() as usize) % n_exp,
            (rng.next_u32() as usize) % n_exp,
            (rng.next_u32() as usize) % n_exp,
            (rng.next_u32() as usize) % n_exp,
        ];
        let (cmds, _) = vc.record_step(il, &eids, 2_000_000, 25, 65, true, 1, 0.9, 1.15);
        for cmd in cmds {
            vc.complete_promotion(cmd);
        }
        let (tv, tz, to) = vc.count_tiers();
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + t,
            tv + tz + to == n_layers * n_exp && vc.verify_invariants().is_ok(),
            "dynamic promotions on weighted ARENA_EXCL NemoChonkVcache preserve invariants and conservation",
            || format!("t={t} tiers=({tv},{tz},{to})"),
        )?;
        fold_trace(&mut trace, ((tv as u64) << 16) ^ (tz as u64));
        checks += 1;
    }

    let vocab = 2_048usize;
    let mandatory = 128usize;
    let target_size = 512usize;
    let high_peak_base = 1_024usize;
    let n_tokens = 4_000usize;
    let mut stream = Vec::with_capacity(n_tokens);
    for _ in 0..n_tokens {
        let u = rng.next_u32() % 1000;
        let tok = if u < 120 {
            (rng.next_u32() as usize) % mandatory
        } else if u < 940 {
            let r = (rng.next_u32() as usize) % 256;
            high_peak_base + ((r * r) / 256)
        } else {
            mandatory + ((rng.next_u32() as usize) % (vocab - mandatory))
        };
        stream.push(tok as u32);
    }
    let split = (stream.len() * 9) / 10;
    let train = &stream[..split];
    let heldout = &stream[split..];

    let build_shortlist_ids = |train_ids: &[u32]| -> Vec<u32> {
        let mut counts = vec![0u64; vocab];
        for &id in train_ids {
            counts[id as usize] += 1;
        }
        let mut out: Vec<u32> = (0..mandatory as u32).collect();
        let mut ranked: Vec<(u32, u64)> = (mandatory..vocab)
            .map(|id| (id as u32, counts[id]))
            .collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(id, _) in ranked.iter().take(target_size - mandatory) {
            out.push(id);
        }
        out
    };
    let sl1 = build_shortlist_ids(train);
    let mut train_rev = train.to_vec();
    train_rev.reverse();
    let sl2 = build_shortlist_ids(&train_rev);

    let mut body = String::from("# tekken_shortlist dst\n");
    for &id in &sl1 {
        body.push_str(&format!("{id}\n"));
    }
    let parsed = parse_nemochonk_shortlist_text(&body, vocab)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 80, "parse_shortlist", e))?;
    let mut in_freq = vec![false; vocab];
    for &id in &parsed {
        in_freq[id as usize] = true;
    }
    let freq_hits = heldout.iter().filter(|&&t| in_freq[t as usize]).count();
    let prefix_hits = heldout.iter().filter(|&&t| (t as usize) < target_size).count();
    let mand_ok = parsed[..mandatory]
        .iter()
        .enumerate()
        .all(|(i, &id)| id == i as u32);
    let mut train_counts = vec![0u64; vocab];
    for &id in train {
        train_counts[id as usize] += 1;
    }
    let tie_order_ok = parsed[mandatory..].windows(2).all(|w| {
        let c0 = train_counts[w[0] as usize];
        let c1 = train_counts[w[1] as usize];
        c0 > c1 || (c0 == c1 && w[0] < w[1])
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        81,
        sl1 == sl2
            && parsed == sl1
            && parsed.len() == target_size
            && mand_ok
            && tie_order_ok
            && freq_hits > prefix_hits
            && (freq_hits as f64) / (heldout.len() as f64) >= 0.90,
        "corpus-frequency Tekken shortlist preserves mandatory prefix, deterministic frequency+ascending-ID tie-break, parser round-trip, and strictly beats contiguous prefix coverage",
        || {
            format!(
                "len={} mand={mand_ok} tie={tie_order_ok} freq_hits={freq_hits}/{} prefix_hits={prefix_hits}",
                parsed.len(),
                heldout.len()
            )
        },
    )?;
    fold_trace(&mut trace, (freq_hits as u64) ^ ((parsed[mandatory] as u64) << 16));
    checks += 1;

    Ok((checks, trace))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    report.checks_passed += run_static_invariants_once()?;
    report.checks_passed += run_wave_a6_flash_official_mtp_pinning_once()?;

    let ticks = cfg.ticks.max(32);
    let mut first_seed_hash: Option<(u64, u64)> = None;
    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let (c1, h1) = run_pattern_and_config_fuzz_dst(seed, ticks)?;
        let (c2, h2) = run_budget_fuzz_dst(seed, ticks)?;
        let (c3, h3) = run_span_prefill_and_vcache_borrow_dst(seed, ticks)?;
        let (c4, h4) = run_wave_a4_span_radix_and_borrow_dst(seed, ticks)?;
        let (c5, h5) = run_wave_a4_zipf_arena_excl_and_cache_prior_dst(seed, ticks)?;
        let (c6, h6) = run_wave_a4_miss_coexec_and_shortlist_dst(seed, ticks)?;
        let (c7, h7) = run_wave_a4_optane_thermal_poller_dst(seed, ticks)?;
        let (c8, h8) = run_wave_a5_reserve_and_optane_schedule_dst(seed, ticks, None)?;
        let (c9, h9) = run_wave_a6_mtp_pinning_and_shortlist_dst(seed, ticks)?;
        let mut h = 0u64;
        fold_trace(&mut h, h1);
        fold_trace(&mut h, h2);
        fold_trace(&mut h, h3);
        fold_trace(&mut h, h4);
        fold_trace(&mut h, h5);
        fold_trace(&mut h, h6);
        fold_trace(&mut h, h7);
        fold_trace(&mut h, h8);
        fold_trace(&mut h, h9);
        Ok((seed, c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9, h))
    })?;
    for (seed, checks, h) in per_seed {
        if first_seed_hash.is_none() {
            first_seed_hash = Some((seed, h));
        }
        report.seeds_run += 1;
        report.ticks_total += ticks;
        report.checks_passed += checks;
    }

    let heavy = cfg.heavy_seeds();
    if !heavy.is_empty() {
        report.checks_passed += with_pinned_pool(2, || -> Result<u64, SimFailure> {
            let pool = PinnedWorkerPool::new(2);
            let mut c = 0u64;
            for &seed in heavy {
                let (cp, _) = run_wave_a5_reserve_and_optane_schedule_dst(seed, ticks, Some(&pool))?;
                c += cp;
            }
            Ok(c)
        })?;
    }

    if let Some((seed0, exp_hash)) = first_seed_hash {
        let (_, r1) = run_pattern_and_config_fuzz_dst(seed0, ticks)?;
        let (_, r2) = run_budget_fuzz_dst(seed0, ticks)?;
        let (_, r3) = run_span_prefill_and_vcache_borrow_dst(seed0, ticks)?;
        let (_, r4) = run_wave_a4_span_radix_and_borrow_dst(seed0, ticks)?;
        let (_, r5) = run_wave_a4_zipf_arena_excl_and_cache_prior_dst(seed0, ticks)?;
        let (_, r6) = run_wave_a4_miss_coexec_and_shortlist_dst(seed0, ticks)?;
        let (_, r7) = run_wave_a4_optane_thermal_poller_dst(seed0, ticks)?;
        let (_, r8) = run_wave_a5_reserve_and_optane_schedule_dst(seed0, ticks, None)?;
        let (_, r9) = run_wave_a6_mtp_pinning_and_shortlist_dst(seed0, ticks)?;
        let mut replay = 0u64;
        fold_trace(&mut replay, r1);
        fold_trace(&mut replay, r2);
        fold_trace(&mut replay, r3);
        fold_trace(&mut replay, r4);
        fold_trace(&mut replay, r5);
        fold_trace(&mut replay, r6);
        fold_trace(&mut replay, r7);
        fold_trace(&mut replay, r8);
        fold_trace(&mut replay, r9);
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
