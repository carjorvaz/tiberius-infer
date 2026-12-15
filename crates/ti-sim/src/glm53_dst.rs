use std::collections::{BTreeMap, BTreeSet};

use ti_cuda::validate_sm75_static_smem;
use ti_format::gguf::{GgmlType, GgufModel, GgufValue};
use ti_glm53::config::{
    plan_glm53_3tier_budget, Glm53Arch, Glm53BudgetInput, Glm53Config, Glm53KvQuant, Glm53MlpKind,
    Glm53RuntimeConfig, Glm53Track, Glm53WeightFormat, LayerAttnKind,
    GLM53_744B_EXL3_MIXEDK_OPTANE_MAX_MB_S, GLM53_744B_EXLR8_BIT332_OPTANE_MAX_MB_S,
    GLM53_744B_EXLR8_HXH_OPTANE_MAX_MB_S, GLM53_744B_EXLR8_UP1_OPTANE_4WAY_MAX_MB_S,
    GLM53_744B_EXLR8_UP1_OPTANE_MAX_MB_S, GLM53_744B_IQ2XXS_OPTANE_MAX_MB_S,
    GLM53_CUDA_SLAB_BYTES, GLM53_DEFAULT_CUDA_OVERHEAD_MIB, GLM53_FLASH_IQ3S_OPTANE_MAX_MB_S,
    GLM53_FLASH_IQ4XS_OPTANE_MAX_MB_S, GLM53_FLASH_KDA_GATE_LOWER_BOUND,
    GLM53_SYS_RAM_HARD_CAP_MIB, GLM53_VRAM_HARD_CAP_MIB, GLM53_ZONE_A_CAP_MIB,
};
use ti_glm53::exl3_cpu::Exlr8PrefetchHint;
use ti_glm53::exl3_loader::{
    build_tiberius_hxh_manifest, build_tiberius_hxh_manifest_from_profile_bytes,
    classify_mount_path_str, Exlr8Manifest, Exlr8PlacementTier, TiberiusHxhConfig,
};
use ti_glm53::gpu_runtime::arena::{
    build_glm53_gpu_scratch_layout, parse_ndctl_list_dh_json, parse_optane_temp_millic,
    DecodeScratch, ZONE_A_DEFAULT_MAX_BYTES, ZONE_A_DEFAULT_MAX_MIB,
};
use ti_glm53::gpu_runtime::{
    dax_thermal_halt_cooldown_us, dax_thermal_halt_should_stay_halted,
    effective_dax_decision_for_temp, effective_dax_pace_delay_us, effective_vram_alloc_cap_bytes,
    rank_experts_for_placement, rank_experts_for_placement_with_waterfill,
    run_mid_step_thermal_cooldown_with, step_dax_halt_latch, ExpertPlacementCandidate,
    GLM53_DAX_DEEP_THROTTLE_TEMP_C, GLM53_DAX_HALT_POLL_DEFAULT_US, GLM53_DAX_HALT_POLL_MAX_US,
    GLM53_DAX_HALT_POLL_MIN_US, GLM53_DAX_HALT_RESUME_MAX_TEMP_C, GLM53_DAX_MAX_PACE_DELAY_US,
    GLM53_DAX_MID_STEP_COOL_MAX_ITERS, GLM53_DAX_PACE_STEP_US, GLM53_MTP_MISS_PENALTY_X100,
    GLM53_PMEM0_MISS_PENALTY_X100, GLM53_POOL_MISS_PENALTY_X100,
};
use ti_glm53::gpu_runtime::imc_sched::{
    ImcScheduleConfig, ImcScheduler, ProMoEPrefetcher, IMC_BURST_PMEM0_THREADS,
    IMC_BURST_POOL_THREADS, IMC_CONCURRENT_DDR_THREADS, IMC_CONCURRENT_PMEM0_THREADS,
    IMC_CONCURRENT_POOL_THREADS,
};
use ti_glm53::gpu_runtime::prefill::{group_routed_tokens_by_expert, plan_prefill_chunks};
use ti_glm53::gpu_runtime::spec_mtp::{
    Glm53DraftSource, Glm53SpecConfig, Glm53SpecGovernor, SpecVerifyPhase,
    GLM53_GREEDY_MTP_K2_MIN_CONF,
};
use ti_glm53::kda::{kda_step_layer, KdaLayerWeights, KdaModelState};
use ti_glm53::mla_dsa::{FullIndexerCache, IndexerHandoff, KpoolIndexerCache};
use ti_glm53::moe::ExpertTier;
use ti_glm53::mtp::{Glm53MtpSession, Glm53MtpState};
use ti_glm53::ptx::{
    audit_ptx_sm75, GLM53_CUDA_SRC, GLM53_EXL3_CUDA_SRC, GLM53_EXL3_K_BF16_GEMV_BATCH,
    GLM53_EXL3_K_BF16_GEMV_M1, GLM53_EXL3_K_BF16_TO_F16_RECONSTRUCT, GLM53_EXL3_K_F16_GEMV_M1,
    GLM53_EXL3_K_F32_GEMV_M1, GLM53_EXL3_K_F32_TO_F16_CONVERT, GLM53_EXL3_K_FP8_E4M3_B128_GEMV,
    GLM53_EXL3_K_FP8_E4M3_B128_RECONSTRUCT_F16, GLM53_EXL3_K_FWHT128_F32,
    GLM53_EXL3_K_INT8_G64_GEMV, GLM53_EXL3_K_INT8_G64_RECONSTRUCT_F16,
    GLM53_EXL3_K_MUL1_GEMV_BATCH, GLM53_EXL3_K_MUL1_GEMV_M1, GLM53_EXL3_K_MXFP8_G32_GEMV,
    GLM53_EXL3_K_MXFP8_G32_RECONSTRUCT_F16, GLM53_EXL3_K_RECONSTRUCT_F16,
    GLM53_EXL3_K_RECONSTRUCT_F16_NK, GLM53_EXL3_MAX_CTA_SMEM_BYTES, GLM53_K_EXTRACT_Q_PE_F32,
    GLM53_K_IDX_K_Q8_STORE, GLM53_K_IDX_ROPE_STORE_Q8_BATCH, GLM53_K_INDEXER_SCORE_Q8,
    GLM53_K_INTERLEAVE_KV_SPLIT_F32, GLM53_K_MLA_ABSORB_Q_F16, GLM53_K_MLA_ABSORB_Q_F16_BATCH,
    GLM53_K_MLA_EXPANDED_ATTN_DECODE, GLM53_K_MLA_EXTRACT_ROPE_Q_PE_BATCH,
    GLM53_K_MLA_KV_Q8_DEQUANT_BATCH, GLM53_K_MLA_KV_Q8_F16KPE_STORE, GLM53_K_MLA_KV_Q8_STORE,
    GLM53_K_MLA_PREFILL_BATCH_F32, GLM53_K_MLA_PREP_KV_STORE_Q8_BATCH, GLM53_K_MLA_PROJECT_V_F16,
    GLM53_K_MLA_PROJECT_V_F16_BATCH, GLM53_K_MLA_Q8_ATTN_DECODE,
    GLM53_K_MLA_Q8_F16KPE_ATTN_DECODE, GLM53_K_ROUTER_SIGMOID_BIAS_TOPK,
    GLM53_K_VCACHE_SWIGLU_SCATTER, GLM53_K_VEC_ADD_F32, GLM53_K_VEC_SCALE_ADD_F32,
    GLM53_MAX_CTA_SMEM_BYTES,
};
use ti_glm53::repack_r4::R4Matrix;
use ti_glm53::vcache::Glm53Vcache;
use ti_kv::{KvDtype, PagedKvPool};
use ti_moe::dax_throttle::{
    DaxThermalThrottle, DaxThrottleConfig, DaxThrottleMode, DEFAULT_DAX_THROTTLE_TEMP_C,
};
use ti_moe::profile::{TIEXPROF_MAGIC, TIEXPROF_VERSION};
use ti_moe::suffix::SuffixDraftConfig;
use ti_moe::vcache_policy::{VcacheMode, VcachePolicyConfig};

use crate::format_dst::build_gguf_image;
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, FaultConfig, SimConfig, SimFailure,
    SimReport, SimRng, TempFileGuard, ZipfSampler,
};

const SUITE: &str = "glm53_dst";

#[inline]
fn fold_trace(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

fn run_static_invariants_once() -> Result<u64, SimFailure> {
    let scenario = "glm53_static_invariants";
    let seed = 0u64;
    let mut checks = 0u64;

    let flash = Glm53Config::official_flash();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        flash.validate().is_ok()
            && flash.arch == Glm53Arch::Glm5Next
            && flash.n_layer == 45
            && flash.n_layer_nextn == 1
            && flash.block_count() == 46
            && flash.n_kda_layers() == 34
            && flash.n_dsa_layers() == 11
            && flash.n_full_indexer_layers() == 11
            && flash.n_shared_indexer_layers() == 0
            && flash.first_k_dense_replace == 3
            && flash.n_moe_layers() == 42
            && flash.n_embd == 4096
            && flash.vocab_size == 154_880
            && flash.q_lora_rank == 1536
            && flash.kv_lora_rank == 512
            && flash.qk_nope_head_dim == 256
            && flash.qk_rope_head_dim == 0
            && flash.indexer_kpool == 4
            && flash.indexer_kpool_select_tail
            && flash.has_mhc()
            && flash.hc_mult == 4
            && flash.hc_sinkhorn_iters == 20
            && flash.attn_kind(0) == LayerAttnKind::Kda
            && flash.attn_kind(3) == LayerAttnKind::DsaNoPeMlaKpool
            && flash.attn_kind(44) == LayerAttnKind::Kda
            && flash.mlp_kind(2) == Glm53MlpKind::Dense
            && flash.mlp_kind(3) == Glm53MlpKind::SparseMoE
            && (flash.swiglu_clamp_exp_at(3) - 10.0).abs() < 1e-6
            && (flash.swiglu_clamp_dense_at(0) - 10.0).abs() < 1e-6,
        "GLM-5.3-Flash official geometry matches 45L+1 MTP (34 KDA / 11 kpool-4 DSA, mHC=4, clamp=10)",
        || {
            format!(
                "kda={} dsa={} moe={}",
                flash.n_kda_layers(),
                flash.n_dsa_layers(),
                flash.n_moe_layers()
            )
        },
    )?;
    checks += 1;

    let full = Glm53Config::official_744b();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        full.validate().is_ok()
            && full.arch == Glm53Arch::GlmDsa
            && full.n_layer == 78
            && full.n_layer_nextn == 1
            && full.block_count() == 79
            && full.n_kda_layers() == 0
            && full.n_dsa_layers() == 78
            && full.n_full_indexer_layers() == 21
            && full.n_shared_indexer_layers() == 57
            && full.first_k_dense_replace == 3
            && full.n_moe_layers() == 75
            && full.n_embd == 6144
            && full.vocab_size == 154_880
            && full.q_lora_rank == 2048
            && full.kv_lora_rank == 512
            && full.qk_nope_head_dim == 192
            && full.qk_rope_head_dim == 64
            && (full.rope_freq_base - 8_000_000.0).abs() < 1.0
            && !full.has_mhc()
            && full.attn_kind(0) == LayerAttnKind::DsaRopeMlaFull
            && full.attn_kind(2) == LayerAttnKind::DsaRopeMlaFull
            && full.attn_kind(3) == LayerAttnKind::DsaRopeMlaShared
            && full.attn_kind(6) == LayerAttnKind::DsaRopeMlaFull
            && full.attn_kind(74) == LayerAttnKind::DsaRopeMlaFull
            && full.attn_kind(75) == LayerAttnKind::DsaRopeMlaShared
            && full.swiglu_clamp_exp_at(3) == 0.0,
        "GLM-5.3 744B official geometry matches 78L+1 MTP (21 full / 57 shared DSA, zero KDA/mHC)",
        || {
            format!(
                "full={} shared={} moe={}",
                full.n_full_indexer_layers(),
                full.n_shared_indexer_layers(),
                full.n_moe_layers()
            )
        },
    )?;
    checks += 1;

    for (tick, track, valid_bw, bad_bw) in [
        (2u64, Glm53Track::FlashIq3S, "4000", "4500"),
        (3u64, Glm53Track::FlashIq4Xs, "6000", "6500"),
        (4u64, Glm53Track::Full744bIq2Xxs, "11500", "12000"),
        (20u64, Glm53Track::Full744bExlr8Up1, "13800", "14000"),
        (21u64, Glm53Track::Full744bExlr8Bit332, "11500", "12000"),
        (22u64, Glm53Track::Full744bExlr8Hxh, "11500", "12000"),
        (23u64, Glm53Track::Full744bExl3MixedK, "8000", "8500"),
    ] {
        let mut env_ok = BTreeMap::new();
        env_ok.insert("TI_GLM53_THREADS", "12");
        env_ok.insert("TI_GLM53_VRAM_CAP_MIB", "21504");
        env_ok.insert("TI_GLM53_SYS_RAM_CAP_MIB", "148480");
        env_ok.insert("TI_GLM53_ZONE_A_CAP_MIB", "130048");
        env_ok.insert("TI_GLM53_OPTANE_MAX_MB_S", valid_bw);
        env_ok.insert("TI_GLM53_OPTANE_THROTTLE_C", "72");
        env_ok.insert("TI_GLM53_KV_QUANT", "q8_0");
        env_ok.insert("TI_GLM53_VCACHE_MODE", "global");
        let parsed = Glm53RuntimeConfig::parse_from(track, |k| env_ok.get(k).map(|s| (*s).to_string()));
        let mut env_over_bw = env_ok.clone();
        env_over_bw.insert("TI_GLM53_OPTANE_MAX_MB_S", bad_bw);
        let parsed_bad_bw =
            Glm53RuntimeConfig::parse_from(track, |k| env_over_bw.get(k).map(|s| (*s).to_string()));
        let mut env_over_vram = env_ok.clone();
        env_over_vram.insert("TI_GLM53_VRAM_CAP_MIB", "22000");
        let parsed_bad_vram = Glm53RuntimeConfig::parse_from(track, |k| {
            env_over_vram.get(k).map(|s| (*s).to_string())
        });
        let mut env_over_temp = env_ok;
        env_over_temp.insert("TI_GLM53_OPTANE_THROTTLE_C", "75");
        let parsed_bad_temp = Glm53RuntimeConfig::parse_from(track, |k| {
            env_over_temp.get(k).map(|s| (*s).to_string())
        });
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            parsed.as_ref().is_ok_and(|c| c.dax_throttle_config().is_ok())
                && parsed_bad_bw.is_err()
                && parsed_bad_vram.is_err()
                && parsed_bad_temp.is_err()
                && Glm53Track::parse(track.as_str()) == Ok(track),
            "Glm53RuntimeConfig enforces per-track Optane MB/s, VRAM 21504 MiB, and 72 C throttle caps",
            || format!("track={track:?} ok={parsed:?} bad_bw={parsed_bad_bw:?}"),
        )?;
        checks += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        24,
        Glm53Track::Full744bExlr8Up1.max_optane_read_mb_s_for_dimms(false)
            == GLM53_744B_EXLR8_UP1_OPTANE_4WAY_MAX_MB_S
            && Glm53Track::Full744bExlr8Up1.max_optane_read_mb_s_for_dimms(true)
                == GLM53_744B_EXLR8_UP1_OPTANE_MAX_MB_S
            && Glm53Track::Full744bExlr8Bit332.max_optane_read_mb_s()
                == GLM53_744B_EXLR8_BIT332_OPTANE_MAX_MB_S
            && Glm53Track::Full744bExlr8Hxh.max_optane_read_mb_s()
                == GLM53_744B_EXLR8_HXH_OPTANE_MAX_MB_S
            && Glm53Track::Full744bExl3MixedK.max_optane_read_mb_s()
                == GLM53_744B_EXL3_MIXEDK_OPTANE_MAX_MB_S
            && Glm53Track::Full744bExlr8Up1.weight_format() == Glm53WeightFormat::Exlr8
            && Glm53Track::Full744bExlr8Bit332.weight_format() == Glm53WeightFormat::Exlr8
            && Glm53Track::Full744bExlr8Hxh.weight_format() == Glm53WeightFormat::Exlr8
            && Glm53Track::Full744bExl3MixedK.weight_format() == Glm53WeightFormat::Exl3Safetensors
            && Glm53Track::Full744bIq2Xxs.weight_format() == Glm53WeightFormat::Gguf
            && Glm53WeightFormat::parse(Glm53WeightFormat::Gguf.as_str())
                == Ok(Glm53WeightFormat::Gguf)
            && Glm53WeightFormat::parse(Glm53WeightFormat::Exlr8.as_str())
                == Ok(Glm53WeightFormat::Exlr8)
            && Glm53WeightFormat::parse(Glm53WeightFormat::Exl3Safetensors.as_str())
                == Ok(Glm53WeightFormat::Exl3Safetensors),
        "EXLR8/EXL3 tracks expose exact 4-way/5-DIMM Optane ceilings and weight formats",
        || "EXLR8/EXL3 track metadata mismatch".to_string(),
    )?;
    checks += 1;

    let hf_744b_json = br#"{
        "model_type": "glm_moe_dsa",
        "architectures": ["GlmMoeDsaForCausalLM"],
        "num_hidden_layers": 78,
        "num_nextn_predict_layers": 1,
        "hidden_size": 6144,
        "vocab_size": 154880,
        "max_position_embeddings": 1048576,
        "num_attention_heads": 64,
        "q_lora_rank": 2048,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "rms_norm_eps": 1e-5,
        "layer_norm_eps": 1e-6,
        "rope_theta": 8000000.0,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "first_k_dense_replace": 3,
        "intermediate_size": 12288,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "n_shared_experts": 1,
        "moe_intermediate_size": 2048,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true
    }"#;
    let parsed_hf = Glm53Config::from_hf_config_json(hf_744b_json).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 25, "from_hf_config_json 744B", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        25,
        parsed_hf == full,
        "Glm53Config::from_hf_config_json matches official_744b() exactly",
        || format!("parsed={parsed_hf:?}"),
    )?;
    checks += 1;

    let check_gguf_mla = |tag: &str,
                          extra_kvs: &[(&str, GgufValue)],
                          tensors: &[(&str, &[u64], GgmlType, &[u8])]|
     -> Result<Glm53Config, String> {
        let mut kvs: Vec<(&str, GgufValue)> = vec![
            ("general.architecture", GgufValue::String("glm-dsa".to_string())),
            ("glm-dsa.block_count", GgufValue::U32(4)),
            ("glm-dsa.embedding_length", GgufValue::U32(256)),
            ("glm-dsa.context_length", GgufValue::U32(1024)),
            ("glm-dsa.attention.head_count", GgufValue::U32(4)),
            ("glm-dsa.attention.q_lora_rank", GgufValue::U32(32)),
            ("glm-dsa.attention.kv_lora_rank", GgufValue::U32(64)),
            ("glm-dsa.rope.dimension_count", GgufValue::U32(64)),
            ("glm-dsa.leading_dense_block_count", GgufValue::U32(1)),
        ];
        for (k, v) in extra_kvs {
            kvs.push((*k, v.clone()));
        }
        let img = build_gguf_image(32, &kvs, tensors);
        let guard = TempFileGuard::new(tag, seed, "gguf");
        std::fs::write(guard.path(), &img).map_err(|e| e.to_string())?;
        let model = GgufModel::open(guard.path()).map_err(|e| e.to_string())?;
        Glm53Config::from_gguf(&model).map_err(|e| e.to_string())
    };
    let cfg_mla_only = check_gguf_mla(
        "mla192_only",
        &[("glm-dsa.attention.key_length_mla", GgufValue::U32(192))],
        &[],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26, "key_length_mla=192 only", e))?;
    let cfg_mla_pair = check_gguf_mla(
        "mla192_pair",
        &[
            ("glm-dsa.attention.key_length_mla", GgufValue::U32(192)),
            ("glm-dsa.attention.key_length", GgufValue::U32(256)),
        ],
        &[],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 27, "key_length_mla=192+key_length=256", e))?;
    let kb_buf = vec![0u8; 192 * 64 * 2];
    let qb_buf = vec![0u8; 32 * 4 * 256 * 2];
    let cfg_mla_tensors = check_gguf_mla(
        "mla192_tensors",
        &[("glm-dsa.attention.key_length_mla", GgufValue::U32(192))],
        &[
            ("blk.0.attn_k_b.weight", &[192, 64][..], GgmlType::F16, kb_buf.as_slice()),
            ("blk.0.attn_q_b.weight", &[32, 4 * 256][..], GgmlType::F16, qb_buf.as_slice()),
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "key_length_mla=192 tensors", e))?;
    let bad_qb_buf = vec![0u8; 32 * 4 * 192 * 2];
    let cfg_mla_mismatch = check_gguf_mla(
        "mla192_mismatch",
        &[("glm-dsa.attention.key_length_mla", GgufValue::U32(192))],
        &[
            ("blk.0.attn_k_b.weight", &[192, 64][..], GgmlType::F16, kb_buf.as_slice()),
            ("blk.0.attn_q_b.weight", &[32, 4 * 192][..], GgmlType::F16, bad_qb_buf.as_slice()),
        ],
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        28,
        cfg_mla_only.qk_nope_head_dim == 192
            && cfg_mla_only.qk_rope_head_dim == 64
            && cfg_mla_pair.qk_nope_head_dim == 192
            && cfg_mla_tensors.qk_nope_head_dim == 192
            && cfg_mla_mismatch.is_err(),
        "config.rs key_length_mla=192 resolves qk_nope_head_dim=192 (never 128) and rejects tensor mismatch",
        || {
            format!(
                "only={} pair={} tensors={} mismatch_err={}",
                cfg_mla_only.qk_nope_head_dim,
                cfg_mla_pair.qk_nope_head_dim,
                cfg_mla_tensors.qk_nope_head_dim,
                cfg_mla_mismatch.is_err()
            )
        },
    )?;
    checks += 1;

    let flash_iq3s_inp = Glm53BudgetInput {
        track: Glm53Track::FlashIq3S,
        dense_vram_bytes: 11_200 * 1024 * 1024,
        mtp_vram_bytes: 1_500 * 1024 * 1024,
        total_routed_bytes: 114usize * 1024 * 1024 * 1024,
        mean_expert_bytes: 9_800_000,
        max_context: 16_384,
        max_slots: 1,
        kv_quant: Glm53KvQuant::Q8_0,
        vram_cap_bytes: GLM53_VRAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_cap_bytes: GLM53_ZONE_A_CAP_MIB * 1024 * 1024,
        sys_ram_cap_bytes: GLM53_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
        scratch_vram_bytes: 512 * 1024 * 1024,
        cuda_overhead_bytes: GLM53_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
        target_decode_tok_s: 14.0,
        hot_hit_rate: 0.94,
        optane_max_read_mb_s: GLM53_FLASH_IQ3S_OPTANE_MAX_MB_S,
    };
    let plan_iq3s = plan_glm53_3tier_budget(&flash, &flash_iq3s_inp).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 5, "Flash IQ3_S 3-tier budget must succeed", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        plan_iq3s.total_vram_bytes <= flash_iq3s_inp.vram_cap_bytes
            && plan_iq3s.zone_b_spill_bytes == 0
            && plan_iq3s.total_sys_ram_bytes <= flash_iq3s_inp.sys_ram_cap_bytes
            && plan_iq3s.projected_optane_mb_s <= GLM53_FLASH_IQ3S_OPTANE_MAX_MB_S as f64
            && plan_iq3s.vcache_slots + plan_iq3s.zone_a_expert_slots + plan_iq3s.optane_cold_experts
                == flash.n_moe_layers() * flash.n_expert,
        "GLM-5.3-Flash IQ3_S budget upholds all caps and expert conservation",
        || format!("plan={plan_iq3s:?}"),
    )?;

    let flash_iq4xs_inp = Glm53BudgetInput {
        track: Glm53Track::FlashIq4Xs,
        dense_vram_bytes: 11_400 * 1024 * 1024,
        mtp_vram_bytes: 1_700 * 1024 * 1024,
        total_routed_bytes: 145usize * 1024 * 1024 * 1024,
        mean_expert_bytes: 12_500_000,
        max_context: 16_384,
        max_slots: 1,
        kv_quant: Glm53KvQuant::Q8_0,
        vram_cap_bytes: GLM53_VRAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_cap_bytes: GLM53_ZONE_A_CAP_MIB * 1024 * 1024,
        sys_ram_cap_bytes: GLM53_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
        scratch_vram_bytes: 512 * 1024 * 1024,
        cuda_overhead_bytes: GLM53_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
        target_decode_tok_s: 12.0,
        hot_hit_rate: 0.90,
        optane_max_read_mb_s: GLM53_FLASH_IQ4XS_OPTANE_MAX_MB_S,
    };
    let plan_iq4xs = plan_glm53_3tier_budget(&flash, &flash_iq4xs_inp).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 6, "Flash IQ4_XS 3-tier budget must succeed", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        plan_iq4xs.total_vram_bytes <= flash_iq4xs_inp.vram_cap_bytes
            && plan_iq4xs.zone_b_spill_bytes == 0
            && plan_iq4xs.total_sys_ram_bytes <= flash_iq4xs_inp.sys_ram_cap_bytes
            && plan_iq4xs.projected_optane_mb_s <= GLM53_FLASH_IQ4XS_OPTANE_MAX_MB_S as f64
            && plan_iq4xs.vcache_slots + plan_iq4xs.zone_a_expert_slots + plan_iq4xs.optane_cold_experts
                == flash.n_moe_layers() * flash.n_expert,
        "GLM-5.3-Flash IQ4_XS budget upholds all caps and expert conservation",
        || format!("plan={plan_iq4xs:?}"),
    )?;

    let full_iq2xxs_inp = Glm53BudgetInput {
        track: Glm53Track::Full744bIq2Xxs,
        dense_vram_bytes: 12_200 * 1024 * 1024,
        mtp_vram_bytes: 1_200 * 1024 * 1024,
        total_routed_bytes: 215usize * 1024 * 1024 * 1024,
        mean_expert_bytes: 11_500_000,
        max_context: 16_384,
        max_slots: 1,
        kv_quant: Glm53KvQuant::Q8_0,
        vram_cap_bytes: GLM53_VRAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_cap_bytes: GLM53_ZONE_A_CAP_MIB * 1024 * 1024,
        sys_ram_cap_bytes: GLM53_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
        scratch_vram_bytes: 512 * 1024 * 1024,
        cuda_overhead_bytes: GLM53_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
        target_decode_tok_s: 7.0,
        hot_hit_rate: 0.78,
        optane_max_read_mb_s: GLM53_744B_IQ2XXS_OPTANE_MAX_MB_S,
    };
    let plan_744b = plan_glm53_3tier_budget(&full, &full_iq2xxs_inp).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 7, "744B IQ2_XXS 3-tier budget must succeed", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        plan_744b.total_vram_bytes <= full_iq2xxs_inp.vram_cap_bytes
            && plan_744b.zone_b_spill_bytes == 0
            && plan_744b.total_sys_ram_bytes <= full_iq2xxs_inp.sys_ram_cap_bytes
            && plan_744b.projected_optane_mb_s <= GLM53_744B_IQ2XXS_OPTANE_MAX_MB_S as f64
            && plan_744b.vcache_slots + plan_744b.zone_a_expert_slots + plan_744b.optane_cold_experts
                == full.n_moe_layers() * full.n_expert,
        "GLM-5.3 744B IQ2_XXS budget upholds all caps and expert conservation",
        || format!("plan={plan_744b:?}"),
    )?;

    let mut bad_arch_mismatch = full_iq2xxs_inp.clone();
    bad_arch_mismatch.track = Glm53Track::FlashIq3S;
    let mut bad_optane_bw = full_iq2xxs_inp;
    bad_optane_bw.hot_hit_rate = 0.05;
    bad_optane_bw.target_decode_tok_s = 25.0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        plan_glm53_3tier_budget(&full, &bad_arch_mismatch).is_err()
            && plan_glm53_3tier_budget(&full, &bad_optane_bw).is_err(),
        "3-tier budget rejects arch/track mismatch and over-Optane bandwidth plans",
        || "expected budget rejections".to_string(),
    )?;
    let grouped = group_routed_tokens_by_expert(&[
        vec![(9, 0.6), (2, 0.4)],
        vec![(2, 0.7), (5, 0.3)],
        vec![(9, 0.5), (5, 0.5)],
    ]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        19,
        grouped.len() == 3
            && grouped[0].expert_id == 2
            && grouped[0].token_indices == [0, 1]
            && grouped[1].expert_id == 5
            && grouped[1].token_indices == [1, 2]
            && grouped[2].expert_id == 9
            && grouped[2].token_indices == [0, 2],
        "group_routed_tokens_by_expert produces deterministic ascending expert batches",
        || format!("grouped={grouped:?}"),
    )?;
    checks += 5;

    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        validate_sm75_static_smem(GLM53_MAX_CTA_SMEM_BYTES).is_ok()
            && GLM53_MAX_CTA_SMEM_BYTES <= 17_920,
        "GLM53_MAX_CTA_SMEM_BYTES respects Turing sm_75 17,920 B cap",
        || format!("smem={GLM53_MAX_CTA_SMEM_BYTES}"),
    )?;
    for sym in [
        "k_glm53_rmsnorm_f32",
        "k_glm53_layernorm_f32",
        "k_glm53_swiglu_clamp_f32",
        "k_glm53_kda_step_f32",
        "k_glm53_mhc_sinkhorn_f32",
        "k_glm53_kpool_compress_f32",
        "k_glm53_indexer_score_f32",
        "k_glm53_mla_rope_interleaved_f32",
        "k_glm53_mla_absorbed_decode_f32",
        "k_glm53_iq3_s_dp4a_f32",
        "k_glm53_iq4_xs_dp4a_f32",
        "k_glm53_iq2_xxs_dp4a_f32",
        GLM53_K_VEC_ADD_F32,
        GLM53_K_VEC_SCALE_ADD_F32,
        GLM53_K_VCACHE_SWIGLU_SCATTER,
        GLM53_K_ROUTER_SIGMOID_BIAS_TOPK,
        GLM53_K_EXTRACT_Q_PE_F32,
        GLM53_K_MLA_KV_Q8_STORE,
        GLM53_K_MLA_KV_Q8_DEQUANT_BATCH,
        GLM53_K_MLA_Q8_ATTN_DECODE,
        GLM53_K_MLA_EXPANDED_ATTN_DECODE,
        GLM53_K_INTERLEAVE_KV_SPLIT_F32,
        GLM53_K_MLA_KV_Q8_F16KPE_STORE,
        GLM53_K_IDX_K_Q8_STORE,
        GLM53_K_INDEXER_SCORE_Q8,
        GLM53_K_MLA_Q8_F16KPE_ATTN_DECODE,
        GLM53_K_MLA_ABSORB_Q_F16,
        GLM53_K_MLA_PROJECT_V_F16,
        GLM53_K_MLA_PREP_KV_STORE_Q8_BATCH,
        GLM53_K_MLA_EXTRACT_ROPE_Q_PE_BATCH,
        GLM53_K_IDX_ROPE_STORE_Q8_BATCH,
        GLM53_K_MLA_ABSORB_Q_F16_BATCH,
        GLM53_K_MLA_PREFILL_BATCH_F32,
        GLM53_K_MLA_PROJECT_V_F16_BATCH,
    ] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            GLM53_CUDA_SRC.contains(sym),
            "GLM53_CUDA_SRC exports all required sm_75 kernels",
            || format!("missing kernel symbol {sym}"),
        )?;
        checks += 1;
    }
    for banned in [
        "m16n8k16",
        "m16n8k32",
        "cp.async",
        ".bf16",
        ".tf32",
        "nv_bfloat16",
        "cuda_bf16.h",
        "wgmma.",
    ] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            11,
            !GLM53_CUDA_SRC.contains(banned),
            "GLM53_CUDA_SRC contains zero banned sm_80+ tokens",
            || format!("found banned token {banned}"),
        )?;
        checks += 1;
    }
    let clean_ptx = ".version 6.5\n.target sm_75\n.address_size 64\n.visible .entry k_ok() { ret; }\n";
    let bad_ptx = ".version 7.0\n.target sm_75\n.visible .entry k_bad() { cp.async.ca.shared.global [%r0], [%rd0], 4; ret; }\n";
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        audit_ptx_sm75(clean_ptx).is_ok() && audit_ptx_sm75(bad_ptx).is_err(),
        "audit_ptx_sm75 accepts sm_75 PTX and rejects cp.async",
        || "audit_ptx_sm75 check failed".to_string(),
    )?;
    checks += 2;

    check_invariant(
        SUITE,
        scenario,
        seed,
        13,
        validate_sm75_static_smem(GLM53_EXL3_MAX_CTA_SMEM_BYTES).is_ok()
            && GLM53_EXL3_MAX_CTA_SMEM_BYTES <= 17_920,
        "GLM53_EXL3_MAX_CTA_SMEM_BYTES respects Turing sm_75 17,920 B cap",
        || format!("smem={GLM53_EXL3_MAX_CTA_SMEM_BYTES}"),
    )?;
    for sym in [
        GLM53_EXL3_K_MUL1_GEMV_M1,
        GLM53_EXL3_K_MUL1_GEMV_BATCH,
        GLM53_EXL3_K_RECONSTRUCT_F16,
        GLM53_EXL3_K_RECONSTRUCT_F16_NK,
        GLM53_EXL3_K_FWHT128_F32,
        GLM53_EXL3_K_FP8_E4M3_B128_GEMV,
        GLM53_EXL3_K_INT8_G64_GEMV,
        GLM53_EXL3_K_MXFP8_G32_GEMV,
        GLM53_EXL3_K_BF16_GEMV_M1,
        GLM53_EXL3_K_BF16_GEMV_BATCH,
        GLM53_EXL3_K_F32_GEMV_M1,
        GLM53_EXL3_K_F16_GEMV_M1,
        GLM53_EXL3_K_FP8_E4M3_B128_RECONSTRUCT_F16,
        GLM53_EXL3_K_INT8_G64_RECONSTRUCT_F16,
        GLM53_EXL3_K_MXFP8_G32_RECONSTRUCT_F16,
        GLM53_EXL3_K_BF16_TO_F16_RECONSTRUCT,
        GLM53_EXL3_K_F32_TO_F16_CONVERT,
    ] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            14,
            GLM53_EXL3_CUDA_SRC.contains(sym),
            "GLM53_EXL3_CUDA_SRC exports all 17 required sm_75 EXL3/MXFP8/reconstruct kernels",
            || format!("missing EXL3 kernel symbol {sym}"),
        )?;
        checks += 1;
    }
    for banned in [
        "m16n8k16",
        "m16n8k32",
        "cp.async",
        ".bf16",
        ".tf32",
        "nv_bfloat16",
        "cuda_bf16.h",
        "wgmma.",
    ] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            15,
            !GLM53_EXL3_CUDA_SRC.contains(banned),
            "GLM53_EXL3_CUDA_SRC contains zero banned sm_80+ tokens",
            || format!("found banned token {banned}"),
        )?;
        checks += 1;
    }

    let chunks = plan_prefill_chunks(20_000, 8_192, 2_048, 256 * 1024).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 16, "plan_prefill_chunks(20000)", e)
    })?;
    let chunk_sum: usize = chunks.iter().map(|c| c.token_len).sum();
    let chunks_contiguous = chunks.len() == 3
        && chunks[0].token_start == 0
        && chunks[0].token_len == 8_192
        && chunks[0].attn_sub_chunks == 4
        && chunks[1].token_start == 8_192
        && chunks[1].token_len == 8_192
        && chunks[1].attn_sub_chunks == 4
        && chunks[2].token_start == 16_384
        && chunks[2].token_len == 3_616
        && chunks[2].attn_sub_chunks == 2;
    let empty_chunks = plan_prefill_chunks(0, 8_192, 2_048, 1024)
        .map(|v| v.is_empty())
        .unwrap_or(false);
    check_invariant(
        SUITE,
        scenario,
        seed,
        16,
        chunk_sum == 20_000
            && chunks_contiguous
            && empty_chunks
            && plan_prefill_chunks(128, 0, 64, 1024).is_err()
            && plan_prefill_chunks(128, 64, 0, 1024).is_err()
            && plan_prefill_chunks(128, 64, 32, 0).is_err(),
        "plan_prefill_chunks partitions prompts contiguously and rejects zero bounds",
        || format!("chunks={chunks:?}"),
    )?;
    let arena_layout = build_glm53_gpu_scratch_layout(&full, 4, 512).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 17, "build_glm53_gpu_scratch_layout(744B)", e)
    })?;
    let recon_w_bytes = arena_layout
        .range("recon_w_f16")
        .map(|(_, b)| b)
        .unwrap_or(0);
    let arena_ok = arena_layout.verify().is_ok() && recon_w_bytes >= 192 * 1024 * 1024;
    let eff_cap_21504 = effective_vram_alloc_cap_bytes(GLM53_VRAM_HARD_CAP_MIB);
    let eff_cap_over = effective_vram_alloc_cap_bytes(24_000);
    let eff_cap_small = effective_vram_alloc_cap_bytes(512);
    let exp_eff_cap = (GLM53_VRAM_HARD_CAP_MIB - GLM53_DEFAULT_CUDA_OVERHEAD_MIB) * 1024 * 1024;
    let ndctl_ok_json = br#"[
        {"dev":"nmem0","state":"active","health":{"health_state":"ok","temperature_celsius":59.0}},
        {"dev":"nmem1","state":"active","health":{"health_state":"ok","temperature_celsius":65.0}},
        {"dev":"nmem2","state":"disabled","health":{"health_state":"fatal","temperature_celsius":99.0}},
        {"dev":"nmem3","state":"active","health":{"health_state":"ok","temperature_celsius":58.4}},
        {"dev":"nmem4","state":"active","health":{"health_state":"ok","temperature_celsius":61.0}},
        {"dev":"nmem5","state":"active","health":{"health_state":"ok","temperature_celsius":60.0}}
    ]"#;
    let ndctl_bad_json = br#"[
        {"dev":"nmem0","state":"active","health":{"health_state":"non-critical","temperature_celsius":73.2}},
        {"dev":"nmem2","state":"disabled","health":{"health_state":"fatal","temperature_celsius":95.0}}
    ]"#;
    let ndctl_disabled_only = br#"[{"dev":"nmem2","state":"disabled","health":{"health_state":"fatal","temperature_celsius":95.0}}]"#;
    let snap_ok = parse_ndctl_list_dh_json(ndctl_ok_json);
    let snap_bad = parse_ndctl_list_dh_json(ndctl_bad_json);
    let snap_none = parse_ndctl_list_dh_json(ndctl_disabled_only);
    let snap_invalid = parse_ndctl_list_dh_json(b"not-json");
    let ndctl_ok = snap_ok.is_some_and(|s| {
        s.max_temp_c == 65 && s.dimm_count == 5 && s.media_all_ok && s.live_sensor
    }) && snap_bad.is_some_and(|s| {
        s.max_temp_c == 73 && s.dimm_count == 1 && !s.media_all_ok && s.live_sensor
    }) && snap_none.is_none()
        && snap_invalid.is_none();
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        arena_ok
            && ZONE_A_DEFAULT_MAX_MIB == 114_688
            && ZONE_A_DEFAULT_MAX_BYTES == 114_688usize * 1024 * 1024
            && eff_cap_21504 == exp_eff_cap
            && eff_cap_over == exp_eff_cap
            && eff_cap_small == 0
            && build_glm53_gpu_scratch_layout(&full, 0, 512).is_err()
            && build_glm53_gpu_scratch_layout(&full, 4, 0).is_err()
            && parse_optane_temp_millic("62000") == Some(62)
            && parse_optane_temp_millic(" 62 \n") == Some(62)
            && parse_optane_temp_millic("") == None
            && parse_optane_temp_millic("999000") == None
            && ndctl_ok,
        "744B scratch layout sizes recon_w_f16 >= 192 MiB for o_proj, caps Zone-A at 112 GiB, reserves 1024 MiB CUDA overhead, and parses ndctl list -DH JSON skipping disabled DIMMs",
        || format!("arena_ok={arena_ok} recon_w_bytes={recon_w_bytes} eff_cap={eff_cap_21504} ndctl_ok={ndctl_ok} snap_ok={snap_ok:?} snap_bad={snap_bad:?}"),
    )?;

    let mut dscratch = DecodeScratch::new(&full)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 18, "DecodeScratch::new(744B)", e))?;
    let bytes_before = dscratch.allocated_bytes();
    dscratch.selected_pos.push(7);
    dscratch.routed_ids.push(42);
    dscratch.routed_weights.push(0.5);
    dscratch.clear_step();
    check_invariant(
        SUITE,
        scenario,
        seed,
        18,
        bytes_before > 0
            && dscratch.allocated_bytes() == bytes_before
            && dscratch.hidden.len() == full.n_embd
            && dscratch.logits.len() == full.vocab_size
            && dscratch.selected_pos.is_empty()
            && dscratch.routed_ids.is_empty()
            && dscratch.routed_weights.is_empty()
            && dscratch.expert_slots.len() >= full.n_expert_used
            && classify_mount_path_str("/optane-pool/models/glm53") == Exlr8PlacementTier::OptanePool
            && classify_mount_path_str("/optane/models/glm53") == Exlr8PlacementTier::OptanePmem0,
        "DecodeScratch pre-allocates 744B hot buffers with zero growth on clear_step and mount classifier splits OptanePool/OptanePmem0",
        || format!("bytes={bytes_before} slots={}", dscratch.expert_slots.len()),
    )?;
    let grouped = group_routed_tokens_by_expert(&[
        vec![(9, 0.6), (2, 0.4)],
        vec![(2, 0.7), (5, 0.3)],
        vec![(9, 0.5), (5, 0.5)],
    ]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        19,
        grouped.len() == 3
            && grouped[0].expert_id == 2
            && grouped[0].token_indices == [0, 1]
            && grouped[1].expert_id == 5
            && grouped[1].token_indices == [1, 2]
            && grouped[2].expert_id == 9
            && grouped[2].token_indices == [0, 2],
        "group_routed_tokens_by_expert produces deterministic ascending expert batches",
        || format!("grouped={grouped:?}"),
    )?;
    checks += 5;

    Ok(checks)
}

fn run_vcache_and_dax_throttle_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "glm53_vcache_dax_throttle_dst";
    let mut rng = SimRng::new(seed ^ 0x6153_DA7A_0001);
    let faults = FaultConfig::for_seed(seed);
    let mut trace_hash = seed ^ 0x6153_1001;
    let n_layers = 4usize;
    let n_expert = 16usize;
    let stride = 4096usize;
    let vram_bytes = n_layers * 4 * stride;
    let mode = if rng.chance(1, 2) {
        VcacheMode::Global
    } else {
        VcacheMode::Uniform
    };
    let bw_cap = match rng.next_usize(3) {
        0 => GLM53_FLASH_IQ3S_OPTANE_MAX_MB_S,
        1 => GLM53_FLASH_IQ4XS_OPTANE_MAX_MB_S,
        _ => GLM53_744B_IQ2XXS_OPTANE_MAX_MB_S,
    };

    let dax_cfg = DaxThrottleConfig {
        max_read_mb_per_s: bw_cap,
        throttle_temp_c: DEFAULT_DAX_THROTTLE_TEMP_C,
        resume_temp_c: DEFAULT_DAX_THROTTLE_TEMP_C - 4,
        ..DaxThrottleConfig::default()
    };
    let mut vcache = Glm53Vcache::new(
        &vec![stride; n_layers],
        n_expert,
        vram_bytes,
        6,
        None,
        VcachePolicyConfig {
            mode,
            min_floor_slots: 2,
            ..VcachePolicyConfig::default()
        },
        dax_cfg,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "Glm53Vcache::new", e))?;

    let zipf = ZipfSampler::new(n_expert, 1.15);
    let mut checks = 0u64;

    for tick in 0..ticks {
        let il = rng.next_usize(n_layers);
        let mut eids = Vec::with_capacity(4);
        for _ in 0..4 {
            eids.push(zipf.sample(&mut rng));
        }
        let mut cold_misses = 0u64;
        for &e in &eids {
            if vcache.lookup_tier(il, e) == ExpertTier::OptaneDax {
                cold_misses += 1;
            }
        }
        let temp_c = match tick % 16 {
            12 | 13 => DEFAULT_DAX_THROTTLE_TEMP_C + 1,
            14 => 77,
            _ => rng.range_i32(55, 70),
        };
        let media_ok = tick % 23 != 22 && !rng.chance((faults.corrupt_byte_pct as u64).clamp(1, 15), 100);
        let optane_bytes = cold_misses * 9_800_000 + rng.next_usize(80_000_000) as u64;
        let (cmds, dec) = vcache.record_step(il, &eids, optane_bytes, 25, temp_c, media_ok, 4, 0.96, 1.15);
        fold_trace(&mut trace_hash, (tick << 8) | ((dec.mode as u64) << 4) | (cmds.len() as u64));

        if !media_ok || temp_c >= 77 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                dec.mode == DaxThrottleMode::ThermalHalt && !dec.allow_bg_repack,
                "Optane media fault or temp >= 77 C triggers ThermalHalt and blocks bg repack",
                || format!("temp={temp_c} media_ok={media_ok} dec={dec:?}"),
            )?;
        } else if temp_c >= DEFAULT_DAX_THROTTLE_TEMP_C {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                dec.mode >= DaxThrottleMode::ThermalThrottled && !dec.allow_bg_repack,
                "Optane temp >= 72 C triggers ThermalThrottled and blocks bg repack",
                || format!("temp={temp_c} dec={dec:?}"),
            )?;
        }

        for cmd in cmds {
            vcache.complete_promotion(cmd);
        }
        vcache
            .verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "Glm53Vcache::verify_invariants", e))?;
        checks += 2;
    }

    Ok((checks, trace_hash))
}

fn rand_r4_mat(rng: &mut SimRng, r: usize, c: usize) -> R4Matrix {
    let vals: Vec<f32> = (0..r * c).map(|_| rng.signed_f32(0.18)).collect();
    R4Matrix::from_f32_slice(&vals, r, c).unwrap()
}

fn make_tiny_kda_weights(seed: u64, n_embd: usize, n_heads: usize, head_dim: usize) -> KdaLayerWeights {
    let mut rng = SimRng::new(seed ^ 0x6153_0DA0_0002);
    let d_inner = n_heads * head_dim;
    KdaLayerWeights {
        n_embd,
        n_heads,
        head_dim,
        d_conv: 4,
        w_q: rand_r4_mat(&mut rng, d_inner, n_embd),
        w_k: rand_r4_mat(&mut rng, d_inner, n_embd),
        w_v: rand_r4_mat(&mut rng, d_inner, n_embd),
        w_o: rand_r4_mat(&mut rng, n_embd, d_inner),
        conv_q: (0..d_inner * 4).map(|_| rng.signed_f32(0.25)).collect(),
        conv_k: (0..d_inner * 4).map(|_| rng.signed_f32(0.25)).collect(),
        conv_v: (0..d_inner * 4).map(|_| rng.signed_f32(0.25)).collect(),
        w_f_a: rand_r4_mat(&mut rng, head_dim, n_embd),
        w_f_b: rand_r4_mat(&mut rng, d_inner, head_dim),
        dt_bias: (0..d_inner).map(|_| rng.signed_f32(0.3)).collect(),
        ssm_a: (0..n_heads).map(|_| -0.5 - rng.next_f32()).collect(),
        w_beta: rand_r4_mat(&mut rng, n_heads, n_embd),
        w_g_a: rand_r4_mat(&mut rng, head_dim, n_embd),
        w_g_b: rand_r4_mat(&mut rng, d_inner, head_dim),
        o_norm: (0..head_dim).map(|_| 0.8 + 0.4 * rng.next_f32()).collect(),
    }
}

fn run_kda_mtp_rollback_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "glm53_kda_mtp_rollback_dst";
    let mut rng = SimRng::new(seed ^ 0x6153_1790_0003);
    let faults = FaultConfig::for_seed(seed);
    let mut trace_hash = seed ^ 0x6153_2002;
    let mut kv_pool = PagedKvPool::new(vec![false, false], 32, KvDtype::Q8, 64, 2);
    let (mut seq, _) = kv_pool
        .allocate_seq(&[])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "allocate_seq", e))?;

    let kw = make_tiny_kda_weights(seed, 8, 2, 4);
    let mut kda_state = KdaModelState::new(1, 2, 4, 4)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "KdaModelState::new", e))?;
    let mut mtp = Glm53MtpSession::new(4, true, SuffixDraftConfig::default())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "Glm53MtpSession::new", e))?;
    mtp.begin_sequence();

    let mut context_toks: Vec<i32> = Vec::new();
    let mut out_buf = vec![0.0f32; 8];
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        mtp.commit_or_rollback(&mut kv_pool, &mut seq, Some(&mut kda_state), None, 0)
            .is_err()
            && mtp.propose(&mut kv_pool, &mut seq, Some(&kda_state), 0).is_err()
            && mtp.propose(&mut kv_pool, &mut seq, Some(&kda_state), 5).is_err()
            && mtp.state() == Glm53MtpState::Idle
            && seq.seq_len == 0,
        "Glm53MtpSession rejects Idle commit and invalid draft_len bounds without mutating state",
        || format!("state={:?} seq_len={}", mtp.state(), seq.seq_len),
    )?;
    checks += 1;

    for tick in 0..ticks {
        if seq.seq_len > 256 {
            kv_pool.rollback_seq(&mut seq, 0);
            kda_state.reset();
            mtp.reset();
            mtp.begin_sequence();
            context_toks.clear();
        }
        let tok = (tick % 7) as i32 + 1;
        mtp.push_context_token(tok);
        context_toks.push(tok);

        let x: Vec<f32> = (0..8).map(|_| rng.signed_f32(0.5)).collect();
        kda_step_layer(
            &kw,
            &mut kda_state.layers[0],
            &x,
            1e-5,
            GLM53_FLASH_KDA_GATE_LOWER_BOUND,
            &mut out_buf,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "kda_step_layer", e))?;

        let _ = mtp.draft_suffix_fallback(&context_toks, tok, 0.0, 1);

        let draft_len = rng.range_usize(1, 3);
        let pre_len = seq.seq_len;
        let pre_kda = kda_state.clone();
        let kda_snap = mtp
            .propose(&mut kv_pool, &mut seq, Some(&kda_state), draft_len)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "mtp.propose", e))?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            mtp.state()
                == Glm53MtpState::Pending {
                    start_pos: pre_len,
                    draft_len,
                }
                && mtp.propose(&mut kv_pool, &mut seq, Some(&kda_state), 1).is_err()
                && mtp
                    .commit_or_rollback(
                        &mut kv_pool,
                        &mut seq,
                        Some(&mut kda_state),
                        kda_snap.as_ref(),
                        draft_len + 1,
                    )
                    .is_err(),
            "MTP enters Pending state and rejects overlapping propose or accepted > draft_len",
            || format!("state={:?}", mtp.state()),
        )?;

        for _ in 0..draft_len {
            let xd: Vec<f32> = (0..8).map(|_| rng.signed_f32(0.5)).collect();
            kda_step_layer(
                &kw,
                &mut kda_state.layers[0],
                &xd,
                1e-5,
                GLM53_FLASH_KDA_GATE_LOWER_BOUND,
                &mut out_buf,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "kda draft step", e))?;
        }

        let accepted = if rng.chance(faults.reject_draft_pct as u64, 100) {
            0
        } else {
            rng.range_usize(0, draft_len)
        };
        let new_len = mtp
            .commit_or_rollback(
                &mut kv_pool,
                &mut seq,
                Some(&mut kda_state),
                kda_snap.as_ref(),
                accepted,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "mtp.commit_or_rollback", e))?;
        fold_trace(&mut trace_hash, ((new_len as u64) << 8) | (accepted as u64));

        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            new_len == pre_len + accepted
                && seq.seq_len == new_len
                && mtp.state() == Glm53MtpState::Idle
                && (accepted != 0 || kda_state == pre_kda),
            "MTP commit_or_rollback restores exact KV len and lossless KDA conv+S state on 0-accept reject",
            || format!("accepted={accepted} pre_len={pre_len} new_len={new_len}"),
        )?;

        kv_pool
            .check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "PagedKvPool::check_invariants", e))?;
        mtp.verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "MtpSession::verify_invariants", e))?;
        checks += 3;
    }

    kv_pool.free_seq(seq);
    kv_pool
        .check_invariants()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks, "PagedKvPool final invariants", e))?;
    Ok((checks + 1, trace_hash))
}

fn run_kpool_and_indexer_handoff_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "glm53_kpool_indexer_handoff_dst";
    let mut rng = SimRng::new(seed ^ 0x6153_4900_0004);
    let mut trace_hash = seed ^ 0x6153_3003;
    let hd = 8usize;
    let kpool = 4usize;
    let ape: Vec<f32> = (0..kpool * hd).map(|_| rng.signed_f32(0.4)).collect();
    let mut kc = KpoolIndexerCache::new(hd, kpool)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "KpoolIndexerCache::new", e))?;
    let mut history: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    let mut checks = 0u64;

    for tick in 0..ticks {
        if rng.chance(1, 5) && !history.is_empty() {
            let cut = rng.range_usize(0, history.len());
            kc.rollback(cut);
            history.truncate(cut);
        } else {
            let k: Vec<f32> = (0..hd).map(|_| rng.signed_f32(1.0)).collect();
            let g: Vec<f32> = (0..hd).map(|_| rng.signed_f32(0.8)).collect();
            kc.push_token(&k, &g, &ape)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "kpool push", e))?;
            history.push((k, g));
        }

        kc.verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "kpool verify_invariants", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            kc.seq_len == history.len()
                && kc.num_pools() == history.len() / kpool
                && kc.tail_len() == history.len() % kpool,
            "KpoolIndexerCache pool and tail counts match seq_len / kpool and seq_len % kpool",
            || format!("len={} pools={} tail={}", kc.seq_len, kc.num_pools(), kc.tail_len()),
        )?;

        if tick % 8 == 0 && !history.is_empty() {
            let mut fresh = KpoolIndexerCache::new(hd, kpool).unwrap();
            for (k, g) in &history {
                fresh.push_token(k, g, &ape).unwrap();
            }
            let q: Vec<f32> = (0..4 * hd).map(|_| rng.signed_f32(1.0)).collect();
            let wp: Vec<f32> = (0..4).map(|_| 0.5 + rng.next_f32()).collect();
            let sel_a = kc.select_positions(&q, &wp, 4, 8, true).unwrap();
            let sel_b = fresh.select_positions(&q, &wp, 4, 8, true).unwrap();
            let tail_start = kc.num_pools() * kpool;
            let tail_present = (tail_start..kc.seq_len).all(|pos| sel_a.binary_search(&pos).is_ok());
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                kc == fresh && sel_a == sel_b && tail_present,
                "kpool=4 cache and tail-preserving selection are invariant under arbitrary rollbacks",
                || format!("sel_a={sel_a:?} sel_b={sel_b:?} tail_present={tail_present}"),
            )?;
            for &pos in &sel_a {
                fold_trace(&mut trace_hash, pos as u64);
            }
            checks += 1;
        }
        checks += 1;
    }

    let cfg744 = Glm53Config::official_744b();
    let mut handoff = IndexerHandoff::new();
    check_invariant(
        SUITE,
        scenario,
        seed,
        ticks,
        handoff.reuse_shared(3).is_err(),
        "IndexerHandoff rejects shared reuse before any full indexer runs",
        || "expected Err on Empty handoff".to_string(),
    )?;
    let mut expected_src: Option<usize> = None;
    let mut expected_sel: Vec<usize> = Vec::new();
    for il in 0..cfg744.n_layer {
        if cfg744.is_indexer_full(il) {
            let sel = vec![0usize, il % 5 + 1, il % 9 + 6];
            handoff.record_full(il, sel.clone());
            expected_src = Some(il);
            expected_sel = sel;
        } else {
            let reused = handoff
                .reuse_shared(il)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks + il as u64, "reuse_shared", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                ticks + il as u64,
                handoff.source_layer() == expected_src && reused == expected_sel.as_slice(),
                "57 shared layers inherit the immediately preceding full indexer's exact selection",
                || format!("il={il} src={:?} exp={expected_src:?}", handoff.source_layer()),
            )?;
        }
        checks += 1;
    }
    let mtp_full = handoff.reuse_mtp_or_dense(78, 32);
    let mtp_clip = handoff.reuse_mtp_or_dense(78, 5);
    let mtp_zero = handoff.reuse_mtp_or_dense(78, 0);
    let exp_mtp_full: Vec<usize> = expected_sel.iter().copied().filter(|&p| p < 32).collect();
    let exp_mtp_clip: Vec<usize> = {
        let f: Vec<usize> = expected_sel.iter().copied().filter(|&p| p < 5).collect();
        if f.is_empty() { (0..5).collect() } else { f }
    };
    let mut hi_only = IndexerHandoff::new();
    hi_only.record_full(74, vec![12, 18]);
    let mtp_fallback_dense = hi_only.reuse_mtp_or_dense(78, 5);
    handoff.reset();
    let mtp_empty_dense = handoff.reuse_mtp_or_dense(78, 4);
    check_invariant(
        SUITE,
        scenario,
        seed,
        ticks + cfg744.n_layer as u64,
        handoff.source_layer().is_none()
            && handoff.reuse_shared(3).is_err()
            && mtp_full == exp_mtp_full
            && mtp_clip == exp_mtp_clip
            && mtp_zero.is_empty()
            && mtp_fallback_dense == vec![0, 1, 2, 3, 4]
            && mtp_empty_dense == vec![0, 1, 2, 3],
        "IndexerHandoff::reset clears state and reuse_mtp_or_dense filters or falls back to dense cleanly",
        || {
            format!(
                "src={:?} mtp_full={mtp_full:?} mtp_clip={mtp_clip:?} fb={mtp_fallback_dense:?} emp={mtp_empty_dense:?}",
                handoff.source_layer()
            )
        },
    )?;
    fold_trace(&mut trace_hash, checks);

    Ok((checks + 1, trace_hash))
}

fn run_hxh_manifest_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "glm53_hxh_manifest_dst";
    let mut rng = SimRng::new(seed ^ 0x6153_4858_0006);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let n_moe_layers = rng.range_usize(2, 6);
    let n_experts = rng.range_usize(12, 24);
    let total = n_moe_layers * n_experts;
    let vram_slots = rng.range_usize(1, (total / 6).max(2));
    let zone_a_slots = rng.range_usize(2, (total / 3).max(3));
    let k4_pct = rng.range_usize(10, 35) as u8;
    let k2_pct = rng.range_usize(10, 35) as u8;
    let mtp_layer = if rng.chance(2, 3) {
        Some(3 + n_moe_layers)
    } else {
        None
    };

    let hxh_cfg = TiberiusHxhConfig {
        first_moe_layer: 3,
        n_moe_layers,
        n_experts,
        vram_hot_slots: vram_slots,
        zone_a_hot_slots: zone_a_slots,
        cold_hessian_k4_pct: k4_pct,
        cold_hessian_k2_pct: k2_pct,
        include_mtp_layer: mtp_layer,
    };

    let mut counts = vec![0u64; total];
    let mut hessian = vec![0.0f64; total];
    for i in 0..total {
        counts[i] = (rng.next_u32() % 17) as u64;
        hessian[i] = ((rng.next_u32() % 41) as f64) * 0.25;
    }

    let mf = build_tiberius_hxh_manifest(&hxh_cfg, &counts, &hessian)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "build_tiberius_hxh_manifest", e))?;

    let mut prof_bytes = Vec::with_capacity(20 + total * 8);
    prof_bytes.extend_from_slice(&TIEXPROF_MAGIC);
    prof_bytes.extend_from_slice(&TIEXPROF_VERSION.to_le_bytes());
    prof_bytes.extend_from_slice(&(n_moe_layers as u32).to_le_bytes());
    prof_bytes.extend_from_slice(&(n_experts as u32).to_le_bytes());
    for &c in &counts {
        prof_bytes.extend_from_slice(&c.to_le_bytes());
    }
    let mf_prof = build_tiberius_hxh_manifest_from_profile_bytes(&hxh_cfg, &prof_bytes, &hessian)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "build from TIEXPROF bytes", e))?;

    let json_bytes = mf.to_json_bytes();
    let mf_rt = Exlr8Manifest::parse_json(&json_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "Exlr8Manifest round-trip", e))?;

    let tc = mf.tier_counts();
    let n_vram = vram_slots.min(total);
    let n_zone_a_main = zone_a_slots.min(total - n_vram);
    let n_cold = total - n_vram - n_zone_a_main;
    let n_cold_k4 = (n_cold * (k4_pct as usize)) / 100;
    let n_cold_k2 = ((n_cold * (k2_pct as usize)) / 100).min(n_cold.saturating_sub(n_cold_k4));
    let n_cold_pool = n_cold - n_cold_k2;
    let n_mtp_exp = if mtp_layer.is_some() { n_experts } else { 0 };

    let mut hot_all_k4 = true;
    let mut pmem0_all_k2 = true;
    let mut min_vram_key: Option<(u64, f64)> = None;
    let mut max_zone_a_key: Option<(u64, f64)> = None;
    let mut min_zone_a_key: Option<(u64, f64)> = None;
    let mut max_cold_key: Option<(u64, f64)> = None;
    for ml in 0..n_moe_layers {
        let layer = hxh_cfg.first_moe_layer + ml;
        for eid in 0..n_experts {
            let idx = ml * n_experts + eid;
            let w = mf.expert_width(layer, eid);
            let key = (counts[idx], hessian[idx]);
            match w.tier {
                Exlr8PlacementTier::Vram => {
                    hot_all_k4 &= w.gate_bits == 4 && w.up_bits == 4 && w.down_bits == 4;
                    if min_vram_key.is_none_or(|cur| key.0 < cur.0 || (key.0 == cur.0 && key.1 < cur.1)) {
                        min_vram_key = Some(key);
                    }
                }
                Exlr8PlacementTier::ZoneA => {
                    hot_all_k4 &= w.gate_bits == 4 && w.up_bits == 4 && w.down_bits == 4;
                    if max_zone_a_key.is_none_or(|cur| key.0 > cur.0 || (key.0 == cur.0 && key.1 > cur.1)) {
                        max_zone_a_key = Some(key);
                    }
                    if min_zone_a_key.is_none_or(|cur| key.0 < cur.0 || (key.0 == cur.0 && key.1 < cur.1)) {
                        min_zone_a_key = Some(key);
                    }
                }
                Exlr8PlacementTier::OptanePool => {
                    if max_cold_key.is_none_or(|cur| key.0 > cur.0 || (key.0 == cur.0 && key.1 > cur.1)) {
                        max_cold_key = Some(key);
                    }
                }
                Exlr8PlacementTier::OptanePmem0 => {
                    pmem0_all_k2 &= w.gate_bits == 2 && w.up_bits == 2 && w.down_bits == 2;
                    if max_cold_key.is_none_or(|cur| key.0 > cur.0 || (key.0 == cur.0 && key.1 > cur.1)) {
                        max_cold_key = Some(key);
                    }
                }
            }
            fold_trace(&mut trace, ((layer as u64) << 16) | ((eid as u64) << 8) | (w.gate_bits as u64));
        }
    }
    if let Some(mtp_l) = mtp_layer {
        for eid in 0..n_experts {
            let w = mf.expert_width(mtp_l, eid);
            hot_all_k4 &= w.tier == Exlr8PlacementTier::ZoneA
                && w.gate_bits == 4
                && w.up_bits == 4
                && w.down_bits == 4;
        }
    }

    let order_vram_za = match (min_vram_key, max_zone_a_key) {
        (Some(a), Some(b)) => a.0 > b.0 || (a.0 == b.0 && a.1 >= b.1),
        _ => true,
    };
    let order_za_cold = match (min_zone_a_key, max_cold_key) {
        (Some(a), Some(b)) => a.0 > b.0 || (a.0 == b.0 && a.1 >= b.1),
        _ => true,
    };
    let wc = mf.width_counts();
    let exp_k2_mats = n_cold_k2 * 3;
    let exp_k3_mats = (n_cold - n_cold_k4 - n_cold_k2) * 3;
    let exp_k4_mats = (n_vram + n_zone_a_main + n_cold_k4 + n_mtp_exp) * 3;

    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        mf == mf_prof
            && mf == mf_rt
            && tc == [n_vram, n_zone_a_main + n_mtp_exp, n_cold_pool, n_cold_k2]
            && wc == [exp_k2_mats, exp_k3_mats, exp_k4_mats]
            && hot_all_k4
            && pmem0_all_k2
            && order_vram_za
            && order_za_cold
            && mf.mean_expert_bpw() >= 2.0
            && mf.mean_expert_bpw() <= 4.0,
        "build_tiberius_hxh_manifest upholds tier conservation, width counts, heat monotonicity, and JSON/TIEXPROF parity",
        || {
            format!(
                "tc={tc:?} wc={wc:?} hot_k4={hot_all_k4} pmem0_k2={pmem0_all_k2} ord=({order_vram_za},{order_za_cold})"
            )
        },
    )?;
    checks += 1;

    let mut bad_hess = hessian.clone();
    bad_hess[0] = f64::NAN;
    let mut bad_pct = hxh_cfg;
    bad_pct.cold_hessian_k4_pct = 60;
    bad_pct.cold_hessian_k2_pct = 50;
    let mut bad_mtp = hxh_cfg;
    bad_mtp.include_mtp_layer = Some(hxh_cfg.first_moe_layer);
    let official_cfg = TiberiusHxhConfig::official_744b();
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        build_tiberius_hxh_manifest(&hxh_cfg, &counts, &bad_hess).is_err()
            && build_tiberius_hxh_manifest(&bad_pct, &counts, &hessian).is_err()
            && build_tiberius_hxh_manifest(&bad_mtp, &counts, &hessian).is_err()
            && build_tiberius_hxh_manifest(&hxh_cfg, &counts[..total - 1], &hessian).is_err()
            && official_cfg.validate() == Ok(75 * 256),
        "build_tiberius_hxh_manifest rejects non-finite Hessian, >100% pct, overlapping MTP, and bad lengths",
        || "invalid HxH manifest input accepted".to_string(),
    )?;
    checks += 1;

    Ok((checks, trace))
}

fn run_budget_fuzz_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "glm53_budget_fuzz_dst";
    let mut rng = SimRng::new(seed ^ 0x6153_B06E_0005);
    let flash = Glm53Config::official_flash();
    let full = Glm53Config::official_744b();
    let mut checks = 0u64;

    for step in 0..14u64 {
        let track = match step % 7 {
            0 => Glm53Track::FlashIq3S,
            1 => Glm53Track::FlashIq4Xs,
            2 => Glm53Track::Full744bIq2Xxs,
            3 => Glm53Track::Full744bExlr8Up1,
            4 => Glm53Track::Full744bExlr8Bit332,
            5 => Glm53Track::Full744bExlr8Hxh,
            _ => Glm53Track::Full744bExl3MixedK,
        };
        let (cfg, routed_gib, mean_exp, dense_lo, dense_hi) = match track {
            Glm53Track::FlashIq3S => (&flash, 114usize, 9_800_000usize, 10_200usize, 12_000usize),
            Glm53Track::FlashIq4Xs => (&flash, 145usize, 12_500_000usize, 10_500usize, 12_400usize),
            Glm53Track::Full744bIq2Xxs => (&full, 215usize, 11_500_000usize, 11_000usize, 13_000usize),
            Glm53Track::Full744bExlr8Up1 => (&full, 318usize, 16_500_000usize, 11_500usize, 13_500usize),
            Glm53Track::Full744bExlr8Bit332 => (&full, 290usize, 15_100_000usize, 11_500usize, 13_500usize),
            Glm53Track::Full744bExlr8Hxh => (&full, 315usize, 16_400_000usize, 11_500usize, 13_500usize),
            Glm53Track::Full744bExl3MixedK => (&full, 295usize, 15_400_000usize, 11_500usize, 13_500usize),
        };
        let inp = Glm53BudgetInput {
            track,
            dense_vram_bytes: rng.range_usize(dense_lo, dense_hi) * 1024 * 1024,
            mtp_vram_bytes: rng.range_usize(1_000, 1_800) * 1024 * 1024,
            total_routed_bytes: routed_gib * 1024 * 1024 * 1024,
            mean_expert_bytes: mean_exp,
            max_context: 1usize << rng.range_usize(12, 15),
            max_slots: 1,
            kv_quant: if rng.chance(1, 2) {
                Glm53KvQuant::Q8_0
            } else {
                Glm53KvQuant::F16
            },
            vram_cap_bytes: GLM53_VRAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_cap_bytes: GLM53_ZONE_A_CAP_MIB * 1024 * 1024,
            sys_ram_cap_bytes: GLM53_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
            scratch_vram_bytes: 512 * 1024 * 1024,
            cuda_overhead_bytes: GLM53_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
            target_decode_tok_s: 2.0 + 12.0 * rng.next_f64(),
            hot_hit_rate: 0.70 + 0.28 * rng.next_f64(),
            optane_max_read_mb_s: track.max_optane_read_mb_s(),
        };
        if let Ok(plan) = plan_glm53_3tier_budget(cfg, &inp) {
            check_invariant(
                SUITE,
                scenario,
                seed,
                step,
                plan.total_vram_bytes <= inp.vram_cap_bytes
                    && plan.zone_b_spill_bytes == 0
                    && plan.total_sys_ram_bytes <= inp.sys_ram_cap_bytes
                    && plan.projected_optane_mb_s <= inp.optane_max_read_mb_s as f64
                    && plan.vcache_vram_bytes % GLM53_CUDA_SLAB_BYTES == 0
                    && plan.vcache_slots + plan.zone_a_expert_slots + plan.optane_cold_experts
                        == cfg.n_moe_layers() * cfg.n_expert,
                "every accepted fuzzed GLM-5.3 3-tier plan upholds all hard caps and conservation",
                || format!("track={track:?} plan={plan:?}"),
            )?;
            checks += 1;
        }
    }

    Ok(checks)
}

fn run_imc_promoe_and_spec_governor_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "glm53_imc_promoe_spec_dst";
    let mut rng = SimRng::new(seed ^ 0x6153_1C00_0007);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let mut dax = DaxThermalThrottle::new(DaxThrottleConfig::default())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "DaxThermalThrottle::new", e))?;
    let mut sched = ImcScheduler::new(ImcScheduleConfig::tiberius_calibrated())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "ImcScheduler::new", e))?;
    let mut promoe = ProMoEPrefetcher::new(6)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "ProMoEPrefetcher::new", e))?;

    let mut inflight: Vec<(usize, u64, usize, usize)> = Vec::new();
    for t in 0..ticks {
        let phase = (t as usize) % 24;
        let temp_c = if phase < 10 {
            56 + phase as i32
        } else if phase < 15 {
            72 + (phase - 10) as i32
        } else if phase == 15 {
            78
        } else {
            66 - ((phase - 16) as i32).min(8)
        };
        let media_ok = phase != 16;
        let bytes = (rng.range_usize(100, 450) as u64) * 1024 * 1024;
        let dec = dax.observe_epoch(bytes, 25, temp_c, media_ok);

        let pending_ddr = if rng.chance(3, 5) {
            rng.range_usize(1, 12) as u16
        } else {
            0u16
        };
        let pending_pool = rng.range_usize(0, 10) as u16;
        let pending_pmem0 = rng.range_usize(0, 4) as u16;
        let plan = sched.plan(pending_ddr, pending_pool, pending_pmem0, dec);
        sched
            .verify_plan_invariants(plan, pending_ddr, dec)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, t, "IMC plan invariants", e))?;
        let cap_ok = IMC_BURST_POOL_THREADS == 10
            && IMC_BURST_PMEM0_THREADS == 2
            && if pending_ddr > 0 {
                plan.pool_workers <= IMC_CONCURRENT_POOL_THREADS
                    && plan.pmem0_workers <= IMC_CONCURRENT_PMEM0_THREADS
                    && (plan.ddr_workers <= IMC_CONCURRENT_DDR_THREADS || plan.total_optane() < 4)
            } else {
                plan.pool_workers <= IMC_BURST_POOL_THREADS
                    && plan.pmem0_workers <= IMC_BURST_PMEM0_THREADS
            };
        check_invariant(
            SUITE,
            scenario,
            seed,
            t,
            cap_ok,
            "ImcScheduler enforces live-calibrated (8,3,1) concurrent and (10,2) burst caps",
            || format!("pd={pending_ddr} pp={pending_pool} pq={pending_pmem0} plan={plan:?}"),
        )?;

        let layer = 3 + ((t as usize) % 75);
        if layer == 3 {
            promoe.reset();
            inflight.clear();
        }
        let _ = promoe.begin_layer(layer, dec);
        if rng.chance(1, 4) {
            let _ = promoe.preempt_future(layer);
        }
        if !inflight.is_empty() && rng.chance(2, 3) {
            let idx = rng.next_usize(inflight.len());
            let (slot_idx, ticket, cl, ce) = inflight.swap_remove(idx);
            let use_ticket = if rng.chance(1, 5) {
                ticket.wrapping_add(1337)
            } else {
                ticket
            };
            let _ = promoe.complete_prefetch(slot_idx, use_ticket);
            if rng.chance(1, 2) {
                let _ = promoe.consume_ready(cl, ce);
            }
        }
        let next_layer = layer + 1;
        let mut preds = Vec::with_capacity(4);
        for _ in 0..4 {
            let eid = rng.next_usize(32);
            let tier = match rng.next_usize(4) {
                0 => Exlr8PlacementTier::Vram,
                1 => Exlr8PlacementTier::ZoneA,
                2 => Exlr8PlacementTier::OptanePool,
                _ => Exlr8PlacementTier::OptanePmem0,
            };
            preds.push((eid, tier));
        }
        let cmds = promoe.issue_lookahead(next_layer, &preds, dec, 3);
        for cmd in cmds {
            inflight.push((cmd.slot_idx, cmd.ticket, cmd.layer, cmd.expert_id));
        }
        promoe
            .verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, t, "ProMoE invariants", e))?;

        fold_trace(
            &mut trace,
            ((plan.ddr_workers as u64) << 16)
                | ((plan.pool_workers as u64) << 8)
                | (plan.pmem0_workers as u64)
                | ((promoe.hits() & 0xFF) << 24),
        );
        checks += 1;
    }

    let cfg744 = Glm53Config::official_744b();
    let n_full = cfg744.n_full_indexer_layers();
    let idx_hd = 4usize;
    let mut full_caches: Vec<FullIndexerCache> = (0..n_full)
        .map(|_| FullIndexerCache::new(idx_hd))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks, "FullIndexerCache::new", e))?;
    let mut kv = PagedKvPool::new(vec![false; 4], 64, KvDtype::Fp16, 32, 4);
    let (mut seq, _) = kv
        .allocate_seq(&[])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks, "allocate_seq", e))?;
    let mut gov = Glm53SpecGovernor::new(Glm53SpecConfig::default(), SuffixDraftConfig::default())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks, "Glm53SpecGovernor::new", e))?;
    gov.begin_sequence();

    let mut committed: Vec<i32> = Vec::new();
    let push_tok = |tok: i32,
                        kv: &mut PagedKvPool,
                        seq: &mut ti_kv::SeqKvState,
                        caches: &mut [FullIndexerCache]|
     -> Result<(), String> {
        let _ = kv.reserve_positions(seq, 1)?;
        for (il, fc) in caches.iter_mut().enumerate() {
            let v = [
                (tok as f32) * 0.01 + (il as f32) * 0.05,
                -(tok as f32) * 0.02,
                0.25 + (il as f32) * 0.01,
                -0.125,
            ];
            fc.push_token(&v)?;
        }
        Ok(())
    };

    for i in 0..12i32 {
        let tok = 100 + (i % 4);
        push_tok(tok, &mut kv, &mut seq, &mut full_caches)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks + i as u64, "seed prompt push", e))?;
        gov.push_context_token(tok);
        committed.push(tok);
    }

    let nom_dax = ti_moe::dax_throttle::DaxStepDecision {
        mode: DaxThrottleMode::Nominal,
        allowed_cold_experts: 8,
        allow_bg_repack: true,
        pace_delay_us: 0,
        window_read_mb_per_s: 3_500,
    };
    for step in 0..(ticks.min(24)) {
        let anchor = *committed.last().unwrap_or(&100);
        let tail_start = committed.len().saturating_sub(16);
        let splan = gov.draft_suffix(&committed[tail_start..], anchor, 0.0, 1);
        let mtp_toks = [100 + ((step as i32) % 4), 100 + (((step + 1) as i32) % 4)];
        let mtp_confs = [0.85f32, 0.72f32];
        let cold_union = [0usize, 7, 11, 14, 18];
        let spec_dec = gov.plan_draft(&splan, &mtp_toks, &mtp_confs, &cold_union, nom_dax);

        let start_pos = seq.seq_len;
        if !spec_dec.draft_tokens.is_empty() && start_pos + spec_dec.draft_tokens.len() + 1 < 256 {
            let dlen = spec_dec.draft_tokens.len();
            gov.begin_verify(start_pos, dlen, spec_dec.source)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks + 20 + step, "begin_verify", e))?;
            for j in 0..(dlen + 1) {
                let tok = if j < dlen {
                    spec_dec.draft_tokens[j]
                } else {
                    100 + (((step as usize + j) % 4) as i32)
                };
                push_tok(tok, &mut kv, &mut seq, &mut full_caches).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, ticks + 20 + step, "spec push", e)
                })?;
                committed.push(tok);
            }
            if rng.chance(1, 6) {
                let orig = gov.abort_verify().map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, ticks + 20 + step, "abort_verify", e)
                })?;
                kv.rollback_seq(&mut seq, orig);
                for fc in &mut full_caches {
                    fc.rollback(orig);
                }
                committed.truncate(orig);
            } else {
                let acc = rng.range_usize(0, dlen);
                let target_len = gov
                    .commit_verify(acc, 240.0 + (dlen as f32) * 45.0, &spec_dec.draft_confs)
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, ticks + 20 + step, "commit_verify", e)
                    })?;
                kv.rollback_seq(&mut seq, target_len);
                for fc in &mut full_caches {
                    fc.rollback(target_len);
                }
                committed.truncate(target_len);
                for &t_new in &committed[start_pos..] {
                    gov.push_context_token(t_new);
                }
            }
        } else {
            gov.observe_t1_ms(205.0);
            let tok = 100 + ((step as i32) % 4);
            if seq.seq_len + 1 < 256 {
                push_tok(tok, &mut kv, &mut seq, &mut full_caches).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, ticks + 20 + step, "m1 push", e)
                })?;
                gov.push_context_token(tok);
                committed.push(tok);
            }
        }

        gov.verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks + 20 + step, "gov invariants", e))?;
        kv.check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks + 20 + step, "kv invariants", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            ticks + 20 + step,
            matches!(gov.phase(), SpecVerifyPhase::Idle)
                && seq.seq_len == committed.len()
                && full_caches.len() == 21
                && full_caches.iter().all(|fc| fc.seq_len == committed.len()),
            "all 21 full-indexer caches and PagedKvPool stay bit-synchronized with committed tokens",
            || format!("seq={} committed={}", seq.seq_len, committed.len()),
        )?;
        fold_trace(
            &mut trace,
            (seq.seq_len as u64)
                | (gov.accepted_tokens() << 16)
                | (gov.rollbacks() << 32)
                | (if spec_dec.source == Glm53DraftSource::None { 0 } else { 1u64 << 48 }),
        );
        checks += 1;
    }

    for (il, fc) in full_caches.iter().enumerate() {
        let mut fresh = FullIndexerCache::new(idx_hd)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks + 100, "fresh cache", e))?;
        for &tok in &committed {
            let v = [
                (tok as f32) * 0.01 + (il as f32) * 0.05,
                -(tok as f32) * 0.02,
                0.25 + (il as f32) * 0.01,
                -0.125,
            ];
            fresh
                .push_token(&v)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, ticks + 100, "fresh push", e))?;
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            ticks + 100 + il as u64,
            *fc == fresh,
            "every one of the 21 FullIndexerCache instances matches clean history replay bit-exact after rollbacks",
            || format!("full_idx_layer={il} seq_len={}", fc.seq_len),
        )?;
    }
    checks += 1;

    Ok((checks, trace))
}

fn run_disjoint_placement_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "glm53_disjoint_placement_dst";
    let mut rng = SimRng::new(seed ^ 0x6153_2950_0007);
    let mut checks = 0u64;
    let mut trace = 0u64;

    let k4_bytes = 18_874_368usize;
    let k3_bytes = 14_155_776usize;
    let mut bit400_cands = Vec::with_capacity(75 * 256 + 256);
    for layer in 3..78usize {
        let tier = if layer >= 53 {
            Exlr8PlacementTier::OptanePmem0
        } else {
            Exlr8PlacementTier::OptanePool
        };
        for eid in 0..256usize {
            bit400_cands.push(ExpertPlacementCandidate {
                layer,
                expert_id: eid,
                storage_tier: tier,
                manifest_tier: Exlr8PlacementTier::OptanePool,
                bytes: k4_bytes,
                heat: 1,
                is_mtp: false,
            });
        }
    }
    for eid in 0..256usize {
        bit400_cands.push(ExpertPlacementCandidate {
            layer: 78,
            expert_id: eid,
            storage_tier: Exlr8PlacementTier::OptanePool,
            manifest_tier: Exlr8PlacementTier::OptanePool,
            bytes: k3_bytes,
            heat: 1,
            is_mtp: true,
        });
    }
    let vram_budget = 3_400usize * 1024 * 1024;
    let zone_a_budget = ZONE_A_DEFAULT_MAX_BYTES;
    let plan_uni = rank_experts_for_placement(&bit400_cands, vram_budget, zone_a_budget);
    let vram_set: BTreeSet<(usize, usize)> = plan_uni.vram_experts.iter().copied().collect();
    let za_set: BTreeSet<(usize, usize)> = plan_uni.zone_a_experts.iter().copied().collect();
    let no_overlap = vram_set.is_disjoint(&za_set)
        && vram_set.len() == plan_uni.vram_experts.len()
        && za_set.len() == plan_uni.zone_a_experts.len();
    let no_mtp_in_vram = plan_uni.vram_experts.iter().all(|&(l, _)| l != 78);
    let mtp_in_za = plan_uni.zone_a_experts.iter().filter(|&&(l, _)| l == 78).count();
    let pmem0_in_vram = plan_uni.vram_experts.iter().filter(|&&(l, _)| l >= 53 && l <= 77).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        GLM53_PMEM0_MISS_PENALTY_X100 == 295
            && GLM53_POOL_MISS_PENALTY_X100 == 100
            && GLM53_MTP_MISS_PENALTY_X100 == 150
            && no_overlap
            && no_mtp_in_vram
            && plan_uni.vram_bytes <= vram_budget
            && plan_uni.zone_a_bytes <= zone_a_budget
            && plan_uni.pmem0_total == 6_400
            && plan_uni.pmem0_absorbed == 6_400
            && pmem0_in_vram == plan_uni.vram_experts.len()
            && mtp_in_za > 0,
        "uniform 753B bit400 placement absorbs 100% of 6,400 pmem0 experts into disjoint VRAM+ZoneA and promotes L78 MTP into ZoneA",
        || {
            format!(
                "vram={} za={} pmem0={}/{} mtp_za={} overlap_ok={no_overlap}",
                plan_uni.vram_experts.len(),
                plan_uni.zone_a_experts.len(),
                plan_uni.pmem0_absorbed,
                plan_uni.pmem0_total,
                mtp_in_za
            )
        },
    )?;
    checks += 1;

    let hot_pool_layer = 3 + rng.next_usize(40);
    let hot_pool_eid = rng.next_usize(64);
    let warm_pool_eid = hot_pool_eid + 64;
    let explicit_vram_eid = hot_pool_eid + 128;
    let explicit_za_eid = hot_pool_eid + 192;
    let hottest_pmem0_idx = rng.next_usize(8);
    let mut mixed_cands = Vec::with_capacity(96);
    mixed_cands.push(ExpertPlacementCandidate {
        layer: hot_pool_layer,
        expert_id: hot_pool_eid,
        storage_tier: Exlr8PlacementTier::OptanePool,
        manifest_tier: Exlr8PlacementTier::OptanePool,
        bytes: 1_000,
        heat: 50_000,
        is_mtp: false,
    });
    mixed_cands.push(ExpertPlacementCandidate {
        layer: hot_pool_layer,
        expert_id: warm_pool_eid,
        storage_tier: Exlr8PlacementTier::OptanePool,
        manifest_tier: Exlr8PlacementTier::OptanePool,
        bytes: 1_000,
        heat: 10_000,
        is_mtp: false,
    });
    mixed_cands.push(ExpertPlacementCandidate {
        layer: 78,
        expert_id: 7,
        storage_tier: Exlr8PlacementTier::OptanePool,
        manifest_tier: Exlr8PlacementTier::OptanePool,
        bytes: 1_000,
        heat: 1,
        is_mtp: true,
    });
    mixed_cands.push(ExpertPlacementCandidate {
        layer: 10,
        expert_id: explicit_vram_eid,
        storage_tier: Exlr8PlacementTier::OptanePool,
        manifest_tier: Exlr8PlacementTier::Vram,
        bytes: 1_000,
        heat: 1,
        is_mtp: false,
    });
    mixed_cands.push(ExpertPlacementCandidate {
        layer: 11,
        expert_id: explicit_za_eid,
        storage_tier: Exlr8PlacementTier::OptanePool,
        manifest_tier: Exlr8PlacementTier::ZoneA,
        bytes: 1_000,
        heat: 1,
        is_mtp: false,
    });
    for i in 0..8usize {
        mixed_cands.push(ExpertPlacementCandidate {
            layer: 53 + i,
            expert_id: i,
            storage_tier: Exlr8PlacementTier::OptanePmem0,
            manifest_tier: Exlr8PlacementTier::OptanePool,
            bytes: 1_000,
            heat: if i == hottest_pmem0_idx { 10 } else { 1 },
            is_mtp: false,
        });
    }
    let plan_mix = rank_experts_for_placement(&mixed_cands, 2_000, 9_000);
    let plan_mix_2 = rank_experts_for_placement(&mixed_cands, 2_000, 9_000);
    let v2: BTreeSet<(usize, usize)> = plan_mix.vram_experts.iter().copied().collect();
    let z2: BTreeSet<(usize, usize)> = plan_mix.zone_a_experts.iter().copied().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        plan_mix == plan_mix_2
            && v2.is_disjoint(&z2)
            && v2.contains(&(10, explicit_vram_eid))
            && v2.contains(&(53 + hottest_pmem0_idx, hottest_pmem0_idx))
            && z2.contains(&(11, explicit_za_eid))
            && z2.contains(&(78, 7))
            && plan_mix.pmem0_absorbed == 8
            && !v2.contains(&(hot_pool_layer, hot_pool_eid))
            && !z2.contains(&(hot_pool_layer, hot_pool_eid))
            && !v2.contains(&(hot_pool_layer, warm_pool_eid))
            && !z2.contains(&(hot_pool_layer, warm_pool_eid)),
        "strict Tier-0 pmem0 > Tier-1 MTP > Tier-2 OptanePool holds even against 50,000-heat pool experts while explicit pins and intra-tier heat ranking hold",
        || format!("vram={:?} za={:?} pmem0={}/{}", plan_mix.vram_experts, plan_mix.zone_a_experts, plan_mix.pmem0_absorbed, plan_mix.pmem0_total),
    )?;
    checks += 1;

    let mut sparse_cands = Vec::with_capacity(75 * 256 + 256);
    for layer in 3..78usize {
        let tier = if layer >= 53 {
            Exlr8PlacementTier::OptanePmem0
        } else {
            Exlr8PlacementTier::OptanePool
        };
        let mut counts = [0u64; 256];
        for _ in 0..(67 * 8) {
            let eid = rng.next_usize(256);
            counts[eid] = counts[eid].saturating_add(1);
        }
        for (eid, &heat) in counts.iter().enumerate() {
            sparse_cands.push(ExpertPlacementCandidate {
                layer,
                expert_id: eid,
                storage_tier: tier,
                manifest_tier: Exlr8PlacementTier::OptanePool,
                bytes: k4_bytes,
                heat,
                is_mtp: false,
            });
        }
    }
    for eid in 0..256usize {
        sparse_cands.push(ExpertPlacementCandidate {
            layer: 78,
            expert_id: eid,
            storage_tier: Exlr8PlacementTier::OptanePool,
            manifest_tier: Exlr8PlacementTier::OptanePool,
            bytes: k3_bytes,
            heat: if eid < 64 { 2 } else { 0 },
            is_mtp: true,
        });
    }
    let plan_sparse = rank_experts_for_placement(&sparse_cands, vram_budget, zone_a_budget);
    let sv: BTreeSet<(usize, usize)> = plan_sparse.vram_experts.iter().copied().collect();
    let sz: BTreeSet<(usize, usize)> = plan_sparse.zone_a_experts.iter().copied().collect();
    let sparse_no_overlap = sv.is_disjoint(&sz)
        && sv.len() == plan_sparse.vram_experts.len()
        && sz.len() == plan_sparse.zone_a_experts.len();
    let sparse_mtp_in_za = plan_sparse.zone_a_experts.iter().filter(|&&(l, _)| l == 78).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        sparse_no_overlap
            && plan_sparse.vram_bytes <= vram_budget
            && plan_sparse.zone_a_bytes <= zone_a_budget
            && plan_sparse.pmem0_total == 6_400
            && plan_sparse.pmem0_absorbed == 6_400
            && sparse_mtp_in_za > 0,
        "sparse 67-token profile retains 100.0% of 6,400 pmem0 experts in disjoint VRAM+ZoneA without eviction",
        || {
            format!(
                "vram={} za={} pmem0={}/{} mtp_za={} overlap_ok={sparse_no_overlap}",
                plan_sparse.vram_experts.len(),
                plan_sparse.zone_a_experts.len(),
                plan_sparse.pmem0_absorbed,
                plan_sparse.pmem0_total,
                sparse_mtp_in_za
            )
        },
    )?;
    checks += 1;

    let mut skewed_10k_cands = Vec::with_capacity(75 * 256 + 256);
    for layer in 3..78usize {
        let is_pmem0 = layer >= 53;
        let tier = if is_pmem0 {
            Exlr8PlacementTier::OptanePmem0
        } else {
            Exlr8PlacementTier::OptanePool
        };
        for eid in 0..256usize {
            let heat = if is_pmem0 {
                if eid == (seed as usize + layer) % 256 {
                    3
                } else {
                    (rng.next_u32() % 2) as u64
                }
            } else {
                100 + (rng.next_u32() % 50_000) as u64
            };
            skewed_10k_cands.push(ExpertPlacementCandidate {
                layer,
                expert_id: eid,
                storage_tier: tier,
                manifest_tier: Exlr8PlacementTier::OptanePool,
                bytes: k4_bytes,
                heat,
                is_mtp: false,
            });
        }
    }
    for eid in 0..256usize {
        skewed_10k_cands.push(ExpertPlacementCandidate {
            layer: 78,
            expert_id: eid,
            storage_tier: Exlr8PlacementTier::OptanePool,
            manifest_tier: Exlr8PlacementTier::OptanePool,
            bytes: k3_bytes,
            heat: 500 + (eid as u64),
            is_mtp: true,
        });
    }
    let plan_skewed = rank_experts_for_placement(&skewed_10k_cands, vram_budget, zone_a_budget);
    let plan_skewed_2 = rank_experts_for_placement(&skewed_10k_cands, vram_budget, zone_a_budget);
    let skv: BTreeSet<(usize, usize)> = plan_skewed.vram_experts.iter().copied().collect();
    let skz: BTreeSet<(usize, usize)> = plan_skewed.zone_a_experts.iter().copied().collect();
    let sk_no_overlap = skv.is_disjoint(&skz)
        && skv.len() == plan_skewed.vram_experts.len()
        && skz.len() == plan_skewed.zone_a_experts.len();
    let sk_vram_all_pmem0 = plan_skewed.vram_experts.iter().all(|&(l, _)| l >= 53 && l <= 77);
    let sk_mtp_in_za = plan_skewed.zone_a_experts.iter().filter(|&&(l, _)| l == 78).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        plan_skewed == plan_skewed_2
            && sk_no_overlap
            && sk_vram_all_pmem0
            && plan_skewed.vram_bytes <= vram_budget
            && plan_skewed.zone_a_bytes <= zone_a_budget
            && plan_skewed.pmem0_total == 6_400
            && plan_skewed.pmem0_absorbed == 6_400
            && sk_mtp_in_za > 0,
        "10,000-token heavily skewed OptanePool profile retains 100.0% of 6,400 pmem0 experts in disjoint VRAM+ZoneA without a single eviction",
        || {
            format!(
                "vram={} za={} pmem0={}/{} vram_pmem0={sk_vram_all_pmem0} mtp_za={sk_mtp_in_za}",
                plan_skewed.vram_experts.len(),
                plan_skewed.zone_a_experts.len(),
                plan_skewed.pmem0_absorbed,
                plan_skewed.pmem0_total
            )
        },
    )?;
    checks += 1;

    let mut wf_cands = Vec::with_capacity(75 * 256 + 256);
    let mut pmem0_layer_tot_heat = [0u64; 78];
    let mut pmem0_expert_heat: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    for layer in 3..78usize {
        let is_pmem0 = layer >= 53;
        let tier = if is_pmem0 {
            Exlr8PlacementTier::OptanePmem0
        } else {
            Exlr8PlacementTier::OptanePool
        };
        let rot = ((seed as usize).wrapping_add(layer * 13)) % 256;
        for eid in 0..256usize {
            let rank = (eid + 256 - rot) % 256;
            let heat = if is_pmem0 {
                let h = if rank < 40 {
                    1u64
                } else {
                    20u64 + ((rank * 7 + (rng.next_u32() as usize % 19)) as u64)
                };
                pmem0_layer_tot_heat[layer] += h;
                pmem0_expert_heat.insert((layer, eid), h);
                h
            } else if rank < 32 {
                5_000u64 + ((32 - rank) * 50) as u64
            } else {
                10u64 + (rng.next_u32() % 50) as u64
            };
            wf_cands.push(ExpertPlacementCandidate {
                layer,
                expert_id: eid,
                storage_tier: tier,
                manifest_tier: Exlr8PlacementTier::OptanePool,
                bytes: k4_bytes,
                heat,
                is_mtp: false,
            });
        }
    }
    for eid in 0..256usize {
        wf_cands.push(ExpertPlacementCandidate {
            layer: 78,
            expert_id: eid,
            storage_tier: Exlr8PlacementTier::OptanePool,
            manifest_tier: Exlr8PlacementTier::OptanePool,
            bytes: k3_bytes,
            heat: 500 + (eid as u64),
            is_mtp: true,
        });
    }
    let plan_wf_default = rank_experts_for_placement(&wf_cands, vram_budget, zone_a_budget);
    let plan_wf =
        rank_experts_for_placement_with_waterfill(&wf_cands, vram_budget, zone_a_budget, true);
    let plan_wf_2 =
        rank_experts_for_placement_with_waterfill(&wf_cands, vram_budget, zone_a_budget, true);
    let wfv: BTreeSet<(usize, usize)> = plan_wf.vram_experts.iter().copied().collect();
    let wfz: BTreeSet<(usize, usize)> = plan_wf.zone_a_experts.iter().copied().collect();
    let wf_no_overlap = wfv.is_disjoint(&wfz)
        && wfv.len() == plan_wf.vram_experts.len()
        && wfz.len() == plan_wf.zone_a_experts.len();
    let mut wf_layer_caps_ok = true;
    for layer in 53..78usize {
        let mut demoted_cnt = 0usize;
        let mut demoted_heat = 0u64;
        for eid in 0..256usize {
            let key = (layer, eid);
            if !wfv.contains(&key) && !wfz.contains(&key) {
                demoted_cnt += 1;
                demoted_heat += pmem0_expert_heat.get(&key).copied().unwrap_or(0);
            }
        }
        let max_heat = (pmem0_layer_tot_heat[layer] * 1_000) / 10_000;
        if demoted_cnt == 0 || demoted_cnt > 38 || demoted_heat > max_heat {
            wf_layer_caps_ok = false;
        }
    }
    let wf_pool_in_za = plan_wf
        .zone_a_experts
        .iter()
        .filter(|&&(l, _)| l >= 3 && l < 53)
        .count();
    let uni_pool_in_za = plan_uni
        .zone_a_experts
        .iter()
        .filter(|&&(l, _)| l >= 3 && l < 53)
        .count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        plan_wf_default.pmem0_absorbed == 6_400
            && plan_wf == plan_wf_2
            && wf_no_overlap
            && plan_wf.vram_bytes <= vram_budget
            && plan_wf.zone_a_bytes <= zone_a_budget
            && plan_wf.pmem0_total == 6_400
            && plan_wf.pmem0_absorbed == 6_400 - 25 * 38
            && wf_layer_caps_ok
            && wf_pool_in_za >= uni_pool_in_za + 800,
        "default placement retains 100% pmem0 absorption while opt-in water-filling demotes <=38 cold pmem0 experts/layer (<=10% hit share) and redirects freed ZoneA slots",
        || {
            format!(
                "default_pmem0={}/{} wf_pmem0={}/{} pool_za={wf_pool_in_za} (uni={uni_pool_in_za}) layer_caps={wf_layer_caps_ok}",
                plan_wf_default.pmem0_absorbed,
                plan_wf_default.pmem0_total,
                plan_wf.pmem0_absorbed,
                plan_wf.pmem0_total
            )
        },
    )?;
    checks += 1;

    let env_ok = {
        let parsed = Glm53RuntimeConfig::parse_from(Glm53Track::Full744bExlr8Up1, |k| match k {
            "TI_GLM53_POOL_THREADS" => Some("10".to_string()),
            "TI_GLM53_ZA_SLICES" => Some("2".to_string()),
            "TI_GLM53_OPT_SPLIT_MAX" => Some("4".to_string()),
            "TI_GLM53_PMEM0_WATERFILL" => Some("1".to_string()),
            "TI_GLM53_PREFETCH" => Some("two-level".to_string()),
            _ => None,
        });
        let bad_pt = Glm53RuntimeConfig::parse_from(Glm53Track::Full744bExlr8Up1, |k| {
            (k == "TI_GLM53_POOL_THREADS").then(|| "99".to_string())
        });
        let bad_pf = Glm53RuntimeConfig::parse_from(Glm53Track::Full744bExlr8Up1, |k| {
            (k == "TI_GLM53_PREFETCH").then(|| "nta-broken".to_string())
        });
        match parsed {
            Ok(c) => {
                c.pool_threads == 10
                    && c.za_slices == 2
                    && c.opt_split_max == 4
                    && c.pmem0_waterfill
                    && c.prefetch_hint == Exlr8PrefetchHint::TwoLevel
                    && bad_pt.is_err()
                    && bad_pf.is_err()
            }
            Err(_) => false,
        }
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        env_ok,
        "Glm53RuntimeConfig::parse_from parses Wave 12 sweep knobs cleanly and rejects out-of-range values",
        || "parse_from Wave 12 sweep knob mismatch".to_string(),
    )?;
    checks += 1;

    fold_trace(&mut trace, plan_uni.vram_experts.len() as u64);
    fold_trace(&mut trace, plan_uni.zone_a_experts.len() as u64);
    fold_trace(&mut trace, plan_mix.pmem0_absorbed as u64);
    fold_trace(&mut trace, plan_sparse.pmem0_absorbed as u64);
    fold_trace(&mut trace, plan_skewed.pmem0_absorbed as u64);
    fold_trace(&mut trace, plan_wf.pmem0_absorbed as u64);
    fold_trace(&mut trace, wf_pool_in_za as u64);
    fold_trace(&mut trace, (hot_pool_layer as u64) << 16 | hot_pool_eid as u64);

    Ok((checks, trace))
}

fn run_cold_vs_radix_determinism_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "glm53_cold_vs_radix_determinism_dst";
    let mut rng = SimRng::new(seed ^ 0x6153_8A01_0008);
    let mut checks = 0u64;
    let mut trace = seed ^ 0x6153_8A02;

    let cfg744 = Glm53Config::official_744b();
    let full_layers: Vec<usize> = (0..cfg744.n_layer)
        .filter(|&il| cfg744.is_indexer_full(il))
        .collect();
    let hd = 8usize;
    let n_idx_heads = 4usize;
    let topk = 12usize;
    let prompt_len = 24usize + (rng.next_usize(2) * 16) + rng.next_usize(7);
    let prompt: Vec<i32> = (0..prompt_len)
        .map(|i| 100 + ((seed as usize + i * 17 + rng.next_usize(31)) % 4096) as i32)
        .collect();

    let mut kv_pool = PagedKvPool::new(vec![false; 2], 64, KvDtype::Q8, 64, 4);
    let (mut seq_cold, _) = kv_pool
        .allocate_seq(&prompt)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "cold allocate_seq", e))?;
    let cold_cached = seq_cold.seq_len;
    let _cold_slots = kv_pool
        .reserve_positions(&mut seq_cold, prompt_len)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "cold reserve_positions", e))?;
    kv_pool.commit_prefix(&seq_cold, &prompt, &[]);

    let mut cold_idx: Vec<FullIndexerCache> = Vec::with_capacity(full_layers.len());
    let mut all_keys: Vec<Vec<Vec<f32>>> = Vec::with_capacity(full_layers.len());
    for _ in 0..full_layers.len() {
        let mut fc = FullIndexerCache::new(hd)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "FullIndexerCache::new", e))?;
        let mut lkeys = Vec::with_capacity(prompt_len);
        for _ in 0..prompt_len {
            let k_rot: Vec<f32> = (0..hd).map(|_| rng.signed_f32(1.0)).collect();
            fc.push_token(&k_rot)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "cold push_token", e))?;
            lkeys.push(k_rot);
        }
        cold_idx.push(fc);
        all_keys.push(lkeys);
    }

    let (mut seq_warm, _) = kv_pool
        .allocate_seq(&prompt)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "warm allocate_seq", e))?;
    let warm_cached = seq_warm.seq_len;
    let exp_cached = ((prompt_len - 1) / 16) * 16;
    let cached_blocks = warm_cached / 16;
    let prefix_blocks_shared = cached_blocks > 0
        && seq_cold.block_table.len() >= cached_blocks
        && seq_warm.block_table.len() >= cached_blocks
        && seq_cold.block_table[..cached_blocks] == seq_warm.block_table[..cached_blocks];
    let _warm_slots = kv_pool
        .reserve_positions(&mut seq_warm, prompt_len - warm_cached)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "warm reserve_positions", e))?;

    let mut warm_idx: Vec<FullIndexerCache> = Vec::with_capacity(full_layers.len());
    for li in 0..full_layers.len() {
        let mut fc = FullIndexerCache::new(hd)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "warm FullIndexerCache::new", e))?;
        for pos in 0..warm_cached {
            fc.push_token(&all_keys[li][pos])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "warm prefix restore", e))?;
        }
        for pos in warm_cached..prompt_len {
            fc.push_token(&all_keys[li][pos])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "warm tail push", e))?;
        }
        warm_idx.push(fc);
    }

    let mut q_per_full: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(full_layers.len());
    for _ in 0..full_layers.len() {
        let q_rot: Vec<f32> = (0..n_idx_heads * hd).map(|_| rng.signed_f32(1.0)).collect();
        let wp: Vec<f32> = (0..n_idx_heads).map(|_| 0.25 + rng.next_f32()).collect();
        q_per_full.push((q_rot, wp));
    }

    let mut cold_handoff = IndexerHandoff::new();
    let mut warm_handoff = IndexerHandoff::new();
    let mut all_layers_exact = true;
    let mut fi = 0usize;
    for il in 0..cfg744.n_layer {
        if cfg744.is_indexer_full(il) {
            let (ref q_rot, ref wp) = q_per_full[fi];
            let sel_c = cold_idx[fi]
                .select_positions(q_rot, wp, n_idx_heads, topk)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "cold select_positions", e))?;
            let sel_w = warm_idx[fi]
                .select_positions(q_rot, wp, n_idx_heads, topk)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "warm select_positions", e))?;
            if cold_idx[fi] != warm_idx[fi] || sel_c != sel_w || sel_c.len() != topk.min(prompt_len) {
                all_layers_exact = false;
            }
            for &p in &sel_c {
                fold_trace(&mut trace, ((il as u64) << 16) | (p as u64));
            }
            cold_handoff.record_full(il, sel_c);
            warm_handoff.record_full(il, sel_w);
            fi += 1;
        } else {
            let rc = cold_handoff
                .reuse_shared(il)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "cold reuse_shared", e))?;
            let rw = warm_handoff
                .reuse_shared(il)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "warm reuse_shared", e))?;
            if rc != rw {
                all_layers_exact = false;
            }
        }
    }

    let draft_len = 2usize;
    let accepted = rng.range_usize(0, draft_len);
    let _ = kv_pool
        .reserve_positions(&mut seq_warm, draft_len)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "warm mtp reserve", e))?;
    for fc in &mut warm_idx {
        for _ in 0..draft_len {
            let dk: Vec<f32> = (0..hd).map(|_| rng.signed_f32(0.5)).collect();
            fc.push_token(&dk)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "warm mtp push", e))?;
        }
    }
    let keep_len = prompt_len + accepted;
    kv_pool.rollback_seq(&mut seq_warm, keep_len);
    for fc in &mut warm_idx {
        fc.rollback(keep_len);
    }
    let rollback_ok = seq_warm.seq_len == keep_len
        && warm_idx.iter().all(|fc| fc.seq_len == keep_len)
        && seq_cold.block_table[..cached_blocks] == seq_warm.block_table[..cached_blocks];

    kv_pool.free_seq(seq_warm);
    kv_pool.free_seq(seq_cold);
    kv_pool
        .check_invariants()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "kv_pool check_invariants", e))?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        full_layers.len() == 21
            && cold_cached == 0
            && warm_cached == exp_cached
            && prefix_blocks_shared
            && all_layers_exact
            && rollback_ok,
        "21-full-indexer + 57-shared + PagedKvPool cold-vs-radix prefix reuse is bit-exact and preserves shared blocks across MTP rollback",
        || format!("full={} cold_c={cold_cached} warm_c={warm_cached}/{exp_cached} shared={prefix_blocks_shared} exact={all_layers_exact} rb={rollback_ok}", full_layers.len()),
    )?;
    checks += 1;

    let mut gov = Glm53SpecGovernor::new(Glm53SpecConfig::default(), SuffixDraftConfig::default())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "Glm53SpecGovernor::new", e))?;
    gov.begin_sequence();
    let mtp_toks = [101i32, 202i32];
    let mtp_confs = [0.92f32, 0.85f32];
    let mtp_confs_k1_only = [0.92f32, 0.69f32];
    let mtp_confs_k2_edge = [0.92f32, 0.70f32];
    let dec_nom = ti_moe::dax_throttle::DaxStepDecision {
        mode: DaxThrottleMode::Nominal,
        allowed_cold_experts: 8,
        allow_bg_repack: true,
        pace_delay_us: 0,
        window_read_mb_per_s: 4_000,
    };
    let dec_thr = ti_moe::dax_throttle::DaxStepDecision {
        mode: DaxThrottleMode::ThermalThrottled,
        allowed_cold_experts: 4,
        allow_bg_repack: false,
        pace_delay_us: 1_000,
        window_read_mb_per_s: 4_000,
    };
    let dec_hlt = ti_moe::dax_throttle::DaxStepDecision {
        mode: DaxThrottleMode::ThermalHalt,
        allowed_cold_experts: 0,
        allow_bg_repack: false,
        pace_delay_us: 10_000,
        window_read_mb_per_s: 4_000,
    };

    let g_nom_before = gov.plan_draft_greedy(&mtp_toks, &mtp_confs, dec_nom);
    let g_k1_before = gov.plan_draft_greedy(&mtp_toks, &mtp_confs_k1_only, dec_nom);
    let g_edge_before = gov.plan_draft_greedy(&mtp_toks, &mtp_confs_k2_edge, dec_nom);
    let g_thr_before = gov.plan_draft_greedy(&mtp_toks, &mtp_confs, dec_thr);
    let g_hlt_before = gov.plan_draft_greedy(&mtp_toks, &mtp_confs, dec_hlt);

    let mut ctx_hist = Vec::with_capacity(32);
    for step in 0..24usize {
        let t = 500 + ((seed as usize + step) % 5) as i32;
        gov.push_context_token(t);
        ctx_hist.push(t);
        let splan = gov.draft_suffix(&ctx_hist, t, 0.0, 1);
        let cold_union = [0usize, 8, 15, 22];
        let dec_ng = gov.plan_draft(&splan, &mtp_toks, &mtp_confs, &cold_union, dec_nom);
        if !dec_ng.draft_tokens.is_empty() {
            let dlen = dec_ng.draft_tokens.len();
            gov.begin_verify(step, dlen, dec_ng.source)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "begin_verify", e))?;
            let _ = gov
                .commit_verify(0, 2_500.0 + (step as f32) * 80.0, &dec_ng.draft_confs)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "commit_verify", e))?;
        }
        gov.observe_t1_ms(180.0 + (step as f32) * 10.0);
    }

    let g_nom_after = gov.plan_draft_greedy(&mtp_toks, &mtp_confs, dec_nom);
    let g_k1_after = gov.plan_draft_greedy(&mtp_toks, &mtp_confs_k1_only, dec_nom);
    let g_edge_after = gov.plan_draft_greedy(&mtp_toks, &mtp_confs_k2_edge, dec_nom);
    let g_thr_after = gov.plan_draft_greedy(&mtp_toks, &mtp_confs, dec_thr);
    let g_hlt_after = gov.plan_draft_greedy(&mtp_toks, &mtp_confs, dec_hlt);

    let greedy_immune = (GLM53_GREEDY_MTP_K2_MIN_CONF - 0.70).abs() < 1e-6
        && g_nom_before.draft_tokens == g_nom_after.draft_tokens
        && g_nom_after.draft_tokens.len() == 2
        && g_nom_before.source == g_nom_after.source
        && g_nom_before.expected_speedup.to_bits() == g_nom_after.expected_speedup.to_bits()
        && g_k1_before.draft_tokens == g_k1_after.draft_tokens
        && g_k1_after.draft_tokens == vec![101i32]
        && !g_k1_after.clamped_by_thermal
        && g_edge_before.draft_tokens == g_edge_after.draft_tokens
        && g_edge_after.draft_tokens == vec![101i32, 202i32]
        && g_thr_before.draft_tokens == g_thr_after.draft_tokens
        && g_thr_after.draft_tokens.len() <= 1
        && g_thr_after.clamped_by_thermal
        && g_hlt_before.draft_tokens.is_empty()
        && g_hlt_after.draft_tokens.is_empty()
        && g_hlt_after.clamped_by_thermal;
    fold_trace(
        &mut trace,
        ((g_nom_after.draft_tokens.len() as u64) << 24)
            | ((g_k1_after.draft_tokens.len() as u64) << 16)
            | ((g_edge_after.draft_tokens.len() as u64) << 12)
            | ((g_thr_after.draft_tokens.len() as u64) << 8)
            | (g_hlt_after.draft_tokens.len() as u64),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        greedy_immune,
        "Glm53SpecGovernor::plan_draft_greedy gates k=2 on mtp_confs[1] >= 0.70, stays bit-exact invariant to cross-request suffix/EMA pollution, and honors thermal clamps",
        || format!("nom=({:?},{:?}) k1={:?} edge={:?} thr={:?} hlt={:?}", g_nom_before, g_nom_after, g_k1_after, g_edge_after, g_thr_after, g_hlt_after),
    )?;
    checks += 1;

    let mut live_gov = Glm53SpecGovernor::new(Glm53SpecConfig::default(), SuffixDraftConfig::default())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "live Glm53SpecGovernor::new", e))?;
    live_gov.begin_sequence();
    let skip_init = live_gov.should_skip_greedy_draft_live(dec_nom);
    let probe_dec = live_gov.plan_draft_greedy_live(&mtp_toks, &mtp_confs, dec_nom);
    live_gov
        .begin_verify(0, probe_dec.draft_tokens.len(), probe_dec.source)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "live begin_verify low", e))?;
    let _ = live_gov
        .commit_verify(0, 990.0, &probe_dec.draft_confs)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "live commit_verify low", e))?;
    let low_after_1 = live_gov.plan_draft_greedy_live(&mtp_toks, &mtp_confs, dec_nom);
    let skip_after_low = live_gov.should_skip_greedy_draft_live(dec_nom);

    live_gov.begin_sequence();
    let skip_reset = live_gov.should_skip_greedy_draft_live(dec_nom);
    let probe_after_reset = live_gov.plan_draft_greedy_live(&mtp_toks, &mtp_confs, dec_nom);
    let mut high_kept_k2 = true;
    for step in 0..4usize {
        if live_gov.should_skip_greedy_draft_live(dec_nom) {
            high_kept_k2 = false;
        }
        let d = live_gov.plan_draft_greedy_live(&mtp_toks, &mtp_confs, dec_nom);
        if d.draft_tokens.len() != 2 {
            high_kept_k2 = false;
        }
        live_gov
            .begin_verify(step * 3, d.draft_tokens.len(), d.source)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "live begin_verify high", e))?;
        let _ = live_gov
            .commit_verify(2, 960.0, &d.draft_confs)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "live commit_verify high", e))?;
    }
    let skip_halt = live_gov.should_skip_greedy_draft_live(dec_hlt);
    let dec_hlt_live = live_gov.plan_draft_greedy_live(&mtp_toks, &mtp_confs, dec_hlt);

    let dec_paced = ti_moe::dax_throttle::DaxStepDecision {
        mode: DaxThrottleMode::BandwidthPaced,
        allowed_cold_experts: 6,
        allow_bg_repack: false,
        pace_delay_us: 200,
        window_read_mb_per_s: 14_000,
    };
    let mut gov_clean =
        Glm53SpecGovernor::new(Glm53SpecConfig::default(), SuffixDraftConfig::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "clean Glm53SpecGovernor::new", e))?;
    let mut gov_polluted =
        Glm53SpecGovernor::new(Glm53SpecConfig::default(), SuffixDraftConfig::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "polluted Glm53SpecGovernor::new", e))?;
    gov_polluted.observe_t1_ms(2_600.0 + (seed % 500) as f32);
    gov_polluted.observe_draft_ms(240.0);
    gov_clean.begin_sequence();
    gov_polluted.begin_sequence();
    let mut jitter_invariant = true;
    for step in 0..6usize {
        let pol_dax = match step % 3 {
            0 => dec_thr,
            1 => dec_paced,
            _ => dec_nom,
        };
        let s_a = gov_clean.should_skip_greedy_draft_live(dec_nom);
        let s_b = gov_polluted.should_skip_greedy_draft_live(pol_dax);
        if s_a != s_b {
            jitter_invariant = false;
            break;
        }
        if s_a {
            continue;
        }
        let d_a = gov_clean.plan_draft_greedy_live(&mtp_toks, &mtp_confs, dec_nom);
        let d_b = gov_polluted.plan_draft_greedy_live(&mtp_toks, &mtp_confs, pol_dax);
        if d_a.draft_tokens != d_b.draft_tokens
            || d_a.source != d_b.source
            || d_a.clamped_by_thermal != d_b.clamped_by_thermal
            || d_a.expected_speedup.to_bits() != d_b.expected_speedup.to_bits()
        {
            jitter_invariant = false;
            break;
        }
        if !d_a.draft_tokens.is_empty() {
            let k = d_a.draft_tokens.len();
            let acc = if step == 2 { 0 } else { k.min(1) };
            gov_clean
                .begin_verify(step * 3, k, d_a.source)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "clean begin_verify", e))?;
            gov_polluted
                .begin_verify(step * 3, k, d_b.source)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "polluted begin_verify", e))?;
            let _ = gov_clean
                .commit_verify(acc, 850.0, &d_a.draft_confs)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "clean commit_verify", e))?;
            let _ = gov_polluted
                .commit_verify(acc, 3_200.0 + (step as f32) * 150.0, &d_b.draft_confs)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "polluted commit_verify", e))?;
            gov_polluted.observe_t1_ms(2_900.0);
        }
    }

    let live_ok = !skip_init
        && probe_dec.draft_tokens.len() == 2
        && low_after_1.draft_tokens.is_empty()
        && skip_after_low
        && !skip_reset
        && probe_after_reset.draft_tokens.len() == 2
        && high_kept_k2
        && skip_halt
        && dec_hlt_live.draft_tokens.is_empty()
        && dec_hlt_live.clamped_by_thermal
        && jitter_invariant;
    fold_trace(
        &mut trace,
        ((probe_dec.draft_tokens.len() as u64) << 16)
            | ((low_after_1.draft_tokens.len() as u64) << 8)
            | (if high_kept_k2 { 1 } else { 0 })
            | (if jitter_invariant { 2 } else { 0 }),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        live_ok,
        "Glm53SpecGovernor::plan_draft_greedy_live is 100% invariant to wall-clock cost_tracker and Nominal/Paced/ThermalThrottled while halting on ThermalHalt",
        || {
            format!(
                "probe={} low1={} skip_low={skip_after_low} reset={} high_k2={high_kept_k2} skip_hlt={skip_halt} jitter_inv={jitter_invariant}",
                probe_dec.draft_tokens.len(),
                low_after_1.draft_tokens.len(),
                probe_after_reset.draft_tokens.len()
            )
        },
    )?;
    checks += 1;

    let rt_dax_cfg = Glm53RuntimeConfig::default_for_track(Glm53Track::Full744bExlr8Up1)
        .dax_throttle_config()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "dax_throttle_config", e))?;
    let mut rt_dax = DaxThermalThrottle::new(rt_dax_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "DaxThermalThrottle::new", e))?;
    let d70 = effective_dax_decision_for_temp(rt_dax.observe_epoch(1_000_000, 100, 70, true), 70);
    let d72 = effective_dax_decision_for_temp(rt_dax.observe_epoch(1_000_000, 100, 72, true), 72);
    let d73 = effective_dax_decision_for_temp(rt_dax.observe_epoch(1_000_000, 100, 73, true), 73);
    let d74 = effective_dax_decision_for_temp(rt_dax.observe_epoch(1_000_000, 100, 74, true), 74);
    let d75 = effective_dax_decision_for_temp(rt_dax.observe_epoch(1_000_000, 100, 75, true), 75);
    let d76 = effective_dax_decision_for_temp(rt_dax.observe_epoch(1_000_000, 100, 76, true), 76);
    let d71 = effective_dax_decision_for_temp(rt_dax.observe_epoch(1_000_000, 100, 71, true), 71);
    let d77 = effective_dax_decision_for_temp(rt_dax.observe_epoch(1_000_000, 100, 77, true), 77);
    let p70 = effective_dax_pace_delay_us(d70, 70);
    let p72 = effective_dax_pace_delay_us(d72, 72);
    let p73 = effective_dax_pace_delay_us(d73, 73);
    let p74 = effective_dax_pace_delay_us(d74, 74);
    let p75 = effective_dax_pace_delay_us(d75, 75);
    let p76 = effective_dax_pace_delay_us(d76, 76);
    let p71 = effective_dax_pace_delay_us(d71, 71);
    let p77 = effective_dax_pace_delay_us(d77, 77);
    let c70 = dax_thermal_halt_cooldown_us(d70);
    let c77 = dax_thermal_halt_cooldown_us(d77);
    let dax_step_ok = rt_dax_cfg.throttle_temp_c == DEFAULT_DAX_THROTTLE_TEMP_C
        && rt_dax_cfg.resume_temp_c == DEFAULT_DAX_THROTTLE_TEMP_C - 1
        && rt_dax_cfg.critical_temp_c == 77
        && rt_dax_cfg.max_cold_experts_paced == 6
        && rt_dax_cfg.max_cold_experts_thermal == 4
        && GLM53_DAX_DEEP_THROTTLE_TEMP_C == 74
        && d70.mode == DaxThrottleMode::Nominal
        && d70.allowed_cold_experts >= 10
        && d72.mode == DaxThrottleMode::ThermalThrottled
        && d72.allowed_cold_experts == 4
        && d73.mode == DaxThrottleMode::ThermalThrottled
        && d73.allowed_cold_experts == 4
        && d74.mode == DaxThrottleMode::ThermalThrottled
        && d74.allowed_cold_experts == 2
        && d75.mode == DaxThrottleMode::ThermalThrottled
        && d75.allowed_cold_experts == 2
        && d76.mode == DaxThrottleMode::ThermalThrottled
        && d76.allowed_cold_experts == 2
        && d71.mode == DaxThrottleMode::Nominal
        && d71.allowed_cold_experts >= 10
        && d77.mode == DaxThrottleMode::ThermalHalt
        && d77.allowed_cold_experts == 0
        && p70 == 0
        && p72 == 0
        && p73 == 0
        && p74 == GLM53_DAX_PACE_STEP_US
        && p75 == GLM53_DAX_PACE_STEP_US * 2
        && p76 == GLM53_DAX_PACE_STEP_US * 3
        && p76 == GLM53_DAX_MAX_PACE_DELAY_US
        && p71 == 0
        && p77 == 0
        && c70 == 0
        && (GLM53_DAX_HALT_POLL_MIN_US..=GLM53_DAX_HALT_POLL_MAX_US).contains(&c77);
    fold_trace(
        &mut trace,
        ((d73.allowed_cold_experts as u64) << 24)
            | ((d74.allowed_cold_experts as u64) << 16)
            | (((p74 / 1000).min(0xFF)) << 8)
            | (d71.allowed_cold_experts as u64),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        dax_step_ok,
        "Glm53RuntimeConfig::dax_throttle_config unlatches at 71C, uses 4 workers with 0 pace at 72..73C, steps down to 2 workers with 250/500/750ms pace at 74/75/76C, and halts at >=77C",
        || {
            format!(
                "cfg={rt_dax_cfg:?} d70={d70:?} d72={d72:?} d73={d73:?} d74={d74:?} d75={d75:?} d76={d76:?} d71={d71:?} d77={d77:?} p73={p73} p74={p74} p75={p75} p76={p76} c77={c77}"
            )
        },
    )?;
    checks += 1;

    let still_hot = rt_dax.observe_epoch(0, 250, 77, true);
    let latch_77 = step_dax_halt_latch(false, still_hot, 77, true);
    let dec_76 = rt_dax.observe_epoch(0, 250, 76, true);
    let latch_76 = step_dax_halt_latch(latch_77, dec_76, 76, true);
    let dec_75 = rt_dax.observe_epoch(0, 250, 75, true);
    let latch_75 = step_dax_halt_latch(latch_76, dec_75, 75, true);
    let dec_74 = rt_dax.observe_epoch(0, 250, 74, true);
    let latch_74 = step_dax_halt_latch(latch_75, dec_74, 74, true);
    let dec_73_bad = rt_dax.observe_epoch(0, 250, 73, false);
    let latch_73_bad = step_dax_halt_latch(latch_74, dec_73_bad, 73, false);
    let dec_73_ok = rt_dax.observe_epoch(0, 250, 73, true);
    let latch_73_ok = step_dax_halt_latch(latch_73_bad, dec_73_ok, 73, true);
    let dec_71_ok = rt_dax.observe_epoch(0, 250, 71, true);
    let latch_71_ok = step_dax_halt_latch(latch_73_ok, dec_71_ok, 71, true);
    let halt_hyst_ok = GLM53_DAX_HALT_RESUME_MAX_TEMP_C == 73
        && GLM53_DAX_MID_STEP_COOL_MAX_ITERS == 240
        && still_hot.mode == DaxThrottleMode::ThermalHalt
        && latch_77
        && latch_76
        && latch_75
        && latch_74
        && latch_73_bad
        && !latch_73_ok
        && !latch_71_ok
        && dax_thermal_halt_should_stay_halted(dec_76, 76, true)
        && dax_thermal_halt_should_stay_halted(dec_75, 75, true)
        && dax_thermal_halt_should_stay_halted(dec_74, 74, true)
        && dax_thermal_halt_should_stay_halted(dec_73_bad, 73, false)
        && !dax_thermal_halt_should_stay_halted(dec_73_ok, 73, true)
        && dec_73_ok.mode == DaxThrottleMode::ThermalThrottled
        && effective_dax_decision_for_temp(dec_73_ok, 73).allowed_cold_experts == 4
        && effective_dax_pace_delay_us(dec_73_ok, 73) == 0
        && dec_71_ok.mode == DaxThrottleMode::Nominal
        && dec_71_ok.allowed_cold_experts >= 10;
    fold_trace(
        &mut trace,
        ((if latch_74 { 1u64 } else { 0 }) << 8) | (if !latch_73_ok { 1u64 } else { 0 }),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        halt_hyst_ok,
        "ThermalHalt hysteresis holds latched through 76/75/74C and media fault, resuming cleanly at <=73C",
        || {
            format!(
                "l77={latch_77} l76={latch_76} l75={latch_75} l74={latch_74} l73_bad={latch_73_bad} l73_ok={latch_73_ok} l71_ok={latch_71_ok}"
            )
        },
    )?;
    checks += 1;

    let mut cool_dax = DaxThermalThrottle::new(rt_dax_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "cool_dax new", e))?;
    let init_halt = cool_dax.observe_epoch(1_000_000, 100, 77, true);
    let seq_cool = [(77, true), (76, true), (75, true), (74, true), (73, true)];
    let mut seq_idx = 0usize;
    let mut sleeps_seen = Vec::new();
    let cool_res = run_mid_step_thermal_cooldown_with(
        &mut cool_dax,
        init_halt,
        77,
        true,
        16,
        |sleep_us| {
            sleeps_seen.push(sleep_us);
            let out = seq_cool[seq_idx.min(seq_cool.len() - 1)];
            seq_idx = seq_idx.saturating_add(1);
            out
        },
    );
    let cool_ok = match cool_res {
        Ok((dec, tc, mok, iters)) => {
            dec.mode == DaxThrottleMode::ThermalThrottled
                && dec.allowed_cold_experts == 4
                && tc == 73
                && mok
                && iters == 5
                && sleeps_seen.len() == 5
                && sleeps_seen
                    .iter()
                    .all(|&s| s == GLM53_DAX_HALT_POLL_DEFAULT_US)
        }
        Err(_) => false,
    };

    let init_fault = cool_dax.observe_epoch(0, 250, 70, false);
    let mut fault_polls = 0usize;
    let fault_immediate_err = run_mid_step_thermal_cooldown_with(
        &mut cool_dax,
        init_fault,
        70,
        false,
        8,
        |_| {
            fault_polls = fault_polls.saturating_add(1);
            (70, true)
        },
    )
    .is_err()
        && fault_polls == 0;

    let init_halt2 = cool_dax.observe_epoch(1_000_000, 100, 77, true);
    let mut mid_fault_polls = 0usize;
    let mid_fault_err = run_mid_step_thermal_cooldown_with(
        &mut cool_dax,
        init_halt2,
        77,
        true,
        8,
        |_| {
            mid_fault_polls = mid_fault_polls.saturating_add(1);
            if mid_fault_polls == 1 {
                (75, true)
            } else {
                (73, false)
            }
        },
    )
    .is_err()
        && mid_fault_polls == 2;

    let init_halt3 = cool_dax.observe_epoch(1_000_000, 100, 77, true);
    let mut stuck_polls = 0usize;
    let timeout_err = run_mid_step_thermal_cooldown_with(
        &mut cool_dax,
        init_halt3,
        77,
        true,
        4,
        |_| {
            stuck_polls = stuck_polls.saturating_add(1);
            (75, true)
        },
    )
    .is_err()
        && stuck_polls == 4;

    let mid_step_ok = cool_ok && fault_immediate_err && mid_fault_err && timeout_err;
    fold_trace(
        &mut trace,
        ((sleeps_seen.len() as u64) << 16)
            | ((mid_fault_polls as u64) << 8)
            | (stuck_polls as u64),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        mid_step_ok,
        "Mid-step cool-wait recovers in-place at <=73C without aborting KV while immediately aborting on !media_all_ok or bounded timeout",
        || {
            format!(
                "cool_ok={cool_ok} sleeps={sleeps_seen:?} fault_imm={fault_immediate_err} (polls={fault_polls}) mid_fault={mid_fault_err} (polls={mid_fault_polls}) timeout={timeout_err} (polls={stuck_polls})"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    report.checks_passed += run_static_invariants_once()?;

    let ticks = cfg.ticks.max(32);
    let mut first_seed_hash: Option<(u64, u64)> = None;
    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let (c1, h1) = run_vcache_and_dax_throttle_dst(seed, ticks)?;
        let (c2, h2) = run_kda_mtp_rollback_dst(seed, ticks)?;
        let (c3, h3) = run_kpool_and_indexer_handoff_dst(seed, ticks)?;
        let (c4, h4) = run_hxh_manifest_dst(seed)?;
        let (c5, h5) = run_imc_promoe_and_spec_governor_dst(seed, ticks)?;
        let (c6, h6) = run_disjoint_placement_dst(seed)?;
        let (c7, h7) = run_cold_vs_radix_determinism_dst(seed)?;
        let c8 = run_budget_fuzz_dst(seed)?;
        let mut h = 0u64;
        fold_trace(&mut h, h1);
        fold_trace(&mut h, h2);
        fold_trace(&mut h, h3);
        fold_trace(&mut h, h4);
        fold_trace(&mut h, h5);
        fold_trace(&mut h, h6);
        fold_trace(&mut h, h7);
        Ok((seed, c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8, h))
    })?;
    for (seed, checks, h) in per_seed {
        if first_seed_hash.is_none() {
            first_seed_hash = Some((seed, h));
        }
        report.seeds_run += 1;
        report.ticks_total += ticks * 4;
        report.checks_passed += checks;
    }

    if let Some((seed0, exp_hash)) = first_seed_hash {
        let (_, r1) = run_vcache_and_dax_throttle_dst(seed0, ticks)?;
        let (_, r2) = run_kda_mtp_rollback_dst(seed0, ticks)?;
        let (_, r3) = run_kpool_and_indexer_handoff_dst(seed0, ticks)?;
        let (_, r4) = run_hxh_manifest_dst(seed0)?;
        let (_, r5) = run_imc_promoe_and_spec_governor_dst(seed0, ticks)?;
        let (_, r6) = run_disjoint_placement_dst(seed0)?;
        let (_, r7) = run_cold_vs_radix_determinism_dst(seed0)?;
        let mut replay = 0u64;
        fold_trace(&mut replay, r1);
        fold_trace(&mut replay, r2);
        fold_trace(&mut replay, r3);
        fold_trace(&mut replay, r4);
        fold_trace(&mut replay, r5);
        fold_trace(&mut replay, r6);
        fold_trace(&mut replay, r7);
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed0,
            0,
            replay == exp_hash,
            "glm53_dst deterministic replay hash matches bit-exact",
            || format!("replay=0x{replay:016x} exp=0x{exp_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
