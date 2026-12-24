use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use ti_dsv41::config::{
    BackingStoragePolicy, Dsv41CachePriorMode, Dsv41Config, Dsv41RuntimeConfig,
    DEFAULT_PMEM0_WEIGHT, DEFAULT_VCACHE_HYSTERESIS, DEFAULT_VCACHE_WARMUP_HYSTERESIS,
    DEFAULT_VCACHE_WARMUP_MAX_SWAPS, DEFAULT_VCACHE_WARMUP_STEPS, DSV41_VRAM_HARD_CAP_MAX_MIB,
    DSV41_VRAM_HARD_CAP_MIN_MIB, HARD_OPTANE_MAX_GB_S, MAX_VCACHE_HYSTERESIS,
    MAX_VCACHE_WARMUP_STEPS, MIN_VCACHE_HYSTERESIS,
};
use ti_dsv41::cpu_iq::repack_r4::{
    build_r4_prewarm_vram_mask, choose_thp_slab_cap, compute_post_dspark_r4_budget_plan,
    compute_post_dspark_r4_budget_plan_for_backing, compute_r4_budget_plan, dspark_r4_block_bytes,
    effective_arena_excl, effective_pre_dspark_zone_a_avail_mib,
    estimate_dspark_r4_reserve_mib_from_file_bytes,
    estimate_dspark_r4_reserve_mib_from_gguf_path, estimate_dspark_r4_reserve_mib_from_shapes,
    has_idle_repack_work, is_h1_full_r4_coverage, parse_node0_meminfo_bytes,
    parse_proc_meminfo_avail_bytes, run_one_idle_repack_chunk,
    should_recycle_r4_on_vcache_promote, should_use_inclusive_r4_prewarm,
    should_use_inclusive_r4_prewarm_with_excl, OptaneDaxPacer, R4BudgetInput, R4ExpertCache,
    R4IdlePauseGuard, RawLayerDesc, RawLayerSlices, BLOCK_DSPARK_IQ2_XXS_R4_BYTES,
    BLOCK_DSPARK_MXFP4_R4_BYTES, BLOCK_DSPARK_Q2_K_R4_BYTES, DEFAULT_DAX_R4_COLD_STEP_CAP,
    DEFAULT_DAX_R4_COLD_WINDOW_EPOCHS, DEFAULT_DSPARK_R4_HEADROOM_MIB, DEFAULT_R4_DAX_CAP_MIB,
    DEFAULT_R4_DSPARK_IQ2XXS_RESERVE_MIB, DEFAULT_R4_DSPARK_Q2K_RESERVE_MIB,
    DEFAULT_R4_DSPARK_RESERVE_MIB, DEFAULT_R4_EVICT_COOLDOWN_EPOCHS,
    DEFAULT_R4_EVICT_MIN_AGE_EPOCHS, DEFAULT_R4_MAX_MIB, DEFAULT_R4_ZONE_A_RESERVE_MIB,
};
use ti_dsv41::cpu_iq::Dsv41CpuPool;
use ti_dsv41::dspark::{
    DsparkConfidenceScheduler, LiveVerifyCostTracker, TargetEntropyGate,
    DSPARK_HYBRID_TARGET_R4_MAX_MIB, DSPARK_LOGIT_COMPACT_CAP,
};
use ti_dsv41::kv::DSV41_MAX_SPEC_M;
use ti_dsv41::moe::{
    choose_dax_down_stripe_count, choose_stage1_schedule, dax_down_stripe_range,
    expert_quant_support, rank_r4_prewarm_candidates, rank_r4_prewarm_candidates_ext,
    CpuMoeExperts, OwnedCpuMoe, Stage1Schedule, MAX_DAX_DOWN_STRIPES,
};
use ti_server::dsv41_runner::{
    apply_h1_full_r4_entropy_gate, h1_full_r4_low_roi_cooldown_cap, h1_full_r4_verify_cost_model,
};
use ti_dsv41::profile::{load_expert_profile, rank_layer_experts, save_expert_profile};
use ti_dsv41::ptx::audit_ptx_sm75;
use ti_dsv41::runtime::{
    allow_decode_mt_pcie_split, choose_prefill_pcie_take, effective_dsv41_thermal_pace_us,
    rerank_dsv41_cache_prior, rerank_dsv41_cache_prior_into, DSV41_THERMAL_PACE_ACTIVE_TEMP_C,
    DSV41_THERMAL_PACE_HARD_TEMP_C, DSV41_THERMAL_PACE_MIN_BW_MB_S,
};
use ti_moe::dax_throttle::{
    DaxThermalThrottle, DaxThrottleConfig, DaxThrottleMode, DaxThrottleState,
};
use ti_dsv41::vcache::{
    build_unpinned_profile, compute_dynamic_floor_slots, compute_global_slot_allocation,
    compute_pinned_hot_allocation, effective_hysteresis, effective_r4_pin_cap_bytes,
    effective_vcache_step_policy, effective_vcache_warmup_max_swaps, plan_prefill_hot_promotions,
    recommended_prefill_promote_budget, should_protect_warm_decode_from_prefill_scan,
    vcache_policy_touch_scan, Dsv41Vcache, VcacheMode, VcachePolicy, VcachePolicyConfig,
    DSV41_VRAM_HARD_CAP_BYTES, R4_PIN_MEMLOCK_HEADROOM_BYTES,
};
use ti_format::gguf::{parse_mountinfo_is_dax, GgmlType, GgufModel, GGUF_MAGIC};
use crate::diff_dsv41::{check_moe_r4_vs_raw_with_tie_slack, inward_align_4k_range, MoeRawWeights};
use crate::harness::{check_invariant, SimFailure, SimRng, TempFileGuard};
use super::spec_suffix_dspark::assert_verify_cost_model_invariants;
use super::{write_gguf_str, SUITE};

pub(super) fn run_profile_and_ptx_dst(seed: u64, run_io: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_profile_and_ptx_audit";
    let mut rng = SimRng::new(seed ^ 0x9780_0006);
    let mut checks = 0u64;

    let ok_ptx = ".version 8.0\n.target sm_75\n.address_size 64\nld.global.f32 %f1, [%rd1];\n";
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        audit_ptx_sm75(ok_ptx).is_ok(),
        "audit_ptx_sm75 accepts valid sm_75 PTX",
        || "rejected valid sm_75 PTX".to_string(),
    )?;
    for (i, bad) in [
        ".target sm_80\n",
        ".target sm_75\ncp.async.ca.shared.global [%r1], [%rd1], 16;\n",
        ".target sm_75\nmov.bf16 %rs1, %rs2;\n",
        ".target sm_75\nmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n",
    ]
    .iter()
    .enumerate()
    {
        check_invariant(
            SUITE,
            scenario,
            seed,
            (i + 1) as u64,
            audit_ptx_sm75(bad).is_err(),
            "audit_ptx_sm75 rejects forbidden sm_80 / Ampere opcodes",
            || format!("accepted forbidden PTX: {bad}"),
        )?;
    }
    checks += 5;

    let nl = 8usize;
    let ne = 64usize;
    let mut counts = vec![0u64; nl * ne];
    let l0_a = rng.next_usize(ne);
    let l0_b = (l0_a + 1) % ne;
    let lo_tie = l0_a.min(l0_b);
    let hi_tie = l0_a.max(l0_b);
    let top_eid = (l0_a + 2) % ne;
    counts[lo_tie] = 500;
    counts[hi_tie] = 500;
    counts[top_eid] = 1200;
    counts[(nl - 1) * ne + (ne - 1)] = 42;

    let ranked0 = rank_layer_experts(&counts, 0, ne);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        ranked0[0] == top_eid && ranked0[1] == lo_tie && ranked0[2] == hi_tie,
        "rank_layer_experts deterministic count-desc and eid-asc tie-break",
        || format!("top3={:?} expected=[{top_eid},{lo_tie},{hi_tie}]", &ranked0[..3]),
    )?;
    checks += 1;

    if run_io {
        let guard = TempFileGuard::new("dsv41_prof", seed, "bin");
        save_expert_profile(guard.path(), nl, ne, &counts).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "save_expert_profile", e)
        })?;
        let loaded = load_expert_profile(guard.path(), nl, ne).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "load_expert_profile", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            loaded == counts
                && load_expert_profile(guard.path(), nl + 1, ne).is_err()
                && load_expert_profile(guard.path(), nl, ne + 1).is_err(),
            "TIEXPROF save/load roundtrip and dimension mismatch rejection",
            || "profile mismatch".to_string(),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn build_synthetic_moe_gguf(
    guard: &TempFileGuard,
    seed: u64,
    d: usize,
    ff: usize,
    n_exp: usize,
) -> Result<(Dsv41Config, Vec<u8>, Vec<u8>, Vec<u8>), SimFailure> {
    let mut rng = SimRng::new(seed ^ 0x40E0_0007);
    let gate_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let up_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let down_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();

    let mut g_all = vec![0u8; n_exp * ff * gate_rb];
    let mut u_all = vec![0u8; n_exp * ff * up_rb];
    let mut d_all = vec![0u8; n_exp * d * down_rb];

    for (i, b) in g_all.iter_mut().enumerate() {
        *b = if i % 66 < 2 {
            [0x00, 0x3a][i % 66]
        } else {
            rng.next_u8()
        };
    }
    for (i, b) in u_all.iter_mut().enumerate() {
        *b = if i % 74 < 2 {
            [0x00, 0x3b][i % 74]
        } else {
            rng.next_u8()
        };
    }
    for (i, b) in d_all.iter_mut().enumerate() {
        let rem = i % 56;
        *b = if rem >= 48 && (rem & 1) == 1 {
            0x3c
        } else {
            rng.next_u8()
        };
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());

    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 3] = [
        ("blk.0.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XXS as u32, &g_all),
        ("blk.0.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XS as u32, &u_all),
        ("blk.0.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], GgmlType::IQ1_M as u32, &d_all),
    ];
    let mut offsets = [0usize; 3];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }

    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }

    let mut f = std::fs::File::create(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, "moe_r4_residency_dst", seed, 0, "create synthetic moe gguf", e.to_string())
    })?;
    f.write_all(&buf).map_err(|e| {
        SimFailure::new(SUITE, "moe_r4_residency_dst", seed, 0, "write synthetic moe gguf", e.to_string())
    })?;

    Ok((
        Dsv41Config {
            block_count: 1,
            n_embd: d,
            context_length: 4096,
            n_head: 8,
            n_head_kv: 1,
            n_embd_head_k: 64,
            n_embd_head_v: 64,
            n_rot: 64,
            n_lora_q: 128,
            o_lora_rank: 128,
            o_group_count: 2,
            sliding_window: 128,
            n_expert: n_exp,
            n_expert_used: 6,
            n_expert_shared: 1,
            n_ff_exp: ff,
            expert_gating_func: 4,
            expert_weights_scale: 1.5,
            expert_weights_norm: true,
            swiglu_clamp_exp: vec![7.0],
            swiglu_clamp_shexp: vec![7.0],
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            rope_orig_ctx: 4096,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            rms_eps: 1e-6,
            indexer_head_count: 8,
            indexer_key_length: 64,
            indexer_top_k: 64,
            compress_ratios: vec![0; 4],
            compress_rope_freq_base: 10000.0,
            kv_src: vec![-1],
            topk_src: vec![-1],
            cand_src: 0,
            cand_topk_blocks: 64,
            cand_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            hc_eps: 1e-6,
            ple_layers: vec![],
            ple_ngram_size: 4,
            ple_heads_per_ngram: 2,
            ple_head_dim: 256,
            ple_n_heads: 6,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            engram_pad_token_id: 0,
            engram_token_map: vec![],
        },
        g_all,
        u_all,
        d_all,
    ))
}

pub(super) fn run_moe_r4_residency_and_async_dst(
    seed: u64,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "moe_r4_residency_hit_gate_and_async";
    let d = 512usize;
    let ff = 512usize;
    let n_exp = 6usize;
    let guard = TempFileGuard::new("dsv41_moe", seed, "gguf");
    let (cfg, g_all, u_all, d_all) = build_synthetic_moe_gguf(&guard, seed, d, ff, n_exp)?;
    let weights = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_all,
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_all,
        down_ty: GgmlType::IQ1_M,
        down_all: &d_all,
        clamp: 7.0,
    };
    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "open synthetic moe gguf", e.to_string())
    })?;

    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "CpuMoeExperts::from_gguf raw", e.to_string())
    })?;
    moe_raw.set_use_r4(false);

    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "CpuMoeExperts::from_gguf r4", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    moe_r4.set_r4_limits(usize::MAX, 1, 8);

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DEFAULT_R4_MAX_MIB >= 12_288
            && DEFAULT_R4_MAX_MIB <= 32_768
            && DEFAULT_R4_MAX_MIB % 1024 == 0
            && moe_r4.r4_repacked_experts() == 0
            && moe_r4.r4_arena_bytes() == 0,
        "DEFAULT_R4_MAX_MIB in 12..32 GiB GiB-aligned and lazy zero-startup allocation",
        || {
            format!(
                "default_mib={DEFAULT_R4_MAX_MIB} repacked={} arena={}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_arena_bytes()
            )
        },
    )?;

    let mut rng = SimRng::new(seed ^ 0x40E0_1111);
    let cur1: Vec<f32> = (0..d).map(|_| rng.signed_f32(1.4)).collect();
    let job0 = vec![(0usize, vec![(0usize, 0.75f32)])];
    let mut out_raw = vec![0.0f32; d];
    let mut out_r4 = vec![0.0f32; d];

    moe_raw.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_raw, pool);
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, pool);
    let exp_bytes = moe_r4.r4_arena_bytes();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        moe_r4.r4_repacked_experts() == 1
            && exp_bytes > 0
            && moe_r4.r4_expert_bytes(0) == Some(exp_bytes),
        "first expert repack populates exact single-expert arena size",
        || {
            format!(
                "repacked={} exp_bytes={exp_bytes} queried={:?}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_expert_bytes(0)
            )
        },
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        1,
        "M=1 raw vs R4 MoE parity",
        &weights,
        &cur1,
        1,
        &job0,
        &out_r4,
        &out_raw,
        1e-4,
        1e-4,
    )?;

    let budget = exp_bytes * 2;
    moe_r4.set_r4_limits(budget, 2, 8);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        moe_r4.r4_budget_bytes() == budget && moe_r4.r4_repacked_experts() == 0,
        "set_r4_limits resets cache with exact byte budget",
        || format!("budget={} got={}", budget, moe_r4.r4_budget_bytes()),
    )?;

    let cur12: Vec<f32> = (0..12 * d).map(|_| rng.signed_f32(0.9)).collect();
    let cold_pf_jobs = vec![(0usize, (0..12).map(|t| (t, 0.25f32)).collect())];
    let mut out_raw_pf = vec![0.0f32; 12 * d];
    let mut out_r4_pf = vec![0.0f32; 12 * d];
    moe_raw.eval_cpu_jobs(0, &cur12, 12, &cold_pf_jobs, 7.0, &mut out_raw_pf, pool);
    moe_r4.eval_cpu_jobs(0, &cur12, 12, &cold_pf_jobs, 7.0, &mut out_r4_pf, pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        moe_r4.r4_repacked_experts() == 0
            && moe_r4.r4_slot_hits(0, 0) == 0
            && moe_r4.r4_hit_stats() == (0, 1, 0)
            && out_raw_pf == out_r4_pf,
        "cold prefill nt=12 > max_repack_nt=8 skips repack, does not pollute hits, and matches raw bit-exact",
        || {
            format!(
                "repacked={} hits0={} stats={:?}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_slot_hits(0, 0),
                moe_r4.r4_hit_stats()
            )
        },
    )?;

    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        moe_r4.r4_repacked_experts() == 0 && moe_r4.r4_arena_bytes() == 0,
        "first M=1 touch below min_hits=2 stays raw",
        || format!("repacked={}", moe_r4.r4_repacked_experts()),
    )?;

    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        moe_r4.r4_repacked_experts() == 1 && moe_r4.r4_arena_bytes() == exp_bytes,
        "second M=1 touch crosses min_hits=2 and repacks expert 0",
        || format!("repacked={} arena={}", moe_r4.r4_repacked_experts(), moe_r4.r4_arena_bytes()),
    )?;

    let prefill_jobs: Vec<(usize, Vec<(usize, f32)>)> = (0..n_exp)
        .map(|e| (e, vec![(e * 2, 0.4f32), (e * 2 + 1, 0.3f32)]))
        .collect();
    let mut out_raw12 = vec![0.0f32; 12 * d];
    let mut out_r4_12 = vec![0.0f32; 12 * d];
    moe_raw.eval_cpu_jobs(0, &cur12, 12, &prefill_jobs, 7.0, &mut out_raw12, pool);
    moe_r4.eval_cpu_jobs(0, &cur12, 12, &prefill_jobs, 7.0, &mut out_r4_12, pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        moe_r4.r4_repacked_experts() == 1 && moe_r4.r4_slot_hits(0, 1) == 0,
        "warm prefill nt=12 uses existing R4 expert 0 without repacking or polluting cold hits",
        || {
            format!(
                "repacked={} slot_hits1={}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_slot_hits(0, 1)
            )
        },
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        5,
        "warm prefill nt=12 mixed raw+R4 parity",
        &weights,
        &cur12,
        12,
        &prefill_jobs,
        &out_r4_12,
        &out_raw12,
        1e-4,
        1e-4,
    )?;

    let jobs_m3 = vec![
        (1usize, vec![(0usize, 0.5f32), (1usize, 0.3f32)]),
        (2usize, vec![(2usize, 0.6f32)]),
    ];
    let mut out_raw3 = vec![0.0f32; 3 * d];
    let mut out_r4_3 = vec![0.0f32; 3 * d];
    moe_raw.eval_cpu_jobs(0, &cur12[..3 * d], 3, &jobs_m3, 7.0, &mut out_raw3, pool);
    moe_r4.eval_cpu_jobs(0, &cur12[..3 * d], 3, &jobs_m3, 7.0, &mut out_r4_3, pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        moe_r4.r4_repacked_experts() == 2 && moe_r4.r4_arena_bytes() == budget,
        "M>=2 expert repacks immediately while M=1 tail stays cold",
        || format!("repacked={} arena={}", moe_r4.r4_repacked_experts(), moe_r4.r4_arena_bytes()),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        6,
        "batched M=3 mixed raw+R4 parity",
        &weights,
        &cur12[..3 * d],
        3,
        &jobs_m3,
        &out_r4_3,
        &out_raw3,
        1e-4,
        1e-4,
    )?;

    let mixed_jobs = vec![
        (0usize, vec![(0usize, 0.35f32)]),
        (1usize, vec![(0usize, 0.40f32)]),
        (2usize, vec![(0usize, 0.25f32)]),
    ];
    moe_raw.eval_cpu_jobs(0, &cur1, 1, &mixed_jobs, 7.0, &mut out_raw, pool);
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &mixed_jobs, 7.0, &mut out_r4, pool);
    let mut out_r4_bg = vec![0.0f32; d];
    moe_r4.eval_cpu_jobs_bg_sync(0, &cur1, 1, &mixed_jobs, 7.0, &mut out_r4_bg, pool);
    let (_hits, _cold, bud_raw) = moe_r4.r4_hit_stats();
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        moe_r4.r4_repacked_experts() == 2 && moe_r4.r4_arena_bytes() <= budget && bud_raw >= 2,
        "budget cap never exceeded and overflow falls back to raw in both fg and bg",
        || format!("repacked={} arena={} bud_raw={bud_raw}", moe_r4.r4_repacked_experts(), moe_r4.r4_arena_bytes()),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        7,
        "mixed R4+budget-fallback parity",
        &weights,
        &cur1,
        1,
        &mixed_jobs,
        &out_r4,
        &out_raw,
        1e-4,
        1e-4,
    )?;
    for i in 0..d {
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            out_r4[i].to_bits() == out_r4_bg[i].to_bits(),
            "budget-fallback bg matches fg bit-exact",
            || format!("i={i} fg={} bg={}", out_r4[i], out_r4_bg[i]),
        )?;
    }

    moe_r4.set_r4_limits_mode(16 * 1024 * 1024, 2, 8, true);
    moe_raw.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_raw, pool);
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        moe_r4.r4_repacked_experts() == 0,
        "async mode first touch stays cold",
        || format!("repacked={}", moe_r4.r4_repacked_experts()),
    )?;
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, pool);
    let idle_ok = moe_r4.wait_r4_repack_idle(Duration::from_secs(3));
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        idle_ok && moe_r4.r4_repacked_experts() >= 1,
        "async idle pool worker finishes R4 repack within timeout",
        || format!("idle_ok={idle_ok} repacked={}", moe_r4.r4_repacked_experts()),
    )?;
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, pool);
    let (hits_after, _, _) = moe_r4.r4_hit_stats();
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        hits_after >= 1,
        "post-async-repack hit served from R4",
        || format!("hits_after={hits_after}"),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        10,
        "post-async-repack R4 parity",
        &weights,
        &cur1,
        1,
        &job0,
        &out_r4,
        &out_raw,
        1e-4,
        1e-4,
    )?;

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(13)
}

pub(super) fn run_r4_expert_cache_concurrent_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "r4_expert_cache_lazy_concurrent_eager_bounded";
    let mut rng = SimRng::new(seed ^ 0x4C4C_0007);
    let d = 512usize;
    let ff = 256usize;
    let n_exp = 8usize;
    let g_rb = GgmlType::IQ1_M.nbytes(d).unwrap();
    let u_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let d_rb = GgmlType::IQ2_XS.nbytes(ff).unwrap();

    let mut g_all = vec![0u8; n_exp * ff * g_rb];
    let mut u_all = vec![0u8; n_exp * ff * u_rb];
    let mut d_all = vec![0u8; n_exp * d * d_rb];
    rng.fill_bytes(&mut g_all);
    rng.fill_bytes(&mut u_all);
    rng.fill_bytes(&mut d_all);
    for blk in g_all.chunks_exact_mut(56) {
        for s in 0..4 {
            blk[48 + s * 2 + 1] = (blk[48 + s * 2 + 1] & 0x0f) | 0x20;
        }
    }
    for blk in u_all.chunks_exact_mut(66) {
        blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }
    for blk in d_all.chunks_exact_mut(74) {
        blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }

    let slices = RawLayerSlices {
        gate: &g_all,
        gate_ty: GgmlType::IQ1_M,
        gate_mat_bytes: ff * g_rb,
        up: &u_all,
        up_ty: GgmlType::IQ2_XXS,
        up_mat_bytes: ff * u_rb,
        down: &d_all,
        down_ty: GgmlType::IQ2_XS,
        down_mat_bytes: d * d_rb,
    };

    let cache = Arc::new(R4ExpertCache::new(1, n_exp, d, ff));
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        cache.arena_bytes() == 0 && cache.repacked_experts() == 0,
        "fresh R4ExpertCache starts empty",
        || format!("bytes={} repacked={}", cache.arena_bytes(), cache.repacked_experts()),
    )?;

    let results: Vec<Result<Vec<(usize, usize, usize)>, String>> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let sl = slices;
            hs.push(s.spawn(move || {
                let mut ptrs = Vec::with_capacity(4);
                for eid in 0..4 {
                    ptrs.push(c.get_or_repack_checked(0, eid, &sl)?);
                }
                Ok(ptrs)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let first = results[0].as_ref().map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "concurrent get_or_repack_checked", e.clone())
    })?;
    for (tid, r) in results.iter().enumerate().skip(1) {
        let got = r.as_ref().map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 1, "concurrent get_or_repack_checked", e.clone())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            got == first,
            "all concurrent threads observe identical R4 pointers",
            || format!("tid={tid} got={got:?} first={first:?}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        cache.repacked_experts() == 4
            && cache.arena_bytes() > 0
            && (4..n_exp).all(|e| !cache.is_ready(0, e)),
        "lazy concurrent repack populates only touched experts",
        || format!("repacked={} bytes={}", cache.repacked_experts(), cache.arena_bytes()),
    )?;

    cache
        .repack_all_eager_checked(&[slices])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "repack_all_eager_checked", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        cache.repacked_experts() == n_exp && (0..n_exp).all(|e| cache.is_ready(0, e)),
        "eager repack populates all experts",
        || format!("repacked={}", cache.repacked_experts()),
    )?;

    let exp_bytes = cache.expert_r4_bytes_checked(&slices).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 4, "expert_r4_bytes_checked", "None".to_string())
    })?;
    let cap3 = exp_bytes * 3;
    let bounded = Arc::new(R4ExpertCache::with_limits(1, n_exp, d, ff, cap3, 1, 8));
    std::thread::scope(|s| {
        for tid in 0..8usize {
            let c = Arc::clone(&bounded);
            let sl = slices;
            s.spawn(move || {
                for step in 0..n_exp {
                    let eid = (tid + step) % n_exp;
                    let _ = c.try_get_or_repack_checked(0, eid, &sl);
                }
            });
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        bounded.repacked_experts() == 3 && bounded.arena_bytes() <= cap3,
        "bounded concurrent R4ExpertCache enforces exact 3-expert byte cap",
        || format!("repacked={} arena={} cap3={cap3}", bounded.repacked_experts(), bounded.arena_bytes()),
    )?;

    Ok(6)
}

fn effective_hybrid_r4_max_mib(cfg: &Dsv41RuntimeConfig) -> usize {
    if cfg.cpu_r4 && !cfg.r4_eager && cfg.r4_max_mib == DEFAULT_R4_MAX_MIB {
        DSPARK_HYBRID_TARGET_R4_MAX_MIB
    } else {
        cfg.r4_max_mib
    }
}

pub(super) fn run_dsv41_cold_verify_pure(
    seed: u64,
    run_io: bool,
) -> Result<(u64, Option<SimRng>), SimFailure> {
    let scenario = "dsv41_cold_verify_and_r4_ram_safety_dst";
    let mut rng = SimRng::new(seed ^ 0x5210_000B);
    let mut checks = 0u64;

    for (ri, init_sched) in [
        DsparkConfidenceScheduler::regime_a(),
        DsparkConfidenceScheduler::regime_b(),
    ]
    .into_iter()
    .enumerate()
    {
        let mut sched = init_sched;
        sched.cost_model.observe_ms(1, 34.0 + rng.next_f32() * 4.0);
        for spike_step in 0..16u64 {
            let vm = 2 + (spike_step as usize % (DSV41_MAX_SPEC_M - 1));
            let spike_ms = match spike_step % 5 {
                0 => 521.0,
                1 => 1250.0,
                2 => f32::NAN,
                3 => f32::INFINITY,
                _ => -15.0,
            };
            sched.observe_step(
                if spike_step % 4 == 0 { f32::NAN } else { 9.0 },
                vm,
                spike_ms,
                &[0.85, 0.80, 0.75],
                0,
            );
            assert_verify_cost_model_invariants(
                scenario,
                seed,
                (ri as u64) * 100 + spike_step,
                &sched.cost_model,
                true,
            )?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                (ri as u64) * 100 + spike_step,
                sched.draft_ms.is_finite()
                    && sched.draft_ms > 0.0
                    && sched.conf_calib.is_finite()
                    && (0.60..=1.15).contains(&sched.conf_calib),
                "DsparkConfidenceScheduler draft_ms and conf_calib stay finite and bounded under 521ms/NaN/Inf spikes",
                || format!("ri={ri} draft_ms={} calib={}", sched.draft_ms, sched.conf_calib),
            )?;
        }

        let hi_confs = [0.95f32, 0.92, 0.90, 0.88, 0.85];
        let (k_after_spikes, sp_after_spikes) = sched.select_post_draft_k(&hi_confs);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (ri as u64) * 100 + 20,
            k_after_spikes >= 1 && sp_after_spikes.is_finite() && sp_after_spikes > 0.0,
            "521ms cold-verify spikes never permanently deadlock select_post_draft_k at k=0",
            || format!("ri={ri} k={k_after_spikes} sp={sp_after_spikes}"),
        )?;

        let warm_t1 = 33.8f32;
        for wstep in 0..48u64 {
            sched.cost_model.observe_ms(1, warm_t1);
            let m = 2 + (wstep as usize % 4);
            let warm_ms = warm_t1 * (1.0 + 0.28 * (m - 1) as f32);
            sched.observe_step(8.5, m, warm_ms, &[0.92, 0.90, 0.88, 0.85], 4);
        }
        assert_verify_cost_model_invariants(
            scenario,
            seed,
            (ri as u64) * 100 + 70,
            &sched.cost_model,
            true,
        )?;
        let (k_recovered, sp_recovered) = sched.select_post_draft_k(&hi_confs);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (ri as u64) * 100 + 70,
            k_recovered >= 3 && sp_recovered >= 1.25,
            "warm verify observations recover VerifyCostModel and restore K>=3 post-draft selection",
            || format!("ri={ri} k_rec={k_recovered} sp_rec={sp_recovered}"),
        )?;
        checks += 3;
    }

    let mut gate = TargetEntropyGate::default();
    gate.high_entropy_nats = 2.60;
    gate.wake_entropy_nats = 1.05;
    gate.base_cooldown_steps = 2;
    gate.max_cooldown_steps = 8;
    for t in 0..5usize {
        gate.trigger_low_roi_cooldown();
        let exp_cd = (2usize << t.min(3)).min(8);
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + t as u64,
            gate.cooldown_remaining == exp_cd && !gate.allow_dspark(),
            "TargetEntropyGate exponential low-ROI cooldown caps at max_cooldown_steps",
            || format!("t={t} cd={} exp={exp_cd}", gate.cooldown_remaining),
        )?;
    }
    let mut woke_step = None;
    for s in 1..=gate.max_cooldown_steps {
        gate.observe_target_entropy(0.25);
        if gate.allow_dspark() {
            woke_step = Some(s);
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        210,
        woke_step.map_or(false, |s| s <= gate.max_cooldown_steps)
            && gate.cooldown_remaining == 0
            && gate.consecutive_triggers == 0,
        "TargetEntropyGate recovers cleanly from max cooldown without permanent 0-verify deadlock",
        || {
            format!(
                "woke={woke_step:?} cd={} triggers={}",
                gate.cooldown_remaining, gate.consecutive_triggers
            )
        },
    )?;
    checks += 2;

    let def_cfg = Dsv41RuntimeConfig::default();
    let empty_parsed = Dsv41RuntimeConfig::parse_from(|_| None).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 300, "parse_from empty", e)
    })?;
    let det_parsed = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DETERMINISTIC" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 301, "parse_from deterministic", e))?;
    let custom_r4 = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_MAX_MIB" => Some("6144".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 302, "parse_from custom r4", e))?;
    let eager_r4 = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_EAGER" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 303, "parse_from eager r4", e))?;
    let no_r4 = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_CPU_R4" => Some("0".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 304, "parse_from cpu_r4=0", e))?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        305,
        DEFAULT_R4_MAX_MIB == 12_288
            && def_cfg.r4_max_mib == 12_288
            && def_cfg.r4_prewarm_mib == 0
            && def_cfg.r4_bg_prewarm_mib == 0
            && def_cfg.cpu_r4
            && !def_cfg.r4_eager
            && def_cfg.r4_async
            && empty_parsed == def_cfg
            && !det_parsed.r4_async
            && det_parsed.r4_prewarm_mib == 0
            && det_parsed.r4_bg_prewarm_mib == 0,
        "DEFAULT_R4_MAX_MIB=12288 and r4_prewarm_mib==0 default RAM-safety invariants",
        || {
            format!(
                "default_mib={DEFAULT_R4_MAX_MIB} cfg_mib={} prewarm={} bg_prewarm={}",
                def_cfg.r4_max_mib, def_cfg.r4_prewarm_mib, def_cfg.r4_bg_prewarm_mib
            )
        },
    )?;

    let eff_default_hybrid = effective_hybrid_r4_max_mib(&def_cfg);
    let eff_custom_hybrid = effective_hybrid_r4_max_mib(&custom_r4);
    let eff_eager_hybrid = effective_hybrid_r4_max_mib(&eager_r4);
    let eff_nor4_hybrid = effective_hybrid_r4_max_mib(&no_r4);
    let hybrid_host_ram_mib = 105_472usize + eff_default_hybrid + 3_584usize + 12_288usize;
    let host_ram_watchdog_mib = 145usize * 1024;
    check_invariant(
        SUITE,
        scenario,
        seed,
        306,
        DSPARK_HYBRID_TARGET_R4_MAX_MIB == 8_192
            && eff_default_hybrid == 8_192
            && eff_default_hybrid < DEFAULT_R4_MAX_MIB
            && eff_custom_hybrid == 6_144
            && eff_eager_hybrid == DEFAULT_R4_MAX_MIB
            && eff_nor4_hybrid == DEFAULT_R4_MAX_MIB
            && hybrid_host_ram_mib < host_ram_watchdog_mib
            && (host_ram_watchdog_mib - hybrid_host_ram_mib) >= 16_384,
        "hybrid 8 GiB (8192 MiB) R4 arena cap applies on default config, preserves explicit overrides, and fits 145 GiB watchdog with page-cache headroom",
        || {
            format!(
                "const_mib={DSPARK_HYBRID_TARGET_R4_MAX_MIB} eff_def={eff_default_hybrid} eff_custom={eff_custom_hybrid} eff_eager={eff_eager_hybrid} ram_mib={hybrid_host_ram_mib}/{host_ram_watchdog_mib}"
            )
        },
    )?;

    let pcie_optin = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("0.30".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 307, "parse_from pcie_frac=0.30", e))?;
    let pcie_half = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("0.5".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 307, "parse_from pcie_frac=0.5", e))?;
    let pcie_one = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("1.0".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 307, "parse_from pcie_frac=1.0", e))?;
    let pcie_neg = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("-0.05".to_string()),
        _ => None,
    });
    let pcie_over = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("1.05".to_string()),
        _ => None,
    });
    let pcie_nan = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("NaN".to_string()),
        _ => None,
    });
    let mut bad_cfg = def_cfg.clone();
    bad_cfg.decode_mt_pcie_frac = f32::INFINITY;
    check_invariant(
        SUITE,
        scenario,
        seed,
        307,
        def_cfg.decode_mt_pcie_frac == 0.0
            && def_cfg.decode_pcie_min == usize::MAX
            && DSPARK_LOGIT_COMPACT_CAP == 1024
            && (pcie_optin.decode_mt_pcie_frac - 0.30).abs() < 1e-6
            && (pcie_half.decode_mt_pcie_frac - 0.5).abs() < 1e-6
            && (pcie_one.decode_mt_pcie_frac - 1.0).abs() < 1e-6
            && pcie_neg.is_err()
            && pcie_over.is_err()
            && pcie_nan.is_err()
            && bad_cfg.validate().is_err(),
        "decode_mt_pcie_frac defaults to 0.0 with decode_pcie_min=usize::MAX and validates [0.0, 1.0] finite bounds",
        || {
            format!(
                "def_frac={} pcie_min={} neg={pcie_neg:?} over={pcie_over:?}",
                def_cfg.decode_mt_pcie_frac, def_cfg.decode_pcie_min
            )
        },
    )?;

    let plan_decode_mt_pcie_take = |nt: usize, opt_mt: bool, frac: f32, n_misses: usize| -> usize {
        if nt >= 2 && nt <= 8 && opt_mt && frac > 0.0 && n_misses >= 3 {
            (((n_misses as f32) * frac).round() as usize).min(8).min(n_misses)
        } else {
            0
        }
    };
    for nt in 1..=10usize {
        for n_misses in 0..=40usize {
            let take_def = plan_decode_mt_pcie_take(nt, true, def_cfg.decode_mt_pcie_frac, n_misses);
            let take_optin = plan_decode_mt_pcie_take(nt, true, pcie_optin.decode_mt_pcie_frac, n_misses);
            let take_off = plan_decode_mt_pcie_take(nt, false, pcie_optin.decode_mt_pcie_frac, n_misses);
            let gate_ok = if (2..=8).contains(&nt) && n_misses >= 3 {
                take_optin <= 8 && take_optin <= n_misses && take_optin >= 1
            } else {
                take_optin == 0
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                308,
                take_def == 0 && gate_ok && take_off == 0,
                "decode M=2..8 PCIe split defaults disabled (0.0) and when opted-in activates iff nt in 2..=8, opt_mt, misses>=3 capped at 8",
                || format!("nt={nt} n_misses={n_misses} take_def={take_def} take_optin={take_optin}"),
            )?;
        }
    }
    checks += 4;

    if !run_io {
        return Ok((checks, None));
    }
    Ok((checks, Some(rng)))
}

pub(super) fn run_dsv41_cold_verify_io_with_pool(
    seed: u64,
    mut rng: SimRng,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_cold_verify_and_r4_ram_safety_dst";
    let mut checks = 0u64;
    {
        let d = 512usize;
        let ff = 512usize;
        let n_exp = 6usize;
        let guard = TempFileGuard::new("dsv41_ram_safety", seed, "gguf");
        let (cfg, _, _, _) = build_synthetic_moe_gguf(&guard, seed, d, ff, n_exp)?;
        let gm = GgufModel::open(guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 310, "open synthetic moe gguf", e.to_string())
        })?;

        let tensor_names = [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ];
        let mut drop_ranges: Vec<(u64, u64)> = Vec::new();
        for name in tensor_names {
            let loc = gm.tensor_file_loc(name);
            check_invariant(
                SUITE,
                scenario,
                seed,
                311,
                loc.is_some(),
                "synthetic GGUF exposes tensor_file_loc for fadvise_dontneed",
                || format!("missing tensor_file_loc({name})"),
            )?;
            let (_, off, nbytes) = loc.unwrap();
            let aligned = inward_align_4k_range(off, nbytes);
            if let Some((s, l)) = aligned {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    311,
                    (s & 4095) == 0 && (l & 4095) == 0 && s >= off && s + l <= off + nbytes as u64,
                    "GGUF tensor inward 4 KiB drop range stays strictly inside tensor bytes",
                    || format!("name={name} off={off} nbytes={nbytes} aligned=({s},{l})"),
                )?;
                drop_ranges.push((s, s + l));
            }
        }
        for i in 0..drop_ranges.len() {
            for j in (i + 1)..drop_ranges.len() {
                let (s1, e1) = drop_ranges[i];
                let (s2, e2) = drop_ranges[j];
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    312,
                    e1 <= s2 || e2 <= s1,
                    "distinct GGUF tensors have strictly disjoint inward 4 KiB fadvise ranges",
                    || format!("overlap ({s1},{e1}) vs ({s2},{e2})"),
                )?;
            }
        }

        let mut moe = CpuMoeExperts::from_gguf(&gm, &cfg, 8).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 313, "CpuMoeExperts::from_gguf", e.to_string())
        })?;
        moe.set_use_r4(true);
        let one_exp_bytes = moe.r4_expert_bytes(0).unwrap_or(0);
        let cap_bytes = one_exp_bytes.saturating_mul(2);
        moe.set_r4_limits_mode_ext(cap_bytes, 1, 8, false, false);
        let prof = vec![100u64; n_exp];
        let vram_mask = vec![false; n_exp];
        let (sync_n, bg_n) = moe.prewarm_r4_from_profile(&prof, &vram_mask, 0, 2000, 0, pool);
        check_invariant(
            SUITE,
            scenario,
            seed,
            314,
            sync_n == 0 && bg_n == 0 && moe.r4_arena_bytes() == 0 && moe.r4_repacked_experts() == 0,
            "r4_prewarm_mib=0 and r4_bg_prewarm_mib=0 allocate zero R4 startup bytes",
            || format!("sync_n={sync_n} bg_n={bg_n} arena={}", moe.r4_arena_bytes()),
        )?;

        let cur: Vec<f32> = (0..d).map(|_| rng.signed_f32(1.0)).collect();
        let mut out = vec![0.0f32; d];
        for eid in 0..n_exp {
            let jobs = vec![(eid, vec![(0usize, 0.5f32)])];
            moe.eval_cpu_jobs(0, &cur, 1, &jobs, 7.0, &mut out, pool);
            check_invariant(
                SUITE,
                scenario,
                seed,
                315 + eid as u64,
                moe.r4_arena_bytes() <= cap_bytes && moe.r4_repacked_experts() <= 2,
                "capped R4 arena strictly respects hybrid byte ceiling under expert churn",
                || {
                    format!(
                        "eid={eid} arena={} cap={cap_bytes} repacked={}",
                        moe.r4_arena_bytes(),
                        moe.r4_repacked_experts()
                    )
                },
            )?;
        }
        let (_, _, budget_blocked) = moe.r4_hit_stats();
        check_invariant(
            SUITE,
            scenario,
            seed,
            325,
            budget_blocked >= n_exp - 2,
            "excess experts beyond R4 cap are tracked as budget-blocked without exceeding cap",
            || format!("budget_blocked={budget_blocked}"),
        )?;
        checks += 4;
    }

    Ok(checks)
}

pub(super) fn make_valid_iq_bytes(ty: GgmlType, total_bytes: usize, rng: &mut SimRng) -> Vec<u8> {
    let mut buf = vec![0u8; total_bytes];
    rng.fill_bytes(&mut buf);
    match ty {
        GgmlType::IQ2_XXS => {
            for blk in buf.chunks_exact_mut(66) {
                blk[0..2].copy_from_slice(&0x3a00u16.to_le_bytes());
            }
        }
        GgmlType::IQ2_XS => {
            for blk in buf.chunks_exact_mut(74) {
                blk[0..2].copy_from_slice(&0x3b00u16.to_le_bytes());
            }
        }
        GgmlType::IQ2_S => {
            for blk in buf.chunks_exact_mut(82) {
                blk[0..2].copy_from_slice(&0x3b00u16.to_le_bytes());
            }
        }
        GgmlType::IQ3_XXS => {
            for blk in buf.chunks_exact_mut(98) {
                blk[0..2].copy_from_slice(&0x3a00u16.to_le_bytes());
            }
        }
        GgmlType::IQ1_M => {
            for blk in buf.chunks_exact_mut(56) {
                for s in 0..4 {
                    blk[48 + s * 2 + 1] = (blk[48 + s * 2 + 1] & 0x0f) | 0x30;
                }
            }
        }
        _ => {}
    }
    buf
}

fn build_synthetic_2layer_moe_gguf(
    guard: &TempFileGuard,
    seed: u64,
    d: usize,
    ff: usize,
    n_exp: usize,
) -> Result<(Dsv41Config, [Vec<u8>; 2], [Vec<u8>; 2], [Vec<u8>; 2]), SimFailure> {
    let mut rng = SimRng::new(seed ^ 0x40E2_000B);
    let gate_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let up_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let down_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();

    let g0 = make_valid_iq_bytes(GgmlType::IQ2_XXS, n_exp * ff * gate_rb, &mut rng);
    let u0 = make_valid_iq_bytes(GgmlType::IQ2_XS, n_exp * ff * up_rb, &mut rng);
    let d0 = make_valid_iq_bytes(GgmlType::IQ1_M, n_exp * d * down_rb, &mut rng);
    let g1 = make_valid_iq_bytes(GgmlType::IQ2_XXS, n_exp * ff * gate_rb, &mut rng);
    let u1 = make_valid_iq_bytes(GgmlType::IQ2_XS, n_exp * ff * up_rb, &mut rng);
    let d1 = make_valid_iq_bytes(GgmlType::IQ1_M, n_exp * d * down_rb, &mut rng);

    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&6u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());

    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 6] = [
        ("blk.0.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XXS as u32, &g0),
        ("blk.0.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XS as u32, &u0),
        ("blk.0.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], GgmlType::IQ1_M as u32, &d0),
        ("blk.1.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XXS as u32, &g1),
        ("blk.1.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XS as u32, &u1),
        ("blk.1.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], GgmlType::IQ1_M as u32, &d1),
    ];
    let mut offsets = [0usize; 6];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }

    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }

    let mut f = std::fs::File::create(guard.path()).map_err(|e| {
        SimFailure::new(
            SUITE,
            "dsv41_w3_r4_lru_recycling",
            seed,
            0,
            "create synthetic 2-layer moe gguf",
            e.to_string(),
        )
    })?;
    f.write_all(&buf).map_err(|e| {
        SimFailure::new(
            SUITE,
            "dsv41_w3_r4_lru_recycling",
            seed,
            0,
            "write synthetic 2-layer moe gguf",
            e.to_string(),
        )
    })?;

    Ok((
        Dsv41Config {
            block_count: 2,
            n_embd: d,
            context_length: 4096,
            n_head: 8,
            n_head_kv: 1,
            n_embd_head_k: 64,
            n_embd_head_v: 64,
            n_rot: 64,
            n_lora_q: 128,
            o_lora_rank: 128,
            o_group_count: 2,
            sliding_window: 128,
            n_expert: n_exp,
            n_expert_used: 6,
            n_expert_shared: 1,
            n_ff_exp: ff,
            expert_gating_func: 4,
            expert_weights_scale: 1.5,
            expert_weights_norm: true,
            swiglu_clamp_exp: vec![7.0, 7.0],
            swiglu_clamp_shexp: vec![7.0, 7.0],
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            rope_orig_ctx: 4096,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            rms_eps: 1e-6,
            indexer_head_count: 8,
            indexer_key_length: 64,
            indexer_top_k: 64,
            compress_ratios: vec![0; 4],
            compress_rope_freq_base: 10000.0,
            kv_src: vec![-1, -1],
            topk_src: vec![-1, -1],
            cand_src: 0,
            cand_topk_blocks: 64,
            cand_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            hc_eps: 1e-6,
            ple_layers: vec![],
            ple_ngram_size: 4,
            ple_heads_per_ngram: 2,
            ple_head_dim: 256,
            ple_n_heads: 6,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            engram_pad_token_id: 0,
            engram_token_map: vec![],
        },
        [g0, g1],
        [u0, u1],
        [d0, d1],
    ))
}

pub(super) fn run_dsv41_w3_part1_idle_queue(
    seed: u64,
    run_io: bool,
) -> Result<(u64, Option<SimRng>), SimFailure> {
    let scenario = "dsv41_w3_r4_anti_thrash_and_vcache_adapt";
    let mut rng = SimRng::new(seed ^ 0xD543_000C);
    let mut checks = 0u64;

    let def_cfg = Dsv41RuntimeConfig::default();
    let ovr_cfg = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_DECODE_PCIE_MIN" {
            Some("4".to_string())
        } else {
            None
        }
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "parse decode_pcie_min=4", e))?;
    let bad_cfg = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_DECODE_PCIE_MIN" {
            Some("not_a_number".to_string())
        } else {
            None
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        def_cfg.decode_pcie_min == usize::MAX
            && def_cfg.validate().is_ok()
            && ovr_cfg.decode_pcie_min == 4
            && bad_cfg.is_err(),
        "Dsv41RuntimeConfig defaults decode_pcie_min to usize::MAX while honoring explicit env overrides",
        || {
            format!(
                "def={} ovr={} bad_err={}",
                def_cfg.decode_pcie_min,
                ovr_cfg.decode_pcie_min,
                bad_cfg.is_err()
            )
        },
    )?;
    checks += 1;

    for (ni, &nt) in [16usize, 24, 32, 48, 63].iter().enumerate() {
        let total_assign = nt * 6;
        let mut miss_lens = Vec::new();
        let mut rem = total_assign;
        while rem > 0 {
            let take = rng.range_usize(4, (nt / 2).max(4)).min(rem);
            miss_lens.push(take);
            rem -= take;
        }
        miss_lens.sort_unstable_by(|a, b| b.cmp(a));
        let eligible = miss_lens.iter().take_while(|&&m| m >= 4).count();
        let take_cold = choose_prefill_pcie_take(0.40, &[], &miss_lens, 4);
        let sparse_gpu = [nt.min(6)];
        let take_sparse = choose_prefill_pcie_take(0.40, &sparse_gpu, &miss_lens, 4);
        let tiny_misses = vec![3usize; 16];
        let take_tiny = choose_prefill_pcie_take(0.40, &[], &tiny_misses, 4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            1 + ni as u64,
            (eligible == 0 || (take_cold >= 1 && take_cold <= eligible))
                && take_sparse <= eligible
                && take_tiny == 0,
            "Wave-3 nt>=16 short-prompt prefill PCIe split activates on cold eligible misses and skips <4-tok tail",
            || {
                format!(
                    "nt={nt} eligible={eligible} take_cold={take_cold} take_sparse={take_sparse} take_tiny={take_tiny}"
                )
            },
        )?;
    }
    checks += 1;

    let n_exp = 32usize;
    let mut norms = vec![0.0f32; n_exp];
    norms[0] = 1.0;
    for e in 1..16 {
        norms[e] = (0.95 - (e as f32) * 0.055 + rng.next_f32() * 0.02).clamp(0.05, 0.99);
    }
    let mut g_ema: Vec<f32> = norms.iter().map(|&n| 0.05 + 0.20 * n).collect();
    let mut g_freq: Vec<f32> = norms.iter().map(|&n| 0.20 * n).collect();
    let mut u_ema: Vec<f32> = norms.iter().map(|&n| 0.05 + 0.45 * n).collect();
    let mut u_freq = vec![0.0f32; n_exp];

    let init_top_global = Dsv41Vcache::effective_score(VcacheMode::Global, g_ema[0], g_freq[0]);
    let init_top_uniform = Dsv41Vcache::effective_score(VcacheMode::Uniform, u_ema[0], u_freq[0]);
    let active_two_hit = Dsv41Vcache::effective_score(VcacheMode::Global, 1.995, 1.999);
    let cross_hyst = effective_hysteresis(VcacheMode::Global, false, 1.35);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        (init_top_global - 0.30).abs() < 1e-6
            && (init_top_uniform - 0.50).abs() < 1e-6
            && active_two_hit >= def_cfg.vcache_admit_min_score
            && active_two_hit > init_top_global * cross_hyst,
        "pristine Global/Uniform vcache init scores stay adaptive and never lock out active 2-hit sequence experts",
        || {
            format!(
                "init_g={init_top_global} init_u={init_top_uniform} active_2hit={active_two_hit} cross_hyst={cross_hyst}"
            )
        },
    )?;

    for _ in 0..10_000 {
        for e in 0..n_exp {
            g_ema[e] *= 0.995;
            g_freq[e] *= 0.999;
            u_ema[e] *= 0.995;
            u_freq[e] *= 0.999;
        }
    }
    for e in 0..n_exp {
        let g_eff = Dsv41Vcache::effective_score(VcacheMode::Global, g_ema[e], g_freq[e]);
        let u_eff = Dsv41Vcache::effective_score(VcacheMode::Uniform, u_ema[e], u_freq[e]);
        check_invariant(
            SUITE,
            scenario,
            seed,
            11 + e as u64,
            g_eff < 1e-3 && u_eff < 1e-3,
            "vcache scores decay cleanly without permanent floor lock across 10k idle ticks",
            || format!("e={e} g_eff={g_eff} u_eff={u_eff}"),
        )?;
    }
    checks += 2;

    if run_io {
        let d_sm = 256usize;
        let ff_sm = 256usize;
        let ne_sm = 4usize;
        let g_rb = GgmlType::IQ2_XXS.nbytes(d_sm).unwrap();
        let u_rb = GgmlType::IQ2_XS.nbytes(d_sm).unwrap();
        let d_rb = GgmlType::IQ1_M.nbytes(ff_sm).unwrap();
        let g_buf = make_valid_iq_bytes(GgmlType::IQ2_XXS, ne_sm * ff_sm * g_rb, &mut rng);
        let u_buf = make_valid_iq_bytes(GgmlType::IQ2_XS, ne_sm * ff_sm * u_rb, &mut rng);
        let d_buf = make_valid_iq_bytes(GgmlType::IQ1_M, ne_sm * d_sm * d_rb, &mut rng);

        let desc = RawLayerDesc {
            gate_ptr: g_buf.as_ptr(),
            gate_ty: GgmlType::IQ2_XXS,
            gate_mat_bytes: ff_sm * g_rb,
            gate_fd: -1,
            gate_file_off: 0,
            up_ptr: u_buf.as_ptr(),
            up_ty: GgmlType::IQ2_XS,
            up_mat_bytes: ff_sm * u_rb,
            up_fd: -1,
            up_file_off: 0,
            down_ptr: d_buf.as_ptr(),
            down_ty: GgmlType::IQ1_M,
            down_mat_bytes: d_sm * d_rb,
            down_fd: -1,
            down_file_off: 0,
        };
        let slices = RawLayerSlices {
            gate: &g_buf,
            gate_ty: GgmlType::IQ2_XXS,
            gate_mat_bytes: ff_sm * g_rb,
            up: &u_buf,
            up_ty: GgmlType::IQ2_XS,
            up_mat_bytes: ff_sm * u_rb,
            down: &d_buf,
            down_ty: GgmlType::IQ1_M,
            down_mat_bytes: d_sm * d_rb,
        };

        let probe = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, usize::MAX, 1, 8, true);
        let exp_bytes = probe.expert_r4_bytes_checked(&slices).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 60, "expert_r4_bytes_checked", "None".to_string())
        })?;
        let cap2 = exp_bytes * 2;

        let p_h1 = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 1, 8, true);
        let p_h2 = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 2, 8, true);
        let p_h3 = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 3, 8, true);
        let p_h5 = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 5, 8, true);
        let p_clamped =
            R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 2, 8, true)
                .with_evict_policy(0, 0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            60,
            DEFAULT_R4_EVICT_MIN_AGE_EPOCHS == 40_000
                && DEFAULT_R4_EVICT_COOLDOWN_EPOCHS == 400
                && p_h2.evict_min_age_epochs() == DEFAULT_R4_EVICT_MIN_AGE_EPOCHS
                && p_h2.evict_cooldown_epochs() == DEFAULT_R4_EVICT_COOLDOWN_EPOCHS
                && p_h1.evict_min_hits() == 4
                && p_h2.evict_min_hits() == 4
                && p_h3.evict_min_hits() == 6
                && p_h5.evict_min_hits() == 10
                && p_clamped.evict_min_age_epochs() == 1
                && p_clamped.evict_cooldown_epochs() == 0,
            "R4 anti-thrash default constants (40000/400), evict_min_hits formula, and with_evict_policy clamping exact",
            || {
                format!(
                    "age={} cd={} h=({},{},{},{}) clamp=({},{})",
                    p_h2.evict_min_age_epochs(),
                    p_h2.evict_cooldown_epochs(),
                    p_h1.evict_min_hits(),
                    p_h2.evict_min_hits(),
                    p_h3.evict_min_hits(),
                    p_h5.evict_min_hits(),
                    p_clamped.evict_min_age_epochs(),
                    p_clamped.evict_cooldown_epochs()
                )
            },
        )?;

        let drain_idle = |c: &R4ExpertCache, step: u64| -> Result<(), SimFailure> {
            let mut iters = 0usize;
            while c.async_in_flight() > 0 {
                let worked = run_one_idle_repack_chunk();
                iters += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step,
                    worked && iters < 10_000,
                    "run_one_idle_repack_chunk drains all enqueued async chunks without stall",
                    || format!("worked={worked} iters={iters} in_flight={}", c.async_in_flight()),
                )?;
            }
            Ok(())
        };

        let cache_def = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, cap2, 2, 8, true);
        let free_h1 = cache_def.record_hit_and_check_async_eligible(0, 0, 1, exp_bytes);
        let free_h2 = cache_def.record_hit_and_check_async_eligible(0, 0, 1, exp_bytes);
        check_invariant(
            SUITE,
            scenario,
            seed,
            61,
            !free_h1 && free_h2,
            "free-arena admission gates on min_hits=2 (not evict_min_hits=4)",
            || format!("free_h1={free_h1} free_h2={free_h2}"),
        )?;
        cache_def.prepare_async_stage(0, 0, desc).unwrap().enqueue();
        drain_idle(&cache_def, 61)?;
        cache_def.prepare_async_stage(0, 1, desc).unwrap().enqueue();
        drain_idle(&cache_def, 61)?;

        for _ in 0..(DEFAULT_R4_EVICT_MIN_AGE_EPOCHS - 1) {
            cache_def.advance_epoch();
        }
        let mut any_early = false;
        for _ in 0..4 {
            if cache_def.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes) {
                any_early = true;
            }
        }
        let early_stage = cache_def.prepare_async_stage(1, 0, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            62,
            !any_early && early_stage.is_none() && cache_def.evictions() == 0,
            "default 40000-epoch age gate strictly blocks eviction at epoch 39999 even with 4 hits",
            || format!("any_early={any_early} evicts={}", cache_def.evictions()),
        )?;

        cache_def.advance_epoch();
        let ok_40k = cache_def.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let st_40k = cache_def.prepare_async_stage(1, 0, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            63,
            ok_40k && st_40k.is_some() && cache_def.evictions() == 1 && cache_def.arena_bytes() == cap2,
            "default 40000-epoch gate unlocks eviction at exact epoch 40000",
            || format!("ok_40k={ok_40k} evicts={}", cache_def.evictions()),
        )?;
        st_40k.unwrap().enqueue();
        drain_idle(&cache_def, 63)?;

        let mut cd_blocked_early = false;
        for _ in 0..4 {
            if cache_def.record_hit_and_check_async_eligible(1, 1, 1, exp_bytes) {
                cd_blocked_early = true;
            }
        }
        let cd_stage_0 = cache_def.prepare_async_stage(1, 1, desc);
        for _ in 0..(DEFAULT_R4_EVICT_COOLDOWN_EPOCHS - 1) {
            cache_def.advance_epoch();
        }
        let cd_elig_pre = cache_def.record_hit_and_check_async_eligible(1, 1, 1, exp_bytes);
        let cd_stage_pre = cache_def.prepare_async_stage(1, 1, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            64,
            !cd_blocked_early
                && cd_stage_0.is_none()
                && !cd_elig_pre
                && cd_stage_pre.is_none()
                && cache_def.evictions() == 1,
            "400-epoch cooldown strictly blocks back-to-back evictions at offsets 0..399",
            || format!("cd_early={cd_blocked_early} cd_pre={cd_elig_pre} evicts={}", cache_def.evictions()),
        )?;

        cache_def.advance_epoch();
        let cd_elig_end = cache_def.record_hit_and_check_async_eligible(1, 1, 1, exp_bytes);
        let cd_stage_end = cache_def.prepare_async_stage(1, 1, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            65,
            cd_elig_end
                && cd_stage_end.is_some()
                && cache_def.evictions() == 2
                && cache_def.arena_bytes() == cap2,
            "exact 400-epoch cooldown boundary unlocks second eviction cleanly",
            || format!("cd_end={cd_elig_end} evicts={}", cache_def.evictions()),
        )?;
        cd_stage_end.unwrap().enqueue();
        drain_idle(&cache_def, 65)?;

        let cache = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, cap2, 2, 8, true)
            .with_evict_policy(160, 40);

        let p00 = cache.prepare_async_stage(0, 0, desc).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 66, "stage (0,0)", "None".to_string())
        })?;
        p00.enqueue();
        drain_idle(&cache, 66)?;
        let p01 = cache.prepare_async_stage(0, 1, desc).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 67, "stage (0,1)", "None".to_string())
        })?;
        p01.enqueue();
        drain_idle(&cache, 67)?;

        let arena_full = cache.arena_bytes();
        for _ in 0..159 {
            cache.advance_epoch();
        }
        let stage_159 = cache.prepare_async_stage(1, 0, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            68,
            stage_159.is_none()
                && cache.evictions() == 0
                && cache.async_in_flight() == 0
                && cache.repacked_experts() == 2
                && arena_full == cap2,
            "custom with_evict_policy(160, 40) blocks eviction at epoch 159",
            || format!("evicts={} arena={arena_full}", cache.evictions()),
        )?;

        cache.advance_epoch();
        let eh1 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let eh2 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let eh3 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let eh4 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let same_layer_stage = cache.prepare_async_stage(0, 2, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            69,
            !eh1
                && !eh2
                && !eh3
                && eh4
                && same_layer_stage.is_none()
                && cache.evictions() == 0
                && !cache.is_ready(0, 2)
                && cache.is_ready(0, 0)
                && cache.is_ready(0, 1),
            "eviction mode gates on evict_min_hits=4 (rejecting 1..3 hits) and blocks same-layer self-eviction",
            || format!("eh=({eh1},{eh2},{eh3},{eh4}) evicts={}", cache.evictions()),
        )?;

        let refreshed = cache.get_ready(0, 0).is_some();
        let p10 = cache.prepare_async_stage(1, 0, desc).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                70,
                "cross-layer eviction at epoch 160",
                "None".to_string(),
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            70,
            refreshed
                && cache.is_ready(0, 0)
                && !cache.is_ready(0, 1)
                && cache.slot_hits(0, 1) == 0
                && cache.evictions() == 1
                && cache.repacked_experts() == 1
                && cache.async_in_flight() == 1
                && cache.arena_bytes() == arena_full,
            "get_ready refreshes (0,0) last_use so (1,0) evicts stale LRU (0,1) with zero arena growth",
            || {
                format!(
                    "r00={} r01={} evicts={} repacked={} arena={}",
                    cache.is_ready(0, 0),
                    cache.is_ready(0, 1),
                    cache.evictions(),
                    cache.repacked_experts(),
                    cache.arena_bytes()
                )
            },
        )?;
        p10.enqueue();
        drain_idle(&cache, 70)?;

        for _ in 0..40 {
            cache.advance_epoch();
        }
        let backoff_200 = cache.prepare_async_stage(2, 0, desc);
        for _ in 0..119 {
            cache.advance_epoch();
        }
        let backoff_319 = cache.prepare_async_stage(2, 0, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            71,
            backoff_200.is_none()
                && backoff_319.is_none()
                && cache.evictions() == 1
                && cache.is_ready(0, 0)
                && cache.is_ready(1, 0),
            "min_lu_all backoff skips eviction while all residents have age < min_age (epochs 200..319)",
            || format!("evicts={}", cache.evictions()),
        )?;

        cache.advance_epoch();
        let refreshed_10 = cache.get_ready(1, 0).is_some();
        let abandoned = cache.prepare_async_stage(2, 0, desc).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                72,
                "prepare_async_stage (2,0) for drop test",
                "None".to_string(),
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            72,
            refreshed_10 && !cache.is_ready(0, 0) && cache.is_ready(1, 0) && cache.evictions() == 2,
            "second eviction at epoch 320 targets stale (0,0) while sparing refreshed (1,0)",
            || format!("evicts={}", cache.evictions()),
        )?;
        drop(abandoned);
        check_invariant(
            SUITE,
            scenario,
            seed,
            73,
            cache.async_in_flight() == 0
                && !cache.is_ready(2, 0)
                && cache.repacked_experts() == 1
                && cache.evictions() == 2,
            "dropping un-enqueued AsyncStagePlan clears in_flight and returns slot to free_slots",
            || {
                format!(
                    "in_flight={} repacked={} evicts={}",
                    cache.async_in_flight(),
                    cache.repacked_experts(),
                    cache.evictions()
                )
            },
        )?;
        for _ in 0..40 {
            cache.advance_epoch();
        }
        let reused = cache.prepare_async_stage(2, 1, desc).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                74,
                "reuse dropped free_slot for (2,1)",
                "None".to_string(),
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            74,
            cache.evictions() == 2
                && cache.is_ready(1, 0)
                && cache.arena_bytes() == arena_full
                && cache.async_in_flight() == 1,
            "post-cooldown stage pops free_slots without extra eviction or arena growth",
            || {
                format!(
                    "evicts={} r10={} arena={}",
                    cache.evictions(),
                    cache.is_ready(1, 0),
                    cache.arena_bytes()
                )
            },
        )?;
        reused.enqueue();
        drain_idle(&cache, 75)?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            75,
            cache.is_ready(2, 1)
                && cache.is_ready(1, 0)
                && cache.repacked_experts() == 2
                && cache.evictions() == 2
                && cache.arena_bytes() == arena_full
                && cache.async_in_flight() == 0,
            "reused free_slot completes async repack cleanly",
            || format!("repacked={} arena={}", cache.repacked_experts(), cache.arena_bytes()),
        )?;

        let iq1m_rb = GgmlType::IQ1_M.nbytes(d_sm).unwrap();
        let iq2xxs_rb = GgmlType::IQ2_XXS.nbytes(d_sm).unwrap();
        let iq2xs_rb = GgmlType::IQ2_XS.nbytes(d_sm).unwrap();
        let b_iq1m = make_valid_iq_bytes(GgmlType::IQ1_M, ne_sm * d_sm * iq1m_rb, &mut rng);
        let b_iq2xxs = make_valid_iq_bytes(GgmlType::IQ2_XXS, ne_sm * d_sm * iq2xxs_rb, &mut rng);
        let b_iq2xs = make_valid_iq_bytes(GgmlType::IQ2_XS, ne_sm * d_sm * iq2xs_rb, &mut rng);
        let mk_uni_desc = |buf: &[u8], ty: GgmlType, rb: usize| RawLayerDesc {
            gate_ptr: buf.as_ptr(),
            gate_ty: ty,
            gate_mat_bytes: d_sm * rb,
            gate_fd: -1,
            gate_file_off: 0,
            up_ptr: buf.as_ptr(),
            up_ty: ty,
            up_mat_bytes: d_sm * rb,
            up_fd: -1,
            up_file_off: 0,
            down_ptr: buf.as_ptr(),
            down_ty: ty,
            down_mat_bytes: d_sm * rb,
            down_fd: -1,
            down_file_off: 0,
        };
        let d_iq1m = mk_uni_desc(&b_iq1m, GgmlType::IQ1_M, iq1m_rb);
        let d_iq2xxs = mk_uni_desc(&b_iq2xxs, GgmlType::IQ2_XXS, iq2xxs_rb);
        let d_iq2xs = mk_uni_desc(&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb);
        let sz_iq1m = probe.expert_r4_bytes(&d_iq1m).unwrap();
        let sz_iq2xxs = probe.expert_r4_bytes(&d_iq2xxs).unwrap();
        let sz_iq2xs = probe.expert_r4_bytes(&d_iq2xs).unwrap();

        let c_small = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, sz_iq1m, 1, 8, true)
            .with_evict_policy(160, 0);
        c_small.prepare_async_stage(0, 0, d_iq1m).unwrap().enqueue();
        drain_idle(&c_small, 76)?;
        for _ in 0..160 {
            c_small.advance_epoch();
        }
        let rej_too_big = c_small.prepare_async_stage(1, 0, d_iq2xs);
        check_invariant(
            SUITE,
            scenario,
            seed,
            76,
            rej_too_big.is_none() && c_small.evictions() == 0 && c_small.is_ready(0, 0),
            "R4 eviction rejects oversized target (cap_bytes < total) to prevent arena overrun",
            || format!("sz_iq1m={sz_iq1m} sz_iq2xs={sz_iq2xs} evicts={}", c_small.evictions()),
        )?;

        let c_big = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, sz_iq2xs, 1, 8, true)
            .with_evict_policy(160, 0);
        c_big.prepare_async_stage(0, 0, d_iq2xs).unwrap().enqueue();
        drain_idle(&c_big, 77)?;
        for _ in 0..160 {
            c_big.advance_epoch();
        }
        let rej_frag = c_big.prepare_async_stage(1, 0, d_iq1m);
        let ok_compat = c_big.prepare_async_stage(1, 0, d_iq2xxs);
        check_invariant(
            SUITE,
            scenario,
            seed,
            77,
            rej_frag.is_none()
                && ok_compat.is_some()
                && c_big.evictions() == 1
                && !c_big.is_ready(0, 0)
                && c_big.arena_bytes() == sz_iq2xs,
            "R4 eviction rejects >1.25x fragmentation waste (IQ2_XS->IQ1_M) while accepting compatible [1.0x..1.25x] (IQ2_XS->IQ2_XXS)",
            || {
                format!(
                    "sz_iq1m={sz_iq1m} sz_iq2xxs={sz_iq2xxs} sz_iq2xs={sz_iq2xs} evicts={}",
                    c_big.evictions()
                )
            },
        )?;
        ok_compat.unwrap().enqueue();
        drain_idle(&c_big, 78)?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            78,
            c_big.is_ready(1, 0) && c_big.repacked_experts() == 1 && c_big.arena_bytes() == sz_iq2xs,
            "compatible size-class recycled slot completes repack with zero arena growth",
            || format!("r10={} arena={}", c_big.is_ready(1, 0), c_big.arena_bytes()),
        )?;
        checks += 10;
        return Ok((checks, Some(rng)));
    }

    Ok((checks, None))
}

pub(super) fn run_dsv41_w3_part2_with_pool(
    seed: u64,
    mut rng: SimRng,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w3_r4_anti_thrash_and_vcache_adapt";
    let mut checks = 0u64;
    {
        let d2 = 512usize;
        let ff2 = 256usize;
        let ne2 = 4usize;
        let guard = TempFileGuard::new("dsv41_w3_r4_lru", seed, "gguf");
        let (cfg2, g_l, u_l, d_l) = build_synthetic_2layer_moe_gguf(&guard, seed, d2, ff2, ne2)?;
        let gm = GgufModel::open(guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 80, "open 2-layer moe gguf", e.to_string())
        })?;
        let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg2, 4).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 80, "CpuMoeExperts::from_gguf raw", e.to_string())
        })?;
        moe_raw.set_use_r4(false);

        let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg2, 4).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 80, "CpuMoeExperts::from_gguf r4", e.to_string())
        })?;
        moe_r4.set_use_r4(true);
        let e2_bytes = moe_r4.r4_expert_bytes(0).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 80, "r4_expert_bytes(0)", "None".to_string())
        })?;
        let cap_e2 = e2_bytes * 2;
        moe_r4.set_r4_limits_mode(cap_e2, 1, 8, true);

        let cur: Vec<f32> = (0..d2).map(|_| rng.signed_f32(1.3)).collect();
        let job_e0 = vec![(0usize, vec![(0usize, 0.75f32)])];
        let job_e1 = vec![(1usize, vec![(0usize, 0.65f32)])];
        let mut out_raw_l0 = vec![0.0f32; d2];
        let mut out_raw_l1 = vec![0.0f32; d2];
        let mut out_r4 = vec![0.0f32; d2];

        moe_raw.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_raw_l0, pool);
        moe_raw.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_raw_l1, pool);

        moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_r4, pool);
        let idle1 = moe_r4.wait_r4_repack_idle(Duration::from_secs(3));
        check_invariant(
            SUITE,
            scenario,
            seed,
            81,
            idle1 && moe_r4.r4_repacked_experts() >= 1,
            "async repack of (0,0) completes within timeout",
            || format!("idle1={idle1} repacked={}", moe_r4.r4_repacked_experts()),
        )?;
        moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e1, 7.0, &mut out_r4, pool);
        let idle2 = moe_r4.wait_r4_repack_idle(Duration::from_secs(3));
        check_invariant(
            SUITE,
            scenario,
            seed,
            82,
            idle2 && moe_r4.r4_repacked_experts() >= 2,
            "async repack of (0,1) completes within timeout",
            || format!("idle2={idle2} repacked={}", moe_r4.r4_repacked_experts()),
        )?;
        let arena_e2 = moe_r4.r4_arena_bytes();
        check_invariant(
            SUITE,
            scenario,
            seed,
            82,
            arena_e2 == cap_e2 && moe_r4.r4_slot_hits(0, 0) >= 1 && moe_r4.r4_slot_hits(0, 1) >= 1,
            "2-layer CpuMoeExperts fills 2-expert R4 arena cleanly",
            || format!("arena={arena_e2} cap={cap_e2}"),
        )?;

        for _ in 0..160 {
            moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_r4, pool);
        }
        let (hits_before_l1, _, _) = moe_r4.r4_hit_stats();
        for _ in 0..4 {
            moe_r4.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_r4, pool);
        }
        let (hits_after_l1, _, bud_after_l1) = moe_r4.r4_hit_stats();
        let w_l1 = MoeRawWeights {
            d: d2,
            ff: ff2,
            gate_ty: GgmlType::IQ2_XXS,
            gate_all: &g_l[1],
            up_ty: GgmlType::IQ2_XS,
            up_all: &u_l[1],
            down_ty: GgmlType::IQ1_M,
            down_all: &d_l[1],
            clamp: 7.0,
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            83,
            hits_after_l1 == hits_before_l1
                && bud_after_l1 >= 4
                && moe_r4.r4_arena_bytes() == arena_e2
                && moe_r4.r4_repacked_experts() == 2
                && moe_r4.r4_slot_hits(0, 1) >= 1
                && moe_r4.r4_slot_hits(0, 0) >= 1,
            "default 40000-epoch anti-thrash prevents premature CpuMoeExperts eviction at 160 epochs while preserving budget cap",
            || {
                format!(
                    "hits={hits_before_l1}->{hits_after_l1} bud={bud_after_l1} arena={}/{arena_e2} repacked={} h00={} h01={}",
                    moe_r4.r4_arena_bytes(),
                    moe_r4.r4_repacked_experts(),
                    moe_r4.r4_slot_hits(0, 0),
                    moe_r4.r4_slot_hits(0, 1)
                )
            },
        )?;
        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            84,
            "anti-thrash raw fallback for (1,0) matches layer-1 raw weights exactly",
            &w_l1,
            &cur,
            1,
            &job_e0,
            &out_r4,
            &out_raw_l1,
            1e-4,
            1e-4,
        )?;

        let mut out_r4_l0 = vec![0.0f32; d2];
        let (hits_l0_before, _, _) = moe_r4.r4_hit_stats();
        moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_r4_l0, pool);
        let (hits_l0_after, _, _) = moe_r4.r4_hit_stats();
        let w_l0 = MoeRawWeights {
            d: d2,
            ff: ff2,
            gate_ty: GgmlType::IQ2_XXS,
            gate_all: &g_l[0],
            up_ty: GgmlType::IQ2_XS,
            up_all: &u_l[0],
            down_ty: GgmlType::IQ1_M,
            down_all: &d_l[0],
            clamp: 7.0,
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            85,
            hits_l0_after == hits_l0_before + 1,
            "retained hot (0,0) continues serving R4 hits cleanly",
            || format!("hits={hits_l0_before}->{hits_l0_after}"),
        )?;
        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            85,
            "retained hot (0,0) matches layer-0 raw weights cleanly",
            &w_l0,
            &cur,
            1,
            &job_e0,
            &out_r4_l0,
            &out_raw_l0,
            1e-4,
            1e-4,
        )?;
        let l0_l1_diff: f32 = out_raw_l0
            .iter()
            .zip(&out_raw_l1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        check_invariant(
            SUITE,
            scenario,
            seed,
            86,
            l0_l1_diff > 1e-3,
            "synthetic layer-0 and layer-1 expert outputs are genuinely distinct",
            || format!("max_diff={l0_l1_diff}"),
        )?;

        drop(moe_raw);
        drop(moe_r4);
        drop(gm);
        checks += 5;
    }

    Ok(checks)
}

pub(super) fn run_dsv41_w5_part1_idle_queue(seed: u64) -> Result<(u64, SimRng), SimFailure> {
    let scenario = "dsv41_w5_r4_recycle_and_evict_dst";
    let mut rng = SimRng::new(seed ^ 0xD545_0003);
    let mut checks = 0u64;

    let d_sm = 256usize;
    let ff_sm = 256usize;
    let ne_sm = 4usize;
    let g_rb = GgmlType::IQ2_XXS.nbytes(d_sm).unwrap();
    let u_rb = GgmlType::IQ2_XS.nbytes(d_sm).unwrap();
    let d_rb = GgmlType::IQ1_M.nbytes(ff_sm).unwrap();
    let g_buf = make_valid_iq_bytes(GgmlType::IQ2_XXS, ne_sm * ff_sm * g_rb, &mut rng);
    let u_buf = make_valid_iq_bytes(GgmlType::IQ2_XS, ne_sm * ff_sm * u_rb, &mut rng);
    let d_buf = make_valid_iq_bytes(GgmlType::IQ1_M, ne_sm * d_sm * d_rb, &mut rng);
    let desc = RawLayerDesc {
        gate_ptr: g_buf.as_ptr(),
        gate_ty: GgmlType::IQ2_XXS,
        gate_mat_bytes: ff_sm * g_rb,
        gate_fd: -1,
        gate_file_off: 0,
        up_ptr: u_buf.as_ptr(),
        up_ty: GgmlType::IQ2_XS,
        up_mat_bytes: ff_sm * u_rb,
        up_fd: -1,
        up_file_off: 0,
        down_ptr: d_buf.as_ptr(),
        down_ty: GgmlType::IQ1_M,
        down_mat_bytes: d_sm * d_rb,
        down_fd: -1,
        down_file_off: 0,
    };

    let probe = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, usize::MAX, 1, 8, true);
    let exp_bytes = probe.expert_r4_bytes(&desc).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 0, "expert_r4_bytes", "None".to_string())
    })?;
    let cap2 = exp_bytes * 2;

    let drain_idle = |c: &R4ExpertCache, step: u64| -> Result<(), SimFailure> {
        let mut iters = 0usize;
        while c.async_in_flight() > 0 {
            let worked = run_one_idle_repack_chunk();
            iters += 1;
            check_invariant(
                SUITE,
                scenario,
                seed,
                step,
                worked && iters < 10_000,
                "run_one_idle_repack_chunk drains all async chunks without stall",
                || format!("worked={worked} iters={iters} in_flight={}", c.async_in_flight()),
            )?;
        }
        Ok(())
    };

    let mut cache = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, cap2, 2, 8, true);
    cache.set_evict_policy(0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        cache.evict_min_age_epochs() == 1 && cache.evict_cooldown_epochs() == 0,
        "set_evict_policy clamps min_age_epochs >= 1 while allowing cooldown == 0",
        || format!("age={} cd={}", cache.evict_min_age_epochs(), cache.evict_cooldown_epochs()),
    )?;
    cache.set_evict_policy(16_000, 200);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        cache.evict_min_age_epochs() == 16_000
            && cache.evict_cooldown_epochs() == 200
            && !cache.has_free_slots(),
        "set_evict_policy wires 16000/200 and starts with zero free slots",
        || {
            format!(
                "age={} cd={} free={}",
                cache.evict_min_age_epochs(),
                cache.evict_cooldown_epochs(),
                cache.has_free_slots()
            )
        },
    )?;

    cache.prepare_async_stage(0, 0, desc).unwrap().enqueue();
    {
        let g1 = R4IdlePauseGuard::new();
        let g2 = R4IdlePauseGuard::new();
        let work_two = has_idle_repack_work();
        let ran_two = run_one_idle_repack_chunk();
        drop(g2);
        let work_one = has_idle_repack_work();
        let ran_one = run_one_idle_repack_chunk();
        drop(g1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            !work_two && !ran_two && !work_one && !ran_one && has_idle_repack_work(),
            "nested R4IdlePauseGuard strictly pauses idle repack until outermost guard drops",
            || {
                format!(
                    "two=({work_two},{ran_two}) one=({work_one},{ran_one}) after={}",
                    has_idle_repack_work()
                )
            },
        )?;
    }
    drain_idle(&cache, 4)?;
    cache.prepare_async_stage(0, 1, desc).unwrap().enqueue();
    drain_idle(&cache, 5)?;

    let blocked_full = cache.prepare_async_stage(1, 0, desc);
    let rec_ok = cache.recycle_slot_if_ready(0, 0);
    let rec_double = cache.recycle_slot_if_ready(0, 0);
    let rec_empty = cache.recycle_slot_if_ready(1, 0);
    let rec_oob = cache.recycle_slot_if_ready(99, 0) || cache.recycle_slot_if_ready(0, 99);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        blocked_full.is_none()
            && rec_ok
            && !rec_double
            && !rec_empty
            && !rec_oob
            && !cache.is_ready(0, 0)
            && cache.get_ready(0, 0).is_none()
            && cache.slot_hits(0, 0) == 0
            && cache.is_ready(0, 1)
            && cache.repacked_experts() == 1
            && cache.has_free_slots()
            && cache.evictions() == 0
            && cache.arena_bytes() == cap2,
        "recycle_slot_if_ready frees slot once (zero double-free), clears state/hits, and exposes has_free_slots",
        || {
            format!(
                "rec=({rec_ok},{rec_double},{rec_empty},{rec_oob}) repacked={} free={} evicts={} arena={}",
                cache.repacked_experts(),
                cache.has_free_slots(),
                cache.evictions(),
                cache.arena_bytes()
            )
        },
    )?;

    let h1 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
    let h2 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
    let st_reuse = cache.prepare_async_stage(1, 0, desc);
    let rec_building = cache.recycle_slot_if_ready(1, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        !h1
            && h2
            && st_reuse.is_some()
            && !rec_building
            && !cache.has_free_slots()
            && cache.evictions() == 0
            && cache.arena_bytes() == cap2,
        "free_slot_count bypasses age/cooldown/evict_min_hits immediately and blocks recycling SLOT_BUILDING",
        || {
            format!(
                "h=({h1},{h2}) some={} rec_bld={rec_building} free={} evicts={} arena={}",
                st_reuse.is_some(),
                cache.has_free_slots(),
                cache.evictions(),
                cache.arena_bytes()
            )
        },
    )?;
    st_reuse.unwrap().enqueue();
    drain_idle(&cache, 8)?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        cache.is_ready(1, 0)
            && cache.is_ready(0, 1)
            && !cache.is_ready(0, 0)
            && cache.repacked_experts() == 2
            && !cache.has_free_slots()
            && cache.evictions() == 0
            && cache.arena_bytes() == cap2,
        "recycled slot completes async repack cleanly with zero eviction and zero arena growth",
        || {
            format!(
                "repacked={} free={} evicts={} arena={}",
                cache.repacked_experts(),
                cache.has_free_slots(),
                cache.evictions(),
                cache.arena_bytes()
            )
        },
    )?;
    checks += 5;

    let pw_cache = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 1, 8, true);
    let pw_layers = [desc, desc];
    let b_pub = pw_cache.claim_prewarm_pairs(&[(0, 0)], &pw_layers, cap2);
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        b_pub.claimed_len() == 1 && !b_pub.is_empty(),
        "claim_prewarm_pairs claims 1 expert within budget",
        || format!("claimed={}", b_pub.claimed_len()),
    )?;
    pw_cache.publish_prewarm_batch(b_pub);
    let pw_rec = pw_cache.recycle_slot_if_ready(0, 0);
    let b_drop = pw_cache.claim_prewarm_pairs(&[(0, 1)], &pw_layers, cap2);
    let drop_claimed = b_drop.claimed_len();
    drop(b_drop);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        pw_rec
            && drop_claimed == 1
            && !pw_cache.is_ready(0, 0)
            && !pw_cache.is_ready(0, 1)
            && pw_cache.repacked_experts() == 0
            && pw_cache.has_free_slots(),
        "publish_prewarm_batch registers ev.resident for recycling and unpublished R4PrewarmBatch::drop returns free slot",
        || {
            format!(
                "pw_rec={pw_rec} drop_claimed={drop_claimed} repacked={} free={}",
                pw_cache.repacked_experts(),
                pw_cache.has_free_slots()
            )
        },
    )?;
    checks += 2;

    let cap3 = exp_bytes * 3;
    let chaos = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, cap3, 1, 8, true)
        .with_evict_policy(24, 6);
    let mut shadow_ready: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut recycles_done = 0u64;
    let mut evicts_seen = 0u64;
    let mut abandons_done = 0u64;
    for step in 0..64u64 {
        let adv = rng.range_usize(1, 10);
        for _ in 0..adv {
            chaos.advance_epoch();
        }
        let op = rng.next_usize(100);
        if op < 35 && !shadow_ready.is_empty() {
            let items: Vec<(usize, usize)> = shadow_ready.iter().copied().collect();
            let (il, eid) = items[rng.next_usize(items.len())];
            let ok1 = chaos.recycle_slot_if_ready(il, eid);
            let ok2 = chaos.recycle_slot_if_ready(il, eid);
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + step,
                ok1 && !ok2 && !chaos.is_ready(il, eid) && chaos.get_ready(il, eid).is_none(),
                "randomized recycle_slot_if_ready succeeds once and rejects immediate double-free",
                || format!("step={step} ({il},{eid}) ok1={ok1} ok2={ok2}"),
            )?;
            shadow_ready.remove(&(il, eid));
            recycles_done += 1;
        } else if op < 50 {
            let il = rng.next_usize(3);
            let eid = rng.next_usize(ne_sm);
            if !shadow_ready.contains(&(il, eid)) {
                let before_ev = chaos.evictions();
                if let Some(st) = chaos.prepare_async_stage(il, eid, desc) {
                    if chaos.evictions() > before_ev {
                        shadow_ready.retain(|&(ril, reid)| chaos.is_ready(ril, reid));
                        evicts_seen += 1;
                    }
                    drop(st);
                    abandons_done += 1;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        20 + step,
                        chaos.async_in_flight() == 0 && chaos.has_free_slots(),
                        "abandoned stage in chaos loop returns slot cleanly without leak",
                        || format!("step={step} in_flight={} free={}", chaos.async_in_flight(), chaos.has_free_slots()),
                    )?;
                }
            }
        } else {
            let il = rng.next_usize(3);
            let eid = rng.next_usize(ne_sm);
            if shadow_ready.contains(&(il, eid)) {
                let p = chaos.get_ready(il, eid);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + step,
                    p.is_some_and(|v| v.is_valid()),
                    "resident R4 slot always returns valid pointers via get_ready",
                    || format!("step={step} ({il},{eid})"),
                )?;
            } else {
                let had_free = chaos.has_free_slots();
                let before_ev = chaos.evictions();
                if let Some(st) = chaos.prepare_async_stage(il, eid, desc) {
                    let after_ev = chaos.evictions();
                    if had_free {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            20 + step,
                            after_ev == before_ev,
                            "staging with free slots never triggers spurious eviction",
                            || format!("step={step} ev={before_ev}->{after_ev}"),
                        )?;
                    } else if after_ev > before_ev {
                        shadow_ready.retain(|&(ril, reid)| chaos.is_ready(ril, reid));
                        evicts_seen += 1;
                    }
                    let rec_mid = chaos.recycle_slot_if_ready(il, eid);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        20 + step,
                        !rec_mid,
                        "cannot recycle expert while SLOT_BUILDING",
                        || format!("step={step} ({il},{eid})"),
                    )?;
                    st.enqueue();
                    drain_idle(&chaos, 20 + step)?;
                    shadow_ready.insert((il, eid));
                }
            }
        }

        let full_slots = chaos.arena_bytes() / exp_bytes;
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + step,
            chaos.arena_bytes() <= cap3
                && chaos.repacked_experts() == shadow_ready.len()
                && shadow_ready.len() <= 3
                && chaos.async_in_flight() == 0
                && (shadow_ready.len() < full_slots) == chaos.has_free_slots(),
            "randomized promote/recycle/evict preserves exact slot conservation with zero leaks",
            || {
                format!(
                    "step={step} arena={}/{cap3} repacked={} shadow={} full_slots={} free={}",
                    chaos.arena_bytes(),
                    chaos.repacked_experts(),
                    shadow_ready.len(),
                    full_slots,
                    chaos.has_free_slots()
                )
            },
        )?;
        for il in 0..3 {
            for eid in 0..ne_sm {
                let exp_r = shadow_ready.contains(&(il, eid));
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + step,
                    chaos.is_ready(il, eid) == exp_r,
                    "chaos shadow ready set matches R4ExpertCache::is_ready on every (il, eid)",
                    || format!("step={step} ({il},{eid}) got={} exp={exp_r}", chaos.is_ready(il, eid)),
                )?;
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        recycles_done >= 2 && (evicts_seen >= 1 || abandons_done >= 1),
        "randomized R4 chaos loop exercised recycling and eviction/abandon paths",
        || format!("recycles={recycles_done} evicts={evicts_seen} abandons={abandons_done}"),
    )?;
    checks += 3;

    Ok((checks, rng))
}

pub(super) fn run_dsv41_w5_part2_with_pool(
    seed: u64,
    mut rng: SimRng,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w5_r4_recycle_and_evict_dst";
    let mut checks = 0u64;
    let d2 = 512usize;
    let ff2 = 256usize;
    let ne2 = 4usize;
    let guard = TempFileGuard::new("dsv41_w5_r4_recycle", seed, "gguf");
    let (cfg2, g_l, u_l, d_l) = build_synthetic_2layer_moe_gguf(&guard, seed, d2, ff2, ne2)?;
    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 100, "open 2-layer gguf", e.to_string())
    })?;
    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg2, 4).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 100, "from_gguf raw", e.to_string())
    })?;
    moe_raw.set_use_r4(false);

    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg2, 4).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 100, "from_gguf r4", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    let e2_bytes = moe_r4.r4_expert_bytes(0).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 100, "r4_expert_bytes(0)", "None".to_string())
    })?;
    let cap_e2 = e2_bytes * 2;
    moe_r4.set_r4_evict_policy(16_000, 200);
    moe_r4.set_r4_limits_mode_ext(cap_e2, 1, 8, true, false);

    let profile = [100u64, 90, 0, 0, 0, 0, 0, 0];
    let vram_mask = [false; 8];
    let (sync_pw, _) =
        moe_r4.prewarm_r4_from_profile(&profile, &vram_mask, cap_e2, 2_000, 0, pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        101,
        sync_pw == 2 && moe_r4.r4_repacked_experts() == 2 && moe_r4.r4_arena_bytes() == cap_e2,
        "prewarm_r4_from_profile fills exact 2-slot budget and registers residents",
        || {
            format!(
                "sync_pw={sync_pw} repacked={} arena={}/{cap_e2}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_arena_bytes()
            )
        },
    )?;

    let cur: Vec<f32> = (0..d2).map(|_| rng.signed_f32(1.3)).collect();
    let job_e0 = vec![(0usize, vec![(0usize, 0.75f32)])];
    let job_e1 = vec![(1usize, vec![(0usize, 0.65f32)])];
    let mut out_raw_00 = vec![0.0f32; d2];
    let mut out_raw_01 = vec![0.0f32; d2];
    let mut out_raw_10 = vec![0.0f32; d2];
    moe_raw.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_raw_00, pool);
    moe_raw.eval_cpu_jobs(0, &cur, 1, &job_e1, 7.0, &mut out_raw_01, pool);
    moe_raw.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_raw_10, pool);

    let mut out_r4 = vec![0.0f32; d2];
    for _ in 0..4 {
        moe_r4.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_r4, pool);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        102,
        moe_r4.r4_repacked_experts() == 2 && moe_r4.r4_arena_bytes() == cap_e2,
        "preserved 16000/200 eviction policy blocks premature eviction of prewarmed slots",
        || format!("repacked={} arena={}", moe_r4.r4_repacked_experts(), moe_r4.r4_arena_bytes()),
    )?;

    let m_rec1 = moe_r4.recycle_r4_expert(0, 0);
    let m_rec2 = moe_r4.recycle_r4_expert(0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        103,
        m_rec1 && !m_rec2 && moe_r4.r4_repacked_experts() == 1,
        "CpuMoeExperts::recycle_r4_expert recycles prewarmed (0,0) once cleanly",
        || format!("m_rec=({m_rec1},{m_rec2}) repacked={}", moe_r4.r4_repacked_experts()),
    )?;

    moe_r4.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_r4, pool);
    let idle_reuse = moe_r4.wait_r4_repack_idle(Duration::from_secs(3));
    check_invariant(
        SUITE,
        scenario,
        seed,
        104,
        idle_reuse && moe_r4.r4_repacked_experts() >= 2,
        "layer-1 (1,0) immediately reuses recycled (0,0) slot without waiting on 16000-epoch age gate",
        || format!("idle_reuse={idle_reuse} repacked={}", moe_r4.r4_repacked_experts()),
    )?;

    let (hits_before, _, _) = moe_r4.r4_hit_stats();
    let mut out_10_r4 = vec![0.0f32; d2];
    let mut out_01_r4 = vec![0.0f32; d2];
    let mut out_00_fb = vec![0.0f32; d2];
    moe_r4.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_10_r4, pool);
    let (hits_after_10, _, _) = moe_r4.r4_hit_stats();
    moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e1, 7.0, &mut out_01_r4, pool);
    let (hits_after_01, _, _) = moe_r4.r4_hit_stats();
    moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_00_fb, pool);
    let (hits_after_00, _, _) = moe_r4.r4_hit_stats();

    check_invariant(
        SUITE,
        scenario,
        seed,
        105,
        hits_after_10 == hits_before + 1
            && hits_after_01 == hits_after_10 + 1
            && hits_after_00 == hits_after_01
            && moe_r4.r4_arena_bytes() == cap_e2,
        "(1,0) and (0,1) serve R4 hits while recycled (0,0) falls back to raw with zero arena growth",
        || {
            format!(
                "hits={hits_before}->{hits_after_10}->{hits_after_01}->{hits_after_00} arena={}/{cap_e2}",
                moe_r4.r4_arena_bytes()
            )
        },
    )?;

    let w_l0 = MoeRawWeights {
        d: d2,
        ff: ff2,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_l[0],
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_l[0],
        down_ty: GgmlType::IQ1_M,
        down_all: &d_l[0],
        clamp: 7.0,
    };
    let w_l1 = MoeRawWeights {
        d: d2,
        ff: ff2,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_l[1],
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_l[1],
        down_ty: GgmlType::IQ1_M,
        down_all: &d_l[1],
        clamp: 7.0,
    };
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        106,
        "reused slot (1,0) matches layer-1 raw weights cleanly (zero stale (0,0) bytes)",
        &w_l1,
        &cur,
        1,
        &job_e0,
        &out_10_r4,
        &out_raw_10,
        1e-4,
        1e-4,
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        107,
        "surviving resident (0,1) matches layer-0 raw weights cleanly",
        &w_l0,
        &cur,
        1,
        &job_e1,
        &out_01_r4,
        &out_raw_01,
        1e-4,
        1e-4,
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        108,
        "recycled (0,0) raw fallback matches layer-0 raw weights cleanly (zero dangling R4 ptr)",
        &w_l0,
        &cur,
        1,
        &job_e0,
        &out_00_fb,
        &out_raw_00,
        1e-4,
        1e-4,
    )?;
    checks += 5;

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(checks)
}

pub(super) fn run_dsv41_optane_dax_r4_tiering_dst(
    seed: u64,
    ticks: u64,
    _is_heavy: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_optane_dax_r4_tiering_dst";
    let mut rng = SimRng::new(seed ^ 0x0DA8_A401);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0xDA80_71E4_0001_0007u64;
    let mut mix_u64 = |v: u64| {
        trace_hash ^= v.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        trace_hash = trace_hash.rotate_left(27).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    };

    let sample_mountinfo = concat!(
        "28 1 0:25 / / rw,relatime shared:1 - zfs rpool/root rw,xattr,posixacl\n",
        "95 28 0:42 / /data rw,noatime shared:30 - zfs data/models rw,xattr,posixacl\n",
        "123 28 254:0 / /optane-pool rw,noatime,nodiratime shared:45 - xfs /dev/mapper/optane-pool rw,attr2,dax=always,inode64,noquota\n",
        "124 123 254:1 / /optane-pool/nodax rw,noatime shared:46 - xfs /dev/mapper/optane-sub1 rw,dax=never,inode64\n",
        "125 123 254:2 / /optane-pool/inode rw,noatime shared:47 - xfs /dev/mapper/optane-sub2 rw,dax=inode,inode64\n",
        "126 28 254:3 / /mnt/optane\\040legacy rw,noatime shared:48 - ext4 /dev/pmem0 rw,dax\n",
        "127 28 254:4 / /mnt/over rw,noatime shared:49 - xfs /dev/pmem1 rw,dax=always\n",
        "128 127 254:5 / /mnt/over rw,noatime shared:50 - xfs /dev/pmem2 rw,dax=never\n",
    );
    let mi_ok = parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool/models/dsv41.gguf"))
        && parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool"))
        && parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool/"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool2/models/dsv41.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool/nodax/a.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool/inode/a.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/data/models/dsv41.gguf"))
        && parse_mountinfo_is_dax(sample_mountinfo, Path::new("/mnt/optane legacy/model.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/mnt/over/model.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("relative/model.gguf"));
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        mi_ok,
        "parse_mountinfo_is_dax detects dax/dax=always with exact mountpoint boundaries and rejects dax=never/dax=inode/prefix collisions",
        || "mountinfo FSDAX parser invariant failed".to_string(),
    )?;
    checks += 1;

    let node0_text = concat!(
        "Node 0 MemTotal:       133851136 kB\n",
        "Node 0 MemFree:        120000000 kB\n",
        "Node 0 Active(file):     4000000 kB\n",
        "Node 0 Inactive(file):   2000000 kB\n",
        "Node 0 SReclaimable:     1000000 kB\n",
    );
    let parsed_n0 = parse_node0_meminfo_bytes(node0_text);
    let exp_n0_total = 133_851_136usize * 1024;
    let exp_n0_avail = (120_000_000usize + 4_000_000 + 2_000_000 + 1_000_000) * 1024;
    let node0_fallback_text = concat!(
        "Node 0 MemTotal:       67108864 kB\n",
        "Node 0 MemFree:        50000000 kB\n",
        "Node 0 FilePages:       5000000 kB\n",
        "Node 0 SReclaimable:     500000 kB\n",
    );
    let parsed_n0_fb = parse_node0_meminfo_bytes(node0_fallback_text);
    let proc_text = concat!(
        "MemTotal:       163840000 kB\n",
        "MemFree:        140000000 kB\n",
        "MemAvailable:   148000000 kB\n",
    );
    let parsed_proc = parse_proc_meminfo_avail_bytes(proc_text);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        parsed_n0 == Some((exp_n0_total, exp_n0_avail))
            && parsed_n0_fb == Some((67_108_864 * 1024, 55_500_000 * 1024))
            && parsed_proc == Some((163_840_000 * 1024, 148_000_000 * 1024))
            && parse_node0_meminfo_bytes("").is_none()
            && parse_proc_meminfo_avail_bytes("MemFree: 100 kB\n").is_none(),
        "Node-0 and /proc/meminfo parsers compute exact Zone-A available bytes",
        || format!("n0={parsed_n0:?} fb={parsed_n0_fb:?} proc={parsed_proc:?}"),
    )?;
    checks += 1;

    let def_cfg = Dsv41RuntimeConfig::default();
    let auto_cfg = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_BACKING_STORAGE" => Some("optane".to_string()),
        "TI_DSV41_R4_MAX_MIB" => Some("auto".to_string()),
        "TI_DSV41_R4_DAX_CAP_MIB" => Some("110592".to_string()),
        "TI_DSV41_R4_ZONE_A_RESERVE_MIB" => Some("16384".to_string()),
        "TI_DSV41_R4_COLD_WINDOW" => Some("4000".to_string()),
        "TI_DSV41_R4_COLD_STEP_CAP" => Some("2".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "parse valid DAX config", e))?;
    let expl_cfg = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_MAX_MIB" => Some("24576".to_string()),
        "TI_DSV41_R4_COLD_WINDOW" => Some("0".to_string()),
        "TI_DSV41_R4_COLD_STEP_CAP" => Some("0".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "parse explicit R4 config", e))?;
    let bad_backing = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_BACKING_STORAGE" {
            Some("nvme".to_string())
        } else {
            None
        }
    });
    let bad_res = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_ZONE_A_RESERVE_MIB" {
            Some("512".to_string())
        } else {
            None
        }
    });
    let bad_cap = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_DAX_CAP_MIB" {
            Some("300000".to_string())
        } else {
            None
        }
    });
    let bad_step = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_COLD_STEP_CAP" {
            Some("99".to_string())
        } else {
            None
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        def_cfg.backing_storage == BackingStoragePolicy::Auto
            && !def_cfg.r4_max_mib_explicit
            && def_cfg.r4_dax_cap_mib == DEFAULT_R4_DAX_CAP_MIB
            && def_cfg.r4_zone_a_reserve_mib == DEFAULT_R4_ZONE_A_RESERVE_MIB
            && def_cfg.r4_cold_window_epochs.is_none()
            && def_cfg.r4_cold_step_cap.is_none()
            && auto_cfg.backing_storage == BackingStoragePolicy::Dax
            && !auto_cfg.r4_max_mib_explicit
            && auto_cfg.r4_dax_cap_mib == 110_592
            && auto_cfg.r4_zone_a_reserve_mib == 16_384
            && auto_cfg.r4_cold_window_epochs == Some(4000)
            && auto_cfg.r4_cold_step_cap == Some(2)
            && expl_cfg.r4_max_mib_explicit
            && expl_cfg.r4_max_mib == 24_576
            && expl_cfg.r4_cold_window_epochs == Some(0)
            && expl_cfg.r4_cold_step_cap == Some(0)
            && bad_backing.is_err()
            && bad_res.is_err()
            && bad_cap.is_err()
            && bad_step.is_err(),
        "Optane DAX / Zone-A config env parsing and validation enforce all bounds",
        || "DAX config parse/validate invariant failed".to_string(),
    )?;
    checks += 1;

    let pc_off = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: false,
            dspark_active: false,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let pc_hyb = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: false,
            dspark_active: true,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let dax_off = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: false,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let dax_hyb = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: true,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let dax_small = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: false,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(6_000),
        },
    );
    let dax_tight = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: false,
            zone_a_avail_mib: Some(DEFAULT_R4_ZONE_A_RESERVE_MIB.saturating_sub(1_000)),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let dax_expl = compute_r4_budget_plan(
        &expl_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: true,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        !pc_off.effective_dax
            && pc_off.budget_mib == DEFAULT_R4_MAX_MIB
            && pc_off.cold_window_epochs == 0
            && pc_off.cold_step_cap == 0
            && !pc_hyb.effective_dax
            && pc_hyb.budget_mib == DSPARK_HYBRID_TARGET_R4_MAX_MIB
            && dax_off.effective_dax
            && dax_off.budget_mib
                == (124_928 - DEFAULT_R4_ZONE_A_RESERVE_MIB)
                    .min(DEFAULT_R4_DAX_CAP_MIB)
                    .min(116_580)
            && dax_off.cold_window_epochs == DEFAULT_DAX_R4_COLD_WINDOW_EPOCHS
            && dax_off.cold_step_cap == DEFAULT_DAX_R4_COLD_STEP_CAP
            && dax_hyb.effective_dax
            && dax_hyb.dspark_reserved_mib == DEFAULT_R4_DSPARK_RESERVE_MIB
            && dax_hyb.budget_mib
                == 124_928 - DEFAULT_R4_ZONE_A_RESERVE_MIB - DEFAULT_R4_DSPARK_RESERVE_MIB
            && dax_small.budget_mib == 6_000
            && dax_tight.budget_mib == 0
            && dax_expl.budget_mib == 24_576
            && dax_expl.cold_window_epochs == 0
            && dax_expl.cold_step_cap == 0,
        "compute_r4_budget_plan preserves /data PageCache caps and auto-sizes FSDAX Zone-A budgets with zero Zone-B spill",
        || {
            format!(
                "pc_off={pc_off:?} pc_hyb={pc_hyb:?} dax_off={dax_off:?} dax_hyb={dax_hyb:?} small={dax_small:?} tight={dax_tight:?}"
            )
        },
    )?;
    checks += 1;

    let post_dspark_alloc = compute_post_dspark_r4_budget_plan(
        &def_cfg,
        20_000,
        true,
        Some(124_928 - 20_000 - 3_500),
        Some(116_580),
    );
    let post_dspark_pending = compute_post_dspark_r4_budget_plan(
        &def_cfg,
        20_000,
        false,
        Some(124_928 - 20_000),
        Some(116_580),
    );
    let post_dspark_late = compute_post_dspark_r4_budget_plan(
        &def_cfg,
        20_000,
        true,
        Some(124_928 - 20_000 - 4_500),
        Some(116_580),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        post_dspark_alloc.budget_mib == 124_928 - 3_500 - DEFAULT_R4_ZONE_A_RESERVE_MIB
            && post_dspark_alloc.budget_mib >= dax_hyb.budget_mib
            && post_dspark_pending.budget_mib == dax_hyb.budget_mib
            && post_dspark_late.budget_mib == 124_928 - 4_500 - DEFAULT_R4_ZONE_A_RESERVE_MIB
            && post_dspark_late.budget_mib < dax_off.budget_mib,
        "compute_post_dspark_r4_budget_plan adds back prewarmed R4 arena and avoids double-subtracting live DSpark THP",
        || {
            format!(
                "alloc={post_dspark_alloc:?} pending={post_dspark_pending:?} late={post_dspark_late:?} hyb={dax_hyb:?}"
            )
        },
    )?;
    checks += 1;

    for i in 0..64u64 {
        let avail = rng.range_usize(0, 140_000);
        let model_mib = rng.range_usize(4_096, 280_000);
        let p_off = compute_r4_budget_plan(
            &def_cfg,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: false,
                zone_a_avail_mib: Some(avail),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let p_hyb = compute_r4_budget_plan(
            &def_cfg,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: true,
                zone_a_avail_mib: Some(avail),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let p_more = compute_r4_budget_plan(
            &def_cfg,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: false,
                zone_a_avail_mib: Some(avail + 4_096),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let safe_off = avail < DEFAULT_R4_ZONE_A_RESERVE_MIB && p_off.budget_mib == 0
            || (avail >= DEFAULT_R4_ZONE_A_RESERVE_MIB
                && p_off.budget_mib + DEFAULT_R4_ZONE_A_RESERVE_MIB <= avail);
        let res_hyb = DEFAULT_R4_ZONE_A_RESERVE_MIB + DEFAULT_R4_DSPARK_RESERVE_MIB;
        let safe_hyb = avail < res_hyb && p_hyb.budget_mib == 0
            || (avail >= res_hyb && p_hyb.budget_mib + res_hyb <= avail);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + i,
            safe_off
                && safe_hyb
                && p_off.budget_mib <= DEFAULT_R4_DAX_CAP_MIB
                && p_off.budget_mib <= model_mib
                && p_hyb.budget_mib <= p_off.budget_mib
                && p_more.budget_mib >= p_off.budget_mib,
            "randomized FSDAX Zone-A budget sweep stays strictly within Node-0 headroom, cap, model footprint, and monotonic bounds",
            || format!("avail={avail} model={model_mib} off={p_off:?} hyb={p_hyb:?}"),
        )?;
        mix_u64(p_off.budget_mib as u64);
        mix_u64(p_hyb.budget_mib as u64);
        checks += 1;
    }

    let q_ok = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::MXFP4,
    ]
    .iter()
    .all(|&ty| {
        let s = expert_quant_support(ty);
        s.cpu_raw && s.cpu_r4 && s.gpu_raw && s.gpu_soa16
    })
        && [GgmlType::IQ4_XS, GgmlType::Q4_K].iter().all(|&ty| {
            let s = expert_quant_support(ty);
            !s.cpu_raw && !s.cpu_r4 && !s.gpu_raw && !s.gpu_soa16
        });
    check_invariant(
        SUITE,
        scenario,
        seed,
        80,
        q_ok,
        "expert_quant_support matrix classifies supported IQ1_M..IQ3_S/MXFP4 vs unimplemented quants",
        || "quant capability matrix mismatch".to_string(),
    )?;
    checks += 1;

    let n_layers = 4usize;
    let n_expert = 32usize;
    let d = 256usize;
    let ff = 256usize;
    let row_bytes = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let mat_bytes = ff * row_bytes;
    let mut layer_bufs: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::with_capacity(n_layers);
    for il in 0..n_layers {
        let mut g = vec![0u8; n_expert * mat_bytes];
        let mut u = vec![0u8; n_expert * mat_bytes];
        let mut dn = vec![0u8; n_expert * mat_bytes];
        for b in 0..g.len() {
            g[b] = ((b.wrapping_mul(31) ^ (il * 17)) & 0xff) as u8;
            u[b] = ((b.wrapping_mul(13) ^ (il * 29)) & 0xff) as u8;
            dn[b] = ((b.wrapping_mul(7) ^ (il * 43)) & 0xff) as u8;
        }
        layer_bufs.push((g, u, dn));
    }
    let slices: Vec<RawLayerSlices<'_>> = layer_bufs
        .iter()
        .map(|(g, u, dn)| RawLayerSlices {
            gate: g.as_slice(),
            gate_ty: GgmlType::IQ2_XXS,
            gate_mat_bytes: mat_bytes,
            up: u.as_slice(),
            up_ty: GgmlType::IQ2_XXS,
            up_mat_bytes: mat_bytes,
            down: dn.as_slice(),
            down_ty: GgmlType::IQ2_XXS,
            down_mat_bytes: mat_bytes,
        })
        .collect();

    let probe = R4ExpertCache::with_limits(n_layers, n_expert, d, ff, usize::MAX, 2, 8);
    let per_exp_r4 = probe.expert_r4_bytes_checked(&slices[0]).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 80, "expert_r4_bytes_checked", "None".to_string())
    })?;
    let cap_8 = per_exp_r4 * 8;
    let mut cache = R4ExpertCache::with_limits_mode_ext(
        n_layers, n_expert, d, ff, cap_8, 2, 8, true, false,
    )
    .with_evict_policy(32, 4)
    .with_cold_tail_policy(48, 1);
    cache.set_backing_is_dax(true);

    cache.advance_epoch();
    let burst_elig = cache.record_hit_and_check_async_eligible(0, 31, 6, per_exp_r4);
    let burst_hits = cache.slot_hits(0, 31);
    check_invariant(
        SUITE,
        scenario,
        seed,
        81,
        !burst_elig && burst_hits == 1,
        "cold_step_hit_cap=1 caps single-step multi-token burst so 1-step cold expert cannot bypass admission",
        || format!("burst_elig={burst_elig} burst_hits={burst_hits}"),
    )?;
    checks += 1;

    for rep in 0..6u64 {
        for _ in 0..60 {
            cache.advance_epoch();
        }
        let sparse_elig = cache.record_hit_and_check_async_eligible(0, 30, 3, per_exp_r4);
        let sparse_hits = cache.slot_hits(0, 30);
        check_invariant(
            SUITE,
            scenario,
            seed,
            82 + rep,
            !sparse_elig && sparse_hits == 1,
            "cold_hit_window_epochs expires sparse cold Optane touches so hits never accumulate across long sessions",
            || format!("rep={rep} sparse_elig={sparse_elig} sparse_hits={sparse_hits}"),
        )?;
        checks += 1;
    }

    let hot_pairs: Vec<(usize, usize)> = (0..n_layers)
        .flat_map(|il| [(il, 0usize), (il, 1usize)])
        .collect();
    let prewarmed_n = cache
        .prewarm_pairs_checked(&hot_pairs, &slices, cap_8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 89, "prewarm_pairs_checked", e))?;

    let snap_init = cache.snapshot();
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        prewarmed_n == 8
            && snap_init.repacked_experts == 8
            && snap_init.arena_bytes == cap_8
            && snap_init.backing_is_dax
            && snap_init.cold_window_epochs == 48
            && snap_init.cold_step_cap == 1,
        "Zone-A prewarm fills exact 8-expert DAX cache budget with expected snapshot metadata",
        || format!("prewarmed_n={prewarmed_n} snap_init={snap_init:?} cap_8={cap_8}"),
    )?;
    checks += 1;

    for _ in 0..60 {
        cache.advance_epoch();
    }
    for &(il, eid) in &hot_pairs {
        let _ = cache.get_ready(il, eid);
    }

    let n_steps = ticks.clamp(64, 160);
    let mut cold_last_visit = [0u64; 16];
    let mut cold_false_promotions = 0u64;
    let mut shift_promoted_seen = false;
    for step in 1..=n_steps {
        cache.advance_epoch();
        let cur_ep = step;

        for &(il, eid) in &hot_pairs[1..] {
            let ready = cache.get_ready(il, eid).is_some();
            mix_u64(ready as u64);
        }

        let cold_slot = (step as usize) % 16;
        if cold_last_visit[cold_slot] == 0 || cur_ep.saturating_sub(cold_last_visit[cold_slot]) > 50 {
            let cold_eid = 16 + cold_slot;
            let cold_il = rng.next_usize(n_layers);
            let m_tok = 1 + rng.next_usize(4);
            let elig = cache.record_hit_and_check_async_eligible(cold_il, cold_eid, m_tok, per_exp_r4);
            if elig || cache.slot_hits(cold_il, cold_eid) != 1 {
                cold_false_promotions += 1;
            }
            cold_last_visit[cold_slot] = cur_ep;
            mix_u64((cold_il as u64) << 16 | (cold_eid as u64) << 4 | (elig as u64));
        }

        if (40..=44).contains(&step) {
            let elig_hot = cache.record_hit_and_check_async_eligible(3, 5, 1, per_exp_r4);
            if elig_hot {
                shift_promoted_seen = true;
            }
            mix_u64(0x5A00 | (elig_hot as u64) | ((cache.slot_hits(3, 5) as u64) << 4));
        }

        let snap = cache.snapshot();
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + step,
            snap.arena_bytes <= cap_8 && snap.repacked_experts <= 8,
            "Zone-A R4 arena stays strictly within budget during Zipf + cold-tail stream",
            || format!("step={step} snap={snap:?} cap_8={cap_8}"),
        )?;
        mix_u64(snap.arena_bytes as u64);
        checks += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        300,
        cold_false_promotions == 0 && shift_promoted_seen,
        "sparse cold Optane tail produces zero spurious promotions while genuinely hot shifting expert reaches eviction admission",
        || format!("cold_false_promotions={cold_false_promotions} shift_promoted_seen={shift_promoted_seen}"),
    )?;
    checks += 1;

    let shrunk = cache.shrink_budget_bytes(cap_8 - per_exp_r4);
    let snap_shrunk = cache.snapshot();
    let rec_ok = cache.recycle_slot_if_ready(0, 0);
    cache.advance_epoch();
    let free_hit1 = cache.record_hit_and_check_async_eligible(2, 10, 1, per_exp_r4);
    cache.advance_epoch();
    let free_hit2 = cache.record_hit_and_check_async_eligible(2, 10, 1, per_exp_r4);
    check_invariant(
        SUITE,
        scenario,
        seed,
        301,
        shrunk
            && snap_shrunk.budget_bytes == cap_8 - per_exp_r4
            && snap_shrunk.repacked_experts == 8
            && rec_ok
            && cache.has_free_slots()
            && !free_hit1
            && free_hit2
            && cache.slot_hits(2, 10) == 2,
        "shrink_budget_bytes clamps cap in-place without wiping repacked experts and recycled free slots admit at min_hits",
        || {
            format!(
                "shrunk={shrunk} snap={snap_shrunk:?} rec={rec_ok} free={} h1={free_hit1} h2={free_hit2}",
                cache.has_free_slots()
            )
        },
    )?;
    mix_u64((snap_shrunk.budget_bytes as u64) ^ ((free_hit2 as u64) << 1));
    checks += 1;

    let sync_cache = R4ExpertCache::with_limits(1, n_expert, d, ff, cap_8, 1, 8);
    let sync_before = sync_cache.snapshot().raw_repack_reads;
    let sync_ok = sync_cache
        .try_get_or_repack_checked(0, 0, &slices[0])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 302, "try_get_or_repack_checked", e))?;
    let sync_after = sync_cache.snapshot().raw_repack_reads;
    check_invariant(
        SUITE,
        scenario,
        seed,
        302,
        sync_ok && sync_after == sync_before + 1,
        "sync publish_batch increments raw_repack_reads for DAX Optane read telemetry",
        || format!("sync_ok={sync_ok} reads={sync_before}->{sync_after}"),
    )?;
    mix_u64(sync_after as u64);
    checks += 1;

    for (qi, (q_ty, model_mib)) in [
        (GgmlType::IQ3_S, 222_720usize),
        (GgmlType::MXFP4, 275_456usize),
    ]
    .into_iter()
    .enumerate()
    {
        let mut q_cfg = Dsv41RuntimeConfig::default();
        q_cfg.backing_storage = BackingStoragePolicy::Dax;
        q_cfg.r4_dax_cap_mib = 98_304;
        q_cfg.r4_zone_a_reserve_mib = DEFAULT_R4_ZONE_A_RESERVE_MIB;
        q_cfg.vram_cap_mib = Some(21_100);
        q_cfg.optane_max_gb_s = 10.5;
        let q_valid = q_cfg.validate().is_ok();
        let zone_a_avail = 116_000usize + rng.next_usize(12_000);
        let plan_off = compute_r4_budget_plan(
            &q_cfg,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: false,
                zone_a_avail_mib: Some(zone_a_avail),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let plan_hyb = compute_r4_budget_plan(
            &q_cfg,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: true,
                zone_a_avail_mib: Some(zone_a_avail),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let zone_b_spill_off = plan_off
            .budget_mib
            .saturating_add(DEFAULT_R4_ZONE_A_RESERVE_MIB)
            .saturating_sub(zone_a_avail);
        let zone_b_spill_hyb = plan_hyb
            .budget_mib
            .saturating_add(DEFAULT_R4_ZONE_A_RESERVE_MIB + DEFAULT_R4_DSPARK_RESERVE_MIB)
            .saturating_sub(zone_a_avail);
        let vram_cap_b = q_cfg.effective_vram_hard_cap_bytes();
        let sys_ram_est_mib = plan_off.budget_mib + DEFAULT_R4_ZONE_A_RESERVE_MIB;
        check_invariant(
            SUITE,
            scenario,
            seed,
            303 + qi as u64,
            q_valid
                && plan_off.effective_dax
                && !plan_off.evict_pagecache
                && zone_b_spill_off == 0
                && zone_b_spill_hyb == 0
                && plan_off.budget_mib <= q_cfg.r4_dax_cap_mib
                && plan_hyb.budget_mib <= plan_off.budget_mib
                && vram_cap_b <= 21_504usize * 1024 * 1024
                && sys_ram_est_mib <= 145_000,
            "3-tier IQ3_S/MXFP4 FSDAX budget maintains zero Zone-B spill, <=21 GiB VRAM, and <=145 GiB SysRAM",
            || {
                format!(
                    "ty={q_ty:?} avail={zone_a_avail} off={plan_off:?} hyb={plan_hyb:?} vram_b={vram_cap_b}"
                )
            },
        )?;
        mix_u64((plan_off.budget_mib as u64) ^ ((plan_hyb.budget_mib as u64) << 16));

        let q_rb = q_ty.nbytes(d).unwrap();
        let q_mat_bytes = ff * q_rb;
        let q_g = vec![0x3Cu8; 4 * q_mat_bytes];
        let q_u = vec![0x5Au8; 4 * q_mat_bytes];
        let q_dn = vec![0x66u8; 4 * q_mat_bytes];
        let q_slice = RawLayerSlices {
            gate: &q_g,
            gate_ty: q_ty,
            gate_mat_bytes: q_mat_bytes,
            up: &q_u,
            up_ty: q_ty,
            up_mat_bytes: q_mat_bytes,
            down: &q_dn,
            down_ty: q_ty,
            down_mat_bytes: q_mat_bytes,
        };
        let q_probe = R4ExpertCache::with_limits(1, 4, d, ff, usize::MAX, 1, 8);
        let q_exp_b = q_probe.expert_r4_bytes_checked(&q_slice).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                305 + qi as u64,
                "expert_r4_bytes_checked IQ3_S/MXFP4",
                "None".to_string(),
            )
        })?;
        let mut q_cache = R4ExpertCache::with_limits(1, 4, d, ff, q_exp_b * 2, 1, 8);
        q_cache.set_backing_is_dax(true);
        q_cache.set_optane_max_gb_s(10.5);
        let q_pw = q_cache
            .prewarm_pairs_checked(&[(0, 0), (0, 1), (0, 2)], &[q_slice], q_exp_b * 2)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 305 + qi as u64, "prewarm IQ3_S/MXFP4", e))?;
        let q_snap = q_cache.snapshot();
        check_invariant(
            SUITE,
            scenario,
            seed,
            305 + qi as u64,
            q_pw == 2
                && q_snap.repacked_experts == 2
                && q_snap.arena_bytes == q_exp_b * 2
                && q_cache.is_ready(0, 0)
                && q_cache.is_ready(0, 1)
                && !q_cache.is_ready(0, 2),
            "IQ3_S/MXFP4 R4ExpertCache repacks cleanly within strict Zone-A arena cap",
            || format!("ty={q_ty:?} q_pw={q_pw} exp_b={q_exp_b} snap={q_snap:?}"),
        )?;
        mix_u64((q_exp_b as u64) ^ (q_snap.arena_bytes as u64));
        checks += 2;
    }

    let pacer_clamped = OptaneDaxPacer::new(99.0, 250);
    let mut pacer = OptaneDaxPacer::new(10.5, 250);
    let max_hard_bps = (HARD_OPTANE_MAX_GB_S as f64 * 1_000_000_000.0) as u64;
    let mut now_ns = 1_000_000u64;
    let mut admitted = 0u64;
    let mut throttled = 0u64;
    let exp_bytes = 15_100_000u64;
    for step in 0..48u64 {
        let burst_n = 10 + (rng.next_usize(20) as u64);
        pacer.record_read(burst_n * exp_bytes, now_ns);
        if pacer.allow_admission(exp_bytes, now_ns) {
            admitted += 1;
        } else {
            throttled += 1;
        }
        now_ns = now_ns.saturating_add(if step % 24 == 23 { 1_200_000_000 } else { 1_000_000 });
    }
    now_ns = now_ns.saturating_add(1_200_000_000);
    let recovered = pacer.allow_admission(exp_bytes, now_ns);
    check_invariant(
        SUITE,
        scenario,
        seed,
        307,
        pacer_clamped.max_bytes_per_sec() == max_hard_bps
            && pacer.max_bytes_per_sec() <= max_hard_bps
            && throttled > 0
            && pacer.throttled_admissions() == throttled
            && admitted > 0
            && recovered
            && pacer.utilization(now_ns) <= 1.0,
        "OptaneDaxPacer clamps to <=11.0 GB/s, throttles cold bursts above cap, and recovers after window drain",
        || {
            format!(
                "clamped_bps={} pacer_bps={} adm={admitted} thr={throttled} rec={recovered}",
                pacer_clamped.max_bytes_per_sec(),
                pacer.max_bytes_per_sec()
            )
        },
    )?;
    mix_u64((admitted << 16) ^ throttled ^ pacer.total_read_bytes());
    checks += 1;

    let mut h1_cfg = Dsv41RuntimeConfig::default();
    h1_cfg.backing_storage = BackingStoragePolicy::PageCache;
    h1_cfg.r4_evict_pagecache = true;
    h1_cfg.r4_max_mib = 96_000;
    h1_cfg.r4_max_mib_explicit = true;
    let h1_plan = compute_r4_budget_plan(
        &h1_cfg,
        R4BudgetInput {
            detected_dax: false,
            dspark_active: false,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(180_000),
        },
    );
    let h1_tight = compute_r4_budget_plan(
        &h1_cfg,
        R4BudgetInput {
            detected_dax: false,
            dspark_active: true,
            zone_a_avail_mib: Some(80_000),
            model_non_vram_r4_mib: Some(180_000),
        },
    );
    let h1_post = compute_post_dspark_r4_budget_plan_for_backing(
        &h1_cfg,
        false,
        8_192,
        true,
        Some(110_000),
        Some(180_000),
    );
    let base_pc_plan = compute_r4_budget_plan(
        &Dsv41RuntimeConfig::default(),
        R4BudgetInput {
            detected_dax: false,
            dspark_active: false,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(180_000),
        },
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        308,
        h1_plan.evict_pagecache
            && !h1_plan.effective_dax
            && h1_plan.budget_mib == 96_000
            && h1_tight.evict_pagecache
            && h1_tight.budget_mib == 80_000 - DEFAULT_R4_ZONE_A_RESERVE_MIB - DEFAULT_R4_DSPARK_RESERVE_MIB
            && h1_post.evict_pagecache
            && h1_post.budget_mib == 96_000
            && !base_pc_plan.evict_pagecache
            && base_pc_plan.budget_mib == DEFAULT_R4_MAX_MIB,
        "H1 PageCache-evict mode unlocks Zone-A R4 budget safely while baseline remains conservative 12 GiB",
        || format!("h1={h1_plan:?} tight={h1_tight:?} post={h1_post:?} base={base_pc_plan:?}"),
    )?;
    mix_u64((h1_plan.budget_mib as u64) ^ ((h1_tight.budget_mib as u64) << 16));
    checks += 1;

    let def_cfg = Dsv41RuntimeConfig::default();
    let mut cfg_vcap_ok = Dsv41RuntimeConfig::default();
    cfg_vcap_ok.vram_cap_mib = Some(21_200);
    cfg_vcap_ok.decode_mt_pcie_min_mult = 2;
    cfg_vcap_ok.optane_max_gb_s = 10.5;
    let mut cfg_vcap_lo = Dsv41RuntimeConfig::default();
    cfg_vcap_lo.vram_cap_mib = Some(DSV41_VRAM_HARD_CAP_MIN_MIB - 1);
    let mut cfg_vcap_hi = Dsv41RuntimeConfig::default();
    cfg_vcap_hi.vram_cap_mib = Some(DSV41_VRAM_HARD_CAP_MAX_MIB + 1);
    let mut cfg_mult_bad0 = Dsv41RuntimeConfig::default();
    cfg_mult_bad0.decode_mt_pcie_min_mult = 0;
    let mut cfg_mult_bad9 = Dsv41RuntimeConfig::default();
    cfg_mult_bad9.decode_mt_pcie_min_mult = 9;
    let mut cfg_opt_lo = Dsv41RuntimeConfig::default();
    cfg_opt_lo.optane_max_gb_s = 0.5;
    let mut cfg_opt_hi = Dsv41RuntimeConfig::default();
    cfg_opt_hi.optane_max_gb_s = HARD_OPTANE_MAX_GB_S + 0.5;
    check_invariant(
        SUITE,
        scenario,
        seed,
        309,
        def_cfg.effective_vram_hard_cap_bytes() == DSV41_VRAM_HARD_CAP_BYTES
            && cfg_vcap_ok.validate().is_ok()
            && cfg_vcap_ok.effective_vram_hard_cap_bytes() == 21_200usize * 1024 * 1024
            && cfg_vcap_ok.effective_vram_hard_cap_bytes() < 21_504usize * 1024 * 1024
            && cfg_vcap_lo.validate().is_err()
            && cfg_vcap_hi.validate().is_err()
            && cfg_mult_bad0.validate().is_err()
            && cfg_mult_bad9.validate().is_err()
            && cfg_opt_lo.validate().is_err()
            && cfg_opt_hi.validate().is_err(),
        "H2/H3/Optane runtime config bounds enforce strict VRAM watchdog (<21504 MiB), Optane <=11 GB/s, and min_mult 1..=8",
        || "config validation boundary mismatch".to_string(),
    )?;

    let mut prompt_counts = vec![0u64; 4 * 32];
    for c in &mut prompt_counts {
        *c = (rng.next_usize(40)) as u64;
    }
    let res_mask: Vec<bool> = (0..4 * 32).map(|i| (i % 5) == 0).collect();
    let (b0, m0) = recommended_prefill_promote_budget(32);
    let (b1, m1) = recommended_prefill_promote_budget(256);
    let (b2, m2) = recommended_prefill_promote_budget(1024);
    let (b3, m3) = recommended_prefill_promote_budget(4096);
    let cands_a = plan_prefill_hot_promotions(
        4,
        32,
        &prompt_counts,
        |il, eid| res_mask[il * 32 + eid],
        12,
        8,
    );
    let cands_b = plan_prefill_hot_promotions(
        4,
        32,
        &prompt_counts,
        |il, eid| res_mask[il * 32 + eid],
        12,
        8,
    );
    let sorted_ok = cands_a.windows(2).all(|w| {
        w[0].hits > w[1].hits
            || (w[0].hits == w[1].hits && (w[0].il, w[0].eid) < (w[1].il, w[1].eid))
    });
    let non_res_ok = cands_a
        .iter()
        .all(|c| !res_mask[c.il * 32 + c.eid] && c.hits >= 8);
    check_invariant(
        SUITE,
        scenario,
        seed,
        310,
        (b0, m0) == (0, 0)
            && (b1, m1) == (64, 4)
            && (b2, m2) == (128, 12)
            && (b3, m3) == (256, 32)
            && cands_a == cands_b
            && cands_a.len() <= 12
            && sorted_ok
            && non_res_ok,
        "H2 plan_prefill_hot_promotions is deterministic, respects resident exclusions, tie-breaks (il, eid), and obeys budget thresholds",
        || format!("len={} sorted={sorted_ok} non_res={non_res_ok}", cands_a.len()),
    )?;
    for c in &cands_a {
        mix_u64(((c.il as u64) << 32) ^ ((c.eid as u64) << 16) ^ c.hits);
    }
    checks += 2;

    drop(sync_cache);
    drop(cache);
    drop(probe);
    drop(slices);
    drop(layer_bufs);
    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_optane_dax_heavy_with_pool(
    seed: u64,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_optane_dax_r4_tiering_dst";
    let d = 256usize;
    let ff = 256usize;
    let row_bytes = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let mat_bytes = ff * row_bytes;
    let mut g0 = vec![0u8; 4 * mat_bytes];
    let mut u0 = vec![0u8; 4 * mat_bytes];
    let mut dn0 = vec![0u8; 4 * mat_bytes];
    for b in 0..g0.len() {
        g0[b] = (b.wrapping_mul(31) & 0xff) as u8;
        u0[b] = (b.wrapping_mul(13) & 0xff) as u8;
        dn0[b] = (b.wrapping_mul(7) & 0xff) as u8;
    }
    let mut owned = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        4,
        GgmlType::IQ2_XXS,
        g0,
        GgmlType::IQ2_XXS,
        u0,
        GgmlType::IQ2_XXS,
        dn0,
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 310, "OwnedCpuMoe::new_synthetic_layer", e))?;
    let exp_b = owned.moe.r4_expert_bytes(0).unwrap();
    let cap_2 = exp_b * 2;
    owned.moe.set_backing_is_dax(true);
    owned.moe.set_r4_limits_mode_ext(cap_2 + exp_b, 2, 8, true, false);
    owned.moe.set_r4_cold_tail_policy(48, 1);

    let prof = [100u64, 90, 0, 0];
    let vmask = [false; 4];
    let (pw_n, _) = owned
        .moe
        .prewarm_r4_from_profile(&prof, &vmask, cap_2, 2_000, 0, pool);
    let shrunk_moe = owned.moe.shrink_r4_budget_bytes(cap_2);
    let shrunk_noop = owned.moe.shrink_r4_budget_bytes(cap_2);
    let rec_moe = owned.moe.recycle_r4_expert(0, 0);

    let cur = vec![0.25f32; d];
    let mut out = vec![0.0f32; d];
    let job_e2 = [(2usize, vec![(0usize, 1.0f32)])];
    let pause = R4IdlePauseGuard::new();
    let s0 = owned.moe.r4_stats_snapshot();
    owned.moe.eval_cpu_jobs(0, &cur, 1, &job_e2, 7.0, &mut out, pool);
    let s1 = owned.moe.r4_stats_snapshot();
    owned.moe.eval_cpu_jobs(0, &cur, 1, &job_e2, 7.0, &mut out, pool);
    let s2 = owned.moe.r4_stats_snapshot();
    drop(pause);
    while run_one_idle_repack_chunk() {}
    let _ = owned.moe.wait_r4_repack_idle(Duration::from_secs(3));
    let s3 = owned.moe.r4_stats_snapshot();

    check_invariant(
        SUITE,
        scenario,
        seed,
        311,
        pw_n == 2
            && shrunk_moe
            && !shrunk_noop
            && owned.moe.r4_budget_bytes() == cap_2
            && rec_moe
            && s0.repacked_experts == 1
            && s1.budget_raw == s0.budget_raw
            && s1.cold_bypasses == s0.cold_bypasses + 1
            && s2.budget_raw == s0.budget_raw
            && s2.cold_bypasses == s1.cold_bypasses
            && s2.raw_repack_reads == s1.raw_repack_reads + 1
            && s3.repacked_experts == 2
            && s3.arena_bytes == cap_2,
        "in-place shrink preserves prewarmed experts, recycled free slot avoids budget_raw/cold_bypass misclassification, and async staging records raw_repack_reads",
        || {
            format!(
                "pw={pw_n} shrunk={shrunk_moe}/{shrunk_noop} rec={rec_moe} s0={s0:?} s1={s1:?} s2={s2:?} s3={s3:?}"
            )
        },
    )?;
    Ok(1)
}

pub(super) fn run_dsv41_wave_d3_cost_weighted_r4_prewarm_dst(
    seed: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_d3_cost_weighted_r4_prewarm_dst";
    let mut rng = SimRng::new(seed ^ 0xD54D_3C05);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix_u64 = |v: u64| {
        trace_hash ^= v;
        trace_hash = trace_hash.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let n_layers = rng.range_usize(6, 14);
    let n_expert = rng.range_usize(8, 24);
    let total = n_layers * n_expert;

    let mut layer_supports_r4 = vec![true; n_layers];
    let mut layer_is_pmem0 = vec![false; n_layers];
    let mut layer_expert_bytes = vec![0usize; n_layers];
    let size_palette = [
        7_500_000usize,
        10_800_000usize,
        11_500_000usize,
        18_800_000usize,
    ];
    for il in 0..n_layers {
        layer_supports_r4[il] = il != 0 || rng.chance(3, 4);
        layer_is_pmem0[il] = if il == 1 {
            true
        } else if il == 2 {
            false
        } else {
            rng.chance(1, 2)
        };
        layer_expert_bytes[il] = size_palette[rng.next_usize(size_palette.len())];
    }
    layer_supports_r4[1] = true;
    layer_supports_r4[2] = true;

    let mut vram_mask = vec![false; total];
    let mut profile = vec![0u64; total];
    for il in 0..n_layers {
        for eid in 0..n_expert {
            let idx = il * n_expert + eid;
            vram_mask[idx] = rng.chance(1, 5);
            if rng.chance(3, 4) {
                profile[idx] = rng.range_usize(1, 500) as u64;
            }
        }
    }

    let w_def = DEFAULT_PMEM0_WEIGHT as f64;
    let ranked_a = rank_r4_prewarm_candidates(
        n_layers,
        n_expert,
        &layer_supports_r4,
        &layer_is_pmem0,
        &layer_expert_bytes,
        Some(&profile),
        &vram_mask,
        w_def,
    );
    let ranked_b = rank_r4_prewarm_candidates(
        n_layers,
        n_expert,
        &layer_supports_r4,
        &layer_is_pmem0,
        &layer_expert_bytes,
        Some(&profile),
        &vram_mask,
        w_def,
    );
    let ranked_nan = rank_r4_prewarm_candidates(
        n_layers,
        n_expert,
        &layer_supports_r4,
        &layer_is_pmem0,
        &layer_expert_bytes,
        Some(&profile),
        &vram_mask,
        f64::NAN,
    );

    let mut expected_set = BTreeSet::new();
    let mut layer_tot = vec![0u64; n_layers];
    for il in 0..n_layers {
        let mut s = 0u64;
        for eid in 0..n_expert {
            s += profile[il * n_expert + eid];
        }
        layer_tot[il] = s;
        if !layer_supports_r4[il] {
            continue;
        }
        for eid in 0..n_expert {
            let idx = il * n_expert + eid;
            if vram_mask[idx] {
                continue;
            }
            if profile[idx] > 0 || layer_is_pmem0[il] {
                expected_set.insert((il, eid));
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut no_dups_or_excluded = true;
    let mut keys = Vec::with_capacity(ranked_a.len());
    for &(il, eid) in &ranked_a {
        let idx = il * n_expert + eid;
        if il >= n_layers
            || eid >= n_expert
            || !layer_supports_r4[il]
            || vram_mask[idx]
            || !seen.insert((il, eid))
        {
            no_dups_or_excluded = false;
        }
        let c = profile[idx];
        let is_tier0 = layer_is_pmem0[il];
        let tier_tie = if is_tier0 { 0u8 } else { 1u8 };
        let (bucket, score) = if c > 0 {
            let alpha = if is_tier0 { w_def } else { 1.0f64 };
            let bytes = layer_expert_bytes[il].max(1) as f64;
            let inv_tot = 1.0f64 / (layer_tot[il].max(1) as f64);
            (0u8, ((c as f64) * inv_tot * alpha) / bytes)
        } else {
            (1u8, 0.0f64)
        };
        keys.push((bucket, score, tier_tie, il, eid));
        mix_u64(((il as u64) << 32) ^ (eid as u64));
    }
    let order_ok = keys.windows(2).all(|w| {
        let a = w[0];
        let b = w[1];
        a.0 < b.0
            || (a.0 == b.0
                && (a.1.total_cmp(&b.1).is_gt()
                    || (a.1.total_cmp(&b.1).is_eq()
                        && (a.2, a.3, a.4) < (b.2, b.3, b.4))))
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        (DEFAULT_PMEM0_WEIGHT - 3.5).abs() < 1e-6
            && ranked_a == ranked_b
            && ranked_a == ranked_nan
            && no_dups_or_excluded
            && seen == expected_set
            && order_ok,
        "rank_r4_prewarm_candidates is deterministic, NaN-safe, excludes VRAM/unsupported layers, includes all hot + pmem0-tail experts, and sorts by cost-weighted p/(bytes) score",
        || {
            format!(
                "len={}/{} no_dup={no_dups_or_excluded} order={order_ok}",
                ranked_a.len(),
                expected_set.len()
            )
        },
    )?;
    checks += 1;

    let synth_supports = [true, true, true];
    let synth_pmem0 = [true, false, false];
    let synth_bytes = [10_000_000usize, 10_000_000usize, 5_000_000usize];
    let synth_vram = [false; 6];
    let synth_prof = [50u64, 50, 50, 50, 50, 50];
    let synth_ranked = rank_r4_prewarm_candidates(
        3,
        2,
        &synth_supports,
        &synth_pmem0,
        &synth_bytes,
        Some(&synth_prof),
        &synth_vram,
        w_def,
    );
    let cold_ranked = rank_r4_prewarm_candidates(
        3,
        2,
        &synth_supports,
        &synth_pmem0,
        &synth_bytes,
        None,
        &synth_vram,
        w_def,
    );
    let bad_empty = rank_r4_prewarm_candidates(
        3,
        2,
        &synth_supports[..2],
        &synth_pmem0,
        &synth_bytes,
        Some(&synth_prof),
        &synth_vram,
        w_def,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        synth_ranked == vec![(0, 0), (0, 1), (2, 0), (2, 1), (1, 0), (1, 1)]
            && cold_ranked == vec![(0, 0), (0, 1)]
            && bad_empty.is_empty(),
        "pmem0 3.5x outranks 2x-smaller pmem1, smaller pmem1 outranks larger pmem1 at equal probability, cold-start ranks only pmem0, and mismatched slices fail safe empty",
        || format!("synth={synth_ranked:?} cold={cold_ranked:?} bad={bad_empty:?}"),
    )?;
    mix_u64((synth_ranked.len() as u64) ^ ((cold_ranked.len() as u64) << 8));
    checks += 1;

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_wave_d5_h1_path_a_residency_and_priors_dst(
    seed: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_d5_h1_path_a_residency_and_priors";
    let mut rng = SimRng::new(seed ^ 0xD5A1_9001);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        trace_hash ^= v;
        trace_hash = trace_hash.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let cfg_iq2 = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_BACKING_STORAGE" => Some("dax".to_string()),
        "TI_DSV41_R4_DAX_CAP_MIB" => Some("122880".to_string()),
        "TI_DSV41_R4_ZONE_A_RESERVE_MIB" => Some("6144".to_string()),
        "TI_DSV41_R4_DSPARK_RESERVE_MIB" => Some("4096".to_string()),
        "TI_DSV41_R4_PREWARM_MIB" => Some("122880".to_string()),
        "TI_DSV41_R4_PREWARM_MS" => Some("30000".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "parse Wave D5 H1 config", e))?;
    let cfg_auto = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_DSPARK_RESERVE_MIB" => Some("auto".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "parse auto dspark reserve", e))?;
    let cfg_bad = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_DSPARK_RESERVE_MIB" => Some("70000".to_string()),
        _ => None,
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        cfg_iq2.r4_dspark_reserve_mib == Some(DEFAULT_R4_DSPARK_IQ2XXS_RESERVE_MIB)
            && cfg_iq2.r4_prewarm_ms == 30_000
            && cfg_iq2.r4_prewarm_ms_explicit
            && cfg_auto.r4_dspark_reserve_mib.is_none()
            && !cfg_auto.r4_prewarm_ms_explicit
            && cfg_bad.is_err(),
        "TI_DSV41_R4_DSPARK_RESERVE_MIB and TI_DSV41_R4_PREWARM_MS parse, track explicit flag, and reject >65536",
        || format!("iq2={:?} auto={:?} bad={cfg_bad:?}", cfg_iq2.r4_dspark_reserve_mib, cfg_auto.r4_dspark_reserve_mib),
    )?;
    checks += 1;

    let est_zero = estimate_dspark_r4_reserve_mib_from_file_bytes(0);
    let est_iq2 = estimate_dspark_r4_reserve_mib_from_file_bytes(4_139_505_728);
    let est_q2k = estimate_dspark_r4_reserve_mib_from_file_bytes(5_000_000_000);
    let est_mx = estimate_dspark_r4_reserve_mib_from_file_bytes(8_000_000_000);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        est_zero == DEFAULT_R4_DSPARK_RESERVE_MIB
            && est_iq2 == DEFAULT_R4_DSPARK_IQ2XXS_RESERVE_MIB
            && est_q2k == DEFAULT_R4_DSPARK_Q2K_RESERVE_MIB
            && est_mx == DEFAULT_R4_DSPARK_RESERVE_MIB,
        "estimate_dspark_r4_reserve_mib_from_file_bytes classifies IQ2_XXS, Q2_K, and MXFP4 drafters accurately",
        || format!("zero={est_zero} iq2={est_iq2} q2k={est_q2k} mx={est_mx}"),
    )?;
    checks += 1;
    mix((est_iq2 as u64) | ((est_q2k as u64) << 16));

    for trial in 0..8usize {
        let avail_mib = rng.range_usize(122_000, 127_500);
        let model_mib = rng.range_usize(112_000, 118_500);
        let plan_iq2 = compute_r4_budget_plan(
            &cfg_iq2,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: true,
                zone_a_avail_mib: Some(avail_mib),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let mut cfg_def = cfg_iq2.clone();
        cfg_def.r4_dspark_reserve_mib = None;
        let plan_def = compute_r4_budget_plan(
            &cfg_def,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: true,
                zone_a_avail_mib: Some(avail_mib),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let exp_iq2 = avail_mib
            .saturating_sub(6_144 + DEFAULT_R4_DSPARK_IQ2XXS_RESERVE_MIB)
            .min(122_880)
            .min(model_mib);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + trial as u64,
            plan_iq2.effective_dax
                && plan_iq2.dspark_reserved_mib == DEFAULT_R4_DSPARK_IQ2XXS_RESERVE_MIB
                && plan_iq2.budget_mib == exp_iq2
                && plan_iq2.budget_mib >= plan_def.budget_mib,
            "H1 Path A IQ2_XXS DSpark reserve reclaims Zone-A headroom without exceeding model_non_vram_r4_mib",
            || format!("avail={avail_mib} model={model_mib} iq2={plan_iq2:?} def={plan_def:?}"),
        )?;
        checks += 1;
        mix((plan_iq2.budget_mib as u64) ^ ((plan_def.budget_mib as u64) << 20));
    }

    let n_layers = 6usize;
    let n_exp = 16usize;
    let supports = vec![true; n_layers];
    let pmem0 = vec![false; n_layers];
    let bytes = vec![8_600_000usize; n_layers];
    let mut prof = vec![0u64; n_layers * n_exp];
    let mut vram = vec![false; n_layers * n_exp];
    let mut non_vram_cnt = 0usize;
    let mut hot_cnt = 0usize;
    for il in 0..n_layers {
        for eid in 0..n_exp {
            let idx = il * n_exp + eid;
            if rng.range_usize(0, 8) == 0 {
                vram[idx] = true;
            } else {
                non_vram_cnt += 1;
                if rng.range_usize(0, 3) != 0 {
                    prof[idx] = (rng.range_usize(1, 500)) as u64;
                    hot_cnt += 1;
                }
            }
        }
    }
    let ranked_std = rank_r4_prewarm_candidates(
        n_layers,
        n_exp,
        &supports,
        &pmem0,
        &bytes,
        Some(&prof),
        &vram,
        DEFAULT_PMEM0_WEIGHT as f64,
    );
    let ranked_full = rank_r4_prewarm_candidates_ext(
        n_layers,
        n_exp,
        &supports,
        &pmem0,
        &bytes,
        Some(&prof),
        &vram,
        DEFAULT_PMEM0_WEIGHT as f64,
        true,
    );
    let ranked_cold_full = rank_r4_prewarm_candidates_ext(
        n_layers,
        n_exp,
        &supports,
        &pmem0,
        &bytes,
        None,
        &vram,
        DEFAULT_PMEM0_WEIGHT as f64,
        true,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        ranked_std.len() == hot_cnt
            && ranked_full.len() == non_vram_cnt
            && ranked_cold_full.len() == non_vram_cnt
            && ranked_full[..hot_cnt] == ranked_std[..],
        "rank_r4_prewarm_candidates_ext(include_unprofiled_tail=true) preserves hot prefix order and fills 100% of non-VRAM tail experts",
        || format!("hot={hot_cnt} non_vram={non_vram_cnt} std={} full={} cold_full={}", ranked_std.len(), ranked_full.len(), ranked_cold_full.len()),
    )?;
    checks += 1;
    mix((ranked_full.len() as u64) ^ ((ranked_std.len() as u64) << 12));

    let r4_model = h1_full_r4_verify_cost_model();
    let live = LiveVerifyCostTracker::new_with_regime_priors(&r4_model);
    let ratios = LiveVerifyCostTracker::prior_ratios_from_model(&r4_model);
    let mut sched = DsparkConfidenceScheduler::regime_b();
    sched.draft_ms = 4.2;
    sched.cost_model = r4_model;
    let confs = [0.80f32; 5];
    let (best_k, sunk_sp) = sched.select_live_post_draft_k(&confs, &live);
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        ratios[4] < 2.25 && best_k >= 3 && sunk_sp >= 1.25,
        "h1_full_r4_verify_cost_model avoids p=0.80 cold-start lockout with M4 ratio <2.25x and best_k >= 3",
        || format!("m4_ratio={:.3} best_k={best_k} sunk_sp={sunk_sp:.3}", ratios[4]),
    )?;
    checks += 1;
    mix((best_k as u64) ^ (sunk_sp.to_bits() as u64));

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_wave_d6_inclusive_r4_slab_and_pin_cap_dst(
    seed: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_d6_inclusive_r4_slab_and_pin_cap";
    let mut rng = SimRng::new(seed ^ 0xD6B0_7711);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        trace_hash ^= v;
        trace_hash = trace_hash.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let exp_b = 9_014_272usize;
    let arena_115g = 115usize * 1024 * 1024 * 1024;
    let large_cap = choose_thp_slab_cap(exp_b, arena_115g, arena_115g);
    let tail_rem = 370usize * 1024 * 1024;
    let tail_cap = choose_thp_slab_cap(exp_b, tail_rem, arena_115g);
    let small_cap = choose_thp_slab_cap(65_536, 16 * 1024 * 1024, usize::MAX);
    let small_arena_cap = choose_thp_slab_cap(exp_b, 12usize << 30, 12usize << 30);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        large_cap == 1024 * 1024 * 1024
            && tail_cap == 370 * 1024 * 1024
            && small_cap == 2 * 1024 * 1024
            && small_arena_cap == 64 * 1024 * 1024,
        "choose_thp_slab_cap allocates 1 GiB slabs on >=32 GiB budgets, bounds tail slab, and keeps synthetic arenas small",
        || format!("large={large_cap} tail={tail_cap} small={small_cap} small_arena={small_arena_cap}"),
    )?;
    checks += 1;
    mix((large_cap as u64) ^ ((tail_cap as u64) << 1));

    let mut rem_b = arena_115g;
    let mut n_slabs = 0usize;
    let mut waste_b = 0usize;
    while rem_b >= exp_b {
        let cap = choose_thp_slab_cap(exp_b, rem_b, arena_115g);
        let fit = (cap / exp_b).min(rem_b / exp_b);
        let used = fit * exp_b;
        waste_b += cap.saturating_sub(used);
        rem_b = rem_b.saturating_sub(used);
        n_slabs += 1;
        if fit == 0 {
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        n_slabs <= 120 && waste_b < 1024 * 1024 * 1024,
        "115 GiB Zone-A arena packs into <=120 slabs with <1 GiB total tail fragmentation (down from 1751 slabs / 5.24 GiB)",
        || format!("n_slabs={n_slabs} waste_mib={:.1}", waste_b as f64 / (1024.0 * 1024.0)),
    )?;
    checks += 1;
    mix((n_slabs as u64) ^ ((waste_b as u64) << 8));

    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        !should_recycle_r4_on_vcache_promote(true)
            && should_recycle_r4_on_vcache_promote(false)
            && should_use_inclusive_r4_prewarm(true)
            && !should_use_inclusive_r4_prewarm(false),
        "FSDAX keeps promoted vcache experts in Zone-A R4 inclusively while pagecache preserves Wave-5 recycling",
        || "unexpected FSDAX/pagecache recycle or inclusive policy".to_string(),
    )?;
    checks += 1;

    for trial in 0..8usize {
        let pre_avail = rng.range_usize(124_000, 127_000);
        let cuda_host = rng.range_usize(600, 1_800);
        let dspark_actual = rng.range_usize(3_400, 3_900);
        let dspark_res = DEFAULT_R4_DSPARK_IQ2XXS_RESERVE_MIB;
        let post_avail = pre_avail.saturating_sub(cuda_host + dspark_actual);
        let eff_avail = effective_pre_dspark_zone_a_avail_mib(
            Some(pre_avail),
            Some(post_avail),
            dspark_res,
            true,
        );
        let cfg = Dsv41RuntimeConfig::parse_from(|k| match k {
            "TI_DSV41_BACKING_STORAGE" => Some("dax".to_string()),
            "TI_DSV41_R4_DAX_CAP_MIB" => Some("122880".to_string()),
            "TI_DSV41_R4_ZONE_A_RESERVE_MIB" => Some("6144".to_string()),
            "TI_DSV41_R4_DSPARK_RESERVE_MIB" => Some("4096".to_string()),
            _ => None,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + trial as u64, "parse d6 cfg", e))?;
        let init_plan = compute_r4_budget_plan(
            &cfg,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: true,
                zone_a_avail_mib: eff_avail,
                model_non_vram_r4_mib: Some(132_000),
            },
        );
        let post_prewarm_avail = post_avail.saturating_sub(init_plan.budget_mib);
        let post_plan = compute_post_dspark_r4_budget_plan_for_backing(
            &cfg,
            true,
            init_plan.budget_mib,
            true,
            Some(post_prewarm_avail),
            Some(132_000),
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + trial as u64,
            post_plan.budget_mib >= init_plan.budget_mib,
            "effective_pre_dspark_zone_a_avail_mib eliminates post-load DSpark R4 double-clamp shrinkage",
            || {
                format!(
                    "pre={pre_avail} post={post_avail} eff={eff_avail:?} init={} post_plan={}",
                    init_plan.budget_mib, post_plan.budget_mib
                )
            },
        )?;
        checks += 1;
        mix((init_plan.budget_mib as u64) ^ ((post_plan.budget_mib as u64) << 16));
    }

    let n_layers = 4usize;
    let n_exp = 16usize;
    let supports = vec![true; n_layers];
    let pmem0 = vec![false; n_layers];
    let bytes = vec![8_600_000usize; n_layers];
    let mut prof = vec![0u64; n_layers * n_exp];
    let mut vram_excl = vec![false; n_layers * n_exp];
    for il in 0..n_layers {
        for eid in 0..n_exp {
            let idx = il * n_exp + eid;
            prof[idx] = if eid < 2 {
                10_000 - (eid as u64 * 100)
            } else if eid < 12 {
                100 + (rng.range_usize(1, 50) as u64)
            } else {
                0
            };
            if eid < 2 {
                vram_excl[idx] = true;
            }
        }
    }
    let vram_incl = vec![false; n_layers * n_exp];
    let ranked_incl = rank_r4_prewarm_candidates_ext(
        n_layers,
        n_exp,
        &supports,
        &pmem0,
        &bytes,
        Some(&prof),
        &vram_incl,
        DEFAULT_PMEM0_WEIGHT as f64,
        true,
    );
    let top8_are_vram_hot = ranked_incl
        .iter()
        .take(n_layers * 2)
        .all(|&(il, eid)| vram_excl[il * n_exp + eid]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        ranked_incl.len() == n_layers * n_exp && top8_are_vram_hot,
        "inclusive FSDAX prewarm places hottest vcache experts first in Zone-A R4 so vcache evictions never leak to Optane DAX",
        || format!("len={} first8={:?}", ranked_incl.len(), &ranked_incl[..8.min(ranked_incl.len())]),
    )?;
    checks += 1;

    let def_cfg = Dsv41RuntimeConfig::default();
    let pin_ok = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_VCACHE_R4_PIN_MIB" => Some("8192".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 41, "parse pin cap", e))?;
    let pin_bad = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_VCACHE_R4_PIN_MIB" => Some("300000".to_string()),
        _ => None,
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        42,
        def_cfg.vcache_r4_pin_mib == 0 && pin_ok.vcache_r4_pin_mib == 8_192 && pin_bad.is_err(),
        "TI_DSV41_VCACHE_R4_PIN_MIB defaults to 0 (no 103s cuMemHostRegister startup stall), parses explicit caps, and rejects >262144",
        || format!("def={} ok={} bad={pin_bad:?}", def_cfg.vcache_r4_pin_mib, pin_ok.vcache_r4_pin_mib),
    )?;
    checks += 1;
    mix(pin_ok.vcache_r4_pin_mib as u64);

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_wave_d7_hybrid_pinned_vcache_and_h1_unlock_dst(
    seed: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_d7_hybrid_pinned_vcache_and_h1_unlock";
    let mut rng = SimRng::new(seed ^ 0xD707_1214);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        trace_hash ^= v;
        trace_hash = trace_hash.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let def_cfg = Dsv41RuntimeConfig::default();
    let cfg_ok = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_VCACHE_PIN_HOT_FRAC" => Some("0.65".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "parse pin_hot_frac", e))?;
    let cfg_neg = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_VCACHE_PIN_HOT_FRAC" => Some("-0.05".to_string()),
        _ => None,
    });
    let cfg_full = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_VCACHE_PIN_HOT_FRAC" => Some("1.0".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "parse pin_hot_frac 1.0", e))?;
    let cfg_hi = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_VCACHE_PIN_HOT_FRAC" => Some("1.05".to_string()),
        _ => None,
    });
    let cfg_nan = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_VCACHE_PIN_HOT_FRAC" => Some("NaN".to_string()),
        _ => None,
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        def_cfg.vcache_pin_hot_frac == 0.0
            && (cfg_ok.vcache_pin_hot_frac - 0.65).abs() < 1e-6
            && (cfg_full.vcache_pin_hot_frac - 1.0).abs() < 1e-6
            && cfg_neg.is_err()
            && cfg_hi.is_err()
            && cfg_nan.is_err(),
        "TI_DSV41_VCACHE_PIN_HOT_FRAC defaults to 0.0, accepts 0.0..=1.0, and rejects out-of-range/NaN",
        || format!("def={} ok={} full={}", def_cfg.vcache_pin_hot_frac, cfg_ok.vcache_pin_hot_frac, cfg_full.vcache_pin_hot_frac),
    )?;
    checks += 1;
    mix(cfg_ok.vcache_pin_hot_frac.to_bits() as u64);

    let n_layers = 6usize;
    let n_expert = 32usize;
    let strides = [7_340_032usize, 7_340_032, 8_650_752, 8_650_752, 9_699_328, 9_699_328];
    let mut prof = vec![0u64; n_layers * n_expert];
    for il in 0..n_layers {
        let base = il * n_expert;
        let skew_shift = rng.range_usize(0, 4);
        for eid in 0..n_expert {
            let rank = (eid + skew_shift) % n_expert;
            prof[base + eid] = if rank < 6 {
                20_000u64.saturating_sub((rank as u64) * 2_500) + (rng.range_usize(1, 200) as u64)
            } else if rank < 24 {
                150 + (rng.range_usize(1, 400) as u64)
            } else {
                0
            };
        }
    }
    let target_bytes = 72usize * 8_650_752;

    let empty_zero = compute_pinned_hot_allocation(
        &strides,
        n_expert,
        target_bytes,
        0.0,
        Some(&prof),
        VcacheMode::Global,
    );
    let empty_none = compute_pinned_hot_allocation(
        &strides,
        n_expert,
        target_bytes,
        0.65,
        None,
        VcacheMode::Global,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        empty_zero.total_experts == 0 && empty_none.total_experts == 0,
        "compute_pinned_hot_allocation is a no-op when pin_hot_frac==0 or initial_profile is absent",
        || format!("zero={} none={}", empty_zero.total_experts, empty_none.total_experts),
    )?;
    checks += 1;

    for (mi, &mode) in [VcacheMode::Global, VcacheMode::Uniform].iter().enumerate() {
        let plan = compute_pinned_hot_allocation(
            &strides,
            n_expert,
            target_bytes,
            0.65,
            Some(&prof),
            mode,
        );
        let mut pinned_mask = vec![false; n_layers * n_expert];
        for il in 0..n_layers {
            for &eid in &plan.per_layer_eids[il] {
                pinned_mask[il * n_expert + eid] = true;
            }
        }
        let dyn_prof = build_unpinned_profile(&prof, &pinned_mask);
        let dyn_bytes = target_bytes.saturating_sub(plan.total_bytes);
        let dyn_floor = compute_dynamic_floor_slots(28, 0.65, plan.total_experts > 0);
        let mut per_layer_dyn = compute_global_slot_allocation(
            &strides,
            n_expert,
            dyn_bytes,
            Some(&dyn_prof),
            mode,
            dyn_floor,
        );
        for il in 0..n_layers {
            let rem = n_expert.saturating_sub(plan.per_layer_eids[il].len());
            if per_layer_dyn[il] > rem {
                per_layer_dyn[il] = rem;
            }
        }
        let dyn_policy_cfg = VcachePolicyConfig {
            mode,
            min_floor_slots: dyn_floor,
            max_swaps_per_layer: 2,
            admit_min_score: 1.5,
            ema_decay_override: Some(0.990),
            deterministic: false,
        };
        let mut policy = VcachePolicy::from_per_layer_slots(
            &strides,
            &per_layer_dyn,
            n_expert,
            Some(&dyn_prof),
            dyn_policy_cfg,
        );
        let dyn_used_bytes: usize = policy
            .pools()
            .iter()
            .map(|p| p.n_slots.saturating_mul(p.slot_stride))
            .sum();
        let mut overlap = 0usize;
        for il in 0..n_layers {
            for &eid in &plan.per_layer_eids[il] {
                if policy.lookup_slot(il, eid).is_some() {
                    overlap += 1;
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + mi as u64,
            plan.total_experts > 0
                && policy.resident_experts > 0
                && overlap == 0
                && plan.total_bytes.saturating_add(dyn_used_bytes) <= target_bytes,
            "hybrid pinned+dynamic vcache has zero initial overlap and strictly obeys VRAM byte cap",
            || {
                format!(
                    "mode={:?} pinned={} dyn={} overlap={} used={} cap={}",
                    mode,
                    plan.total_experts,
                    policy.resident_experts,
                    overlap,
                    plan.total_bytes + dyn_used_bytes,
                    target_bytes
                )
            },
        )?;
        checks += 1;

        for step in 0..48usize {
            let il = step % n_layers;
            let mut dyn_eids = Vec::with_capacity(6);
            for _ in 0..6 {
                let eid = rng.range_usize(0, n_expert - 1);
                if !pinned_mask[il * n_expert + eid] {
                    dyn_eids.push(eid);
                }
            }
            if !dyn_eids.is_empty() {
                let cmds = policy.record_and_plan_promotions(il, &dyn_eids, true, 8, 0.990, 1.25);
                for cmd in cmds {
                    policy.complete_promotion(cmd);
                }
            }
        }
        let mut post_overlap = 0usize;
        for il in 0..n_layers {
            for &eid in &plan.per_layer_eids[il] {
                if policy.lookup_slot(il, eid).is_some() {
                    post_overlap += 1;
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + mi as u64,
            post_overlap == 0,
            "dynamic promotions over 48 chaos steps never duplicate or evict any static-pinned expert",
            || format!("mode={:?} post_overlap={post_overlap}", mode),
        )?;
        checks += 1;
        mix((plan.total_experts as u64) ^ ((policy.resident_experts as u64) << 16) ^ ((policy.swaps) << 32));

        if mode == VcacheMode::Global {
            let supports = vec![true; n_layers];
            let pmem0 = vec![false; n_layers];
            let ranked = rank_r4_prewarm_candidates_ext(
                n_layers,
                n_expert,
                &supports,
                &pmem0,
                &strides,
                Some(&prof),
                &pinned_mask,
                DEFAULT_PMEM0_WEIGHT as f64,
                true,
            );
            let pinned_in_r4 = ranked
                .iter()
                .filter(|&&(il, eid)| pinned_mask[il * n_expert + eid])
                .count();
            let mut dyn_missing_from_r4 = 0usize;
            for il in 0..n_layers {
                for eid in policy.first_resident_eids(il, n_expert) {
                    if !ranked.contains(&(il, eid)) {
                        dyn_missing_from_r4 += 1;
                    }
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                30,
                pinned_in_r4 == 0
                    && dyn_missing_from_r4 == 0
                    && ranked.len() == n_layers * n_expert - plan.total_experts,
                "FSDAX R4 prewarm excludes static-pinned VRAM experts while inclusively backing 100% of dynamic vcache slots",
                || {
                    format!(
                        "pinned_in_r4={pinned_in_r4} dyn_missing={dyn_missing_from_r4} ranked_len={} expected={}",
                        ranked.len(),
                        n_layers * n_expert - plan.total_experts
                    )
                },
            )?;
            checks += 1;
            mix(ranked.len() as u64);
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        is_h1_full_r4_coverage(true, 110_897, 132_035)
            && is_h1_full_r4_coverage(true, 112_114, 132_035)
            && is_h1_full_r4_coverage(true, 115_186, 123_000)
            && is_h1_full_r4_coverage(true, 110_897, 142_970)
            && is_h1_full_r4_coverage(true, 110_897, 150_260)
            && !is_h1_full_r4_coverage(true, 115_000, 175_000)
            && !is_h1_full_r4_coverage(true, 120_000, 175_000)
            && !is_h1_full_r4_coverage(false, 120_000, 123_000),
        "is_h1_full_r4_coverage enables H1 Path A on all 1214 compact/hot-tier-NOLUT/global-NOLUT budgets while keeping 1017/non-DAX on Regime B",
        || "unexpected is_h1_full_r4_coverage boundary".to_string(),
    )?;
    checks += 1;

    let mut reg_b_gate = TargetEntropyGate::default();
    reg_b_gate.high_entropy_nats = 0.90;
    reg_b_gate.wake_entropy_nats = 0.30;
    reg_b_gate.wake_streak_required = 2;
    reg_b_gate.base_cooldown_steps = 6;
    reg_b_gate.max_cooldown_steps = 48;

    let mut h1_gate = TargetEntropyGate::default();
    apply_h1_full_r4_entropy_gate(&mut h1_gate);

    let mut reg_b_allowed = 0u64;
    let mut h1_allowed = 0u64;
    for step in 0..64usize {
        let ent = if step % 16 == 0 {
            1.65f32
        } else if step % 16 == 1 {
            0.40f32
        } else {
            0.70 + (rng.range_usize(0, 35) as f32) * 0.01
        };
        reg_b_gate.observe_target_entropy(ent);
        h1_gate.observe_target_entropy(ent);
        if reg_b_gate.allow_dspark() {
            reg_b_allowed += 1;
        }
        if h1_gate.allow_dspark() {
            h1_allowed += 1;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        41,
        (h1_gate.high_entropy_nats - 1.15).abs() < 1e-6
            && (h1_gate.wake_entropy_nats - 0.45).abs() < 1e-6
            && h1_gate.wake_streak_required == 1
            && h1_gate.base_cooldown_steps == 4
            && h1_gate.max_cooldown_steps == 20
            && h1_full_r4_low_roi_cooldown_cap() == 16
            && h1_allowed > reg_b_allowed,
        "Wave D8 H1 Path A TargetEntropyGate unlocks DSpark across moderate-entropy decode steps, caps low-ROI backoff at 16, and wakes on first sharp token",
        || format!("h1_allowed={h1_allowed} reg_b_allowed={reg_b_allowed}"),
    )?;
    checks += 1;
    mix((h1_allowed << 16) ^ reg_b_allowed);

    let det_blocked_all = (2..=8usize).all(|nt| !allow_decode_mt_pcie_split(nt, true, true, 0.25, 6));
    let nondet_allowed = allow_decode_mt_pcie_split(4, false, true, 0.20, 6)
        && !allow_decode_mt_pcie_split(4, false, true, 0.0, 6)
        && !allow_decode_mt_pcie_split(4, false, true, 0.20, 2)
        && !allow_decode_mt_pcie_split(1, false, true, 0.20, 6)
        && !allow_decode_mt_pcie_split(9, false, true, 0.20, 6);
    check_invariant(
        SUITE,
        scenario,
        seed,
        42,
        det_blocked_all && nondet_allowed,
        "allow_decode_mt_pcie_split blocks all nt=2..=8 PCIe splits under deterministic=true so greedy_repeat stays 1.0000 exact",
        || format!("det_blocked_all={det_blocked_all} nondet_allowed={nondet_allowed}"),
    )?;
    checks += 1;
    mix(if det_blocked_all && nondet_allowed { 0xD801 } else { 0 });

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_wave_d9_stage1_schedule_and_nolut_config_dst(
    seed: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "wave_d9_stage1_schedule_and_nolut_config";
    let mut rng = SimRng::new(seed ^ 0xD901_4A2B);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        trace_hash ^= v;
        trace_hash = trace_hash.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let unfused_ok = choose_stage1_schedule(0, 4, 1, 1, 12) == Stage1Schedule::Unfused
        && choose_stage1_schedule(100, 4, 1, 1, 12) == Stage1Schedule::Unfused
        && choose_stage1_schedule(2304, 0, 1, 1, 12) == Stage1Schedule::Direct256
        && choose_stage1_schedule(2304, 2, 1, 1, 1) == Stage1Schedule::Direct256
        && choose_stage1_schedule(2304, 2, 9, 4, 12) == Stage1Schedule::Direct256;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        unfused_ok,
        "choose_stage1_schedule handles unfused, single-worker, empty, and max_sb_m>8 edge cases",
        || "edge case mismatch".to_string(),
    )?;
    checks += 1;
    mix(unfused_ok as u64);

    let m1_expected: [(usize, Stage1Schedule); 8] = [
        (1, Stage1Schedule::Sub64),
        (2, Stage1Schedule::Sub128),
        (3, Stage1Schedule::Direct256),
        (4, Stage1Schedule::Direct256),
        (5, Stage1Schedule::Direct256),
        (6, Stage1Schedule::Direct256),
        (7, Stage1Schedule::Direct256),
        (8, Stage1Schedule::Direct256),
    ];
    for &(n_cpu, exp) in &m1_expected {
        let got12 = choose_stage1_schedule(2304, n_cpu, 1, 1, 12);
        let got10 = choose_stage1_schedule(2304, n_cpu, 1, 1, 10);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + n_cpu as u64,
            got12 == exp && got10 == exp,
            "tiberius ff=2304 10C/12C M=1 schedule selects Direct256 for n_cpu>=3, Sub128 for n_cpu==2, Sub64 for n_cpu==1",
            || format!("n_cpu={n_cpu} got12={got12:?} got10={got10:?} exp={exp:?}"),
        )?;
        checks += 1;
        mix((n_cpu as u64) << 8 | (got12 as u64));
    }

    let mt_expected: [(usize, Stage1Schedule); 10] = [
        (1, Stage1Schedule::Sub64),
        (2, Stage1Schedule::Sub128),
        (3, Stage1Schedule::Direct256),
        (4, Stage1Schedule::Direct256),
        (5, Stage1Schedule::Direct256),
        (6, Stage1Schedule::Direct256),
        (7, Stage1Schedule::Direct256),
        (8, Stage1Schedule::Direct256),
        (10, Stage1Schedule::Direct256),
        (16, Stage1Schedule::Direct256),
    ];
    for &(n_sb, exp) in &mt_expected {
        let got = choose_stage1_schedule(2304, n_sb, 4, 4, 12);
        check_invariant(
            SUITE,
            scenario,
            seed,
            30 + n_sb as u64,
            got == exp,
            "tiberius ff=2304 12C M=4 schedule lifts n_sb>=3 to Direct256 and n_sb==2 to Sub128",
            || format!("n_sb={n_sb} got={got:?} exp={exp:?}"),
        )?;
        checks += 1;
        mix((n_sb as u64) << 12 | (got as u64));
    }

    let pf_ok = choose_stage1_schedule(2304, 4, 8, 16, 12) == Stage1Schedule::Direct256
        && choose_stage1_schedule(2304, 5, 8, 16, 12) == Stage1Schedule::Direct256;
    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        pf_ok,
        "prefill nt>8 selects Direct256 once total_blks >= 2 * n_workers",
        || "prefill schedule mismatch".to_string(),
    )?;
    checks += 1;
    mix(pf_ok as u64);

    for step in 0..32u64 {
        let nb_ff = rng.range_usize(1, 12);
        let ff = nb_ff * 256;
        let n_sb = rng.range_usize(1, 24);
        let nt = rng.range_usize(1, 16);
        let max_m = rng.range_usize(1, 8).min(nt);
        let nw = rng.range_usize(2, 16);
        let s = choose_stage1_schedule(ff, n_sb, max_m, nt, nw);
        let total_blks = n_sb * nb_ff;
        let expected = if total_blks >= nw * 2 {
            Stage1Schedule::Direct256
        } else if total_blks >= nw {
            Stage1Schedule::Sub128
        } else {
            Stage1Schedule::Sub64
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            60 + step,
            s == expected,
            "seeded choose_stage1_schedule selects Direct256 (>=2*nw), Sub128 (>=nw), or Sub64 (<nw)",
            || format!("ff={ff} n_sb={n_sb} nt={nt} nw={nw} sched={s:?} exp={expected:?}"),
        )?;
        checks += 1;
        mix(((step + 1) << 16) ^ (s as u64));
    }

    let cfg_auto = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS" => Some("4608".to_string()),
        _ => None,
    });
    let cfg_off = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_IQ1M_NOLUT" => Some("0".to_string()),
        "TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS" => Some("4608".to_string()),
        _ => None,
    });
    let cfg_global = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_IQ1M_NOLUT" => Some("1".to_string()),
        _ => None,
    });
    let cfg_bad = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS" => Some("not_a_number".to_string()),
        _ => None,
    });
    let parse_ok = cfg_auto
        .as_ref()
        .is_ok_and(|c| c.r4_iq1m_nolut && c.r4_iq1m_nolut_max_experts == 4608)
        && cfg_off
            .as_ref()
            .is_ok_and(|c| !c.r4_iq1m_nolut && c.r4_iq1m_nolut_max_experts == 4608)
        && cfg_global
            .as_ref()
            .is_ok_and(|c| c.r4_iq1m_nolut && c.r4_iq1m_nolut_max_experts == 0)
        && cfg_bad.is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        100,
        parse_ok,
        "TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS auto-enables hot-tier NOLUT, respects explicit NOLUT=0 override, and rejects invalid ints",
        || format!("auto={cfg_auto:?} off={cfg_off:?} global={cfg_global:?} bad={cfg_bad:?}"),
    )?;
    checks += 1;
    mix(if parse_ok { 0xD902 } else { 0 });

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_wave_d9_hot_tier_nolut_and_schedule_parity_with_pool(
    seed: u64,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "wave_d9_hot_tier_nolut_and_schedule_parity";
    let mut rng = SimRng::new(seed ^ 0xD902_7C3E);
    let mut checks = 0u64;

    let d = 512usize;
    let ff = 768usize;
    let n_exp = 6usize;
    let gate_rb = GgmlType::IQ1_M.nbytes(d).unwrap();
    let up_rb = GgmlType::IQ1_M.nbytes(d).unwrap();
    let down_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();
    let mut gen_iq1m = |len: usize| -> Vec<u8> {
        let mut buf = vec![0u8; len];
        for (i, b) in buf.iter_mut().enumerate() {
            let rem = i % 56;
            *b = if rem >= 48 && (rem & 1) == 1 {
                0x3c
            } else {
                rng.next_u8()
            };
        }
        buf
    };
    let g_all = gen_iq1m(n_exp * ff * gate_rb);
    let u_all = gen_iq1m(n_exp * ff * up_rb);
    let d_all = gen_iq1m(n_exp * d * down_rb);

    let mut own_cmp = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        GgmlType::IQ1_M,
        g_all.clone(),
        GgmlType::IQ1_M,
        u_all.clone(),
        GgmlType::IQ1_M,
        d_all.clone(),
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "OwnedCpuMoe compact", e))?;
    own_cmp.moe.set_r4_limits_mode_ext(usize::MAX, 1, 8, false, false);

    let mut own_nl_all = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        GgmlType::IQ1_M,
        g_all.clone(),
        GgmlType::IQ1_M,
        u_all.clone(),
        GgmlType::IQ1_M,
        d_all.clone(),
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "OwnedCpuMoe global nolut", e))?;
    own_nl_all.moe.set_r4_limits_mode_ext(usize::MAX, 1, 8, false, true);

    let mut own_hot = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        GgmlType::IQ1_M,
        g_all,
        GgmlType::IQ1_M,
        u_all,
        GgmlType::IQ1_M,
        d_all,
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "OwnedCpuMoe hot-tier nolut", e))?;
    own_hot.moe.set_r4_limits_mode_nolut_cap(usize::MAX, 1, 8, false, true, 2);

    let fp_cmp = own_cmp.moe.non_vram_r4_footprint_bytes(&[]);
    let fp_all = own_nl_all.moe.non_vram_r4_footprint_bytes(&[]);
    let fp_hot = own_hot.moe.non_vram_r4_footprint_bytes(&[]);
    let expected_hot = fp_cmp + ((fp_all - fp_cmp) * 2) / n_exp;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        fp_cmp > 0
            && fp_cmp < fp_hot
            && fp_hot < fp_all
            && fp_hot == expected_hot
            && own_hot.moe.r4_iq1m_nolut_active()
            && !own_hot.moe.r4_iq1m_nolut()
            && own_hot.moe.r4_iq1m_nolut_max_experts() == 2
            && own_nl_all.moe.r4_iq1m_nolut(),
        "hot-tier NOLUT reports exact scaled footprint and keeps r4_iq1m_nolut()=false while global NOLUT sets true",
        || format!("fp_cmp={fp_cmp} fp_hot={fp_hot} exp={expected_hot} fp_all={fp_all}"),
    )?;
    checks += 1;

    let prof = [600u64, 500, 400, 300, 200, 100];
    let vmask = [false; 6];
    let (sync_n, bg_n) = own_hot
        .moe
        .prewarm_r4_from_profile(&prof, &vmask, usize::MAX, 10_000, 0, pool);
    let snap = own_hot.moe.r4_stats_snapshot();
    let nolut_hidden = own_hot.moe.lookup_r4_ready(0, 0).is_none()
        && own_hot.moe.lookup_r4_ready(0, 1).is_none();
    let compact_visible = (2..n_exp).all(|eid| {
        own_hot
            .moe
            .lookup_r4_ready(0, eid)
            .is_some_and(|p| p.is_valid() && !p.iq1m_nolut)
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        sync_n == n_exp
            && bg_n == 0
            && own_hot.moe.r4_repacked_experts() == n_exp
            && own_hot.moe.r4_iq1m_nolut_experts() == 2
            && snap.iq1m_nolut_experts == 2
            && nolut_hidden
            && compact_visible,
        "profile prewarm assigns top-2 IQ1_M experts to NOLUT (hidden from compact DMA) and remaining 4 to compact R4 (visible to compact DMA)",
        || {
            format!(
                "sync_n={sync_n} repacked={} nolut={} hidden={nolut_hidden} visible={compact_visible}",
                own_hot.moe.r4_repacked_experts(),
                own_hot.moe.r4_iq1m_nolut_experts()
            )
        },
    )?;
    checks += 1;

    let _ = own_cmp
        .moe
        .prewarm_r4_from_profile(&prof, &vmask, usize::MAX, 10_000, 0, pool);

    let cur_m4: Vec<f32> = (0..4 * d).map(|_| rng.signed_f32(1.25)).collect();
    let m1_cases: [(&str, Vec<(usize, Vec<(usize, f32)>)>); 4] = [
        ("m1_sub64_nolut", vec![(0, vec![(0, 0.7f32)])]),
        ("m1_sub64_compact", vec![(2, vec![(0, 0.7f32)])]),
        (
            "m1_sub128_mixed",
            vec![(0, vec![(0, 0.55f32)]), (2, vec![(0, 0.45f32)])],
        ),
        (
            "m1_direct256_mixed",
            vec![
                (0, vec![(0, 0.30f32)]),
                (1, vec![(0, 0.25f32)]),
                (2, vec![(0, 0.25f32)]),
                (3, vec![(0, 0.20f32)]),
            ],
        ),
    ];
    for (ci, (label, jobs)) in m1_cases.iter().enumerate() {
        let mut out_cmp = vec![0.0f32; d];
        let mut out_hot = vec![0.0f32; d];
        let mut out_m1 = vec![0.0f32; d];
        own_cmp.moe.eval_cpu_jobs(0, &cur_m4[..d], 1, jobs, 7.0, &mut out_cmp, pool);
        own_hot.moe.eval_cpu_jobs(0, &cur_m4[..d], 1, jobs, 7.0, &mut out_hot, pool);
        own_hot
            .moe
            .eval_cpu_jobs_m1_fused_fg(0, &cur_m4[..d], jobs, 7.0, &mut out_m1, pool);
        let max_err = out_cmp
            .iter()
            .zip(out_hot.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let m1_exact = out_hot
            .iter()
            .zip(out_m1.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            max_err.is_finite() && max_err < 1e-4 && m1_exact,
            "mixed NOLUT+compact M=1 matches all-compact across Sub64/Sub128/Direct256 and m1_fused_fg bit-exact",
            || format!("case={label} max_err={max_err:.3e} m1_exact={m1_exact}"),
        )?;
        checks += 1;
    }

    let mt_cases: [(&str, Vec<(usize, Vec<(usize, f32)>)>); 3] = [
        (
            "m4_sub64_nolut",
            vec![(0, vec![(0, 0.4), (1, 0.5), (2, 0.3), (3, 0.6)])],
        ),
        (
            "m4_sub128_mixed",
            vec![
                (0, vec![(0, 0.4), (1, 0.5), (2, 0.3)]),
                (2, vec![(1, 0.2), (2, 0.6), (3, 0.4)]),
            ],
        ),
        (
            "m4_direct256_mixed",
            vec![
                (0, vec![(0, 0.3), (1, 0.4), (2, 0.2), (3, 0.5)]),
                (1, vec![(0, 0.2), (2, 0.4), (3, 0.3)]),
                (2, vec![(0, 0.4), (1, 0.3), (3, 0.2)]),
                (3, vec![(1, 0.3), (2, 0.4)]),
            ],
        ),
    ];
    for (ci, (label, jobs)) in mt_cases.iter().enumerate() {
        let mut out_cmp = vec![0.0f32; 4 * d];
        let mut out_hot = vec![0.0f32; 4 * d];
        let mut out_bg = vec![0.0f32; 4 * d];
        own_cmp.moe.eval_cpu_jobs(0, &cur_m4, 4, jobs, 7.0, &mut out_cmp, pool);
        own_hot.moe.eval_cpu_jobs(0, &cur_m4, 4, jobs, 7.0, &mut out_hot, pool);
        own_hot.moe.eval_cpu_jobs_bg_sync(0, &cur_m4, 4, jobs, 7.0, &mut out_bg, pool);
        let max_err = out_cmp
            .iter()
            .zip(out_hot.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let bg_exact = out_hot
            .iter()
            .zip(out_bg.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + ci as u64,
            max_err.is_finite() && max_err < 1e-4 && bg_exact,
            "mixed NOLUT+compact M=4 matches all-compact across Sub64/Sub128/Direct256 and bg_sync bit-exact",
            || format!("case={label} max_err={max_err:.3e} bg_exact={bg_exact}"),
        )?;
        checks += 1;
    }

    let recycled_nl = own_hot.moe.recycle_r4_expert(0, 0);
    let after_recycle_nl = own_hot.moe.r4_iq1m_nolut_experts();
    let recycled_cmp = own_hot.moe.recycle_r4_expert(0, 5);
    let after_recycle_cmp = own_hot.moe.r4_iq1m_nolut_experts();
    let mut out_re = vec![0.0f32; d];
    let jobs_re = vec![(0usize, vec![(0usize, 0.5f32)]), (5usize, vec![(0usize, 0.5f32)])];
    own_hot.moe.eval_cpu_jobs(0, &cur_m4[..d], 1, &jobs_re, 7.0, &mut out_re, pool);
    let after_reclaim = own_hot.moe.r4_iq1m_nolut_experts();
    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        recycled_nl
            && after_recycle_nl == 1
            && recycled_cmp
            && after_recycle_cmp == 1
            && after_reclaim == 2
            && own_hot.moe.lookup_r4_ready(0, 0).is_none()
            && own_hot.moe.lookup_r4_ready(0, 5).is_some_and(|p| !p.iq1m_nolut),
        "recycling a NOLUT slot releases its quota ticket cleanly, compact recycle does not decrement it, and re-repack reclaims up to cap=2 without leaking",
        || {
            format!(
                "rec_nl={recycled_nl} after_nl={after_recycle_nl} rec_cmp={recycled_cmp} after_cmp={after_recycle_cmp} reclaim={after_reclaim}"
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

fn oracle_rerank_dsv41_cache_prior_f64(
    logits: &[f32],
    bias: Option<&[f32]>,
    resident_bits: &[u32],
    top_k: usize,
    protected_k: usize,
    bonus_bps: u16,
    w_scale: f32,
) -> (Vec<usize>, Vec<f64>, f64) {
    let n = logits.len();
    let mut probs = Vec::with_capacity(n);
    let mut base_sel = Vec::with_capacity(n);
    for e in 0..n {
        let lv = logits[e] as f64;
        let sp = if lv > 20.0 { lv } else { lv.exp().ln_1p() };
        let pr = sp.sqrt();
        let b = bias.map_or(0.0f64, |bs| bs[e] as f64);
        probs.push(pr);
        base_sel.push(pr + b);
    }
    let mut chosen = vec![false; n];
    let mut ids = Vec::with_capacity(top_k);
    let mut min_margin = f64::INFINITY;
    let eff_prot = protected_k.min(top_k);
    let mult = (bonus_bps as f64) / 10_000.0;
    let apply_bonus = bonus_bps > 10_000;
    for slot in 0..top_k {
        let mut best_id = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        let mut second_s = f64::NEG_INFINITY;
        let mut first_set = false;
        for e in 0..n {
            if chosen[e] {
                continue;
            }
            let s = if slot >= eff_prot && apply_bonus {
                let word = resident_bits.get(e >> 5).copied().unwrap_or(0);
                let is_res = (word & (1u32 << (e & 31))) != 0;
                if is_res {
                    let b = bias.map_or(0.0f64, |bs| bs[e] as f64);
                    mult * probs[e] + b
                } else {
                    base_sel[e]
                }
            } else {
                base_sel[e]
            };
            if !first_set || s > best_s {
                if first_set {
                    second_s = best_s;
                }
                best_s = s;
                best_id = e;
                first_set = true;
            } else if s > second_s {
                second_s = s;
            }
        }
        if second_s.is_finite() {
            min_margin = min_margin.min((best_s - second_s).abs());
        }
        chosen[best_id] = true;
        ids.push(best_id);
    }
    let sum_pr: f64 = ids.iter().map(|&eid| probs[eid]).sum();
    let denom = sum_pr + 1e-20;
    let weights: Vec<f64> = ids
        .iter()
        .map(|&eid| (probs[eid] / denom) * (w_scale as f64))
        .collect();
    (ids, weights, min_margin)
}

pub(super) fn run_dsv41_wave_a7_arena_excl_thermal_cache_prior_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_a7_arena_excl_thermal_cache_prior";
    let mut rng = SimRng::new(seed ^ 0xA707_5234_4350);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        trace_hash ^= v;
        trace_hash = trace_hash.wrapping_mul(0x0000_0100_0000_01b3);
    };

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DEFAULT_R4_ZONE_A_RESERVE_MIB == 8_192
            && DEFAULT_R4_DAX_CAP_MIB == 118_784
            && effective_arena_excl(true, true)
            && !effective_arena_excl(true, false)
            && !effective_arena_excl(false, true)
            && !effective_arena_excl(false, false)
            && !should_use_inclusive_r4_prewarm_with_excl(true, true)
            && should_use_inclusive_r4_prewarm_with_excl(true, false)
            && !should_use_inclusive_r4_prewarm_with_excl(false, true)
            && !should_use_inclusive_r4_prewarm_with_excl(false, false)
            && !should_recycle_r4_on_vcache_promote(true)
            && should_recycle_r4_on_vcache_promote(false),
        "Wave A7 ARENA_EXCL constants, inclusive/exclusive prewarm switch, and DAX no-recycle invariant match contract",
        || format!("res={DEFAULT_R4_ZONE_A_RESERVE_MIB} cap={DEFAULT_R4_DAX_CAP_MIB}"),
    )?;
    checks += 1;

    let n_layers = 6usize;
    let n_expert = 32usize;
    let strides = [8_600_000usize; 6];
    let target_bytes = 36usize * 8_600_000;
    let mut prof = vec![0u64; n_layers * n_expert];
    for il in 0..n_layers {
        let shift = rng.range_usize(0, n_expert);
        for r in 0..n_expert {
            let eid = (r + shift) % n_expert;
            prof[il * n_expert + eid] = 10_000 / ((r as u64) + 1);
        }
    }

    let pin100 = compute_pinned_hot_allocation(
        &strides,
        n_expert,
        target_bytes,
        1.0,
        Some(&prof),
        VcacheMode::Global,
    );
    let dyn_floor_100 = compute_dynamic_floor_slots(28, 1.0, pin100.total_experts > 0);
    let mut pinned_mask = vec![false; n_layers * n_expert];
    for il in 0..n_layers {
        for &eid in &pin100.per_layer_eids[il] {
            pinned_mask[il * n_expert + eid] = true;
        }
    }
    let mut pcfg_zero = VcachePolicyConfig::default();
    pcfg_zero.max_swaps_per_layer = 0;
    pcfg_zero.min_floor_slots = 2;
    let mut pol_zero = VcachePolicy::new(
        &strides,
        n_expert,
        target_bytes,
        Some(&prof),
        pcfg_zero,
    );
    let mut resident_mask = vec![false; n_layers * n_expert];
    let mut res_count = 0usize;
    for il in 0..n_layers {
        for eid in 0..n_expert {
            if pol_zero.lookup_slot(il, eid).is_some() {
                resident_mask[il * n_expert + eid] = true;
                res_count += 1;
            }
        }
    }
    let mut zero_swaps_emitted = 0usize;
    for t in 0..ticks.min(16) {
        let il = (t as usize) % n_layers;
        let eids = [
            rng.range_usize(0, n_expert),
            rng.range_usize(0, n_expert),
            rng.range_usize(0, n_expert),
            rng.range_usize(0, n_expert),
        ];
        let cmds = pol_zero.record_and_plan_promotions(il, &eids, true, 4, 0.9, 1.05);
        zero_swaps_emitted += cmds.len();
    }
    let supports = vec![true; n_layers];
    let pmem0 = vec![false; n_layers];
    let excl_mask = build_r4_prewarm_vram_mask(
        n_layers,
        n_expert,
        should_use_inclusive_r4_prewarm_with_excl(true, true),
        &pinned_mask,
        &resident_mask,
    );
    let incl_mask = build_r4_prewarm_vram_mask(
        n_layers,
        n_expert,
        should_use_inclusive_r4_prewarm_with_excl(true, false),
        &vec![false; n_layers * n_expert],
        &resident_mask,
    );
    let ranked_excl = rank_r4_prewarm_candidates_ext(
        n_layers,
        n_expert,
        &supports,
        &pmem0,
        &strides,
        Some(&prof),
        &excl_mask,
        DEFAULT_PMEM0_WEIGHT as f64,
        true,
    );
    let ranked_incl = rank_r4_prewarm_candidates_ext(
        n_layers,
        n_expert,
        &supports,
        &pmem0,
        &strides,
        Some(&prof),
        &incl_mask,
        DEFAULT_PMEM0_WEIGHT as f64,
        true,
    );
    let excl_disjoint = ranked_excl
        .iter()
        .all(|&(il, eid)| !resident_mask[il * n_expert + eid]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        pin100.total_bytes <= target_bytes
            && pin100.total_experts == 36
            && dyn_floor_100 == 0
            && zero_swaps_emitted == 0
            && pol_zero.verify_invariants().is_ok()
            && excl_mask == resident_mask
            && incl_mask.iter().all(|&b| !b)
            && excl_disjoint
            && ranked_excl.len() + res_count == n_layers * n_expert
            && ranked_incl.len() == n_layers * n_expert,
        "ARENA_EXCL=1 skips all resident VRAM experts in Zone-A R4 prewarm with 0 overlap, pin_hot_frac=1.0 pins full VRAM, and max_swaps=0 emits 0 swaps",
        || {
            format!(
                "pin100={} res={res_count} excl_len={} incl_len={} disjoint={excl_disjoint} swaps={zero_swaps_emitted}",
                pin100.total_experts,
                ranked_excl.len(),
                ranked_incl.len()
            )
        },
    )?;
    mix((ranked_excl.len() as u64) ^ ((res_count as u64) << 16));
    checks += 1;

    let pin75 = compute_pinned_hot_allocation(
        &strides,
        n_expert,
        target_bytes,
        0.75,
        Some(&prof),
        VcacheMode::Global,
    );
    let mut pinned75_mask = vec![false; n_layers * n_expert];
    for il in 0..n_layers {
        for &eid in &pin75.per_layer_eids[il] {
            pinned75_mask[il * n_expert + eid] = true;
        }
    }
    let mask75_excl = build_r4_prewarm_vram_mask(
        n_layers,
        n_expert,
        should_use_inclusive_r4_prewarm_with_excl(true, true),
        &pinned75_mask,
        &resident_mask,
    );
    let mask75_incl = build_r4_prewarm_vram_mask(
        n_layers,
        n_expert,
        should_use_inclusive_r4_prewarm_with_excl(true, false),
        &pinned75_mask,
        &resident_mask,
    );
    let ranked75 = rank_r4_prewarm_candidates_ext(
        n_layers,
        n_expert,
        &supports,
        &pmem0,
        &strides,
        Some(&prof),
        &mask75_excl,
        DEFAULT_PMEM0_WEIGHT as f64,
        true,
    );
    let ranked75_set: BTreeSet<(usize, usize)> = ranked75.iter().copied().collect();
    let mut unpinned_res_cnt = 0usize;
    let mut unpinned_res_all_r4 = true;
    let mut pinned_all_excluded = true;
    for il in 0..n_layers {
        for eid in 0..n_expert {
            let idx = il * n_expert + eid;
            if pinned75_mask[idx] {
                if ranked75_set.contains(&(il, eid)) {
                    pinned_all_excluded = false;
                }
            } else if resident_mask[idx] {
                unpinned_res_cnt += 1;
                if !ranked75_set.contains(&(il, eid)) {
                    unpinned_res_all_r4 = false;
                }
            }
        }
    }
    let mask0_excl = build_r4_prewarm_vram_mask(
        n_layers,
        n_expert,
        false,
        &vec![false; n_layers * n_expert],
        &resident_mask,
    );
    let ranked0 = rank_r4_prewarm_candidates_ext(
        n_layers,
        n_expert,
        &supports,
        &pmem0,
        &strides,
        Some(&prof),
        &mask0_excl,
        DEFAULT_PMEM0_WEIGHT as f64,
        true,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        101,
        pin75.total_experts > 0
            && pin75.total_experts < res_count
            && unpinned_res_cnt > 0
            && mask75_excl == pinned75_mask
            && mask75_incl == pinned75_mask
            && pinned_all_excluded
            && unpinned_res_all_r4
            && ranked75.len() + pin75.total_experts == n_layers * n_expert
            && mask0_excl.iter().all(|&b| !b)
            && ranked0.len() == n_layers * n_expert,
        "build_r4_prewarm_vram_mask excludes ONLY pinned VRAM experts while keeping unpinned swappable resident VRAM experts R4-backed",
        || {
            format!(
                "pin75={} res={res_count} unpinned_res={unpinned_res_cnt} all_r4={unpinned_res_all_r4} pinned_excl={pinned_all_excluded} ranked75={} ranked0={}",
                pin75.total_experts,
                ranked75.len(),
                ranked0.len()
            )
        },
    )?;
    mix((ranked75.len() as u64) ^ ((unpinned_res_cnt as u64) << 12));
    checks += 1;

    for &d in &[0usize, 64, 128, 256, 512, 5_120, 7_168] {
        for &nw in &[1usize, 2, 4, 8, 10, 12] {
            let ns = choose_dax_down_stripe_count(d, nw);
            let mut prev_end = 0usize;
            let mut aligned_ok = true;
            for s in 0..ns {
                let (r0, r1) = dax_down_stripe_range(d, ns, s);
                if r0 != prev_end || r1 < r0 || r1 > d {
                    aligned_ok = false;
                }
                if r0 % 4 != 0 || (s + 1 < ns && r1 % 4 != 0) {
                    aligned_ok = false;
                }
                prev_end = r1;
            }
            let dsv_exact = d != 5_120 || nw < 4 || (ns == 4 && dax_down_stripe_range(d, ns, 0) == (0, 1_280));
            check_invariant(
                SUITE,
                scenario,
                seed,
                2,
                (1..=MAX_DAX_DOWN_STRIPES).contains(&ns)
                    && prev_end == d
                    && aligned_ok
                    && dsv_exact,
                "cold-DAX W_down stripe partition covers 0..d contiguously in <=4 4-row-aligned stripes (4x1280 for d=5120)",
                || format!("d={d} nw={nw} ns={ns} prev_end={prev_end} aligned={aligned_ok}"),
            )?;
            checks += 1;
        }
    }

    let mut th_auto = DaxThermalThrottle::new_with_cache_prior(
        DaxThrottleConfig::default(),
        Dsv41CachePriorMode::Auto.to_dax_cache_prior_config(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "th_auto", e))?;
    let mut th_off = DaxThermalThrottle::new_with_cache_prior(
        DaxThrottleConfig::default(),
        Dsv41CachePriorMode::Off.to_dax_cache_prior_config(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "th_off", e))?;
    let ramp: [(i32, bool, DaxThrottleState, DaxThrottleMode, bool); 9] = [
        (65, true, DaxThrottleState::Nominal, DaxThrottleMode::Nominal, false),
        (69, true, DaxThrottleState::Nominal, DaxThrottleMode::Nominal, false),
        (70, true, DaxThrottleState::CachePrior, DaxThrottleMode::Nominal, true),
        (72, true, DaxThrottleState::ThermalThrottled, DaxThrottleMode::ThermalThrottled, true),
        (76, true, DaxThrottleState::ThermalThrottled, DaxThrottleMode::ThermalThrottled, true),
        (77, true, DaxThrottleState::ThermalHalt, DaxThrottleMode::ThermalHalt, false),
        (70, true, DaxThrottleState::ThermalThrottled, DaxThrottleMode::ThermalThrottled, true),
        (68, true, DaxThrottleState::CachePrior, DaxThrottleMode::Nominal, true),
        (67, true, DaxThrottleState::Nominal, DaxThrottleMode::Nominal, false),
    ];
    for (ri, &(tc, ok, exp_st, exp_mode, exp_cp)) in ramp.iter().enumerate() {
        let dec = th_auto.observe_epoch(50_000_000, 25, tc, ok);
        let _ = th_off.observe_epoch(50_000_000, 25, tc, ok);
        let cp_auto_l2 = th_auto
            .cache_prior_decision_for_step(false, true, false, 2)
            .cache_prior_active;
        let cp_auto_l0 = th_auto
            .cache_prior_decision_for_step(false, true, false, 0)
            .cache_prior_active;
        let cp_auto_pf = th_auto
            .cache_prior_decision_for_step(false, true, true, 2)
            .cache_prior_active;
        let cp_auto_det = th_auto
            .cache_prior_decision_for_step(true, true, false, 2)
            .cache_prior_active;
        let cp_auto_nodax = th_auto
            .cache_prior_decision_for_step(false, false, false, 2)
            .cache_prior_active;
        let cp_off_l2 = th_off
            .cache_prior_decision_for_step(false, true, false, 2)
            .cache_prior_active;
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ri as u64,
            dec.mode == exp_mode
                && th_auto.state() == exp_st
                && cp_auto_l2 == exp_cp
                && !cp_auto_l0
                && !cp_auto_pf
                && !cp_auto_det
                && !cp_auto_nodax
                && !cp_off_l2
                && th_auto.verify_invariants().is_ok(),
            "ti-dsv41 DaxThermalThrottle + CachePrior activates only >=70C on non-det DAX decode il>=2 and stays OFF <70C/det/non-DAX/Off",
            || format!("ri={ri} tc={tc} st={:?}/{exp_st:?} cp={cp_auto_l2}/{exp_cp}", th_auto.state()),
        )?;
        mix((th_auto.state() as u64) ^ ((cp_auto_l2 as u64) << 4));
        checks += 1;
    }

    let mut pace_ok = DSV41_THERMAL_PACE_ACTIVE_TEMP_C == 73
        && DSV41_THERMAL_PACE_HARD_TEMP_C == 76
        && DSV41_THERMAL_PACE_MIN_BW_MB_S == 300;
    for &mode in &[
        DaxThrottleMode::Nominal,
        DaxThrottleMode::BandwidthPaced,
        DaxThrottleMode::ThermalThrottled,
        DaxThrottleMode::ThermalHalt,
    ] {
        for &temp_c in &[65i32, 72, 73, 74, 75, 76, 77, 80] {
            for &bw_mb_s in &[0u32, 19, 299, 300, 301, 1_500] {
                for &raw_us in &[0u32, 35_000, 75_000, 250_000, 500_000] {
                    let got = effective_dsv41_thermal_pace_us(mode, temp_c, bw_mb_s, raw_us);
                    let cap = raw_us.min(250_000);
                    let exp = match mode {
                        DaxThrottleMode::Nominal => 0,
                        DaxThrottleMode::ThermalHalt => cap,
                        DaxThrottleMode::BandwidthPaced => {
                            if bw_mb_s >= 300 { cap } else { 0 }
                        }
                        DaxThrottleMode::ThermalThrottled => {
                            if temp_c >= 76 || (temp_c >= 73 && bw_mb_s >= 300) {
                                cap
                            } else {
                                0
                            }
                        }
                    };
                    if got != exp {
                        pace_ok = false;
                    }
                    mix((got as u64) ^ ((temp_c as u64) << 20));
                }
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        29,
        pace_ok
            && effective_dsv41_thermal_pace_us(DaxThrottleMode::ThermalThrottled, 74, 19, 35_000)
                == 0
            && effective_dsv41_thermal_pace_us(DaxThrottleMode::ThermalThrottled, 75, 299, 75_000)
                == 0
            && effective_dsv41_thermal_pace_us(DaxThrottleMode::ThermalThrottled, 73, 300, 35_000)
                == 35_000
            && effective_dsv41_thermal_pace_us(DaxThrottleMode::ThermalThrottled, 76, 0, 75_000)
                == 75_000
            && effective_dsv41_thermal_pace_us(DaxThrottleMode::ThermalHalt, 77, 0, 250_000)
                == 250_000,
        "effective_dsv41_thermal_pace_us never sleeps when Optane is idle (<300 MB/s at <76C) and enforces hard pacing at >=76C or active >=73C&&>=300MB/s",
        || format!("pace_ok={pace_ok}"),
    )?;
    checks += 1;

    for (ci, &n_exp) in [32usize, 384, 600].iter().enumerate() {
        let top_k = 8usize;
        let logits: Vec<f32> = (0..n_exp)
            .map(|e| rng.signed_f32(3.5) + if e == 0 { 22.0 } else { 0.0 })
            .collect();
        let bias: Vec<f32> = (0..n_exp).map(|_| rng.signed_f32(0.4)).collect();
        let mut res_bits = vec![0u32; (n_exp + 31) / 32];
        for e in 0..n_exp {
            if rng.next_u32() % 3 == 0 {
                res_bits[e >> 5] |= 1u32 << (e & 31);
            }
        }
        let w_scale = 2.5f32;
        let (base_ids, base_w) = rerank_dsv41_cache_prior(
            &logits,
            Some(&bias),
            &res_bits,
            top_k,
            2,
            10_000,
            w_scale,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30 + ci as u64, "base rerank", e))?;
        for &prot_k in &[0usize, 2, top_k] {
            for &bonus_bps in &[10_000u16, 15_000, 20_000] {
                for &use_bias in &[false, true] {
                    let b_opt = if use_bias { Some(bias.as_slice()) } else { None };
                    let mut got_ids = vec![0usize; top_k];
                    let mut got_w = vec![0.0f32; top_k];
                    rerank_dsv41_cache_prior_into(
                        &logits,
                        b_opt,
                        &res_bits,
                        top_k,
                        prot_k,
                        bonus_bps,
                        w_scale,
                        &mut got_ids,
                        &mut got_w,
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40 + ci as u64, "rerank_into", e))?;
                    let (ref_ids, ref_w, margin) = oracle_rerank_dsv41_cache_prior_f64(
                        &logits, b_opt, &res_bits, top_k, prot_k, bonus_bps, w_scale,
                    );
                    let ids_ok = margin < 1e-4 || got_ids == ref_ids;
                    let w_sum: f64 = got_w.iter().map(|&w| w as f64).sum();
                    let w_err = if got_ids == ref_ids {
                        got_w
                            .iter()
                            .zip(ref_w.iter())
                            .map(|(&g, &e)| ((g as f64) - e).abs())
                            .fold(0.0f64, f64::max)
                    } else {
                        0.0
                    };
                    let prot_ok = !use_bias
                        || got_ids[..prot_k.min(top_k)] == base_ids[..prot_k.min(top_k)];
                    let noop_ok = !(use_bias && bonus_bps == 10_000)
                        || (got_ids == base_ids
                            && got_w
                                .iter()
                                .zip(base_w.iter())
                                .all(|(a, b)| a.to_bits() == b.to_bits()));
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        50 + ci as u64,
                        ids_ok
                            && w_err <= 1e-5
                            && (w_sum - (w_scale as f64)).abs() <= 1e-4
                            && prot_ok
                            && noop_ok,
                        "rerank_dsv41_cache_prior_into matches pure-f64 sqrt(softplus) oracle, preserves protected_k, keeps weights unperturbed, and is bit-exact no-op at bonus=10000",
                        || {
                            format!(
                                "n={n_exp} prot={prot_k} bonus={bonus_bps} bias={use_bias} margin={margin:.3e} w_err={w_err:.3e} w_sum={w_sum:.6}"
                            )
                        },
                    )?;
                    mix((got_ids[0] as u64) ^ (got_w[0].to_bits() as u64));
                    checks += 1;
                }
            }
        }
    }

    let err_ok = rerank_dsv41_cache_prior(&[], None, &[], 1, 0, 10_000, 1.0).is_err()
        && rerank_dsv41_cache_prior(&[1.0, 2.0], None, &[], 0, 0, 10_000, 1.0).is_err()
        && rerank_dsv41_cache_prior(&[1.0, 2.0], None, &[], 3, 0, 10_000, 1.0).is_err()
        && rerank_dsv41_cache_prior(&[1.0, 2.0], Some(&[0.0]), &[], 1, 0, 10_000, 1.0).is_err()
        && rerank_dsv41_cache_prior(&[1.0, 2.0], None, &[], 1, 0, 9_999, 1.0).is_err()
        && rerank_dsv41_cache_prior(&[f32::NAN, 1.0], None, &[], 1, 0, 10_000, 1.0).is_err()
        && rerank_dsv41_cache_prior(&[1.0, 2.0], None, &[], 1, 0, 10_000, f32::INFINITY).is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        err_ok,
        "rerank_dsv41_cache_prior rejects invalid dims, bias len, bonus<10000, and non-finite inputs",
        || format!("err_ok={err_ok}"),
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

pub(super) fn run_dsv41_wave_a8_speed_squeeze_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_wave_a8_speed_squeeze";
    let mut rng = SimRng::new(seed ^ 0xA808_1214_59EE);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        trace_hash ^= v;
        trace_hash = trace_hash.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let def_cfg = Dsv41RuntimeConfig::default();
    let cfg_h15 = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_VCACHE_HYSTERESIS" => Some("1.50".to_string()),
        "TI_DSV41_R4_ZONE_A_RESERVE_MIB" => Some("2048".to_string()),
        _ => None,
    });
    let cfg_h_lo = Dsv41RuntimeConfig::parse_from(|k| (k == "TI_DSV41_VCACHE_HYSTERESIS").then(|| "1.0".to_string()));
    let cfg_h_hi = Dsv41RuntimeConfig::parse_from(|k| (k == "TI_DSV41_VCACHE_HYSTERESIS").then(|| "4.0".to_string()));
    let cfg_bad_lo = Dsv41RuntimeConfig::parse_from(|k| (k == "TI_DSV41_VCACHE_HYSTERESIS").then(|| "0.99".to_string()));
    let cfg_bad_hi = Dsv41RuntimeConfig::parse_from(|k| (k == "TI_DSV41_VCACHE_HYSTERESIS").then(|| "4.01".to_string()));
    let cfg_bad_nan = Dsv41RuntimeConfig::parse_from(|k| (k == "TI_DSV41_VCACHE_HYSTERESIS").then(|| "NaN".to_string()));
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        (DEFAULT_VCACHE_HYSTERESIS - 1.25).abs() < 1e-6
            && (MIN_VCACHE_HYSTERESIS - 1.0).abs() < 1e-6
            && (MAX_VCACHE_HYSTERESIS - 4.0).abs() < 1e-6
            && (def_cfg.vcache_hysteresis - 1.25).abs() < 1e-6
            && cfg_h15.as_ref().is_ok_and(|c| (c.vcache_hysteresis - 1.5).abs() < 1e-6 && c.r4_zone_a_reserve_mib == 2_048)
            && cfg_h_lo.as_ref().is_ok_and(|c| (c.vcache_hysteresis - 1.0).abs() < 1e-6)
            && cfg_h_hi.as_ref().is_ok_and(|c| (c.vcache_hysteresis - 4.0).abs() < 1e-6)
            && cfg_bad_lo.is_err()
            && cfg_bad_hi.is_err()
            && cfg_bad_nan.is_err(),
        "TI_DSV41_VCACHE_HYSTERESIS defaults to 1.25, validates 1.0..=4.0, and allows 2048 MiB FSDAX Zone-A reserve",
        || format!("def={} h15={cfg_h15:?}", def_cfg.vcache_hysteresis),
    )?;
    checks += 1;

    let headroom = R4_PIN_MEMLOCK_HEADROOM_BYTES as u64;
    let gib = 1024usize * 1024 * 1024;
    let pin_edge_ok = headroom == 512 * 1024 * 1024
        && effective_r4_pin_cap_bytes(0, Some(64 * gib as u64)) == 0
        && effective_r4_pin_cap_bytes(64 * gib, None) == 64 * gib
        && effective_r4_pin_cap_bytes(64 * gib, Some(u64::MAX)) == 64 * gib
        && effective_r4_pin_cap_bytes(64 * gib, Some(256 * 1024 * 1024)) == 0
        && effective_r4_pin_cap_bytes(64 * gib, Some(headroom)) == 0
        && effective_r4_pin_cap_bytes(64 * gib, Some(32 * (gib as u64))) == (32 * gib - headroom as usize)
        && effective_r4_pin_cap_bytes(16 * gib, Some(32 * (gib as u64))) == 16 * gib;
    let mut pin_seeded_ok = true;
    for _ in 0..32 {
        let req = rng.range_usize(0, 128) * (512 * 1024 * 1024);
        let lim_opt = match rng.range_usize(0, 4) {
            0 => None,
            1 => Some(u64::MAX),
            2 => Some((rng.range_usize(0, 128) as u64) * (512 * 1024 * 1024)),
            _ => Some((rng.range_usize(0, 1024) as u64) * (1024 * 1024)),
        };
        let got = effective_r4_pin_cap_bytes(req, lim_opt);
        if got > req {
            pin_seeded_ok = false;
        }
        if let Some(lim) = lim_opt {
            if lim != u64::MAX && (got as u64) > lim.saturating_sub(headroom) {
                pin_seeded_ok = false;
            }
        }
        mix(got as u64);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        pin_edge_ok && pin_seeded_ok,
        "effective_r4_pin_cap_bytes enforces RLIMIT_MEMLOCK minus 512 MiB headroom with safe fallback to 0",
        || format!("edge={pin_edge_ok} seeded={pin_seeded_ok}"),
    )?;
    checks += 1;

    let blk_ok = DEFAULT_DSPARK_R4_HEADROOM_MIB == 512
        && BLOCK_DSPARK_IQ2_XXS_R4_BYTES == 296
        && BLOCK_DSPARK_Q2_K_R4_BYTES == 336
        && BLOCK_DSPARK_MXFP4_R4_BYTES == 544
        && dspark_r4_block_bytes(GgmlType::IQ2_XXS) == Some(296)
        && dspark_r4_block_bytes(GgmlType::Q2_K) == Some(336)
        && dspark_r4_block_bytes(GgmlType::MXFP4) == Some(544)
        && dspark_r4_block_bytes(GgmlType::Q8_0).is_none()
        && dspark_r4_block_bytes(GgmlType::F16).is_none();

    let res_q8_dax = estimate_dspark_r4_reserve_mib_from_shapes(
        3,
        384,
        5_120,
        2_048,
        GgmlType::Q8_0,
        GgmlType::Q8_0,
        GgmlType::Q8_0,
        3_200 * 1024 * 1024,
        64 * 1024 * 1024,
        true,
        true,
    );
    let res_q8_ram = estimate_dspark_r4_reserve_mib_from_shapes(
        3,
        384,
        5_120,
        2_048,
        GgmlType::Q8_0,
        GgmlType::Q8_0,
        GgmlType::Q8_0,
        3_200 * 1024 * 1024,
        64 * 1024 * 1024,
        true,
        false,
    );
    let res_iq2 = estimate_dspark_r4_reserve_mib_from_shapes(
        3,
        384,
        5_120,
        2_048,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XXS,
        0,
        64 * 1024 * 1024,
        true,
        true,
    );
    let res_q2k = estimate_dspark_r4_reserve_mib_from_shapes(
        3,
        384,
        5_120,
        2_048,
        GgmlType::Q2_K,
        GgmlType::Q2_K,
        GgmlType::Q2_K,
        0,
        64 * 1024 * 1024,
        true,
        true,
    );
    let res_mxfp4 = estimate_dspark_r4_reserve_mib_from_shapes(
        3,
        384,
        5_120,
        2_048,
        GgmlType::MXFP4,
        GgmlType::MXFP4,
        GgmlType::MXFP4,
        0,
        64 * 1024 * 1024,
        true,
        true,
    );
    let res_nor4_dax = estimate_dspark_r4_reserve_mib_from_shapes(
        3,
        384,
        5_120,
        2_048,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XXS,
        3_200 * 1024 * 1024,
        64 * 1024 * 1024,
        false,
        true,
    );
    let missing_path_ok = estimate_dspark_r4_reserve_mib_from_gguf_path(
        Path::new("/nonexistent/wave_a8_dspark_missing.gguf"),
        true,
        true,
    )
    .is_none();

    let mut formula_ok = true;
    for &ty in &[GgmlType::IQ2_XXS, GgmlType::Q2_K, GgmlType::MXFP4] {
        let nl = rng.range_usize(1, 5);
        let ne = rng.range_usize(4, 32);
        let d = rng.range_usize(1, 6) * 256;
        let ff = rng.range_usize(1, 6) * 256;
        let mk_b = rng.range_usize(0, 40) * (1024 * 1024);
        let got = estimate_dspark_r4_reserve_mib_from_shapes(
            nl, ne, d, ff, ty, ty, ty, 0, mk_b, true, true,
        );
        let blk = match ty {
            GgmlType::IQ2_XXS => 296usize,
            GgmlType::Q2_K => 336usize,
            GgmlType::MXFP4 => 544usize,
            _ => 0usize,
        };
        let align64 = |v: usize| (v + 63) & !63;
        let ng_ff = (ff + 3) / 4;
        let ng_d = (d + 3) / 4;
        let gate_b = align64(ng_ff * (d / 256) * blk);
        let down_b = align64(ng_d * (ff / 256) * blk);
        let total_b = (2 * gate_b + down_b) * (nl * ne) + mk_b;
        let exp = (total_b + 1024 * 1024 - 1) / (1024 * 1024) + 512;
        if got != exp {
            formula_ok = false;
        }
        mix((got as u64) ^ ((nl as u64) << 16));
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        blk_ok
            && res_q8_dax == 576
            && res_q8_ram == 3_776
            && res_nor4_dax == 576
            && res_q8_dax < 1_024
            && res_iq2 < res_q2k
            && res_q2k < res_mxfp4
            && missing_path_ok
            && formula_ok,
        "exact dynamic DSpark host reserve frees ~3.5 GiB Zone-A on FSDAX DSpark-Q8_0 and matches exact R4 shape formula for IQ2_XXS/Q2_K/MXFP4",
        || format!("q8_dax={res_q8_dax} q8_ram={res_q8_ram} iq2={res_iq2} q2k={res_q2k} mxfp4={res_mxfp4} formula={formula_ok}"),
    )?;
    checks += 1;

    let wu_cfg0 = Dsv41RuntimeConfig::parse_from(|k| {
        (k == "TI_DSV41_VCACHE_WARMUP_STEPS").then(|| "0".to_string())
    });
    let wu_cfg_max = Dsv41RuntimeConfig::parse_from(|k| {
        (k == "TI_DSV41_VCACHE_WARMUP_STEPS").then(|| "65536".to_string())
    });
    let wu_cfg_bad_hi = Dsv41RuntimeConfig::parse_from(|k| {
        (k == "TI_DSV41_VCACHE_WARMUP_STEPS").then(|| "65537".to_string())
    });
    let wu_cfg_bad_neg = Dsv41RuntimeConfig::parse_from(|k| {
        (k == "TI_DSV41_VCACHE_WARMUP_STEPS").then(|| "-1".to_string())
    });
    let mut wu_matrix_ok = DEFAULT_VCACHE_WARMUP_STEPS == 64
        && MAX_VCACHE_WARMUP_STEPS == 65_536
        && (DEFAULT_VCACHE_WARMUP_HYSTERESIS - 1.15).abs() < 1e-6
        && DEFAULT_VCACHE_WARMUP_MAX_SWAPS == 4
        && def_cfg.vcache_warmup_steps == 64
        && wu_cfg0.as_ref().is_ok_and(|c| c.vcache_warmup_steps == 0)
        && wu_cfg_max.as_ref().is_ok_and(|c| c.vcache_warmup_steps == 65_536)
        && wu_cfg_bad_hi.is_err()
        && wu_cfg_bad_neg.is_err();
    for &wu in &[0u64, 1, 64, 256] {
        for &st_sw in &[0usize, 1, 2, 4, 6, 9] {
            let exp_wu_sw = if st_sw == 0 || wu == 0 {
                st_sw.min(6)
            } else {
                st_sw.min(6).max(4)
            };
            if effective_vcache_warmup_max_swaps(st_sw, wu) != exp_wu_sw {
                wu_matrix_ok = false;
            }
            for &st_h in &[1.0f32, 1.10, 1.15, 1.25, 1.50, 2.50] {
                for &step in &[0u64, 1, 63, 64, 255, 256] {
                    let (gh, gsw) = effective_vcache_step_policy(step, wu, st_h, st_sw);
                    let (eh, esw) = if st_sw == 0 {
                        (st_h, 0)
                    } else if step < wu {
                        (st_h.min(1.15), st_sw.min(6).max(4))
                    } else {
                        (st_h, st_sw.min(6))
                    };
                    if (gh - eh).abs() > 1e-6 || gsw != esw {
                        wu_matrix_ok = false;
                    }
                    let prot = should_protect_warm_decode_from_prefill_scan(step, wu);
                    if prot != (wu > 0 && step >= wu) {
                        wu_matrix_ok = false;
                    }
                    mix(((gsw as u64) << 8) ^ (prot as u64) ^ step);
                }
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        wu_matrix_ok,
        "2-phase vcache warmup hysteresis smoothly transitions from fast warmup (<=1.15, swaps>=4) to steady policy and guards warm decode against prefill scans",
        || format!("wu_matrix_ok={wu_matrix_ok}"),
    )?;
    checks += 1;

    let n_layers_sc = 4usize;
    let n_exp_sc = 16usize;
    let strides_sc = [8_600_000usize; 4];
    let target_sc = 16usize * 8_600_000;
    let mut prof_sc = vec![0u64; n_layers_sc * n_exp_sc];
    for il in 0..n_layers_sc {
        for r in 0..n_exp_sc {
            prof_sc[il * n_exp_sc + r] = 1_000 / ((r as u64) + 1);
        }
    }
    let mut pol_sc = VcachePolicy::new(
        &strides_sc,
        n_exp_sc,
        target_sc,
        Some(&prof_sc),
        VcachePolicyConfig::default(),
    );
    for step in 0..8usize {
        let il = step % n_layers_sc;
        let _ = pol_sc.record_and_plan_promotions(il, &[0, 1, 2, 3], true, 4, 0.985, 1.15);
    }
    let snap_slots: Vec<Vec<Option<(usize, usize)>>> = (0..n_layers_sc)
        .map(|il| (0..n_exp_sc).map(|e| pol_sc.lookup_slot(il, e)).collect())
        .collect();
    let tick_before = pol_sc.tick();
    let swaps_before = pol_sc.swaps;
    let acc_before = pol_sc.accesses;
    let hits_before = pol_sc.hits;
    let mut expected_acc_delta = 0u64;
    let mut expected_hits_delta = 0u64;
    for scan_i in 0..32usize {
        let il = scan_i % n_layers_sc;
        let cold_eids = [
            8 + ((scan_i + (seed as usize)) % 8),
            9 + ((scan_i + 1) % 7),
            0,
            10 + (scan_i % 6),
        ];
        let touched = vcache_policy_touch_scan(&mut pol_sc, il, &cold_eids);
        expected_acc_delta += cold_eids.len() as u64;
        for &e in &cold_eids {
            if snap_slots[il][e].is_some() {
                expected_hits_delta += 1;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + scan_i as u64,
            touched == cold_eids.len(),
            "vcache_policy_touch_scan reports exact touched count",
            || format!("touched={touched} expected={}", cold_eids.len()),
        )?;
    }
    let oob_touch = vcache_policy_touch_scan(&mut pol_sc, n_layers_sc + 1, &[0, 1]);
    let empty_touch = vcache_policy_touch_scan(&mut pol_sc, 0, &[]);
    let slots_unchanged = (0..n_layers_sc)
        .all(|il| (0..n_exp_sc).all(|e| pol_sc.lookup_slot(il, e) == snap_slots[il][e]));
    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        oob_touch == 0
            && empty_touch == 0
            && slots_unchanged
            && pol_sc.tick() == tick_before
            && pol_sc.swaps == swaps_before
            && pol_sc.accesses == acc_before + expected_acc_delta
            && pol_sc.hits == hits_before + expected_hits_delta
            && pol_sc.verify_invariants().is_ok(),
        "vcache_policy_touch_scan records exact hits/accesses with 0 evictions, 0 tick advance, and 100% protected resident slots",
        || {
            format!(
                "slots_unchanged={slots_unchanged} tick={}/{} swaps={}/{} acc={}/{} hits={}/{}",
                pol_sc.tick(),
                tick_before,
                pol_sc.swaps,
                swaps_before,
                pol_sc.accesses,
                acc_before + expected_acc_delta,
                pol_sc.hits,
                hits_before + expected_hits_delta
            )
        },
    )?;
    mix(pol_sc.hits ^ (pol_sc.accesses << 16));
    checks += 1;

    Ok((checks, trace_hash))
}
