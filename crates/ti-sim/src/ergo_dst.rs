use std::collections::BTreeMap;

use ti_cuda::validate_sm75_static_smem;
use ti_ergo::config::{
    plan_ergo_3tier_budget, ErgoAttentionKind, ErgoBudgetInput, ErgoConfig, ErgoKvQuant,
    ErgoMlpKind, ErgoRuntimeConfig, ERGO_CUDA_SLAB_BYTES, ERGO_DEFAULT_CUDA_OVERHEAD_MIB,
    ERGO_SYS_RAM_HARD_CAP_MIB, ERGO_VRAM_HARD_CAP_MIB, ERGO_ZONE_A_CAP_MIB,
};
use ti_ergo::dspark::{ErgoDsparkConfig, ErgoDsparkSpecSession, SpecVerifyState};
use ti_ergo::moe::ExpertTier;
use ti_ergo::ptx::{audit_ptx_sm75, ERGO_CUDA_SRC, ERGO_MAX_CTA_SMEM_BYTES};
use ti_ergo::vcache::ErgoVcache;
use ti_kv::{KvDtype, PagedKvPool};
use ti_moe::dax_throttle::{
    DaxThrottleConfig, DaxThrottleMode, DEFAULT_DAX_MAX_READ_MB_PER_S, DEFAULT_DAX_THROTTLE_TEMP_C,
};
use ti_moe::vcache_policy::{VcacheMode, VcachePolicyConfig};

use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, FaultConfig, SimConfig, SimFailure,
    SimReport, SimRng, ZipfSampler,
};

const SUITE: &str = "ergo_dst";

#[inline]
fn fold_trace(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

fn run_static_invariants_once() -> Result<u64, SimFailure> {
    let scenario = "ergo_static_invariants";
    let seed = 0u64;
    let mut checks = 0u64;

    let cfg = ErgoConfig::official_1t();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        cfg.validate().is_ok()
            && cfg.n_layer == 64
            && cfg.n_swa_layers() == 48
            && cfg.n_global_layers() == 16
            && cfg.num_dense_blocks == 1
            && cfg.n_moe_layers() == 63
            && cfg.q_dim() == 8192
            && cfg.kv_dim() == 1024
            && cfg.attn_kind(0) == ErgoAttentionKind::SlidingWindow { window: 512 }
            && cfg.attn_kind(3) == ErgoAttentionKind::GlobalNoPe
            && cfg.mlp_kind(0) == ErgoMlpKind::Dense
            && cfg.mlp_kind(1) == ErgoMlpKind::SparseMoE,
        "Ergo official 1.1T geometry matches 64L 3:1 SWA-512/NoPE and 1 dense + 63 MoE",
        || format!("swa={} global={} moe={}", cfg.n_swa_layers(), cfg.n_global_layers(), cfg.n_moe_layers()),
    )?;
    checks += 1;

    let ds_cfg = ErgoDsparkConfig::official_3b();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        ds_cfg.validate(cfg.n_layer).is_ok()
            && ds_cfg.num_hidden_layers == 5
            && ds_cfg.block_size == 8
            && ds_cfg.max_draft_tokens() == 7
            && ds_cfg.target_layer_ids == [1, 16, 31, 46, 61]
            && ds_cfg.markov_rank == 256,
        "Ergo-dspark official 3.24B config matches 5L block-8 Markov-256 spec",
        || format!("ds_cfg={ds_cfg:?}"),
    )?;
    checks += 1;

    let mut env_ok = BTreeMap::new();
    env_ok.insert("TI_ERGO_THREADS", "12");
    env_ok.insert("TI_ERGO_VRAM_CAP_MIB", "21504");
    env_ok.insert("TI_ERGO_OPTANE_MAX_MB_S", "12000");
    env_ok.insert("TI_ERGO_OPTANE_THROTTLE_C", "72");
    env_ok.insert("TI_ERGO_KV_QUANT", "q8_0");
    env_ok.insert("TI_ERGO_VCACHE_MODE", "global");
    let parsed_ok = ErgoRuntimeConfig::parse_from(|k| env_ok.get(k).map(|s| (*s).to_string()));
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        parsed_ok.is_ok() && parsed_ok.as_ref().unwrap().dax_throttle_config().is_ok(),
        "valid ErgoRuntimeConfig env parses cleanly",
        || format!("parsed={parsed_ok:?}"),
    )?;

    let mut env_bad_vram = env_ok.clone();
    env_bad_vram.insert("TI_ERGO_VRAM_CAP_MIB", "22000");
    let bad_vram = ErgoRuntimeConfig::parse_from(|k| env_bad_vram.get(k).map(|s| (*s).to_string()));
    let mut env_bad_bw = env_ok.clone();
    env_bad_bw.insert("TI_ERGO_OPTANE_MAX_MB_S", "15000");
    let bad_bw = ErgoRuntimeConfig::parse_from(|k| env_bad_bw.get(k).map(|s| (*s).to_string()));
    let mut env_bad_temp = env_ok;
    env_bad_temp.insert("TI_ERGO_OPTANE_THROTTLE_C", "75");
    let bad_temp = ErgoRuntimeConfig::parse_from(|k| env_bad_temp.get(k).map(|s| (*s).to_string()));
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        bad_vram.is_err() && bad_bw.is_err() && bad_temp.is_err(),
        "ErgoRuntimeConfig rejects VRAM > 21504 MiB, Optane > 12 GB/s, and throttle > 72 C",
        || format!("vram={bad_vram:?} bw={bad_bw:?} temp={bad_temp:?}"),
    )?;
    checks += 2;

    let base_inp = ErgoBudgetInput {
        dense_vram_bytes: 12_200 * 1024 * 1024,
        dspark_vram_bytes: 1_850 * 1024 * 1024,
        total_routed_bytes: 260usize * 1024 * 1024 * 1024,
        mean_expert_bytes: 16_800_000,
        max_context: 16_384,
        max_slots: 1,
        kv_quant: ErgoKvQuant::Q8_0,
        vram_cap_bytes: ERGO_VRAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_cap_bytes: ERGO_ZONE_A_CAP_MIB * 1024 * 1024,
        sys_ram_cap_bytes: ERGO_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
        zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
        scratch_vram_bytes: 512 * 1024 * 1024,
        cuda_overhead_bytes: ERGO_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
        target_decode_tok_s: 6.0,
        hot_hit_rate: 0.80,
        relu2_active_frac: 0.15,
        optane_max_read_mb_s: DEFAULT_DAX_MAX_READ_MB_PER_S,
    };
    let plan = plan_ergo_3tier_budget(&cfg, &base_inp).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 4, "valid 1.1T Ergo 3-tier budget must succeed", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        plan.total_vram_bytes <= ERGO_VRAM_HARD_CAP_MIB * 1024 * 1024
            && plan.zone_b_spill_bytes == 0
            && plan.total_sys_ram_bytes <= ERGO_SYS_RAM_HARD_CAP_MIB * 1024 * 1024
            && plan.projected_optane_mb_s <= DEFAULT_DAX_MAX_READ_MB_PER_S as f64
            && plan.vcache_slots + plan.zone_a_expert_slots + plan.optane_cold_experts
                == cfg.n_moe_layers() * cfg.n_expert,
        "1.1T Ergo 3-tier plan conserves experts and respects VRAM/SysRAM/Zone-B/Optane caps",
        || format!("plan={plan:?}"),
    )?;

    let mut over_vram = base_inp.clone();
    over_vram.vram_cap_bytes = (ERGO_VRAM_HARD_CAP_MIB + 64) * 1024 * 1024;
    let mut over_sys = base_inp.clone();
    over_sys.sys_ram_cap_bytes = (ERGO_SYS_RAM_HARD_CAP_MIB + 1024) * 1024 * 1024;
    let mut over_optane = base_inp;
    over_optane.hot_hit_rate = 0.05;
    over_optane.relu2_active_frac = 1.0;
    over_optane.target_decode_tok_s = 20.0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        plan_ergo_3tier_budget(&cfg, &over_vram).is_err()
            && plan_ergo_3tier_budget(&cfg, &over_sys).is_err()
            && plan_ergo_3tier_budget(&cfg, &over_optane).is_err(),
        "3-tier budget rejects over-VRAM, over-SysRAM, and over-Optane bandwidth plans",
        || "expected budget cap rejections".to_string(),
    )?;
    checks += 2;

    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        validate_sm75_static_smem(ERGO_MAX_CTA_SMEM_BYTES).is_ok()
            && ERGO_MAX_CTA_SMEM_BYTES <= 17_920,
        "ERGO_MAX_CTA_SMEM_BYTES respects Turing sm_75 17,920 B cap",
        || format!("smem={ERGO_MAX_CTA_SMEM_BYTES}"),
    )?;
    for sym in [
        "k_ergo_rmsnorm_f32",
        "k_ergo_qk_norm_rope_f32",
        "k_ergo_gated_residual_f32",
        "k_ergo_gqa_attn_f32",
        "k_ergo_iq2_xxs_wup_relu2_f32",
        "k_ergo_col_wdown_sparse_f32",
        "k_ergo_markov_bias_f32",
    ] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            ERGO_CUDA_SRC.contains(sym),
            "ERGO_CUDA_SRC exports all required sm_75 kernels",
            || format!("missing kernel symbol {sym}"),
        )?;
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
            8,
            !ERGO_CUDA_SRC.contains(banned),
            "ERGO_CUDA_SRC contains zero banned sm_80+ tokens",
            || format!("found banned token {banned}"),
        )?;
    }
    let clean_ptx = ".version 6.5\n.target sm_75\n.address_size 64\n.visible .entry k_ok() { ret; }\n";
    let bad_ptx = ".version 7.0\n.target sm_75\n.visible .entry k_bad() { cp.async.ca.shared.global [%r0], [%rd0], 4; ret; }\n";
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        audit_ptx_sm75(clean_ptx).is_ok() && audit_ptx_sm75(bad_ptx).is_err(),
        "audit_ptx_sm75 accepts sm_75 PTX and rejects cp.async",
        || "audit_ptx_sm75 check failed".to_string(),
    )?;
    checks += 17;

    Ok(checks)
}

fn run_vcache_and_dax_throttle_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "ergo_vcache_dax_throttle_dst";
    let mut rng = SimRng::new(seed ^ 0xE260_DA7A_0001);
    let faults = FaultConfig::for_seed(seed);
    let mut trace_hash = seed ^ 0xE260_1001;
    let n_layers = 4usize;
    let n_expert = 16usize;
    let stride = 4096usize;
    let vram_bytes = n_layers * 4 * stride;
    let mode = if rng.chance(1, 2) {
        VcacheMode::Global
    } else {
        VcacheMode::Uniform
    };

    let mut vcache = ErgoVcache::new(
        &vec![stride; n_layers],
        n_expert,
        vram_bytes,
        6,
        None,
        VcachePolicyConfig {
            mode,
            min_floor_slots: 2,
            max_swaps_per_layer: 2,
            admit_min_score: 0.5,
            ema_decay_override: None,
            deterministic: false,
        },
        DaxThrottleConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "ErgoVcache::new", e))?;

    let zipf = ZipfSampler::new(n_expert, 1.15);
    let mut checks = 0u64;
    let mut saw_thermal = false;
    let mut saw_halt = false;
    let mut saw_bw = false;

    for tick in 0..ticks {
        let layer = rng.next_usize(n_layers);
        let mut eids = [0usize; 4];
        for e in &mut eids {
            *e = zipf.sample(&mut rng);
        }

        let mut cold_hits = 0u64;
        for &eid in &eids {
            if vcache.lookup_tier(layer, eid) == ExpertTier::OptaneDax {
                cold_hits += 1;
            }
        }

        let phase = tick % 32;
        let forced_bw_burst = phase == 1 || phase == 2;
        let burst = forced_bw_burst || rng.chance(1, 5);
        let optane_bytes = if forced_bw_burst {
            650_000_000u64
        } else if burst {
            420_000_000u64
        } else {
            cold_hits * 16_000_000u64
        };
        let elapsed_ms = rng.range_usize(15, 28) as u32;

        let temp_c = if phase < 8 {
            60
        } else if phase < 16 {
            72 + ((phase - 8) / 2) as i32
        } else if phase < 20 {
            77
        } else if phase < 26 {
            70
        } else {
            64
        };
        let media_ok = if phase == 1 || phase == 2 || phase == 10 {
            true
        } else {
            !rng.chance((faults.corrupt_byte_pct as u64).clamp(1, 20), 100)
        };

        let (cmds, dec) = vcache.record_step(
            layer,
            &eids,
            optane_bytes,
            elapsed_ms,
            temp_c,
            media_ok,
            2,
            0.98,
            1.15,
        );

        let mode_tag = match dec.mode {
            DaxThrottleMode::Nominal => 0u64,
            DaxThrottleMode::BandwidthPaced => {
                saw_bw = true;
                1u64
            }
            DaxThrottleMode::ThermalThrottled => {
                saw_thermal = true;
                2u64
            }
            DaxThrottleMode::ThermalHalt => {
                saw_halt = true;
                3u64
            }
        };
        fold_trace(&mut trace_hash, (tick << 8) | (mode_tag << 4) | (cmds.len() as u64));

        if !media_ok || temp_c >= 77 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                dec.mode == DaxThrottleMode::ThermalHalt
                    && dec.allowed_cold_experts == 0
                    && cmds.is_empty(),
                "critical temp or unhealthy media forces ThermalHalt with 0 cold experts and 0 promotions",
                || format!("temp={temp_c} media_ok={media_ok} dec={dec:?} cmds={}", cmds.len()),
            )?;
        }
        if dec.mode != DaxThrottleMode::Nominal {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                cmds.is_empty() && !dec.allow_bg_repack,
                "non-Nominal DAX mode suppresses background promotions",
                || format!("dec={dec:?} cmds={}", cmds.len()),
            )?;
        }

        for cmd in cmds {
            vcache.complete_promotion(cmd);
        }
        vcache
            .verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "ErgoVcache::verify_invariants", e))?;
        checks += 2;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        ticks,
        saw_thermal && saw_halt && (saw_bw || ticks < 16),
        "DST exercised BandwidthPaced, ThermalThrottled, and ThermalHalt modes",
        || format!("saw_bw={saw_bw} saw_thermal={saw_thermal} saw_halt={saw_halt}"),
    )?;
    checks += 1;
    Ok((checks, trace_hash))
}

fn run_dspark_spec_kv_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "ergo_dspark_spec_kv_dst";
    let mut rng = SimRng::new(seed ^ 0xE260_5BEC_0002);
    let faults = FaultConfig::for_seed(seed);
    let mut trace_hash = seed ^ 0xE260_2002;
    let is_swa: Vec<bool> = (0..8).map(|il| (il + 1) % 4 != 0).collect();
    let max_blocks = 64usize;
    let max_rings = 4usize;
    let mut pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, max_blocks, max_rings);
    let mut session = ErgoDsparkSpecSession::new(8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "ErgoDsparkSpecSession::new", e))?;

    let (mut seq, _swa) = pool
        .allocate_seq(&[])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "allocate_seq", e))?;

    let mut checks = 0u64;
    let mut expected_len = 0usize;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        session.commit_or_rollback(&mut pool, &mut seq, 0).is_err()
            && session.begin_verify(&mut pool, &mut seq, &[]).is_err()
            && session.begin_verify(&mut pool, &mut seq, &[1; 8]).is_err()
            && *session.state() == SpecVerifyState::Idle
            && seq.seq_len == 0,
        "ErgoDsparkSpecSession rejects Idle commit and invalid draft_tokens bounds without mutating state",
        || format!("state={:?} seq_len={}", session.state(), seq.seq_len),
    )?;
    checks += 1;

    for tick in 0..ticks {
        if expected_len + 10 >= max_blocks * ti_kv::KV_BLOCK_SIZE {
            pool.free_seq(seq);
            let (fresh, _) = pool
                .allocate_seq(&[])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "re-allocate_seq", e))?;
            seq = fresh;
            expected_len = 0;
        }

        let k = rng.range_usize(1, 7);
        let drafts: Vec<i32> = (0..k).map(|i| ((tick as i32) * 13 + (i as i32)) & 0x7fff).collect();
        let slots = session
            .begin_verify(&mut pool, &mut seq, &drafts)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "begin_verify", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            slots.len() == k + 1
                && seq.seq_len == expected_len + k + 1
                && session.begin_verify(&mut pool, &mut seq, &[1]).is_err()
                && session.commit_or_rollback(&mut pool, &mut seq, k + 1).is_err(),
            "begin_verify reserves exact draft_len + 1 KV positions and rejects overlapping verify or accepted > draft_len",
            || format!("slots={} seq_len={} expected={}", slots.len(), seq.seq_len, expected_len + k + 1),
        )?;

        let accepted = if rng.chance(faults.reject_draft_pct as u64, 100) {
            0
        } else {
            rng.range_usize(0, k)
        };
        let committed = session
            .commit_or_rollback(&mut pool, &mut seq, accepted)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "commit_or_rollback", e))?;
        expected_len += accepted + 1;
        fold_trace(&mut trace_hash, ((committed as u64) << 8) | (accepted as u64));

        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            committed == expected_len
                && seq.seq_len == expected_len
                && *session.state() == SpecVerifyState::Idle,
            "commit_or_rollback preserves exact seq_len and returns to Idle",
            || format!("committed={committed} seq_len={} expected={expected_len}", seq.seq_len),
        )?;
        pool.check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "PagedKvPool::check_invariants", e))?;
        checks += 3;
    }

    pool.free_seq(seq);
    check_invariant(
        SUITE,
        scenario,
        seed,
        ticks,
        pool.active_dsa_blocks() == 0 && pool.free_swa_rings() == max_rings,
        "zero KV block or SWA ring leaks after Ergo-dspark spec rollback cycles",
        || format!("active_dsa={} free_rings={}", pool.active_dsa_blocks(), pool.free_swa_rings()),
    )?;
    checks += 1;
    Ok((checks, trace_hash))
}

fn run_budget_fuzz_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "ergo_budget_fuzz_dst";
    let mut rng = SimRng::new(seed ^ 0xE260_B0D6_0003);
    let cfg = ErgoConfig::official_1t();
    let mut checks = 0u64;

    for step in 0..8u64 {
        let hot_hit = 0.65 + 0.30 * rng.next_f64();
        let active_frac = 0.08 + 0.22 * rng.next_f64();
        let tok_s = 2.0 + 10.0 * rng.next_f64();
        let dense_mib = rng.range_usize(10_500, 12_800);
        let ctx = 1usize << rng.range_usize(12, 15);
        let inp = ErgoBudgetInput {
            dense_vram_bytes: dense_mib * 1024 * 1024,
            dspark_vram_bytes: 1_850 * 1024 * 1024,
            total_routed_bytes: 260usize * 1024 * 1024 * 1024,
            mean_expert_bytes: 16_800_000,
            max_context: ctx,
            max_slots: 1,
            kv_quant: ErgoKvQuant::Q8_0,
            vram_cap_bytes: ERGO_VRAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_cap_bytes: ERGO_ZONE_A_CAP_MIB * 1024 * 1024,
            sys_ram_cap_bytes: ERGO_SYS_RAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
            scratch_vram_bytes: 512 * 1024 * 1024,
            cuda_overhead_bytes: ERGO_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
            target_decode_tok_s: tok_s,
            hot_hit_rate: hot_hit,
            relu2_active_frac: active_frac,
            optane_max_read_mb_s: DEFAULT_DAX_MAX_READ_MB_PER_S,
        };
        if let Ok(plan) = plan_ergo_3tier_budget(&cfg, &inp) {
            check_invariant(
                SUITE,
                scenario,
                seed,
                step,
                plan.total_vram_bytes <= inp.vram_cap_bytes
                    && plan.zone_b_spill_bytes == 0
                    && plan.total_sys_ram_bytes <= inp.sys_ram_cap_bytes
                    && plan.projected_optane_mb_s <= inp.optane_max_read_mb_s as f64
                    && plan.vcache_vram_bytes % ERGO_CUDA_SLAB_BYTES == 0
                    && plan.vcache_slots + plan.zone_a_expert_slots + plan.optane_cold_experts
                        == cfg.n_moe_layers() * cfg.n_expert,
                "every accepted fuzzed Ergo 3-tier plan upholds all hard caps and expert conservation",
                || format!("plan={plan:?}"),
            )?;
            checks += 1;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        DEFAULT_DAX_THROTTLE_TEMP_C == 72,
        "Ergo Optane thermal throttle constant pinned at 72 C",
        || format!("temp={DEFAULT_DAX_THROTTLE_TEMP_C}"),
    )?;
    checks += 1;
    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    report.checks_passed += run_static_invariants_once()?;

    let ticks = cfg.ticks.max(32);
    let mut first_seed_hash: Option<(u64, u64)> = None;
    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let (c1, h1) = run_vcache_and_dax_throttle_dst(seed, ticks)?;
        let (c2, h2) = run_dspark_spec_kv_dst(seed, ticks)?;
        let c3 = run_budget_fuzz_dst(seed)?;
        let mut h = 0u64;
        fold_trace(&mut h, h1);
        fold_trace(&mut h, h2);
        Ok((seed, c1 + c2 + c3, h))
    })?;
    for (seed, checks, h) in per_seed {
        if first_seed_hash.is_none() {
            first_seed_hash = Some((seed, h));
        }
        report.seeds_run += 1;
        report.ticks_total += ticks * 2;
        report.checks_passed += checks;
    }

    if let Some((seed0, exp_hash)) = first_seed_hash {
        let (_, r1) = run_vcache_and_dax_throttle_dst(seed0, ticks)?;
        let (_, r2) = run_dspark_spec_kv_dst(seed0, ticks)?;
        let mut replay = 0u64;
        fold_trace(&mut replay, r1);
        fold_trace(&mut replay, r2);
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed0,
            0,
            replay == exp_hash,
            "ergo_dst deterministic replay hash matches bit-exact",
            || format!("replay=0x{replay:016x} exp=0x{exp_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
