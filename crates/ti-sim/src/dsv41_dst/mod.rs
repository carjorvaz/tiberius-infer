mod kv_r2;
mod r4_budget_engram;
mod spec_suffix_dspark;
mod vcache_policy;

use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub(super) const SUITE: &str = "dsv41_dst";

pub(super) fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_vcache_hash: Option<(u64, u64)> = None;
    let mut first_suffix_hash: Option<(u64, u64)> = None;
    let mut first_multislot_hash: Option<(u64, u64)> = None;
    let mut first_radix_cold_hash: Option<(u64, u64)> = None;
    let mut first_live_roi_hash: Option<(u64, u64)> = None;
    let mut first_w5_dspark_hash: Option<(u64, u64)> = None;
    let mut first_w5_vcache_hash: Option<(u64, u64)> = None;
    let mut first_w6_hybrid_ms4_hash: Option<(u64, u64)> = None;
    let mut first_w7_c3_hash: Option<(u64, u64)> = None;
    let mut first_optane_dax_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;

        checks += vcache_policy::run_vcache_allocation_and_mode_dst(seed)?;
        checks += vcache_policy::run_dsv41_iq2xs_vcache_and_r4_sizeclass_dst(seed, is_heavy)?;
        let (vc_checks, vc_hash) = vcache_policy::run_wtinylfu_vcache_chaos_dst(seed, cfg.ticks)?;
        checks += vc_checks;
        if first_vcache_hash.is_none() {
            first_vcache_hash = Some((seed, vc_hash));
        }

        checks += kv_r2::run_dsv41_kv_stash_dst(seed, idx == 0)?;
        let (sf_checks, sf_hash) = spec_suffix_dspark::run_suffix_drafter_dst(seed, idx == 0)?;
        checks += sf_checks;
        if first_suffix_hash.is_none() {
            first_suffix_hash = Some((seed, sf_hash));
        }

        checks += spec_suffix_dspark::run_dspark_control_and_manifest_dst(seed, is_heavy)?;
        checks += r4_budget_engram::run_profile_and_ptx_dst(seed, is_heavy)?;
        checks += spec_suffix_dspark::run_dsv41_phase_telemetry_dst(seed)?;
        checks += spec_suffix_dspark::run_prefill_pcie_cost_model_dst(seed)?;
        checks += r4_budget_engram::run_dsv41_cold_verify_and_r4_ram_safety_dst(seed, is_heavy)?;
        checks += r4_budget_engram::run_dsv41_w3_r4_anti_thrash_and_vcache_adapt_dst(seed, is_heavy)?;
        let (lr_checks, lr_hash) = spec_suffix_dspark::run_dsv41_w4_live_verify_roi_and_cooldown_dst(seed, cfg.ticks)?;
        checks += lr_checks;
        if first_live_roi_hash.is_none() {
            first_live_roi_hash = Some((seed, lr_hash));
        }
        let (w5d_checks, w5d_hash) = spec_suffix_dspark::run_dsv41_w5_config_and_dspark_r4_gating_dst(seed, cfg.ticks)?;
        checks += w5d_checks;
        if first_w5_dspark_hash.is_none() {
            first_w5_dspark_hash = Some((seed, w5d_hash));
        }
        let (w5v_checks, w5v_hash) =
            vcache_policy::run_dsv41_w5_vcache_batch_decay_and_sust_c4_dst(seed, cfg.ticks)?;
        checks += w5v_checks;
        if first_w5_vcache_hash.is_none() {
            first_w5_vcache_hash = Some((seed, w5v_hash));
        }
        let (ms_checks, ms_hash) = kv_r2::run_dsv41_multislot_kv_and_dspark_rewind_dst(seed, cfg.ticks)?;
        checks += ms_checks;
        if first_multislot_hash.is_none() {
            first_multislot_hash = Some((seed, ms_hash));
        }
        let (rc_checks, rc_hash) =
            spec_suffix_dspark::run_dsv41_spec_mode_off_and_radix_cold_verify_dst(seed, cfg.ticks, idx == 0)?;
        checks += rc_checks;
        if first_radix_cold_hash.is_none() {
            first_radix_cold_hash = Some((seed, rc_hash));
        }
        let (w6_checks, w6_hash) =
            kv_r2::run_dsv41_w6_multislot_hybrid_and_spec_sync_dst(seed, cfg.ticks, idx == 0)?;
        checks += w6_checks;
        if first_w6_hybrid_ms4_hash.is_none() {
            first_w6_hybrid_ms4_hash = Some((seed, w6_hash));
        }
        let (w7_checks, w7_hash) = spec_suffix_dspark::run_dsv41_w7_c3_guarded_costs_cooldown_and_profile_dst(
            seed,
            cfg.ticks,
            idx == 0,
            is_heavy,
        )?;
        checks += w7_checks;
        if first_w7_c3_hash.is_none() {
            first_w7_c3_hash = Some((seed, w7_hash));
        }
        let (dax_checks, dax_hash) =
            r4_budget_engram::run_dsv41_optane_dax_r4_tiering_dst(seed, cfg.ticks, is_heavy)?;
        checks += dax_checks;
        if first_optane_dax_hash.is_none() {
            first_optane_dax_hash = Some((seed, dax_hash));
        }

        if is_heavy {
            checks += r4_budget_engram::run_moe_r4_residency_and_async_dst(seed)?;
            checks += r4_budget_engram::run_r4_expert_cache_concurrent_dst(seed)?;
            checks += r4_budget_engram::run_dsv41_w5_r4_recycle_and_evict_dst(seed)?;
        }

        report.seeds_run += 1;
        report.ticks_total += cfg.ticks
            + 100
            + cfg.ticks.min(96) * 2
            + cfg.ticks.clamp(48, 96)
            + cfg.ticks.clamp(64, 128) * 2
            + cfg.ticks.clamp(96, 180)
            + cfg.ticks.clamp(80, 160) * 2
            + cfg.ticks.clamp(64, 160);
        report.checks_passed += checks;
    }

    if let Some((seed, exp_hash)) = first_vcache_hash {
        let (_, replay_hash) = vcache_policy::run_wtinylfu_vcache_chaos_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "vcache_deterministic_replay",
            seed,
            cfg.ticks,
            replay_hash == exp_hash,
            "identical seed produces bit-identical W-TinyLFU vcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_suffix_hash {
        let (_, replay_hash) = spec_suffix_dspark::run_suffix_drafter_dst(seed, true)?;
        check_invariant(
            SUITE,
            "suffix_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical SuffixDrafter trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_multislot_hash {
        let (_, replay_hash) = kv_r2::run_dsv41_multislot_kv_and_dspark_rewind_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "multislot_kv_dspark_deterministic_replay",
            seed,
            cfg.ticks.min(96),
            replay_hash == exp_hash,
            "identical seed produces bit-identical multi-slot KV + DSpark rewind trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_radix_cold_hash {
        let (_, replay_hash) =
            spec_suffix_dspark::run_dsv41_spec_mode_off_and_radix_cold_verify_dst(seed, cfg.ticks, false)?;
        check_invariant(
            SUITE,
            "radix_cold_verify_deterministic_replay",
            seed,
            cfg.ticks.min(96),
            replay_hash == exp_hash,
            "identical seed produces bit-identical radix + cold-verify + Off gating trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_live_roi_hash {
        let (_, replay_hash) = spec_suffix_dspark::run_dsv41_w4_live_verify_roi_and_cooldown_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "w4_live_verify_roi_cooldown_deterministic_replay",
            seed,
            cfg.ticks.clamp(48, 96),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-4 LiveVerifyCostTracker + cooldown trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w5_dspark_hash {
        let (_, replay_hash) = spec_suffix_dspark::run_dsv41_w5_config_and_dspark_r4_gating_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "w5_dspark_r4_gating_deterministic_replay",
            seed,
            cfg.ticks.clamp(64, 128),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-5 DSpark r4_ready gating trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w5_vcache_hash {
        let (_, replay_hash) =
            vcache_policy::run_dsv41_w5_vcache_batch_decay_and_sust_c4_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "w5_vcache_batch_decay_deterministic_replay",
            seed,
            cfg.ticks.clamp(96, 180),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-5 batch-scaled sust->c4 vcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w6_hybrid_ms4_hash {
        let (_, replay_hash) =
            kv_r2::run_dsv41_w6_multislot_hybrid_and_spec_sync_dst(seed, cfg.ticks, true)?;
        check_invariant(
            SUITE,
            "w6_multislot_hybrid_spec_sync_deterministic_replay",
            seed,
            cfg.ticks.clamp(80, 160),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-6 unified multi-slot hybrid & spec-sync trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w7_c3_hash {
        let (_, replay_hash) =
            spec_suffix_dspark::run_dsv41_w7_c3_guarded_costs_cooldown_and_profile_dst(seed, cfg.ticks, false, false)?;
        check_invariant(
            SUITE,
            "w7_c3_guarded_costs_cooldown_profile_deterministic_replay",
            seed,
            cfg.ticks.clamp(80, 160),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-7 C3 guarded costs, cooldown, and profile trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_optane_dax_hash {
        let (_, replay_hash) = r4_budget_engram::run_dsv41_optane_dax_r4_tiering_dst(seed, cfg.ticks, false)?;
        check_invariant(
            SUITE,
            "optane_dax_r4_tiering_deterministic_replay",
            seed,
            cfg.ticks.clamp(64, 160),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Optane DAX + Zone-A R4 cold-tail tiering trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
