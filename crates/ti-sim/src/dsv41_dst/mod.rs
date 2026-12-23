mod kv_r2;
mod r4_budget_engram;
mod spec_suffix_dspark;
mod vcache_policy;

use ti_dsv41::cpu_iq::Dsv41CpuPool;

use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, with_pinned_pool, SimConfig, SimFailure,
    SimReport,
};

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
    let mut first_wave_d3_prewarm_hash: Option<(u64, u64)> = None;
    let mut first_wave_d4_greedy_hash: Option<(u64, u64)> = None;
    let mut first_wave_d5_h1_hash: Option<(u64, u64)> = None;
    let mut first_wave_d6_inclusive_hash: Option<(u64, u64)> = None;
    let mut first_wave_d7_hybrid_hash: Option<(u64, u64)> = None;
    let mut first_wave_d9_sched_hash: Option<(u64, u64)> = None;
    let mut first_wave_a3_prefix_hash: Option<(u64, u64)> = None;
    let mut first_wave_a3_compact_hash: Option<(u64, u64)> = None;
    let mut first_wave_a7_shortlist_hash: Option<(u64, u64)> = None;
    let mut first_wave_a7_arena_hash: Option<(u64, u64)> = None;
    let mut first_wave_a8_squeeze_hash: Option<(u64, u64)> = None;

    let heavy_len = cfg.heavy_seeds().len();
    let ticks = cfg.ticks;
    let per_seed_ticks = ticks
        + 100
        + ticks.min(96) * 2
        + ticks.clamp(48, 96)
        + ticks.clamp(64, 128) * 2
        + ticks.clamp(96, 180)
        + ticks.clamp(80, 160) * 2
        + ticks.clamp(64, 160);

    let phase1 = run_seeds_parallel(&cfg.seeds, sim_threads(), |idx, seed| {
        let is_heavy = idx < heavy_len;
        let mut checks = 0u64;
        checks += vcache_policy::run_vcache_allocation_and_mode_dst(seed)?;
        let (vc_checks, vc_hash) = vcache_policy::run_wtinylfu_vcache_chaos_dst(seed, ticks)?;
        checks += vc_checks;
        checks += kv_r2::run_dsv41_kv_stash_dst(seed, idx == 0)?;
        let (sf_checks, sf_hash) = spec_suffix_dspark::run_suffix_drafter_dst(seed, idx == 0)?;
        checks += sf_checks;
        checks += spec_suffix_dspark::run_dspark_control_and_manifest_dst(seed, is_heavy)?;
        checks += r4_budget_engram::run_profile_and_ptx_dst(seed, is_heavy)?;
        checks += spec_suffix_dspark::run_dsv41_phase_telemetry_dst(seed)?;
        checks += spec_suffix_dspark::run_prefill_pcie_cost_model_dst(seed)?;
        let (cv_checks, cv_rng) = r4_budget_engram::run_dsv41_cold_verify_pure(seed, is_heavy)?;
        checks += cv_checks;
        let (lr_checks, lr_hash) =
            spec_suffix_dspark::run_dsv41_w4_live_verify_roi_and_cooldown_dst(seed, ticks)?;
        checks += lr_checks;
        let (w5d_checks, w5d_hash) =
            spec_suffix_dspark::run_dsv41_w5_config_and_dspark_r4_gating_dst(seed, ticks)?;
        checks += w5d_checks;
        let (w5v_checks, w5v_hash) =
            vcache_policy::run_dsv41_w5_vcache_batch_decay_and_sust_c4_dst(seed, ticks)?;
        checks += w5v_checks;
        let (ms_checks, ms_hash) =
            kv_r2::run_dsv41_multislot_kv_and_dspark_rewind_dst(seed, ticks)?;
        checks += ms_checks;
        let (rc_checks, rc_hash) =
            spec_suffix_dspark::run_dsv41_spec_mode_off_and_radix_cold_verify_dst(
                seed,
                ticks,
                idx == 0,
            )?;
        checks += rc_checks;
        let (w6_checks, w6_hash) =
            kv_r2::run_dsv41_w6_multislot_hybrid_and_spec_sync_dst(seed, ticks, idx == 0)?;
        checks += w6_checks;
        let (w7_checks, w7_hash) =
            spec_suffix_dspark::run_dsv41_w7_c3_guarded_costs_cooldown_and_profile_dst(
                seed,
                ticks,
                idx == 0,
                is_heavy,
            )?;
        checks += w7_checks;
        let (dax_checks, dax_hash) =
            r4_budget_engram::run_dsv41_optane_dax_r4_tiering_dst(seed, ticks, false)?;
        checks += dax_checks;
        let (d3_checks, d3_hash) =
            r4_budget_engram::run_dsv41_wave_d3_cost_weighted_r4_prewarm_dst(seed)?;
        checks += d3_checks;
        let (d4_checks, d4_hash) =
            spec_suffix_dspark::run_dsv41_wave_d4_greedy_hybrid_invariance_dst(seed)?;
        checks += d4_checks;
        let (d5_checks, d5_hash) =
            r4_budget_engram::run_dsv41_wave_d5_h1_path_a_residency_and_priors_dst(seed)?;
        checks += d5_checks;
        let (d6_checks, d6_hash) =
            r4_budget_engram::run_dsv41_wave_d6_inclusive_r4_slab_and_pin_cap_dst(seed)?;
        checks += d6_checks;
        let (d7_checks, d7_hash) =
            r4_budget_engram::run_dsv41_wave_d7_hybrid_pinned_vcache_and_h1_unlock_dst(seed)?;
        checks += d7_checks;
        let (d9_checks, d9_hash) =
            r4_budget_engram::run_dsv41_wave_d9_stage1_schedule_and_nolut_config_dst(seed)?;
        checks += d9_checks;
        let (a3p_checks, a3p_hash) =
            kv_r2::run_dsv41_wave_a3_prefix_cache_and_adapter_isolation_dst(seed, ticks)?;
        checks += a3p_checks;
        let (a3c_checks, a3c_hash) =
            spec_suffix_dspark::run_dsv41_wave_a3_compact_with_z_and_ranked_shortlist_dst(
                seed,
                is_heavy,
            )?;
        checks += a3c_checks;
        let (a7s_checks, a7s_hash) =
            spec_suffix_dspark::run_dsv41_wave_a7_corpus_shortlist_dst(seed)?;
        checks += a7s_checks;
        let (a7a_checks, a7a_hash) =
            r4_budget_engram::run_dsv41_wave_a7_arena_excl_thermal_cache_prior_dst(seed, ticks)?;
        checks += a7a_checks;
        let (a8_checks, a8_hash) = r4_budget_engram::run_dsv41_wave_a8_speed_squeeze_dst(seed)?;
        checks += a8_checks;
        Ok((
            seed,
            checks,
            cv_rng,
            [
                vc_hash,
                sf_hash,
                lr_hash,
                w5d_hash,
                w5v_hash,
                ms_hash,
                rc_hash,
                w6_hash,
                w7_hash,
                dax_hash,
                d3_hash,
                d4_hash,
                d5_hash,
                d6_hash,
                d7_hash,
                d9_hash,
                a3p_hash,
                a3c_hash,
                a7s_hash,
                a7a_hash,
                a8_hash,
            ],
        ))
    })?;

    let mut cv_io_jobs = Vec::new();
    for (seed, checks, cv_rng, hashes) in phase1 {
        if first_vcache_hash.is_none() {
            first_vcache_hash = Some((seed, hashes[0]));
            first_suffix_hash = Some((seed, hashes[1]));
            first_live_roi_hash = Some((seed, hashes[2]));
            first_w5_dspark_hash = Some((seed, hashes[3]));
            first_w5_vcache_hash = Some((seed, hashes[4]));
            first_multislot_hash = Some((seed, hashes[5]));
            first_radix_cold_hash = Some((seed, hashes[6]));
            first_w6_hybrid_ms4_hash = Some((seed, hashes[7]));
            first_w7_c3_hash = Some((seed, hashes[8]));
            first_optane_dax_hash = Some((seed, hashes[9]));
            first_wave_d3_prewarm_hash = Some((seed, hashes[10]));
            first_wave_d4_greedy_hash = Some((seed, hashes[11]));
            first_wave_d5_h1_hash = Some((seed, hashes[12]));
            first_wave_d6_inclusive_hash = Some((seed, hashes[13]));
            first_wave_d7_hybrid_hash = Some((seed, hashes[14]));
            first_wave_d9_sched_hash = Some((seed, hashes[15]));
            first_wave_a3_prefix_hash = Some((seed, hashes[16]));
            first_wave_a3_compact_hash = Some((seed, hashes[17]));
            first_wave_a7_shortlist_hash = Some((seed, hashes[18]));
            first_wave_a7_arena_hash = Some((seed, hashes[19]));
            first_wave_a8_squeeze_hash = Some((seed, hashes[20]));
        }
        if let Some(r) = cv_rng {
            cv_io_jobs.push((seed, r));
        }
        report.seeds_run += 1;
        report.ticks_total += per_seed_ticks;
        report.checks_passed += checks;
    }

    let heavy = cfg.heavy_seeds();
    if !heavy.is_empty() {
        let conc_checks = run_seeds_parallel(heavy, (sim_threads() / 4).max(1), |_, seed| {
            r4_budget_engram::run_r4_expert_cache_concurrent_dst(seed)
        })?;
        report.checks_passed += conc_checks.into_iter().sum::<u64>();
    }

    let mut w3_pool_jobs = Vec::new();
    let mut w5_pool_jobs = Vec::new();
    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < heavy_len;
        report.checks_passed +=
            vcache_policy::run_dsv41_iq2xs_vcache_and_r4_sizeclass_dst(seed, is_heavy)?;
        let (c_w3, w3_rng) = r4_budget_engram::run_dsv41_w3_part1_idle_queue(seed, is_heavy)?;
        report.checks_passed += c_w3;
        if let Some(r) = w3_rng {
            w3_pool_jobs.push((seed, r));
        }
        if is_heavy {
            let (c_w5, w5_rng) = r4_budget_engram::run_dsv41_w5_part1_idle_queue(seed)?;
            report.checks_passed += c_w5;
            w5_pool_jobs.push((seed, w5_rng));
        }
    }

    if !heavy.is_empty() {
        report.checks_passed += with_pinned_pool(4, || -> Result<u64, SimFailure> {
            let pool4 = Dsv41CpuPool::new(4);
            let mut c = 0u64;
            for &seed in heavy {
                c += r4_budget_engram::run_moe_r4_residency_and_async_dst(seed, &pool4)?;
                c += r4_budget_engram::run_dsv41_wave_d9_hot_tier_nolut_and_schedule_parity_with_pool(
                    seed, &pool4,
                )?;
            }
            for (seed, rng) in w3_pool_jobs {
                c += r4_budget_engram::run_dsv41_w3_part2_with_pool(seed, rng, &pool4)?;
            }
            for (seed, rng) in w5_pool_jobs {
                c += r4_budget_engram::run_dsv41_w5_part2_with_pool(seed, rng, &pool4)?;
            }
            Ok(c)
        })?;

        report.checks_passed += with_pinned_pool(2, || -> Result<u64, SimFailure> {
            let pool2 = Dsv41CpuPool::new(2);
            let mut c = 0u64;
            for (seed, rng) in cv_io_jobs {
                c += r4_budget_engram::run_dsv41_cold_verify_io_with_pool(seed, rng, &pool2)?;
            }
            for &seed in heavy {
                c += r4_budget_engram::run_dsv41_optane_dax_heavy_with_pool(seed, &pool2)?;
            }
            Ok(c)
        })?;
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
    if let Some((seed, exp_hash)) = first_wave_d3_prewarm_hash {
        let (_, replay_hash) =
            r4_budget_engram::run_dsv41_wave_d3_cost_weighted_r4_prewarm_dst(seed)?;
        check_invariant(
            SUITE,
            "wave_d3_cost_weighted_r4_prewarm_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave D3 cost-weighted R4 prewarm ranking trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_d4_greedy_hash {
        let (_, replay_hash) =
            spec_suffix_dspark::run_dsv41_wave_d4_greedy_hybrid_invariance_dst(seed)?;
        check_invariant(
            SUITE,
            "wave_d4_greedy_hybrid_invariance_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave D4 greedy hybrid invariance trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_d5_h1_hash {
        let (_, replay_hash) =
            r4_budget_engram::run_dsv41_wave_d5_h1_path_a_residency_and_priors_dst(seed)?;
        check_invariant(
            SUITE,
            "wave_d5_h1_path_a_residency_and_priors_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave D5 H1 Path A residency and priors trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_d6_inclusive_hash {
        let (_, replay_hash) =
            r4_budget_engram::run_dsv41_wave_d6_inclusive_r4_slab_and_pin_cap_dst(seed)?;
        check_invariant(
            SUITE,
            "wave_d6_inclusive_r4_slab_and_pin_cap_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave D6 inclusive R4, 1 GiB slab, and pin-cap trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_d7_hybrid_hash {
        let (_, replay_hash) =
            r4_budget_engram::run_dsv41_wave_d7_hybrid_pinned_vcache_and_h1_unlock_dst(seed)?;
        check_invariant(
            SUITE,
            "wave_d7_hybrid_pinned_vcache_and_h1_unlock_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave D7 hybrid pinned vcache and H1 unlock trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_d9_sched_hash {
        let (_, replay_hash) =
            r4_budget_engram::run_dsv41_wave_d9_stage1_schedule_and_nolut_config_dst(seed)?;
        check_invariant(
            SUITE,
            "wave_d9_stage1_schedule_and_nolut_config_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave D9 stage1 schedule and NOLUT config trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_a3_prefix_hash {
        let (_, replay_hash) =
            kv_r2::run_dsv41_wave_a3_prefix_cache_and_adapter_isolation_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "wave_a3_prefix_cache_adapter_isolation_deterministic_replay",
            seed,
            cfg.ticks.clamp(48, 96),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave A3 multi-slot prefix cache and adapter isolation trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_a3_compact_hash {
        let (_, replay_hash) =
            spec_suffix_dspark::run_dsv41_wave_a3_compact_with_z_and_ranked_shortlist_dst(
                seed,
                !cfg.heavy_seeds().is_empty(),
            )?;
        check_invariant(
            SUITE,
            "wave_a3_compact_with_z_ranked_shortlist_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave A3 CompactWithZ and ranked shortlist trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_a7_shortlist_hash {
        let (_, replay_hash) =
            spec_suffix_dspark::run_dsv41_wave_a7_corpus_shortlist_dst(seed)?;
        check_invariant(
            SUITE,
            "wave_a7_corpus_shortlist_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave A7 corpus shortlist trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_a7_arena_hash {
        let (_, replay_hash) =
            r4_budget_engram::run_dsv41_wave_a7_arena_excl_thermal_cache_prior_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "wave_a7_arena_excl_thermal_cache_prior_deterministic_replay",
            seed,
            cfg.ticks,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave A7 ARENA_EXCL, thermal, and CachePrior trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_wave_a8_squeeze_hash {
        let (_, replay_hash) = r4_budget_engram::run_dsv41_wave_a8_speed_squeeze_dst(seed)?;
        check_invariant(
            SUITE,
            "wave_a8_speed_squeeze_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave A8 speed squeeze trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
