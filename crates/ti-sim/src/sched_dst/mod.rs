mod batch_preempt;
mod spec_verify;
mod think_radix;

use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport,
};

pub(super) const SUITE: &str = "sched_dst";

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_seed_hash: Option<(u64, u64)> = None;
    let mut first_bspec_hash: Option<(u64, u64)> = None;
    let mut first_w10_bspec_hash: Option<(u64, u64)> = None;
    let heavy_len = cfg.heavy_seeds().len();
    let ticks = cfg.ticks;

    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |idx, seed| {
        let is_heavy = idx < heavy_len;
        let mut checks = 0u64;
        checks += think_radix::run_exact_priority_and_radix_scenario(seed)?;
        checks += spec_verify::run_sampler_and_specinfer_diff(seed)?;
        checks += batch_preempt::run_chunked_prefill_swa_invariant(seed)?;
        checks += spec_verify::run_speculative_rollback_dst(seed)?;
        checks += batch_preempt::run_oom_abort_scenario(seed)?;
        checks += batch_preempt::run_transactional_rollback_and_bounded_actor_dst(seed)?;
        checks += spec_verify::run_wave8a_compact_logits_and_controllers_diff(seed)?;
        checks += spec_verify::run_wave9a_spec_controllers_dst(seed)?;
        checks +=
            spec_verify::run_wave10a_sched_controllers_and_compact_z_dst(seed, is_heavy, idx == 0)?;
        checks +=
            spec_verify::run_wave8a_suffix_drafter_and_lossless_mc_dst(seed, is_heavy, idx == 0)?;
        checks +=
            think_radix::run_wave11_long_suffix_and_dsa_only_commit_dst(seed, is_heavy, idx == 0)?;
        checks += think_radix::run_hermes_polish_swa_gap_and_think_guard_dst(seed, is_heavy)?;
        checks += think_radix::run_wave12_passage_loop_and_think_eos_retry_dst(seed, is_heavy)?;
        checks += spec_verify::run_wave14_bayesian_draft_moe_cost_and_bandit_dst(seed)?;
        checks += spec_verify::run_wave_a12_contrastive_decoding_dst(seed)?;
        let (bspec_checks, bspec_hash) =
            spec_verify::run_wave8a_batched_spec_c2_to_c4_dst(seed, ticks)?;
        checks += bspec_checks;
        let (w10_b_checks, w10_b_hash) =
            spec_verify::run_wave10a_batched_spec_multi_k_dst(seed, ticks)?;
        checks += w10_b_checks;
        let (batch_checks, trace_hash) =
            batch_preempt::run_chaotic_continuous_batching_dst(seed, ticks)?;
        checks += batch_checks;
        Ok((seed, checks, trace_hash, bspec_hash, w10_b_hash))
    })?;

    for (seed, checks, trace_hash, bspec_hash, w10_b_hash) in per_seed {
        if first_seed_hash.is_none() {
            first_seed_hash = Some((seed, trace_hash));
            first_bspec_hash = Some((seed, bspec_hash));
            first_w10_bspec_hash = Some((seed, w10_b_hash));
        }
        report.seeds_run += 1;
        report.ticks_total += ticks + 40;
        report.checks_passed += checks;
    }

    let mc_checks = run_seeds_parallel(cfg.heavy_seeds(), sim_threads(), |_, seed| {
        spec_verify::run_specinfer_monte_carlo(seed)
    })?;
    report.checks_passed += mc_checks.into_iter().sum::<u64>();

    if let Some((seed, expected_hash)) = first_seed_hash {
        let (_, replay_hash) = batch_preempt::run_chaotic_continuous_batching_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed,
            cfg.ticks,
            replay_hash == expected_hash,
            "identical seed produces bit-identical scheduler DST trace",
            || format!("first=0x{expected_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, expected_hash)) = first_bspec_hash {
        let (_, replay_hash) = spec_verify::run_wave8a_batched_spec_c2_to_c4_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "batched_spec_deterministic_replay",
            seed,
            cfg.ticks.clamp(24, 64),
            replay_hash == expected_hash,
            "identical seed produces bit-identical batched spec c=2..4 DST trace",
            || format!("first=0x{expected_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, expected_hash)) = first_w10_bspec_hash {
        let (_, replay_hash) = spec_verify::run_wave10a_batched_spec_multi_k_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "wave10a_batched_spec_multi_k_deterministic_replay",
            seed,
            cfg.ticks.clamp(24, 64),
            replay_hash == expected_hash,
            "identical seed produces bit-identical Wave-10 multi-k batched spec DST trace",
            || format!("first=0x{expected_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
