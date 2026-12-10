mod batch_preempt;
mod spec_verify;
mod think_radix;

use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub(super) const SUITE: &str = "sched_dst";

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_seed_hash: Option<(u64, u64)> = None;
    let mut first_bspec_hash: Option<(u64, u64)> = None;
    let mut first_w10_bspec_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += think_radix::run_exact_priority_and_radix_scenario(seed)?;
        checks += spec_verify::run_sampler_and_specinfer_diff(seed)?;
        checks += batch_preempt::run_chunked_prefill_swa_invariant(seed)?;
        checks += spec_verify::run_speculative_rollback_dst(seed)?;
        checks += batch_preempt::run_oom_abort_scenario(seed)?;
        checks += batch_preempt::run_transactional_rollback_and_bounded_actor_dst(seed)?;
        checks += spec_verify::run_wave8a_compact_logits_and_controllers_diff(seed)?;
        checks += spec_verify::run_wave9a_spec_controllers_dst(seed)?;
        checks += spec_verify::run_wave10a_sched_controllers_and_compact_z_dst(seed, is_heavy, idx == 0)?;
        checks += spec_verify::run_wave8a_suffix_drafter_and_lossless_mc_dst(seed, is_heavy, idx == 0)?;
        checks += think_radix::run_wave11_long_suffix_and_dsa_only_commit_dst(seed, is_heavy, idx == 0)?;
        checks += think_radix::run_hermes_polish_swa_gap_and_think_guard_dst(seed, is_heavy)?;
        checks += think_radix::run_wave12_passage_loop_and_think_eos_retry_dst(seed, is_heavy)?;
        checks += spec_verify::run_wave14_bayesian_draft_moe_cost_and_bandit_dst(seed)?;
        let (bspec_checks, bspec_hash) = spec_verify::run_wave8a_batched_spec_c2_to_c4_dst(seed, cfg.ticks)?;
        checks += bspec_checks;
        if first_bspec_hash.is_none() {
            first_bspec_hash = Some((seed, bspec_hash));
        }
        let (w10_b_checks, w10_b_hash) = spec_verify::run_wave10a_batched_spec_multi_k_dst(seed, cfg.ticks)?;
        checks += w10_b_checks;
        if first_w10_bspec_hash.is_none() {
            first_w10_bspec_hash = Some((seed, w10_b_hash));
        }
        let (batch_checks, trace_hash) = batch_preempt::run_chaotic_continuous_batching_dst(seed, cfg.ticks)?;
        checks += batch_checks;

        if first_seed_hash.is_none() {
            first_seed_hash = Some((seed, trace_hash));
        }

        report.seeds_run += 1;
        report.ticks_total += cfg.ticks + 40;
        report.checks_passed += checks;
    }

    for &seed in cfg.heavy_seeds() {
        report.checks_passed += spec_verify::run_specinfer_monte_carlo(seed)?;
    }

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
