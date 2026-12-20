use std::collections::{BTreeSet, VecDeque};

use ti_dsv41::dspark::{
    CascadeDecision, DsparkConfidenceScheduler, HybridDraftCascade, LiveVerifyCostTracker,
    PrunedDraftVocab, TargetEntropyGate, DSPARK_BLOCK_SIZE,
};
use ti_dsv41::kv::{
    compute_dsv41_safe_prefix_reuse, estimate_dsv41_kv_snapshot_bytes, Dsv41PrefixCacheIndex,
    Dsv41PrefixCommitDecision, DSV41_MAX_SPEC_M,
};
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDrafter, VerifyCostModel, SUFFIX_MAX_K};
use ti_dsv41::vcache::{
    align_page_range, plan_prefill_hot_promotions, recommended_prefill_promote_budget,
    PinnedHostDmaRegistry, PrefillPromoteCandidate,
};

use crate::bmc_dst::BmcStats;
use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub const SUITE: &str = "bmc_dsv41";

fn run_bmc_verify_cost_and_live_tracker() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_dsv41_verify_cost_and_live_tracker";

    #[derive(Clone, Copy)]
    enum CostAct {
        Obs(usize, f32),
    }
    const COST_ACTS: &[CostAct] = &[
        CostAct::Obs(0, 30.0),
        CostAct::Obs(DSV41_MAX_SPEC_M + 1, 30.0),
        CostAct::Obs(1, -5.0),
        CostAct::Obs(1, f32::NAN),
        CostAct::Obs(1, f32::INFINITY),
        CostAct::Obs(1, 20.0),
        CostAct::Obs(1, 60.0),
        CostAct::Obs(2, 40.0),
        CostAct::Obs(4, 150.0),
        CostAct::Obs(8, 220.0),
    ];

    let key_model = |m: &VerifyCostModel| -> [u16; 4] {
        [
            (m.costs_ms[1] * 2.0) as u16,
            (m.costs_ms[2] * 2.0) as u16,
            (m.costs_ms[4] * 2.0) as u16,
            (m.costs_ms[8] * 2.0) as u16,
        ]
    };

    let mut visited: BTreeSet<[u16; 4]> = BTreeSet::new();
    let mut queue: VecDeque<(VerifyCostModel, usize)> = VecDeque::new();
    for init in [
        VerifyCostModel::tiberius_regime_a(),
        VerifyCostModel::tiberius_regime_b(),
    ] {
        if visited.insert(key_model(&init)) {
            queue.push_back((init, 0));
        }
    }

    let mut transitions = 0u64;
    let mut checks = 0u64;

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= 4 {
            continue;
        }
        for &CostAct::Obs(m, ms) in COST_ACTS {
            let mut next = cur.clone();
            next.observe_ms(m, ms);
            transitions += 1;

            let invalid = m == 0 || m > DSV41_MAX_SPEC_M || !ms.is_finite() || ms <= 0.0;
            let unchanged = next
                .costs_ms
                .iter()
                .zip(cur.costs_ms.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let finite_pos = (1..=DSV41_MAX_SPEC_M)
                .all(|k| next.costs_ms[k].is_finite() && next.cost_ms(k) >= 1e-3);
            let monotone = (2..=DSV41_MAX_SPEC_M).all(|k| next.costs_ms[k] >= next.costs_ms[k - 1]);

            let (k_hi, sp_hi) = next.optimal_k(&[0.95, 0.90, 0.85, 0.80, 0.75], 1.0, 1.02);
            let (k_lo, sp_lo) = next.optimal_k(&[0.05, 0.05, 0.05], 1.0, 1.02);
            let (k_empty, sp_empty) = next.optimal_k(&[], 1.0, 1.02);
            let opt_ok = k_hi <= 5
                && (k_hi == 0 || sp_hi >= 1.02)
                && (k_lo == 0 && sp_lo == 1.0)
                && (k_empty == 0 && sp_empty == 1.0)
                && VerifyCostModel::expected_tokens(&[1.5, -0.5, 0.5], 3) >= 1.0
                && VerifyCostModel::expected_tokens(&[1.5, -0.5, 0.5], 3) <= 4.0;

            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                (!invalid || unchanged) && finite_pos && monotone && opt_ok,
                "VerifyCostModel keeps finite monotonic costs, ignores invalid inputs, and produces bounded optimal_k",
                || format!("m={m} ms={ms} costs={:?} k_hi={k_hi} sp_hi={sp_hi}", next.costs_ms),
            )?;
            checks += 1;

            if visited.len() < 150 && visited.insert(key_model(&next)) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    let prior_model = VerifyCostModel::tiberius_regime_b();
    let prior_ratios = LiveVerifyCostTracker::prior_ratios_from_model(&prior_model);

    #[derive(Clone, Copy)]
    enum LiveAct {
        ObsM1Guarded(f32),
        ObsVerifyGuarded(usize, f32),
        ObsRaw(usize, f32),
        Rescale(f32),
    }
    const LIVE_ACTS: &[LiveAct] = &[
        LiveAct::ObsM1Guarded(0.05),
        LiveAct::ObsM1Guarded(f32::NAN),
        LiveAct::ObsM1Guarded(25.0),
        LiveAct::ObsM1Guarded(90.0),
        LiveAct::ObsVerifyGuarded(1, 50.0),
        LiveAct::ObsVerifyGuarded(2, 55.0),
        LiveAct::ObsVerifyGuarded(4, 110.0),
        LiveAct::ObsVerifyGuarded(4, f32::INFINITY),
        LiveAct::ObsRaw(3, 80.0),
        LiveAct::Rescale(33.0),
        LiveAct::Rescale(0.0),
    ];

    let key_live = |t: &LiveVerifyCostTracker| -> (u16, u16, u8, u8) {
        (
            (t.ema_ms[1] * 2.0) as u16,
            (t.ema_ms[4] * 2.0) as u16,
            t.samples[1].min(5) as u8,
            t.samples[4].min(5) as u8,
        )
    };

    let mut visited_l: BTreeSet<(u16, u16, u8, u8)> = BTreeSet::new();
    let mut queue_l: VecDeque<(LiveVerifyCostTracker, usize)> = VecDeque::new();
    for init in [
        LiveVerifyCostTracker::new(33.5),
        LiveVerifyCostTracker::new_with_regime_priors(&prior_model),
    ] {
        if visited_l.insert(key_live(&init)) {
            queue_l.push_back((init, 0));
        }
    }

    while let Some((cur, depth)) = queue_l.pop_front() {
        if depth >= 4 {
            continue;
        }
        for &act in LIVE_ACTS {
            let mut next = cur.clone();
            let mut m1_guarded_n_pos = false;
            let mut verify_guarded_fresh: Option<usize> = None;
            let mut invalid_live = false;
            match act {
                LiveAct::ObsM1Guarded(ms) => {
                    if !ms.is_finite() || ms <= 0.1 {
                        invalid_live = true;
                    } else if cur.samples[1] > 0 {
                        m1_guarded_n_pos = true;
                    }
                    next.observe_m1_guarded(ms, &prior_ratios);
                }
                LiveAct::ObsVerifyGuarded(m, ms) => {
                    if m < 2 || m > DSV41_MAX_SPEC_M || !ms.is_finite() || ms <= 0.1 {
                        invalid_live = true;
                    } else if cur.samples[m] == 0 {
                        verify_guarded_fresh = Some(m);
                    }
                    next.observe_verify_guarded(m, ms, &prior_ratios);
                }
                LiveAct::ObsRaw(m, ms) => {
                    if m == 0 || m > DSV41_MAX_SPEC_M || !ms.is_finite() || ms <= 0.1 {
                        invalid_live = true;
                    }
                    next.observe_ms(m, ms);
                }
                LiveAct::Rescale(prev) => {
                    if !prev.is_finite() || prev <= 0.1 {
                        invalid_live = true;
                    }
                    next.rescale_ratios_after_t1_update(prev);
                }
            }
            transitions += 1;

            let unchanged = next
                .ema_ms
                .iter()
                .zip(cur.ema_ms.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && next.samples == cur.samples;
            let finite_ok = (1..=DSV41_MAX_SPEC_M)
                .all(|k| next.ema_ms[k].is_finite() && next.cost_ms(k) >= 1.0);
            let guarded_m1_ok = !m1_guarded_n_pos
                || (2..=DSV41_MAX_SPEC_M)
                    .all(|k| next.ema_ms[k] >= next.ema_ms[1] * 1.02 - 1e-3);
            let guarded_v_ok = verify_guarded_fresh
                .is_none_or(|m| next.ema_ms[m] >= next.cost_ms(1) * 1.02 - 1e-3);
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                (!invalid_live || unchanged) && finite_ok && guarded_m1_ok && guarded_v_ok,
                "LiveVerifyCostTracker ignores invalid timings, maintains finite >= 1.0ms costs, and enforces guarded t_k >= 1.02 * t_1",
                || format!("ema={:?} samples={:?}", next.ema_ms, next.samples),
            )?;
            checks += 1;

            if visited_l.len() < 150 && visited_l.insert(key_live(&next)) {
                queue_l.push_back((next, depth + 1));
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        visited.len() >= 30 && visited_l.len() >= 30,
        "BMC VerifyCostModel and LiveVerifyCostTracker reached broad state coverage",
        || format!("model_states={} live_states={}", visited.len(), visited_l.len()),
    )?;

    Ok(BmcStats {
        states_explored: (visited.len() + visited_l.len()) as u64,
        transitions_checked: transitions,
        checks_passed: checks + 1,
    })
}

fn run_bmc_entropy_gate_and_dspark_sched() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_dsv41_entropy_gate_and_sched";

    #[derive(Clone, Copy)]
    enum GateAct {
        ObsLow,
        ObsMid,
        ObsHigh,
        ObsUniformLogits,
        ObsPeakedLogits,
        TriggerLowRoi,
        RecordWin,
        AllowDspark,
        Reset,
    }
    const GATE_ACTS: &[GateAct] = &[
        GateAct::ObsLow,
        GateAct::ObsMid,
        GateAct::ObsHigh,
        GateAct::ObsUniformLogits,
        GateAct::ObsPeakedLogits,
        GateAct::TriggerLowRoi,
        GateAct::RecordWin,
        GateAct::AllowDspark,
        GateAct::Reset,
    ];

    let init_gate = TargetEntropyGate {
        high_entropy_nats: 1.20,
        wake_entropy_nats: 0.45,
        wake_streak_required: 2,
        base_cooldown_steps: 2,
        max_cooldown_steps: 8,
        ..TargetEntropyGate::default()
    };

    type GateKey = (usize, u32, usize, u8);
    let gate_key = |g: &TargetEntropyGate| -> GateKey {
        (
            g.cooldown_remaining,
            g.consecutive_triggers.min(5),
            g.low_entropy_streak.min(3),
            (g.ema_entropy * 4.0).min(20.0) as u8,
        )
    };

    let mut visited: BTreeSet<GateKey> = BTreeSet::new();
    let mut queue: VecDeque<(TargetEntropyGate, usize)> = VecDeque::new();
    visited.insert(gate_key(&init_gate));
    queue.push_back((init_gate, 0));

    let mut transitions = 0u64;
    let mut checks = 0u64;
    let mut saw_high_trigger = false;
    let mut saw_low_roi_trigger = false;
    let mut saw_backoff_cap = false;
    let mut saw_early_wake = false;
    let mut saw_natural_drain = false;
    let mut saw_win_reset = false;
    let mut saw_reset = false;

    let uniform_logits = [1.0f32; 8];
    let peaked_logits = [20.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= 6 {
            continue;
        }
        for &act in GATE_ACTS {
            let mut next = cur.clone();
            let prev_cd = cur.cooldown_remaining;
            let prev_allowed = cur.steps_allowed;
            let prev_gated = cur.steps_gated_off;
            transitions += 1;

            match act {
                GateAct::ObsLow => {
                    next.observe_target_entropy(0.10);
                    if prev_cd >= 2 && next.cooldown_remaining == 0 {
                        saw_early_wake = true;
                    }
                    if prev_cd == 1 && next.cooldown_remaining == 0 {
                        saw_natural_drain = true;
                    }
                }
                GateAct::ObsMid => {
                    next.observe_target_entropy(0.80);
                    if prev_cd == 1 && next.cooldown_remaining == 0 {
                        saw_natural_drain = true;
                    }
                }
                GateAct::ObsHigh => {
                    next.observe_target_entropy(2.60);
                    if prev_cd == 0 && next.cooldown_remaining > 0 {
                        saw_high_trigger = true;
                    }
                }
                GateAct::ObsUniformLogits => {
                    let h = TargetEntropyGate::logits_entropy_nats(&uniform_logits, 1.0);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        (h - (8.0f32).ln()).abs() < 1e-4,
                        "uniform 8-logit entropy equals ln(8)",
                        || format!("h={h}"),
                    )?;
                    next.observe_target_entropy(h);
                }
                GateAct::ObsPeakedLogits => {
                    let h = TargetEntropyGate::logits_entropy_nats(&peaked_logits, 1.0);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        h >= 0.0 && h < 1e-3,
                        "sharply peaked logit entropy is near 0",
                        || format!("h={h}"),
                    )?;
                    next.observe_target_entropy(h);
                }
                GateAct::TriggerLowRoi => {
                    next.trigger_low_roi_cooldown();
                    saw_low_roi_trigger = true;
                    if next.cooldown_remaining == next.max_cooldown_steps {
                        saw_backoff_cap = true;
                    }
                }
                GateAct::RecordWin => {
                    if cur.consecutive_triggers > 0 {
                        saw_win_reset = true;
                    }
                    next.record_dspark_win();
                }
                GateAct::AllowDspark => {
                    let ok = next.allow_dspark();
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        ok == (prev_cd == 0)
                            && next.steps_allowed == prev_allowed + u64::from(ok)
                            && next.steps_gated_off == prev_gated + u64::from(!ok),
                        "allow_dspark matches cooldown_remaining == 0 with exact step accounting",
                        || format!("ok={ok} prev_cd={prev_cd}"),
                    )?;
                }
                GateAct::Reset => {
                    next.reset();
                    saw_reset = true;
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        next.ema_entropy == 0.0
                            && next.cooldown_remaining == 0
                            && next.consecutive_triggers == 0
                            && next.low_entropy_streak == 0,
                        "TargetEntropyGate::reset clears runtime gating state",
                        || format!("gate={next:?}"),
                    )?;
                }
            }

            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                next.ema_entropy.is_finite()
                    && next.ema_entropy >= 0.0
                    && next.cooldown_remaining <= next.max_cooldown_steps,
                "TargetEntropyGate preserves finite non-negative EMA and bounded cooldown",
                || format!("gate={next:?}"),
            )?;
            checks += 1;

            if visited.len() < 220 && visited.insert(gate_key(&next)) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    let edge_ent_ok = TargetEntropyGate::logits_entropy_nats(&[], 1.0) == 0.0
        && TargetEntropyGate::logits_entropy_nats(&[1.0], 1.0) == 0.0
        && TargetEntropyGate::logits_entropy_nats(&[f32::NAN, f32::NAN], 1.0) == 0.0
        && TargetEntropyGate::logits_entropy_nats(&[f32::INFINITY, 0.0], 1.0) == 0.0;

    let live_costs = LiveVerifyCostTracker::new_with_regime_priors(&VerifyCostModel::tiberius_regime_b());
    let mut sched_states = 0u64;
    for mut sched in [
        DsparkConfidenceScheduler::regime_a(),
        DsparkConfidenceScheduler::regime_b(),
    ] {
        for &(dms, vm, vms, confs, acc) in &[
            (f32::NAN, 2usize, 50.0f32, [0.8f32, 0.7, 0.6].as_slice(), 2usize),
            (-1.0, 3, 60.0, &[0.9, 0.85, 0.8], 3),
            (8.0, 2, 52.0, &[0.4, 0.3], 0),
            (18.0, 4, 85.0, &[0.95, 0.92, 0.90, 0.88], 4),
            (500.0, 2, 55.0, &[0.75, 0.65], 1),
        ] {
            sched.observe_draft_ms(dms);
            sched.observe_step(dms, vm, vms, confs, acc);
            transitions += 1;
            sched_states += 1;

            let (k_opt, sp_opt) = sched.select_optimal_k(confs);
            let (k_post, sp_post) = sched.select_post_draft_k(confs);
            let (k_live, sp_live) = sched.select_live_post_draft_k(confs, &live_costs);
            let oob_stop = !sched.should_continue_markov_step(DSPARK_BLOCK_SIZE, 0.99, 1.0);
            let low_stop = !sched.should_continue_markov_step(0, 0.10, 1.0);
            let _roi0 = sched.can_reach_live_roi_from_step0(0.85, DSPARK_BLOCK_SIZE, &live_costs);

            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                sched.draft_ms.is_finite()
                    && sched.draft_ms > 0.0
                    && (0.60..=1.15).contains(&sched.conf_calib)
                    && k_opt <= confs.len().min(DSPARK_BLOCK_SIZE)
                    && k_post <= confs.len().min(DSPARK_BLOCK_SIZE)
                    && k_live <= confs.len().min(DSPARK_BLOCK_SIZE)
                    && sp_opt.is_finite()
                    && sp_post.is_finite()
                    && sp_live.is_finite()
                    && oob_stop
                    && low_stop,
                "DsparkConfidenceScheduler bounds draft_ms, conf_calib, Markov early stop, and k selectors",
                || format!("sched={sched:?} k=({k_opt},{k_post},{k_live})"),
            )?;
            checks += 1;
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        visited.len() >= 40
            && saw_high_trigger
            && saw_low_roi_trigger
            && saw_backoff_cap
            && saw_early_wake
            && saw_natural_drain
            && saw_win_reset
            && saw_reset
            && edge_ent_ok,
        "BMC TargetEntropyGate and DsparkConfidenceScheduler covered backoff cap, early wake, natural drain, win/reset, and edge logits",
        || {
            format!(
                "states={} hi={saw_high_trigger} roi={saw_low_roi_trigger} cap={saw_backoff_cap} wake={saw_early_wake} drain={saw_natural_drain} win={saw_win_reset} rst={saw_reset} edge={edge_ent_ok}",
                visited.len()
            )
        },
    )?;

    Ok(BmcStats {
        states_explored: visited.len() as u64 + sched_states,
        transitions_checked: transitions,
        checks_passed: checks + 1,
    })
}

fn run_bmc_suffix_and_hybrid_cascade() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_dsv41_suffix_and_hybrid_cascade";
    let cfg = SuffixDraftConfig {
        min_speedup: 1.01,
        max_k: 5,
        min_match_len: 3,
        draft_overhead_ms: 0.05,
        active_doc_boost: 1.5,
        cost_model: VerifyCostModel::tiberius_regime_b(),
    };
    let drafter = SuffixDrafter::new(cfg);
    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        drafter.memory_bytes() > 0 && (drafter.calib_scale() - 1.0).abs() < 1e-6,
        "SuffixDrafter allocates bounded fixed rings with unity initial calibration",
        || format!("mem={} cal={}", drafter.memory_bytes(), drafter.calib_scale()),
    )?;

    let mut cascade = HybridDraftCascade::new(drafter, DsparkConfidenceScheduler::regime_b(), true);
    let mut transitions = 0u64;
    let mut checks = 1u64;

    let d0 = cascade.plan_step(&[1, 2], 3, 4, 0.0, 1);
    transitions += 1;
    let saw_run_dspark = matches!(d0, CascadeDecision::RunDspark);
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        saw_run_dspark,
        "empty SuffixDrafter falls through to RunDspark when enabled and gate open",
        || format!("d0={d0:?}"),
    )?;
    checks += 1;

    cascade.entropy_gate.trigger_low_roi_cooldown();
    let d1 = cascade.plan_step(&[1, 2], 3, 4, 0.0, 1);
    transitions += 1;
    let saw_skip_baseline = matches!(d1, CascadeDecision::SkipToBaseline);
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        saw_skip_baseline,
        "empty SuffixDrafter with entropy cooldown skips to baseline",
        || format!("d1={d1:?}"),
    )?;
    checks += 1;

    let phrase: [i32; 10] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
    for _ in 0..4 {
        cascade.suffix.extend_tokens(&phrase);
    }

    let prev_gated = cascade.entropy_gate.steps_gated_off;
    let prev_allowed = cascade.entropy_gate.steps_allowed;
    let d_bypass = cascade.plan_step(&[10, 20, 30], 40, 5, 0.0, 1);
    transitions += 1;
    let saw_use_suffix_bypass = match &d_bypass {
        CascadeDecision::UseSuffix(plan) => {
            let greedy_ok = plan.tokens.len() >= cascade.suffix_bypass_min_k
                && plan.tokens.len() <= 5.min(SUFFIX_MAX_K)
                && plan.match_len >= 3
                && plan.match_support >= 1
                && plan.expected_speedup >= 1.01
                && plan.tokens.iter().all(|t| {
                    t.p_hat.is_finite()
                        && (0.0..=0.98).contains(&t.p_hat)
                        && t.q_dist.is_empty()
                })
                && plan.tokens[0].token_id == 50
                && plan.tokens[1].token_id == 60;
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                greedy_ok
                    && cascade.entropy_gate.steps_gated_off == prev_gated
                    && cascade.entropy_gate.steps_allowed == prev_allowed,
                "high-confidence suffix match (>=2 tokens) bypasses entropy cooldown and predicts exact continuation",
                || format!("plan={plan:?}"),
            )?;
            true
        }
        other => {
            return Err(SimFailure::new(
                SUITE,
                scenario,
                0,
                transitions,
                "expected UseSuffix bypass on repeated phrase",
                format!("got {other:?}"),
            ));
        }
    };
    checks += 1;

    let d_sampled = cascade.plan_step(&[10, 20, 30], 40, 4, 0.7, 40);
    transitions += 1;
    if let CascadeDecision::UseSuffix(plan) = &d_sampled {
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            !plan.tokens.is_empty()
                && plan
                    .tokens
                    .iter()
                    .all(|t| t.q_dist.len() == 1 && t.q_dist[0] == (t.token_id, 1.0)),
            "sampled suffix draft attaches unit q_dist per drafted token",
            || format!("plan={plan:?}"),
        )?;
    } else {
        return Err(SimFailure::new(
            SUITE,
            scenario,
            0,
            transitions,
            "expected sampled UseSuffix",
            format!("got {d_sampled:?}"),
        ));
    }
    checks += 1;

    let d_k1 = cascade.plan_step(&[10, 20, 30], 40, 1, 0.0, 1);
    transitions += 1;
    let saw_use_suffix_k1 =
        matches!(&d_k1, CascadeDecision::UseSuffix(plan) if plan.tokens.len() == 1);
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        saw_use_suffix_k1,
        "k=1 suffix fallback triggers when DSpark is gated off by cooldown",
        || format!("d_k1={d_k1:?}"),
    )?;
    checks += 1;

    for &(p_hats, acc, ms) in &[
        ([0.9f32, 0.85, 0.8].as_slice(), 3usize, Some(62.0f32)),
        (&[0.8, 0.7], 0, Some(54.0)),
        (&[0.95, 0.9, 0.85], 2, None),
        (&[], 0, Some(40.0)),
    ] {
        cascade.suffix.record_verification_outcome(p_hats, acc, ms);
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            (0.55..=1.15).contains(&cascade.suffix.calib_scale()),
            "SuffixDrafter calibration stays clamped in [0.55, 1.15]",
            || format!("cal={}", cascade.suffix.calib_scale()),
        )?;
        checks += 1;
    }

    cascade.suffix.begin_sequence();
    cascade.suffix.extend_tokens(&[500, 501, 502, 503]);
    let cross_doc = cascade.suffix.draft(&[80, 90, 100], 500, 4, 0.0, 1);
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        cross_doc.tokens.is_empty(),
        "begin_sequence prevents matching patterns across document boundaries",
        || format!("cross_doc={cross_doc:?}"),
    )?;
    checks += 1;

    cascade.suffix.clear_session();
    cascade.dspark_enabled = false;
    let after_clear = cascade.plan_step(&[10, 20, 30], 40, 4, 0.0, 1);
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        matches!(after_clear, CascadeDecision::SkipToBaseline)
            && (cascade.suffix.calib_scale() - 1.0).abs() < 1e-6,
        "clear_session resets history and calibration completely",
        || format!("after_clear={after_clear:?} cal={}", cascade.suffix.calib_scale()),
    )?;
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        saw_use_suffix_bypass && saw_use_suffix_k1 && saw_run_dspark && saw_skip_baseline,
        "HybridDraftCascade exercised all 4 decision regimes",
        || {
            format!(
                "bypass={saw_use_suffix_bypass} k1={saw_use_suffix_k1} dspark={saw_run_dspark} skip={saw_skip_baseline}"
            )
        },
    )?;

    Ok(BmcStats {
        states_explored: transitions,
        transitions_checked: transitions,
        checks_passed: checks + 1,
    })
}

fn run_bmc_dsv41_vcache_helpers() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_dsv41_vcache_helpers";
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        align_page_range(0, 4096).is_none()
            && align_page_range(4096, 0).is_none()
            && align_page_range(usize::MAX - 16, 128).is_none(),
        "align_page_range rejects zero addr, zero len, and address overflow",
        || "align_page_range edge check failed".to_string(),
    )?;
    checks += 1;

    let mut reg = PinnedHostDmaRegistry::new();
    for &(addr, len) in &[
        (0x1005usize, 100usize),
        (0x4000, 8192),
        (0x10_1234, 5000),
    ] {
        let Some((s, alen)) = align_page_range(addr, len) else {
            return Err(SimFailure::new(
                SUITE,
                scenario,
                0,
                checks,
                "valid align_page_range",
                format!("addr={addr:#x} len={len}"),
            ));
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            checks,
            (s & 4095) == 0 && (alen & 4095) == 0 && s <= addr && s + alen >= addr + len,
            "align_page_range returns 4 KiB-aligned covering span",
            || format!("addr={addr:#x} len={len} -> ({s:#x}, {alen})"),
        )?;
        reg.insert_mock_range(addr, len);
        check_invariant(
            SUITE,
            scenario,
            0,
            checks + 1,
            reg.is_range_covered(addr, len)
                && reg.is_range_covered(s, alen)
                && !reg.is_range_covered(0, 16)
                && !reg.is_range_covered(addr, 0)
                && !reg.is_range_covered(usize::MAX - 8, 64),
            "PinnedHostDmaRegistry tracks exact covered spans and rejects zero/overflow queries",
            || format!("addr={addr:#x} len={len} reg_b={}", reg.registered_bytes),
        )?;
        checks += 2;
    }

    let bud_ok = recommended_prefill_promote_budget(32) == (0, 0)
        && recommended_prefill_promote_budget(64) == (64, 4)
        && recommended_prefill_promote_budget(512) == (128, 12)
        && recommended_prefill_promote_budget(2048) == (256, 32);
    let counts = [4u64, 9, 9, 1, 9, 7];
    let planned = plan_prefill_hot_promotions(2, 3, &counts, |il, eid| il == 0 && eid == 1, 2, 4);
    check_invariant(
        SUITE,
        scenario,
        0,
        checks + 1,
        bud_ok
            && planned
                == vec![
                    PrefillPromoteCandidate { il: 0, eid: 2, hits: 9 },
                    PrefillPromoteCandidate { il: 1, eid: 1, hits: 9 },
                ],
        "DSV41 shared prefill promotion helpers preserve exact tie-break ordering and budget tiers",
        || format!("bud={bud_ok} planned={planned:?}"),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: checks,
        transitions_checked: checks,
        checks_passed: checks,
    })
}

fn run_bmc_ranked_pruned_draft_vocab() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_dsv41_ranked_pruned_draft_vocab";
    let mut checks = 0u64;
    let mut transitions = 0u64;

    let err_cases: [(&str, Result<PrunedDraftVocab, String>); 14] = [
        ("zero_vocab", PrunedDraftVocab::from_shortlist(0, &[0])),
        ("empty_shortlist", PrunedDraftVocab::from_shortlist(16, &[])),
        ("len_gt_vocab", PrunedDraftVocab::from_shortlist(4, &[0, 1, 2, 3, 4])),
        ("oob_eq_vocab", PrunedDraftVocab::from_shortlist(16, &[5, 16])),
        ("oob_u32_max", PrunedDraftVocab::from_shortlist(16, &[3, u32::MAX])),
        ("dup_non_adj", PrunedDraftVocab::from_shortlist(16, &[9, 2, 9])),
        ("dup_adj", PrunedDraftVocab::from_shortlist(16, &[7, 7])),
        ("text_empty", PrunedDraftVocab::parse_shortlist_text("", 16)),
        ("text_comments_only", PrunedDraftVocab::parse_shortlist_text("# header\n   \n", 16)),
        ("text_invalid_int", PrunedDraftVocab::parse_shortlist_text("1, 2, bad_tok", 16)),
        ("text_negative", PrunedDraftVocab::parse_shortlist_text("-1", 16)),
        ("text_duplicate", PrunedDraftVocab::parse_shortlist_text("1, 2, 1", 16)),
        ("text_oob", PrunedDraftVocab::parse_shortlist_text("0 16", 16)),
        (
            "ranked_empty_vocab",
            PrunedDraftVocab::build_ranked_from_vocab_and_merges(&[], &[], None, None, &[], 4),
        ),
    ];
    for (ci, (tag, res)) in err_cases.iter().enumerate() {
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            ci as u64,
            res.is_err(),
            "PrunedDraftVocab rejects malformed/duplicate/OOB shortlists explicitly",
            || format!("case={tag} unexpectedly succeeded"),
        )?;
        checks += 1;
    }
    let zero_target = PrunedDraftVocab::build_ranked_from_vocab_and_merges(
        &["a".to_string()],
        &[],
        None,
        None,
        &[],
        0,
    );
    check_invariant(
        SUITE,
        scenario,
        0,
        20,
        zero_target.is_err(),
        "build_ranked_from_vocab_and_merges rejects target_size == 0",
        || "expected Err for target_size=0".to_string(),
    )?;
    checks += 1;

    let full_v = 16usize;
    let shortlists: [&[u32]; 6] = [
        &[15],
        &[15, 0],
        &[15, 12, 7, 3, 0],
        &[14, 1, 13, 2, 11, 0, 8],
        &[9, 4, 15, 6, 10, 5, 12, 3],
        &[15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ];
    let mut full_mat = vec![0u8; full_v * 4];
    for r in 0..full_v as u32 {
        full_mat[(r as usize) * 4..(r as usize + 1) * 4].copy_from_slice(&r.to_le_bytes());
    }
    let mut full_probs = vec![0.0f32; full_v];
    let mut psum = 0.0f64;
    for i in 0..full_v {
        let v = ((i * 7 + 3) % 19 + 1) as f64;
        full_probs[i] = v as f32;
        psum += v;
    }
    for p in &mut full_probs {
        *p = ((*p as f64) / psum) as f32;
    }

    for (si, &sl) in shortlists.iter().enumerate() {
        let pv = PrunedDraftVocab::from_shortlist(full_v, sl)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 30 + si as u64, "from_shortlist", e))?;
        transitions += 1;

        let text = format!(
            "# shortlist {si}\n{}\n",
            sl.iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let pv_txt = PrunedDraftVocab::parse_shortlist_text(&text, full_v).map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, 30 + si as u64, "parse_shortlist_text", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            0,
            30 + si as u64,
            pv.pruned_len() == sl.len()
                && pv.shortlist_ids() == sl
                && pv_txt.shortlist_ids() == sl
                && pv.full_to_active == pv_txt.full_to_active,
            "from_shortlist and parse_shortlist_text preserve exact non-monotonic ordering",
            || format!("si={si} got={:?} exp={sl:?}", pv.shortlist_ids()),
        )?;

        for (aidx, &fid) in sl.iter().enumerate() {
            let back = pv.to_full_id(aidx);
            let fwd = pv.to_active_idx(back);
            let verified = pv.verify_lossless_target_prob(&full_probs, aidx);
            check_invariant(
                SUITE,
                scenario,
                0,
                50 + (si * 32 + aidx) as u64,
                back == fid as i32
                    && fwd == Some(aidx)
                    && verified == Some((fid as i32, full_probs[fid as usize])),
                "non-monotonic shortlist bijection and verify_lossless_target_prob exact",
                || format!("si={si} aidx={aidx} fid={fid} back={back} fwd={fwd:?}"),
            )?;
        }
        for fid in -1..=(full_v as i32) {
            let expected = if fid >= 0 && (fid as usize) < full_v {
                sl.iter().position(|&id| id == fid as u32)
            } else {
                None
            };
            check_invariant(
                SUITE,
                scenario,
                0,
                90 + (si * 32 + (fid + 1) as usize) as u64,
                pv.to_active_idx(fid) == expected,
                "to_active_idx handles in-shortlist, absent, negative, and OOB IDs identically",
                || format!("si={si} fid={fid} got={:?} exp={expected:?}", pv.to_active_idx(fid)),
            )?;
        }

        let bad_verify = pv.verify_lossless_target_prob(&full_probs[..full_v - 1], 0).is_none()
            && pv.verify_lossless_target_prob(&full_probs, sl.len()).is_none()
            && pv.extract_pruned_rows(&full_mat[..full_mat.len() - 1], 4).is_err();
        let sub = pv.extract_pruned_rows(&full_mat, 4).map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, 120 + si as u64, "extract_pruned_rows", e)
        })?;
        let rows_exact = sub.len() == sl.len() * 4
            && sl.iter().enumerate().all(|(i, &fid)| {
                u32::from_le_bytes([sub[i * 4], sub[i * 4 + 1], sub[i * 4 + 2], sub[i * 4 + 3]])
                    == fid
            });
        check_invariant(
            SUITE,
            scenario,
            0,
            120 + si as u64,
            bad_verify && rows_exact,
            "extract_pruned_rows copies exact non-monotonic rows and rejects short buffers",
            || format!("si={si} bad_verify={bad_verify} rows_exact={rows_exact}"),
        )?;

        let mut draft_logits = vec![-6.0f32; sl.len()];
        for (i, lg) in draft_logits.iter_mut().enumerate() {
            *lg = ((i as f32) * 0.73).sin() * 2.5 + if i == sl.len() - 1 { 1.2 } else { 0.0 };
        }
        let best_aidx = draft_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let (greedy_tok, greedy_q) = pv.sample_pruned_draft(&draft_logits, 0.0, 0, 8, 0.5);
        let (sampled_tok, sampled_q) = pv.sample_pruned_draft(&draft_logits, 0.85, 0, sl.len(), 0.37);

        let mut q_full = vec![0.0f64; full_v];
        let mut q_sum = 0.0f64;
        for &(fid, qv) in &sampled_q {
            check_invariant(
                SUITE,
                scenario,
                0,
                140 + si as u64,
                pv.to_active_idx(fid).is_some() && qv.is_finite() && qv >= 0.0,
                "sampled q_dist lies exclusively on shortlist full IDs with valid probabilities",
                || format!("si={si} fid={fid} qv={qv}"),
            )?;
            q_full[fid as usize] += qv as f64;
            q_sum += qv as f64;
        }
        let p_full: Vec<f64> = full_probs.iter().map(|&p| p as f64).collect();
        let p_norm: f64 = p_full.iter().sum();
        let p_full: Vec<f64> = p_full.iter().map(|&p| p / p_norm).collect();
        let accept_total: f64 = (0..full_v).map(|x| p_full[x].min(q_full[x])).sum();
        let rem_sum: f64 = (0..full_v).map(|x| (p_full[x] - q_full[x]).max(0.0)).sum();
        let mut max_marginal_err = 0.0f64;
        for x in 0..full_v {
            let p_spec = if rem_sum > 1e-12 {
                p_full[x].min(q_full[x])
                    + (1.0 - accept_total) * (p_full[x] - q_full[x]).max(0.0) / rem_sum
            } else {
                p_full[x].min(q_full[x])
            };
            max_marginal_err = max_marginal_err.max((p_spec - p_full[x]).abs());
        }
        check_invariant(
            SUITE,
            scenario,
            0,
            150 + si as u64,
            greedy_tok == sl[best_aidx] as i32
                && greedy_q.is_empty()
                && pv.to_active_idx(sampled_tok).is_some()
                && (q_sum - 1.0).abs() <= 1e-5
                && max_marginal_err <= 1e-6,
            "ranked non-monotonic PrunedDraftVocab preserves exact greedy argmax and lossless speculative marginal across full vocab",
            || {
                format!(
                    "si={si} greedy={greedy_tok}/{} q_sum={q_sum:.6} max_err={max_marginal_err:.3e}",
                    sl[best_aidx]
                )
            },
        )?;
        checks += 4;
    }

    let tokens: Vec<String> = vec![
        "filler_low_0".to_string(),
        "filler_low_1".to_string(),
        "filler_low_2".to_string(),
        "a".to_string(),
        "b".to_string(),
        "filler_mid_5".to_string(),
        "<|eos|>".to_string(),
        "<0x0A>".to_string(),
        "ab".to_string(),
        "ba".to_string(),
        "high_score_10".to_string(),
        "nan_score_11".to_string(),
        "pinned_high_12".to_string(),
        "control_13".to_string(),
        "merge_first_14".to_string(),
        "merge_second_15".to_string(),
    ];
    let token_types: [i32; 16] = [1, 1, 1, 1, 1, 1, 3, 6, 1, 1, 1, 1, 1, 3, 1, 1];
    let merges: Vec<String> = vec![
        "merge_ first_14".to_string(),
        "merge_ second_15".to_string(),
        "a b".to_string(),
        "b a".to_string(),
        "bad_rule_no_space".to_string(),
    ];
    let token_scores: [f32; 16] = [
        -10.0, -9.0, 2.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 99.0, f32::NAN, 0.0, 0.0, 0.0, 0.0,
    ];
    let ranked = PrunedDraftVocab::build_ranked_from_vocab_and_merges(
        &tokens,
        &merges,
        Some(&token_types),
        Some(&token_scores),
        &[12, 999, 12],
        12,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 200, "build_ranked_from_vocab_and_merges", e))?;
    transitions += 1;
    let ids = ranked.shortlist_ids();
    let pos_of = |id: u32| ids.iter().position(|&x| x == id);
    check_invariant(
        SUITE,
        scenario,
        0,
        200,
        ids.len() == 12
            && ids[0] == 12
            && pos_of(6).is_some()
            && pos_of(7).is_some()
            && pos_of(13).is_some()
            && pos_of(3).is_some()
            && pos_of(4).is_some()
            && pos_of(14).is_some()
            && pos_of(15).is_some()
            && pos_of(8).is_some()
            && pos_of(9).is_some()
            && pos_of(10).is_some()
            && pos_of(5).is_some()
            && pos_of(14) < pos_of(15)
            && pos_of(15) < pos_of(8)
            && pos_of(8) < pos_of(9)
            && pos_of(10) < pos_of(5)
            && pos_of(11).is_none(),
        "build_ranked_from_vocab_and_merges ranks pinned -> control/byte/core -> BPE merge order -> finite scores (non-monotonic IDs)",
        || format!("ranked_ids={ids:?}"),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: transitions,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

fn run_bmc_dsv41_prefix_cache_index() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_dsv41_prefix_cache_index";

    #[derive(Clone, Copy)]
    enum PrefixAct {
        CommitTooShort,
        CommitTooLarge,
        CommitA0,
        CommitA0SmallExt,
        CommitA0BigExt,
        CommitB0,
        CommitA1SameToks,
        FindA0,
        FindA1,
        Clear,
    }
    const ACTS: &[PrefixAct] = &[
        PrefixAct::CommitTooShort,
        PrefixAct::CommitTooLarge,
        PrefixAct::CommitA0,
        PrefixAct::CommitA0SmallExt,
        PrefixAct::CommitA0BigExt,
        PrefixAct::CommitB0,
        PrefixAct::CommitA1SameToks,
        PrefixAct::FindA0,
        PrefixAct::FindA1,
        PrefixAct::Clear,
    ];

    let tok_short: Vec<i32> = vec![1, 2, 3];
    let tok_a: Vec<i32> = (10..18).collect();
    let tok_a_small: Vec<i32> = (10..20).collect();
    let tok_a_big: Vec<i32> = (10..24).collect();
    let tok_b: Vec<i32> = (50..58).collect();
    let prompt_a: Vec<i32> = (10..26).collect();
    let key_a0 = 0u64;
    let key_a1 = 0xA100_0001u64;

    let key_of = |idx: &Dsv41PrefixCacheIndex| -> Vec<(u64, i32, usize, usize)> {
        idx.entries()
            .iter()
            .map(|e| (e.adapter_key, e.tokens.first().copied().unwrap_or(0), e.tokens.len(), e.byte_len))
            .collect()
    };

    let init = Dsv41PrefixCacheIndex::with_thresholds(2, 160, 8, 4);
    let mut visited: BTreeSet<Vec<(u64, i32, usize, usize)>> = BTreeSet::new();
    let mut queue: VecDeque<(Dsv41PrefixCacheIndex, usize)> = VecDeque::new();
    visited.insert(key_of(&init));
    queue.push_back((init, 0));

    let mut transitions = 0u64;
    let mut checks = 0u64;
    let mut saw_short = false;
    let mut saw_large = false;
    let mut saw_covered = false;
    let mut saw_insert = false;
    let mut saw_evict = false;
    let mut saw_iso_miss = false;
    let mut saw_iso_hit = false;

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= 4 {
            continue;
        }
        for &act in ACTS {
            let mut next = cur.clone();
            transitions += 1;
            match act {
                PrefixAct::CommitTooShort => {
                    let dec = next.apply_commit(key_a0, tok_short.clone(), 40);
                    saw_short |= dec == Dsv41PrefixCommitDecision::SkipTooShort;
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        dec == Dsv41PrefixCommitDecision::SkipTooShort,
                        "prefix cache rejects tokens.len() < min_tokens with SkipTooShort",
                        || format!("dec={dec:?}"),
                    )?;
                }
                PrefixAct::CommitTooLarge => {
                    let dec = next.apply_commit(key_a0, tok_a.clone(), 161);
                    saw_large |= dec == Dsv41PrefixCommitDecision::SkipTooLarge;
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        dec == Dsv41PrefixCommitDecision::SkipTooLarge,
                        "prefix cache rejects byte_len > max_bytes with SkipTooLarge",
                        || format!("dec={dec:?}"),
                    )?;
                }
                PrefixAct::CommitA0 => {
                    let dec = next.apply_commit(key_a0, tok_a.clone(), 80);
                    if let Dsv41PrefixCommitDecision::Insert { ref evict_ids, .. } = dec {
                        saw_insert = true;
                        saw_evict |= !evict_ids.is_empty();
                    } else if dec == Dsv41PrefixCommitDecision::SkipCovered {
                        saw_covered = true;
                    }
                }
                PrefixAct::CommitA0SmallExt => {
                    let dec = next.apply_commit(key_a0, tok_a_small.clone(), 80);
                    if dec == Dsv41PrefixCommitDecision::SkipCovered {
                        saw_covered = true;
                    } else if let Dsv41PrefixCommitDecision::Insert { ref evict_ids, .. } = dec {
                        saw_insert = true;
                        saw_evict |= !evict_ids.is_empty();
                    }
                }
                PrefixAct::CommitA0BigExt => {
                    let dec = next.apply_commit(key_a0, tok_a_big.clone(), 90);
                    if let Dsv41PrefixCommitDecision::Insert { ref evict_ids, .. } = dec {
                        saw_insert = true;
                        saw_evict |= !evict_ids.is_empty();
                    } else if dec == Dsv41PrefixCommitDecision::SkipCovered {
                        saw_covered = true;
                    }
                }
                PrefixAct::CommitB0 => {
                    let dec = next.apply_commit(key_a0, tok_b.clone(), 80);
                    if let Dsv41PrefixCommitDecision::Insert { ref evict_ids, .. } = dec {
                        saw_insert = true;
                        saw_evict |= !evict_ids.is_empty();
                    }
                }
                PrefixAct::CommitA1SameToks => {
                    let dec = next.apply_commit(key_a1, tok_a.clone(), 80);
                    if let Dsv41PrefixCommitDecision::Insert { ref evict_ids, .. } = dec {
                        saw_insert = true;
                        saw_evict |= !evict_ids.is_empty();
                    }
                }
                PrefixAct::FindA0 => {
                    let hit = next.find_best_match(key_a0, &prompt_a, 8, 16);
                    if let Some((id, reuse)) = hit {
                        saw_iso_hit = true;
                        let entry = next.entries().iter().find(|e| e.id == id);
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            entry.is_some_and(|e| {
                                e.adapter_key == key_a0
                                    && reuse
                                        == compute_dsv41_safe_prefix_reuse(
                                            &e.tokens, &prompt_a, 8, 16,
                                        )
                            }),
                            "find_best_match(key_a0) matches only key_a0 entries with exact safe reuse",
                            || format!("id={id} reuse={reuse}"),
                        )?;
                    }
                }
                PrefixAct::FindA1 => {
                    let has_a1 = next.entries().iter().any(|e| e.adapter_key == key_a1);
                    let hit = next.find_best_match(key_a1, &prompt_a, 8, 16);
                    if !has_a1 {
                        saw_iso_miss = true;
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            hit.is_none(),
                            "find_best_match(key_a1) never matches key_a0 entries even on identical tokens",
                            || format!("hit={hit:?}"),
                        )?;
                    } else if let Some((id, _)) = hit {
                        let entry = next.entries().iter().find(|e| e.id == id);
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            entry.is_some_and(|e| e.adapter_key == key_a1),
                            "find_best_match(key_a1) matches only key_a1 entries",
                            || format!("id={id}"),
                        )?;
                    }
                }
                PrefixAct::Clear => {
                    next.clear();
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        next.is_empty() && next.total_bytes() == 0,
                        "clear resets entries and total_bytes to 0",
                        || format!("len={} bytes={}", next.len(), next.total_bytes()),
                    )?;
                }
            }

            let sum_b: usize = next.entries().iter().map(|e| e.byte_len).sum();
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                next.len() <= next.max_entries()
                    && next.total_bytes() <= next.max_bytes()
                    && next.total_bytes() == sum_b,
                "Dsv41PrefixCacheIndex preserves exact entry/byte bounds and byte accounting",
                || {
                    format!(
                        "len={}/{} bytes={}/{} sum={sum_b}",
                        next.len(),
                        next.max_entries(),
                        next.total_bytes(),
                        next.max_bytes()
                    )
                },
            )?;
            checks += 1;

            if visited.len() < 120 && visited.insert(key_of(&next)) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    let est0 = estimate_dsv41_kv_snapshot_bytes(0, 64);
    let est1 = estimate_dsv41_kv_snapshot_bytes(32, 64);
    let est2 = estimate_dsv41_kv_snapshot_bytes(64, 64);
    let est3 = estimate_dsv41_kv_snapshot_bytes(128, 64);
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        saw_short
            && saw_large
            && saw_covered
            && saw_insert
            && saw_evict
            && saw_iso_miss
            && saw_iso_hit
            && est0 > 0
            && est0 < est1
            && est1 < est2
            && est2 < est3,
        "BMC Dsv41PrefixCacheIndex covered all decisions, evictions, adapter isolation, and monotonic snapshot byte estimates",
        || {
            format!(
                "short={saw_short} large={saw_large} cov={saw_covered} ins={saw_insert} ev={saw_evict} miss={saw_iso_miss} hit={saw_iso_hit} est=({est0},{est1},{est2},{est3})"
            )
        },
    )?;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: checks + 1,
    })
}

pub fn run_bmc_dsv41() -> Result<BmcStats, SimFailure> {
    let cost = run_bmc_verify_cost_and_live_tracker()?;
    let gate = run_bmc_entropy_gate_and_dspark_sched()?;
    let cascade = run_bmc_suffix_and_hybrid_cascade()?;
    let vcache = run_bmc_dsv41_vcache_helpers()?;
    let pruned = run_bmc_ranked_pruned_draft_vocab()?;
    let prefix = run_bmc_dsv41_prefix_cache_index()?;
    Ok(BmcStats {
        states_explored: cost.states_explored
            + gate.states_explored
            + cascade.states_explored
            + vcache.states_explored
            + pruned.states_explored
            + prefix.states_explored,
        transitions_checked: cost.transitions_checked
            + gate.transitions_checked
            + cascade.transitions_checked
            + vcache.transitions_checked
            + pruned.transitions_checked
            + prefix.transitions_checked,
        checks_passed: cost.checks_passed
            + gate.checks_passed
            + cascade.checks_passed
            + vcache.checks_passed
            + pruned.checks_passed
            + prefix.checks_passed,
    })
}

pub fn run(_cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let st = run_bmc_dsv41()?;
    report.seeds_run = 4;
    report.ticks_total = st.transitions_checked;
    report.checks_passed = st.checks_passed;
    Ok(report)
}
