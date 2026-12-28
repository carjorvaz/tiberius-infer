use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;

use ti_format::gguf::GgmlType;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_muse::config::{
    DFlash2Config, MuseConfig, MuseRuntimeConfig, MuseTensorSpec, MuseTokenEmbdPolicy,
    MUSE_DEFAULT_LOGIT_SCALE, MUSE_DEFAULT_RMS_EPS, MUSE_DEFAULT_ROPE_FREQ_BASE,
    MUSE_DEFAULT_SOFTCAP, MUSE_DEFAULT_SWA, MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD,
    MUSE_POST_NORM_EPS,
};
use ti_muse::dflash2::{
    extract_top_k_candidates, solve_dflash2_selector_chain, verify_greedy_draft_block,
    DFlash2Controller, DFlash2Phase, DFlash2SelectorLattice, HybridSpecConfig,
    HybridSpecController, HybridSpecMode, HYBRIDSPEC_CANDIDATE_DEPTHS,
};
use ti_muse::forward_cpu::{DFlash2KvCache, MuseKvCache};
use ti_muse::ptx::{
    validate_smem_caps, MUSE_KERNEL_SMEM_TABLE, MUSE_K_GEMV_IQ1_M_Q8_1,
    MUSE_K_GEMV_IQ1_M_Q8_1_MT16, MUSE_K_GEMV_IQ1_S_Q8_1, MUSE_K_GEMV_IQ1_S_Q8_1_MT16,
    MUSE_K_GEMV_IQ2_S_Q8_1, MUSE_K_GEMV_IQ2_S_Q8_1_M1, MUSE_K_GEMV_IQ2_S_Q8_1_MT16,
    MUSE_K_GEMV_IQ2_XS_Q8_1, MUSE_K_GEMV_IQ2_XS_Q8_1_MT16, MUSE_K_GEMV_IQ2_XXS_Q8_1,
    MUSE_K_GEMV_IQ2_XXS_Q8_1_MT16, MUSE_K_GEMV_IQ3_S_Q8_1, MUSE_K_GEMV_IQ3_S_Q8_1_M1,
    MUSE_K_GEMV_IQ3_S_Q8_1_MT16, MUSE_K_GEMV_IQ3_XXS_Q8_1, MUSE_K_GEMV_IQ3_XXS_Q8_1_M1,
    MUSE_K_GEMV_IQ3_XXS_Q8_1_MT16, MUSE_K_GEMV_IQ4_XS_Q8_1, MUSE_K_GEMV_IQ4_XS_Q8_1_M1,
    MUSE_K_GEMV_IQ4_XS_Q8_1_MT16, MUSE_K_GEMV_Q2_0_Q8_1, MUSE_K_GEMV_Q2_0_Q8_1_MT16,
    MUSE_K_GEMV_Q2_K_Q8_1, MUSE_K_GEMV_Q2_K_Q8_1_M1, MUSE_K_GEMV_Q2_K_Q8_1_MT16,
    MUSE_K_GEMV_Q3_K_Q8_1, MUSE_K_GEMV_Q3_K_Q8_1_M1, MUSE_K_GEMV_Q3_K_Q8_1_MT16,
    MUSE_K_GEMV_Q4_K_Q8_1_M1, MUSE_K_GEMV_Q4_K_Q8_1_MT16, MUSE_K_GEMV_Q4_K_Q8_1_MT2,
    MUSE_K_GEMV_Q4_K_Q8_1_MT4, MUSE_K_GEMV_Q4_K_Q8_1_MT8, MUSE_MAX_CTA_SMEM_BYTES,
    MUSE_SM75_SMEM_CAP_BYTES,
};
use ti_muse::quants::{
    apply_rope_neox_inplace, apply_rope_norm_inplace, rmsnorm, rmsnorm_inplace, rmsnorm_no_weight,
};

use crate::bmc_dst::BmcStats;
use crate::harness::{check_close_f64, check_invariant, SimConfig, SimFailure, SimReport};

pub const SUITE: &str = "bmc_muse";

fn oracle_hybridspec_throughput(
    alpha: f64,
    beta: f64,
    cfg: &HybridSpecConfig,
    depth: usize,
) -> f64 {
    let mut expected = 1.0f64;
    let mut survival = 1.0f64;
    for k in 0..depth {
        let z = (alpha - beta * (k as f64)).clamp(-12.0, 12.0);
        let p = 1.0 / (1.0 + (-z).exp());
        survival *= p;
        expected += survival;
    }
    let cost = if depth == 0 {
        cfg.verify_cost_base
    } else {
        cfg.draft_overhead_ratio + cfg.verify_cost_base + cfg.verify_cost_per_tok * (depth as f64)
    };
    expected / cost
}

type HybridKey = (u8, usize, u32, i32, i32);

fn hybrid_state_key(ctrl: &HybridSpecController) -> HybridKey {
    let st = ctrl.stats();
    let alpha_q = (st.logit_alpha * 4.0).round() as i32;
    let beta_q = (st.logit_beta * 4.0).round() as i32;
    match ctrl.mode() {
        HybridSpecMode::DeterministicFixed { depth } => (0, depth, 0, alpha_q, beta_q),
        HybridSpecMode::Warmup {
            steps_remaining,
            depth,
        } => (1, depth, steps_remaining as u32, alpha_q, beta_q),
        HybridSpecMode::Active {
            current_depth,
            consecutive_zero_accepts,
        } => (2, current_depth, consecutive_zero_accepts, alpha_q, beta_q),
        HybridSpecMode::Cooldown {
            steps_remaining,
            probe_depth,
        } => (3, probe_depth, steps_remaining, alpha_q, beta_q),
    }
}

fn run_bmc_hybridspec() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_muse_hybridspec";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        HYBRIDSPEC_CANDIDATE_DEPTHS == [0, 3, 7, 15],
        "HYBRIDSPEC_CANDIDATE_DEPTHS aligns to power-of-two verify buckets [0, 3, 7, 15] (M in {1, 4, 8, 16})",
        || format!("depths={HYBRIDSPEC_CANDIDATE_DEPTHS:?}"),
    )?;
    checks += 1;

    let mut bad_lr = HybridSpecConfig::default();
    bad_lr.learning_rate = 0.0;
    let mut bad_batch = HybridSpecConfig::default();
    bad_batch.max_spec_batch = 0;
    let mut bad_max_d = HybridSpecConfig::default();
    bad_max_d.max_draft_tokens = 64;
    let mut bad_cost = HybridSpecConfig::default();
    bad_cost.verify_cost_base = 0.0;
    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        HybridSpecController::new(bad_lr).is_err()
            && HybridSpecController::new(bad_batch).is_err()
            && HybridSpecController::new(bad_max_d).is_err()
            && HybridSpecController::new(bad_cost).is_err(),
        "malformed HybridSpecConfig fails explicitly",
        || "expected Err on malformed HybridSpecConfig".to_string(),
    )?;
    checks += 1;

    let det_cfg = HybridSpecConfig {
        deterministic: true,
        ..Default::default()
    };
    let mut det_ctrl = HybridSpecController::new(det_cfg.clone())
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 1, "det_ctrl", e))?;
    let init_det_mode = det_ctrl.mode();
    for &(nd, na) in &[(15usize, 0usize), (15, 0), (15, 0), (15, 15), (0, 0)] {
        det_ctrl.observe_outcome(nd, na);
        transitions += 1;
        det_ctrl
            .verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "det_inv", e))?;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            det_ctrl.mode() == init_det_mode
                && det_ctrl.select_depth(32, 1) == 15
                && det_ctrl.select_depth(32, 8) == 15
                && det_ctrl.select_depth(6, 1) == 5
                && det_ctrl.select_depth(1, 1) == 0,
            "DeterministicFixed HybridSpec ignores observations and respects remaining_budget",
            || format!("mode={:?}", det_ctrl.mode()),
        )?;
        checks += 1;
    }

    let cfg = HybridSpecConfig {
        max_draft_tokens: 15,
        max_spec_batch: 2,
        deterministic: false,
        warmup_steps: 1,
        cooldown_trigger_zeros: 2,
        cooldown_steps: 1,
        learning_rate: 0.45,
        draft_overhead_ratio: 0.25,
        verify_cost_base: 1.0,
        verify_cost_per_tok: 0.06,
    };
    let init = HybridSpecController::new(cfg.clone())
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 10, "init_ctrl", e))?;
    init.verify_invariants()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 11, "init_inv", e))?;

    const OBS_ACTIONS: [(usize, usize); 7] = [
        (0, 0),
        (3, 0),
        (3, 3),
        (7, 2),
        (7, 7),
        (15, 0),
        (15, 14),
    ];
    let max_depth = if cfg!(miri) { 4usize } else { 6usize };
    let max_states = if cfg!(miri) { 160usize } else { 360usize };

    let mut visited: BTreeSet<HybridKey> = BTreeSet::new();
    let mut queue: VecDeque<(HybridSpecController, usize)> = VecDeque::new();
    visited.insert(hybrid_state_key(&init));
    queue.push_back((init, 0));

    let mut saw_warmup = false;
    let mut saw_active = false;
    let mut saw_cooldown = false;
    let mut saw_cooldown_probe_ready = false;
    let mut saw_cooldown_recovery = false;
    let mut seen_depths: BTreeSet<usize> = BTreeSet::new();

    while let Some((cur, depth)) = queue.pop_front() {
        match cur.mode() {
            HybridSpecMode::Warmup { .. } => saw_warmup = true,
            HybridSpecMode::Active { current_depth, .. } => {
                saw_active = true;
                seen_depths.insert(current_depth);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    transitions,
                    HYBRIDSPEC_CANDIDATE_DEPTHS.contains(&current_depth),
                    "Active HybridSpec depth always belongs to [0, 3, 7, 15]",
                    || format!("current_depth={current_depth}"),
                )?;
                checks += 1;
            }
            HybridSpecMode::Cooldown {
                steps_remaining, ..
            } => {
                saw_cooldown = true;
                if steps_remaining == 0 {
                    saw_cooldown_probe_ready = true;
                }
            }
            HybridSpecMode::DeterministicFixed { .. } => {}
        }

        let st = cur.stats();
        for &d in &HYBRIDSPEC_CANDIDATE_DEPTHS {
            let got_score = cur.throughput_score(d);
            let exp_score = oracle_hybridspec_throughput(st.logit_alpha, st.logit_beta, &cfg, d);
            let tol = if cfg!(miri) { 1e-5 } else { 1e-12 };
            check_close_f64(
                SUITE,
                scenario,
                0,
                transitions,
                "HybridSpec Bellman throughput_score matches pure-f64 oracle",
                got_score,
                exp_score,
                tol,
                tol,
            )?;
            checks += 1;
        }

        for &budget in &[0usize, 1, 2, 5, 16, 64] {
            for &batch in &[1usize, 2, 3] {
                let sel = cur.select_depth(budget, batch);
                let budget_cap = budget.saturating_sub(1).min(cfg.max_draft_tokens);
                let batch_ok = if batch > cfg.max_spec_batch {
                    sel == 0
                } else {
                    sel <= budget_cap
                };
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    transitions,
                    batch_ok,
                    "select_depth enforces remaining_budget and max_spec_batch bounds",
                    || format!("budget={budget} batch={batch} sel={sel}"),
                )?;
            }
        }
        checks += 1;

        if depth >= max_depth {
            continue;
        }

        let prev_cooldown = matches!(cur.mode(), HybridSpecMode::Cooldown { .. });
        for &(nd, na) in &OBS_ACTIONS {
            let mut next = cur.clone();
            next.observe_outcome(nd, na);
            transitions += 1;
            next.verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "next_inv", e))?;
            if prev_cooldown && matches!(next.mode(), HybridSpecMode::Active { .. }) {
                saw_cooldown_recovery = true;
            }
            let k = hybrid_state_key(&next);
            if visited.len() < max_states && visited.insert(k) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 24
            && saw_warmup
            && saw_active
            && saw_cooldown
            && saw_cooldown_probe_ready
            && saw_cooldown_recovery
            && seen_depths.len() >= 2,
        "BMC HybridSpec BFS covered Warmup, Active, Cooldown, probe-ready, recovery, and multi-depth Bellman adaptation",
        || {
            format!(
                "states={} warmup={saw_warmup} active={saw_active} cd={saw_cooldown} probe={saw_cooldown_probe_ready} rec={saw_cooldown_recovery} depths={seen_depths:?}",
                visited.len()
            )
        },
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: visited.len() as u64 + 1,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DfAction {
    Prefill(usize),
    BeginDraft(usize),
    CommitVerifyAllMatch,
    CommitVerifyPartial,
    CommitVerifyRejectAll,
    StepNoDraft,
    Reset,
}

const DF_ACTIONS: &[DfAction] = &[
    DfAction::Prefill(1),
    DfAction::Prefill(4),
    DfAction::BeginDraft(1),
    DfAction::BeginDraft(3),
    DfAction::CommitVerifyAllMatch,
    DfAction::CommitVerifyPartial,
    DfAction::CommitVerifyRejectAll,
    DfAction::StepNoDraft,
    DfAction::Reset,
];

fn run_bmc_dflash2_typestate_and_verify() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_muse_dflash2_typestate";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        DFlash2Controller::new(1, 8).is_err()
            && DFlash2Controller::new(65, 8).is_err()
            && DFlash2Controller::new(4, 0).is_err(),
        "DFlash2Controller rejects out-of-range block_size or zero sliding_window",
        || "expected Err on malformed DFlash2Controller::new".to_string(),
    )?;
    checks += 1;

    let init = DFlash2Controller::new(4, 6)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 1, "df_new", e))?;
    let mut visited: BTreeSet<(u8, usize, usize)> = BTreeSet::new();
    let mut queue: VecDeque<(DFlash2Controller, usize)> = VecDeque::new();
    let key_of = |c: &DFlash2Controller| -> (u8, usize, usize) {
        match c.phase() {
            DFlash2Phase::Idle => (0, 0, 0),
            DFlash2Phase::ReadyToDraft { committed_pos, .. } => (1, (*committed_pos).min(12), 0),
            DFlash2Phase::DraftPending {
                committed_pos,
                draft_tokens,
                ..
            } => (2, (*committed_pos).min(12), draft_tokens.len()),
        }
    };
    visited.insert(key_of(&init));
    queue.push_back((init, 0));

    let max_depth = if cfg!(miri) { 4usize } else { 5usize };
    let mut saw_idle = false;
    let mut saw_ready = false;
    let mut saw_pending = false;
    let mut saw_invalid_preserved = false;

    while let Some((cur, depth)) = queue.pop_front() {
        match cur.phase() {
            DFlash2Phase::Idle => saw_idle = true,
            DFlash2Phase::ReadyToDraft { .. } => saw_ready = true,
            DFlash2Phase::DraftPending { .. } => saw_pending = true,
        }
        let (s0, s1) = cur.swa_retained_range();
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            s1 == cur.committed_pos() && s1.saturating_sub(s0) <= 6,
            "DFlash2Controller swa_retained_range is bounded by sliding_window",
            || format!("range=({s0}, {s1}) pos={}", cur.committed_pos()),
        )?;
        checks += 1;

        if depth >= max_depth {
            continue;
        }
        for &act in DF_ACTIONS {
            let mut next = cur.clone();
            let before_phase = next.phase().clone();
            let before_rounds = next.total_rounds();
            let res: Result<(), String> = match act {
                DfAction::Prefill(p) => next.on_prefill_complete(p, 7),
                DfAction::BeginDraft(k) => next.begin_draft((0..k).map(|i| 10 + i as i32).collect()),
                DfAction::CommitVerifyAllMatch => {
                    let k = match next.phase() {
                        DFlash2Phase::DraftPending { draft_tokens, .. } => draft_tokens.len(),
                        _ => 2,
                    };
                    let mut tgt: Vec<i32> = (0..k).map(|i| 10 + i as i32).collect();
                    tgt.push(99);
                    next.commit_verify(&tgt).map(|_| ())
                }
                DfAction::CommitVerifyPartial => {
                    let k = match next.phase() {
                        DFlash2Phase::DraftPending { draft_tokens, .. } => draft_tokens.len(),
                        _ => 2,
                    };
                    let mut tgt: Vec<i32> = (0..k).map(|i| 10 + i as i32).collect();
                    if let Some(last) = tgt.last_mut() {
                        *last = 88;
                    }
                    tgt.push(99);
                    next.commit_verify(&tgt).map(|_| ())
                }
                DfAction::CommitVerifyRejectAll => {
                    let k = match next.phase() {
                        DFlash2Phase::DraftPending { draft_tokens, .. } => draft_tokens.len(),
                        _ => 2,
                    };
                    let tgt = vec![77i32; k + 1];
                    next.commit_verify(&tgt).map(|_| ())
                }
                DfAction::StepNoDraft => next.step_no_draft(5).map(|_| ()),
                DfAction::Reset => {
                    next.reset();
                    Ok(())
                }
            };
            transitions += 1;
            next.verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "df_inv", e))?;
            if res.is_err() {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    transitions,
                    next.phase() == &before_phase && next.total_rounds() == before_rounds,
                    "rejected DFlash2Controller typestate transition mutates zero state",
                    || format!("act={act:?}"),
                )?;
                saw_invalid_preserved = true;
            } else {
                let k = key_of(&next);
                if visited.len() < 200 && visited.insert(k) {
                    queue.push_back((next, depth + 1));
                }
            }
            checks += 1;
        }
    }

    for k in 1..=5usize {
        let oracle_seq: Vec<i32> = (0..=(k + 1)).map(|i| 100 + i as i32).collect();
        for mask in 0..(1usize << k) {
            let mut draft = Vec::with_capacity(k);
            let mut first_mismatch = k;
            for i in 0..k {
                if ((mask >> i) & 1) != 0 {
                    draft.push(oracle_seq[i]);
                } else {
                    if first_mismatch == k {
                        first_mismatch = i;
                    }
                    draft.push(oracle_seq[i] + 50);
                }
            }
            let base_pos = 17usize;
            let vr = verify_greedy_draft_block(&draft, &oracle_seq[..=k], base_pos)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "verify_greedy", e))?;
            transitions += 1;
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                vr.accepted_count == first_mismatch
                    && vr.emitted_tokens == oracle_seq[..=first_mismatch]
                    && vr.next_anchor_token == oracle_seq[first_mismatch]
                    && vr.draft_inject_count == first_mismatch + 1
                    && vr.target_committed_len == base_pos + first_mismatch + 1,
                "verify_greedy_draft_block is 100% lossless over all 2^k accept/reject masks",
                || format!("k={k} mask={mask:#b} vr={vr:?}"),
            )?;
            checks += 1;
        }
    }

    let oracle_stream = [4i32, 7, 2, 9, 1, 6, 3, 8];
    for p1 in 0..8usize {
        for p2 in 0..8usize {
            let mut emitted = Vec::new();
            let mut cursor = 0usize;
            let masks = [p1, p2];
            for &m in &masks {
                let rem = oracle_stream.len() - cursor;
                if rem == 0 {
                    break;
                }
                let k = 3usize.min(rem);
                let mut draft = Vec::with_capacity(k);
                for j in 0..k {
                    if ((m >> j) & 1) != 0 {
                        draft.push(oracle_stream[cursor + j]);
                    } else {
                        draft.push(99);
                    }
                }
                let mut tgt = Vec::with_capacity(k + 1);
                for j in 0..=k {
                    tgt.push(oracle_stream.get(cursor + j).copied().unwrap_or(0));
                }
                let vr = verify_greedy_draft_block(&draft, &tgt, cursor)
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "multi_round", e))?;
                for &et in &vr.emitted_tokens {
                    if emitted.len() < oracle_stream.len() {
                        emitted.push(et);
                    }
                }
                cursor = vr.target_committed_len.min(oracle_stream.len());
                transitions += 1;
            }
            while emitted.len() < oracle_stream.len() {
                emitted.push(oracle_stream[emitted.len()]);
            }
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                emitted == oracle_stream,
                "multi-round speculative DFlash2 decode equals base greedy stream exact",
                || format!("p1={p1} p2={p2} emitted={emitted:?}"),
            )?;
            checks += 1;
        }
    }

    let logits = [1.0f32, 3.0, f32::NAN, 3.0, -5.0, 2.5];
    let (ids, vals) = extract_top_k_candidates(&logits, 3)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "top_k", e))?;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        ids == [1, 3, 5] && vals == [3.0, 3.0, 2.5] && extract_top_k_candidates(&logits, 0).is_err(),
        "extract_top_k_candidates breaks ties deterministically by lowest id and ignores NaN",
        || format!("ids={ids:?} vals={vals:?}"),
    )?;
    checks += 1;

    let lattice = DFlash2SelectorLattice {
        block_size: 4,
        top_k: 2,
        candidates: vec![10, 11, 20, 21, 30, 31, 40, 41],
        scores: vec![
            0.0, 0.0, 0.0, 0.0,
            1.0, 4.0, 1.0, 4.0,
            5.0, 0.0, 0.1, 0.2,
            0.0, 2.0, 3.5, 1.0,
        ],
    };
    let chain_full = solve_dflash2_selector_chain(&lattice, 3, 0.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "chain_full", e))?;
    let chain_cap = solve_dflash2_selector_chain(&lattice, 1, 0.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "chain_cap", e))?;
    let chain_pmin = solve_dflash2_selector_chain(&lattice, 3, 0.85)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "chain_pmin", e))?;
    let bad_lattice = DFlash2SelectorLattice {
        block_size: 1,
        top_k: 2,
        candidates: vec![1, 2],
        scores: vec![0.0; 4],
    };
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        chain_full == [21, 31, 40]
            && chain_cap == [21]
            && chain_pmin == [21]
            && solve_dflash2_selector_chain(&bad_lattice, 3, 0.0).is_err(),
        "solve_dflash2_selector_chain follows predecessor-conditioned greedy chain and p_min cutoff",
        || format!("full={chain_full:?} cap={chain_cap:?} pmin={chain_pmin:?}"),
    )?;
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        saw_idle && saw_ready && saw_pending && saw_invalid_preserved,
        "BMC DFlash2 typestate BFS visited all 3 phases and verified invalid-transition immutability",
        || format!("idle={saw_idle} ready={saw_ready} pend={saw_pending} inv={saw_invalid_preserved}"),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MuseKvAct {
    Alloc(usize),
    Reserve(usize, usize),
    Commit(usize),
    Rollback(usize),
    Free(usize),
}

const MUSE_KV_ACTS: &[MuseKvAct] = &[
    MuseKvAct::Alloc(0),
    MuseKvAct::Alloc(1),
    MuseKvAct::Reserve(0, 2),
    MuseKvAct::Reserve(0, 4),
    MuseKvAct::Reserve(1, 3),
    MuseKvAct::Commit(0),
    MuseKvAct::Rollback(0),
    MuseKvAct::Free(0),
    MuseKvAct::Free(1),
];

fn run_bmc_swa_nope_ring_wrap() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_muse_swa_nope_ring_wrap";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    let mut mini_cfg = MuseConfig::official_30b();
    mini_cfg.n_layers = 4;
    mini_cfg.hidden_size = 64;
    mini_cfg.ffn_size = 64;
    mini_cfg.n_heads = 4;
    mini_cfg.n_kv_heads = 2;
    mini_cfg.head_dim = 16;
    mini_cfg.vocab_size = 32;
    mini_cfg.max_context = 128;
    mini_cfg.sliding_window = 4;
    mini_cfg.sliding_window_pattern = vec![true, true, true, false];

    let mut kv = MuseKvCache::new(&mini_cfg, 80)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "kv_new", e))?;
    kv.seq_len = 72;
    let ckpt = kv.checkpoint();
    kv.seq_len = 78;
    kv.rollback_to_checkpoint(&ckpt);
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        kv.seq_len == 72 && ckpt.seq_len == 72,
        "MuseKvCache checkpoint/rollback restores exact seq_len past SWA ring boundary",
        || format!("seq_len={}", kv.seq_len),
    )?;
    kv.clear();
    check_invariant(
        SUITE,
        scenario,
        0,
        2,
        kv.seq_len == 0 && MuseKvCache::new(&mini_cfg, 0).is_err(),
        "MuseKvCache clear resets seq_len and rejects max_seq_len=0",
        || format!("seq_len={}", kv.seq_len),
    )?;
    checks += 2;

    let mut df_cfg = DFlash2Config::official_muse_30b();
    df_cfg.n_layers = 2;
    df_cfg.hidden_size = 64;
    df_cfg.ffn_size = 64;
    df_cfg.n_heads = 4;
    df_cfg.n_kv_heads = 2;
    df_cfg.head_dim = 16;
    df_cfg.vocab_size = 32;
    df_cfg.sliding_window = 4;
    df_cfg.sliding_window_pattern = vec![true, true];
    df_cfg.target_layers = vec![1, 3];
    df_cfg.mask_token_id = 31;
    let mut df_kv = DFlash2KvCache::new(&df_cfg, 80)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 3, "df_kv_new", e))?;
    df_kv.seq_len = 70;
    df_kv.rollback_to(65);
    check_invariant(
        SUITE,
        scenario,
        0,
        4,
        df_kv.seq_len == 65 && DFlash2KvCache::new(&df_cfg, 0).is_err(),
        "DFlash2KvCache rollback_to and validation invariants hold",
        || format!("seq_len={}", df_kv.seq_len),
    )?;
    df_kv.clear();
    checks += 1;

    let mut df_2048 = DFlash2Controller::new(16, MUSE_DEFAULT_SWA)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 5, "df_2048", e))?;
    for &pos in &[1usize, 512, 2047, 2048, 2049, 4096, 4100] {
        df_2048
            .on_prefill_complete(pos, 1)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, pos as u64, "prefill_2048", e))?;
        let (start, end) = df_2048.swa_retained_range();
        let expected_start = pos.saturating_sub(MUSE_DEFAULT_SWA);
        check_invariant(
            SUITE,
            scenario,
            0,
            pos as u64,
            start == expected_start && end == pos && end - start <= MUSE_DEFAULT_SWA,
            "SWA-2048 retained range wraps cleanly at pos=2048 and 4096",
            || format!("pos={pos} range=({start}, {end})"),
        )?;
        transitions += 1;
        checks += 1;
    }

    let max_blocks = 4usize;
    let max_rings = 2usize;
    let swa_win = 32usize;
    let pattern = vec![true, true, true, false];
    let max_depth = if cfg!(miri) { 4usize } else { 5usize };
    let max_states = if cfg!(miri) { 64usize } else { 220usize };

    type PoolKey = (usize, usize, usize, [Option<usize>; 2]);
    let mut visited: BTreeSet<PoolKey> = BTreeSet::new();
    let mut queue: VecDeque<Vec<MuseKvAct>> = VecDeque::new();
    visited.insert((max_blocks, 0, max_rings, [None, None]));
    queue.push_back(Vec::new());

    let mut saw_rollback = false;
    let mut saw_commit = false;

    while let Some(trace) = queue.pop_front() {
        if trace.len() >= max_depth {
            continue;
        }
        for &act in MUSE_KV_ACTS {
            let mut pool = PagedKvPool::new(pattern.clone(), swa_win, KvDtype::Q8, max_blocks, max_rings);
            pool.radix.set_max_swa_cache_bytes(64);
            let mut seqs: [Option<(SeqKvState, Vec<i32>)>; 2] = [None, None];
            for &prev in &trace {
                let _ = apply_muse_kv_act(&mut pool, &mut seqs, prev);
            }
            let (changed, did_rb, did_cm) = apply_muse_kv_act(&mut pool, &mut seqs, act);
            transitions += 1;
            if did_rb {
                saw_rollback = true;
            }
            if did_cm {
                saw_commit = true;
            }
            pool.check_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "pool_inv", e))?;
            let sum_blocks =
                pool.free_dsa_blocks() + pool.active_dsa_blocks() + pool.cached_idle_dsa_blocks();
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                sum_blocks == max_blocks && pool.free_swa_rings() <= max_rings,
                "3:1 SWA/Full-NoPE PagedKvPool conserves blocks and SWA rings across all transitions",
                || format!("sum={sum_blocks} free_rings={}", pool.free_swa_rings()),
            )?;
            checks += 1;
            if changed {
                let key: PoolKey = (
                    pool.free_dsa_blocks(),
                    pool.active_dsa_blocks(),
                    pool.free_swa_rings(),
                    [
                        seqs[0].as_ref().map(|(s, _)| s.seq_len),
                        seqs[1].as_ref().map(|(s, _)| s.seq_len),
                    ],
                );
                if visited.len() < max_states && visited.insert(key) {
                    let mut next_trace = Vec::with_capacity(trace.len() + 1);
                    next_trace.extend_from_slice(&trace);
                    next_trace.push(act);
                    queue.push_back(next_trace);
                }
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 16 && saw_rollback && saw_commit,
        "BMC 3:1 SWA/Full-NoPE PagedKvPool BFS covered commit and rollback transitions",
        || format!("states={} rb={saw_rollback} cm={saw_commit}", visited.len()),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

fn apply_muse_kv_act(
    pool: &mut PagedKvPool,
    seqs: &mut [Option<(SeqKvState, Vec<i32>)>; 2],
    act: MuseKvAct,
) -> (bool, bool, bool) {
    match act {
        MuseKvAct::Alloc(slot) => {
            if seqs[slot].is_some() {
                return (false, false, false);
            }
            let prompt: Vec<i32> = (0..(KV_BLOCK_SIZE + 2))
                .map(|i| (i % 7) as i32 + 1)
                .collect();
            if let Ok((st, _)) = pool.allocate_seq(&prompt) {
                seqs[slot] = Some((st, prompt));
                (true, false, false)
            } else {
                (false, false, false)
            }
        }
        MuseKvAct::Reserve(slot, add) => {
            if let Some((ref mut st, ref mut toks)) = seqs[slot] {
                if pool.reserve_positions(st, add).is_ok() {
                    for j in 0..add {
                        toks.push(20 + j as i32);
                    }
                    return (true, false, false);
                }
            }
            (false, false, false)
        }
        MuseKvAct::Commit(slot) => {
            if let Some((ref st, ref toks)) = seqs[slot] {
                let nb = toks.len() / KV_BLOCK_SIZE;
                let snaps: Vec<(usize, Arc<Vec<u8>>)> = (0..nb)
                    .map(|bi| (bi, Arc::new(vec![bi as u8; 8])))
                    .collect();
                pool.commit_prefix(st, toks, &snaps);
                return (true, false, true);
            }
            (false, false, false)
        }
        MuseKvAct::Rollback(slot) => {
            if let Some((ref mut st, ref mut toks)) = seqs[slot] {
                if st.seq_len > 2 {
                    let target = st.seq_len - 2;
                    pool.rollback_seq(st, target);
                    toks.truncate(target);
                    return (true, true, false);
                }
            }
            (false, false, false)
        }
        MuseKvAct::Free(slot) => {
            if let Some((st, _)) = seqs[slot].take() {
                pool.free_seq(st);
                return (true, false, false);
            }
            (false, false, false)
        }
    }
}

fn run_bmc_dual_eps_softcap_numerics() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_muse_dual_eps_softcap";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    let base_vec = [1.0f32, -0.5, 0.25, -1.5, 0.75, -0.25, 1.25, -0.75];
    let w_ones = [1.0f32; 8];
    let scales = [
        0.0f32, 1e-12, 1e-6, 1e-4, 1e-3, 1e-2, 0.25, 1.0, 10.0, 1e3, 1e6,
    ];
    for &sc in &scales {
        let x: Vec<f32> = base_vec.iter().map(|&v| v * sc).collect();
        let mut out_nw = [0.0f32; 8];
        let mut out_1e5 = [0.0f32; 8];
        let mut out_1e8 = [0.0f32; 8];
        let mut out_ip = x.clone();
        rmsnorm_no_weight(&x, MUSE_DEFAULT_RMS_EPS, &mut out_nw)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "rn_nw", e))?;
        rmsnorm(&x, &w_ones, MUSE_DEFAULT_RMS_EPS, &mut out_1e5)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "rn_1e5", e))?;
        rmsnorm(&x, &w_ones, MUSE_POST_NORM_EPS, &mut out_1e8)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "rn_1e8", e))?;
        rmsnorm_inplace(&mut out_ip, &w_ones, MUSE_POST_NORM_EPS)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "rn_ip", e))?;
        transitions += 1;

        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            out_nw.iter().all(|v| v.is_finite())
                && out_1e5.iter().all(|v| v.is_finite())
                && out_1e8.iter().all(|v| v.is_finite())
                && out_1e5
                    .iter()
                    .zip(out_nw.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && out_1e8
                    .iter()
                    .zip(out_ip.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "dual-eps RMSNorm stays finite across 18 orders of magnitude and matches inplace bit-exact",
            || format!("scale={sc:e}"),
        )?;

        if (sc - 1e-3).abs() < 1e-9 {
            let rms_1e5 = (out_1e5.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 8.0).sqrt();
            let rms_1e8 = (out_1e8.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 8.0).sqrt();
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                rms_1e8 > rms_1e5 * 3.0 && (rms_1e8 - 1.0).abs() < 0.05,
                "post_norm_eps=1e-8 separates cleanly (>3x RMS) from rms_eps=1e-5 at 1e-3 scale",
                || format!("rms_1e5={rms_1e5:.4e} rms_1e8={rms_1e8:.4e}"),
            )?;
        }
        checks += 1;
    }

    let softcap_f32 = |raw: f32| -> f32 {
        let scaled = raw * MUSE_DEFAULT_LOGIT_SCALE;
        MUSE_DEFAULT_SOFTCAP * (scaled / MUSE_DEFAULT_SOFTCAP).tanh()
    };
    let xs = [
        -1e9f32, -1e4, -200.0, -50.0, -20.0, -5.0, -0.5, 0.0, 0.5, 5.0, 20.0, 50.0, 200.0, 1e4, 1e9,
    ];
    let mut prev = f32::NEG_INFINITY;
    for &x in &xs {
        let y = softcap_f32(x);
        let y_neg = softcap_f32(-x);
        transitions += 1;
        let cap_ok = if cfg!(miri) {
            y.abs() <= MUSE_DEFAULT_SOFTCAP + 1e-4
        } else {
            y.abs() <= MUSE_DEFAULT_SOFTCAP
        };
        let mono_ok = if cfg!(miri) {
            y + 1e-4 >= prev
        } else {
            y >= prev
        };
        let sym_ok = if cfg!(miri) {
            (y + y_neg).abs() <= 1e-4
        } else {
            (y + y_neg).abs() <= 1e-6
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            y.is_finite() && cap_ok && mono_ok && sym_ok,
            "Muse logit_scale + softcap=20.0 is finite, bounded in [-20, 20], odd-symmetric, and monotonic",
            || format!("x={x:e} y={y:e} prev={prev:e} y_neg={y_neg:e}"),
        )?;
        prev = y;
        checks += 1;
    }

    let rope_positions = [0usize, 1, 7, 2047, 2048, 32_768, 131_072];
    let init_norm_sq: f64 = base_vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
    for &pos in &rope_positions {
        let mut v_norm = base_vec;
        let mut v_neox = base_vec;
        apply_rope_norm_inplace(&mut v_norm, pos, MUSE_DEFAULT_ROPE_FREQ_BASE)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "rope_norm", e))?;
        apply_rope_neox_inplace(&mut v_neox, pos, MUSE_DEFAULT_ROPE_FREQ_BASE)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "rope_neox", e))?;
        transitions += 1;

        let n_sq: f64 = v_norm.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let x_sq: f64 = v_neox.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let norm_tol = if cfg!(miri) { 1e-4 } else { 1e-5 };
        check_close_f64(
            SUITE,
            scenario,
            0,
            transitions,
            "NORM RoPE preserves vector L2 norm across all context positions",
            n_sq,
            init_norm_sq,
            norm_tol,
            norm_tol,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            0,
            transitions,
            "NEOX RoPE preserves vector L2 norm across all context positions",
            x_sq,
            init_norm_sq,
            norm_tol,
            norm_tol,
        )?;
        if pos == 0 {
            #[cfg(not(miri))]
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                v_norm
                    .iter()
                    .zip(base_vec.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                    && v_neox
                        .iter()
                        .zip(base_vec.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "RoPE at pos=0 is bit-exact identity",
                || format!("norm={v_norm:?} neox={v_neox:?}"),
            )?;
            #[cfg(miri)]
            for i in 0..base_vec.len() {
                check_close_f64(
                    SUITE,
                    scenario,
                    0,
                    transitions,
                    "Miri RoPE at pos=0 is identity within 1e-5",
                    v_norm[i] as f64,
                    base_vec[i] as f64,
                    1e-5,
                    1e-5,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    0,
                    transitions,
                    "Miri NEOX RoPE at pos=0 is identity within 1e-5",
                    v_neox[i] as f64,
                    base_vec[i] as f64,
                    1e-5,
                    1e-5,
                )?;
            }
        } else {
            let diff_sq: f64 = v_norm
                .iter()
                .zip(v_neox.iter())
                .map(|(&a, &b)| {
                    let d = (a - b) as f64;
                    d * d
                })
                .sum();
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                diff_sq > 1e-6,
                "NORM interleaved RoPE differs from NEOX rotate_half RoPE at pos > 0",
                || format!("pos={pos} diff_sq={diff_sq:.3e}"),
            )?;
        }
        checks += 1;
    }

    Ok(BmcStats {
        states_explored: (scales.len() + xs.len() + rope_positions.len()) as u64,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

fn run_bmc_host_embd_policy() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_muse_host_embd_policy";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD == 1_536 * 1024 * 1024,
        "MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD equals 1536 MiB",
        || format!("threshold={MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD}"),
    )?;
    checks += 1;

    let valid_cases: [(&str, MuseTokenEmbdPolicy); 13] = [
        ("", MuseTokenEmbdPolicy::Auto),
        ("auto", MuseTokenEmbdPolicy::Auto),
        ("  AUTO ", MuseTokenEmbdPolicy::Auto),
        ("1", MuseTokenEmbdPolicy::Host),
        ("true", MuseTokenEmbdPolicy::Host),
        ("yes", MuseTokenEmbdPolicy::Host),
        ("on", MuseTokenEmbdPolicy::Host),
        ("host", MuseTokenEmbdPolicy::Host),
        ("0", MuseTokenEmbdPolicy::Gpu),
        ("false", MuseTokenEmbdPolicy::Gpu),
        ("no", MuseTokenEmbdPolicy::Gpu),
        ("off", MuseTokenEmbdPolicy::Gpu),
        ("gpu", MuseTokenEmbdPolicy::Gpu),
    ];
    for &(raw, exp) in &valid_cases {
        transitions += 1;
        let got = MuseTokenEmbdPolicy::parse(raw)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "parse_valid", e))?;
        let env_got = MuseTokenEmbdPolicy::parse_env_with(|k| {
            if k == "TI_MUSE_HOST_EMBD" {
                Some(raw.to_string())
            } else {
                None
            }
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "parse_env_valid", e))?;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            got == exp && env_got == exp,
            "MuseTokenEmbdPolicy::parse and parse_env_with decode canonical tokens",
            || format!("raw={raw:?} got={got:?} env={env_got:?} exp={exp:?}"),
        )?;
        checks += 1;
    }

    transitions += 1;
    let unset_got = MuseTokenEmbdPolicy::parse_env_with(|_| None)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "parse_env_none", e))?;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        unset_got == MuseTokenEmbdPolicy::Auto
            && MuseTokenEmbdPolicy::parse("2").is_err()
            && MuseTokenEmbdPolicy::parse("optane").is_err()
            && MuseTokenEmbdPolicy::parse("maybe").is_err()
            && MuseTokenEmbdPolicy::parse_env_with(|_| Some("bogus".to_string())).is_err(),
        "unset TI_MUSE_HOST_EMBD defaults to Auto and malformed tokens fail explicitly",
        || format!("unset={unset_got:?}"),
    )?;
    checks += 1;

    let policies = [
        MuseTokenEmbdPolicy::Auto,
        MuseTokenEmbdPolicy::Host,
        MuseTokenEmbdPolicy::Gpu,
    ];
    let dtypes = [
        GgmlType::BF16,
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q4_K,
        GgmlType::Q8_0,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
    ];
    let sizes = [
        64 * 1024 * 1024,
        MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD - 1,
        MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD,
        201_856 * 4_096 * 2,
    ];

    let mut states = 0u64;
    for &pol in &policies {
        for &ty in &dtypes {
            for &nbytes in &sizes {
                let spec = MuseTensorSpec {
                    name: "token_embd.weight".to_string(),
                    ggml_type: ty,
                    dims: vec![4_096, 201_856],
                    nbytes,
                    rows: 201_856,
                    cols: 4_096,
                };
                let exp_default = matches!(ty, GgmlType::BF16 | GgmlType::F32)
                    || nbytes >= MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD;
                for &prefer_host in &[false, true] {
                    states += 1;
                    transitions += 1;
                    let mut rt = MuseRuntimeConfig::default();
                    rt.host_stage_token_embd = prefer_host;
                    let exp_stage = match pol {
                        MuseTokenEmbdPolicy::Host => true,
                        MuseTokenEmbdPolicy::Gpu => false,
                        MuseTokenEmbdPolicy::Auto => prefer_host || exp_default,
                    };
                    let got_direct = pol.should_host_stage(ty, nbytes, prefer_host);
                    let got_rt = rt.resolve_host_stage_token_embd_with_policy(&spec, pol);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        spec.requires_host_embd_by_default() == exp_default
                            && got_direct == exp_stage
                            && got_rt == exp_stage,
                        "MuseTokenEmbdPolicy exhaustive truth table enforces BF16/F32 and >=1.5GiB Auto host staging with Host/Gpu overrides",
                        || {
                            format!(
                                "pol={pol:?} ty={ty:?} nbytes={nbytes} prefer={prefer_host} direct={got_direct} rt={got_rt} exp={exp_stage}"
                            )
                        },
                    )?;
                    checks += 1;
                }
            }
        }
    }

    let real_gsq_embd = MuseTensorSpec {
        name: "token_embd.weight".to_string(),
        ggml_type: GgmlType::BF16,
        dims: vec![4_096, 201_856],
        nbytes: 201_856 * 4_096 * 2,
        rows: 201_856,
        cols: 4_096,
    };
    let mut rt_gpu_pref = MuseRuntimeConfig::default();
    rt_gpu_pref.host_stage_token_embd = false;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        real_gsq_embd.requires_host_embd_by_default()
            && rt_gpu_pref.resolve_host_stage_token_embd_with_policy(
                &real_gsq_embd,
                MuseTokenEmbdPolicy::Auto,
            )
            && !rt_gpu_pref.resolve_host_stage_token_embd_with_policy(
                &real_gsq_embd,
                MuseTokenEmbdPolicy::Gpu,
            ),
        "real 30B GSQ-RCO BF16 token_embd auto-stages on Host (0 VRAM) unless explicitly overridden to Gpu",
        || "real GSQ-RCO BF16 host_embd check failed".to_string(),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: states + valid_cases.len() as u64 + 2,
        transitions_checked: transitions + 1,
        checks_passed: checks,
    })
}

fn run_bmc_wave_a7_ptx_kernel_table() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_muse_wave_a7_ptx_kernel_table";
    let mut checks = 0u64;

    validate_smem_caps()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "validate_smem_caps", e))?;
    let mut names: BTreeSet<&str> = BTreeSet::new();
    let mut max_smem = 0u32;
    let mut all_unique = true;
    for spec in MUSE_KERNEL_SMEM_TABLE {
        if !names.insert(spec.name) {
            all_unique = false;
        }
        let tot = spec.total_smem_bytes();
        if tot > max_smem {
            max_smem = tot;
        }
    }
    let zero_smem_gsq_gemvs: [&str; 28] = [
        MUSE_K_GEMV_IQ3_S_Q8_1_M1,
        MUSE_K_GEMV_IQ3_XXS_Q8_1_M1,
        MUSE_K_GEMV_Q3_K_Q8_1_M1,
        MUSE_K_GEMV_IQ4_XS_Q8_1_M1,
        MUSE_K_GEMV_Q2_K_Q8_1_M1,
        MUSE_K_GEMV_IQ2_S_Q8_1_M1,
        MUSE_K_GEMV_IQ3_S_Q8_1,
        MUSE_K_GEMV_IQ3_S_Q8_1_MT16,
        MUSE_K_GEMV_IQ3_XXS_Q8_1,
        MUSE_K_GEMV_IQ3_XXS_Q8_1_MT16,
        MUSE_K_GEMV_Q3_K_Q8_1,
        MUSE_K_GEMV_Q3_K_Q8_1_MT16,
        MUSE_K_GEMV_IQ4_XS_Q8_1,
        MUSE_K_GEMV_IQ4_XS_Q8_1_MT16,
        MUSE_K_GEMV_Q2_K_Q8_1,
        MUSE_K_GEMV_Q2_K_Q8_1_MT16,
        MUSE_K_GEMV_IQ2_S_Q8_1,
        MUSE_K_GEMV_IQ2_S_Q8_1_MT16,
        MUSE_K_GEMV_IQ2_XS_Q8_1,
        MUSE_K_GEMV_IQ2_XS_Q8_1_MT16,
        MUSE_K_GEMV_IQ2_XXS_Q8_1,
        MUSE_K_GEMV_IQ2_XXS_Q8_1_MT16,
        MUSE_K_GEMV_IQ1_M_Q8_1,
        MUSE_K_GEMV_IQ1_M_Q8_1_MT16,
        MUSE_K_GEMV_IQ1_S_Q8_1,
        MUSE_K_GEMV_IQ1_S_Q8_1_MT16,
        MUSE_K_GEMV_Q2_0_Q8_1,
        MUSE_K_GEMV_Q2_0_Q8_1_MT16,
    ];
    let zero_smem_q4k_gemvs: [&str; 5] = [
        MUSE_K_GEMV_Q4_K_Q8_1_M1,
        MUSE_K_GEMV_Q4_K_Q8_1_MT2,
        MUSE_K_GEMV_Q4_K_Q8_1_MT4,
        MUSE_K_GEMV_Q4_K_Q8_1_MT8,
        MUSE_K_GEMV_Q4_K_Q8_1_MT16,
    ];
    let all_gsq_present = zero_smem_gsq_gemvs.iter().all(|k| names.contains(k));
    let all_q4k_present = zero_smem_q4k_gemvs.iter().all(|k| names.contains(k));
    let all_zero_smem = MUSE_KERNEL_SMEM_TABLE
        .iter()
        .filter(|s| zero_smem_gsq_gemvs.contains(&s.name) || zero_smem_q4k_gemvs.contains(&s.name))
        .all(|s| s.total_smem_bytes() == 0);
    let no_reverted_i8tc = !names.contains("k_muse_gemm_q4_k_swiglu_q8_1_i8tc_m16")
        && !names.contains("k_muse_gemm_iq3_s_q8_1_i8tc_m16");
    let hist1024_present = MUSE_KERNEL_SMEM_TABLE
        .iter()
        .any(|s| s.name == "k_muse_logits_hist1024_s1" && s.total_smem_bytes() <= 128)
        && MUSE_KERNEL_SMEM_TABLE
            .iter()
            .any(|s| s.name == "k_muse_logits_hist1024_s2" && s.total_smem_bytes() <= 8_192);
    let lora_r32_present = MUSE_KERNEL_SMEM_TABLE
        .iter()
        .any(|s| s.name == "k_muse_lora_low_rank_add_f16_r32" && s.total_smem_bytes() <= 128)
        && MUSE_KERNEL_SMEM_TABLE
            .iter()
            .any(|s| s.name == "k_muse_lora_a_proj_f16_r32" && s.total_smem_bytes() <= 128)
        && MUSE_KERNEL_SMEM_TABLE
            .iter()
            .any(|s| s.name == "k_muse_lora_b_add_f16_r32" && s.total_smem_bytes() <= 1_056);
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        MUSE_KERNEL_SMEM_TABLE.len() == 124
            && all_unique
            && max_smem <= MUSE_MAX_CTA_SMEM_BYTES
            && MUSE_MAX_CTA_SMEM_BYTES <= MUSE_SM75_SMEM_CAP_BYTES
            && all_gsq_present
            && all_q4k_present
            && all_zero_smem
            && no_reverted_i8tc
            && hist1024_present
            && lora_r32_present,
        "MUSE_KERNEL_SMEM_TABLE registers all 124 unique sm_75 kernels (28 zero-SMEM GSQ-RCO GEMVs + 5 zero-SMEM Q4_K GEMVs + 2 HD-04 hist1024 + 1-stage & 2-stage r32 LoRA) within <=14,336 B SMEM cap",
        || {
            format!(
                "len={} unique={all_unique} max_smem={max_smem} gsq={all_gsq_present} q4k={all_q4k_present} zero_smem={all_zero_smem} no_i8tc={no_reverted_i8tc} hist1024={hist1024_present} lora_r32={lora_r32_present}",
                MUSE_KERNEL_SMEM_TABLE.len()
            )
        },
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: MUSE_KERNEL_SMEM_TABLE.len() as u64,
        transitions_checked: 1,
        checks_passed: checks,
    })
}

pub fn run_bmc_muse() -> Result<BmcStats, SimFailure> {
    let s1 = run_bmc_hybridspec()?;
    let s2 = run_bmc_dflash2_typestate_and_verify()?;
    let s3 = run_bmc_swa_nope_ring_wrap()?;
    let s4 = run_bmc_dual_eps_softcap_numerics()?;
    let s5 = run_bmc_host_embd_policy()?;
    let s6 = run_bmc_wave_a7_ptx_kernel_table()?;
    Ok(BmcStats {
        states_explored: s1.states_explored
            + s2.states_explored
            + s3.states_explored
            + s4.states_explored
            + s5.states_explored
            + s6.states_explored,
        transitions_checked: s1.transitions_checked
            + s2.transitions_checked
            + s3.transitions_checked
            + s4.transitions_checked
            + s5.transitions_checked
            + s6.transitions_checked,
        checks_passed: s1.checks_passed
            + s2.checks_passed
            + s3.checks_passed
            + s4.checks_passed
            + s5.checks_passed
            + s6.checks_passed,
    })
}

pub fn run(_cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let stats = run_bmc_muse()?;
    report.seeds_run = 1;
    report.ticks_total = stats.transitions_checked;
    report.checks_passed = stats.checks_passed;
    Ok(report)
}
