use std::collections::{BTreeSet, VecDeque};

use ti_glm53::config::GLM53_FLASH_KDA_GATE_LOWER_BOUND;
use ti_glm53::kda::{kda_step_layer, KdaLayerWeights, KdaModelSnapshot, KdaModelState};
use ti_glm53::mla_dsa::{IndexerHandoff, KpoolIndexerCache};
use ti_glm53::mtp::{Glm53MtpSession, Glm53MtpState};
use ti_glm53::repack_r4::R4Matrix;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState};
use ti_moe::suffix::SuffixDraftConfig;

use crate::bmc_dst::BmcStats;
use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub const SUITE: &str = "bmc_glm53";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KpoolAction {
    Push(u8),
    Rollback(usize),
    Query(bool),
    Reset,
}

const KPOOL_ACTIONS: &[KpoolAction] = &[
    KpoolAction::Push(0),
    KpoolAction::Push(1),
    KpoolAction::Rollback(0),
    KpoolAction::Rollback(2),
    KpoolAction::Rollback(4),
    KpoolAction::Query(true),
    KpoolAction::Query(false),
    KpoolAction::Reset,
];

const KPOOL_MAX_LEN: usize = 6;
const KPOOL_MAX_DEPTH: usize = 6;
const KPOOL_MAX_STATES: usize = 600;

fn run_bmc_kpool_tail_rollback() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_glm53_kpool_tail_rollback";
    let hd = 2usize;
    let kpool = 4usize;
    let ape = [0.1f32, -0.2, 0.3, 0.05, -0.15, 0.25, 0.2, -0.1];
    let q_idx = [0.6f32, -0.3, -0.2, 0.8];
    let wp = [1.0f32, 0.7f32];
    let token_bank: [([f32; 2], [f32; 2]); 2] = [
        ([0.5, -0.4], [0.2, 0.3]),
        ([-0.3, 0.7], [-0.1, 0.4]),
    ];

    let mut stats = BmcStats::default();
    let mut visited: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut queue: VecDeque<(Vec<u8>, KpoolIndexerCache, usize)> = VecDeque::new();

    let init_cache = KpoolIndexerCache::new(hd, kpool)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "KpoolIndexerCache::new", e))?;
    visited.insert(Vec::new());
    queue.push_back((Vec::new(), init_cache, 0));

    let mut step = 0u64;
    while let Some((hist, cache, depth)) = queue.pop_front() {
        stats.states_explored += 1;
        if depth >= KPOOL_MAX_DEPTH {
            continue;
        }
        for &act in KPOOL_ACTIONS {
            step += 1;
            stats.transitions_checked += 1;
            let mut next_hist = hist.clone();
            let mut next_cache = cache.clone();

            match act {
                KpoolAction::Push(tid) => {
                    if next_hist.len() >= KPOOL_MAX_LEN {
                        continue;
                    }
                    let (k, g) = token_bank[tid as usize];
                    next_cache
                        .push_token(&k, &g, &ape)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "push_token", e))?;
                    next_hist.push(tid);
                }
                KpoolAction::Rollback(cut) => {
                    let target = cut.min(next_hist.len());
                    next_cache.rollback(target);
                    next_hist.truncate(target);
                }
                KpoolAction::Query(select_tail) => {
                    let sel = next_cache
                        .select_positions(&q_idx, &wp, 2, 4, select_tail)
                        .map_err(|e| {
                            SimFailure::new(SUITE, scenario, 0, step, "select_positions", e)
                        })?;
                    let n_pools = next_cache.num_pools();
                    let expected_pool_toks = n_pools.min(1) * kpool;
                    let expected_tail = if select_tail {
                        next_cache.tail_len()
                    } else {
                        0
                    };
                    let sorted_unique = sel.windows(2).all(|w| w[0] < w[1]);
                    let in_bounds = sel.iter().all(|&p| p < next_cache.seq_len);
                    let tail_start = n_pools * kpool;
                    let tail_ok = if select_tail {
                        (tail_start..next_cache.seq_len).all(|p| sel.binary_search(&p).is_ok())
                    } else {
                        (tail_start..next_cache.seq_len).all(|p| sel.binary_search(&p).is_err())
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        sorted_unique
                            && in_bounds
                            && tail_ok
                            && sel.len() == expected_pool_toks + expected_tail,
                        "kpool=4 selection is sorted, unique, bounded, and respects select_tail",
                        || format!("sel={sel:?} len={} tail={select_tail}", next_cache.seq_len),
                    )?;
                    stats.checks_passed += 1;
                }
                KpoolAction::Reset => {
                    next_cache.reset();
                    next_hist.clear();
                }
            }

            next_cache
                .verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "verify_invariants", e))?;
            let mut fresh = KpoolIndexerCache::new(hd, kpool).unwrap();
            for &tid in &next_hist {
                let (k, g) = token_bank[tid as usize];
                fresh.push_token(&k, &g, &ape).unwrap();
            }
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                next_cache == fresh
                    && next_cache.num_pools() == next_hist.len() / kpool
                    && next_cache.tail_len() == next_hist.len() % kpool,
                "kpool=4 state after arbitrary push/rollback matches fresh prefix bit-for-bit",
                || format!("hist={next_hist:?} len={}", next_cache.seq_len),
            )?;
            stats.checks_passed += 1;

            if visited.len() < KPOOL_MAX_STATES && visited.insert(next_hist.clone()) {
                queue.push_back((next_hist, next_cache, depth + 1));
            }
        }
    }

    Ok(stats)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtpBmcAction {
    StepTrunk(u8),
    Propose(usize),
    Commit(usize),
    Reset,
}

const MTP_ACTIONS: &[MtpBmcAction] = &[
    MtpBmcAction::StepTrunk(0),
    MtpBmcAction::StepTrunk(1),
    MtpBmcAction::Propose(1),
    MtpBmcAction::Propose(2),
    MtpBmcAction::Propose(3),
    MtpBmcAction::Commit(0),
    MtpBmcAction::Commit(1),
    MtpBmcAction::Commit(2),
    MtpBmcAction::Commit(3),
    MtpBmcAction::Reset,
];

const MTP_MAX_DEPTH: usize = 6;
const MTP_MAX_STATES: usize = 500;

fn make_bmc_kda_weights() -> KdaLayerWeights {
    let m22 = |v: [f32; 4]| R4Matrix::from_f32_slice(&v, 2, 2).unwrap();
    let m12 = |v: [f32; 2]| R4Matrix::from_f32_slice(&v, 1, 2).unwrap();
    KdaLayerWeights {
        n_embd: 2,
        n_heads: 1,
        head_dim: 2,
        d_conv: 4,
        w_q: m22([0.3, -0.1, 0.2, 0.4]),
        w_k: m22([-0.2, 0.3, 0.4, -0.1]),
        w_v: m22([0.25, 0.15, -0.2, 0.35]),
        w_o: m22([0.4, -0.2, 0.1, 0.3]),
        conv_q: vec![0.2, 0.25, 0.3, 0.25, 0.15, 0.2, 0.35, 0.3],
        conv_k: vec![0.25, 0.25, 0.25, 0.25, 0.3, 0.2, 0.2, 0.3],
        conv_v: vec![0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1],
        w_f_a: m22([0.2, 0.1, -0.1, 0.3]),
        w_f_b: m22([0.3, -0.2, 0.1, 0.2]),
        dt_bias: vec![0.05, -0.05],
        ssm_a: vec![-0.8],
        w_beta: m12([0.2, -0.1]),
        w_g_a: m22([0.1, 0.2, -0.15, 0.25]),
        w_g_b: m22([0.2, -0.1, 0.15, 0.3]),
        o_norm: vec![1.0, 1.0],
    }
}

struct MtpBmcWorld {
    kv: PagedKvPool,
    seq: SeqKvState,
    kda: KdaModelState,
    mtp: Glm53MtpSession,
    pending_snap: Option<KdaModelSnapshot>,
    trunk_hist: Vec<u8>,
}

impl MtpBmcWorld {
    fn new() -> Self {
        let mut kv = PagedKvPool::new(vec![false], 16, KvDtype::Q8, 2, 1);
        let (seq, _) = kv.allocate_seq(&[]).unwrap();
        let kda = KdaModelState::new(1, 1, 2, 4).unwrap();
        let mtp = Glm53MtpSession::new(3, false, SuffixDraftConfig::default()).unwrap();
        Self {
            kv,
            seq,
            kda,
            mtp,
            pending_snap: None,
            trunk_hist: Vec::new(),
        }
    }

    fn key(&self) -> (usize, usize, Option<(usize, usize)>, Vec<u8>) {
        let pending = match self.mtp.state() {
            Glm53MtpState::Idle => None,
            Glm53MtpState::Pending {
                start_pos,
                draft_len,
            } => Some((start_pos, draft_len)),
        };
        (
            self.seq.seq_len,
            self.kda.layers[0].tokens_seen,
            pending,
            self.trunk_hist.clone(),
        )
    }

    fn clone_world(&self, kw: &KdaLayerWeights, bank: &[[f32; 2]; 2]) -> Self {
        let mut w = Self::new();
        let mut out = [0.0f32; 2];
        for &tid in &self.trunk_hist {
            let _ = w.kv.reserve_positions(&mut w.seq, 1);
            let _ = kda_step_layer(
                kw,
                &mut w.kda.layers[0],
                &bank[tid as usize],
                1e-5,
                GLM53_FLASH_KDA_GATE_LOWER_BOUND,
                &mut out,
            );
            w.trunk_hist.push(tid);
        }
        if let Glm53MtpState::Pending { draft_len, .. } = self.mtp.state() {
            let snap = w
                .mtp
                .propose(&mut w.kv, &mut w.seq, Some(&w.kda), draft_len)
                .unwrap();
            w.pending_snap = snap;
            w.kda = self.kda.clone();
        }
        w
    }
}

fn run_bmc_kda_mtp_rollback() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_glm53_kda_mtp_rollback";
    let kw = make_bmc_kda_weights();
    let bank: [[f32; 2]; 2] = [[0.4, -0.3], [-0.2, 0.5]];
    let mut out = [0.0f32; 2];

    let mut stats = BmcStats::default();
    let mut visited: BTreeSet<(usize, usize, Option<(usize, usize)>, Vec<u8>)> = BTreeSet::new();
    let mut queue: VecDeque<(MtpBmcWorld, usize)> = VecDeque::new();

    let init = MtpBmcWorld::new();
    visited.insert(init.key());
    queue.push_back((init, 0));

    let mut step = 0u64;
    while let Some((world, depth)) = queue.pop_front() {
        stats.states_explored += 1;
        if depth >= MTP_MAX_DEPTH {
            continue;
        }
        for &act in MTP_ACTIONS {
            step += 1;
            stats.transitions_checked += 1;
            let mut next = world.clone_world(&kw, &bank);

            match act {
                MtpBmcAction::StepTrunk(tid) => {
                    if next.mtp.state() != Glm53MtpState::Idle || next.trunk_hist.len() >= 6 {
                        continue;
                    }
                    let _ = next.kv.reserve_positions(&mut next.seq, 1);
                    kda_step_layer(
                        &kw,
                        &mut next.kda.layers[0],
                        &bank[tid as usize],
                        1e-5,
                        GLM53_FLASH_KDA_GATE_LOWER_BOUND,
                        &mut out,
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "kda_step_layer", e))?;
                    next.trunk_hist.push(tid);
                }
                MtpBmcAction::Propose(k) => {
                    let was_idle = next.mtp.state() == Glm53MtpState::Idle;
                    let pre_seq = next.seq.seq_len;
                    let res = next.mtp.propose(&mut next.kv, &mut next.seq, Some(&next.kda), k);
                    if !was_idle {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            res.is_err() && next.seq.seq_len == pre_seq,
                            "overlapping propose while Pending is rejected without mutating KV",
                            || format!("res={res:?}"),
                        )?;
                        stats.checks_passed += 1;
                        continue;
                    }
                    match res {
                        Ok(snap) => {
                            next.pending_snap = snap;
                            for _ in 0..k {
                                kda_step_layer(
                                    &kw,
                                    &mut next.kda.layers[0],
                                    &bank[1],
                                    1e-5,
                                    GLM53_FLASH_KDA_GATE_LOWER_BOUND,
                                    &mut out,
                                )
                                .unwrap();
                            }
                        }
                        Err(_) => {
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                step,
                                next.mtp.state() == Glm53MtpState::Idle
                                    && next.seq.seq_len == pre_seq,
                                "failed propose (KV OOM) preserves Idle state and seq_len",
                                || format!("seq_len={} pre={pre_seq}", next.seq.seq_len),
                            )?;
                            stats.checks_passed += 1;
                            continue;
                        }
                    }
                }
                MtpBmcAction::Commit(acc) => {
                    let pre_state = next.mtp.state();
                    let snap_copy = next.pending_snap.clone();
                    let res = next.mtp.commit_or_rollback(
                        &mut next.kv,
                        &mut next.seq,
                        Some(&mut next.kda),
                        snap_copy.as_ref(),
                        acc,
                    );
                    match pre_state {
                        Glm53MtpState::Idle => {
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                step,
                                res.is_err(),
                                "commit_or_rollback while Idle is rejected",
                                || format!("res={res:?}"),
                            )?;
                            stats.checks_passed += 1;
                            continue;
                        }
                        Glm53MtpState::Pending {
                            start_pos,
                            draft_len,
                        } => {
                            if acc > draft_len {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    0,
                                    step,
                                    res.is_err() && next.mtp.state() == pre_state,
                                    "commit_or_rollback rejects accepted > draft_len cleanly",
                                    || format!("acc={acc} draft_len={draft_len}"),
                                )?;
                                stats.checks_passed += 1;
                                continue;
                            }
                            let new_len = res.map_err(|e| {
                                SimFailure::new(SUITE, scenario, 0, step, "commit_or_rollback", e)
                            })?;
                            if acc == 0 {
                                let mut fresh_kda = KdaModelState::new(1, 1, 2, 4).unwrap();
                                for &tid in &next.trunk_hist {
                                    kda_step_layer(
                                        &kw,
                                        &mut fresh_kda.layers[0],
                                        &bank[tid as usize],
                                        1e-5,
                                        GLM53_FLASH_KDA_GATE_LOWER_BOUND,
                                        &mut out,
                                    )
                                    .unwrap();
                                }
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    0,
                                    step,
                                    next.kda == fresh_kda && new_len == start_pos,
                                    "0-accept rollback restores exact KDA conv+S state and start_pos",
                                    || format!("new_len={new_len} start_pos={start_pos}"),
                                )?;
                            } else {
                                for _ in 0..acc {
                                    next.trunk_hist.push(1);
                                }
                                let mut synced_kda = KdaModelState::new(1, 1, 2, 4).unwrap();
                                for &tid in &next.trunk_hist {
                                    kda_step_layer(
                                        &kw,
                                        &mut synced_kda.layers[0],
                                        &bank[tid as usize],
                                        1e-5,
                                        GLM53_FLASH_KDA_GATE_LOWER_BOUND,
                                        &mut out,
                                    )
                                    .unwrap();
                                }
                                next.kda = synced_kda;
                            }
                            next.pending_snap = None;
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                step,
                                next.mtp.state() == Glm53MtpState::Idle
                                    && next.seq.seq_len == start_pos + acc,
                                "commit_or_rollback transitions back to Idle with exact seq_len",
                                || format!("seq_len={} exp={}", next.seq.seq_len, start_pos + acc),
                            )?;
                            stats.checks_passed += 1;
                        }
                    }
                }
                MtpBmcAction::Reset => {
                    next.kv.rollback_seq(&mut next.seq, 0);
                    next.kda.reset();
                    next.mtp.reset();
                    next.pending_snap = None;
                    next.trunk_hist.clear();
                }
            }

            next.kv
                .check_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "PagedKvPool invariants", e))?;
            next.mtp
                .verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "MtpSession invariants", e))?;
            stats.checks_passed += 1;

            let k = next.key();
            if visited.len() < MTP_MAX_STATES && visited.insert(k) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    Ok(stats)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandoffAction {
    RunLayer(usize),
    RunMtp(usize),
    ResetStep,
}

const HANDOFF_IS_FULL: [bool; 6] = [true, true, false, false, true, false];
const HANDOFF_ACTIONS: &[HandoffAction] = &[
    HandoffAction::RunLayer(0),
    HandoffAction::RunLayer(1),
    HandoffAction::RunLayer(2),
    HandoffAction::RunLayer(3),
    HandoffAction::RunLayer(4),
    HandoffAction::RunLayer(5),
    HandoffAction::RunMtp(0),
    HandoffAction::RunMtp(1),
    HandoffAction::RunMtp(5),
    HandoffAction::RunMtp(10),
    HandoffAction::RunMtp(16),
    HandoffAction::ResetStep,
];

fn handoff_sel_for_layer(il: usize) -> Vec<usize> {
    if il == 4 {
        vec![8, 12]
    } else {
        vec![0, il + 1, il + 10]
    }
}

fn run_bmc_indexer_handoff() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_glm53_indexer_handoff";
    let mut stats = BmcStats::default();
    let mut visited: BTreeSet<Option<usize>> = BTreeSet::new();
    let mut queue: VecDeque<(IndexerHandoff, Option<usize>, usize)> = VecDeque::new();

    visited.insert(None);
    queue.push_back((IndexerHandoff::new(), None, 0));

    let mut step = 0u64;
    while let Some((handoff, last_full, depth)) = queue.pop_front() {
        stats.states_explored += 1;
        if depth >= 6 {
            continue;
        }
        for &act in HANDOFF_ACTIONS {
            step += 1;
            stats.transitions_checked += 1;
            let mut next_h = handoff.clone();
            let mut next_full = last_full;

            match act {
                HandoffAction::RunLayer(il) => {
                    if HANDOFF_IS_FULL[il] {
                        let sel = handoff_sel_for_layer(il);
                        next_h.record_full(il, sel);
                        next_full = Some(il);
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            next_h.source_layer() == Some(il),
                            "full indexer records source_layer cleanly",
                            || format!("il={il} src={:?}", next_h.source_layer()),
                        )?;
                    } else {
                        let res = next_h.reuse_shared(il);
                        match last_full {
                            None => {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    0,
                                    step,
                                    res.is_err() && next_h.source_layer().is_none(),
                                    "shared indexer before any full layer is always rejected",
                                    || format!("il={il} res={res:?}"),
                                )?;
                            }
                            Some(src) => {
                                let expected = handoff_sel_for_layer(src);
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    0,
                                    step,
                                    res.as_deref() == Ok(expected.as_slice())
                                        && next_h.source_layer() == Some(src),
                                    "shared indexer inherits exact selection of latest full layer",
                                    || format!("il={il} src={src} res={res:?}"),
                                )?;
                            }
                        }
                    }
                    stats.checks_passed += 1;
                }
                HandoffAction::RunMtp(kv_seq_len) => {
                    let got = next_h.reuse_mtp_or_dense(78, kv_seq_len);
                    let expected: Vec<usize> = match last_full {
                        None => (0..kv_seq_len).collect(),
                        Some(src) => {
                            let filtered: Vec<usize> = handoff_sel_for_layer(src)
                                .into_iter()
                                .filter(|&p| p < kv_seq_len)
                                .collect();
                            if filtered.is_empty() && kv_seq_len > 0 {
                                (0..kv_seq_len).collect()
                            } else {
                                filtered
                            }
                        }
                    };
                    let in_bounds = got.iter().all(|&p| p < kv_seq_len);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        got == expected && in_bounds && next_h.source_layer() == last_full,
                        "MTP reuse_mtp_or_dense filters to < kv_seq_len or falls back to dense 0..kv_seq_len without mutating source_layer",
                        || {
                            format!(
                                "kv_seq_len={kv_seq_len} last_full={last_full:?} got={got:?} exp={expected:?}"
                            )
                        },
                    )?;
                    stats.checks_passed += 1;
                }
                HandoffAction::ResetStep => {
                    next_h.reset();
                    next_full = None;
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        next_h.source_layer().is_none(),
                        "ResetStep clears IndexerHandoff to Empty",
                        || format!("src={:?}", next_h.source_layer()),
                    )?;
                    stats.checks_passed += 1;
                }
            }

            if visited.insert(next_full) {
                queue.push_back((next_h, next_full, depth + 1));
            }
        }
    }

    Ok(stats)
}

pub fn run_bmc_glm53() -> Result<BmcStats, SimFailure> {
    let s1 = run_bmc_kpool_tail_rollback()?;
    let s2 = run_bmc_kda_mtp_rollback()?;
    let s3 = run_bmc_indexer_handoff()?;
    Ok(BmcStats {
        states_explored: s1.states_explored + s2.states_explored + s3.states_explored,
        transitions_checked: s1.transitions_checked + s2.transitions_checked + s3.transitions_checked,
        checks_passed: s1.checks_passed + s2.checks_passed + s3.checks_passed,
    })
}

pub fn run(_cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let stats = run_bmc_glm53()?;
    let mut rep = SimReport::new(SUITE);
    rep.seeds_run = 1;
    rep.ticks_total = stats.transitions_checked;
    rep.checks_passed = stats.checks_passed;
    Ok(rep)
}
