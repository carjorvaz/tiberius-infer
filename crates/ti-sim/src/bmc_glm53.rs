use std::collections::{BTreeSet, VecDeque};

use ti_glm53::config::GLM53_FLASH_KDA_GATE_LOWER_BOUND;
use ti_glm53::exl3_loader::Exlr8PlacementTier;
use ti_glm53::gpu_runtime::imc_sched::{
    ImcScheduleConfig, ImcScheduler, PrefetchSlotState, ProMoEPrefetcher,
    IMC_BURST_PMEM0_THREADS, IMC_BURST_POOL_THREADS, IMC_CONCURRENT_DDR_THREADS,
    IMC_CONCURRENT_PMEM0_THREADS, IMC_CONCURRENT_POOL_THREADS, TIBERIUS_CONCURRENT_ETA_X1000,
};
use ti_glm53::gpu_runtime::spec_mtp::{
    Glm53DraftSource, Glm53SpecConfig, Glm53SpecGovernor, SpecVerifyPhase,
};
use ti_glm53::kda::{kda_step_layer, KdaLayerWeights, KdaModelSnapshot, KdaModelState};
use ti_glm53::mla_dsa::{FullIndexerCache, IndexerHandoff, KpoolIndexerCache};
use ti_glm53::mtp::{Glm53MtpSession, Glm53MtpState};
use ti_glm53::repack_r4::R4Matrix;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState};
use ti_moe::dax_throttle::{DaxStepDecision, DaxThrottleMode};
use ti_moe::suffix::{SuffixDraftConfig, SuffixDraftPlan};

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

fn run_bmc_imc_scheduler() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_glm53_imc_scheduler";
    let mut stats = BmcStats::default();
    let mut step = 0u64;

    let ddr_vals = [0u16, 1, 8, 12];
    let pool_vals = [0u16, 1, 3, 6, 8, 10];
    let pmem0_vals = [0u16, 1, 2, 4];
    let cold_caps = [0u16, 1, 2, 4, 8, 10, 12];
    let modes = [
        DaxThrottleMode::Nominal,
        DaxThrottleMode::BandwidthPaced,
        DaxThrottleMode::ThermalThrottled,
        DaxThrottleMode::ThermalHalt,
    ];

    for five_dimm in [false, true] {
        let mut cfg = ImcScheduleConfig::tiberius_calibrated();
        cfg.five_dimm_enabled = five_dimm;
        let mut sched = ImcScheduler::new(cfg)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ImcScheduler::new", e))?;
        for &mode in &modes {
            for &cap in &cold_caps {
                let dax = DaxStepDecision {
                    mode,
                    allowed_cold_experts: cap,
                    allow_bg_repack: mode == DaxThrottleMode::Nominal,
                    pace_delay_us: 0,
                    window_read_mb_per_s: 0,
                };
                for &pd in &ddr_vals {
                    for &pp in &pool_vals {
                        for &pq in &pmem0_vals {
                            step += 1;
                            stats.states_explored += 1;
                            stats.transitions_checked += 1;
                            let plan = sched.plan(pd, pp, pq, dax);
                            sched.verify_plan_invariants(plan, pd, dax).map_err(|e| {
                                SimFailure::new(SUITE, scenario, 0, step, "verify_plan_invariants", e)
                            })?;
                            let calibrated_ok = if five_dimm && mode == DaxThrottleMode::Nominal {
                                let burst_both_cap =
                                    IMC_BURST_POOL_THREADS.saturating_add(IMC_BURST_PMEM0_THREADS);
                                if cap >= 8 && pd == 8 && pp >= 3 && pq >= 1 {
                                    IMC_BURST_POOL_THREADS == 10
                                        && IMC_BURST_PMEM0_THREADS == 2
                                        && plan.ddr_workers == IMC_CONCURRENT_DDR_THREADS
                                        && plan.pool_workers == IMC_CONCURRENT_POOL_THREADS
                                        && plan.pmem0_workers == IMC_CONCURRENT_PMEM0_THREADS
                                        && !plan.burst_mode
                                        && plan.predicted_eta_x1000 == TIBERIUS_CONCURRENT_ETA_X1000
                                } else if cap >= burst_both_cap
                                    && pd == 0
                                    && pp >= IMC_BURST_POOL_THREADS
                                    && pq >= IMC_BURST_PMEM0_THREADS
                                {
                                    plan.ddr_workers == 0
                                        && plan.pool_workers == IMC_BURST_POOL_THREADS
                                        && plan.pmem0_workers == IMC_BURST_PMEM0_THREADS
                                        && plan.burst_mode
                                } else if cap == 10 && pd == 0 && pp == 10 && pq == 0 {
                                    plan.ddr_workers == 0
                                        && plan.pool_workers == IMC_BURST_POOL_THREADS
                                        && plan.pmem0_workers == 0
                                        && plan.burst_mode
                                } else {
                                    true
                                }
                            } else {
                                true
                            };
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                step,
                                calibrated_ok,
                                "ImcScheduler hits exact live-calibrated (8,3,1) concurrent, (10,2) burst, and 1-wave 10-pool burst points",
                                || format!("five={five_dimm} cap={cap} pd={pd} pp={pp} pq={pq} plan={plan:?}"),
                            )?;
                            stats.checks_passed += 1;
                        }
                    }
                }
            }
        }
    }

    let mut tight = ImcScheduleConfig::tiberius_calibrated();
    tight.total_workers = 4;
    tight.concurrent_ddr_max = 4;
    tight.concurrent_pool_max = 3;
    tight.concurrent_pmem0_max = 1;
    tight.burst_pool_max = 3;
    tight.burst_pmem0_max = 1;
    let tight_sched = ImcScheduler::new(tight)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 1, "tight ImcScheduler::new", e))?;
    let nom = DaxStepDecision {
        mode: DaxThrottleMode::Nominal,
        allowed_cold_experts: 8,
        allow_bg_repack: true,
        pace_delay_us: 0,
        window_read_mb_per_s: 0,
    };
    let tight_plan = ImcScheduler::plan_pure(tight, 2, 3, 1, nom);
    tight_sched
        .verify_plan_invariants(tight_plan, 2, nom)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step + 2, "tight DDR non-starvation", e))?;
    check_invariant(
        SUITE,
        scenario,
        0,
        step + 2,
        tight_plan.ddr_workers >= 1 && tight_plan.total_assigned() <= 4,
        "ImcScheduler never starves Zone-A DDR4 even when concurrent optane caps equal total_workers",
        || format!("tight_plan={tight_plan:?}"),
    )?;
    stats.checks_passed += 1;

    Ok(stats)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromoeAction {
    BeginLayer(usize, bool),
    PreemptFuture(usize),
    Issue(usize, usize, Exlr8PlacementTier, bool),
    Complete(usize, bool),
    Consume(usize, usize),
    Reset,
}

const PROMOE_ACTIONS: &[PromoeAction] = &[
    PromoeAction::BeginLayer(1, true),
    PromoeAction::BeginLayer(2, true),
    PromoeAction::BeginLayer(2, false),
    PromoeAction::PreemptFuture(1),
    PromoeAction::Issue(2, 0, Exlr8PlacementTier::OptanePool, true),
    PromoeAction::Issue(2, 1, Exlr8PlacementTier::OptanePmem0, true),
    PromoeAction::Issue(3, 0, Exlr8PlacementTier::OptanePool, true),
    PromoeAction::Issue(2, 0, Exlr8PlacementTier::ZoneA, true),
    PromoeAction::Issue(2, 1, Exlr8PlacementTier::OptanePool, false),
    PromoeAction::Complete(0, true),
    PromoeAction::Complete(1, true),
    PromoeAction::Complete(0, false),
    PromoeAction::Consume(2, 0),
    PromoeAction::Consume(2, 1),
    PromoeAction::Reset,
];

fn promoe_state_key(p: &ProMoEPrefetcher) -> (usize, Vec<(u8, usize, usize)>) {
    let slots = p
        .slots()
        .iter()
        .map(|s| match *s {
            PrefetchSlotState::Idle => (0u8, 0, 0),
            PrefetchSlotState::Prefetching {
                layer, expert_id, ..
            } => (1u8, layer, expert_id),
            PrefetchSlotState::Ready {
                layer, expert_id, ..
            } => (2u8, layer, expert_id),
            PrefetchSlotState::Preempted {
                layer, expert_id, ..
            } => (3u8, layer, expert_id),
        })
        .collect();
    (p.active_layer(), slots)
}

fn run_bmc_promoe_prefetcher() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_glm53_promoe_prefetcher";
    let mut stats = BmcStats::default();
    let max_states = 300usize;
    let max_depth = 5usize;

    let init = ProMoEPrefetcher::new(3)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "ProMoEPrefetcher::new", e))?;
    let mut visited: BTreeSet<(usize, Vec<(u8, usize, usize)>)> = BTreeSet::new();
    let mut queue: VecDeque<(ProMoEPrefetcher, usize)> = VecDeque::new();
    visited.insert(promoe_state_key(&init));
    queue.push_back((init, 0));

    let nom = DaxStepDecision {
        mode: DaxThrottleMode::Nominal,
        allowed_cold_experts: 8,
        allow_bg_repack: true,
        pace_delay_us: 0,
        window_read_mb_per_s: 0,
    };
    let thr = DaxStepDecision {
        mode: DaxThrottleMode::ThermalThrottled,
        allowed_cold_experts: 2,
        allow_bg_repack: false,
        pace_delay_us: 100,
        window_read_mb_per_s: 9000,
    };

    let mut step = 0u64;
    while let Some((pf, depth)) = queue.pop_front() {
        stats.states_explored += 1;
        if depth >= max_depth {
            continue;
        }
        for &act in PROMOE_ACTIONS {
            step += 1;
            stats.transitions_checked += 1;
            let mut next = pf.clone();
            match act {
                PromoeAction::BeginLayer(layer, is_nom) => {
                    let dax = if is_nom { nom } else { thr };
                    let _ = next.begin_layer(layer, dax);
                    let no_past_ready = next.slots().iter().all(|s| match *s {
                        PrefetchSlotState::Ready { layer: sl, .. } => sl >= layer,
                        PrefetchSlotState::Prefetching { layer: sl, .. } => {
                            sl >= layer && (is_nom || sl == layer)
                        }
                        _ => true,
                    });
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        no_past_ready,
                        "begin_layer drops past Ready slots and cancels past/non-nominal future Prefetching slots",
                        || format!("layer={layer} is_nom={is_nom} slots={:?}", next.slots()),
                    )?;
                }
                PromoeAction::PreemptFuture(layer) => {
                    let _ = next.preempt_future(layer);
                    let no_future_inflight = next.slots().iter().all(|s| match *s {
                        PrefetchSlotState::Prefetching { layer: sl, .. } => sl == layer,
                        _ => true,
                    });
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        no_future_inflight,
                        "preempt_future cancels every in-flight slot outside active_layer",
                        || format!("layer={layer} slots={:?}", next.slots()),
                    )?;
                }
                PromoeAction::Issue(target_layer, eid, tier, is_nom) => {
                    let dax = if is_nom { nom } else { thr };
                    let cmds = next.issue_lookahead(target_layer, &[(eid, tier)], dax, 2);
                    let guard_ok = if !is_nom
                        || target_layer <= pf.active_layer()
                        || matches!(tier, Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA)
                    {
                        cmds.is_empty()
                    } else {
                        cmds.len() <= 1
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        guard_ok,
                        "issue_lookahead blocks non-Nominal DAX, past/current layer, and VRAM/Zone-A tiers",
                        || format!("target={target_layer} eid={eid} tier={tier:?} cmds={cmds:?}"),
                    )?;
                }
                PromoeAction::Complete(slot_idx, valid_ticket) => {
                    let ticket = match next.slots().get(slot_idx).copied() {
                        Some(PrefetchSlotState::Prefetching { ticket, .. })
                        | Some(PrefetchSlotState::Preempted { ticket, .. }) => {
                            if valid_ticket {
                                ticket
                            } else {
                                ticket.wrapping_add(777)
                            }
                        }
                        _ => 9999,
                    };
                    let was_pref = matches!(
                        next.slots().get(slot_idx),
                        Some(PrefetchSlotState::Prefetching { layer, .. }) if *layer >= next.active_layer()
                    );
                    let ok = next.complete_prefetch(slot_idx, ticket);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        ok == (valid_ticket && was_pref),
                        "complete_prefetch succeeds iff ticket matches live non-stale Prefetching slot",
                        || format!("slot={slot_idx} valid={valid_ticket} was_pref={was_pref} ok={ok}"),
                    )?;
                }
                PromoeAction::Consume(layer, eid) => {
                    let _ = next.consume_ready(layer, eid);
                }
                PromoeAction::Reset => {
                    next.reset();
                }
            }
            next.verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "ProMoE verify_invariants", e))?;
            stats.checks_passed += 1;

            let key = promoe_state_key(&next);
            if visited.len() < max_states && visited.insert(key) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    Ok(stats)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecGovAction {
    BeginMtp(usize),
    Commit(usize),
    Abort,
    CheckClamps,
    ResetSeq,
}

const SPEC_GOV_ACTIONS: &[SpecGovAction] = &[
    SpecGovAction::BeginMtp(1),
    SpecGovAction::BeginMtp(2),
    SpecGovAction::Commit(0),
    SpecGovAction::Commit(1),
    SpecGovAction::Commit(2),
    SpecGovAction::Abort,
    SpecGovAction::CheckClamps,
    SpecGovAction::ResetSeq,
];

fn run_bmc_spec_governor_kv_indexer() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_glm53_spec_governor_kv_indexer";
    let mut stats = BmcStats::default();
    let max_states = 280usize;
    let max_depth = 5usize;
    let max_seq = 6usize;
    let n_idx_layers = 3usize;
    let idx_hd = 2usize;

    #[derive(Clone)]
    struct GovNode {
        gov: Glm53SpecGovernor,
        kv_ops: Vec<(bool, usize)>,
        seq_len: usize,
        idx_caches: Vec<FullIndexerCache>,
        hist: Vec<u8>,
    }

    impl GovNode {
        fn key(&self) -> (usize, u8, usize, usize) {
            let (tag, dlen) = match self.gov.phase() {
                SpecVerifyPhase::Idle => (0u8, 0usize),
                SpecVerifyPhase::PendingVerify { drafted_len, .. } => (1u8, drafted_len),
            };
            (self.hist.len(), tag, dlen, self.seq_len)
        }
    }

    fn replay_kv_ops(ops: &[(bool, usize)]) -> Result<(PagedKvPool, SeqKvState), String> {
        let mut kv = PagedKvPool::new(vec![false; 2], 64, KvDtype::Fp16, 16, 2);
        let (mut seq, _) = kv.allocate_seq(&[])?;
        for &(is_reserve, n) in ops {
            if is_reserve {
                let _ = kv.reserve_positions(&mut seq, n)?;
            } else {
                kv.rollback_seq(&mut seq, n);
            }
        }
        Ok((kv, seq))
    }

    let mut spec_cfg = Glm53SpecConfig::default();
    spec_cfg.enable_suffix = false;
    let gov = Glm53SpecGovernor::new(spec_cfg, SuffixDraftConfig::default())
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "Glm53SpecGovernor::new", e))?;
    let init_kv_ops = vec![(true, 1usize)];
    let (init_kv, init_seq) = replay_kv_ops(&init_kv_ops)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "replay_kv_ops init", e))?;
    init_kv
        .check_invariants()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "init_kv check_invariants", e))?;
    let mut idx_caches = Vec::with_capacity(n_idx_layers);
    for il in 0..n_idx_layers {
        let mut fc = FullIndexerCache::new(idx_hd)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "FullIndexerCache::new", e))?;
        fc.push_token(&[0.5 + il as f32 * 0.1, -0.25])
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "push_token init", e))?;
        idx_caches.push(fc);
    }

    let init = GovNode {
        gov,
        kv_ops: init_kv_ops,
        seq_len: init_seq.seq_len,
        idx_caches,
        hist: vec![1u8],
    };
    let mut visited: BTreeSet<(usize, u8, usize, usize)> = BTreeSet::new();
    let mut queue: VecDeque<(GovNode, usize)> = VecDeque::new();
    visited.insert(init.key());
    queue.push_back((init, 0));

    let mut step = 0u64;
    while let Some((node, depth)) = queue.pop_front() {
        stats.states_explored += 1;
        if depth >= max_depth {
            continue;
        }
        for &act in SPEC_GOV_ACTIONS {
            step += 1;
            stats.transitions_checked += 1;
            let mut next = node.clone();
            let (mut kv, mut seq) = replay_kv_ops(&next.kv_ops)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "replay_kv_ops", e))?;

            match act {
                SpecGovAction::BeginMtp(k) => {
                    let start_pos = seq.seq_len;
                    if matches!(next.gov.phase(), SpecVerifyPhase::PendingVerify { .. }) {
                        let res = next.gov.begin_verify(start_pos, k, Glm53DraftSource::Mtp);
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            res.is_err(),
                            "begin_verify rejected while PendingVerify",
                            || format!("res={res:?}"),
                        )?;
                    } else if start_pos + k + 1 <= max_seq {
                        next.gov
                            .begin_verify(start_pos, k, Glm53DraftSource::Mtp)
                            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "begin_verify", e))?;
                        let _ = kv.reserve_positions(&mut seq, k + 1).map_err(|e| {
                            SimFailure::new(SUITE, scenario, 0, step, "reserve_positions", e)
                        })?;
                        next.kv_ops.push((true, k + 1));
                        for d in 0..(k + 1) {
                            let tag = ((start_pos + d) as u8).wrapping_add(3);
                            for (il, fc) in next.idx_caches.iter_mut().enumerate() {
                                fc.push_token(&[tag as f32 * 0.25 + il as f32, -0.5 * tag as f32])
                                    .map_err(|e| {
                                        SimFailure::new(SUITE, scenario, 0, step, "push_token", e)
                                    })?;
                            }
                            next.hist.push(tag);
                        }
                    }
                }
                SpecGovAction::Commit(acc) => {
                    match next.gov.phase() {
                        SpecVerifyPhase::Idle => {
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                step,
                                next.gov.commit_verify(acc, 220.0, &[]).is_err(),
                                "commit_verify rejected while Idle",
                                || "expected Err".to_string(),
                            )?;
                        }
                        SpecVerifyPhase::PendingVerify { drafted_len, .. } => {
                            if acc > drafted_len {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    0,
                                    step,
                                    next.gov.commit_verify(acc, 220.0, &[0.9, 0.9]).is_err(),
                                    "commit_verify rejects accepted > drafted_len",
                                    || format!("acc={acc} drafted={drafted_len}"),
                                )?;
                            } else {
                                let target_len = next
                                    .gov
                                    .commit_verify(acc, 260.0, &[0.85, 0.8][..drafted_len])
                                    .map_err(|e| {
                                        SimFailure::new(SUITE, scenario, 0, step, "commit_verify", e)
                                    })?;
                                kv.rollback_seq(&mut seq, target_len);
                                next.kv_ops.push((false, target_len));
                                for fc in &mut next.idx_caches {
                                    fc.rollback(target_len);
                                }
                                next.hist.truncate(target_len);
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    0,
                                    step,
                                    seq.seq_len == target_len
                                        && next.idx_caches.iter().all(|fc| fc.seq_len == target_len),
                                    "commit_verify rolls back PagedKvPool and all FullIndexerCache layers to exact target_len",
                                    || format!("target={target_len} seq={}", seq.seq_len),
                                )?;
                            }
                        }
                    }
                }
                SpecGovAction::Abort => {
                    match next.gov.phase() {
                        SpecVerifyPhase::Idle => {
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                step,
                                next.gov.abort_verify().is_err(),
                                "abort_verify rejected while Idle",
                                || "expected Err".to_string(),
                            )?;
                        }
                        SpecVerifyPhase::PendingVerify { .. } => {
                            let orig = next
                                .gov
                                .abort_verify()
                                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "abort_verify", e))?;
                            kv.rollback_seq(&mut seq, orig);
                            next.kv_ops.push((false, orig));
                            for fc in &mut next.idx_caches {
                                fc.rollback(orig);
                            }
                            next.hist.truncate(orig);
                        }
                    }
                }
                SpecGovAction::CheckClamps => {
                    let halt = DaxStepDecision {
                        mode: DaxThrottleMode::ThermalHalt,
                        allowed_cold_experts: 0,
                        allow_bg_repack: false,
                        pace_delay_us: 0,
                        window_read_mb_per_s: 15_000,
                    };
                    let d_halt = next.gov.plan_draft(
                        &SuffixDraftPlan::default(),
                        &[10, 11],
                        &[0.95, 0.95],
                        &[0, 6, 10],
                        halt,
                    );
                    let nom = DaxStepDecision {
                        mode: DaxThrottleMode::Nominal,
                        allowed_cold_experts: 8,
                        allow_bg_repack: true,
                        pace_delay_us: 0,
                        window_read_mb_per_s: 4_000,
                    };
                    let d_cold = next.gov.plan_draft(
                        &SuffixDraftPlan::default(),
                        &[10, 11],
                        &[0.95, 0.95],
                        &[0, 8, 25],
                        nom,
                    );
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        d_halt.draft_tokens.is_empty()
                            && d_halt.clamped_by_thermal
                            && d_cold.clamped_by_cold_union
                            && d_cold.draft_tokens.len() <= 1,
                        "Glm53SpecGovernor enforces ThermalHalt=0 and cold-union ceiling",
                        || format!("halt={d_halt:?} cold={d_cold:?}"),
                    )?;
                }
                SpecGovAction::ResetSeq => {
                    next.gov.begin_sequence();
                    kv.rollback_seq(&mut seq, 1);
                    next.kv_ops.push((false, 1));
                    for fc in &mut next.idx_caches {
                        fc.rollback(1);
                    }
                    next.hist.truncate(1);
                }
            }
            next.seq_len = seq.seq_len;

            next.gov
                .verify_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "gov verify_invariants", e))?;
            kv.check_invariants()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "kv check_invariants", e))?;
            let mut idx_exact = true;
            for (il, fc) in next.idx_caches.iter().enumerate() {
                fc.verify_invariants()
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "fc verify_invariants", e))?;
                if fc.seq_len != next.hist.len() {
                    idx_exact = false;
                } else {
                    let mut fresh = FullIndexerCache::new(idx_hd).map_err(|e| {
                        SimFailure::new(SUITE, scenario, 0, step, "fresh FullIndexerCache", e)
                    })?;
                    for (pos, &tag) in next.hist.iter().enumerate() {
                        let pair = if pos == 0 {
                            [0.5 + il as f32 * 0.1, -0.25]
                        } else {
                            [tag as f32 * 0.25 + il as f32, -0.5 * tag as f32]
                        };
                        fresh.push_token(&pair).map_err(|e| {
                            SimFailure::new(SUITE, scenario, 0, step, "fresh push_token", e)
                        })?;
                    }
                    idx_exact &= *fc == fresh;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                seq.seq_len == next.hist.len() && idx_exact,
                "KV and FullIndexerCache contents match fresh history replay bit-exact across rollbacks",
                || format!("seq={} hist={} idx_exact={idx_exact}", seq.seq_len, next.hist.len()),
            )?;
            stats.checks_passed += 1;

            let key = next.key();
            if visited.len() < max_states && visited.insert(key) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    Ok(stats)
}

pub fn run_bmc_glm53() -> Result<BmcStats, SimFailure> {
    let s1 = run_bmc_kpool_tail_rollback()?;
    let s2 = run_bmc_kda_mtp_rollback()?;
    let s3 = run_bmc_indexer_handoff()?;
    let s4 = run_bmc_imc_scheduler()?;
    let s5 = run_bmc_promoe_prefetcher()?;
    let s6 = run_bmc_spec_governor_kv_indexer()?;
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
    let stats = run_bmc_glm53()?;
    let mut rep = SimReport::new(SUITE);
    rep.seeds_run = 1;
    rep.ticks_total = stats.transitions_checked;
    rep.checks_passed = stats.checks_passed;
    Ok(rep)
}
