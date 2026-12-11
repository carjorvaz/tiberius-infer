use std::collections::{BTreeSet, VecDeque};

use ti_qwen4::dflash2::{
    Dflash2DraftVocab, Dflash2Dtype, Dflash2RingCheckpoint, Dflash2RingLog, Dflash2VocabMap,
    DFLASH2_MIN_STASH_LEN, DFLASH2_RING_SLOTS,
};
use ti_qwen4::vcache::{
    adaptive_max_swaps_for_coverage, layer_promote_allowed_policy, plan_prefill_hot_promotions,
    recommended_prefill_promote_budget, PcieAutoTracker, PrefillPromoteCandidate,
};

use crate::bmc_dst::BmcStats;
use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub const SUITE: &str = "bmc_qwen4";

const RING_HIDDEN: usize = 32;
const RING_WINDOW: usize = 16;
const RING_STASH_BUDGET: usize = 22_000;
const RING_BRANCH_LEN: usize = DFLASH2_MIN_STASH_LEN + 8;

fn branch_tokens(branch: u8) -> Vec<i32> {
    let mut out = Vec::with_capacity(RING_BRANCH_LEN);
    for i in 0..RING_BRANCH_LEN {
        let tok = match branch {
            0 => 100 + (i as i32),
            1 => 1000 + (i as i32),
            _ => {
                if i < 64 {
                    100 + (i as i32)
                } else {
                    2000 + (i as i32)
                }
            }
        };
        out.push(tok);
    }
    out
}

fn expected_q_byte(tok: i32, pos: usize) -> i8 {
    (((tok.wrapping_mul(31) ^ (pos as i32).wrapping_mul(17)) & 0x7f) as i8).max(1)
}

fn expected_d_val(tok: i32, pos: usize) -> f32 {
    ((((tok.wrapping_add(pos as i32)) & 15) + 1) as f32) * 0.25
}

fn populate_branch(log: &mut Dflash2RingLog, ids: &[i32], mark_tail: usize) {
    let start = log.current_history().len();
    if start < ids.len() {
        log.append_committed_tokens(&ids[start..], start as i64);
    }
    let log_lo = ids.len().saturating_sub(RING_WINDOW + 4);
    for pos in log_lo..ids.len() {
        let qb = expected_q_byte(ids[pos], pos);
        let dv = expected_d_val(ids[pos], pos);
        let q_row = [qb; RING_HIDDEN];
        let d_row = [dv; 1];
        log.record_logged_row(pos as i64, &q_row, &d_row);
    }
    let mark_lo = ids.len().saturating_sub(mark_tail);
    for pos in mark_lo..ids.len() {
        log.mark_slot_written(pos as i64);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RingAction {
    BuildBranch(u8),
    ResumeBranch(u8, usize),
    InvalidateRing,
    SnapshotRestore,
    Reset,
}

const RING_ACTIONS: &[RingAction] = &[
    RingAction::BuildBranch(0),
    RingAction::BuildBranch(1),
    RingAction::BuildBranch(2),
    RingAction::ResumeBranch(0, RING_BRANCH_LEN),
    RingAction::ResumeBranch(0, 64),
    RingAction::ResumeBranch(1, RING_BRANCH_LEN),
    RingAction::ResumeBranch(2, RING_BRANCH_LEN),
    RingAction::InvalidateRing,
    RingAction::SnapshotRestore,
    RingAction::Reset,
];

type RingStateKey = (usize, i32, i32, usize, u64, u64, u64);

fn ring_state_key(log: &Dflash2RingLog) -> RingStateKey {
    let hist = log.current_history();
    let head_tok = hist.first().copied().unwrap_or(-1);
    let tail_tok = hist.last().copied().unwrap_or(-1);
    let st = log.stats();
    (
        hist.len(),
        head_tok,
        tail_tok,
        log.ring_stash_bytes() / 8192,
        st.stash_hits.min(2),
        st.stash_evicts.min(2),
        st.cold_starts.min(2),
    )
}

fn run_bmc_dflash2_ring_log() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_qwen4_dflash2_ring_log";
    let branches = [branch_tokens(0), branch_tokens(1), branch_tokens(2)];
    let init = Dflash2RingLog::new(RING_HIDDEN, RING_WINDOW, RING_STASH_BUDGET);

    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        init.bytes_per_pos() == RING_HIDDEN + 4 + 1
            && init.epoch() == 1
            && init.ring_hi() == 0
            && init.have_ctx() == 0
            && init.ring_stash_bytes() == 0,
        "Dflash2RingLog initializes clean empty state",
        || format!("bpp={} ep={}", init.bytes_per_pos(), init.epoch()),
    )?;

    let mut visited: BTreeSet<RingStateKey> = BTreeSet::new();
    let mut queue: VecDeque<(Dflash2RingLog, usize)> = VecDeque::new();
    visited.insert(ring_state_key(&init));
    queue.push_back((init, 0));

    const MAX_DEPTH: usize = 5;
    const MAX_STATES: usize = 160;

    let mut transitions = 0u64;
    let mut checks = 1u64;
    let mut saw_stash_store = false;
    let mut saw_stash_hit = false;
    let mut saw_stash_evict = false;
    let mut saw_cold_start = false;
    let mut saw_rebuild = false;
    let mut saw_missing = false;
    let mut saw_snapshot_restore = false;
    let mut saw_reset = false;

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= MAX_DEPTH {
            continue;
        }
        for &act in RING_ACTIONS {
            let mut next = cur.clone();
            transitions += 1;

            match act {
                RingAction::BuildBranch(b) => {
                    let ids = &branches[b as usize];
                    let _plan = next.begin_request(ids, 0);
                    populate_branch(&mut next, ids, 6);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        next.current_history() == ids.as_slice()
                            && next.ring_hi() == ids.len() as i64
                            && next.have_ctx() >= ids.len() as i64
                            && next.ring_stash_bytes() <= RING_STASH_BUDGET,
                        "BuildBranch commits full history, logs rows, and obeys stash budget",
                        || {
                            format!(
                                "b={b} len={} stash_b={}",
                                next.current_history().len(),
                                next.ring_stash_bytes()
                            )
                        },
                    )?;
                    checks += 1;
                }
                RingAction::ResumeBranch(b, resume) => {
                    let ids = &branches[b as usize];
                    let prev_stats = next.stats();
                    let plan = next.begin_request(ids, resume);
                    let post_stats = next.stats();
                    let eff_resume = resume.min(ids.len());
                    let lo = eff_resume.saturating_sub(RING_WINDOW.saturating_sub(1));
                    let win_len = eff_resume - lo;

                    let sorted_in_win = plan.rebuild_positions.windows(2).all(|w| w[0] < w[1])
                        && plan
                            .rebuild_positions
                            .iter()
                            .all(|&p| (p as usize) >= lo && (p as usize) < eff_resume);

                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        plan.lcp == eff_resume
                            && plan.epoch == next.epoch()
                            && !(plan.cold && plan.swapped)
                            && next.current_history() == &ids[..eff_resume]
                            && sorted_in_win
                            && plan.rebuild_positions.len() + plan.missing_count <= win_len
                            && (!plan.cold
                                || (plan.rebuild_positions.is_empty()
                                    && plan.missing_count == win_len))
                            && post_stats.requests == prev_stats.requests + 1
                            && next.ring_stash_bytes() <= RING_STASH_BUDGET,
                        "begin_request enforces LCP, mutual exclusion, rebuild window bounds, and stash budget",
                        || {
                            format!(
                                "b={b} resume={resume} plan={plan:?} stash_b={}",
                                next.ring_stash_bytes()
                            )
                        },
                    )?;
                    checks += 1;

                    if !plan.rebuild_positions.is_empty() {
                        saw_rebuild = true;
                        let (q_buf, d_buf) = next
                            .gather_rebuild_rows(&plan.rebuild_positions)
                            .map_err(|e| {
                                SimFailure::new(
                                    SUITE,
                                    scenario,
                                    0,
                                    transitions,
                                    "gather_rebuild_rows",
                                    e,
                                )
                            })?;
                        let mut payload_ok = q_buf.len() == plan.rebuild_positions.len() * RING_HIDDEN
                            && d_buf.len() == plan.rebuild_positions.len();
                        for (idx, &pos_i32) in plan.rebuild_positions.iter().enumerate() {
                            let pos = pos_i32 as usize;
                            let exp_q = expected_q_byte(ids[pos], pos);
                            let exp_d = expected_d_val(ids[pos], pos);
                            let q_slice = &q_buf[idx * RING_HIDDEN..(idx + 1) * RING_HIDDEN];
                            if q_slice.iter().any(|&v| v != exp_q)
                                || d_buf[idx].to_bits() != exp_d.to_bits()
                            {
                                payload_ok = false;
                                break;
                            }
                        }
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            payload_ok,
                            "gather_rebuild_rows restores bit-exact quantized (q, d) rows for every rebuild position",
                            || format!("b={b} rebuild={:?}", plan.rebuild_positions),
                        )?;
                        checks += 1;
                        for &pos_i32 in &plan.rebuild_positions {
                            next.mark_slot_written(pos_i32 as i64);
                        }
                    }
                    if plan.missing_count > 0 {
                        saw_missing = true;
                    }
                    if plan.cold {
                        saw_cold_start = true;
                    }
                    if plan.swapped {
                        saw_stash_hit = true;
                    }
                    if post_stats.stash_stores > prev_stats.stash_stores {
                        saw_stash_store = true;
                    }
                    if post_stats.stash_evicts > prev_stats.stash_evicts {
                        saw_stash_evict = true;
                    }
                }
                RingAction::InvalidateRing => {
                    let prev_ep = next.epoch();
                    next.invalidate_ring();
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        next.epoch() == prev_ep.wrapping_add(1) && next.ring_hi() == 0,
                        "invalidate_ring bumps epoch and zeroes ring_hi",
                        || format!("ep={} prev={prev_ep} hi={}", next.epoch(), next.ring_hi()),
                    )?;
                    checks += 1;
                }
                RingAction::SnapshotRestore => {
                    let ckpt = next.snapshot();
                    let pre_hist = next.current_history().to_vec();
                    let pre_ep = next.epoch();
                    let pre_hi = next.ring_hi();
                    let pre_ctx = next.have_ctx();
                    next.invalidate_ring();
                    next.append_committed_tokens(&[9999, 9998], 0);
                    next.restore(&ckpt).map_err(|e| {
                        SimFailure::new(SUITE, scenario, 0, transitions, "restore valid ckpt", e)
                    })?;
                    let bad_ckpt = Dflash2RingCheckpoint {
                        cur: ckpt.cur.clone(),
                        slot_pos: vec![-1i64; DFLASH2_RING_SLOTS - 1],
                        epoch: ckpt.epoch,
                        ring_hi: ckpt.ring_hi,
                        have_ctx: ckpt.have_ctx,
                    };
                    let bad_err = next.restore(&bad_ckpt).is_err();
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        next.current_history() == pre_hist.as_slice()
                            && next.epoch() == pre_ep
                            && next.ring_hi() == pre_hi
                            && next.have_ctx() == pre_ctx
                            && bad_err,
                        "snapshot/restore round-trips exactly and rejects malformed slot_pos checkpoints",
                        || format!("bad_err={bad_err}"),
                    )?;
                    saw_snapshot_restore = true;
                    checks += 1;
                }
                RingAction::Reset => {
                    next.reset();
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        next.current_history().is_empty()
                            && next.ring_hi() == 0
                            && next.have_ctx() == 0
                            && next.ring_stash_bytes() == 0,
                        "reset clears current history, stash, ring_hi, and have_ctx",
                        || format!("len={} stash={}", next.current_history().len(), next.ring_stash_bytes()),
                    )?;
                    saw_reset = true;
                    checks += 1;
                }
            }

            let key = ring_state_key(&next);
            if visited.len() < MAX_STATES && visited.insert(key) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    let mut wrap_log = Dflash2RingLog::new(RING_HIDDEN, RING_WINDOW, RING_STASH_BUDGET);
    let wrap_len = DFLASH2_RING_SLOTS + 8;
    let wrap_ids: Vec<i32> = (0..wrap_len).map(|i| 500 + (i as i32)).collect();
    wrap_log.append_committed_tokens(&wrap_ids, 0);
    for pos in 0..8usize {
        let qb = expected_q_byte(wrap_ids[pos], pos);
        let dv = expected_d_val(wrap_ids[pos], pos);
        wrap_log.record_logged_row(pos as i64, &[qb; RING_HIDDEN], &[dv; 1]);
        wrap_log.mark_slot_written(pos as i64);
    }
    for pos in DFLASH2_RING_SLOTS..wrap_len {
        let qb = expected_q_byte(wrap_ids[pos], pos);
        let dv = expected_d_val(wrap_ids[pos], pos);
        wrap_log.record_logged_row(pos as i64, &[qb; RING_HIDDEN], &[dv; 1]);
        wrap_log.mark_slot_written(pos as i64);
    }
    let wrap_plan = wrap_log.begin_request(&wrap_ids, 8);
    let neg_err = wrap_log.gather_rebuild_rows(&[-1]).is_err();
    let unlogged_err = wrap_log.gather_rebuild_rows(&[12]).is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        wrap_plan.rebuild_positions == vec![0, 1, 2, 3, 4, 5, 6, 7]
            && wrap_plan.missing_count == 0
            && neg_err
            && unlogged_err,
        "ring slot wrap evicts collided early slots requiring exact rebuild, and invalid gather positions return Err",
        || format!("wrap_plan={wrap_plan:?} neg={neg_err} unlog={unlogged_err}"),
    )?;
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 2,
        visited.len() >= 30
            && transitions >= 200
            && saw_stash_store
            && saw_stash_hit
            && saw_stash_evict
            && saw_cold_start
            && saw_rebuild
            && saw_missing
            && saw_snapshot_restore
            && saw_reset,
        "BMC Dflash2RingLog exhaustively covered stash store/hit/evict, cold start, rebuild, missing, snapshot/restore, and reset",
        || {
            format!(
                "states={} trans={transitions} store={saw_stash_store} hit={saw_stash_hit} evict={saw_stash_evict} cold={saw_cold_start} reb={saw_rebuild} miss={saw_missing} snap={saw_snapshot_restore} rst={saw_reset}",
                visited.len()
            )
        },
    )?;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions + 1,
        checks_passed: checks + 1,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VocabAction {
    ObserveOne(i32),
    ObservePair(i32, i32),
    TakeDirty,
    ClearDynamic,
}

const VOCAB_ACTIONS: &[VocabAction] = &[
    VocabAction::ObserveOne(-1),
    VocabAction::ObserveOne(0),
    VocabAction::ObserveOne(1),
    VocabAction::ObserveOne(3),
    VocabAction::ObserveOne(4),
    VocabAction::ObserveOne(6),
    VocabAction::ObserveOne(12),
    VocabAction::ObservePair(1, 3),
    VocabAction::ObservePair(4, 7),
    VocabAction::TakeDirty,
    VocabAction::ClearDynamic,
];

const VOCAB_SIZE: usize = 12;
const VOCAB_BASE: [i32; 3] = [0, 2, 5];
const VOCAB_EXTRA_CAP: usize = 3;

struct VocabGoldenWorld {
    map: Dflash2VocabMap,
    dyn_slots: [i32; VOCAB_EXTRA_CAP],
    dyn_cursor: usize,
    dyn_len: usize,
    dirty: Option<(usize, usize)>,
}

impl VocabGoldenWorld {
    fn new() -> Self {
        Self {
            map: Dflash2VocabMap::new(&VOCAB_BASE, VOCAB_SIZE, VOCAB_EXTRA_CAP),
            dyn_slots: [-1; VOCAB_EXTRA_CAP],
            dyn_cursor: 0,
            dyn_len: 0,
            dirty: Some((0, VOCAB_BASE.len() + VOCAB_EXTRA_CAP)),
        }
    }

    fn mark_dirty(&mut self, lo: usize, hi: usize) {
        self.dirty = match self.dirty {
            None => Some((lo, hi)),
            Some((a, b)) => Some((a.min(lo), b.max(hi))),
        };
    }

    fn apply(&mut self, act: VocabAction, step: u64) -> Result<(bool, bool), SimFailure> {
        let scenario = "bmc_qwen4_dflash2_vocab_map";
        let mut saw_evict = false;
        let mut saw_clear = false;
        match act {
            VocabAction::ObserveOne(tok) => {
                let got = self.map.observe_tokens(&[tok]);
                let exp = self.golden_observe(&[tok], &mut saw_evict);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    got == exp,
                    "observe_tokens single return count matches golden oracle",
                    || format!("tok={tok} got={got} exp={exp}"),
                )?;
            }
            VocabAction::ObservePair(a, b) => {
                let got = self.map.observe_tokens(&[a, b]);
                let exp = self.golden_observe(&[a, b], &mut saw_evict);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    got == exp,
                    "observe_tokens pair return count matches golden oracle",
                    || format!("pair=({a},{b}) got={got} exp={exp}"),
                )?;
            }
            VocabAction::TakeDirty => {
                let got = self.map.take_dirty_range();
                let exp = self.dirty.take();
                let second = self.map.take_dirty_range();
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    got == exp && second.is_none(),
                    "take_dirty_range returns exact golden span and clears idempotently",
                    || format!("got={got:?} exp={exp:?} second={second:?}"),
                )?;
            }
            VocabAction::ClearDynamic => {
                if self.dyn_len > 0 {
                    saw_clear = true;
                    let lo = VOCAB_BASE.len();
                    let hi = lo + self.dyn_len;
                    for i in 0..self.dyn_len {
                        self.dyn_slots[i] = -1;
                    }
                    self.mark_dirty(lo, hi);
                    self.dyn_cursor = 0;
                    self.dyn_len = 0;
                }
                self.map.clear_dynamic();
            }
        }
        self.verify(step)?;
        Ok((saw_evict, saw_clear))
    }

    fn golden_observe(&mut self, toks: &[i32], saw_evict: &mut bool) -> usize {
        let mut added = 0usize;
        for &tok in toks {
            if tok < 0 || (tok as usize) >= VOCAB_SIZE {
                continue;
            }
            if VOCAB_BASE.contains(&tok) || self.dyn_slots[..self.dyn_len].contains(&tok) {
                continue;
            }
            if self.dyn_slots[self.dyn_cursor] >= 0 {
                *saw_evict = true;
            }
            self.dyn_slots[self.dyn_cursor] = tok;
            let slot = VOCAB_BASE.len() + self.dyn_cursor;
            self.dyn_cursor = (self.dyn_cursor + 1) % VOCAB_EXTRA_CAP;
            if self.dyn_len < VOCAB_EXTRA_CAP {
                self.dyn_len += 1;
            }
            self.mark_dirty(slot, slot + 1);
            added += 1;
        }
        added
    }

    fn verify(&self, step: u64) -> Result<(), SimFailure> {
        let scenario = "bmc_qwen4_dflash2_vocab_map";
        let mut exp_ids = Vec::with_capacity(VOCAB_BASE.len() + VOCAB_EXTRA_CAP);
        exp_ids.extend_from_slice(&VOCAB_BASE);
        exp_ids.extend_from_slice(&self.dyn_slots);
        let mut seen = BTreeSet::new();
        let mut unique_ok = true;
        for &id in &self.map.ids()[..self.map.active_len()] {
            if id < 0 || !seen.insert(id) {
                unique_ok = false;
            }
        }
        let mut contains_ok = true;
        for tok in -2..=(VOCAB_SIZE as i32 + 2) {
            let exp_in =
                VOCAB_BASE.contains(&tok) || self.dyn_slots[..self.dyn_len].contains(&tok);
            if self.map.contains(tok) != exp_in {
                contains_ok = false;
                break;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            self.map.total_cap() == VOCAB_BASE.len() + VOCAB_EXTRA_CAP
                && self.map.base_len() == VOCAB_BASE.len()
                && self.map.active_len() == VOCAB_BASE.len() + self.dyn_len
                && self.map.ids() == exp_ids.as_slice()
                && unique_ok
                && contains_ok,
            "Dflash2VocabMap ids, active_len, uniqueness, and bitset contains match golden oracle",
            || format!("ids={:?} exp={exp_ids:?}", self.map.ids()),
        )
    }

    fn state_key(&self) -> ([i32; VOCAB_EXTRA_CAP], usize, usize, Option<(usize, usize)>) {
        (self.dyn_slots, self.dyn_cursor, self.dyn_len, self.dirty)
    }
}

fn run_bmc_dflash2_vocab_map() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_qwen4_dflash2_vocab_map";
    let mut visited: BTreeSet<([i32; VOCAB_EXTRA_CAP], usize, usize, Option<(usize, usize)>)> =
        BTreeSet::new();
    let mut queue: VecDeque<Vec<VocabAction>> = VecDeque::new();
    let init = VocabGoldenWorld::new();
    init.verify(0)?;
    visited.insert(init.state_key());
    queue.push_back(Vec::new());

    const MAX_DEPTH: usize = 6;
    const MAX_STATES: usize = 250;

    let mut transitions = 0u64;
    let mut saw_evict = false;
    let mut saw_clear = false;

    while let Some(trace) = queue.pop_front() {
        if trace.len() >= MAX_DEPTH {
            continue;
        }
        for &act in VOCAB_ACTIONS {
            let mut w = VocabGoldenWorld::new();
            for &prev in &trace {
                let _ = w.apply(prev, transitions)?;
            }
            transitions += 1;
            let (ev, cl) = w.apply(act, transitions)?;
            saw_evict |= ev;
            saw_clear |= cl;
            let key = w.state_key();
            if visited.len() < MAX_STATES && visited.insert(key) {
                let mut next_trace = Vec::with_capacity(trace.len() + 1);
                next_trace.extend_from_slice(&trace);
                next_trace.push(act);
                queue.push_back(next_trace);
            }
        }
    }

    let valid_bytes: Vec<u8> = [0i32, 3, 11]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let parsed = Dflash2DraftVocab::from_bytes(&valid_bytes, 12).map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, transitions, "Dflash2DraftVocab::from_bytes", e)
    })?;
    let empty_err = Dflash2DraftVocab::from_bytes(&[], 12).is_err();
    let odd_err = Dflash2DraftVocab::from_bytes(&[1, 2, 3], 12).is_err();
    let neg_err = Dflash2DraftVocab::from_bytes(&(-1i32).to_le_bytes(), 12).is_err();
    let oob_err = Dflash2DraftVocab::from_bytes(&12i32.to_le_bytes(), 12).is_err();

    let mut dtype_ok = true;
    for dt in [
        Dflash2Dtype::F32,
        Dflash2Dtype::Bf16,
        Dflash2Dtype::Q8_0,
        Dflash2Dtype::Q4_0,
    ] {
        dtype_ok &= Dflash2Dtype::parse(dt.as_str()) == Some(dt);
        dtype_ok &= dt.row_bytes(64).is_ok();
        dtype_ok &= dt.expected_bytes(4, 64).is_ok();
        dtype_ok &= dt.row_bytes(usize::MAX).is_err();
    }
    dtype_ok &= Dflash2Dtype::parse("int4").is_none();
    dtype_ok &= Dflash2Dtype::Q8_0.row_bytes(0).is_err();
    dtype_ok &= Dflash2Dtype::Q8_0.row_bytes(33).is_err();
    dtype_ok &= Dflash2Dtype::Q4_0.row_bytes(0).is_err();
    dtype_ok &= Dflash2Dtype::Q4_0.row_bytes(16).is_err();

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        visited.len() >= 80
            && transitions >= 400
            && saw_evict
            && saw_clear
            && parsed.ids == vec![0, 3, 11]
            && empty_err
            && odd_err
            && neg_err
            && oob_err
            && dtype_ok,
        "BMC Dflash2VocabMap BFS covered wrap eviction, dynamic clear, DraftVocab bounds, and Dflash2Dtype arithmetic",
        || format!("states={} trans={transitions} ev={saw_evict} cl={saw_clear} dt={dtype_ok}", visited.len()),
    )?;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions + 1,
        checks_passed: transitions + 2,
    })
}

fn run_bmc_qwen4_vcache_policy() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_qwen4_vcache_policy";
    let init = PcieAutoTracker::default();
    type PcieKey = (u16, u16, u16, u16);
    let key_of = |t: &PcieAutoTracker| -> PcieKey {
        (
            (t.cpu_gbps * 2.0) as u16,
            (t.pcie_gbps * 4.0) as u16,
            (t.bus_share[0] * 200.0).round() as u16,
            (t.bus_share[1] * 200.0).round() as u16,
        )
    };

    #[derive(Clone, Copy)]
    enum PcieAct {
        ObsCpu(usize, u64),
        ObsPcie(usize, u64),
        Race(usize, bool),
    }
    const PCIE_ACTS: &[PcieAct] = &[
        PcieAct::ObsCpu(0, 100),
        PcieAct::ObsCpu(100_000, 0),
        PcieAct::ObsCpu(80_000_000, 1_000),
        PcieAct::ObsCpu(500_000_000, 100),
        PcieAct::ObsPcie(12_000_000, 1_000),
        PcieAct::ObsPcie(200_000_000, 100),
        PcieAct::Race(1, true),
        PcieAct::Race(1, false),
        PcieAct::Race(4, true),
        PcieAct::Race(4, false),
    ];

    let mut visited: BTreeSet<PcieKey> = BTreeSet::new();
    let mut queue: VecDeque<(PcieAutoTracker, usize)> = VecDeque::new();
    visited.insert(key_of(&init));
    queue.push_back((init, 0));

    let mut transitions = 0u64;
    let mut checks = 0u64;
    let mut saw_zero_share = false;
    let mut saw_positive_miss = false;

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= 5 {
            continue;
        }
        for &act in PCIE_ACTS {
            let mut next = cur;
            match act {
                PcieAct::ObsCpu(b, us) => next.observe_cpu(b, us),
                PcieAct::ObsPcie(b, us) => next.observe_pcie(b, us),
                PcieAct::Race(m, gpu_first) => next.observe_fetch_race(m, gpu_first),
            }
            transitions += 1;

            let bounds_ok = next.cpu_gbps.is_finite()
                && next.cpu_gbps > 0.0
                && next.pcie_gbps.is_finite()
                && next.pcie_gbps > 0.0
                && (0.0..=0.45).contains(&next.bus_share[0])
                && (0.0..=0.45).contains(&next.bus_share[1]);
            let mut miss_ok = next.pcie_miss_count(0, true) == 0
                && next.pcie_miss_count(1, true) == 0
                && next.pcie_miss_count(8, false) == 0
                && next.pcie_miss_count_for_m(4, 8, false) == 0;
            for m in [1usize, 2, 3, 8] {
                for n_miss in 2..=8usize {
                    let take = next.pcie_miss_count_for_m(m, n_miss, true);
                    if take >= n_miss {
                        miss_ok = false;
                    }
                    if take > 0 {
                        saw_positive_miss = true;
                    }
                }
            }
            if next.bus_share[0] == 0.0 {
                saw_zero_share = true;
            }
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                bounds_ok && miss_ok,
                "PcieAutoTracker keeps finite bandwidths, clamped bus_share [0,0.45], and strict take < n_miss",
                || format!("state={next:?}"),
            )?;
            checks += 1;

            if visited.len() < 180 && visited.insert(key_of(&next)) {
                queue.push_back((next, depth + 1));
            }
        }
    }

    let mut sat_hi = PcieAutoTracker::default();
    let mut sat_lo = PcieAutoTracker::default();
    for _ in 0..120 {
        sat_hi.observe_fetch_race(1, true);
        sat_hi.observe_fetch_race(4, true);
        sat_lo.observe_fetch_race(1, false);
        sat_lo.observe_fetch_race(4, false);
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        (sat_hi.bus_share[0] - 0.45).abs() < 1e-6
            && (sat_hi.bus_share[1] - 0.45).abs() < 1e-6
            && sat_lo.bus_share[0] == 0.0
            && sat_lo.bus_share[1] == 0.0,
        "PcieAutoTracker saturates cleanly at [0.0, 0.45] in both regimes",
        || format!("hi={:?} lo={:?}", sat_hi.bus_share, sat_lo.bus_share),
    )?;
    checks += 1;

    let cov_ok = adaptive_max_swaps_for_coverage(0, 100) == 0
        && adaptive_max_swaps_for_coverage(100, 0) == 0
        && adaptive_max_swaps_for_coverage(100, 100) == 0
        && adaptive_max_swaps_for_coverage(19, 100) == 12
        && adaptive_max_swaps_for_coverage(20, 100) == 24
        && adaptive_max_swaps_for_coverage(60, 100) == 24
        && adaptive_max_swaps_for_coverage(61, 100) == 16;

    let mut policy_ok = true;
    for n_layers in [1usize, 4, 8] {
        for il in 0..=n_layers {
            for cap in [2usize, 12, 24, 32] {
                for swaps in 0..=4usize {
                    for prev_hit in [false, true] {
                        for cursor in 0..n_layers {
                            for unblock in [false, true] {
                                let got = layer_promote_allowed_policy(
                                    il, n_layers, cap, swaps, prev_hit, cursor, unblock,
                                );
                                let exp = if il >= n_layers {
                                    false
                                } else {
                                    let per_cap = if unblock && cap > 2 {
                                        (cap / 8).max(2)
                                    } else {
                                        (cap / 12).max(2)
                                    };
                                    if swaps >= per_cap {
                                        false
                                    } else if !unblock && prev_hit && n_layers >= 4 {
                                        let dist = (il + n_layers - cursor) % n_layers;
                                        dist < n_layers / 2
                                    } else {
                                        true
                                    }
                                };
                                if got != exp {
                                    policy_ok = false;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let budget_ok = recommended_prefill_promote_budget(0) == (0, 0)
        && recommended_prefill_promote_budget(63) == (0, 0)
        && recommended_prefill_promote_budget(64) == (64, 4)
        && recommended_prefill_promote_budget(511) == (64, 4)
        && recommended_prefill_promote_budget(512) == (128, 12)
        && recommended_prefill_promote_budget(2047) == (128, 12)
        && recommended_prefill_promote_budget(2048) == (256, 32);

    let counts = [5u64, 10, 10, 2, 10, 1, 8, 10];
    let cands = plan_prefill_hot_promotions(
        2,
        4,
        &counts,
        |il, eid| (il == 0 && eid == 1) || (il == 1 && eid == 3),
        3,
        5,
    );
    let exp_cands = vec![
        PrefillPromoteCandidate { il: 0, eid: 2, hits: 10 },
        PrefillPromoteCandidate { il: 1, eid: 0, hits: 10 },
        PrefillPromoteCandidate { il: 1, eid: 2, hits: 8 },
    ];
    let bad_len_empty = plan_prefill_hot_promotions(2, 4, &[1, 2, 3], |_, _| false, 4, 1).is_empty();
    let zero_cap_empty = plan_prefill_hot_promotions(2, 4, &counts, |_, _| false, 0, 1).is_empty();

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 2,
        visited.len() >= 40
            && saw_zero_share
            && saw_positive_miss
            && cov_ok
            && policy_ok
            && budget_ok
            && cands == exp_cands
            && bad_len_empty
            && zero_cap_empty,
        "Qwen4 vcache pure policies match exhaustive coverage, layer gate, budget thresholds, and tie-break ordering",
        || format!("states={} cov={cov_ok} pol={policy_ok} bud={budget_ok} cands={cands:?}", visited.len()),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions + 2,
        checks_passed: checks,
    })
}

pub fn run_bmc_qwen4() -> Result<BmcStats, SimFailure> {
    let ring = run_bmc_dflash2_ring_log()?;
    let vocab = run_bmc_dflash2_vocab_map()?;
    let vcache = run_bmc_qwen4_vcache_policy()?;
    Ok(BmcStats {
        states_explored: ring.states_explored + vocab.states_explored + vcache.states_explored,
        transitions_checked: ring.transitions_checked
            + vocab.transitions_checked
            + vcache.transitions_checked,
        checks_passed: ring.checks_passed + vocab.checks_passed + vcache.checks_passed,
    })
}

pub fn run(_cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let st = run_bmc_qwen4()?;
    report.seeds_run = 3;
    report.ticks_total = st.transitions_checked;
    report.checks_passed = st.checks_passed;
    Ok(report)
}
