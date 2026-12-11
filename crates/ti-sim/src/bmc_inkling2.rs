use std::collections::{BTreeSet, VecDeque};

use ti_inkling2::config::{Inkling2Config, Inkling2LoopConfig};
use ti_inkling2::dspark::{Inkling2SpecSession, Inkling2SpecVerifyState};
use ti_inkling2::loop_state::{Inkling2LoopState, SpecCheckpointPhase};
use ti_inkling2::sconv::SConvLayerBankSnapshot;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState};

use crate::bmc_dst::BmcStats;
use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub const SUITE: &str = "bmc_inkling2";

const BMC_MAX_SEQ: usize = 6;
const BMC_MAX_BLOCKS: usize = 4;
const BMC_MAX_RINGS: usize = 2;
const BMC_MAX_DEPTH: usize = 6;
const BMC_MAX_STATES: usize = 250;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InkAction {
    DecodeTok(i32),
    BeginSpec(usize),
    VerifyStep(i32),
    CommitSpec(usize),
    AbortSpec,
    Reset,
}

const INK_ACTIONS: &[InkAction] = &[
    InkAction::DecodeTok(1),
    InkAction::DecodeTok(2),
    InkAction::BeginSpec(1),
    InkAction::BeginSpec(2),
    InkAction::BeginSpec(3),
    InkAction::VerifyStep(3),
    InkAction::VerifyStep(4),
    InkAction::CommitSpec(0),
    InkAction::CommitSpec(1),
    InkAction::CommitSpec(2),
    InkAction::AbortSpec,
    InkAction::Reset,
];

fn bmc_cfg() -> Inkling2Config {
    let mut cfg = Inkling2Config::official_mini();
    cfg.n_layer_phys = 4;
    cfg.n_embd = 4;
    cfg.vocab_size_padded = 8;
    cfg.vocab_size_unpadded = 8;
    cfg.n_head = 2;
    cfg.n_head_kv = 1;
    cfg.head_dim = 2;
    cfg.d_rel = 2;
    cfg.rel_extent = 4;
    cfg.sliding_window = 4;
    cfg.is_swa = vec![true, false, true, false];
    cfg.attn_res_block_size = 1;
    cfg.n_expert = 2;
    cfg.n_expert_used = 1;
    cfg.n_ff_exp = 4;
    cfg.loop_cfg = Inkling2LoopConfig {
        core_start: 1,
        core_end: 3,
        num_passes: 3,
        gate_rank: 2,
        is_varloop: false,
    };
    cfg
}

type InkStateKey = (usize, u8, usize, usize, usize, usize, Vec<i32>);

struct InkBmcWorld {
    cfg: Inkling2Config,
    pool: PagedKvPool,
    seq: SeqKvState,
    loop_state: Inkling2LoopState,
    spec: Inkling2SpecSession,
    committed: Vec<i32>,
    pending_toks: Vec<i32>,
    pending_snaps: Vec<SConvLayerBankSnapshot>,
    static_w: Vec<f32>,
    commits: u64,
    partial_commits: u64,
    aborts: u64,
    resets: u64,
    rejected_invalid: u64,
}

#[inline]
fn det_dyadic_unit(idx: usize) -> f32 {
    let h = (idx as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    let signed = ((h >> 55) as i32) - 256;
    (signed as f32) * (1.0f32 / 256.0f32)
}

impl InkBmcWorld {
    fn new() -> Result<Self, String> {
        let cfg = bmc_cfg();
        let is_swa_logical: Vec<bool> = (0..cfg.n_logical_layers())
            .map(|s| cfg.is_swa[cfg.slot_to_phys(s)])
            .collect();
        let mut pool = PagedKvPool::new(
            is_swa_logical,
            cfg.sliding_window,
            KvDtype::Fp16,
            BMC_MAX_BLOCKS,
            BMC_MAX_RINGS,
        );
        let (seq, _) = pool.allocate_seq(&[])?;
        let loop_state = Inkling2LoopState::new(&cfg, BMC_MAX_SEQ)?;
        let spec = Inkling2SpecSession::new(4)?;
        let n_ch = cfg.sconv_channels();
        let static_w: Vec<f32> = (0..n_ch * 4)
            .map(|i| det_dyadic_unit(i * 7 + 3) * 0.25f32)
            .collect();
        Ok(Self {
            cfg,
            pool,
            seq,
            loop_state,
            spec,
            committed: Vec::new(),
            pending_toks: Vec::new(),
            pending_snaps: Vec::new(),
            static_w,
            commits: 0,
            partial_commits: 0,
            aborts: 0,
            resets: 0,
            rejected_invalid: 0,
        })
    }

    fn apply_step_into(
        cfg: &Inkling2Config,
        static_w: &[f32],
        st: &mut Inkling2LoopState,
        pos: usize,
        tok: i32,
    ) -> Result<(), String> {
        let n_ch = cfg.sconv_channels();
        let kvd = cfg.kv_dim();
        let mut x = vec![0.0f32; n_ch];
        let mut out = vec![0.0f32; n_ch];
        let mut kv = vec![0.0f32; kvd];
        for slot in 0..st.schedule.n_logical_slots {
            for c in 0..n_ch {
                x[c] = det_dyadic_unit((tok as usize) * 19 + slot * 5 + c);
            }
            st.sconv
                .slot_mut(slot)
                .step_channel_slice(0, &x, static_w, None, &mut out)?;
            kv.copy_from_slice(&out[..kvd]);
            st.kv_slots[slot].write(pos, &kv, &out[kvd..2 * kvd])?;
        }
        st.record_step_committed(pos)
    }

    fn verify(&self, step: u64) -> Result<(), SimFailure> {
        let scenario = "bmc_inkling2_loop_rollback";
        self.loop_state
            .verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "loop_state::verify_invariants", e))?;
        self.pool
            .check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "PagedKvPool::check_invariants", e))?;

        let mut expected = self.committed.clone();
        expected.extend_from_slice(&self.pending_toks);

        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            self.loop_state.seq_len == expected.len(),
            "loop_state seq_len matches committed + pending tokens",
            || format!("got={} exp={}", self.loop_state.seq_len, expected.len()),
        )?;

        let mut replay = Inkling2LoopState::new(&self.cfg, BMC_MAX_SEQ)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "replay init", e))?;
        for (p, &t) in expected.iter().enumerate() {
            Self::apply_step_into(&self.cfg, &self.static_w, &mut replay, p, t)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "replay step", e))?;
        }
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            replay.sconv == self.loop_state.sconv && replay.kv_slots == self.loop_state.kv_slots,
            "all 8 logical KV and SConv slots are bit-exact with clean shadow replay",
            || format!("expected_toks={expected:?}"),
        )?;

        match self.spec.state() {
            Inkling2SpecVerifyState::Idle => {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    self.loop_state.phase == SpecCheckpointPhase::Idle
                        && self.seq.seq_len == self.committed.len()
                        && self.pending_toks.is_empty(),
                    "Idle phase has synchronized PagedKvPool seq_len and empty pending queue",
                    || format!("seq_len={} committed={}", self.seq.seq_len, self.committed.len()),
                )?;
            }
            Inkling2SpecVerifyState::Verifying {
                orig_len,
                draft_len,
            } => {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    self.loop_state.phase
                        == SpecCheckpointPhase::Speculating {
                            saved_seq_len: *orig_len,
                            draft_len: *draft_len + 1,
                        }
                        && self.seq.seq_len == *orig_len + *draft_len + 1
                        && *orig_len == self.committed.len(),
                    "Verifying phase maintains exact draft_len + 1 KV reservation and checkpoint sync",
                    || format!("orig={orig_len} draft={draft_len} seq_len={}", self.seq.seq_len),
                )?;
            }
        }
        Ok(())
    }

    fn apply(&mut self, act: InkAction, step: u64, verify_after: bool) -> Result<bool, SimFailure> {
        let scenario = "bmc_inkling2_loop_rollback";
        let changed = match act {
            InkAction::DecodeTok(tok) => {
                if *self.spec.state() != Inkling2SpecVerifyState::Idle
                    || self.committed.len() >= BMC_MAX_SEQ
                {
                    return Ok(false);
                }
                let pos = self.committed.len();
                let _ = self
                    .pool
                    .reserve_positions(&mut self.seq, 1)
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "reserve 1", e))?;
                Self::apply_step_into(&self.cfg, &self.static_w, &mut self.loop_state, pos, tok)
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "decode step", e))?;
                self.committed.push(tok);
                true
            }
            InkAction::BeginSpec(k) => {
                let drafts = vec![1i32; k];
                if *self.spec.state() != Inkling2SpecVerifyState::Idle {
                    let res = self.spec.begin_verify(
                        &mut self.pool,
                        &mut self.seq,
                        &mut self.loop_state,
                        &drafts,
                    );
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        res.is_err(),
                        "double begin_verify is rejected cleanly",
                        || format!("res={res:?}"),
                    )?;
                    self.rejected_invalid += 1;
                    false
                } else if self.committed.len() + k + 1 > BMC_MAX_SEQ {
                    return Ok(false);
                } else {
                    let _ = self
                        .spec
                        .begin_verify(&mut self.pool, &mut self.seq, &mut self.loop_state, &drafts)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "begin_verify", e))?;
                    true
                }
            }
            InkAction::VerifyStep(tok) => {
                let Inkling2SpecVerifyState::Verifying { draft_len, .. } = *self.spec.state() else {
                    return Ok(false);
                };
                if self.pending_toks.len() >= draft_len + 1 {
                    return Ok(false);
                }
                let pos = self.committed.len() + self.pending_toks.len();
                Self::apply_step_into(&self.cfg, &self.static_w, &mut self.loop_state, pos, tok)
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "verify step", e))?;
                self.pending_toks.push(tok);
                self.pending_snaps.push(self.loop_state.sconv.snapshot());
                true
            }
            InkAction::CommitSpec(accepted) => match *self.spec.state() {
                Inkling2SpecVerifyState::Idle => {
                    let res = self.spec.commit_or_rollback(
                        &mut self.pool,
                        &mut self.seq,
                        &mut self.loop_state,
                        accepted,
                        None,
                    );
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        res.is_err(),
                        "commit_or_rollback while Idle is rejected cleanly",
                        || format!("res={res:?}"),
                    )?;
                    self.rejected_invalid += 1;
                    false
                }
                Inkling2SpecVerifyState::Verifying { draft_len, .. } => {
                    if accepted > draft_len || self.pending_toks.len() < accepted + 1 {
                        return Ok(false);
                    }
                    let snap = &self.pending_snaps[accepted];
                    let _ = self
                        .spec
                        .commit_or_rollback(
                            &mut self.pool,
                            &mut self.seq,
                            &mut self.loop_state,
                            accepted,
                            Some(snap),
                        )
                        .map_err(|e| {
                            SimFailure::new(SUITE, scenario, 0, step, "commit_or_rollback", e)
                        })?;
                    for &t in &self.pending_toks[..=accepted] {
                        self.committed.push(t);
                    }
                    if accepted < draft_len {
                        self.partial_commits += 1;
                    }
                    self.commits += 1;
                    self.pending_toks.clear();
                    self.pending_snaps.clear();
                    true
                }
            },
            InkAction::AbortSpec => {
                if *self.spec.state() == Inkling2SpecVerifyState::Idle {
                    let res = self
                        .spec
                        .abort_rollback(&mut self.pool, &mut self.seq, &mut self.loop_state);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        res.is_err(),
                        "abort_rollback while Idle is rejected cleanly",
                        || format!("res={res:?}"),
                    )?;
                    self.rejected_invalid += 1;
                    false
                } else {
                    let _ = self
                        .spec
                        .abort_rollback(&mut self.pool, &mut self.seq, &mut self.loop_state)
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "abort_rollback", e))?;
                    self.pending_toks.clear();
                    self.pending_snaps.clear();
                    self.aborts += 1;
                    true
                }
            }
            InkAction::Reset => {
                if *self.spec.state() != Inkling2SpecVerifyState::Idle || self.committed.is_empty() {
                    return Ok(false);
                }
                self.pool.rollback_seq(&mut self.seq, 0);
                self.loop_state.reset();
                self.committed.clear();
                self.pending_toks.clear();
                self.pending_snaps.clear();
                self.resets += 1;
                true
            }
        };
        if verify_after {
            self.verify(step)?;
        }
        Ok(changed)
    }

    fn state_key(&self) -> InkStateKey {
        let (phase_tag, draft_len) = match *self.spec.state() {
            Inkling2SpecVerifyState::Idle => (0u8, 0usize),
            Inkling2SpecVerifyState::Verifying { draft_len, .. } => (1u8, draft_len),
        };
        let mut tail = self.committed.clone();
        tail.extend_from_slice(&self.pending_toks);
        if tail.len() > 3 {
            tail = tail[tail.len() - 3..].to_vec();
        }
        (
            self.committed.len(),
            phase_tag,
            draft_len,
            self.pending_toks.len(),
            self.pool.active_dsa_blocks(),
            self.seq.seq_len,
            tail,
        )
    }
}

pub fn run_bmc_inkling2() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_inkling2_loop_rollback";
    let mut visited: BTreeSet<InkStateKey> = BTreeSet::new();
    let mut queue: VecDeque<Vec<InkAction>> = VecDeque::new();

    let init = InkBmcWorld::new()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "InkBmcWorld::new", e))?;
    init.verify(0)?;
    visited.insert(init.state_key());
    queue.push_back(Vec::new());

    let mut transitions = 0u64;
    let mut total_commits = 0u64;
    let mut total_partial = 0u64;
    let mut total_aborts = 0u64;
    let mut total_resets = 0u64;
    let mut total_rejected = 0u64;

    while let Some(trace) = queue.pop_front() {
        if trace.len() >= BMC_MAX_DEPTH {
            continue;
        }
        for &act in INK_ACTIONS {
            let mut w = InkBmcWorld::new()
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "InkBmcWorld::new", e))?;
            for &prev in &trace {
                let _ = w.apply(prev, transitions, false)?;
            }
            let pre_c = w.commits;
            let pre_p = w.partial_commits;
            let pre_a = w.aborts;
            let pre_r = w.resets;
            let pre_j = w.rejected_invalid;
            let changed = w.apply(act, transitions, true)?;
            transitions += 1;
            total_commits += w.commits - pre_c;
            total_partial += w.partial_commits - pre_p;
            total_aborts += w.aborts - pre_a;
            total_resets += w.resets - pre_r;
            total_rejected += w.rejected_invalid - pre_j;

            if !changed {
                continue;
            }
            let key = w.state_key();
            if visited.len() < BMC_MAX_STATES && visited.insert(key) {
                let mut next = Vec::with_capacity(trace.len() + 1);
                next.extend_from_slice(&trace);
                next.push(act);
                queue.push_back(next);
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 80
            && transitions >= 500
            && total_commits > 0
            && total_partial > 0
            && total_aborts > 0
            && total_resets > 0
            && total_rejected > 0,
        "BMC Inkling2 BFS exhaustively verified decode, full/partial spec commit, abort rollback, reset, and invalid-transition rejection",
        || {
            format!(
                "states={} trans={transitions} commits={total_commits} partial={total_partial} aborts={total_aborts} resets={total_resets} rej={total_rejected}",
                visited.len()
            )
        },
    )?;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: transitions + 1,
    })
}

pub fn run(_cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let st = run_bmc_inkling2()?;
    report.seeds_run = 1;
    report.ticks_total = st.transitions_checked;
    report.checks_passed = st.checks_passed;
    Ok(report)
}
