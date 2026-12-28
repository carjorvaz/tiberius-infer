use std::collections::{BTreeSet, VecDeque};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_moe::dax_throttle::{
    apply_cache_prior_rerank, thermal_pace_delay_us, DaxCachePriorConfig, DaxThermalThrottle,
    DaxThrottleConfig, DaxThrottleMode, DaxThrottleState, CACHE_PRIOR_ROUTER_NORM_EPS,
    DEFAULT_CACHE_PRIOR_BONUS_BPS, DEFAULT_CACHE_PRIOR_PROTECTED_K,
    DEFAULT_CACHE_PRIOR_RESUME_TEMP_C, DEFAULT_CACHE_PRIOR_SKIP_LAYERS, DEFAULT_CACHE_PRIOR_TEMP_C,
    DEFAULT_THERMAL_PACE_OVER1_US, DEFAULT_THERMAL_PACE_OVER2_US, DEFAULT_THERMAL_PACE_OVER3_US,
    DEFAULT_THERMAL_PACE_OVER4_US,
};
use ti_moe::kv_r2::{KvR2Policy, SpecR2CommitAction};
use ti_moe::vcache_policy::{PromoteCmd, VcacheMode, VcachePolicy, VcachePolicyConfig};
use ti_sched::{
    apply_contrastive_draft_candidate, apply_contrastive_draft_candidate_compact,
    apply_contrastive_logits, sample_token, sample_token_contrastive, DraftCandidate,
    EngineMetrics, FinishReason, ModelRunner, Priority, RequestSubmission, SamplingParams,
    Scheduler, SchedulerConfig, StepDelta, CONTRASTIVE_BETA_MAX, CONTRASTIVE_PROB_FLOOR,
    DEFAULT_STEP_CHANNEL_CAP,
};

use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub const SUITE: &str = "bmc_dst";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BmcStats {
    pub states_explored: u64,
    pub transitions_checked: u64,
    pub checks_passed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvAction {
    Alloc(u8, u8),
    Reserve(u8, u8),
    Commit(u8, bool),
    Rollback(u8),
    Free(u8),
    ToggleRequireSwa,
}

const KV_ACTIONS: &[KvAction] = &[
    KvAction::Alloc(0, 0),
    KvAction::Alloc(0, 1),
    KvAction::Alloc(0, 2),
    KvAction::Alloc(1, 0),
    KvAction::Alloc(1, 2),
    KvAction::Reserve(0, 0),
    KvAction::Reserve(0, 2),
    KvAction::Reserve(0, 3),
    KvAction::Reserve(1, 1),
    KvAction::Reserve(1, 2),
    KvAction::Commit(0, false),
    KvAction::Commit(0, true),
    KvAction::Commit(1, true),
    KvAction::Rollback(0),
    KvAction::Rollback(1),
    KvAction::Free(0),
    KvAction::Free(1),
    KvAction::ToggleRequireSwa,
];

const KV_MAX_BLOCKS: usize = 3;
const KV_MAX_RINGS: usize = 2;
const KV_WINDOW: usize = 32;
const KV_MAX_DEPTH: usize = 6;
const KV_MAX_STATES: usize = 700;

type KvStateKey = (
    bool,
    usize,
    usize,
    usize,
    usize,
    Vec<(u32, bool)>,
    Vec<(usize, usize, usize)>,
);

struct KvWorld {
    pool: PagedKvPool,
    seqs: [Option<(SeqKvState, Vec<i32>)>; 2],
    oom_hits: u64,
    rollbacks: u64,
    swa_prunes: u64,
    evictions: u64,
}

impl KvWorld {
    fn new() -> Self {
        let mut pool = PagedKvPool::new(
            vec![true, false],
            KV_WINDOW,
            KvDtype::Fp16,
            KV_MAX_BLOCKS,
            KV_MAX_RINGS,
        );
        pool.radix.set_max_swa_cache_bytes(16);
        Self {
            pool,
            seqs: [None, None],
            oom_hits: 0,
            rollbacks: 0,
            swa_prunes: 0,
            evictions: 0,
        }
    }

    fn verify(&self, step: u64) -> Result<(), SimFailure> {
        let scenario = "bmc_kv_exhaustive";
        self.pool.check_invariants().map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, step, "PagedKvPool::check_invariants", e)
        })?;
        self.pool
            .radix
            .check_invariants(self.pool.ref_counts())
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    0,
                    step,
                    "RadixPrefixTree::check_invariants",
                    e,
                )
            })?;

        let mut exp_refs = [0u32; KV_MAX_BLOCKS];
        let mut active_rings = BTreeSet::new();
        for (slot_idx, slot) in self.seqs.iter().enumerate() {
            if let Some((st, toks)) = slot {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    st.swa_ring_id < KV_MAX_RINGS
                        && active_rings.insert(st.swa_ring_id)
                        && st.seq_len == toks.len()
                        && st.block_table.len() == (st.seq_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE,
                    "active sequence SWA ring uniqueness and block_table length exact",
                    || {
                        format!(
                            "slot={slot_idx} ring={} seq_len={} toks={} blks={}",
                            st.swa_ring_id,
                            st.seq_len,
                            toks.len(),
                            st.block_table.len()
                        )
                    },
                )?;
                for &bid in &st.block_table {
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        (bid as usize) < KV_MAX_BLOCKS,
                        "sequence block_id within pool bounds",
                        || format!("bid={bid}"),
                    )?;
                    exp_refs[bid as usize] += 1;
                }
            }
        }

        let free_dsa = self.pool.free_dsa_blocks();
        let active_dsa = self.pool.active_dsa_blocks();
        let cached_idle = self.pool.cached_idle_dsa_blocks();
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            self.pool.ref_counts() == exp_refs.as_slice()
                && free_dsa + active_dsa + cached_idle == KV_MAX_BLOCKS
                && active_rings.len() + self.pool.free_swa_rings() == KV_MAX_RINGS
                && self.pool.radix.swa_cache_bytes() <= 16,
            "exact block conservation, refcounts, SWA ring conservation, and SWA cache byte cap",
            || {
                format!(
                    "refs={:?} exp={exp_refs:?} free={free_dsa} act={active_dsa} idle={cached_idle} rings={}/{}",
                    self.pool.ref_counts(),
                    active_rings.len(),
                    self.pool.free_swa_rings()
                )
            },
        )?;
        if active_rings.is_empty() {
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                active_dsa == 0 && self.pool.free_swa_rings() == KV_MAX_RINGS,
                "idle pool has zero active DSA blocks and all SWA rings free",
                || format!("active_dsa={active_dsa} free_rings={}", self.pool.free_swa_rings()),
            )?;
        }
        Ok(())
    }

    fn apply(&mut self, act: KvAction, step: u64) -> Result<bool, SimFailure> {
        let scenario = "bmc_kv_exhaustive";
        match act {
            KvAction::Alloc(slot, pat) => {
                let s = slot as usize;
                if self.seqs[s].is_some() {
                    return Ok(false);
                }
                let mut prompt = Vec::new();
                match pat {
                    0 => {
                        prompt.extend_from_slice(&[1i32; KV_BLOCK_SIZE]);
                        prompt.push(99);
                    }
                    1 => {
                        prompt.extend_from_slice(&[1i32; KV_BLOCK_SIZE]);
                        prompt.extend_from_slice(&[2i32; KV_BLOCK_SIZE]);
                        prompt.push(99);
                    }
                    _ => {
                        prompt.extend_from_slice(&[2i32; KV_BLOCK_SIZE]);
                        prompt.push(99);
                    }
                }
                match self.pool.allocate_seq(&prompt) {
                    Ok((st, _swa)) => {
                        let matched = prompt[..st.cached_tokens].to_vec();
                        self.seqs[s] = Some((st, matched));
                        self.verify(step)?;
                        Ok(true)
                    }
                    Err(_) => {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            self.pool.free_swa_rings() == 0,
                            "allocate_seq fails only when SWA rings are exhausted",
                            || format!("free_rings={}", self.pool.free_swa_rings()),
                        )?;
                        self.verify(step)?;
                        Ok(false)
                    }
                }
            }
            KvAction::Reserve(slot, kind) => {
                let s = slot as usize;
                let Some((ref mut st, ref mut toks)) = self.seqs[s] else {
                    return Ok(false);
                };
                let add_toks = match kind {
                    0 | 1 => KV_BLOCK_SIZE,
                    2 => 2 * KV_BLOCK_SIZE,
                    _ => 5usize,
                };
                if st.seq_len + add_toks > 64 {
                    return Ok(false);
                }
                let pre_len = st.seq_len;
                let pre_blks = st.block_table.clone();
                let pre_active = self.pool.active_dsa_blocks();
                let pre_cached = self.pool.radix.num_cached_blocks();
                match self.pool.reserve_positions(st, add_toks) {
                    Ok(slots) => {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            slots.len() == add_toks && st.seq_len == pre_len + add_toks,
                            "reserve_positions allocates exact requested slot count",
                            || format!("slots={} add={add_toks}", slots.len()),
                        )?;
                        match kind {
                            0 => toks.extend_from_slice(&[1i32; KV_BLOCK_SIZE]),
                            1 => toks.extend_from_slice(&[2i32; KV_BLOCK_SIZE]),
                            2 => {
                                toks.extend_from_slice(&[1i32; KV_BLOCK_SIZE]);
                                toks.extend_from_slice(&[2i32; KV_BLOCK_SIZE]);
                            }
                            _ => toks.extend_from_slice(&[7i32; 5]),
                        }
                        if self.pool.radix.num_cached_blocks() < pre_cached {
                            self.evictions += 1;
                        }
                        self.verify(step)?;
                        Ok(true)
                    }
                    Err(_) => {
                        self.oom_hits += 1;
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            st.seq_len == pre_len
                                && st.block_table == pre_blks
                                && self.pool.active_dsa_blocks() == pre_active,
                            "reserve_positions OOM rolls back atomically with zero block leaks",
                            || {
                                format!(
                                    "len={}/{pre_len} active={}/{pre_active}",
                                    st.seq_len,
                                    self.pool.active_dsa_blocks()
                                )
                            },
                        )?;
                        self.verify(step)?;
                        Ok(false)
                    }
                }
            }
            KvAction::Commit(slot, with_swa) => {
                let s = slot as usize;
                let Some((ref st, ref toks)) = self.seqs[s] else {
                    return Ok(false);
                };
                let n_full = (toks.len() / KV_BLOCK_SIZE).min(st.block_table.len());
                if n_full == 0 {
                    return Ok(false);
                }
                let mut swa_snaps = Vec::new();
                if with_swa {
                    for b in 0..n_full {
                        swa_snaps.push((b, Arc::new(vec![(b as u8).wrapping_add(1); 10])));
                    }
                }
                self.pool.commit_prefix(st, toks, &swa_snaps);
                if with_swa && n_full >= 2 && self.pool.radix.swa_cache_bytes() < n_full * 10 {
                    self.swa_prunes += 1;
                }
                self.verify(step)?;
                Ok(true)
            }
            KvAction::Rollback(slot) => {
                let s = slot as usize;
                let Some((ref mut st, ref mut toks)) = self.seqs[s] else {
                    return Ok(false);
                };
                if st.seq_len == 0 {
                    return Ok(false);
                }
                let target = st.seq_len.saturating_sub(KV_BLOCK_SIZE);
                self.pool.rollback_seq(st, target);
                toks.truncate(target);
                self.rollbacks += 1;
                self.verify(step)?;
                Ok(true)
            }
            KvAction::Free(slot) => {
                let s = slot as usize;
                let Some((st, _)) = self.seqs[s].take() else {
                    return Ok(false);
                };
                let stale = st.clone();
                self.pool
                    .try_free_seq(st)
                    .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "try_free_seq valid", e))?;
                let dbl = self.pool.try_free_seq(stale);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    dbl.is_err(),
                    "double-free of sequence is cleanly rejected without corruption",
                    || format!("double_free={dbl:?}"),
                )?;
                self.verify(step)?;
                Ok(true)
            }
            KvAction::ToggleRequireSwa => {
                let next = !self.pool.require_swa_snapshots;
                self.pool.set_require_swa_snapshots(next);
                self.verify(step)?;
                Ok(true)
            }
        }
    }

    fn state_key(&self) -> KvStateKey {
        let mut blocks: Vec<(u32, bool)> = (0..KV_MAX_BLOCKS)
            .map(|b| (self.pool.ref_counts()[b], self.pool.radix.contains_block(b as u32)))
            .collect();
        blocks.sort_unstable();
        let mut active: Vec<(usize, usize, usize)> = self
            .seqs
            .iter()
            .filter_map(|opt| {
                opt.as_ref()
                    .map(|(st, toks)| (st.seq_len, st.block_table.len(), toks.len()))
            })
            .collect();
        active.sort_unstable();
        (
            self.pool.require_swa_snapshots,
            self.pool.free_dsa_blocks(),
            self.pool.cached_idle_dsa_blocks(),
            self.pool.radix.num_cached_blocks(),
            self.pool.radix.swa_cache_bytes(),
            blocks,
            active,
        )
    }
}

pub fn run_bmc_kv() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_kv_exhaustive";
    let mut visited: BTreeSet<KvStateKey> = BTreeSet::new();
    let mut queue: VecDeque<Vec<KvAction>> = VecDeque::new();
    let init = KvWorld::new();
    init.verify(0)?;
    visited.insert(init.state_key());
    queue.push_back(Vec::new());

    let mut transitions = 0u64;
    let mut total_oom = 0u64;
    let mut total_rollbacks = 0u64;
    let mut total_swa_prunes = 0u64;
    let mut total_evictions = 0u64;

    while let Some(trace) = queue.pop_front() {
        if trace.len() >= KV_MAX_DEPTH {
            continue;
        }
        for &act in KV_ACTIONS {
            let mut w = KvWorld::new();
            for &prev in &trace {
                let _ = w.apply(prev, transitions)?;
            }
            let pre_oom = w.oom_hits;
            let pre_rb = w.rollbacks;
            let pre_sp = w.swa_prunes;
            let pre_ev = w.evictions;
            let changed = w.apply(act, transitions)?;
            transitions += 1;
            total_oom += w.oom_hits - pre_oom;
            total_rollbacks += w.rollbacks - pre_rb;
            total_swa_prunes += w.swa_prunes - pre_sp;
            total_evictions += w.evictions - pre_ev;
            if !changed {
                continue;
            }
            let key = w.state_key();
            if visited.len() < KV_MAX_STATES && visited.insert(key) {
                let mut next_trace = Vec::with_capacity(trace.len() + 1);
                next_trace.extend_from_slice(&trace);
                next_trace.push(act);
                queue.push_back(next_trace);
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 100
            && transitions >= 500
            && total_oom > 0
            && total_rollbacks > 0
            && total_swa_prunes > 0
            && total_evictions > 0,
        "BMC ti-kv BFS exhaustively covered OOM rollback, sequence rollback, radix eviction, and SWA cache pruning",
        || {
            format!(
                "states={} trans={transitions} oom={total_oom} rb={total_rollbacks} swa_prune={total_swa_prunes} evict={total_evictions}",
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

const SCHED_MAX_BLOCKS: usize = 4;
const SCHED_MAX_RINGS: usize = 2;
const SCHED_MAX_DEPTH: usize = 5;
const SCHED_MAX_STATES: usize = 300;
const SCHED_VOCAB: usize = 16;
const SCHED_EOS: i32 = 15;
const SCHED_REPLY: [i32; 4] = [1, 2, 3, 4];

struct BmcSchedRunner {
    pool: PagedKvPool,
    draft_mode: u8,
    inject_reserve_oom: bool,
    spec_rollbacks: u64,
}

impl BmcSchedRunner {
    fn new() -> Self {
        Self {
            pool: PagedKvPool::new(
                vec![true, false],
                32,
                KvDtype::Fp16,
                SCHED_MAX_BLOCKS,
                SCHED_MAX_RINGS,
            ),
            draft_mode: 0,
            inject_reserve_oom: false,
            spec_rollbacks: 0,
        }
    }
}

impl ModelRunner for BmcSchedRunner {
    fn kv_window(&self) -> usize {
        self.pool.window
    }

    fn vocab_size(&self) -> usize {
        SCHED_VOCAB
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        Ok(self.pool.allocate_seq(prompt_tokens)?.0)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if self.inject_reserve_oom {
            self.inject_reserve_oom = false;
            return Err("PagedKvPool bmc injected reserve OOM".to_string());
        }
        self.pool.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.pool.free_seq(seq);
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        _anchor_pos: usize,
        _seq: &SeqKvState,
        max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        if self.draft_mode == 0 || max_draft == 0 {
            return Ok(Vec::new());
        }
        let k = max_draft.min(2);
        let start_idx = SCHED_REPLY
            .iter()
            .position(|&t| t == anchor_tok)
            .map(|i| i + 1)
            .unwrap_or(0);
        let t0 = SCHED_REPLY.get(start_idx).copied().unwrap_or(SCHED_EOS);
        let t1 = SCHED_REPLY.get(start_idx + 1).copied().unwrap_or(SCHED_EOS);
        let mut out = Vec::with_capacity(k);
        match self.draft_mode {
            1 => {
                out.push(DraftCandidate {
                    token_id: t0,
                    q_dist: Vec::new(),
                });
                if k >= 2 {
                    out.push(DraftCandidate {
                        token_id: t1,
                        q_dist: Vec::new(),
                    });
                }
            }
            2 => {
                out.push(DraftCandidate {
                    token_id: t0,
                    q_dist: Vec::new(),
                });
                if k >= 2 {
                    out.push(DraftCandidate {
                        token_id: 14,
                        q_dist: Vec::new(),
                    });
                }
            }
            _ => {
                out.push(DraftCandidate {
                    token_id: 14,
                    q_dist: Vec::new(),
                });
                if k >= 2 {
                    out.push(DraftCandidate {
                        token_id: 13,
                        q_dist: Vec::new(),
                    });
                }
            }
        }
        Ok(out)
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        if new_len < seq.seq_len {
            self.spec_rollbacks += 1;
        }
        self.pool.rollback_seq(seq, new_len);
        Ok(())
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if logit_rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut logits = vec![-10.0f32; logit_rows.len() * SCHED_VOCAB];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let hist = tok_histories[bi];
            let mut matched = 0usize;
            for k in (1..=SCHED_REPLY.len()).rev() {
                if hist.ends_with(&SCHED_REPLY[..k]) {
                    matched = k;
                    break;
                }
            }
            let chosen = if matched < SCHED_REPLY.len() {
                SCHED_REPLY[matched]
            } else {
                SCHED_EOS
            };
            let cid = (chosen as usize).min(SCHED_VOCAB - 1);
            logits[out_i * SCHED_VOCAB + cid] = 20.0;
        }
        Ok(logits)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SchedAction {
    SubmitInteractiveShort,
    SubmitInteractiveBlock,
    SubmitBatch,
    StepNormal,
    StepSpecAccept,
    StepSpecPartialReject,
    StepSpecFullReject,
    StepInjectOom,
    CancelOldest,
}

const SCHED_ACTIONS: &[SchedAction] = &[
    SchedAction::SubmitInteractiveShort,
    SchedAction::SubmitInteractiveBlock,
    SchedAction::SubmitBatch,
    SchedAction::StepNormal,
    SchedAction::StepSpecAccept,
    SchedAction::StepSpecPartialReject,
    SchedAction::StepSpecFullReject,
    SchedAction::StepInjectOom,
    SchedAction::CancelOldest,
];

struct BmcReqTrack {
    rx: Option<Receiver<StepDelta>>,
    max_tokens: usize,
    prev_completion: usize,
    emitted_tokens: usize,
    finish_count: usize,
    finish_reason: Option<FinishReason>,
    cancelled: bool,
}

type SchedStateKey = (
    usize,
    usize,
    usize,
    usize,
    usize,
    Vec<(usize, usize, bool, u8)>,
);

struct SchedWorld {
    sched: Scheduler<BmcSchedRunner>,
    next_id: u64,
    tracks: Vec<BmcReqTrack>,
    cancels: u64,
    preempt_or_oom: u64,
}

impl SchedWorld {
    fn new() -> Self {
        let cfg = SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 4,
            prefill_chunk_size: 16,
            interactive_batch_prefill_cap: 2,
            max_pending: 2,
            ..Default::default()
        };
        Self {
            sched: Scheduler::new(BmcSchedRunner::new(), cfg, Arc::new(EngineMetrics::default())),
            next_id: 1,
            tracks: Vec::new(),
            cancels: 0,
            preempt_or_oom: 0,
        }
    }

    fn drain_and_verify(&mut self, step: u64) -> Result<(), SimFailure> {
        let scenario = "bmc_sched_exhaustive";
        for (idx, tr) in self.tracks.iter_mut().enumerate() {
            if let Some(ref rx) = tr.rx {
                for d in rx.try_iter() {
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        tr.finish_count == 0
                            && d.completion_tokens >= tr.prev_completion
                            && d.completion_tokens <= tr.max_tokens,
                        "monotonic completion_tokens and zero deltas after terminal FinishReason",
                        || {
                            format!(
                                "req_idx={idx} prev={} cur={} max={} finishes={}",
                                tr.prev_completion, d.completion_tokens, tr.max_tokens, tr.finish_count
                            )
                        },
                    )?;
                    tr.prev_completion = d.completion_tokens;
                    if d.token_id().is_some() {
                        tr.emitted_tokens += 1;
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            tr.emitted_tokens <= tr.max_tokens,
                            "emitted tokens never exceed max_tokens",
                            || format!("emitted={} max={}", tr.emitted_tokens, tr.max_tokens),
                        )?;
                    }
                    if let Some(fr) = d.finish_reason() {
                        tr.finish_count += 1;
                        tr.finish_reason = Some(fr);
                    }
                }
            }
        }

        self.sched
            .runner
            .pool
            .check_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "scheduler KV invariants", e))?;

        let pool = &self.sched.runner.pool;
        let free_dsa = pool.free_dsa_blocks();
        let active_dsa = pool.active_dsa_blocks();
        let cached_idle = pool.cached_idle_dsa_blocks();
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            free_dsa + active_dsa + cached_idle == SCHED_MAX_BLOCKS
                && self.sched.running_len() <= 2
                && self.sched.pending_len() <= 2,
            "scheduler maintains exact KV block conservation and bounded running/pending slots",
            || {
                format!(
                    "free={free_dsa} act={active_dsa} idle={cached_idle} run={} pend={}",
                    self.sched.running_len(),
                    self.sched.pending_len()
                )
            },
        )?;

        if !self.sched.has_work() {
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                self.sched.running_len() == 0
                    && self.sched.pending_len() == 0
                    && active_dsa == 0
                    && pool.free_swa_rings() == SCHED_MAX_RINGS,
                "idle scheduler leaks zero DSA blocks and zero SWA rings",
                || {
                    format!(
                        "run={} pend={} act={active_dsa} free_rings={}",
                        self.sched.running_len(),
                        self.sched.pending_len(),
                        pool.free_swa_rings()
                    )
                },
            )?;
            for (idx, tr) in self.tracks.iter().enumerate() {
                if !tr.cancelled {
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        tr.finish_count == 1 && tr.finish_reason.is_some(),
                        "every uncancelled completed request observes exact single FinishReason",
                        || format!("req_idx={idx} finishes={} fr={:?}", tr.finish_count, tr.finish_reason),
                    )?;
                }
            }
        }
        Ok(())
    }

    fn apply(&mut self, act: SchedAction, step: u64) -> Result<bool, SimFailure> {
        let scenario = "bmc_sched_exhaustive";
        match act {
            SchedAction::SubmitInteractiveShort
            | SchedAction::SubmitInteractiveBlock
            | SchedAction::SubmitBatch => {
                if self.tracks.len() >= 4 {
                    return Ok(false);
                }
                let (priority, prompt, max_tokens) = match act {
                    SchedAction::SubmitInteractiveShort => (Priority::Interactive, vec![10, 11], 4),
                    SchedAction::SubmitInteractiveBlock => {
                        (Priority::Interactive, vec![10; KV_BLOCK_SIZE + 1], 3)
                    }
                    _ => (Priority::Batch, vec![11, 12], 2),
                };
                let (tx, rx) = mpsc::sync_channel(DEFAULT_STEP_CHANNEL_CAP);
                let req_id = self.next_id;
                let res = self.sched.submit(RequestSubmission {
                    req_id,
                    priority,
                    prompt_tokens: prompt,
                    sampling: SamplingParams {
                        max_tokens,
                        stop_tokens: vec![SCHED_EOS],
                        ..Default::default()
                    },
                    tx,
                });
                match res {
                    Ok(()) => {
                        self.next_id += 1;
                        self.tracks.push(BmcReqTrack {
                            rx: Some(rx),
                            max_tokens,
                            prev_completion: 0,
                            emitted_tokens: 0,
                            finish_count: 0,
                            finish_reason: None,
                            cancelled: false,
                        });
                        self.drain_and_verify(step)?;
                        Ok(true)
                    }
                    Err(_) => {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            self.sched.pending_len() >= 2,
                            "submit rejects only when pending queue is at max_pending",
                            || format!("pending={}", self.sched.pending_len()),
                        )?;
                        self.drain_and_verify(step)?;
                        Ok(false)
                    }
                }
            }
            SchedAction::StepNormal
            | SchedAction::StepSpecAccept
            | SchedAction::StepSpecPartialReject
            | SchedAction::StepSpecFullReject
            | SchedAction::StepInjectOom => {
                if !self.sched.has_work() {
                    return Ok(false);
                }
                self.sched.runner.draft_mode = match act {
                    SchedAction::StepSpecAccept => 1,
                    SchedAction::StepSpecPartialReject => 2,
                    SchedAction::StepSpecFullReject => 3,
                    _ => 0,
                };
                self.sched.runner.inject_reserve_oom = act == SchedAction::StepInjectOom;
                let step_res = self.sched.step();
                if step_res.is_err() {
                    self.preempt_or_oom += 1;
                }
                self.sched.runner.draft_mode = 0;
                self.sched.runner.inject_reserve_oom = false;
                self.drain_and_verify(step)?;
                Ok(true)
            }
            SchedAction::CancelOldest => {
                let target = self
                    .tracks
                    .iter()
                    .position(|t| !t.cancelled && t.finish_count == 0 && t.rx.is_some());
                let Some(idx) = target else {
                    return Ok(false);
                };
                self.tracks[idx].rx = None;
                self.tracks[idx].cancelled = true;
                self.cancels += 1;
                self.drain_and_verify(step)?;
                Ok(true)
            }
        }
    }

    fn drain_to_idle_and_verify(&mut self, step: u64) -> Result<(), SimFailure> {
        let scenario = "bmc_sched_exhaustive";
        self.sched.runner.draft_mode = 0;
        self.sched.runner.inject_reserve_oom = false;
        let mut guard = 0usize;
        while self.sched.has_work() {
            let _ = self.sched.step();
            self.drain_and_verify(step)?;
            guard += 1;
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                guard <= 32,
                "every reachable scheduler state drains to idle within bounded steps",
                || format!("guard={guard} run={} pend={}", self.sched.running_len(), self.sched.pending_len()),
            )?;
        }
        self.drain_and_verify(step)
    }

    fn state_key(&self) -> SchedStateKey {
        let pool = &self.sched.runner.pool;
        let mut live: Vec<(usize, usize, bool, u8)> = self
            .tracks
            .iter()
            .filter(|t| t.finish_count == 0)
            .map(|t| {
                let fr_code = match t.finish_reason {
                    None => 0,
                    Some(FinishReason::Stop) => 1,
                    Some(FinishReason::Length) => 2,
                    Some(FinishReason::Cancelled) => 3,
                };
                (t.prev_completion, t.max_tokens, t.cancelled, fr_code)
            })
            .collect();
        live.sort_unstable();
        (
            self.sched.running_len(),
            self.sched.pending_len(),
            pool.active_dsa_blocks(),
            pool.free_swa_rings(),
            pool.cached_idle_dsa_blocks(),
            live,
        )
    }
}

pub fn run_bmc_sched() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_sched_exhaustive";
    let mut visited: BTreeSet<SchedStateKey> = BTreeSet::new();
    let mut queue: VecDeque<Vec<SchedAction>> = VecDeque::new();
    let mut init = SchedWorld::new();
    init.drain_and_verify(0)?;
    visited.insert(init.state_key());
    queue.push_back(Vec::new());

    let mut transitions = 0u64;
    let mut total_rollbacks = 0u64;
    let mut total_oom = 0u64;
    let mut total_cancels = 0u64;

    while let Some(trace) = queue.pop_front() {
        if trace.len() >= SCHED_MAX_DEPTH {
            continue;
        }
        for &act in SCHED_ACTIONS {
            let mut w = SchedWorld::new();
            for &prev in &trace {
                let _ = w.apply(prev, transitions)?;
            }
            let pre_rb = w.sched.runner.spec_rollbacks;
            let pre_oom = w.preempt_or_oom;
            let pre_can = w.cancels;
            let changed = w.apply(act, transitions)?;
            transitions += 1;
            total_rollbacks += w.sched.runner.spec_rollbacks - pre_rb;
            total_oom += w.preempt_or_oom - pre_oom;
            total_cancels += w.cancels - pre_can;
            if !changed {
                continue;
            }
            let key = w.state_key();
            if visited.len() < SCHED_MAX_STATES && visited.insert(key) {
                let mut next_trace = Vec::with_capacity(trace.len() + 1);
                next_trace.extend_from_slice(&trace);
                next_trace.push(act);
                queue.push_back(next_trace);
                w.drain_to_idle_and_verify(transitions)?;
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 40
            && transitions >= 250
            && total_rollbacks > 0
            && total_oom > 0
            && total_cancels > 0,
        "BMC ti-sched BFS exhaustively covered spec rollbacks, OOM aborts, cancellations, and zero-leak idle drains",
        || {
            format!(
                "states={} trans={transitions} rb={total_rollbacks} oom={total_oom} cancels={total_cancels}",
                visited.len()
            )
        },
    )?;

    let c_target = [4.0f32, 3.6, 1.2, -0.5];
    let c_draft = [2.0f32, 0.0, 0.4, -1.0];
    let mut c_ok = SamplingParams::default().contrastive_beta == 0.0
        && !SamplingParams::default().has_contrastive_beta()
        && CONTRASTIVE_BETA_MAX == 10.0
        && CONTRASTIVE_PROB_FLOOR == 1e-6;
    for &b in &[0.0f32, -0.0, -0.25, f32::NAN, f32::INFINITY] {
        let adj = apply_contrastive_logits(&c_target, &c_draft, b);
        c_ok &= adj
            .iter()
            .zip(c_target.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits());
        let mut r0 = 77u64;
        let mut r1 = 77u64;
        let sp = SamplingParams {
            contrastive_beta: b,
            ..Default::default()
        };
        c_ok &= !sp.has_contrastive_beta()
            && sample_token(&c_target, &sp, &mut r0)
                == sample_token_contrastive(&c_target, &c_draft, &sp, &mut r1);
    }
    let adj_pos = apply_contrastive_logits(&c_target, &c_draft, 0.5);
    let mut r_c = 1u64;
    let tok_c = sample_token_contrastive(
        &c_target,
        &c_draft,
        &SamplingParams {
            contrastive_beta: 0.5,
            ..Default::default()
        },
        &mut r_c,
    );
    let cand_b = DraftCandidate {
        token_id: 0,
        q_dist: vec![(0, 0.75), (1, 0.25)],
    };
    let adj_cand = apply_contrastive_draft_candidate(&c_target, &cand_b, 0.5);
    let adj_comp = apply_contrastive_draft_candidate_compact(
        &[(0, c_target[0]), (1, c_target[1])],
        &cand_b,
        0.5,
    );
    let ln_tol = if cfg!(miri) { 1e-4 } else { 1e-6 };
    c_ok &= (adj_pos[0] - 3.0).abs() <= 1e-6
        && (adj_pos[1] - 3.6).abs() <= 1e-6
        && tok_c == 1
        && (adj_cand[0] - adj_comp[0].1).abs() <= ln_tol
        && (adj_cand[1] - adj_comp[1].1).abs() <= ln_tol
        && adj_cand[0] < c_target[0];
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        c_ok,
        "BMC contrastive decoding enforces beta==0 bit-exact no-op and exact target - beta * draft adjustment",
        || format!("adj={adj_pos:?} tok={tok_c} cand={adj_cand:?}"),
    )?;

    Ok(BmcStats {
        states_explored: visited.len() as u64 + 6,
        transitions_checked: transitions + 6,
        checks_passed: transitions + 2,
    })
}

#[derive(Clone)]
struct KvR2GoldenState {
    policy: KvR2Policy,
    tokens: Vec<u16>,
    r2_rows: [Option<(u16, u16)>; 4],
    pending_even: Option<u16>,
    stash_toks: Vec<u16>,
    next_tok: u16,
}

impl KvR2GoldenState {
    fn new() -> Self {
        Self {
            policy: KvR2Policy::with_exact_caps(8, 4, 12, 3),
            tokens: Vec::new(),
            r2_rows: [None; 4],
            pending_even: None,
            stash_toks: Vec::new(),
            next_tok: 1,
        }
    }

    fn verify(&self, step: u64) -> Result<(), SimFailure> {
        let scenario = "bmc_moe_kv_r2_exhaustive";
        self.policy
            .verify_invariants()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, step, "KvR2Policy::verify_invariants", e))?;
        let seq_len = self.policy.seq_len();
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            self.tokens.len() == seq_len
                && self.policy.has_pending_even_state() == ((seq_len & 1) == 1)
                && self.stash_toks.len() == self.policy.stashed_nt(),
            "KvR2Policy seq_len, parity, and stash length match golden oracle",
            || {
                format!(
                    "seq={seq_len} toks={} stashed={}/{}",
                    self.tokens.len(),
                    self.stash_toks.len(),
                    self.policy.stashed_nt()
                )
            },
        )?;
        for b in 0..(seq_len / 2) {
            let exp = Some((self.tokens[2 * b], self.tokens[2 * b + 1]));
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                self.r2_rows[b] == exp,
                "every committed r=2 compressed row holds exact golden (even, odd) token pair",
                || format!("row={b} got={:?} exp={exp:?} seq={seq_len}", self.r2_rows[b]),
            )?;
        }
        if (seq_len & 1) == 1 {
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                self.pending_even == Some(self.tokens[seq_len - 1]),
                "odd seq_len retains exact golden pending even token",
                || format!("got={:?} exp={:?}", self.pending_even, self.tokens.last()),
            )?;
        }
        Ok(())
    }

    fn verify_negative_transitions(&self, step: u64) -> Result<u64, SimFailure> {
        let scenario = "bmc_moe_kv_r2_exhaustive";
        let seq = self.policy.seq_len();
        let orig = self.policy.clone();

        let mut p = orig.clone();
        let e1 = p.begin_spec_stash(seq, 0).is_err() && p == orig;
        let e2 = p.begin_spec_stash(seq, 4).is_err() && p == orig;
        let e3 = p.begin_spec_stash(seq + 1, 1).is_err() && p == orig;
        let e4 = p.rewind_even(1).is_err() && p == orig;
        let e5 = p.rewind_even(seq + 2).is_err() && p == orig;
        let mut extra_ok = true;
        if let Some(st) = orig.stash() {
            extra_ok &= p.begin_spec_stash(seq, 1).is_err() && p == orig;
            extra_ok &= p.advance_non_spec(seq, 1).is_err() && p == orig;
            extra_ok &= p.commit_spec(seq + 1, seq).is_err() && p == orig;
            extra_ok &= p.commit_spec(seq, seq + st.nt() + 1).is_err() && p == orig;
        } else {
            extra_ok &= p.commit_spec(seq, seq + 1).is_err() && p == orig;
        }
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            e1 && e2 && e3 && e4 && e5 && extra_ok && p.verify_invariants().is_ok(),
            "all invalid KvR2Policy transitions return Err without mutating state",
            || format!("e1={e1} e2={e2} e3={e3} e4={e4} e5={e5} extra={extra_ok}"),
        )?;
        Ok(1)
    }
}

fn run_bmc_kv_r2() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_moe_kv_r2_exhaustive";
    let mut visited: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut queue: VecDeque<KvR2GoldenState> = VecDeque::new();
    let init = KvR2GoldenState::new();
    init.verify(0)?;
    visited.insert((init.policy.seq_len(), init.policy.stashed_nt()));
    queue.push_back(init);

    let mut transitions = 0u64;
    let mut checks = 1u64;

    while let Some(st) = queue.pop_front() {
        checks += st.verify_negative_transitions(transitions)?;
        let seq = st.policy.seq_len();

        for nt in 1..=3usize {
            let mut next = st.clone();
            if let Ok(pairs) = next.policy.advance_non_spec(seq, nt) {
                let mut chunk = Vec::with_capacity(nt);
                for _ in 0..nt {
                    chunk.push(next.next_tok);
                    next.next_tok = next.next_tok.wrapping_add(1);
                }
                for pair in pairs {
                    let t0 = if pair.even_pos >= seq {
                        chunk[pair.even_pos - seq]
                    } else {
                        next.pending_even.expect("odd start must have pending_even")
                    };
                    let t1 = chunk[pair.odd_pos - seq];
                    next.r2_rows[pair.comp_row] = Some((t0, t1));
                }
                next.tokens.extend_from_slice(&chunk);
                if next.policy.has_pending_even_state() {
                    next.pending_even = Some(*chunk.last().unwrap());
                } else {
                    next.pending_even = None;
                }
                transitions += 1;
                next.verify(transitions)?;
                checks += 1;
                let key = (next.policy.seq_len(), next.policy.stashed_nt());
                if visited.insert(key) {
                    queue.push_back(next);
                }
            }
        }

        for nt in 1..=3usize {
            let mut next = st.clone();
            if next.policy.begin_spec_stash(seq, nt).is_ok() {
                let pairs = next.policy.plan_r2_compress_pairs(seq, nt);
                let mut chunk = Vec::with_capacity(nt);
                for _ in 0..nt {
                    chunk.push(next.next_tok);
                    next.next_tok = next.next_tok.wrapping_add(1);
                }
                for pair in pairs {
                    let t0 = if pair.even_pos >= seq {
                        chunk[pair.even_pos - seq]
                    } else {
                        next.pending_even.expect("odd start must have pending_even")
                    };
                    let t1 = chunk[pair.odd_pos - seq];
                    next.r2_rows[pair.comp_row] = Some((t0, t1));
                }
                next.stash_toks = chunk;
                transitions += 1;
                next.verify(transitions)?;
                checks += 1;
                let key = (next.policy.seq_len(), next.policy.stashed_nt());
                if visited.insert(key) {
                    queue.push_back(next);
                }
            }
        }

        if let Some(stashed) = st.policy.stash() {
            for accepted in 0..=stashed.nt() {
                let mut next = st.clone();
                let new_len = seq + accepted;
                let act = next.policy.commit_spec(seq, new_len).map_err(|e| {
                    SimFailure::new(SUITE, scenario, 0, transitions, "valid commit_spec", e)
                })?;
                next.tokens.extend_from_slice(&next.stash_toks[..accepted]);
                match act {
                    SpecR2CommitAction::NoPending => next.pending_even = None,
                    SpecR2CommitAction::KeepExisting => {}
                    SpecR2CommitAction::RestoreFromStash { row } => {
                        next.pending_even = Some(next.stash_toks[row]);
                    }
                }
                next.stash_toks.clear();
                transitions += 1;
                next.verify(transitions)?;
                checks += 1;
                let key = (next.policy.seq_len(), next.policy.stashed_nt());
                if visited.insert(key) {
                    queue.push_back(next);
                }
            }
        }

        for target in (0..=seq).step_by(2) {
            let mut next = st.clone();
            next.policy.rewind_even(target).map_err(|e| {
                SimFailure::new(SUITE, scenario, 0, transitions, "valid rewind_even", e)
            })?;
            next.tokens.truncate(target);
            next.pending_even = None;
            next.stash_toks.clear();
            transitions += 1;
            next.verify(transitions)?;
            checks += 1;
            let key = (next.policy.seq_len(), next.policy.stashed_nt());
            if visited.insert(key) {
                queue.push_back(next);
            }
        }

        let mut rst = st.clone();
        rst.policy.reset();
        rst.tokens.clear();
        rst.r2_rows = [None; 4];
        rst.pending_even = None;
        rst.stash_toks.clear();
        transitions += 1;
        rst.verify(transitions)?;
        checks += 1;
        let key = (rst.policy.seq_len(), rst.policy.stashed_nt());
        if visited.insert(key) {
            queue.push_back(rst);
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() == 30 && transitions >= 150,
        "KvR2Policy exhaustive BFS visited 100% of reachable (seq_len, stashed_nt) states for cap=8, max_spec_m=3",
        || format!("states={} trans={transitions}", visited.len()),
    )?;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: checks + 1,
    })
}

type VcacheStateKey = (
    bool,
    Vec<(Vec<(u16, u16)>, Vec<bool>)>,
    Vec<(usize, Vec<i32>, Vec<bool>, Vec<u8>)>,
    Vec<(usize, usize, usize, usize)>,
);

fn vcache_state_key(policy: &VcachePolicy, in_flight: &[PromoteCmd]) -> VcacheStateKey {
    let pools = policy
        .pools()
        .iter()
        .map(|p| (p.slot_owner.clone(), p.promoting_slot.clone()))
        .collect();
    let layers = policy
        .layers()
        .iter()
        .map(|l| {
            let score_buckets: Vec<u8> = l
                .ema_score
                .iter()
                .map(|&v| ((v * 2.0).min(8.0) as u8).min(8))
                .collect();
            (
                l.resident_count,
                l.exp_to_slot.clone(),
                l.promoting_exp.clone(),
                score_buckets,
            )
        })
        .collect();
    let mut cmds: Vec<(usize, usize, usize, usize)> = in_flight
        .iter()
        .map(|c| (c.pool_idx, c.slot, c.new_il, c.new_eid))
        .collect();
    cmds.sort_unstable();
    (policy.deterministic, pools, layers, cmds)
}

fn verify_vcache_bmc_state(
    policy: &VcachePolicy,
    in_flight: &[PromoteCmd],
    mode: VcacheMode,
    total_slots: usize,
    floor: usize,
    step: u64,
) -> Result<(), SimFailure> {
    let scenario = "bmc_moe_vcache_exhaustive";
    policy.verify_invariants().map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, step, "VcachePolicy::verify_invariants", e)
    })?;
    let counts = policy.per_layer_resident_counts();
    let sum: usize = counts.iter().sum();
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        sum == total_slots
            && counts.iter().all(|&c| c >= floor)
            && (mode != VcacheMode::Uniform
                || (policy.cross_layer_swaps == 0 && counts.iter().all(|&c| c == 2))),
        "VcachePolicy maintains slot conservation, floor, and Uniform zero cross-layer swaps",
        || format!("mode={mode:?} counts={counts:?} xswaps={}", policy.cross_layer_swaps),
    )?;
    let mut seen_slot = BTreeSet::new();
    let mut seen_exp = BTreeSet::new();
    for cmd in in_flight {
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            seen_slot.insert((cmd.pool_idx, cmd.slot))
                && seen_exp.insert((cmd.new_il, cmd.new_eid))
                && policy.pools()[cmd.pool_idx].promoting_slot[cmd.slot]
                && policy.layers()[cmd.new_il].promoting_exp[cmd.new_eid]
                && policy.lookup_slot(cmd.new_il, cmd.new_eid).is_none(),
            "in-flight PromoteCmds match promoting_slot/promoting_exp bijection",
            || format!("cmd={cmd:?}"),
        )?;
    }
    let total_prom_slots: usize = policy
        .pools()
        .iter()
        .map(|p| p.promoting_slot.iter().filter(|&&f| f).count())
        .sum();
    check_invariant(
        SUITE,
        scenario,
        0,
        step,
        total_prom_slots == in_flight.len(),
        "total promoting_slot flags equal exact in_flight PromoteCmd count",
        || format!("flags={total_prom_slots} in_flight={}", in_flight.len()),
    )?;
    Ok(())
}

fn run_bmc_vcache_mode(
    mode: VcacheMode,
    max_states: usize,
    max_depth: usize,
) -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_moe_vcache_exhaustive";
    let init = VcachePolicy::from_per_layer_slots(
        &[4096, 4096],
        &[2, 2],
        4,
        None,
        VcachePolicyConfig {
            mode,
            min_floor_slots: 1,
            max_swaps_per_layer: 1,
            admit_min_score: 0.0,
            ema_decay_override: None,
            deterministic: false,
        },
    );
    verify_vcache_bmc_state(&init, &[], mode, 4, 1, 0)?;

    let mut visited: BTreeSet<VcacheStateKey> = BTreeSet::new();
    let mut queue: VecDeque<(VcachePolicy, Vec<PromoteCmd>, usize)> = VecDeque::new();
    visited.insert(vcache_state_key(&init, &[]));
    queue.push_back((init, Vec::new(), 0));

    let mut transitions = 0u64;
    let mut cross_swaps_seen = 0u64;
    let mut ooo_completions = 0u64;

    while let Some((pol, inflight, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }

        for il in 0..2usize {
            for eid in 0..4usize {
                let mut next_pol = pol.clone();
                let mut next_in = inflight.clone();
                let cmds = next_pol.record_and_plan_promotions(il, &[eid], true, 1, 0.98, 1.10);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    transitions,
                    cmds.len() <= 1,
                    "VcachePolicy planned promotions respect free_ring cap",
                    || format!("cmds={}", cmds.len()),
                )?;
                if next_pol.cross_layer_swaps > pol.cross_layer_swaps {
                    cross_swaps_seen += 1;
                }
                next_in.extend(cmds);
                transitions += 1;
                verify_vcache_bmc_state(&next_pol, &next_in, mode, 4, 1, transitions)?;
                let key = vcache_state_key(&next_pol, &next_in);
                if visited.len() < max_states && visited.insert(key) {
                    queue.push_back((next_pol, next_in, depth + 1));
                }
            }
        }

        for idx in 0..inflight.len() {
            let mut next_pol = pol.clone();
            let mut next_in = inflight.clone();
            let cmd = next_in.remove(idx);
            if inflight.len() >= 2 && idx > 0 {
                ooo_completions += 1;
            }
            next_pol.complete_promotion(cmd);
            transitions += 1;
            verify_vcache_bmc_state(&next_pol, &next_in, mode, 4, 1, transitions)?;
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                next_pol.lookup_slot(cmd.new_il, cmd.new_eid) == Some((cmd.pool_idx, cmd.slot)),
                "completed promotion is immediately visible via lookup_slot",
                || format!("cmd={cmd:?}"),
            )?;
            let drained = next_pol.drain_newly_resident();
            let mut seen_nr = BTreeSet::new();
            for (nil, neid) in drained {
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    transitions,
                    seen_nr.insert((nil, neid)) && next_pol.lookup_slot(nil, neid).is_some(),
                    "drain_newly_resident returns unique live resident entries",
                    || format!("nil={nil} neid={neid}"),
                )?;
            }
            let key = vcache_state_key(&next_pol, &next_in);
            if visited.len() < max_states && visited.insert(key) {
                queue.push_back((next_pol, next_in, depth + 1));
            }
        }

        if depth <= 1 {
            let mut zero_ring_pol = pol.clone();
            let zero_cmds = zero_ring_pol.record_and_plan_promotions(0, &[3], true, 0, 0.98, 1.10);
            transitions += 1;
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                zero_cmds.is_empty(),
                "zero free_ring suppresses all promotion planning cleanly",
                || format!("zero_cmds={}", zero_cmds.len()),
            )?;
            verify_vcache_bmc_state(&zero_ring_pol, &inflight, mode, 4, 1, transitions)?;

            let mut det_pol = pol.clone();
            det_pol.set_deterministic(true);
            let sw = det_pol.swaps;
            let tk = det_pol.tick();
            let frozen = det_pol.record_and_plan_promotions(0, &[3], true, 2, 0.98, 1.10);
            transitions += 1;
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                frozen.is_empty() && det_pol.swaps == sw && det_pol.tick() == tk,
                "deterministic mode freezes VcachePolicy swaps and tick",
                || format!("frozen={} swaps={}/{sw}", frozen.len(), det_pol.swaps),
            )?;
            verify_vcache_bmc_state(&det_pol, &inflight, mode, 4, 1, transitions)?;
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 32
            && transitions >= 200
            && (mode != VcacheMode::Global || (cross_swaps_seen > 0 && ooo_completions > 0)),
        "BMC VcachePolicy BFS exercised promotions, cross-layer steals, and out-of-order DMA completions",
        || {
            format!(
                "mode={mode:?} states={} trans={transitions} xswaps={cross_swaps_seen} ooo={ooo_completions}",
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

type DaxThrottleStateKey = (DaxThrottleMode, i32, bool, Vec<(u64, u32)>);

fn dax_throttle_state_key(t: &DaxThermalThrottle) -> DaxThrottleStateKey {
    (
        t.mode(),
        t.last_temp_c(),
        t.media_all_ok(),
        t.window_slots(),
    )
}

pub fn run_bmc_dax_throttle() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_dax_throttle_exhaustive";
    let cfg = DaxThrottleConfig {
        max_read_mb_per_s: 12_000,
        throttle_temp_c: 72,
        resume_temp_c: 68,
        critical_temp_c: 77,
        window_epochs: 2,
        epoch_ms: 25,
        max_cold_experts_nominal: 8,
        max_cold_experts_paced: 4,
        max_cold_experts_thermal: 2,
    };
    let init = DaxThermalThrottle::new(cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "DaxThermalThrottle::new", e))?;
    init.verify_invariants()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 0, "DaxThermalThrottle::verify_invariants", e))?;

    const BYTES_TIERS: [u64; 3] = [0, 200_000_000, 400_000_000];
    const TEMPS: [i32; 5] = [65, 68, 70, 72, 77];
    const MEDIA_OKS: [bool; 2] = [true, false];
    const MAX_STATES: usize = 600;
    const MAX_DEPTH: usize = 6;

    let mut visited: BTreeSet<DaxThrottleStateKey> = BTreeSet::new();
    let mut queue: VecDeque<(DaxThermalThrottle, usize)> = VecDeque::new();
    visited.insert(dax_throttle_state_key(&init));
    queue.push_back((init, 0));

    let mut transitions = 0u64;
    let mut saw_nominal = false;
    let mut saw_paced = false;
    let mut saw_thermal = false;
    let mut saw_halt = false;
    let mut saw_hysteresis_hold = false;
    let mut saw_hysteresis_release = false;

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= MAX_DEPTH {
            continue;
        }
        let prev_mode = cur.mode();

        for &bytes in &BYTES_TIERS {
            for &temp_c in &TEMPS {
                for &media_ok in &MEDIA_OKS {
                    let mut next = cur.clone();
                    let dec = next.observe_epoch(bytes, 25, temp_c, media_ok);
                    transitions += 1;
                    next.verify_invariants().map_err(|e| {
                        SimFailure::new(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            "DaxThermalThrottle::verify_invariants",
                            e,
                        )
                    })?;
                    match dec.mode {
                        DaxThrottleMode::Nominal => saw_nominal = true,
                        DaxThrottleMode::BandwidthPaced => saw_paced = true,
                        DaxThrottleMode::ThermalThrottled => {
                            saw_thermal = true;
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                transitions,
                                dec.pace_delay_us
                                    == thermal_pace_delay_us(temp_c, cfg.throttle_temp_c),
                                "ThermalThrottled pace_delay_us matches smooth proportional curve",
                                || {
                                    format!(
                                        "temp={temp_c} got={} exp={}",
                                        dec.pace_delay_us,
                                        thermal_pace_delay_us(temp_c, cfg.throttle_temp_c)
                                    )
                                },
                            )?;
                        }
                        DaxThrottleMode::ThermalHalt => saw_halt = true,
                    }
                    if media_ok
                        && temp_c == 70
                        && matches!(
                            prev_mode,
                            DaxThrottleMode::ThermalThrottled | DaxThrottleMode::ThermalHalt
                        )
                    {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            dec.mode == DaxThrottleMode::ThermalThrottled,
                            "hysteresis holds ThermalThrottled at 70 C (> resume 68 C)",
                            || format!("prev={prev_mode:?} got={dec:?}"),
                        )?;
                        saw_hysteresis_hold = true;
                    }
                    if media_ok
                        && temp_c <= 68
                        && matches!(
                            prev_mode,
                            DaxThrottleMode::ThermalThrottled | DaxThrottleMode::ThermalHalt
                        )
                    {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            matches!(
                                dec.mode,
                                DaxThrottleMode::Nominal | DaxThrottleMode::BandwidthPaced
                            ),
                            "cooling to <= resume_temp_c (68 C) with healthy media exits thermal modes",
                            || format!("prev={prev_mode:?} got={dec:?}"),
                        )?;
                        saw_hysteresis_release = true;
                    }
                    let key = dax_throttle_state_key(&next);
                    if visited.len() < MAX_STATES && visited.insert(key) {
                        queue.push_back((next, depth + 1));
                    }
                }
            }
        }

        let mut reset_st = cur.clone();
        reset_st.reset();
        transitions += 1;
        reset_st.verify_invariants().map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                0,
                transitions,
                "DaxThermalThrottle::verify_invariants(reset)",
                e,
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            reset_st.mode() == DaxThrottleMode::Nominal
                && reset_st.window_bytes() == 0
                && reset_st.total_epochs() == 0,
            "reset restores clean Nominal state",
            || format!("reset_st={reset_st:?}"),
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 64
            && saw_nominal
            && saw_paced
            && saw_thermal
            && saw_halt
            && saw_hysteresis_hold
            && saw_hysteresis_release,
        "BMC DaxThermalThrottle BFS exhausted all 4 modes and hysteresis hold/release transitions",
        || {
            format!(
                "states={} trans={transitions} nom={saw_nominal} paced={saw_paced} therm={saw_thermal} halt={saw_halt} hold={saw_hysteresis_hold} rel={saw_hysteresis_release}",
                visited.len()
            )
        },
    )?;

    let mut prop = DaxThermalThrottle::new(cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions + 1, "prop init", e))?;
    let expected_curve: [(i32, DaxThrottleMode, u32); 14] = [
        (65, DaxThrottleMode::Nominal, 0),
        (72, DaxThrottleMode::ThermalThrottled, 0),
        (73, DaxThrottleMode::ThermalThrottled, DEFAULT_THERMAL_PACE_OVER1_US),
        (74, DaxThrottleMode::ThermalThrottled, DEFAULT_THERMAL_PACE_OVER2_US),
        (75, DaxThrottleMode::ThermalThrottled, DEFAULT_THERMAL_PACE_OVER3_US),
        (76, DaxThrottleMode::ThermalThrottled, DEFAULT_THERMAL_PACE_OVER4_US),
        (77, DaxThrottleMode::ThermalHalt, 250_000),
        (76, DaxThrottleMode::ThermalThrottled, DEFAULT_THERMAL_PACE_OVER4_US),
        (74, DaxThrottleMode::ThermalThrottled, DEFAULT_THERMAL_PACE_OVER2_US),
        (72, DaxThrottleMode::ThermalThrottled, 0),
        (71, DaxThrottleMode::ThermalThrottled, 0),
        (70, DaxThrottleMode::ThermalThrottled, 0),
        (69, DaxThrottleMode::ThermalThrottled, 0),
        (68, DaxThrottleMode::Nominal, 0),
    ];
    let mut prev_up_pace = 0u32;
    for (ci, &(temp_c, exp_mode, exp_pace)) in expected_curve.iter().enumerate() {
        let dec = prop.observe_epoch(0, 25, temp_c, true);
        transitions += 1;
        prop.verify_invariants().map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, transitions, "prop verify_invariants", e)
        })?;
        let mono_ok = ci > 6 || dec.pace_delay_us >= prev_up_pace;
        if ci <= 6 {
            prev_up_pace = dec.pace_delay_us;
        }
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            dec.mode == exp_mode
                && dec.pace_delay_us == exp_pace
                && mono_ok
                && (dec.mode == DaxThrottleMode::Nominal || !dec.allow_bg_repack),
            "Wave A5 proportional thermal curve is monotonic up to 77C halt and 0us across 69..=72C hysteresis cooling",
            || format!("ci={ci} temp={temp_c} dec={dec:?} exp=({exp_mode:?},{exp_pace})"),
        )?;
    }
    let fn_ok = DEFAULT_THERMAL_PACE_OVER1_US == 15_000
        && DEFAULT_THERMAL_PACE_OVER2_US == 35_000
        && DEFAULT_THERMAL_PACE_OVER3_US == 75_000
        && DEFAULT_THERMAL_PACE_OVER4_US == 150_000
        && (65..=78)
            .collect::<Vec<_>>()
            .windows(2)
            .all(|w| thermal_pace_delay_us(w[1], 72) >= thermal_pace_delay_us(w[0], 72));
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        fn_ok,
        "thermal_pace_delay_us constants and monotonicity match Wave A5 spec",
        || "thermal_pace_delay_us check failed".to_string(),
    )?;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: transitions + 2,
    })
}

type DaxCachePriorStateKey = (DaxThrottleMode, bool, i32, bool, Vec<(u64, u32)>);

fn dax_cache_prior_state_key(t: &DaxThermalThrottle) -> DaxCachePriorStateKey {
    (
        t.mode(),
        t.cache_prior_active(),
        t.last_temp_c(),
        t.media_all_ok(),
        t.window_slots(),
    )
}

pub fn run_bmc_dax_cache_prior() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_dax_cache_prior_exhaustive";
    let dax_cfg = DaxThrottleConfig {
        max_read_mb_per_s: 12_000,
        throttle_temp_c: 72,
        resume_temp_c: 68,
        critical_temp_c: 77,
        window_epochs: 2,
        epoch_ms: 25,
        max_cold_experts_nominal: 10,
        max_cold_experts_paced: 4,
        max_cold_experts_thermal: 2,
    };
    let cp_def = DaxCachePriorConfig::default();
    let cp_forced = DaxCachePriorConfig::forced_2x();
    let cp_off = DaxCachePriorConfig::disabled();

    let mut checks = 0u64;
    let mut transitions = 0u64;

    let bad_cp_cfgs = [
        DaxCachePriorConfig {
            protected_top_k: 0,
            ..cp_def
        },
        DaxCachePriorConfig {
            bonus_bps: 9_999,
            ..cp_def
        },
        DaxCachePriorConfig {
            resume_temp_c: 70,
            trigger_temp_c: 70,
            ..cp_def
        },
        DaxCachePriorConfig {
            resume_temp_c: 71,
            trigger_temp_c: 70,
            ..cp_def
        },
        DaxCachePriorConfig {
            trigger_temp_c: 72,
            ..cp_def
        },
        DaxCachePriorConfig {
            trigger_temp_c: 73,
            ..cp_def
        },
    ];
    let disabled_arbitrary = DaxCachePriorConfig {
        enabled: false,
        protected_top_k: 0,
        bonus_bps: 0,
        trigger_temp_c: 99,
        resume_temp_c: 99,
        skip_layers: 0,
        force_active: true,
    };
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        cp_def.trigger_temp_c == DEFAULT_CACHE_PRIOR_TEMP_C
            && cp_def.resume_temp_c == DEFAULT_CACHE_PRIOR_RESUME_TEMP_C
            && cp_def.protected_top_k == DEFAULT_CACHE_PRIOR_PROTECTED_K
            && cp_def.bonus_bps == DEFAULT_CACHE_PRIOR_BONUS_BPS
            && cp_def.skip_layers == DEFAULT_CACHE_PRIOR_SKIP_LAYERS
            && cp_def.validate_with_dax(&dax_cfg).is_ok()
            && cp_forced.validate_with_dax(&dax_cfg).is_ok()
            && cp_off.validate_with_dax(&dax_cfg).is_ok()
            && disabled_arbitrary.validate_with_dax(&dax_cfg).is_ok()
            && bad_cp_cfgs
                .iter()
                .all(|c| c.validate_with_dax(&dax_cfg).is_err()),
        "DaxCachePriorConfig pins defaults and rejects invalid thresholds, bonus, or protected_k",
        || format!("cp_def={cp_def:?}"),
    )?;
    checks += 1;

    let mut ramp = DaxThermalThrottle::new_with_cache_prior(dax_cfg, cp_def).map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, 2, "new_with_cache_prior ramp", e)
    })?;
    for temp_c in 65..=79 {
        let _ = ramp.observe_epoch(50_000_000, 25, temp_c, true);
        transitions += 1;
        ramp.verify_invariants().map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, transitions, "ramp up invariants", e)
        })?;
        let (exp_state, exp_cp) = if temp_c < 70 {
            (DaxThrottleState::Nominal, false)
        } else if temp_c < 72 {
            (DaxThrottleState::CachePrior, true)
        } else if temp_c < 77 {
            (DaxThrottleState::ThermalThrottled, true)
        } else {
            (DaxThrottleState::ThermalHalt, false)
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            ramp.state() == exp_state && ramp.cache_prior_active() == exp_cp,
            "temperature ramp up 65..=79C follows exact Nominal -> CachePrior -> ThermalThrottled -> ThermalHalt transitions",
            || {
                format!(
                    "temp={temp_c} got=({:?}, {}) exp=({exp_state:?}, {exp_cp})",
                    ramp.state(),
                    ramp.cache_prior_active()
                )
            },
        )?;
        checks += 1;
    }
    for temp_c in (65..=79).rev() {
        let _ = ramp.observe_epoch(50_000_000, 25, temp_c, true);
        transitions += 1;
        ramp.verify_invariants().map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, transitions, "ramp down invariants", e)
        })?;
        let (exp_state, exp_cp) = if temp_c >= 77 {
            (DaxThrottleState::ThermalHalt, false)
        } else if temp_c > 68 {
            (DaxThrottleState::ThermalThrottled, true)
        } else if temp_c == 68 {
            (DaxThrottleState::CachePrior, true)
        } else {
            (DaxThrottleState::Nominal, false)
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            ramp.state() == exp_state && ramp.cache_prior_active() == exp_cp,
            "temperature ramp down 79..=65C preserves ThermalThrottled (>68C) and CachePrior (>67C) hysteresis cleanly",
            || {
                format!(
                    "temp={temp_c} got=({:?}, {}) exp=({exp_state:?}, {exp_cp})",
                    ramp.state(),
                    ramp.cache_prior_active()
                )
            },
        )?;
        checks += 1;
    }

    let init = DaxThermalThrottle::new_with_cache_prior(dax_cfg, cp_def).map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, 100, "new_with_cache_prior bfs", e)
    })?;
    const CP_BYTES_TIERS: [u64; 2] = [0, 400_000_000];
    const CP_TEMPS: [i32; 6] = [65, 67, 68, 70, 72, 77];
    const CP_MEDIA_OKS: [bool; 2] = [true, false];
    const CP_MAX_STATES: usize = 320;
    const CP_MAX_DEPTH: usize = 5;

    let mut visited: BTreeSet<DaxCachePriorStateKey> = BTreeSet::new();
    let mut queue: VecDeque<(DaxThermalThrottle, usize)> = VecDeque::new();
    visited.insert(dax_cache_prior_state_key(&init));
    queue.push_back((init, 0));

    let mut saw_nominal = false;
    let mut saw_paced = false;
    let mut saw_cache_prior = false;
    let mut saw_thermal = false;
    let mut saw_halt = false;
    let mut saw_cp_hold = false;
    let mut saw_cp_release = false;

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= CP_MAX_DEPTH {
            continue;
        }
        let prev_cp = cur.cache_prior_active();
        for &bytes in &CP_BYTES_TIERS {
            for &temp_c in &CP_TEMPS {
                for &media_ok in &CP_MEDIA_OKS {
                    let mut next = cur.clone();
                    let dec = next.observe_epoch(bytes, 25, temp_c, media_ok);
                    transitions += 1;
                    next.verify_invariants().map_err(|e| {
                        SimFailure::new(SUITE, scenario, 0, transitions, "bfs verify_invariants", e)
                    })?;
                    let st = next.state();
                    match st {
                        DaxThrottleState::Nominal => saw_nominal = true,
                        DaxThrottleState::BandwidthPaced => saw_paced = true,
                        DaxThrottleState::CachePrior => saw_cache_prior = true,
                        DaxThrottleState::ThermalThrottled => saw_thermal = true,
                        DaxThrottleState::ThermalHalt => saw_halt = true,
                    }
                    if dec.mode == DaxThrottleMode::ThermalHalt {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            !next.cache_prior_active() && st == DaxThrottleState::ThermalHalt,
                            "ThermalHalt always deactivates cache_prior_active",
                            || format!("next={next:?}"),
                        )?;
                    }
                    if media_ok && temp_c == 68 && prev_cp {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            next.cache_prior_active() && st == DaxThrottleState::CachePrior,
                            "CachePrior hysteresis holds at 68C (> resume 67C)",
                            || format!("next={next:?}"),
                        )?;
                        saw_cp_hold = true;
                    }
                    if media_ok && temp_c <= 67 && prev_cp {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            transitions,
                            !next.cache_prior_active(),
                            "CachePrior hysteresis releases at <= 67C",
                            || format!("next={next:?}"),
                        )?;
                        saw_cp_release = true;
                    }
                    let key = dax_cache_prior_state_key(&next);
                    if visited.len() < CP_MAX_STATES && visited.insert(key) {
                        queue.push_back((next, depth + 1));
                    }
                }
            }
        }
        let mut reset_st = cur.clone();
        reset_st.reset();
        transitions += 1;
        reset_st.verify_invariants().map_err(|e| {
            SimFailure::new(SUITE, scenario, 0, transitions, "bfs reset invariants", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            reset_st.state() == DaxThrottleState::Nominal
                && !reset_st.cache_prior_active()
                && reset_st.cache_prior_epochs() == 0,
            "reset restores Nominal with inactive cache_prior",
            || format!("reset_st={reset_st:?}"),
        )?;
        checks += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        visited.len() >= 64
            && saw_nominal
            && saw_paced
            && saw_cache_prior
            && saw_thermal
            && saw_halt
            && saw_cp_hold
            && saw_cp_release,
        "BMC DaxCachePrior BFS reached all 5 DaxThrottleState modes and CachePrior hysteresis hold/release",
        || {
            format!(
                "states={} nom={saw_nominal} paced={saw_paced} cp={saw_cache_prior} therm={saw_thermal} halt={saw_halt} hold={saw_cp_hold} rel={saw_cp_release}",
                visited.len()
            )
        },
    )?;
    checks += 1;

    let mut forced = DaxThermalThrottle::new_with_cache_prior(dax_cfg, cp_forced).map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, transitions + 1, "forced_2x init", e)
    })?;
    forced.verify_invariants().map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, transitions + 2, "forced_2x inv", e)
    })?;
    let _ = forced.observe_epoch(0, 25, 65, true);
    let active_at_65 = forced.cache_prior_active() && forced.state() == DaxThrottleState::CachePrior;
    let _ = forced.observe_epoch(0, 25, 77, true);
    let halted_at_77 = !forced.cache_prior_active() && forced.state() == DaxThrottleState::ThermalHalt;
    let _ = forced.observe_epoch(0, 25, 65, true);
    let resumed_at_65 = forced.cache_prior_active() && forced.state() == DaxThrottleState::CachePrior;
    let mut step_grid_ok = true;
    for &det in &[false, true] {
        for &allow_dax in &[false, true] {
            for &is_prefill in &[false, true] {
                for layer_idx in 0..=4usize {
                    let sd = forced.cache_prior_decision_for_step(det, allow_dax, is_prefill, layer_idx);
                    let exp = !det
                        && allow_dax
                        && !is_prefill
                        && layer_idx >= (DEFAULT_CACHE_PRIOR_SKIP_LAYERS as usize);
                    if sd.cache_prior_active != exp {
                        step_grid_ok = false;
                    }
                }
            }
        }
    }
    forced.set_cache_prior_config(cp_def).map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, transitions + 3, "set_cache_prior_config def", e)
    })?;
    let cleared_on_switch = !forced.cache_prior_active() && forced.verify_invariants().is_ok();
    forced.set_cache_prior_config(cp_off).map_err(|e| {
        SimFailure::new(SUITE, scenario, 0, transitions + 4, "set_cache_prior_config off", e)
    })?;
    let off_ok = !forced.cache_prior_active() && forced.verify_invariants().is_ok();
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 5,
        active_at_65 && halted_at_77 && resumed_at_65 && step_grid_ok && cleared_on_switch && off_ok,
        "forced_2x, set_cache_prior_config, and cache_prior_decision_for_step enforce deterministic/prefill/non-DAX/skip-layer gates",
        || {
            format!(
                "a65={active_at_65} h77={halted_at_77} r65={resumed_at_65} grid={step_grid_ok} sw={cleared_on_switch} off={off_ok}"
            )
        },
    )?;
    checks += 1;

    let logits = [1.4f32, 0.9, 0.7, 0.5, 0.2, 0.1, -0.1, -0.3];
    let bias = [0.05f32, -0.02, 0.04, 0.01, 0.02, 0.03, 0.0, -0.01];
    let masks = [0u32, 0b0000_0011, 0b1111_0000, 0b1010_1010, 0b1111_1111];
    for &logit_space in &[false, true] {
        for &norm_prob in &[false, true] {
            let (base_ids, base_w) = apply_cache_prior_rerank(
                &logits,
                Some(&bias),
                logit_space,
                &[0u32],
                4,
                2,
                10_000,
                norm_prob,
                3.16,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 900, "rerank base", e))?;
            for &mask in &masks {
                let (id10, w10) = apply_cache_prior_rerank(
                    &logits,
                    Some(&bias),
                    logit_space,
                    &[mask],
                    4,
                    2,
                    10_000,
                    norm_prob,
                    3.16,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, 901, "rerank 10k", e))?;
                let (id20, w20) = apply_cache_prior_rerank(
                    &logits,
                    Some(&bias),
                    logit_space,
                    &[mask],
                    4,
                    2,
                    20_000,
                    norm_prob,
                    3.16,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, 902, "rerank 20k", e))?;
                let res_cnt = |ids: &[usize]| -> usize {
                    ids.iter().filter(|&&e| ((mask >> e) & 1) != 0).count()
                };
                let w_sum: f64 = w20.iter().map(|&v| v as f64).sum();
                let sum_ok = !norm_prob || (w_sum - 3.16).abs() <= 1e-4;
                let distinct: BTreeSet<usize> = id20.iter().copied().collect();
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    903,
                    id10 == base_ids
                        && w10 == base_w
                        && id20.len() == 4
                        && distinct.len() == 4
                        && id20[..2] == base_ids[..2]
                        && res_cnt(&id20) >= res_cnt(&base_ids)
                        && sum_ok,
                    "apply_cache_prior_rerank protects top-2, is identity at 10000 bps, never reduces resident count, and renormalizes unbiasedly",
                    || format!("logit_space={logit_space} mask={mask:#b} base={base_ids:?} id20={id20:?} sum={w_sum}"),
                )?;
                checks += 1;
            }
        }
    }

    let floor_logits = [-40.0f32, -40.5, -41.0, -41.5, -42.0, -42.5, -43.0, -43.5];
    let (fl_ids, fl_w) = apply_cache_prior_rerank(
        &floor_logits,
        None,
        false,
        &[0xFFu32],
        4,
        2,
        20_000,
        true,
        3.16,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 910, "rerank floor", e))?;
    let floor_ok = fl_ids == vec![0, 1, 2, 3]
        && fl_w.iter().all(|&w| w.is_finite() && w >= 0.0 && (w as f64) <= 3.16 / CACHE_PRIOR_ROUTER_NORM_EPS);
    let err_ok = apply_cache_prior_rerank(&[], None, false, &[], 1, 1, 10_000, true, 1.0).is_err()
        && apply_cache_prior_rerank(&logits, None, false, &[0], 0, 1, 10_000, true, 1.0).is_err()
        && apply_cache_prior_rerank(&logits, None, false, &[0], 9, 2, 10_000, true, 1.0).is_err()
        && apply_cache_prior_rerank(&logits, Some(&[0.0; 3]), false, &[0], 4, 2, 10_000, true, 1.0)
            .is_err()
        && apply_cache_prior_rerank(&logits, None, false, &[0], 4, 2, 9_999, true, 1.0).is_err()
        && apply_cache_prior_rerank(&[f32::NAN; 4], None, false, &[0], 2, 1, 10_000, true, 1.0)
            .is_err()
        && apply_cache_prior_rerank(&logits, None, false, &[0], 4, 2, 10_000, true, f32::INFINITY)
            .is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        911,
        floor_ok && err_ok,
        "apply_cache_prior_rerank respects 2^-14 denominator floor and rejects malformed inputs",
        || format!("floor_ok={floor_ok} err_ok={err_ok}"),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

pub fn run_bmc_moe() -> Result<BmcStats, SimFailure> {
    let kv_r2 = run_bmc_kv_r2()?;
    let vc_global = run_bmc_vcache_mode(VcacheMode::Global, 500, 5)?;
    let vc_uniform = run_bmc_vcache_mode(VcacheMode::Uniform, 200, 4)?;
    let dax = run_bmc_dax_throttle()?;
    let dax_cp = run_bmc_dax_cache_prior()?;
    Ok(BmcStats {
        states_explored: kv_r2.states_explored
            + vc_global.states_explored
            + vc_uniform.states_explored
            + dax.states_explored
            + dax_cp.states_explored,
        transitions_checked: kv_r2.transitions_checked
            + vc_global.transitions_checked
            + vc_uniform.transitions_checked
            + dax.transitions_checked
            + dax_cp.transitions_checked,
        checks_passed: kv_r2.checks_passed
            + vc_global.checks_passed
            + vc_uniform.checks_passed
            + dax.checks_passed
            + dax_cp.checks_passed,
    })
}

pub use crate::bmc_dsv41::run_bmc_dsv41;
pub use crate::bmc_glm53::run_bmc_glm53;
pub use crate::bmc_hy4::run_bmc_hy4;
pub use crate::bmc_inkling2::run_bmc_inkling2;
pub use crate::bmc_muse::run_bmc_muse;
pub use crate::bmc_nemochonk::run_bmc_nemochonk;
pub use crate::bmc_qwen4::run_bmc_qwen4;
pub use crate::bmc_server::{
    run_bmc_server, run_bmc_server_anthropic_sse, run_bmc_server_openai_sse,
};
pub use crate::hy41_gguf_oracle::run_bmc_hy41_gguf;
pub use crate::lora_dst::run_bmc_lora;
pub use crate::nemochonk_oracle::run_bmc_nemochonk_col_wdown;
pub use crate::nemosand_oracle::run_bmc_nemosand;
pub use crate::ortho_proj_oracle::run_bmc_ortho_proj;
pub use crate::ptxgen_oracle::run_bmc_ptxgen;
pub use crate::router_steer_oracle::run_bmc_router_steer;
pub use crate::wave_a10_oracle::run_bmc_wave_a10;
pub use crate::wave_a13a_oracle::run_bmc_wave_a13a;

pub fn run(_cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let kv = run_bmc_kv()?;
    let sched = run_bmc_sched()?;
    let moe = run_bmc_moe()?;
    let inkling2 = run_bmc_inkling2()?;
    let lora = run_bmc_lora()?;
    let muse = run_bmc_muse()?;
    let nemochonk = run_bmc_nemochonk()?;
    let glm53 = run_bmc_glm53()?;
    let qwen4 = run_bmc_qwen4()?;
    let dsv41 = run_bmc_dsv41()?;
    let hy4 = run_bmc_hy4()?;
    let server = run_bmc_server()?;
    let ortho = run_bmc_ortho_proj()?;
    let nemosand = run_bmc_nemosand()?;
    let router_steer = run_bmc_router_steer()?;
    let wave_a10 = run_bmc_wave_a10()?;
    let hy41_gguf = run_bmc_hy41_gguf()?;
    let nc_col_wdown = run_bmc_nemochonk_col_wdown()?;
    let ptxgen = run_bmc_ptxgen()?;
    let wave_a13a = run_bmc_wave_a13a()?;
    report.seeds_run = 20;
    report.ticks_total = kv.transitions_checked
        + sched.transitions_checked
        + moe.transitions_checked
        + inkling2.transitions_checked
        + lora.transitions_checked
        + muse.transitions_checked
        + nemochonk.transitions_checked
        + glm53.transitions_checked
        + qwen4.transitions_checked
        + dsv41.transitions_checked
        + hy4.transitions_checked
        + server.transitions_checked
        + ortho.transitions_checked
        + nemosand.transitions_checked
        + router_steer.transitions_checked
        + wave_a10.transitions_checked
        + hy41_gguf.transitions_checked
        + nc_col_wdown.transitions_checked
        + ptxgen.transitions_checked
        + wave_a13a.transitions_checked;
    report.checks_passed = kv.checks_passed
        + sched.checks_passed
        + moe.checks_passed
        + inkling2.checks_passed
        + lora.checks_passed
        + muse.checks_passed
        + nemochonk.checks_passed
        + glm53.checks_passed
        + qwen4.checks_passed
        + dsv41.checks_passed
        + hy4.checks_passed
        + server.checks_passed
        + ortho.checks_passed
        + nemosand.checks_passed
        + router_steer.checks_passed
        + wave_a10.checks_passed
        + hy41_gguf.checks_passed
        + nc_col_wdown.checks_passed
        + ptxgen.checks_passed
        + wave_a13a.checks_passed;
    Ok(report)
}
