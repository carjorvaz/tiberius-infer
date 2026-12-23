mod batch;
mod spec;

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::mpsc::SyncSender;
use std::sync::Arc;

use ti_kv::{logical_blocks_for_request, KvPageBudget, KvPageReservation, SeqKvState};

use crate::metrics::{
    EngineMetrics, FinishReason, Priority, PromptProgress, SchedulerConfig, SharedPromptProgress,
    StepDelta, StepEvent,
};
use crate::runner::{ModelRunner, RequestAdapter, RequestOptions, RequestSubmission};
use crate::sampling::{PenaltyTracker, SamplingParams};
use crate::think_guard::{
    detect_think_passage_loop, detect_think_repetition_loop, ThinkBuffers, ThinkGuardChannelRules,
    ThinkGuardConfig, ThinkGuardEligibility, ThinkGuardState, ThinkGuardTrigger, ThinkOpenWindow,
    THINK_LOOP_TAIL_CAP, THINK_PASSAGE_CHECK_STRIDE, THINK_PASSAGE_HISTORY_CAP,
    THINK_PASSAGE_WINDOW,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum RequestPhase {
    Prefill { cursor: usize },
    Inject {
        tokens: Vec<i32>,
        cursor: usize,
        emit_from: usize,
    },
    Decode { next_token: i32 },
    AwaitingSample,
}

struct PreemptedRequest {
    req_id: u64,
    priority: Priority,
    adapter: RequestAdapter,
    think_budget_tokens: Option<usize>,
    orig_prompt_len: usize,
    orig_cached_tokens: usize,
    replay_tokens: Vec<i32>,
    resume_inject: Option<(Vec<i32>, usize)>,
    think_guard: ThinkGuardState,
    think_open_window: ThinkOpenWindow,
    penalty_tracker: PenaltyTracker,
    completion_tokens: usize,
    sampling: SamplingParams,
    rng_state: u64,
    tx: SyncSender<StepDelta>,
    budget_deferred: bool,
}

enum PendingRequest {
    Fresh {
        sub: RequestSubmission,
        adapter: RequestAdapter,
        think_budget_tokens: Option<usize>,
        spliced: bool,
        budget_deferred: bool,
    },
    Replay(PreemptedRequest),
}

impl PendingRequest {
    #[inline]
    fn req_id(&self) -> u64 {
        match self {
            Self::Fresh { sub, .. } => sub.req_id,
            Self::Replay(r) => r.req_id,
        }
    }

    #[inline]
    fn priority(&self) -> Priority {
        match self {
            Self::Fresh { sub, .. } => sub.priority,
            Self::Replay(r) => r.priority,
        }
    }

    #[inline]
    fn adapter(&self) -> RequestAdapter {
        match self {
            Self::Fresh { adapter, .. } => *adapter,
            Self::Replay(r) => r.adapter,
        }
    }

    #[inline]
    fn is_replay(&self) -> bool {
        matches!(self, Self::Replay(_))
    }

    #[inline]
    fn is_budget_deferred(&self) -> bool {
        match self {
            Self::Fresh {
                budget_deferred, ..
            } => *budget_deferred,
            Self::Replay(r) => r.budget_deferred,
        }
    }

    #[inline]
    fn mark_budget_deferred(&mut self) {
        match self {
            Self::Fresh {
                budget_deferred, ..
            } => *budget_deferred = true,
            Self::Replay(r) => r.budget_deferred = true,
        }
    }

    #[inline]
    fn prompt_tokens(&self) -> &[i32] {
        match self {
            Self::Fresh { sub, .. } => &sub.prompt_tokens,
            Self::Replay(r) => &r.replay_tokens,
        }
    }

    #[inline]
    fn sampling(&self) -> &SamplingParams {
        match self {
            Self::Fresh { sub, .. } => &sub.sampling,
            Self::Replay(r) => &r.sampling,
        }
    }

    #[inline]
    fn completion_tokens(&self) -> usize {
        match self {
            Self::Fresh { .. } => 0,
            Self::Replay(r) => r.completion_tokens,
        }
    }

    fn into_cancelled(self) -> (SyncSender<StepDelta>, StepDelta) {
        match self {
            Self::Fresh { sub, .. } => {
                let delta = StepDelta {
                    req_id: sub.req_id,
                    event: StepEvent::Finished {
                        token_id: None,
                        reason: FinishReason::Cancelled,
                    },
                    prompt_tokens: sub.prompt_tokens.len(),
                    cached_tokens: 0,
                    completion_tokens: 0,
                };
                (sub.tx, delta)
            }
            Self::Replay(r) => {
                let delta = StepDelta {
                    req_id: r.req_id,
                    event: StepEvent::Finished {
                        token_id: None,
                        reason: FinishReason::Cancelled,
                    },
                    prompt_tokens: r.orig_prompt_len,
                    cached_tokens: r.orig_cached_tokens,
                    completion_tokens: r.completion_tokens,
                };
                (r.tx, delta)
            }
        }
    }
}

struct ActiveRequest {
    req_id: u64,
    priority: Priority,
    adapter: RequestAdapter,
    think_budget_tokens: Option<usize>,
    orig_prompt_len: usize,
    orig_cached_tokens: usize,
    prompt_tokens: Vec<i32>,
    all_tokens: Vec<i32>,
    phase: RequestPhase,
    resume_inject: Option<(Vec<i32>, usize)>,
    committed_blocks: usize,
    prefill_full_blocks: usize,
    last_swa_commit_blocks: usize,
    think_guard: ThinkGuardState,
    think_open_window: ThinkOpenWindow,
    penalty_tracker: PenaltyTracker,
    completion_tokens: usize,
    kv_state: SeqKvState,
    kv_reservation: Option<KvPageReservation>,
    sampling: SamplingParams,
    rng_state: u64,
    tx: SyncSender<StepDelta>,
    admitted_seq: u64,
}

pub struct Scheduler<R: ModelRunner> {
    pub runner: R,
    pub cfg: SchedulerConfig,
    pub metrics: Arc<EngineMetrics>,
    kv_budget: Option<KvPageBudget>,
    next_admit_seq: u64,
    preempt_hold_active_target: Option<usize>,
    think_guard: Option<ThinkGuardConfig>,
    think_guard_rules: ThinkGuardChannelRules,
    progress_tracker: Option<SharedPromptProgress>,
    pending: VecDeque<PendingRequest>,
    running: Vec<ActiveRequest>,
}

impl<R: ModelRunner> Scheduler<R> {
    pub fn new(runner: R, cfg: SchedulerConfig, metrics: Arc<EngineMetrics>) -> Self {
        assert!(cfg.max_slots > 0, "scheduler max_slots must be > 0");
        assert!(
            cfg.max_batch_tokens > 0,
            "scheduler max_batch_tokens must be > 0"
        );
        assert!(
            cfg.prefill_chunk_size > 0,
            "scheduler prefill_chunk_size must be > 0"
        );
        assert!(cfg.max_pending > 0, "scheduler max_pending must be > 0");
        let kv_budget = cfg
            .kv_budget_blocks_override
            .or_else(|| runner.kv_budget_blocks())
            .map(|total_blocks| KvPageBudget::new(total_blocks, cfg.kv_prefill_headroom_blocks));
        Self {
            runner,
            cfg,
            metrics,
            kv_budget,
            next_admit_seq: 0,
            preempt_hold_active_target: None,
            think_guard: None,
            think_guard_rules: ThinkGuardChannelRules::default(),
            progress_tracker: None,
            pending: VecDeque::new(),
            running: Vec::new(),
        }
    }

    pub fn kv_budget(&self) -> Option<&KvPageBudget> {
        self.kv_budget.as_ref()
    }

    pub(super) fn record_physical_preempt_hold(&mut self) {
        if self.kv_budget.is_none() {
            let cur = self.running.len();
            self.preempt_hold_active_target = match self.preempt_hold_active_target {
                Some(prev) => Some(prev.min(cur)),
                None => Some(cur),
            };
        }
    }

    pub(super) fn maybe_clear_preempt_hold(&mut self) {
        if let Some(target) = self.preempt_hold_active_target {
            if self.running.len() < target || self.running.is_empty() {
                self.preempt_hold_active_target = None;
            }
        }
    }

    pub fn set_think_guard(&mut self, guard: ThinkGuardConfig) {
        self.think_guard = Some(guard);
    }

    pub fn set_think_guard_rules(&mut self, rules: ThinkGuardChannelRules) {
        self.think_guard_rules = rules;
    }

    pub fn set_progress_tracker(&mut self, tracker: SharedPromptProgress) {
        self.progress_tracker = Some(tracker);
    }

    fn update_prompt_progress(&self, req_id: u64, total: usize, cache: usize, processed: usize) {
        let Some(ref tracker) = self.progress_tracker else {
            return;
        };
        tracker.update(
            req_id,
            PromptProgress {
                total,
                cache: cache.min(total),
                processed: processed.min(total),
            },
        );
    }

    fn clear_prompt_progress(&self, req_id: u64) {
        let Some(ref tracker) = self.progress_tracker else {
            return;
        };
        tracker.clear(req_id);
    }

    pub fn with_think_guard(mut self, guard: ThinkGuardConfig) -> Self {
        self.think_guard = Some(guard);
        self
    }

    pub fn with_think_guard_rules(mut self, rules: ThinkGuardChannelRules) -> Self {
        self.think_guard_rules = rules;
        self
    }

    fn commit_req_prefix_if_needed(&mut self, idx: usize, force_swa: bool) {
        let win_blocks = (self.runner.kv_window() / ti_kv::KV_BLOCK_SIZE).max(1);
        let swa_stride = (win_blocks / 2).max(1);
        let req = &mut self.running[idx];
        let n_full = req.all_tokens.len() / ti_kv::KV_BLOCK_SIZE;
        if n_full <= req.committed_blocks {
            return;
        }
        let need_swa = force_swa
            || (req.completion_tokens > 0
                && req.last_swa_commit_blocks <= req.prefill_full_blocks
                && n_full > req.prefill_full_blocks)
            || n_full >= req.last_swa_commit_blocks.saturating_add(swa_stride);
        if need_swa {
            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
            req.last_swa_commit_blocks = n_full;
            req.committed_blocks = n_full;
        } else if !matches!(req.phase, RequestPhase::Prefill { .. }) {
            self.runner
                .commit_prefix_dsa_only(&req.kv_state, &req.all_tokens);
            req.committed_blocks = n_full;
        }
    }

    fn observe_think_token(
        guard: Option<&ThinkGuardConfig>,
        rules: &ThinkGuardChannelRules,
        req: &mut ActiveRequest,
        tok: i32,
    ) {
        let Some(tg) = guard else {
            return;
        };
        if !rules.open_seqs.is_empty() {
            req.think_open_window.push(tok);
            if tg.think_close_id == Some(tok) {
                let eligibility = req.think_guard.eligibility();
                req.think_guard = ThinkGuardState::Outside { eligibility };
                req.think_open_window.clear();
                return;
            }
            if rules.matches_open_suffix(req.think_open_window.as_slice()) {
                let next_elig = if req.think_guard.eligibility() == ThinkGuardEligibility::Exhausted {
                    ThinkGuardEligibility::Exhausted
                } else {
                    ThinkGuardEligibility::Full
                };
                req.think_guard = ThinkGuardState::InThink {
                    eligibility: next_elig,
                    buffers: ThinkBuffers::new(),
                };
                req.think_open_window.clear();
                return;
            }
        }
        if tg.think_open_id == Some(tok) {
            let eligibility = req.think_guard.eligibility();
            req.think_guard = ThinkGuardState::InThink {
                eligibility,
                buffers: ThinkBuffers::new(),
            };
        } else if tg.think_close_id == Some(tok) {
            let eligibility = req.think_guard.eligibility();
            req.think_guard = ThinkGuardState::Outside { eligibility };
        } else {
            match &mut req.think_guard {
                ThinkGuardState::InThink { buffers, .. } => {
                    buffers.tail.push(tok);
                    if buffers.tail.len() > THINK_LOOP_TAIL_CAP {
                        buffers.tail.drain(..THINK_LOOP_TAIL_CAP / 2);
                    }
                    buffers.history.push(tok);
                    if buffers.history.len() > THINK_PASSAGE_HISTORY_CAP {
                        let drop_n = THINK_PASSAGE_HISTORY_CAP / 2;
                        buffers.history.drain(..drop_n);
                        buffers.passage_next_check = buffers
                            .passage_next_check
                            .saturating_sub(drop_n)
                            .max(THINK_PASSAGE_WINDOW);
                    }
                }
                ThinkGuardState::Outside { eligibility } => {
                    if !req.sampling.stop_tokens.contains(&tok)
                        && *eligibility == ThinkGuardEligibility::Full
                    {
                        *eligibility = ThinkGuardEligibility::NoEosRetry;
                    }
                }
            }
        }
    }

    fn try_intercept_think_eos(
        guard: Option<&ThinkGuardConfig>,
        rules: &ThinkGuardChannelRules,
        metrics: &EngineMetrics,
        req: &mut ActiveRequest,
        tok: i32,
    ) -> Option<Vec<i32>> {
        let tg = guard?;
        let close_id = tg.think_close_id?;
        if !matches!(
            req.think_guard,
            ThinkGuardState::InThink {
                eligibility: ThinkGuardEligibility::Full,
                ..
            }
        ) || !req.sampling.stop_tokens.contains(&tok)
        {
            return None;
        }
        let rem_cap = req.sampling.max_tokens.saturating_sub(req.completion_tokens);
        let retry_toks = if !rules.eos_retry_tokens.is_empty() {
            if rem_cap < rules.eos_retry_tokens.len().saturating_add(1) {
                return None;
            }
            rules.eos_retry_tokens.clone()
        } else {
            if rem_cap < 2 {
                return None;
            }
            vec![close_id]
        };
        req.think_guard = ThinkGuardState::Outside {
            eligibility: ThinkGuardEligibility::NoEosRetry,
        };
        metrics
            .think_close_retried_total
            .fetch_add(1, Ordering::Relaxed);
        Some(retry_toks)
    }

    fn next_decode_phase_or_guard(&mut self, idx: usize, next_tok: i32) -> RequestPhase {
        let Some(tg) = self.think_guard.as_ref() else {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        };
        let req = &mut self.running[idx];
        if tg.wrap_tokens.is_empty() {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        }
        let ThinkGuardState::InThink {
            eligibility,
            buffers,
        } = &mut req.think_guard
        else {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        };
        if *eligibility == ThinkGuardEligibility::Exhausted {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        }
        let passage_loop = if tg.enable_loop_break
            && buffers.history.len() >= buffers.passage_next_check
        {
            buffers.passage_next_check = buffers
                .history
                .len()
                .saturating_add(THINK_PASSAGE_CHECK_STRIDE);
            detect_think_passage_loop(&buffers.history).is_some()
        } else {
            false
        };
        let auto_budget = tg.think_budget_for_max_tokens(req.sampling.max_tokens);
        let effective_budget = match (req.think_budget_tokens, auto_budget) {
            (Some(explicit), Some(auto_b)) => Some(explicit.min(auto_b)),
            (Some(explicit), None) => Some(explicit),
            (None, Some(auto_b)) => Some(auto_b),
            (None, None) => None,
        };
        let trigger = if tg.enable_loop_break
            && (detect_think_repetition_loop(&buffers.tail).is_some() || passage_loop)
        {
            Some(ThinkGuardTrigger::LoopBroken)
        } else if effective_budget.is_some_and(|budget| req.completion_tokens >= budget) {
            Some(ThinkGuardTrigger::SoftClosed)
        } else {
            None
        };
        let Some(kind) = trigger else {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        };
        let rem_cap = req.sampling.max_tokens.saturating_sub(req.completion_tokens);
        if rem_cap == 0 {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        }
        req.think_guard = ThinkGuardState::Outside {
            eligibility: ThinkGuardEligibility::Exhausted,
        };
        match kind {
            ThinkGuardTrigger::LoopBroken => {
                self.metrics
                    .think_loop_broken_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            ThinkGuardTrigger::SoftClosed => {
                self.metrics
                    .think_soft_closed_total
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut inject = Vec::with_capacity(1 + tg.wrap_tokens.len().min(rem_cap));
        inject.push(next_tok);
        if rem_cap >= tg.wrap_tokens.len() {
            inject.extend_from_slice(&tg.wrap_tokens);
        } else if let Some(close_id) = tg.think_close_id {
            let text_take = rem_cap.saturating_sub(1);
            inject.extend_from_slice(&tg.wrap_tokens[..text_take]);
            inject.push(close_id);
        } else {
            inject.extend_from_slice(&tg.wrap_tokens[..rem_cap]);
        }
        RequestPhase::Inject {
            tokens: inject,
            cursor: 0,
            emit_from: 1,
        }
    }

    pub fn submit(&mut self, req: RequestSubmission) -> Result<(), String> {
        self.submit_with_options(req, RequestOptions::default())
    }

    pub fn submit_with_adapter(
        &mut self,
        req: RequestSubmission,
        adapter: RequestAdapter,
    ) -> Result<(), String> {
        self.submit_with_options(
            req,
            RequestOptions {
                adapter,
                think_budget_tokens: None,
            },
        )
    }

    pub fn submit_with_think_budget(
        &mut self,
        req: RequestSubmission,
        think_budget_tokens: Option<usize>,
    ) -> Result<(), String> {
        self.submit_with_options(
            req,
            RequestOptions {
                adapter: RequestAdapter::default(),
                think_budget_tokens,
            },
        )
    }

    pub fn submit_with_options(
        &mut self,
        req: RequestSubmission,
        opts: RequestOptions,
    ) -> Result<(), String> {
        if self.pending.len() >= self.cfg.max_pending {
            return Err(format!(
                "scheduler pending queue full ({}/{})",
                self.pending.len(),
                self.cfg.max_pending
            ));
        }
        let adapter = RequestAdapter::with_proj(
            opts.adapter.lora_scale,
            opts.adapter.proj_scale,
            opts.adapter.adapter_key,
        );
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        let priority = req.priority;
        let entry = PendingRequest::Fresh {
            sub: req,
            adapter,
            think_budget_tokens: opts.think_budget_tokens,
            spliced: false,
            budget_deferred: false,
        };
        if priority == Priority::Interactive {
            let pos = self
                .pending
                .iter()
                .position(|r| r.priority() < Priority::Interactive)
                .unwrap_or(self.pending.len());
            self.pending.insert(pos, entry);
        } else {
            self.pending.push_back(entry);
        }
        Ok(())
    }

    pub fn cancel_request(&mut self, req_id: u64) -> bool {
        if let Some(pos) = self.pending.iter().position(|r| r.req_id() == req_id) {
            if let Some(entry) = self.pending.remove(pos) {
                self.clear_prompt_progress(req_id);
                let (tx, delta) = entry.into_cancelled();
                let _ = tx.try_send(delta);
                self.metrics
                    .requests_cancelled_total
                    .fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        if let Some(pos) = self.running.iter().position(|r| r.req_id == req_id) {
            let req = self.running.remove(pos);
            self.clear_prompt_progress(req.req_id);
            if req.all_tokens.len() >= ti_kv::KV_BLOCK_SIZE {
                self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
            }
            self.runner.free_seq(req.kv_state);
            drop(req.kv_reservation);
            let _ = req.tx.try_send(StepDelta {
                req_id: req.req_id,
                event: StepEvent::Finished {
                    token_id: None,
                    reason: FinishReason::Cancelled,
                },
                prompt_tokens: req.orig_prompt_len,
                cached_tokens: req.orig_cached_tokens,
                completion_tokens: req.completion_tokens,
            });
            self.maybe_clear_preempt_hold();
            self.metrics
                .requests_active
                .store(self.running.len() as u64, Ordering::Relaxed);
            self.metrics
                .requests_cancelled_total
                .fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    pub fn has_work(&self) -> bool {
        !self.pending.is_empty() || !self.running.is_empty()
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_pending(&self, req_id: u64) -> bool {
        self.pending.iter().any(|r| r.req_id() == req_id)
    }

    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    pub(super) fn sort_running_longest_first(&mut self) {
        self.running.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| b.all_tokens.len().cmp(&a.all_tokens.len()))
                .then_with(|| a.req_id.cmp(&b.req_id))
        });
    }

    fn insert_requeued_pending(&mut self, entry: PendingRequest) {
        let prio = entry.priority();
        let pos = self
            .pending
            .iter()
            .position(|r| r.priority() < prio || (r.priority() == prio && !r.is_replay()))
            .unwrap_or(self.pending.len());
        self.pending.insert(pos, entry);
    }

    fn select_preemption_victim(&self, only_batch: bool) -> Option<usize> {
        let mut best: Option<(usize, Priority, u64, u64)> = None;
        for (idx, r) in self.running.iter().enumerate() {
            if only_batch && r.priority != Priority::Batch {
                continue;
            }
            let take = match best {
                None => true,
                Some((_, bp, bseq, brid)) => {
                    r.priority < bp
                        || (r.priority == bp
                            && (r.admitted_seq > bseq
                                || (r.admitted_seq == bseq && r.req_id > brid)))
                }
            };
            if take {
                best = Some((idx, r.priority, r.admitted_seq, r.req_id));
            }
        }
        best.map(|(idx, _, _, _)| idx)
    }

    fn preempt_running_at(&mut self, victim_idx: usize) {
        let req = self.running.remove(victim_idx);
        self.clear_prompt_progress(req.req_id);
        if req.all_tokens.len() >= ti_kv::KV_BLOCK_SIZE {
            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
        }
        self.runner.free_seq(req.kv_state);
        drop(req.kv_reservation);
        let (replay_tokens, resume_inject) = match req.phase {
            RequestPhase::Prefill { .. } => (req.prompt_tokens, req.resume_inject),
            RequestPhase::Decode { next_token } => {
                let mut toks = req.all_tokens;
                toks.push(next_token);
                (toks, None)
            }
            RequestPhase::Inject {
                tokens,
                cursor,
                emit_from,
            } => {
                let rem_tokens = if cursor < tokens.len() {
                    tokens[cursor..].to_vec()
                } else {
                    Vec::new()
                };
                let rem_emit_from = emit_from.saturating_sub(cursor);
                let resume = if rem_tokens.is_empty() {
                    None
                } else {
                    Some((rem_tokens, rem_emit_from))
                };
                (req.all_tokens, resume)
            }
            RequestPhase::AwaitingSample => {
                let toks = if req.all_tokens.is_empty() {
                    req.prompt_tokens
                } else {
                    req.all_tokens
                };
                (toks, req.resume_inject)
            }
        };
        assert!(
            !replay_tokens.is_empty(),
            "preempted request {} must have non-empty replay_tokens",
            req.req_id
        );
        self.insert_requeued_pending(PendingRequest::Replay(PreemptedRequest {
            req_id: req.req_id,
            priority: req.priority,
            adapter: req.adapter,
            think_budget_tokens: req.think_budget_tokens,
            orig_prompt_len: req.orig_prompt_len,
            orig_cached_tokens: req.orig_cached_tokens,
            replay_tokens,
            resume_inject,
            think_guard: req.think_guard,
            think_open_window: req.think_open_window,
            penalty_tracker: req.penalty_tracker,
            completion_tokens: req.completion_tokens,
            sampling: req.sampling,
            rng_state: req.rng_state,
            tx: req.tx,
            budget_deferred: false,
        }));
        self.metrics
            .kv_preemptions_total
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);
    }

    pub(super) fn preempt_running_victim(&mut self, only_batch: bool) -> bool {
        let Some(victim_idx) = self.select_preemption_victim(only_batch) else {
            return false;
        };
        self.preempt_running_at(victim_idx);
        true
    }

    fn reclaimable_batch_budget_blocks(&self) -> usize {
        self.running
            .iter()
            .filter(|r| r.priority == Priority::Batch)
            .map(|r| r.kv_reservation.as_ref().map_or(0, KvPageReservation::blocks))
            .sum()
    }

    fn admit_pending(&mut self) -> Result<(), String> {
        self.maybe_clear_preempt_hold();
        while self.running.len() < self.cfg.max_slots {
            let Some(mut entry) = self.pending.pop_front() else {
                break;
            };
            if self.kv_budget.is_none() && entry.is_replay() {
                if let Some(target) = self.preempt_hold_active_target {
                    let has_batch_to_preempt = entry.priority() == Priority::Interactive
                        && self.running.iter().any(|r| r.priority == Priority::Batch);
                    if self.running.len() >= target && !has_batch_to_preempt {
                        self.pending.push_front(entry);
                        break;
                    }
                }
            }
            if let PendingRequest::Fresh {
                ref mut sub,
                ref mut spliced,
                ..
            } = entry
            {
                if sub.prompt_tokens.is_empty() {
                    let _ = sub.tx.try_send(StepDelta {
                        req_id: sub.req_id,
                        event: StepEvent::Finished {
                            token_id: None,
                            reason: FinishReason::Stop,
                        },
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                    });
                    continue;
                }
                if !*spliced {
                    if let Some(sp) = self.runner.splice_prompt_prefix(&sub.prompt_tokens) {
                        if !sp.is_empty() {
                            sub.prompt_tokens = sp;
                        }
                    }
                    *spliced = true;
                }
            }

            let entry_prio = entry.priority();
            let rem_max_tokens = entry
                .sampling()
                .max_tokens
                .saturating_sub(entry.completion_tokens());
            let need_blocks =
                logical_blocks_for_request(entry.prompt_tokens().len(), rem_max_tokens);

            let kv_reservation = if let Some(budget) = self.kv_budget.clone() {
                let acquired = if let Some(res) = budget.reserve(need_blocks) {
                    Some(res)
                } else {
                    let effective = if need_blocks == 0 {
                        0
                    } else {
                        need_blocks.min(budget.capacity_blocks())
                    };
                    let can_reclaim_enough = entry_prio == Priority::Interactive
                        && budget.capacity_blocks() > 0
                        && budget
                            .available_blocks()
                            .saturating_add(self.reclaimable_batch_budget_blocks())
                            >= effective;
                    if can_reclaim_enough {
                        let mut res_opt = None;
                        while self.preempt_running_victim(true) {
                            if let Some(res) = budget.reserve(need_blocks) {
                                res_opt = Some(res);
                                break;
                            }
                        }
                        res_opt
                    } else {
                        None
                    }
                };
                if acquired.is_none() {
                    if !entry.is_budget_deferred() {
                        self.metrics
                            .kv_budget_deferrals_total
                            .fetch_add(1, Ordering::Relaxed);
                        entry.mark_budget_deferred();
                    }
                    self.pending.push_front(entry);
                    break;
                }
                acquired
            } else {
                None
            };

            let entry_adapter_key = entry.adapter().adapter_key;
            let kv_state = loop {
                match self
                    .runner
                    .allocate_seq_with_adapter(entry.prompt_tokens(), entry_adapter_key)
                {
                    Ok(s) => break Some(s),
                    Err(_) => {
                        if entry_prio == Priority::Interactive && self.preempt_running_victim(true)
                        {
                            continue;
                        }
                        break None;
                    }
                }
            };
            let Some(kv_state) = kv_state else {
                drop(kv_reservation);
                self.pending.push_front(entry);
                break;
            };

            let cached = kv_state.cached_tokens;
            let cached_blocks = cached / ti_kv::KV_BLOCK_SIZE;
            self.next_admit_seq = self.next_admit_seq.wrapping_add(1);
            let admitted_seq = self.next_admit_seq;

            match entry {
                PendingRequest::Fresh {
                    sub,
                    adapter,
                    think_budget_tokens,
                    ..
                } => {
                    self.update_prompt_progress(
                        sub.req_id,
                        sub.prompt_tokens.len(),
                        cached,
                        cached,
                    );
                    assert!(
                        cached < sub.prompt_tokens.len(),
                        "cached prefix {cached} must leave >= 1 prompt token (len={})",
                        sub.prompt_tokens.len()
                    );
                    self.metrics
                        .prompt_tokens_total
                        .fetch_add(sub.prompt_tokens.len() as u64, Ordering::Relaxed);
                    self.metrics
                        .cached_tokens_total
                        .fetch_add(cached as u64, Ordering::Relaxed);
                    let rng_state =
                        sub.sampling.seed ^ sub.req_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let all_tokens = sub.prompt_tokens[..cached].to_vec();
                    let orig_prompt_len = sub.prompt_tokens.len();
                    let prefill_full_blocks = orig_prompt_len / ti_kv::KV_BLOCK_SIZE;
                    let in_think = self.think_guard.as_ref().is_some_and(|tg| {
                        if !self.think_guard_rules.open_seqs.is_empty() {
                            return self
                                .think_guard_rules
                                .matches_open_suffix(&sub.prompt_tokens);
                        }
                        let open = tg.think_open_id;
                        let last = sub.prompt_tokens.last().copied();
                        let prev = sub
                            .prompt_tokens
                            .len()
                            .checked_sub(2)
                            .map(|i| sub.prompt_tokens[i]);
                        open.is_some()
                            && (last == open || (prev == open && last != tg.think_close_id))
                    });
                    let penalty_tracker = PenaltyTracker::new(&sub.sampling, &sub.prompt_tokens);
                    self.running.push(ActiveRequest {
                        req_id: sub.req_id,
                        priority: sub.priority,
                        adapter,
                        think_budget_tokens,
                        orig_prompt_len,
                        orig_cached_tokens: cached,
                        prompt_tokens: sub.prompt_tokens,
                        all_tokens,
                        phase: RequestPhase::Prefill { cursor: cached },
                        resume_inject: None,
                        committed_blocks: cached_blocks,
                        prefill_full_blocks,
                        last_swa_commit_blocks: cached_blocks,
                        think_guard: ThinkGuardState::new(in_think),
                        think_open_window: ThinkOpenWindow::default(),
                        penalty_tracker,
                        completion_tokens: 0,
                        kv_state,
                        kv_reservation,
                        sampling: sub.sampling,
                        rng_state,
                        tx: sub.tx,
                        admitted_seq,
                    });
                }
                PendingRequest::Replay(r) => {
                    assert!(
                        cached < r.replay_tokens.len(),
                        "replay cached prefix {cached} must leave >= 1 token (len={})",
                        r.replay_tokens.len()
                    );
                    self.update_prompt_progress(
                        r.req_id,
                        r.replay_tokens.len(),
                        cached,
                        cached,
                    );
                    let all_tokens = r.replay_tokens[..cached].to_vec();
                    let prefill_full_blocks = r.replay_tokens.len() / ti_kv::KV_BLOCK_SIZE;
                    self.running.push(ActiveRequest {
                        req_id: r.req_id,
                        priority: r.priority,
                        adapter: r.adapter,
                        think_budget_tokens: r.think_budget_tokens,
                        orig_prompt_len: r.orig_prompt_len,
                        orig_cached_tokens: r.orig_cached_tokens,
                        prompt_tokens: r.replay_tokens,
                        all_tokens,
                        phase: RequestPhase::Prefill { cursor: cached },
                        resume_inject: r.resume_inject,
                        committed_blocks: cached_blocks,
                        prefill_full_blocks,
                        last_swa_commit_blocks: cached_blocks,
                        think_guard: r.think_guard,
                        think_open_window: r.think_open_window,
                        penalty_tracker: r.penalty_tracker,
                        completion_tokens: r.completion_tokens,
                        kv_state,
                        kv_reservation,
                        sampling: r.sampling,
                        rng_state: r.rng_state,
                        tx: r.tx,
                        admitted_seq,
                    });
                }
            }
        }
        self.sort_running_longest_first();
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn abort_request_kv_oom(&mut self, idx: usize) {
        let req = self.running.remove(idx);
        self.clear_prompt_progress(req.req_id);
        let _ = req.tx.try_send(StepDelta {
            req_id: req.req_id,
            event: StepEvent::Finished {
                token_id: None,
                reason: FinishReason::Length,
            },
            prompt_tokens: req.orig_prompt_len,
            cached_tokens: req.orig_cached_tokens,
            completion_tokens: req.completion_tokens,
        });
        self.runner.free_seq(req.kv_state);
        drop(req.kv_reservation);
        self.maybe_clear_preempt_hold();
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);
    }
}
