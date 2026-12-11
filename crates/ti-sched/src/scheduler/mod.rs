mod batch;
mod spec;

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::mpsc::SyncSender;
use std::sync::Arc;

use ti_kv::SeqKvState;

use crate::metrics::{
    EngineMetrics, FinishReason, Priority, PromptProgress, SchedulerConfig, SharedPromptProgress,
    StepDelta, StepEvent,
};
use crate::runner::{ModelRunner, RequestSubmission};
use crate::sampling::SamplingParams;
use crate::think_guard::{
    detect_think_passage_loop, detect_think_repetition_loop, ThinkBuffers, ThinkGuardConfig,
    ThinkGuardEligibility, ThinkGuardState, ThinkGuardTrigger, THINK_LOOP_TAIL_CAP,
    THINK_PASSAGE_CHECK_STRIDE, THINK_PASSAGE_HISTORY_CAP, THINK_PASSAGE_WINDOW,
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

struct ActiveRequest {
    req_id: u64,
    priority: Priority,
    prompt_tokens: Vec<i32>,
    all_tokens: Vec<i32>,
    phase: RequestPhase,
    committed_blocks: usize,
    prefill_full_blocks: usize,
    last_swa_commit_blocks: usize,
    think_guard: ThinkGuardState,
    completion_tokens: usize,
    kv_state: SeqKvState,
    sampling: SamplingParams,
    rng_state: u64,
    tx: SyncSender<StepDelta>,
}

pub struct Scheduler<R: ModelRunner> {
    pub runner: R,
    pub cfg: SchedulerConfig,
    pub metrics: Arc<EngineMetrics>,
    think_guard: Option<ThinkGuardConfig>,
    progress_tracker: Option<SharedPromptProgress>,
    pending: VecDeque<RequestSubmission>,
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
        Self {
            runner,
            cfg,
            metrics,
            think_guard: None,
            progress_tracker: None,
            pending: VecDeque::new(),
            running: Vec::new(),
        }
    }

    pub fn set_think_guard(&mut self, guard: ThinkGuardConfig) {
        self.think_guard = Some(guard);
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

    fn observe_think_token(guard: Option<&ThinkGuardConfig>, req: &mut ActiveRequest, tok: i32) {
        let Some(tg) = guard else {
            return;
        };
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
        if rem_cap < 2 {
            return None;
        }
        req.think_guard = ThinkGuardState::Outside {
            eligibility: ThinkGuardEligibility::NoEosRetry,
        };
        metrics
            .think_close_retried_total
            .fetch_add(1, Ordering::Relaxed);
        Some(vec![close_id])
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
        let trigger = if tg.enable_loop_break
            && (detect_think_repetition_loop(&buffers.tail).is_some() || passage_loop)
        {
            Some(ThinkGuardTrigger::LoopBroken)
        } else if tg
            .think_budget_for_max_tokens(req.sampling.max_tokens)
            .is_some_and(|budget| req.completion_tokens >= budget)
        {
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
        if self.pending.len() >= self.cfg.max_pending {
            return Err(format!(
                "scheduler pending queue full ({}/{})",
                self.pending.len(),
                self.cfg.max_pending
            ));
        }
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        if req.priority == Priority::Interactive {
            let pos = self
                .pending
                .iter()
                .position(|r| r.priority < Priority::Interactive)
                .unwrap_or(self.pending.len());
            self.pending.insert(pos, req);
        } else {
            self.pending.push_back(req);
        }
        Ok(())
    }

    pub fn has_work(&self) -> bool {
        !self.pending.is_empty() || !self.running.is_empty()
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    fn admit_pending(&mut self) -> Result<(), String> {
        while self.running.len() < self.cfg.max_slots {
            let Some(sub) = self.pending.pop_front() else {
                break;
            };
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
            let mut sub = sub;
            if let Some(spliced) = self.runner.splice_prompt_prefix(&sub.prompt_tokens) {
                if !spliced.is_empty() {
                    sub.prompt_tokens = spliced;
                }
            }
            let kv_state = match self.runner.allocate_seq(&sub.prompt_tokens) {
                Ok(s) => s,
                Err(_) => {
                    self.pending.push_front(sub);
                    break;
                }
            };
            let cached = kv_state.cached_tokens;
            self.update_prompt_progress(sub.req_id, sub.prompt_tokens.len(), cached, cached);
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
            let rng_state = sub.sampling.seed ^ sub.req_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let all_tokens = sub.prompt_tokens[..cached].to_vec();
            let cached_blocks = cached / ti_kv::KV_BLOCK_SIZE;
            let prefill_full_blocks = sub.prompt_tokens.len() / ti_kv::KV_BLOCK_SIZE;
            let in_think = self.think_guard.as_ref().is_some_and(|tg| {
                let open = tg.think_open_id;
                let last = sub.prompt_tokens.last().copied();
                let prev = sub
                    .prompt_tokens
                    .len()
                    .checked_sub(2)
                    .map(|i| sub.prompt_tokens[i]);
                open.is_some() && (last == open || (prev == open && last != tg.think_close_id))
            });
            self.running.push(ActiveRequest {
                req_id: sub.req_id,
                priority: sub.priority,
                prompt_tokens: sub.prompt_tokens,
                all_tokens,
                phase: RequestPhase::Prefill { cursor: cached },
                committed_blocks: cached_blocks,
                prefill_full_blocks,
                last_swa_commit_blocks: cached_blocks,
                think_guard: ThinkGuardState::new(in_think),
                completion_tokens: 0,
                kv_state,
                sampling: sub.sampling,
                rng_state,
                tx: sub.tx,
            });
        }
        self.running.sort_by(|a, b| b.priority.cmp(&a.priority));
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
            prompt_tokens: req.prompt_tokens.len(),
            cached_tokens: req.kv_state.cached_tokens,
            completion_tokens: req.completion_tokens,
        });
        self.runner.free_seq(req.kv_state);
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);
    }
}
