use std::sync::atomic::Ordering;

use ti_kv::SeqKvState;

use crate::metrics::{FinishReason, Priority, StepDelta, StepEvent};
use crate::runner::ModelRunner;
use crate::sampling::{
    logit_row_margin, logit_row_margin_with_z, logit_row_min_count, SamplingParams, StepLogits,
};

use super::{RequestPhase, Scheduler};

enum StagedPhaseUndo {
    Restore(RequestPhase),
    InjectPartial {
        orig_cursor: usize,
        orig_emit_from: usize,
    },
}

struct StagedReqUndo {
    req_idx: usize,
    orig_tokens_len: usize,
    orig_kv_len: usize,
    phase_undo: StagedPhaseUndo,
}

struct BatchStaging<'a, R: ModelRunner> {
    sched: &'a mut Scheduler<R>,
    undos: Vec<StagedReqUndo>,
    progress_updates: Vec<(u64, usize, usize, usize)>,
    committed: bool,
}

impl<R: ModelRunner> BatchStaging<'_, R> {
    fn new(sched: &mut Scheduler<R>) -> BatchStaging<'_, R> {
        BatchStaging {
            sched,
            undos: Vec::new(),
            progress_updates: Vec::new(),
            committed: false,
        }
    }

    fn record(&mut self, undo: StagedReqUndo) {
        self.undos.push(undo);
    }

    fn defer_progress(&mut self, req_id: u64, total: usize, cache: usize, processed: usize) {
        self.progress_updates.push((req_id, total, cache, processed));
    }

    fn commit(mut self) {
        self.committed = true;
        self.undos.clear();
        for (req_id, total, cache, processed) in self.progress_updates.drain(..) {
            self.sched
                .update_prompt_progress(req_id, total, cache, processed);
        }
    }
}

impl<R: ModelRunner> Drop for BatchStaging<'_, R> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let sched = &mut *self.sched;
        for undo in self.undos.drain(..).rev() {
            let req = &mut sched.running[undo.req_idx];
            req.all_tokens.truncate(undo.orig_tokens_len);
            match undo.phase_undo {
                StagedPhaseUndo::Restore(orig_phase) => {
                    req.phase = orig_phase;
                }
                StagedPhaseUndo::InjectPartial {
                    orig_cursor,
                    orig_emit_from,
                } => {
                    if let RequestPhase::Inject {
                        cursor, emit_from, ..
                    } = &mut req.phase
                    {
                        *cursor = orig_cursor;
                        *emit_from = orig_emit_from;
                    }
                }
            }
            sched
                .runner
                .rollback_reserved_positions(&mut req.kv_state, undo.orig_kv_len);
        }
    }
}

impl<R: ModelRunner> Scheduler<R> {
    pub fn step(&mut self) -> Result<usize, String> {
        self.admit_pending()?;
        if self.running.is_empty() {
            return Ok(0);
        }

        let has_interactive = self
            .running
            .iter()
            .any(|r| r.priority == Priority::Interactive);
        if has_interactive {
            self.metrics
                .interactive_steps_total
                .fetch_add(1, Ordering::Relaxed);
        }

        if self.running.len() == 1 {
            if let Some(n_tok) = self.try_step_single_spec()? {
                return Ok(n_tok);
            }
        } else if let Some(n_tok) = self.try_step_batched_spec()? {
            return Ok(n_tok);
        }

        let mut budget = self.cfg.max_batch_tokens.max(1);
        let mut batch_tokens: Vec<i32> = Vec::with_capacity(budget);
        let mut batch_pos: Vec<i32> = Vec::with_capacity(budget);
        let mut batch_slots: Vec<(usize, usize)> = Vec::with_capacity(budget);
        let mut batch_hist_lens: Vec<usize> = Vec::with_capacity(budget);
        let mut batch_req_idx: Vec<usize> = Vec::with_capacity(budget);
        let mut emit_for_req: Vec<(usize, usize)> = Vec::new();
        let mut injected_emits: Vec<(usize, Vec<i32>)> = Vec::new();

        let logits: StepLogits = {
            let mut staging = BatchStaging::new(self);

            for idx in 0..staging.sched.running.len() {
                if budget == 0 {
                    break;
                }
                if let RequestPhase::Decode { next_token: tok } = staging.sched.running[idx].phase {
                    let orig_tokens_len = staging.sched.running[idx].all_tokens.len();
                    let orig_kv_len = staging.sched.running[idx].kv_state.seq_len;
                    let slots = match staging
                        .sched
                        .runner
                        .reserve_positions(&mut staging.sched.running[idx].kv_state, 1)
                    {
                        Ok(s) => s,
                        Err(e) => {
                            if !batch_tokens.is_empty() {
                                break;
                            }
                            staging.sched.abort_request_kv_oom(idx);
                            return Err(e);
                        }
                    };
                    assert_eq!(slots.len(), 1);
                    {
                        let req = &mut staging.sched.running[idx];
                        req.all_tokens.push(tok);
                        let batch_i = batch_tokens.len();
                        batch_tokens.push(tok);
                        batch_pos.push(orig_tokens_len as i32);
                        batch_slots.push(slots[0]);
                        batch_hist_lens.push(req.all_tokens.len());
                        batch_req_idx.push(idx);
                        emit_for_req.push((idx, batch_i));
                        req.phase = RequestPhase::AwaitingSample;
                    }
                    staging.record(StagedReqUndo {
                        req_idx: idx,
                        orig_tokens_len,
                        orig_kv_len,
                        phase_undo: StagedPhaseUndo::Restore(RequestPhase::Decode {
                            next_token: tok,
                        }),
                    });
                    budget -= 1;
                }
            }

            for idx in 0..staging.sched.running.len() {
                if budget == 0 {
                    break;
                }
                let inject_len = match &staging.sched.running[idx].phase {
                    RequestPhase::Inject {
                        tokens,
                        cursor,
                        emit_from,
                    } => Some((tokens.len(), *cursor, *emit_from)),
                    _ => None,
                };
                if let Some((total_len, cur, emit_from)) = inject_len {
                    assert!(cur < total_len);
                    let is_pure_chunk = batch_tokens.is_empty();
                    let mixed_rem_cap = 256usize.saturating_sub(batch_tokens.len());
                    if !is_pure_chunk && mixed_rem_cap == 0 {
                        break;
                    }
                    let rem = total_len - cur;
                    let kv_pos = staging.sched.running[idx].all_tokens.len();
                    let orig_kv_len = staging.sched.running[idx].kv_state.seq_len;
                    let win = staging.sched.runner.kv_window().max(1);
                    let room_in_win = win - (kv_pos % win);
                    let cap = staging.sched.cfg.prefill_chunk_size.min(budget);
                    let take = if is_pure_chunk {
                        rem.min(cap).min(room_in_win).max(1)
                    } else {
                        rem.min(cap).min(mixed_rem_cap).min(room_in_win).max(1)
                    };
                    let slots = match staging
                        .sched
                        .runner
                        .reserve_positions(&mut staging.sched.running[idx].kv_state, take)
                    {
                        Ok(s) => s,
                        Err(e) => {
                            if !batch_tokens.is_empty() {
                                break;
                            }
                            staging.sched.abort_request_kv_oom(idx);
                            return Err(e);
                        }
                    };
                    assert_eq!(slots.len(), take);
                    let phase_undo = {
                        let req = &mut staging.sched.running[idx];
                        let old_phase =
                            std::mem::replace(&mut req.phase, RequestPhase::AwaitingSample);
                        let RequestPhase::Inject { tokens, .. } = old_phase else {
                            unreachable!();
                        };
                        req.all_tokens.reserve(take);
                        for j in 0..take {
                            let tok = tokens[cur + j];
                            req.all_tokens.push(tok);
                            batch_tokens.push(tok);
                            batch_pos.push((kv_pos + j) as i32);
                            batch_slots.push(slots[j]);
                            batch_hist_lens.push(req.all_tokens.len());
                            batch_req_idx.push(idx);
                        }
                        let next_cursor = cur + take;
                        let emit_lo = emit_from.max(cur);
                        let will_emit_n = next_cursor.saturating_sub(emit_lo);
                        if next_cursor > emit_lo {
                            injected_emits.push((idx, tokens[emit_lo..next_cursor].to_vec()));
                        }
                        let hits_len_on_inject = req
                            .completion_tokens
                            .saturating_add(will_emit_n)
                            >= req.sampling.max_tokens;
                        if next_cursor == total_len {
                            req.phase = RequestPhase::AwaitingSample;
                            if !hits_len_on_inject {
                                emit_for_req.push((idx, batch_tokens.len() - 1));
                            }
                            StagedPhaseUndo::Restore(RequestPhase::Inject {
                                tokens,
                                cursor: cur,
                                emit_from,
                            })
                        } else {
                            req.phase = RequestPhase::Inject {
                                tokens,
                                cursor: next_cursor,
                                emit_from: next_cursor,
                            };
                            StagedPhaseUndo::InjectPartial {
                                orig_cursor: cur,
                                orig_emit_from: emit_from,
                            }
                        }
                    };
                    staging.record(StagedReqUndo {
                        req_idx: idx,
                        orig_tokens_len: kv_pos,
                        orig_kv_len,
                        phase_undo,
                    });
                    budget -= take;
                }
            }

            for idx in 0..staging.sched.running.len() {
                if budget == 0 {
                    break;
                }
                if let RequestPhase::Prefill { cursor: p0 } = staging.sched.running[idx].phase {
                    assert!(p0 < staging.sched.running[idx].prompt_tokens.len());
                    let is_pure_prefill = batch_tokens.is_empty();
                    let mixed_rem_cap = 256usize.saturating_sub(batch_tokens.len());
                    if !is_pure_prefill && mixed_rem_cap == 0 {
                        break;
                    }
                    let rem = staging.sched.running[idx].prompt_tokens.len() - p0;
                    let cap = if has_interactive
                        && staging.sched.running[idx].priority == Priority::Batch
                    {
                        staging.sched.cfg.interactive_batch_prefill_cap.min(budget)
                    } else {
                        staging.sched.cfg.prefill_chunk_size.min(budget)
                    };
                    let win = staging.sched.runner.kv_window().max(1);
                    let room_in_win = win - (p0 % win);
                    let large_single_prefill = is_pure_prefill && (rem > 256 || rem > room_in_win);
                    let take = if large_single_prefill {
                        rem.min(cap).max(1)
                    } else {
                        rem.min(cap).min(mixed_rem_cap).min(room_in_win).max(1)
                    };
                    let orig_tokens_len = staging.sched.running[idx].all_tokens.len();
                    let orig_kv_len = staging.sched.running[idx].kv_state.seq_len;
                    let slots = match staging
                        .sched
                        .runner
                        .reserve_positions(&mut staging.sched.running[idx].kv_state, take)
                    {
                        Ok(s) => s,
                        Err(e) => {
                            if !batch_tokens.is_empty() {
                                break;
                            }
                            staging.sched.abort_request_kv_oom(idx);
                            return Err(e);
                        }
                    };
                    assert_eq!(slots.len(), take);
                    let (progress_req_id, progress_total, progress_cache, next_cursor) = {
                        let req = &mut staging.sched.running[idx];
                        req.all_tokens.reserve(take);
                        for j in 0..take {
                            let tok = req.prompt_tokens[p0 + j];
                            req.all_tokens.push(tok);
                            batch_tokens.push(tok);
                            batch_pos.push((p0 + j) as i32);
                            batch_slots.push(slots[j]);
                            batch_hist_lens.push(req.all_tokens.len());
                            batch_req_idx.push(idx);
                        }
                        let next_cursor = p0 + take;
                        if next_cursor == req.prompt_tokens.len() {
                            req.phase = RequestPhase::AwaitingSample;
                            emit_for_req.push((idx, batch_tokens.len() - 1));
                        } else {
                            req.phase = RequestPhase::Prefill {
                                cursor: next_cursor,
                            };
                        }
                        (
                            req.req_id,
                            req.prompt_tokens.len(),
                            req.kv_state.cached_tokens,
                            next_cursor,
                        )
                    };
                    staging.record(StagedReqUndo {
                        req_idx: idx,
                        orig_tokens_len,
                        orig_kv_len,
                        phase_undo: StagedPhaseUndo::Restore(RequestPhase::Prefill { cursor: p0 }),
                    });
                    staging.defer_progress(
                        progress_req_id,
                        progress_total,
                        progress_cache,
                        next_cursor,
                    );
                    budget -= take;
                    if large_single_prefill {
                        break;
                    }
                }
            }

            if batch_tokens.is_empty() {
                staging.commit();
                return Ok(0);
            }

            let logit_rows: Vec<usize> = emit_for_req.iter().map(|&(_, bi)| bi).collect();
            let use_compact_with_z =
                !emit_for_req.is_empty() && staging.sched.runner.supports_compact_logits_with_z();
            let use_compact = use_compact_with_z
                || (!emit_for_req.is_empty() && staging.sched.runner.supports_compact_logits());
            let step_logits = {
                let sched = &mut *staging.sched;
                let hist_refs: Vec<&[i32]> = batch_req_idx
                    .iter()
                    .zip(batch_hist_lens.iter())
                    .map(|(&idx, &hlen)| &sched.running[idx].all_tokens[..hlen])
                    .collect();
                let seq_refs: Vec<&SeqKvState> = batch_req_idx
                    .iter()
                    .map(|&idx| &sched.running[idx].kv_state)
                    .collect();
                if use_compact_with_z {
                    let row_margins: Vec<f32> = emit_for_req
                        .iter()
                        .map(|&(req_idx, _)| logit_row_margin_with_z(&sched.running[req_idx].sampling))
                        .collect();
                    let row_min_counts: Vec<usize> = emit_for_req
                        .iter()
                        .map(|&(req_idx, _)| logit_row_min_count(&sched.running[req_idx].sampling))
                        .collect();
                    let row_sampling: Vec<&SamplingParams> = emit_for_req
                        .iter()
                        .map(|&(req_idx, _)| &sched.running[req_idx].sampling)
                        .collect();
                    StepLogits::Rows(sched.runner.step_batch_compact_with_z(
                        &batch_tokens,
                        &batch_pos,
                        &hist_refs,
                        &seq_refs,
                        &batch_slots,
                        &logit_rows,
                        &row_margins,
                        &row_min_counts,
                        &row_sampling,
                    )?)
                } else if use_compact {
                    let row_margins: Vec<f32> = emit_for_req
                        .iter()
                        .map(|&(req_idx, _)| logit_row_margin(&sched.running[req_idx].sampling))
                        .collect();
                    let row_min_counts: Vec<usize> = emit_for_req
                        .iter()
                        .map(|&(req_idx, _)| logit_row_min_count(&sched.running[req_idx].sampling))
                        .collect();
                    StepLogits::Rows(sched.runner.step_batch_compact(
                        &batch_tokens,
                        &batch_pos,
                        &hist_refs,
                        &seq_refs,
                        &batch_slots,
                        &logit_rows,
                        &row_margins,
                        &row_min_counts,
                    )?)
                } else {
                    let vocab = sched.runner.vocab_size();
                    StepLogits::Flat {
                        data: sched.runner.step_batch(
                            &batch_tokens,
                            &batch_pos,
                            &hist_refs,
                            &seq_refs,
                            &batch_slots,
                            &logit_rows,
                        )?,
                        vocab,
                    }
                }
            };
            staging.commit();
            step_logits
        };
        let step_met = self.runner.take_step_metrics();
        self.metrics.record_step_metrics(&step_met);
        match &logits {
            StepLogits::Flat { data, vocab } => assert_eq!(
                data.len(),
                emit_for_req.len() * *vocab,
                "step_batch logits length mismatch"
            ),
            StepLogits::Rows(rows) => assert_eq!(
                rows.len(),
                emit_for_req.len(),
                "step_batch_compact rows length mismatch"
            ),
        }

        self.metrics
            .decode_steps_total
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .batch_tokens_total
            .fetch_add(batch_tokens.len() as u64, Ordering::Relaxed);

        for idx in 0..self.running.len() {
            let prefill_just_finished = !matches!(self.running[idx].phase, RequestPhase::Prefill { .. })
                && self.running[idx].completion_tokens == 0;
            self.commit_req_prefix_if_needed(idx, prefill_just_finished);
        }

        let mut finished_indices = Vec::new();
        for (req_idx, toks) in injected_emits {
            let req = &mut self.running[req_idx];
            let mut is_done = false;
            for tok in toks {
                req.completion_tokens += 1;
                self.metrics
                    .generation_tokens_total
                    .fetch_add(1, Ordering::Relaxed);
                let is_stop = req.sampling.stop_tokens.contains(&tok);
                let is_len = req.completion_tokens >= req.sampling.max_tokens;
                let event = if is_stop {
                    StepEvent::Finished {
                        token_id: Some(tok),
                        reason: FinishReason::Stop,
                    }
                } else if is_len {
                    StepEvent::Finished {
                        token_id: Some(tok),
                        reason: FinishReason::Length,
                    }
                } else {
                    StepEvent::Token(tok)
                };
                let finished = matches!(event, StepEvent::Finished { .. });
                let send_res = req.tx.try_send(StepDelta {
                    req_id: req.req_id,
                    event,
                    prompt_tokens: req.prompt_tokens.len(),
                    cached_tokens: req.kv_state.cached_tokens,
                    completion_tokens: req.completion_tokens,
                });
                if finished || send_res.is_err() {
                    is_done = true;
                    break;
                }
            }
            if is_done {
                finished_indices.push(req_idx);
            }
        }

        let mut ent_sum = 0.0f32;
        let mut ent_cnt = 0usize;
        for (emit_k, (req_idx, _batch_i)) in emit_for_req.into_iter().enumerate() {
            if finished_indices.contains(&req_idx) {
                continue;
            }
            let think_guard_ref = self.think_guard.as_ref();
            let req = &mut self.running[req_idx];
            assert_eq!(req.phase, RequestPhase::AwaitingSample);
            let tok = if batch_tokens.len() == 1 {
                let (t, ent_opt) =
                    logits.sample_with_entropy(emit_k, &req.sampling, &mut req.rng_state);
                if let Some(ent) = ent_opt {
                    ent_sum += ent;
                    ent_cnt += 1;
                }
                t
            } else {
                logits.sample(emit_k, &req.sampling, &mut req.rng_state)
            };
            if let Some(close_toks) =
                Self::try_intercept_think_eos(think_guard_ref, &self.metrics, req, tok)
            {
                req.phase = RequestPhase::Inject {
                    tokens: close_toks,
                    cursor: 0,
                    emit_from: 0,
                };
                continue;
            }
            req.completion_tokens += 1;
            self.metrics
                .generation_tokens_total
                .fetch_add(1, Ordering::Relaxed);
            Self::observe_think_token(think_guard_ref, req, tok);

            let is_stop = req.sampling.stop_tokens.contains(&tok);
            let is_len = req.completion_tokens >= req.sampling.max_tokens;
            let event = if is_stop {
                StepEvent::Finished {
                    token_id: Some(tok),
                    reason: FinishReason::Stop,
                }
            } else if is_len {
                StepEvent::Finished {
                    token_id: Some(tok),
                    reason: FinishReason::Length,
                }
            } else {
                StepEvent::Token(tok)
            };
            let finished = matches!(event, StepEvent::Finished { .. });
            let send_res = req.tx.try_send(StepDelta {
                req_id: req.req_id,
                event,
                prompt_tokens: req.prompt_tokens.len(),
                cached_tokens: req.kv_state.cached_tokens,
                completion_tokens: req.completion_tokens,
            });
            if finished || send_res.is_err() {
                finished_indices.push(req_idx);
            } else {
                let next_phase = self.next_decode_phase_or_guard(req_idx, tok);
                self.running[req_idx].phase = next_phase;
            }
        }

        if ent_cnt > 0 {
            self.runner
                .notify_decode_entropy(batch_tokens.len(), ent_sum / (ent_cnt as f32));
        }

        finished_indices.sort_unstable();
        finished_indices.dedup();
        for &idx in finished_indices.iter().rev() {
            let req = self.running.remove(idx);
            self.clear_prompt_progress(req.req_id);
            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
            self.runner.free_seq(req.kv_state);
        }
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);

        Ok(batch_tokens.len())
    }
}
