use std::sync::atomic::Ordering;

use ti_kv::SeqKvState;

use crate::metrics::{FinishReason, StepDelta, StepEvent};
use crate::runner::{BatchedSpecDraftReq, ModelRunner};
use crate::sampling::{
    logit_row_margin, logit_row_margin_with_z, logit_row_min_count, probs_entropy_nats,
    specinfer_verify_step_probs, DraftCandidate, SamplingParams, StepLogits,
};
use crate::spec_control::{BATCHED_SPEC_MAX_PER_REQ_K, VERIFY_COST_MAX_M};

use super::{RequestPhase, Scheduler};

impl<R: ModelRunner> Scheduler<R> {
    pub(super) fn try_step_batched_spec(&mut self) -> Result<Option<usize>, String> {
        let c = self.running.len();
        if !(2..=4).contains(&c)
            || !self.runner.supports_batched_spec()
            || self.cfg.max_batch_tokens <= c
        {
            return Ok(None);
        }
        let max_extra = self.cfg.max_batch_tokens.min(VERIFY_COST_MAX_M).saturating_sub(c);
        if max_extra == 0 {
            return Ok(None);
        }
        let win = self.runner.kv_window().max(1);
        let mut anchors: [i32; 4] = [0; 4];
        let mut base_lens: [usize; 4] = [0; 4];
        let mut eligibles: [bool; 4] = [false; 4];
        let mut max_req_ks: [usize; 4] = [0; 4];
        let mut any_eligible = false;
        for i in 0..c {
            let RequestPhase::Decode { next_token } = self.running[i].phase else {
                return Ok(None);
            };
            let a = self.running[i].all_tokens.len();
            let rem_emit = self.running[i]
                .sampling
                .max_tokens
                .saturating_sub(self.running[i].completion_tokens);
            let room_in_win = win - (a % win);
            let max_req_k = rem_emit
                .saturating_sub(1)
                .min(room_in_win.saturating_sub(1))
                .min(BATCHED_SPEC_MAX_PER_REQ_K);
            let elig = max_req_k > 0;
            anchors[i] = next_token;
            base_lens[i] = a;
            eligibles[i] = elig;
            max_req_ks[i] = max_req_k;
            if elig {
                any_eligible = true;
            }
        }
        if !any_eligible {
            return Ok(None);
        }

        let drafted_vec = {
            let draft_scales: Vec<f32> = (0..c)
                .map(|i| self.running[i].adapter.lora_scale)
                .collect();
            self.runner.set_draft_lora_scales(&draft_scales);
            let mut req_views: Vec<BatchedSpecDraftReq<'_>> = Vec::with_capacity(c);
            for i in 0..c {
                req_views.push(BatchedSpecDraftReq {
                    anchor_tok: anchors[i],
                    anchor_pos: base_lens[i],
                    seq: &self.running[i].kv_state,
                    sampling: &self.running[i].sampling,
                    history: &self.running[i].all_tokens,
                    rng_state: self.running[i].rng_state,
                    eligible: eligibles[i],
                    max_k: max_req_ks[i],
                });
            }
            self.runner.draft_batch_multi_k(&req_views, max_extra)?
        };
        if drafted_vec.len() != c {
            return Ok(None);
        }

        let mut orig_rng_states: [u64; 4] = [0; 4];
        let mut drafts: [Vec<DraftCandidate>; 4] =
            [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut n_spec = 0usize;
        for i in 0..c {
            orig_rng_states[i] = self.running[i].rng_state;
            let (mut cands, new_rng) = drafted_vec[i].clone();
            self.running[i].rng_state = new_rng;
            let take_k = if eligibles[i] {
                cands
                    .len()
                    .min(max_req_ks[i])
                    .min(max_extra.saturating_sub(n_spec))
            } else {
                0
            };
            if take_k > 0 {
                cands.truncate(take_k);
                n_spec += take_k;
                drafts[i] = cands;
            }
        }
        if n_spec == 0 {
            return Ok(None);
        }

        let mut orig_kv_lens: [usize; 4] = [0; 4];
        let mut reserved_slots: Vec<Vec<(usize, usize)>> = Vec::with_capacity(c);
        for i in 0..c {
            orig_kv_lens[i] = self.running[i].kv_state.seq_len;
            let add_n = 1 + drafts[i].len();
            match self.runner.reserve_positions(&mut self.running[i].kv_state, add_n) {
                Ok(sl) => {
                    assert_eq!(sl.len(), add_n);
                    reserved_slots.push(sl);
                }
                Err(_) => {
                    for j in 0..i {
                        self.runner
                            .rollback_reserved_positions(&mut self.running[j].kv_state, orig_kv_lens[j]);
                    }
                    for j in 0..c {
                        self.running[j].rng_state = orig_rng_states[j];
                    }
                    return Ok(None);
                }
            }
        }

        let total_m = c + n_spec;
        let mut spec_swa_slots: Vec<usize> = Vec::with_capacity(n_spec);
        let mut req_backup_start: [Option<usize>; 4] = [None; 4];
        for i in 0..c {
            if !drafts[i].is_empty() {
                req_backup_start[i] = Some(spec_swa_slots.len());
                for sl in &reserved_slots[i][1..] {
                    spec_swa_slots.push(sl.1);
                }
            }
        }
        if let Err(e) = self.runner.snapshot_swa_for_spec(&spec_swa_slots) {
            for j in 0..c {
                self.running[j].rng_state = orig_rng_states[j];
                self.runner
                    .rollback_reserved_positions(&mut self.running[j].kv_state, orig_kv_lens[j]);
            }
            return Err(e);
        }

        let mut batch_tokens: Vec<i32> = Vec::with_capacity(total_m);
        let mut batch_pos: Vec<i32> = Vec::with_capacity(total_m);
        let mut batch_slots: Vec<(usize, usize)> = Vec::with_capacity(total_m);
        let mut batch_req_idx: Vec<usize> = Vec::with_capacity(total_m);
        let mut batch_hist_lens: Vec<usize> = Vec::with_capacity(total_m);
        let mut req_anchor_row: [usize; 4] = [0; 4];

        for i in 0..c {
            let a = base_lens[i];
            let anchor_tok = anchors[i];
            req_anchor_row[i] = batch_tokens.len();
            self.running[i].all_tokens.push(anchor_tok);
            batch_tokens.push(anchor_tok);
            batch_pos.push(a as i32);
            batch_slots.push(reserved_slots[i][0]);
            batch_req_idx.push(i);
            batch_hist_lens.push(self.running[i].all_tokens.len());
            for (k_i, dc) in drafts[i].iter().enumerate() {
                self.running[i].all_tokens.push(dc.token_id);
                batch_tokens.push(dc.token_id);
                batch_pos.push((a + 1 + k_i) as i32);
                batch_slots.push(reserved_slots[i][1 + k_i]);
                batch_req_idx.push(i);
                batch_hist_lens.push(self.running[i].all_tokens.len());
            }
        }

        let logit_rows: Vec<usize> = (0..total_m).collect();
        let any_penalties = (0..c).any(|idx| self.running[idx].sampling.has_penalties());
        let any_contrastive = (0..c).any(|idx| self.running[idx].sampling.has_contrastive_beta());
        let use_compact_with_z =
            !any_penalties && !any_contrastive && self.runner.supports_compact_logits_with_z();
        let use_compact = use_compact_with_z
            || (!any_penalties && !any_contrastive && self.runner.supports_compact_logits());
        let step_res: Result<StepLogits, String> = {
            let hist_refs: Vec<&[i32]> = batch_req_idx
                .iter()
                .zip(batch_hist_lens.iter())
                .map(|(&idx, &hlen)| &self.running[idx].all_tokens[..hlen])
                .collect();
            let seq_refs: Vec<&SeqKvState> = batch_req_idx
                .iter()
                .map(|&idx| &self.running[idx].kv_state)
                .collect();
            let row_lora_scales: Vec<f32> = batch_req_idx
                .iter()
                .map(|&idx| self.running[idx].adapter.lora_scale)
                .collect();
            self.runner.set_batch_lora_scales(&row_lora_scales);
            let row_proj_scales: Vec<f32> = batch_req_idx
                .iter()
                .map(|&idx| self.running[idx].adapter.proj_scale)
                .collect();
            self.runner.set_batch_proj_scales(&row_proj_scales);
            let row_engram_alphas: Vec<f32> = batch_req_idx
                .iter()
                .map(|&idx| self.running[idx].adapter.engram_alpha)
                .collect();
            self.runner.set_batch_engram_alphas(&row_engram_alphas);
            let row_steer_strengths: Vec<f32> = batch_req_idx
                .iter()
                .map(|&idx| self.running[idx].adapter.steer_strength)
                .collect();
            self.runner.set_batch_steer_strengths(&row_steer_strengths);
            let row_cassette_betas: Vec<f32> = batch_req_idx
                .iter()
                .map(|&idx| self.running[idx].adapter.cassette_beta)
                .collect();
            self.runner.set_batch_cassette_betas(&row_cassette_betas);
            if use_compact_with_z {
                let row_margins: Vec<f32> = batch_req_idx
                    .iter()
                    .map(|&idx| logit_row_margin_with_z(&self.running[idx].sampling))
                    .collect();
                let row_min_counts: Vec<usize> = batch_req_idx
                    .iter()
                    .map(|&idx| logit_row_min_count(&self.running[idx].sampling))
                    .collect();
                let row_sampling: Vec<&SamplingParams> = batch_req_idx
                    .iter()
                    .map(|&idx| &self.running[idx].sampling)
                    .collect();
                self.runner
                    .step_batch_compact_with_z(
                        &batch_tokens,
                        &batch_pos,
                        &hist_refs,
                        &seq_refs,
                        &batch_slots,
                        &logit_rows,
                        &row_margins,
                        &row_min_counts,
                        &row_sampling,
                    )
                    .map(StepLogits::Rows)
            } else if use_compact {
                let row_margins: Vec<f32> = batch_req_idx
                    .iter()
                    .map(|&idx| logit_row_margin(&self.running[idx].sampling))
                    .collect();
                let row_min_counts: Vec<usize> = batch_req_idx
                    .iter()
                    .map(|&idx| logit_row_min_count(&self.running[idx].sampling))
                    .collect();
                self.runner
                    .step_batch_compact(
                        &batch_tokens,
                        &batch_pos,
                        &hist_refs,
                        &seq_refs,
                        &batch_slots,
                        &logit_rows,
                        &row_margins,
                        &row_min_counts,
                    )
                    .map(StepLogits::Rows)
            } else {
                let vocab = self.runner.vocab_size();
                self.runner
                    .step_batch(
                        &batch_tokens,
                        &batch_pos,
                        &hist_refs,
                        &seq_refs,
                        &batch_slots,
                        &logit_rows,
                    )
                    .map(|data| StepLogits::Flat { data, vocab })
            }
        };
        let logits = match step_res {
            Ok(l) => l,
            Err(e) => {
                for i in 0..c {
                    self.running[i].all_tokens.truncate(base_lens[i]);
                    self.running[i].rng_state = orig_rng_states[i];
                    self.runner
                        .rollback_reserved_positions(&mut self.running[i].kv_state, orig_kv_lens[i]);
                }
                return Err(e);
            }
        };

        let step_met = self.runner.take_step_metrics();
        self.metrics.record_step_metrics(&step_met);
        match &logits {
            StepLogits::Flat { data, vocab } => assert_eq!(
                data.len(),
                total_m * *vocab,
                "batched spec step_batch logits length mismatch"
            ),
            StepLogits::Rows(rows) => assert_eq!(
                rows.len(),
                total_m,
                "batched spec step_batch_compact rows length mismatch"
            ),
        }

        let mut total_accepted = 0usize;
        let mut finished_indices: Vec<usize> = Vec::new();
        let mut ent_sum = 0.0f32;
        let mut ent_cnt = 0usize;

        for i in 0..c {
            let row0 = req_anchor_row[i];
            let req = &mut self.running[i];
            let is_greedy = req.sampling.temperature <= 0.0 || req.sampling.top_k == 1;

            let mut emitted_buf: [i32; BATCHED_SPEC_MAX_PER_REQ_K + 1] =
                [0; BATCHED_SPEC_MAX_PER_REQ_K + 1];
            let mut emitted_len = 0usize;
            let mut next_tok = 0i32;

            if !drafts[i].is_empty() {
                let k_i = drafts[i].len();
                let mut draft_ids = [0i32; BATCHED_SPEC_MAX_PER_REQ_K];
                for (di, dc) in drafts[i].iter().enumerate() {
                    draft_ids[di] = dc.token_id;
                }
                let b_start = req_backup_start[i].unwrap_or(0);
                let mut acc_i = 0usize;
                for j in 0..=k_i {
                    let extra_gen = &draft_ids[..j];
                    if j < k_i {
                        let dc = &drafts[i][j];
                        let (accepted, tok) = if is_greedy {
                            let t_j = logits.sample_contrastive(
                                row0 + j,
                                &req.penalty_tracker,
                                extra_gen,
                                &req.sampling,
                                dc,
                                &mut req.rng_state,
                            );
                            (t_j == dc.token_id, t_j)
                        } else {
                            let p_vec = logits.compute_probs_contrastive(
                                row0 + j,
                                &req.penalty_tracker,
                                extra_gen,
                                &req.sampling,
                                dc,
                            );
                            ent_sum += probs_entropy_nats(&p_vec);
                            ent_cnt += 1;
                            specinfer_verify_step_probs(&p_vec, dc, &mut req.rng_state)
                        };
                        emitted_buf[emitted_len] = tok;
                        emitted_len += 1;
                        if accepted {
                            acc_i += 1;
                        } else {
                            next_tok = tok;
                            break;
                        }
                    } else {
                        let bonus = logits.sample(
                            row0 + k_i,
                            &req.penalty_tracker,
                            extra_gen,
                            &req.sampling,
                            &mut req.rng_state,
                        );
                        emitted_buf[emitted_len] = bonus;
                        emitted_len += 1;
                        next_tok = bonus;
                    }
                }
                total_accepted += acc_i;
                let new_len = base_lens[i] + 1 + acc_i;
                req.all_tokens.truncate(new_len);
                let acc_row = row0 + acc_i;
                self.runner.finish_batched_spec_slot_multi(
                    &mut req.kv_state,
                    new_len,
                    acc_row,
                    &spec_swa_slots[b_start..b_start + k_i],
                    b_start,
                    acc_i,
                    k_i,
                )?;
            } else {
                let tok = logits.sample(
                    row0,
                    &req.penalty_tracker,
                    &[],
                    &req.sampling,
                    &mut req.rng_state,
                );
                emitted_buf[0] = tok;
                emitted_len = 1;
                next_tok = tok;
            }

            self.commit_req_prefix_if_needed(i, false);

            let think_guard_ref = self.think_guard.as_ref();
            let req = &mut self.running[i];
            req.phase = RequestPhase::AwaitingSample;
            let mut is_done = false;
            let mut retry_inject: Option<Vec<i32>> = None;
            for (ei, &tok) in emitted_buf[..emitted_len].iter().enumerate() {
                if ei + 1 == emitted_len {
                    if let Some(close_toks) = Self::try_intercept_think_eos(
                        think_guard_ref,
                        &self.think_guard_rules,
                        &self.metrics,
                        req,
                        tok,
                    ) {
                        retry_inject = Some(close_toks);
                        break;
                    }
                }
                req.completion_tokens += 1;
                req.penalty_tracker.observe_generated(tok);
                self.metrics
                    .generation_tokens_total
                    .fetch_add(1, Ordering::Relaxed);
                Self::observe_think_token(think_guard_ref, &self.think_guard_rules, req, tok);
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
                    prompt_tokens: req.orig_prompt_len,
                    cached_tokens: req.orig_cached_tokens,
                    completion_tokens: req.completion_tokens,
                });
                if finished || send_res.is_err() {
                    is_done = true;
                    break;
                }
            }
            if let Some(close_toks) = retry_inject {
                self.running[i].phase = RequestPhase::Inject {
                    tokens: close_toks,
                    cursor: 0,
                    emit_from: 0,
                };
            } else if is_done {
                finished_indices.push(i);
            } else {
                let next_phase = self.next_decode_phase_or_guard(i, next_tok);
                self.running[i].phase = next_phase;
            }
        }

        self.metrics
            .decode_steps_total
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .batch_tokens_total
            .fetch_add(total_m as u64, Ordering::Relaxed);
        self.metrics
            .spec_draft_tokens_total
            .fetch_add(n_spec as u64, Ordering::Relaxed);
        self.metrics
            .spec_accepted_tokens_total
            .fetch_add(total_accepted as u64, Ordering::Relaxed);
        self.metrics
            .spec_verify_steps_total
            .fetch_add(1, Ordering::Relaxed);

        let mean_ent = if ent_cnt > 0 {
            ent_sum / (ent_cnt as f32)
        } else {
            -1.0
        };
        self.runner
            .notify_spec_outcome(n_spec, total_accepted, mean_ent);

        finished_indices.sort_unstable();
        finished_indices.dedup();
        for &idx in finished_indices.iter().rev() {
            let req = self.running.remove(idx);
            self.clear_prompt_progress(req.req_id);
            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
            self.runner.free_seq(req.kv_state);
            drop(req.kv_reservation);
        }
        if !finished_indices.is_empty() {
            self.maybe_clear_preempt_hold();
        }
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);

        Ok(Some(total_m))
    }

    pub(super) fn try_step_single_spec(&mut self) -> Result<Option<usize>, String> {
        if let RequestPhase::Decode {
            next_token: anchor_tok,
        } = self.running[0].phase
        {
            let a = self.running[0].all_tokens.len();
            let rem_emit = self.running[0]
                .sampling
                .max_tokens
                .saturating_sub(self.running[0].completion_tokens);
            let win = self.runner.kv_window().max(1);
            let room_in_win = win - (a % win);
            let runner_cap = self.runner.max_single_spec_draft().min(15);
            let max_draft = runner_cap
                .min(rem_emit.saturating_sub(1))
                .min(room_in_win.saturating_sub(1))
                .min(self.cfg.max_batch_tokens.saturating_sub(1));
            if max_draft > 0 {
                let orig_rng_state = self.running[0].rng_state;
                let draft_scale = self.running[0].adapter.lora_scale;
                self.runner.set_draft_lora_scales(&[draft_scale]);
                let drafted = {
                    let req0 = &mut self.running[0];
                    match self.runner.draft_tokens_with_history(
                        anchor_tok,
                        a,
                        &req0.kv_state,
                        &req0.all_tokens,
                        max_draft,
                        &req0.sampling,
                        &mut req0.rng_state,
                    ) {
                        Ok(d) => d,
                        Err(e) => {
                            req0.rng_state = orig_rng_state;
                            return Err(e);
                        }
                    }
                };
                if !drafted.is_empty() {
                    assert!(
                        drafted.len() <= max_draft,
                        "runner drafted {} > max_draft {max_draft}",
                        drafted.len()
                    );
                    let orig_kv_len = self.running[0].kv_state.seq_len;
                    if let Ok(slots) = self
                        .runner
                        .reserve_positions(&mut self.running[0].kv_state, 1 + drafted.len())
                    {
                        let m = drafted.len();
                        assert_eq!(slots.len(), 1 + m);
                        let swa_slots: Vec<usize> = slots[1..].iter().map(|s| s.1).collect();
                        if let Err(e) = self.runner.snapshot_swa_for_spec(&swa_slots) {
                            self.running[0].rng_state = orig_rng_state;
                            self.runner.rollback_reserved_positions(
                                &mut self.running[0].kv_state,
                                orig_kv_len,
                            );
                            return Err(e);
                        }

                        let mut tokens = Vec::with_capacity(1 + m);
                        let mut positions = Vec::with_capacity(1 + m);
                        tokens.push(anchor_tok);
                        positions.push(a as i32);
                        self.running[0].all_tokens.push(anchor_tok);
                        for (i, dc) in drafted.iter().enumerate() {
                            tokens.push(dc.token_id);
                            positions.push((a + 1 + i) as i32);
                            self.running[0].all_tokens.push(dc.token_id);
                        }
                        let logit_rows: Vec<usize> = (0..=m).collect();
                        let any_penalties = self.running[0].sampling.has_penalties();
                        let any_contrastive = self.running[0].sampling.has_contrastive_beta();
                        let use_compact_with_z = !any_penalties
                            && !any_contrastive
                            && self.runner.supports_compact_logits_with_z();
                        let use_compact = use_compact_with_z
                            || (!any_penalties
                                && !any_contrastive
                                && self.runner.supports_compact_logits());
                        let step_res: Result<StepLogits, String> = {
                            let hist_all = self.running[0].all_tokens.as_slice();
                            let mut hist_refs: Vec<&[i32]> = Vec::with_capacity(1 + m);
                            for i in 0..=m {
                                hist_refs.push(&hist_all[..a + 1 + i]);
                            }
                            let seq_refs = vec![&self.running[0].kv_state; 1 + m];
                            let row_lora_scales =
                                vec![self.running[0].adapter.lora_scale; 1 + m];
                            self.runner.set_batch_lora_scales(&row_lora_scales);
                            let row_proj_scales =
                                vec![self.running[0].adapter.proj_scale; 1 + m];
                            self.runner.set_batch_proj_scales(&row_proj_scales);
                            let row_engram_alphas =
                                vec![self.running[0].adapter.engram_alpha; 1 + m];
                            self.runner.set_batch_engram_alphas(&row_engram_alphas);
                            let row_steer_strengths =
                                vec![self.running[0].adapter.steer_strength; 1 + m];
                            self.runner.set_batch_steer_strengths(&row_steer_strengths);
                            let row_cassette_betas =
                                vec![self.running[0].adapter.cassette_beta; 1 + m];
                            self.runner.set_batch_cassette_betas(&row_cassette_betas);
                            if use_compact_with_z {
                                let row_margins = vec![
                                    logit_row_margin_with_z(&self.running[0].sampling);
                                    1 + m
                                ];
                                let row_min_counts =
                                    vec![logit_row_min_count(&self.running[0].sampling); 1 + m];
                                let row_sampling = vec![&self.running[0].sampling; 1 + m];
                                self.runner
                                    .step_batch_compact_with_z(
                                        &tokens,
                                        &positions,
                                        &hist_refs,
                                        &seq_refs,
                                        &slots,
                                        &logit_rows,
                                        &row_margins,
                                        &row_min_counts,
                                        &row_sampling,
                                    )
                                    .map(StepLogits::Rows)
                            } else if use_compact {
                                let row_margins =
                                    vec![logit_row_margin(&self.running[0].sampling); 1 + m];
                                let row_min_counts =
                                    vec![logit_row_min_count(&self.running[0].sampling); 1 + m];
                                self.runner
                                    .step_batch_compact(
                                        &tokens,
                                        &positions,
                                        &hist_refs,
                                        &seq_refs,
                                        &slots,
                                        &logit_rows,
                                        &row_margins,
                                        &row_min_counts,
                                    )
                                    .map(StepLogits::Rows)
                            } else {
                                let vocab = self.runner.vocab_size();
                                self.runner
                                    .step_batch(
                                        &tokens,
                                        &positions,
                                        &hist_refs,
                                        &seq_refs,
                                        &slots,
                                        &logit_rows,
                                    )
                                    .map(|data| StepLogits::Flat { data, vocab })
                            }
                        };
                        let logits = match step_res {
                            Ok(l) => l,
                            Err(e) => {
                                self.running[0].all_tokens.truncate(a);
                                self.running[0].rng_state = orig_rng_state;
                                self.runner.rollback_reserved_positions(
                                    &mut self.running[0].kv_state,
                                    orig_kv_len,
                                );
                                return Err(e);
                            }
                        };
                        let step_met = self.runner.take_step_metrics();
                        self.metrics.record_step_metrics(&step_met);
                        match &logits {
                            StepLogits::Flat { data, vocab } => assert_eq!(
                                data.len(),
                                (1 + m) * *vocab,
                                "spec step_batch logits length mismatch"
                            ),
                            StepLogits::Rows(rows) => assert_eq!(
                                rows.len(),
                                1 + m,
                                "spec step_batch_compact rows length mismatch"
                            ),
                        }

                        let mut accepted_draft = 0usize;
                        let mut emitted = Vec::with_capacity(1 + m);
                        let mut bonus = 0i32;
                        let mut ent_sum = 0.0f32;
                        let mut ent_cnt = 0usize;
                        {
                            let req0 = &mut self.running[0];
                            let is_greedy = req0.sampling.temperature <= 0.0
                                || req0.sampling.top_k == 1;
                            let mut draft_ids = [0i32; 15];
                            for (di, dc) in drafted.iter().enumerate() {
                                draft_ids[di] = dc.token_id;
                            }
                            for i in 0..=m {
                                let extra_gen = &draft_ids[..i];
                                if i < m {
                                    if is_greedy {
                                        let t_i = logits.sample_contrastive(
                                            i,
                                            &req0.penalty_tracker,
                                            extra_gen,
                                            &req0.sampling,
                                            &drafted[i],
                                            &mut req0.rng_state,
                                        );
                                        if t_i == drafted[i].token_id {
                                            emitted.push(drafted[i].token_id);
                                            accepted_draft += 1;
                                        } else {
                                            bonus = t_i;
                                            emitted.push(t_i);
                                            break;
                                        }
                                    } else {
                                        let p_vec = logits.compute_probs_contrastive(
                                            i,
                                            &req0.penalty_tracker,
                                            extra_gen,
                                            &req0.sampling,
                                            &drafted[i],
                                        );
                                        ent_sum += probs_entropy_nats(&p_vec);
                                        ent_cnt += 1;
                                        let (ok, tok) = specinfer_verify_step_probs(
                                            &p_vec,
                                            &drafted[i],
                                            &mut req0.rng_state,
                                        );
                                        if ok {
                                            emitted.push(tok);
                                            accepted_draft += 1;
                                        } else {
                                            bonus = tok;
                                            emitted.push(tok);
                                            break;
                                        }
                                    }
                                } else {
                                    let t_i = logits.sample(
                                        i,
                                        &req0.penalty_tracker,
                                        extra_gen,
                                        &req0.sampling,
                                        &mut req0.rng_state,
                                    );
                                    bonus = t_i;
                                    emitted.push(t_i);
                                }
                            }
                        }

                        let new_kv_len = a + 1 + accepted_draft;
                        self.running[0].all_tokens.truncate(new_kv_len);
                        self.runner.finish_spec_verify(
                            &mut self.running[0].kv_state,
                            new_kv_len,
                            accepted_draft,
                            &swa_slots,
                            accepted_draft,
                        )?;
                        let mean_ent = if ent_cnt > 0 {
                            ent_sum / (ent_cnt as f32)
                        } else {
                            -1.0
                        };
                        self.runner.notify_spec_outcome(m, accepted_draft, mean_ent);

                        self.commit_req_prefix_if_needed(0, false);

                        self.metrics
                            .decode_steps_total
                            .fetch_add(1, Ordering::Relaxed);
                        self.metrics
                            .batch_tokens_total
                            .fetch_add((1 + m) as u64, Ordering::Relaxed);
                        self.metrics
                            .spec_draft_tokens_total
                            .fetch_add(m as u64, Ordering::Relaxed);
                        self.metrics
                            .spec_accepted_tokens_total
                            .fetch_add(accepted_draft as u64, Ordering::Relaxed);
                        self.metrics
                            .spec_verify_steps_total
                            .fetch_add(1, Ordering::Relaxed);

                        let think_guard_ref = self.think_guard.as_ref();
                        let req = &mut self.running[0];
                        req.phase = RequestPhase::AwaitingSample;
                        let mut is_done = false;
                        let mut retry_inject: Option<Vec<i32>> = None;
                        let emitted_len = emitted.len();
                        for (ei, tok) in emitted.into_iter().enumerate() {
                            if ei + 1 == emitted_len {
                                if let Some(close_toks) = Self::try_intercept_think_eos(
                                    think_guard_ref,
                                    &self.think_guard_rules,
                                    &self.metrics,
                                    req,
                                    tok,
                                ) {
                                    retry_inject = Some(close_toks);
                                    break;
                                }
                            }
                            req.completion_tokens += 1;
                            req.penalty_tracker.observe_generated(tok);
                            self.metrics
                                .generation_tokens_total
                                .fetch_add(1, Ordering::Relaxed);
                            Self::observe_think_token(
                                think_guard_ref,
                                &self.think_guard_rules,
                                req,
                                tok,
                            );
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
                                prompt_tokens: req.orig_prompt_len,
                                cached_tokens: req.orig_cached_tokens,
                                completion_tokens: req.completion_tokens,
                            });
                            if finished || send_res.is_err() {
                                is_done = true;
                                break;
                            }
                        }
                        if let Some(close_toks) = retry_inject {
                            self.running[0].phase = RequestPhase::Inject {
                                tokens: close_toks,
                                cursor: 0,
                                emit_from: 0,
                            };
                        } else if is_done {
                            let req = self.running.remove(0);
                            self.clear_prompt_progress(req.req_id);
                            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
                            self.runner.free_seq(req.kv_state);
                            drop(req.kv_reservation);
                            self.maybe_clear_preempt_hold();
                            self.metrics.requests_active.store(0, Ordering::Relaxed);
                        } else {
                            let next_phase = self.next_decode_phase_or_guard(0, bonus);
                            self.running[0].phase = next_phase;
                        }
                        return Ok(Some(1 + m));
                    } else {
                        self.running[0].rng_state = orig_rng_state;
                    }
                }
            }
        }
        Ok(None)
    }
}
