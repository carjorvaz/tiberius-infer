use std::sync::mpsc::SyncSender;

use ti_kv::SeqKvState;

use crate::metrics::{Priority, RunnerStepMetrics, StepDelta};
use crate::sampling::{DraftCandidate, LogitRow, SamplingParams};

pub struct BatchedSpecDraftReq<'a> {
    pub anchor_tok: i32,
    pub anchor_pos: usize,
    pub seq: &'a SeqKvState,
    pub sampling: &'a SamplingParams,
    pub history: &'a [i32],
    pub rng_state: u64,
    pub eligible: bool,
    pub max_k: usize,
}

pub trait ModelRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn splice_prompt_prefix(&self, _prompt: &[i32]) -> Option<Vec<i32>> {
        None
    }
    fn kv_window(&self) -> usize {
        512
    }
    fn kv_budget_blocks(&self) -> Option<usize> {
        None
    }
    fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        RunnerStepMetrics::default()
    }
    fn flush_profile(&self) {}
    fn vocab_size(&self) -> usize;
    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String>;
    fn allocate_seq_with_adapter(
        &mut self,
        prompt_tokens: &[i32],
        _adapter_key: u64,
    ) -> Result<SeqKvState, String> {
        self.allocate_seq(prompt_tokens)
    }
    fn set_batch_lora_scales(&mut self, _row_lora_scales: &[f32]) {}
    fn set_draft_lora_scales(&mut self, _slot_lora_scales: &[f32]) {}
    fn set_batch_proj_scales(&mut self, _row_proj_scales: &[f32]) {}
    fn set_batch_engram_alphas(&mut self, _row_engram_alphas: &[f32]) {}
    fn set_batch_steer_strengths(&mut self, _row_steer_strengths: &[f32]) {}
    fn set_batch_cassette_betas(&mut self, _row_cassette_betas: &[f32]) {}
    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String>;
    fn rollback_reserved_positions(&mut self, _seq: &mut SeqKvState, _orig_len: usize) {}
    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]);
    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let _ = (seq, full_tokens);
    }
    fn free_seq(&mut self, seq: SeqKvState);
    fn draft_tokens(
        &mut self,
        _anchor_tok: i32,
        _anchor_pos: usize,
        _seq: &SeqKvState,
        _max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        Ok(Vec::new())
    }
    fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        _history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.draft_tokens(anchor_tok, anchor_pos, seq, max_draft, sampling, rng_state)
    }
    fn supports_batched_spec(&self) -> bool {
        false
    }
    fn max_single_spec_draft(&self) -> usize {
        7
    }
    fn draft_batch_k1(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        _max_drafted_slots: usize,
    ) -> Result<Vec<(Option<DraftCandidate>, u64)>, String> {
        Ok(reqs.iter().map(|r| (None, r.rng_state)).collect())
    }
    fn draft_batch_multi_k(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Vec<DraftCandidate>, u64)>, String> {
        let k1 = self.draft_batch_k1(reqs, max_drafted_slots)?;
        Ok(k1
            .into_iter()
            .map(|(opt, rng)| match opt {
                Some(dc) => (vec![dc], rng),
                None => (Vec::new(), rng),
            })
            .collect())
    }
    fn snapshot_swa_for_spec(&mut self, _swa_slots: &[usize]) -> Result<(), String> {
        Ok(())
    }
    fn finish_spec_verify(
        &mut self,
        _seq: &mut SeqKvState,
        _new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        Ok(())
    }
    fn finish_batched_spec_slot(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        swa_slot: usize,
        backup_idx: usize,
        rejected: bool,
    ) -> Result<(), String> {
        if rejected {
            let swa_slice = [swa_slot];
            let _ = backup_idx;
            self.finish_spec_verify(seq, new_len, accepted_row, &swa_slice, 0)
        } else {
            self.finish_spec_verify(seq, new_len, accepted_row, &[], 0)
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn finish_batched_spec_slot_multi(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        swa_slots: &[usize],
        backup_start: usize,
        accepted_k: usize,
        drafted_k: usize,
    ) -> Result<(), String> {
        if drafted_k == 0 {
            return Ok(());
        }
        if drafted_k == 1 {
            return self.finish_batched_spec_slot(
                seq,
                new_len,
                accepted_row,
                swa_slots[0],
                backup_start,
                accepted_k == 0,
            );
        }
        for j in 0..drafted_k {
            let rejected = j >= accepted_k;
            self.finish_batched_spec_slot(
                seq,
                new_len,
                accepted_row,
                swa_slots[j],
                backup_start + j,
                rejected,
            )?;
        }
        Ok(())
    }
    fn notify_spec_outcome(&mut self, _drafted: usize, _accepted: usize, _entropy_nats: f32) {}
    fn notify_decode_entropy(&mut self, _batch_m: usize, _entropy_nats: f32) {}
    fn supports_compact_logits(&self) -> bool {
        false
    }
    fn supports_compact_logits_with_z(&self) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    fn step_batch_compact_with_z(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        row_margins: &[f32],
        row_min_counts: &[usize],
        _row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        self.step_batch_compact(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
            row_margins,
            row_min_counts,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn step_batch_compact(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        _row_margins: &[f32],
        _row_min_counts: &[usize],
    ) -> Result<Vec<LogitRow>, String> {
        let flat = self.step_batch(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )?;
        let vocab = self.vocab_size();
        let mut out = Vec::with_capacity(logit_rows.len());
        for i in 0..logit_rows.len() {
            out.push(LogitRow::Full(flat[i * vocab..(i + 1) * vocab].to_vec()));
        }
        Ok(out)
    }
    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String>;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RequestAdapter {
    pub lora_scale: f32,
    pub proj_scale: f32,
    pub engram_alpha: f32,
    pub steer_strength: f32,
    pub cassette_beta: f32,
    pub adapter_key: u64,
}

impl Default for RequestAdapter {
    fn default() -> Self {
        Self {
            lora_scale: 0.0,
            proj_scale: 0.0,
            engram_alpha: 0.0,
            steer_strength: 0.0,
            cassette_beta: 0.0,
            adapter_key: 0,
        }
    }
}

impl RequestAdapter {
    #[inline]
    pub fn new(lora_scale: f32, adapter_key: u64) -> Self {
        Self::with_all(lora_scale, 0.0, 0.0, 0.0, adapter_key)
    }

    #[inline]
    pub fn with_proj(lora_scale: f32, proj_scale: f32, adapter_key: u64) -> Self {
        Self::with_all(lora_scale, proj_scale, 0.0, 0.0, adapter_key)
    }

    #[inline]
    pub fn with_all(
        lora_scale: f32,
        proj_scale: f32,
        engram_alpha: f32,
        steer_strength: f32,
        adapter_key: u64,
    ) -> Self {
        Self::with_cassette(
            lora_scale,
            proj_scale,
            engram_alpha,
            steer_strength,
            0.0,
            adapter_key,
        )
    }

    #[inline]
    pub fn with_cassette(
        lora_scale: f32,
        proj_scale: f32,
        engram_alpha: f32,
        steer_strength: f32,
        cassette_beta: f32,
        adapter_key: u64,
    ) -> Self {
        let ls = if lora_scale.is_finite() && lora_scale != 0.0 {
            lora_scale
        } else {
            0.0
        };
        let ps = if proj_scale.is_finite() && proj_scale != 0.0 {
            proj_scale
        } else {
            0.0
        };
        let ea = if engram_alpha.is_finite() && engram_alpha != 0.0 {
            engram_alpha
        } else {
            0.0
        };
        let ss = if steer_strength.is_finite() && steer_strength != 0.0 {
            steer_strength
        } else {
            0.0
        };
        let cb = if cassette_beta.is_finite() && cassette_beta != 0.0 {
            cassette_beta
        } else {
            0.0
        };
        if ls == 0.0 && ps == 0.0 && ea == 0.0 && ss == 0.0 && cb == 0.0 {
            Self::default()
        } else {
            Self {
                lora_scale: ls,
                proj_scale: ps,
                engram_alpha: ea,
                steer_strength: ss,
                cassette_beta: cb,
                adapter_key,
            }
        }
    }

    #[inline]
    pub fn with_cassette_beta(self, cassette_beta: f32, adapter_key: u64) -> Self {
        Self::with_cassette(
            self.lora_scale,
            self.proj_scale,
            self.engram_alpha,
            self.steer_strength,
            cassette_beta,
            adapter_key,
        )
    }

    #[inline]
    pub fn normalized(self) -> Self {
        Self::with_cassette(
            self.lora_scale,
            self.proj_scale,
            self.engram_alpha,
            self.steer_strength,
            self.cassette_beta,
            self.adapter_key,
        )
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.is_lora_active()
            || self.is_proj_active()
            || self.is_engram_active()
            || self.is_steer_active()
            || self.is_cassette_active()
    }

    #[inline]
    pub fn is_lora_active(&self) -> bool {
        self.lora_scale.is_finite() && self.lora_scale != 0.0
    }

    #[inline]
    pub fn is_proj_active(&self) -> bool {
        self.proj_scale.is_finite() && self.proj_scale != 0.0
    }

    #[inline]
    pub fn is_engram_active(&self) -> bool {
        self.engram_alpha.is_finite() && self.engram_alpha != 0.0
    }

    #[inline]
    pub fn is_steer_active(&self) -> bool {
        self.steer_strength.is_finite() && self.steer_strength != 0.0
    }

    #[inline]
    pub fn is_cassette_active(&self) -> bool {
        self.cassette_beta.is_finite() && self.cassette_beta != 0.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RequestOptions {
    pub adapter: RequestAdapter,
    pub think_budget_tokens: Option<usize>,
}

pub struct RequestSubmission {
    pub req_id: u64,
    pub priority: Priority,
    pub prompt_tokens: Vec<i32>,
    pub sampling: SamplingParams,
    pub tx: SyncSender<StepDelta>,
}

pub struct MockModelRunner {
    pub kv_pool: ti_kv::PagedKvPool,
    pub vocab: usize,
    pub reply_tokens: Vec<i32>,
    pub eos_token: i32,
    pub last_batch_lora_scales: Vec<f32>,
    pub last_draft_lora_scales: Vec<f32>,
    pub last_batch_proj_scales: Vec<f32>,
    pub last_batch_engram_alphas: Vec<f32>,
    pub last_batch_steer_strengths: Vec<f32>,
    pub last_batch_cassette_betas: Vec<f32>,
}

impl MockModelRunner {
    pub fn new(vocab: usize, reply_tokens: Vec<i32>, eos_token: i32) -> Self {
        let sparse = [0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
        let is_swa: Vec<bool> = (0..42).map(|l| !sparse.contains(&l)).collect();
        let kv_pool = ti_kv::PagedKvPool::new(is_swa, 512, ti_kv::KvDtype::Q8, 256, 16);
        Self {
            kv_pool,
            vocab,
            reply_tokens,
            eos_token,
            last_batch_lora_scales: Vec::new(),
            last_draft_lora_scales: Vec::new(),
            last_batch_proj_scales: Vec::new(),
            last_batch_engram_alphas: Vec::new(),
            last_batch_steer_strengths: Vec::new(),
            last_batch_cassette_betas: Vec::new(),
        }
    }
}

impl ModelRunner for MockModelRunner {
    fn kv_window(&self) -> usize {
        self.kv_pool.window
    }

    fn kv_budget_blocks(&self) -> Option<usize> {
        Some(self.kv_pool.max_dsa_blocks)
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        Ok(self.kv_pool.allocate_seq(prompt_tokens)?.0)
    }

    fn allocate_seq_with_adapter(
        &mut self,
        prompt_tokens: &[i32],
        adapter_key: u64,
    ) -> Result<SeqKvState, String> {
        Ok(self
            .kv_pool
            .allocate_seq_for_adapter(prompt_tokens, adapter_key)?
            .0)
    }

    fn set_batch_lora_scales(&mut self, row_lora_scales: &[f32]) {
        self.last_batch_lora_scales.clear();
        self.last_batch_lora_scales.extend_from_slice(row_lora_scales);
    }

    fn set_draft_lora_scales(&mut self, slot_lora_scales: &[f32]) {
        self.last_draft_lora_scales.clear();
        self.last_draft_lora_scales.extend_from_slice(slot_lora_scales);
    }

    fn set_batch_proj_scales(&mut self, row_proj_scales: &[f32]) {
        self.last_batch_proj_scales.clear();
        self.last_batch_proj_scales.extend_from_slice(row_proj_scales);
    }

    fn set_batch_engram_alphas(&mut self, row_engram_alphas: &[f32]) {
        self.last_batch_engram_alphas.clear();
        self.last_batch_engram_alphas
            .extend_from_slice(row_engram_alphas);
    }

    fn set_batch_steer_strengths(&mut self, row_steer_strengths: &[f32]) {
        self.last_batch_steer_strengths.clear();
        self.last_batch_steer_strengths
            .extend_from_slice(row_steer_strengths);
    }

    fn set_batch_cassette_betas(&mut self, row_cassette_betas: &[f32]) {
        self.last_batch_cassette_betas.clear();
        self.last_batch_cassette_betas
            .extend_from_slice(row_cassette_betas);
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.kv_pool.free_seq(seq);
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
        let mut logits = vec![-10.0f32; logit_rows.len() * self.vocab];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let hist = tok_histories[bi];
            let mut matched = 0usize;
            for k in (1..=self.reply_tokens.len()).rev() {
                if hist.ends_with(&self.reply_tokens[..k]) {
                    matched = k;
                    break;
                }
            }
            let chosen = if matched < self.reply_tokens.len() {
                self.reply_tokens[matched]
            } else {
                self.eos_token
            };
            let cid = (chosen as usize).min(self.vocab - 1);
            logits[out_i * self.vocab + cid] = 20.0;
        }
        Ok(logits)
    }
}
