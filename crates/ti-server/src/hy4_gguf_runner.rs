use std::path::{Path, PathBuf};

use ti_hy4::dfly2::DFLY_KMAX;
use ti_hy4::gguf::{Hy4GgufRuntime, Hy4GgufRuntimeOptions};
use ti_hy4::gpu_runtime::{BatchTokenStep, Hy4PhaseTelemetry};
use ti_kv::SeqKvState;
use ti_sched::{DraftCandidate, LogitRow, ModelRunner, RunnerStepMetrics, SamplingParams};

use crate::telemetry::{EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData};

pub struct Hy4GgufModelRunner {
    pub rt: Hy4GgufRuntime,
    dfly_max_k: usize,
}

impl Hy4GgufModelRunner {
    pub fn new(rt: Hy4GgufRuntime, dfly_max_k: usize) -> Self {
        Self {
            rt,
            dfly_max_k: dfly_max_k.clamp(1, DFLY_KMAX),
        }
    }

    pub fn open(
        gguf_path: &Path,
        engram_path: Option<&Path>,
        opts: Hy4GgufRuntimeOptions,
    ) -> Result<Self, String> {
        let dfly_max_k = opts.dfly_max_k.clamp(1, DFLY_KMAX);
        let rt = Hy4GgufRuntime::open(gguf_path, engram_path, opts)?;
        Ok(Self::new(rt, dfly_max_k))
    }

    #[inline]
    pub fn vram_used_bytes(&self) -> usize {
        self.rt.vram_used_bytes()
    }

    #[inline]
    pub fn zone_a_used_bytes(&self) -> usize {
        self.rt.zone_a_used_bytes()
    }

    #[inline]
    pub fn vram_expert_count(&self) -> usize {
        self.rt.vram_expert_count()
    }

    #[inline]
    pub fn max_context(&self) -> usize {
        self.rt.max_context()
    }

    #[inline]
    pub fn max_chunk(&self) -> usize {
        self.rt.max_chunk()
    }

    #[inline]
    pub fn has_engram(&self) -> bool {
        self.rt.has_engram()
    }

    #[inline]
    pub fn has_dfly21(&self) -> bool {
        self.rt.has_dfly21()
    }

    #[inline]
    pub fn hist1024_sampling(&self) -> bool {
        self.rt.hist1024_sampling()
    }

    #[inline]
    pub fn set_hist1024_sampling(&mut self, enable: bool) {
        self.rt.set_hist1024_sampling(enable);
    }

    pub fn set_record_profile_path(&mut self, path: Option<PathBuf>) {
        self.rt.set_record_profile_path(path);
    }

    #[inline]
    pub fn phase_telemetry(&self) -> Hy4PhaseTelemetry {
        self.rt.phase_telemetry()
    }
}

impl ModelRunner for Hy4GgufModelRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        self.rt.set_cuda_ctx_current()
    }

    fn kv_window(&self) -> usize {
        self.rt.kv_window()
    }

    fn kv_budget_blocks(&self) -> Option<usize> {
        let b = self.rt.kv_budget_blocks();
        if b > 0 {
            Some(b)
        } else {
            None
        }
    }

    fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        self.rt.take_step_metrics()
    }

    fn flush_profile(&self) {
        let _ = self.rt.flush_expert_profile();
    }

    fn vocab_size(&self) -> usize {
        self.rt.vocab_size()
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.rt.allocate_seq(prompt_tokens)
    }

    fn allocate_seq_with_adapter(
        &mut self,
        prompt_tokens: &[i32],
        adapter_key: u64,
    ) -> Result<SeqKvState, String> {
        self.rt
            .allocate_seq_with_adapter(prompt_tokens, Some(adapter_key))
    }

    fn set_batch_proj_scales(&mut self, row_proj_scales: &[f32]) {
        let _ = self.rt.set_batch_proj_scales(row_proj_scales);
    }

    fn set_batch_steer_strengths(&mut self, row_steer_strengths: &[f32]) {
        let _ = self.rt.set_batch_steer_strengths(row_steer_strengths);
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.rt.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.rt.rollback_reserved_positions(seq, orig_len);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.rt.commit_prefix_dsa_only(seq, full_tokens);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.rt.commit_prefix(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.rt.free_seq(seq);
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.rt.draft_tokens_with_history(
            anchor_tok,
            anchor_pos,
            seq,
            &[],
            max_draft,
            sampling,
            rng_state,
        )
    }

    fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.rt.draft_tokens_with_history(
            anchor_tok,
            anchor_pos,
            seq,
            history,
            max_draft,
            sampling,
            rng_state,
        )
    }

    fn max_single_spec_draft(&self) -> usize {
        if self.rt.has_dfly21() {
            self.dfly_max_k
        } else {
            7
        }
    }

    fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        self.rt.snapshot_swa_for_spec(swa_slots)
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        all_swa_slots: &[usize],
        rollback_from: usize,
    ) -> Result<(), String> {
        self.rt.finish_spec_verify(
            seq,
            new_len,
            accepted_row,
            all_swa_slots,
            rollback_from,
        )
    }

    fn notify_spec_outcome(&mut self, drafted: usize, accepted: usize, entropy_nats: f32) {
        self.rt.notify_spec_outcome(drafted, accepted, entropy_nats);
    }

    fn notify_decode_entropy(&mut self, batch_m: usize, entropy_nats: f32) {
        self.rt.notify_decode_entropy(batch_m, entropy_nats);
    }

    fn supports_compact_logits(&self) -> bool {
        true
    }

    fn supports_compact_logits_with_z(&self) -> bool {
        true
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
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        };
        self.rt
            .step_batch_compact_with_z(&batch, row_margins, row_min_counts, row_sampling)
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
        row_margins: &[f32],
        row_min_counts: &[usize],
    ) -> Result<Vec<LogitRow>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        };
        self.rt
            .step_batch_compact(&batch, row_margins, row_min_counts)
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        };
        self.rt.step_batch(&batch)
    }
}

impl PhaseMetricsSnapshot for Hy4GgufModelRunner {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Hy4
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        PhaseTelemetryData::from_hy4(self.rt.phase_telemetry())
    }
}
