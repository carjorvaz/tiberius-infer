use std::path::Path;
use std::time::Instant;

use ti_kv::SeqKvState;
use ti_moe::roofline::GDDR6_ROOFLINE_BPS;
use ti_muse::config::MuseRuntimeConfig;
use ti_muse::runtime::{MuseRuntime, MuseTelemetry};
use ti_sched::{DraftCandidate, LogitRow, ModelRunner, RunnerStepMetrics, SamplingParams};

use crate::telemetry::{
    sanitize_ratio, ComponentDetailData, EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData,
};

pub struct MuseModelRunner {
    pub rt: MuseRuntime,
    steps_total: u64,
    gpu_trunk_us: u64,
    kv_attn_us: u64,
    spec_draft_us: u64,
    spec_verify_us: u64,
    pending_step_metrics: RunnerStepMetrics,
}

impl MuseModelRunner {
    pub fn new(rt: MuseRuntime) -> Self {
        Self {
            rt,
            steps_total: 0,
            gpu_trunk_us: 0,
            kv_attn_us: 0,
            spec_draft_us: 0,
            spec_verify_us: 0,
            pending_step_metrics: RunnerStepMetrics::default(),
        }
    }

    pub fn open(
        gguf_path: &Path,
        dflash2_path: Option<&Path>,
        cfg: MuseRuntimeConfig,
        vram_cap_mib: usize,
    ) -> Result<Self, String> {
        let rt = MuseRuntime::open(gguf_path, dflash2_path, cfg, vram_cap_mib)?;
        Ok(Self::new(rt))
    }

    pub fn open_cpu_fallback(
        gguf_path: &Path,
        dflash2_path: Option<&Path>,
        cfg: MuseRuntimeConfig,
    ) -> Result<Self, String> {
        let rt = MuseRuntime::open_cpu_fallback(gguf_path, dflash2_path, cfg)?;
        Ok(Self::new(rt))
    }

    #[inline]
    pub fn telemetry(&self) -> &MuseTelemetry {
        self.rt.telemetry()
    }

    #[inline]
    pub fn vram_used_bytes(&self) -> usize {
        self.rt.vram_used_bytes()
    }

    #[inline]
    pub fn max_context(&self) -> usize {
        self.rt.max_context()
    }
}

impl ModelRunner for MuseModelRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        self.rt.set_cuda_ctx_current()
    }

    fn kv_window(&self) -> usize {
        self.rt.kv_window()
    }

    fn kv_budget_blocks(&self) -> Option<usize> {
        Some(self.rt.kv_budget_blocks())
    }

    fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        core::mem::take(&mut self.pending_step_metrics)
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
        self.rt.allocate_seq_with_adapter(prompt_tokens, adapter_key)
    }

    fn set_batch_lora_scales(&mut self, row_lora_scales: &[f32]) {
        self.rt.set_batch_lora_scales(row_lora_scales);
    }

    fn set_batch_proj_scales(&mut self, row_proj_scales: &[f32]) {
        self.rt.set_batch_proj_scales(row_proj_scales);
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

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.rt.commit_prefix(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.rt.free_seq(seq);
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
        let t0 = Instant::now();
        let cands = self.rt.draft_tokens_with_history(
            anchor_tok,
            anchor_pos,
            seq,
            history,
            max_draft,
            sampling,
            rng_state,
        )?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.spec_draft_us = self.spec_draft_us.saturating_add(elapsed_us);
        Ok(cands)
    }

    fn max_single_spec_draft(&self) -> usize {
        if self.rt.has_dflash2() {
            self.rt.runtime_config().dflash2_n_max.min(15)
        } else {
            7
        }
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _all_swa_slots: &[usize],
        rollback_from: usize,
    ) -> Result<(), String> {
        self.rt
            .finish_spec_verify(seq, new_len, accepted_row, rollback_from)
    }

    fn notify_spec_outcome(&mut self, drafted: usize, accepted: usize, _entropy_nats: f32) {
        self.rt.notify_spec_outcome(drafted, accepted);
    }

    fn notify_decode_entropy(&mut self, batch_m: usize, entropy_nats: f32) {
        self.rt.notify_decode_entropy(batch_m, entropy_nats);
    }

    fn supports_compact_logits_with_z(&self) -> bool {
        self.rt.is_gpu_active()
    }

    #[allow(clippy::too_many_arguments)]
    fn step_batch_compact_with_z(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        _tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        _row_margins: &[f32],
        _row_min_counts: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = Instant::now();
        let rows = self.rt.step_batch_compact_with_z(
            tokens,
            positions,
            seq_states,
            phys_slots,
            logit_rows,
            row_sampling,
        )?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.steps_total = self.steps_total.saturating_add(1);
        if logit_rows.len() > 1 {
            self.spec_verify_us = self.spec_verify_us.saturating_add(elapsed_us);
        }
        let sm = self.rt.take_step_metrics();
        if sm.attn_router_us > 0 || sm.gpu_moe_us > 0 || sm.head_us > 0 {
            self.kv_attn_us = self.kv_attn_us.saturating_add(sm.attn_router_us);
            self.gpu_trunk_us = self
                .gpu_trunk_us
                .saturating_add(sm.gpu_moe_us.saturating_add(sm.head_us));
        } else {
            self.gpu_trunk_us = self.gpu_trunk_us.saturating_add(elapsed_us);
        }
        self.pending_step_metrics = sm;
        Ok(rows)
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        _tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = Instant::now();
        let logits = self
            .rt
            .step_batch(tokens, positions, seq_states, phys_slots, logit_rows)?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.steps_total = self.steps_total.saturating_add(1);
        if logit_rows.len() > 1 {
            self.spec_verify_us = self.spec_verify_us.saturating_add(elapsed_us);
        }
        let sm = self.rt.take_step_metrics();
        if sm.attn_router_us > 0 || sm.gpu_moe_us > 0 || sm.head_us > 0 {
            self.kv_attn_us = self.kv_attn_us.saturating_add(sm.attn_router_us);
            self.gpu_trunk_us = self
                .gpu_trunk_us
                .saturating_add(sm.gpu_moe_us.saturating_add(sm.head_us));
        } else {
            self.gpu_trunk_us = self.gpu_trunk_us.saturating_add(elapsed_us);
        }
        self.pending_step_metrics = sm;
        Ok(logits)
    }
}

impl PhaseMetricsSnapshot for MuseModelRunner {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Muse
    }

    fn component_detail_snapshot(&self) -> Option<ComponentDetailData> {
        let t = self.rt.telemetry();
        Some(ComponentDetailData {
            valid: true,
            gdp_us: t.head_us,
            attn_dsa_us: t.attn_us,
            gpu_moe_us: t.ffn_us,
            overlap_saved_us: 0,
            wdown_skipped_cols: 0,
            wdown_total_cols: 0,
            startup_ms: t.startup_ms,
            vcache_promotes: self.rt.cuda_graph_count() as u64,
        })
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        let t = self.rt.telemetry();
        let gpu_trunk_us = if t.gpu_trunk_us > 0 {
            t.gpu_trunk_us
        } else {
            self.gpu_trunk_us
        };
        let kv_attn_us = if t.attn_us > 0 {
            t.attn_us
        } else {
            self.kv_attn_us
        };
        let spec_draft_us = self.spec_draft_us.max(t.dflash2_draft_us);
        let vram_bytes_moved = self
            .steps_total
            .saturating_mul(t.active_weight_bytes as u64);
        let gpu_us = gpu_trunk_us.saturating_add(kv_attn_us);
        let gddr6_roofline_util = if gpu_us > 0 && vram_bytes_moved > 0 {
            sanitize_ratio(
                (vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6) / GDDR6_ROOFLINE_BPS,
            )
        } else {
            0.0
        };
        PhaseTelemetryData {
            engine: EngineKind::Muse,
            prefill_tokens: t.prefill_tokens,
            decode_tokens: t.decode_tokens,
            steps: self.steps_total,
            gpu_trunk_us,
            cpu_moe_us: 0,
            pcie_dma_us: 0,
            kv_attn_us,
            engram_us: 0,
            spec_draft_us,
            spec_verify_us: self.spec_verify_us,
            dfly2_us: 0,
            other_us: 0,
            vcache_hits: 0,
            vcache_misses: 0,
            vram_bytes_moved,
            ddr4_bytes_moved: 0,
            pcie_bytes_moved: 0,
            optane_dax_bytes_moved: 0,
            r4_hits: 0,
            r4_misses: 0,
            r4_cold_bypasses: 0,
            r4_evictions: 0,
            vcache_hit_ratio: 1.0,
            r4_hit_ratio: 1.0,
            gddr6_roofline_util,
            ddr4_roofline_util: 0.0,
            pcie_roofline_util: 0.0,
            optane_dax_roofline_util: 0.0,
        }
    }
}
