use std::path::PathBuf;
use std::time::Instant;

use ti_glm53::gpu_runtime::{Glm53GpuConfig, Glm53GpuRuntime, Glm53Telemetry};
use ti_kv::SeqKvState;
use ti_moe::roofline::{DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, OPTANE_DAX_ROOFLINE_BPS};
use ti_sched::{DraftCandidate, ModelRunner, RunnerStepMetrics, SamplingParams};

use crate::telemetry::{sanitize_ratio, EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData};

pub struct Glm53ModelRunner {
    pub rt: Glm53GpuRuntime,
    record_profile_path: Option<PathBuf>,
    steps_total: u64,
    gpu_trunk_us: u64,
    cpu_moe_us: u64,
    kv_attn_us: u64,
    spec_draft_us: u64,
    spec_verify_us: u64,
    last_verify_elapsed_ms: f32,
    pending_step_metrics: RunnerStepMetrics,
}

impl Glm53ModelRunner {
    pub fn new(rt: Glm53GpuRuntime) -> Self {
        Self {
            rt,
            record_profile_path: None,
            steps_total: 0,
            gpu_trunk_us: 0,
            cpu_moe_us: 0,
            kv_attn_us: 0,
            spec_draft_us: 0,
            spec_verify_us: 0,
            last_verify_elapsed_ms: 0.0,
            pending_step_metrics: RunnerStepMetrics::default(),
        }
    }

    pub fn open(cfg: Glm53GpuConfig) -> Result<Self, String> {
        let rt = Glm53GpuRuntime::open(cfg)?;
        Ok(Self::new(rt))
    }

    pub fn open_cpu_fallback(cfg: Glm53GpuConfig) -> Result<Self, String> {
        let rt = Glm53GpuRuntime::open_cpu_fallback(cfg)?;
        Ok(Self::new(rt))
    }

    #[inline]
    pub fn telemetry(&self) -> &Glm53Telemetry {
        self.rt.telemetry()
    }

    #[inline]
    pub fn vram_used_bytes(&self) -> usize {
        self.rt.telemetry().vram_used_bytes
    }

    #[inline]
    pub fn vram_expert_count(&self) -> usize {
        self.rt.vram_expert_count()
    }

    #[inline]
    pub fn zone_a_expert_count(&self) -> usize {
        self.rt.zone_a_expert_count()
    }

    #[inline]
    pub fn pmem0_coverage_counts(&self) -> (usize, usize) {
        self.rt.pmem0_coverage_counts()
    }

    #[inline]
    pub fn max_context(&self) -> usize {
        self.rt.gpu_config().runtime.max_context
    }

    pub fn set_record_profile_path(&mut self, path: Option<PathBuf>) {
        self.record_profile_path = path;
    }
}

impl ModelRunner for Glm53ModelRunner {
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

    fn flush_profile(&self) {
        if let Some(ref path) = self.record_profile_path {
            let _ = self.rt.save_profile_to(path);
        } else {
            self.rt.flush_profile();
        }
    }

    fn vocab_size(&self) -> usize {
        self.rt.vocab_size()
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.rt.allocate_seq(prompt_tokens)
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

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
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
        self.rt
            .notify_spec_outcome(drafted, accepted, self.last_verify_elapsed_ms);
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
            self.last_verify_elapsed_ms = elapsed_us as f32 / 1000.0;
        }
        let sm = self.rt.take_step_metrics();
        let measured = sm
            .gpu_moe_us
            .saturating_add(sm.head_us)
            .saturating_add(sm.cpu_moe_us)
            .saturating_add(sm.attn_router_us);
        if measured > 0 {
            self.gpu_trunk_us = self
                .gpu_trunk_us
                .saturating_add(sm.gpu_moe_us.saturating_add(sm.head_us));
            self.cpu_moe_us = self.cpu_moe_us.saturating_add(sm.cpu_moe_us);
            self.kv_attn_us = self.kv_attn_us.saturating_add(sm.attn_router_us);
        } else if self.rt.telemetry().gpu_active {
            self.gpu_trunk_us = self.gpu_trunk_us.saturating_add(elapsed_us);
        } else {
            self.cpu_moe_us = self.cpu_moe_us.saturating_add(elapsed_us);
        }
        self.pending_step_metrics = sm;
        Ok(logits)
    }
}

impl PhaseMetricsSnapshot for Glm53ModelRunner {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Glm53
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        let t = self.rt.telemetry();
        let optane_hits = t.optane_pool_hits.saturating_add(t.optane_pmem0_hits);
        let vcache_misses = t.zone_a_hits.saturating_add(optane_hits);
        let vcache_total = t.vram_hits.saturating_add(vcache_misses);
        let vcache_hit_ratio = if vcache_total > 0 {
            sanitize_ratio(t.vram_hits as f64 / vcache_total as f64)
        } else {
            0.0
        };
        let r4_total = t.zone_a_hits.saturating_add(optane_hits);
        let r4_hit_ratio = if r4_total > 0 {
            sanitize_ratio(t.zone_a_hits as f64 / r4_total as f64)
        } else {
            0.0
        };

        let mean_optane_expert_bytes = if optane_hits > 0 && t.optane_bytes_read > 0 {
            t.optane_bytes_read / optane_hits
        } else {
            0
        };
        let ddr4_bytes_moved = if t.zone_a_bytes_read > 0 {
            t.zone_a_bytes_read
        } else {
            t.zone_a_hits.saturating_mul(mean_optane_expert_bytes)
        };
        let vram_bytes_moved = self
            .steps_total
            .saturating_mul(t.vram_used_bytes as u64);

        let gpu_us = self.gpu_trunk_us.saturating_add(self.kv_attn_us);
        let gddr6_roofline_util = if gpu_us > 0 && vram_bytes_moved > 0 {
            sanitize_ratio(
                (vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6) / GDDR6_ROOFLINE_BPS,
            )
        } else {
            0.0
        };
        let ddr4_roofline_util = if self.cpu_moe_us > 0 && ddr4_bytes_moved > 0 {
            sanitize_ratio(
                (ddr4_bytes_moved as f64) / ((self.cpu_moe_us as f64) * 1e-6) / DDR4_ROOFLINE_BPS,
            )
        } else {
            0.0
        };
        let optane_dax_roofline_util = if t.last_optane_read_mb_s > 0 {
            sanitize_ratio(((t.last_optane_read_mb_s as f64) * 1e6) / OPTANE_DAX_ROOFLINE_BPS)
        } else if self.cpu_moe_us > 0 && t.optane_bytes_read > 0 {
            sanitize_ratio(
                (t.optane_bytes_read as f64)
                    / ((self.cpu_moe_us as f64) * 1e-6)
                    / OPTANE_DAX_ROOFLINE_BPS,
            )
        } else {
            0.0
        };

        PhaseTelemetryData {
            engine: EngineKind::Glm53,
            prefill_tokens: t.prefill_tokens,
            decode_tokens: t.decode_tokens,
            steps: self.steps_total,
            gpu_trunk_us: self.gpu_trunk_us,
            cpu_moe_us: self.cpu_moe_us,
            pcie_dma_us: 0,
            kv_attn_us: self.kv_attn_us,
            engram_us: 0,
            spec_draft_us: self.spec_draft_us,
            spec_verify_us: self.spec_verify_us,
            dfly2_us: 0,
            other_us: 0,
            vcache_hits: t.vram_hits,
            vcache_misses,
            vram_bytes_moved,
            ddr4_bytes_moved,
            pcie_bytes_moved: 0,
            optane_dax_bytes_moved: t.optane_bytes_read,
            r4_hits: t.zone_a_hits,
            r4_misses: optane_hits,
            r4_cold_bypasses: 0,
            r4_evictions: 0,
            vcache_hit_ratio,
            r4_hit_ratio,
            gddr6_roofline_util,
            ddr4_roofline_util,
            pcie_roofline_util: 0.0,
            optane_dax_roofline_util,
        }
    }
}
