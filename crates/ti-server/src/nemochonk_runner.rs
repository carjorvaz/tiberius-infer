use std::path::{Path, PathBuf};
use std::time::Instant;

use ti_kv::SeqKvState;
use ti_moe::dual_reality::{
    parse_dual_reality_config_from_env, DualRealityConfig, DualRealityTelemetry,
};
use ti_moe::roofline::{
    DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, OPTANE_DAX_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};
use ti_nemochonk::config::NemoChonkRuntimeConfig;
use ti_nemochonk::runtime::{NemoChonkRuntime, NemoChonkTelemetry};
use ti_sched::{DraftCandidate, LogitRow, ModelRunner, RunnerStepMetrics, SamplingParams};

use crate::telemetry::{
    sanitize_ratio, ComponentDetailData, EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData,
};

pub struct NemoChonkModelRunner {
    pub rt: NemoChonkRuntime,
    steps_total: u64,
    gpu_trunk_us: u64,
    cpu_moe_us: u64,
    kv_attn_us: u64,
    spec_draft_us: u64,
    spec_verify_us: u64,
    last_verify_elapsed_ms: f32,
    pending_step_metrics: RunnerStepMetrics,
}

impl NemoChonkModelRunner {
    pub fn new(rt: NemoChonkRuntime) -> Self {
        Self {
            rt,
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

    pub fn open(gguf_path: &Path, cfg: NemoChonkRuntimeConfig) -> Result<Self, String> {
        let mut rt = NemoChonkRuntime::open(gguf_path, cfg)?;
        let dr_cfg = parse_dual_reality_config_from_env()?;
        if dr_cfg.is_active() {
            rt.set_dual_reality_config(dr_cfg)?;
        }
        Ok(Self::new(rt))
    }

    pub fn open_cpu_fallback(
        gguf_path: &Path,
        cfg: NemoChonkRuntimeConfig,
    ) -> Result<Self, String> {
        let mut rt = NemoChonkRuntime::open_cpu_fallback(gguf_path, cfg)?;
        let dr_cfg = parse_dual_reality_config_from_env()?;
        if dr_cfg.is_active() {
            rt.set_dual_reality_config(dr_cfg)?;
        }
        Ok(Self::new(rt))
    }

    pub fn set_dual_reality_config(&mut self, cfg: DualRealityConfig) -> Result<(), String> {
        self.rt.set_dual_reality_config(cfg)
    }

    #[inline]
    pub fn dual_reality_telemetry(&self) -> DualRealityTelemetry {
        self.rt.dual_reality_telemetry()
    }

    #[inline]
    pub fn telemetry(&self) -> &NemoChonkTelemetry {
        self.rt.telemetry()
    }

    #[inline]
    pub fn vram_used_bytes(&self) -> usize {
        self.rt.vram_used_bytes()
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
    pub fn max_context(&self) -> usize {
        self.rt.max_context()
    }

    pub fn set_record_profile_path(&mut self, path: Option<PathBuf>) {
        self.rt.set_record_profile_path(path);
    }

    fn record_step_timing(&mut self, elapsed_us: u64, logit_rows_len: usize) {
        self.steps_total = self.steps_total.saturating_add(1);
        if logit_rows_len > 1 {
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
    }
}

impl ModelRunner for NemoChonkModelRunner {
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
        self.rt.flush_profile();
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

    fn set_batch_engram_alphas(&mut self, row_engram_alphas: &[f32]) {
        self.rt.set_batch_engram_alphas(row_engram_alphas);
    }

    fn set_batch_steer_strengths(&mut self, row_steer_strengths: &[f32]) {
        self.rt.set_batch_steer_strengths(row_steer_strengths);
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

    fn commit_prefix_dsa_only(&mut self, _seq: &SeqKvState, _full_tokens: &[i32]) {}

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

    fn notify_spec_outcome(&mut self, drafted: usize, accepted: usize, entropy_nats: f32) {
        self.rt
            .notify_spec_outcome(drafted, accepted, entropy_nats, self.last_verify_elapsed_ms);
    }

    fn notify_decode_entropy(&mut self, batch_m: usize, entropy_nats: f32) {
        self.rt.notify_decode_entropy(batch_m, entropy_nats);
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
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
            row_sampling,
        )?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.record_step_timing(elapsed_us, logit_rows.len());
        Ok(rows)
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
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = Instant::now();
        let logits = self.rt.step_batch_with_histories(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.record_step_timing(elapsed_us, logit_rows.len());
        Ok(logits)
    }
}

impl PhaseMetricsSnapshot for NemoChonkModelRunner {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::NemoChonk
    }

    fn component_detail_snapshot(&self) -> Option<ComponentDetailData> {
        let t = self.rt.telemetry();
        Some(ComponentDetailData {
            valid: true,
            gdp_us: t.gdp_us,
            attn_dsa_us: t.attn_dsa_us,
            gpu_moe_us: t.gpu_moe_us,
            overlap_saved_us: t.overlap_saved_us,
            wdown_skipped_cols: t.wdown_skipped_cols,
            wdown_total_cols: t.wdown_total_cols,
            startup_ms: t.startup_ms,
            vcache_promotes: t.vcache_promotes,
        })
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        let t = self.rt.telemetry();
        let optane_hits = t.optane_hits;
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

        let gpu_trunk_us = {
            let direct = t.gpu_trunk_us.saturating_add(t.head_us);
            if direct > 0 {
                direct
            } else {
                self.gpu_trunk_us
            }
        };
        let kv_attn_us = {
            let direct = t.gdp_us.saturating_add(t.attn_dsa_us);
            if direct > 0 {
                direct
            } else {
                self.kv_attn_us
            }
        };
        let cpu_moe_us = if t.cpu_moe_us > 0 {
            t.cpu_moe_us
        } else {
            self.cpu_moe_us
        };
        let spec_draft_us = self.spec_draft_us.max(t.mtp_draft_us);

        let gpu_us = gpu_trunk_us
            .saturating_add(kv_attn_us)
            .saturating_add(t.gpu_moe_us);
        let gddr6_roofline_util = if gpu_us > 0 && vram_bytes_moved > 0 {
            sanitize_ratio(
                (vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6) / GDDR6_ROOFLINE_BPS,
            )
        } else {
            0.0
        };
        let ddr4_roofline_util = if cpu_moe_us > 0 && ddr4_bytes_moved > 0 {
            sanitize_ratio(
                (ddr4_bytes_moved as f64) / ((cpu_moe_us as f64) * 1e-6) / DDR4_ROOFLINE_BPS,
            )
        } else {
            0.0
        };
        let optane_dax_roofline_util = if t.last_optane_read_mb_s > 0 {
            sanitize_ratio(((t.last_optane_read_mb_s as f64) * 1e6) / OPTANE_DAX_ROOFLINE_BPS)
        } else if cpu_moe_us > 0 && t.optane_bytes_read > 0 {
            sanitize_ratio(
                (t.optane_bytes_read as f64)
                    / ((cpu_moe_us as f64) * 1e-6)
                    / OPTANE_DAX_ROOFLINE_BPS,
            )
        } else {
            0.0
        };

        let pcie_roofline_util = if t.vcache_promote_us > 0 && t.vcache_promote_bytes > 0 {
            sanitize_ratio(
                (t.vcache_promote_bytes as f64)
                    / ((t.vcache_promote_us as f64) * 1e-6)
                    / PCIE_ROOFLINE_BPS,
            )
        } else {
            0.0
        };

        PhaseTelemetryData {
            engine: EngineKind::NemoChonk,
            prefill_tokens: t.prefill_tokens,
            decode_tokens: t.decode_tokens,
            steps: self.steps_total,
            gpu_trunk_us,
            cpu_moe_us,
            pcie_dma_us: t.vcache_promote_us,
            kv_attn_us,
            engram_us: t.engram_us,
            spec_draft_us,
            spec_verify_us: self.spec_verify_us,
            dfly2_us: 0,
            other_us: 0,
            vcache_hits: t.vram_hits,
            vcache_misses,
            vram_bytes_moved,
            ddr4_bytes_moved,
            pcie_bytes_moved: t.vcache_promote_bytes,
            optane_dax_bytes_moved: t.optane_bytes_read,
            r4_hits: t.zone_a_hits,
            r4_misses: optane_hits,
            r4_cold_bypasses: 0,
            r4_evictions: 0,
            vcache_hit_ratio,
            r4_hit_ratio,
            gddr6_roofline_util,
            ddr4_roofline_util,
            pcie_roofline_util,
            optane_dax_roofline_util,
        }
    }
}
