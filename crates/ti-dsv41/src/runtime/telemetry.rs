use ti_cuda::{CudaContext, CudaEvent};
use ti_format::gguf::GgmlType;

use crate::engram::engram_row_bytes;
use crate::profile::save_expert_profile;

use super::Dsv41Runtime;

pub use ti_moe::roofline::{
    DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, OPTANE_DAX_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dsv41PhaseTelemetry {
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub steps: u64,
    pub gpu_trunk_us: u64,
    pub prefill_gpu_trunk_us: u64,
    pub decode_gpu_trunk_us: u64,
    pub cpu_moe_us: u64,
    pub pcie_dma_us: u64,
    pub kv_attn_us: u64,
    pub engram_us: u64,
    pub spec_draft_us: u64,
    pub spec_verify_us: u64,
    pub other_us: u64,
    pub vcache_hits: u64,
    pub vcache_misses: u64,
    pub vram_bytes_moved: u64,
    pub ddr4_bytes_moved: u64,
    pub pcie_bytes_moved: u64,
    pub optane_dax_bytes_moved: u64,
    pub r4_hits: u64,
    pub r4_misses: u64,
    pub r4_cold_bypasses: u64,
    pub r4_evictions: u64,
    pub pf20_d2d_promotes: u64,
    pub ddio_mailbox_layers: u64,
}

impl Dsv41PhaseTelemetry {
    pub fn total_us(&self) -> u64 {
        self.gpu_trunk_us
            .saturating_add(self.cpu_moe_us)
            .saturating_add(self.pcie_dma_us)
            .saturating_add(self.kv_attn_us)
            .saturating_add(self.engram_us)
            .saturating_add(self.spec_draft_us)
            .saturating_add(self.spec_verify_us)
            .saturating_add(self.other_us)
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.prefill_tokens = self.prefill_tokens.saturating_add(other.prefill_tokens);
        self.decode_tokens = self.decode_tokens.saturating_add(other.decode_tokens);
        self.steps = self.steps.saturating_add(other.steps);
        self.gpu_trunk_us = self.gpu_trunk_us.saturating_add(other.gpu_trunk_us);
        self.prefill_gpu_trunk_us = self
            .prefill_gpu_trunk_us
            .saturating_add(other.prefill_gpu_trunk_us);
        self.decode_gpu_trunk_us = self
            .decode_gpu_trunk_us
            .saturating_add(other.decode_gpu_trunk_us);
        self.cpu_moe_us = self.cpu_moe_us.saturating_add(other.cpu_moe_us);
        self.pcie_dma_us = self.pcie_dma_us.saturating_add(other.pcie_dma_us);
        self.kv_attn_us = self.kv_attn_us.saturating_add(other.kv_attn_us);
        self.engram_us = self.engram_us.saturating_add(other.engram_us);
        self.spec_draft_us = self.spec_draft_us.saturating_add(other.spec_draft_us);
        self.spec_verify_us = self.spec_verify_us.saturating_add(other.spec_verify_us);
        self.other_us = self.other_us.saturating_add(other.other_us);
        self.vcache_hits = self.vcache_hits.saturating_add(other.vcache_hits);
        self.vcache_misses = self.vcache_misses.saturating_add(other.vcache_misses);
        self.vram_bytes_moved = self.vram_bytes_moved.saturating_add(other.vram_bytes_moved);
        self.ddr4_bytes_moved = self.ddr4_bytes_moved.saturating_add(other.ddr4_bytes_moved);
        self.pcie_bytes_moved = self.pcie_bytes_moved.saturating_add(other.pcie_bytes_moved);
        self.optane_dax_bytes_moved = self
            .optane_dax_bytes_moved
            .saturating_add(other.optane_dax_bytes_moved);
        self.r4_hits = self.r4_hits.saturating_add(other.r4_hits);
        self.r4_misses = self.r4_misses.saturating_add(other.r4_misses);
        self.r4_cold_bypasses = self
            .r4_cold_bypasses
            .saturating_add(other.r4_cold_bypasses);
        self.r4_evictions = self.r4_evictions.saturating_add(other.r4_evictions);
        self.pf20_d2d_promotes = self
            .pf20_d2d_promotes
            .saturating_add(other.pf20_d2d_promotes);
        self.ddio_mailbox_layers = self
            .ddio_mailbox_layers
            .saturating_add(other.ddio_mailbox_layers);
    }

    pub fn vcache_hit_ratio(&self) -> f64 {
        let total = self.vcache_hits.saturating_add(self.vcache_misses);
        if total == 0 {
            0.0
        } else {
            (self.vcache_hits as f64) / (total as f64)
        }
    }

    pub fn r4_hit_ratio(&self) -> f64 {
        let total = self.r4_hits.saturating_add(self.r4_misses);
        if total == 0 {
            0.0
        } else {
            (self.r4_hits as f64) / (total as f64)
        }
    }

    pub fn gddr6_roofline_util(&self) -> f64 {
        let gpu_us = self.gpu_trunk_us.saturating_add(self.kv_attn_us);
        if gpu_us == 0 || self.vram_bytes_moved == 0 {
            0.0
        } else {
            let bps = (self.vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6);
            bps / GDDR6_ROOFLINE_BPS
        }
    }

    pub fn ddr4_roofline_util(&self) -> f64 {
        if self.cpu_moe_us == 0 || self.ddr4_bytes_moved == 0 {
            0.0
        } else {
            let bps = (self.ddr4_bytes_moved as f64) / ((self.cpu_moe_us as f64) * 1e-6);
            bps / DDR4_ROOFLINE_BPS
        }
    }

    pub fn pcie_roofline_util(&self) -> f64 {
        if self.pcie_dma_us == 0 || self.pcie_bytes_moved == 0 {
            0.0
        } else {
            let bps = (self.pcie_bytes_moved as f64) / ((self.pcie_dma_us as f64) * 1e-6);
            bps / PCIE_ROOFLINE_BPS
        }
    }

    pub fn optane_dax_roofline_util(&self) -> f64 {
        let dax_us = self.cpu_moe_us.saturating_add(self.engram_us);
        if dax_us == 0 || self.optane_dax_bytes_moved == 0 {
            0.0
        } else {
            let bps = (self.optane_dax_bytes_moved as f64) / ((dax_us as f64) * 1e-6);
            bps / OPTANE_DAX_ROOFLINE_BPS
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct RuntimeStats {
    pub tokens: usize,
    pub steps: usize,
    pub trunk_us: u64,
    pub attn_us: u64,
    pub moe_us: u64,
    pub engram_us: u64,
    pub cpu_moe_us: u64,
    pub router_sync_us: u64,
}

pub(super) struct GpuBreakdown {
    pub(super) ev_start: CudaEvent,
    pub(super) ev_init_end: CudaEvent,
    pub(super) ev_layers: Vec<[CudaEvent; 11]>,
    pub(super) ev_head_start: CudaEvent,
    pub(super) ev_head_end: CudaEvent,
    init_ms: f64,
    engram_ms: f64,
    pre_attn_ms: f64,
    comp_idx_ms: f64,
    attn_ms: f64,
    post_attn_ms: f64,
    shexp_ms: f64,
    moe_bubble_ms: f64,
    moe_gpu_ms: f64,
    moe_cpu_tail_ms: f64,
    ffn_post_ms: f64,
    head_ms: f64,
    wall_gpu_ms: f64,
    steps: usize,
}

impl GpuBreakdown {
    pub(super) fn new(ctx: &CudaContext, n_layers: usize) -> Result<Self, String> {
        let mut ev_layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            ev_layers.push([
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
            ]);
        }
        Ok(Self {
            ev_start: ctx.new_event()?,
            ev_init_end: ctx.new_event()?,
            ev_layers,
            ev_head_start: ctx.new_event()?,
            ev_head_end: ctx.new_event()?,
            init_ms: 0.0,
            engram_ms: 0.0,
            pre_attn_ms: 0.0,
            comp_idx_ms: 0.0,
            attn_ms: 0.0,
            post_attn_ms: 0.0,
            shexp_ms: 0.0,
            moe_bubble_ms: 0.0,
            moe_gpu_ms: 0.0,
            moe_cpu_tail_ms: 0.0,
            ffn_post_ms: 0.0,
            head_ms: 0.0,
            wall_gpu_ms: 0.0,
            steps: 0,
        })
    }

    pub(super) fn reset(&mut self) {
        self.init_ms = 0.0;
        self.engram_ms = 0.0;
        self.pre_attn_ms = 0.0;
        self.comp_idx_ms = 0.0;
        self.attn_ms = 0.0;
        self.post_attn_ms = 0.0;
        self.shexp_ms = 0.0;
        self.moe_bubble_ms = 0.0;
        self.moe_gpu_ms = 0.0;
        self.moe_cpu_tail_ms = 0.0;
        self.ffn_post_ms = 0.0;
        self.head_ms = 0.0;
        self.wall_gpu_ms = 0.0;
        self.steps = 0;
    }

    pub(super) fn accumulate(&mut self, n_layers: usize, has_head: bool) -> Result<(), String> {
        self.init_ms += self.ev_init_end.elapsed_ms_since(&self.ev_start)? as f64;
        for il in 0..n_layers {
            let ev = &self.ev_layers[il];
            self.engram_ms += ev[1].elapsed_ms_since(&ev[0])? as f64;
            self.pre_attn_ms += ev[2].elapsed_ms_since(&ev[1])? as f64;
            self.comp_idx_ms += ev[3].elapsed_ms_since(&ev[2])? as f64;
            self.attn_ms += ev[4].elapsed_ms_since(&ev[3])? as f64;
            self.post_attn_ms += ev[5].elapsed_ms_since(&ev[4])? as f64;
            self.shexp_ms += ev[6].elapsed_ms_since(&ev[5])? as f64;
            self.moe_bubble_ms += ev[7].elapsed_ms_since(&ev[6])? as f64;
            self.moe_gpu_ms += ev[8].elapsed_ms_since(&ev[7])? as f64;
            self.moe_cpu_tail_ms += ev[9].elapsed_ms_since(&ev[8])? as f64;
            self.ffn_post_ms += ev[10].elapsed_ms_since(&ev[9])? as f64;
        }
        let wall_end = if has_head {
            self.head_ms += self.ev_head_end.elapsed_ms_since(&self.ev_head_start)? as f64;
            &self.ev_head_end
        } else {
            &self.ev_layers[n_layers - 1][10]
        };
        self.wall_gpu_ms += wall_end.elapsed_ms_since(&self.ev_start)? as f64;
        self.steps += 1;
        Ok(())
    }

    pub(super) fn summary(&self) -> Option<String> {
        if self.steps == 0 {
            return None;
        }
        let d = self.steps as f64;
        let trunk_sub = (self.init_ms
            + self.engram_ms
            + self.pre_attn_ms
            + self.comp_idx_ms
            + self.attn_ms
            + self.post_attn_ms
            + self.shexp_ms
            + self.ffn_post_ms
            + self.head_ms)
            / d;
        let stages_sum = (self.init_ms
            + self.engram_ms
            + self.pre_attn_ms
            + self.comp_idx_ms
            + self.attn_ms
            + self.post_attn_ms
            + self.shexp_ms
            + self.moe_bubble_ms
            + self.moe_gpu_ms
            + self.moe_cpu_tail_ms
            + self.ffn_post_ms
            + self.head_ms)
            / d;
        Some(format!(
            "wall_gpu={:.2} (sum_stages={:.2}) | init={:.2} eng={:.2} pre={:.2} idx={:.2} attn={:.2} post={:.2} sh={:.2} moe_bub={:.2} moe_gpu={:.2} moe_cpu_tail={:.2} ffn_post={:.2} head={:.2} | non_moe_sum={:.2}",
            self.wall_gpu_ms / d,
            stages_sum,
            self.init_ms / d,
            self.engram_ms / d,
            self.pre_attn_ms / d,
            self.comp_idx_ms / d,
            self.attn_ms / d,
            self.post_attn_ms / d,
            self.shexp_ms / d,
            self.moe_bubble_ms / d,
            self.moe_gpu_ms / d,
            self.moe_cpu_tail_ms / d,
            self.ffn_post_ms / d,
            self.head_ms / d,
            trunk_sub,
        ))
    }
}

impl Dsv41Runtime {
    pub fn phase_telemetry(&self) -> Dsv41PhaseTelemetry {
        self.phase_telemetry
    }

    pub fn reset_phase_telemetry(&mut self) {
        self.phase_telemetry = Dsv41PhaseTelemetry::default();
        self.cpu_moe_r4_us = 0;
        self.cpu_moe_dax_us = 0;
    }

    #[inline]
    pub fn cpu_moe_tier_us(&self) -> (u64, u64) {
        (self.cpu_moe_r4_us, self.cpu_moe_dax_us)
    }

    pub fn optane_dax_tier_roofline_util(&self) -> f64 {
        let dax_us = self
            .cpu_moe_dax_us
            .saturating_add(self.phase_telemetry.engram_us);
        if dax_us == 0 || self.phase_telemetry.optane_dax_bytes_moved == 0 {
            0.0
        } else {
            let bps =
                (self.phase_telemetry.optane_dax_bytes_moved as f64) / ((dax_us as f64) * 1e-6);
            bps / OPTANE_DAX_ROOFLINE_BPS
        }
    }

    pub fn ddr4_r4_tier_roofline_util(&self) -> f64 {
        if self.cpu_moe_r4_us == 0 || self.phase_telemetry.ddr4_bytes_moved == 0 {
            0.0
        } else {
            let bps =
                (self.phase_telemetry.ddr4_bytes_moved as f64) / ((self.cpu_moe_r4_us as f64) * 1e-6);
            bps / DDR4_ROOFLINE_BPS
        }
    }

    pub fn record_spec_draft_us(&mut self, elapsed_us: u64) {
        self.phase_telemetry.spec_draft_us = self
            .phase_telemetry
            .spec_draft_us
            .saturating_add(elapsed_us);
    }

    pub(super) fn record_cpu_moe_tier_telemetry(
        &mut self,
        il: usize,
        n_cpu_exec: usize,
        cpu_us: u64,
        before: crate::cpu_iq::repack_r4::R4CacheSnapshot,
    ) {
        let after = self.moe.r4_stats_snapshot();
        let raw_exp_bytes = (self.moe.layers[il].gate_mat_bytes
            + self.moe.layers[il].up_mat_bytes
            + self.moe.layers[il].down_mat_bytes) as u64;
        let r4_exp_bytes = self
            .moe
            .r4_expert_bytes(il)
            .map(|b| b as u64)
            .unwrap_or(raw_exp_bytes);
        let (r4_h, r4_m, r4_cb, r4_ev, raw_repack) =
            if self.moe.use_r4() && self.moe.layers[il].supports_r4() {
                let h = after.hits.saturating_sub(before.hits) as u64;
                let raw_after = after.cold_raw.saturating_add(after.budget_raw);
                let raw_before = before.cold_raw.saturating_add(before.budget_raw);
                let m = raw_after.saturating_sub(raw_before) as u64;
                let cb = after.cold_bypasses.saturating_sub(before.cold_bypasses) as u64;
                let ev = after.evictions.saturating_sub(before.evictions) as u64;
                let rp = after.raw_repack_reads.saturating_sub(before.raw_repack_reads) as u64;
                (h, m, cb, ev, rp)
            } else {
                (0u64, n_cpu_exec as u64, 0u64, 0u64, 0u64)
            };
        self.phase_telemetry.r4_hits = self.phase_telemetry.r4_hits.saturating_add(r4_h);
        self.phase_telemetry.r4_misses = self.phase_telemetry.r4_misses.saturating_add(r4_m);
        self.phase_telemetry.r4_cold_bypasses = self
            .phase_telemetry
            .r4_cold_bypasses
            .saturating_add(r4_cb);
        self.phase_telemetry.r4_evictions =
            self.phase_telemetry.r4_evictions.saturating_add(r4_ev);
        if self.moe.backing_is_dax() {
            let r4_b = r4_h.saturating_mul(r4_exp_bytes);
            let dax_b = r4_m.saturating_add(raw_repack).saturating_mul(raw_exp_bytes);
            self.phase_telemetry.ddr4_bytes_moved = self
                .phase_telemetry
                .ddr4_bytes_moved
                .saturating_add(r4_b);
            self.phase_telemetry.optane_dax_bytes_moved = self
                .phase_telemetry
                .optane_dax_bytes_moved
                .saturating_add(dax_b);
            if dax_b == 0 {
                self.cpu_moe_r4_us = self.cpu_moe_r4_us.saturating_add(cpu_us);
            } else if r4_b == 0 {
                self.cpu_moe_dax_us = self.cpu_moe_dax_us.saturating_add(cpu_us);
            } else {
                let t_r4 = (r4_b as f64) / DDR4_ROOFLINE_BPS;
                let t_dax = (dax_b as f64) / OPTANE_DAX_ROOFLINE_BPS;
                let r4_part = ((cpu_us as f64) * (t_r4 / (t_r4 + t_dax))).round() as u64;
                let r4_clamped = r4_part.min(cpu_us);
                self.cpu_moe_r4_us = self.cpu_moe_r4_us.saturating_add(r4_clamped);
                self.cpu_moe_dax_us = self
                    .cpu_moe_dax_us
                    .saturating_add(cpu_us.saturating_sub(r4_clamped));
            }
        } else {
            self.phase_telemetry.ddr4_bytes_moved = self
                .phase_telemetry
                .ddr4_bytes_moved
                .saturating_add((n_cpu_exec as u64).saturating_mul(raw_exp_bytes));
            self.cpu_moe_r4_us = self.cpu_moe_r4_us.saturating_add(cpu_us);
        }
    }

    pub(super) fn record_engram_dax_bytes(&mut self, n_rows: usize, head_dim: usize) {
        if self.model.tensor_is_dax("per_layer_token_embd.weight") {
            let ty = self.engram_ty.unwrap_or(GgmlType::IQ4_NL);
            let row_bytes = engram_row_bytes(ty, head_dim).unwrap_or((head_dim / 32) * 18);
            self.phase_telemetry.optane_dax_bytes_moved = self
                .phase_telemetry
                .optane_dax_bytes_moved
                .saturating_add((n_rows.saturating_mul(row_bytes)) as u64);
        }
    }

    pub(super) fn record_step_other_us(&mut self, prev: &Dsv41PhaseTelemetry, step_total_us: u64) {
        let trunk_delta = self
            .phase_telemetry
            .gpu_trunk_us
            .saturating_sub(prev.gpu_trunk_us);
        let pref_toks = self
            .phase_telemetry
            .prefill_tokens
            .saturating_sub(prev.prefill_tokens);
        let dec_toks = self
            .phase_telemetry
            .decode_tokens
            .saturating_sub(prev.decode_tokens);
        let tot_toks = pref_toks.saturating_add(dec_toks);
        let pref_trunk = if tot_toks == 0 || pref_toks == 0 {
            0
        } else if dec_toks == 0 {
            trunk_delta
        } else {
            ((trunk_delta as u128).saturating_mul(pref_toks as u128) / (tot_toks as u128)) as u64
        };
        self.phase_telemetry.prefill_gpu_trunk_us = self
            .phase_telemetry
            .prefill_gpu_trunk_us
            .saturating_add(pref_trunk);
        self.phase_telemetry.decode_gpu_trunk_us = self
            .phase_telemetry
            .decode_gpu_trunk_us
            .saturating_add(trunk_delta.saturating_sub(pref_trunk));
        let accounted = trunk_delta
            .saturating_add(
                self.phase_telemetry
                    .kv_attn_us
                    .saturating_sub(prev.kv_attn_us),
            )
            .saturating_add(
                self.phase_telemetry
                    .cpu_moe_us
                    .saturating_sub(prev.cpu_moe_us),
            )
            .saturating_add(
                self.phase_telemetry
                    .pcie_dma_us
                    .saturating_sub(prev.pcie_dma_us),
            )
            .saturating_add(
                self.phase_telemetry
                    .engram_us
                    .saturating_sub(prev.engram_us),
            );
        self.phase_telemetry.other_us = self
            .phase_telemetry
            .other_us
            .saturating_add(step_total_us.saturating_sub(accounted));
    }

    pub fn flush_expert_profile(&self) -> Result<(), String> {
        if let (Some(ref path), Some(ref counts)) = (&self.record_profile_path, &self.profile_counts) {
            save_expert_profile(path, self.cfg.block_count, self.cfg.n_expert, counts)?;
            eprintln!("[ti-dsv41] saved expert profile to {}", path.display());
        }
        Ok(())
    }

    pub fn reset_stats(&mut self) {
        self.stats = RuntimeStats::default();
        self.phase_telemetry = Dsv41PhaseTelemetry::default();
        self.cpu_moe_r4_us = 0;
        self.cpu_moe_dax_us = 0;
        self.vcache.reset_counters();
        if let Some(ref mut gb) = self.gpu_breakdown {
            gb.reset();
        }
    }

    pub fn gpu_breakdown_summary(&self) -> Option<String> {
        self.gpu_breakdown.as_ref().and_then(|gb| gb.summary())
    }
}
