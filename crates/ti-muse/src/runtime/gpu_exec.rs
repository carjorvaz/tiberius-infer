use std::collections::BTreeMap;
use std::time::Instant;

use ti_cuda::cublas::CublasHandle;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaBuffer, CudaContext, CudaEvent, CudaPinnedBuffer, CudaStream, OrthoProjPtx};
use ti_format::gguf::GgmlType;

use crate::config::{
    muse_swa_ring_slots, DFlash2Config, MuseConfig, MuseKvQuant, MUSE_DFLASH2_RING_SLACK,
    MUSE_LORA_MAX_RANK, MUSE_PREFILL_CHUNK_MAX, MUSE_SWA_RING_SLACK,
};
use crate::ptx::{
    MuseDflash2StepParams, MuseHist1024Wire, MusePtx, MUSE_BLOCK_Q8_1_BYTES,
    MUSE_DFLASH2_BLOCK_MAX, MUSE_DFLASH2_TOPK_MAX, MUSE_HIST1024_PARTS, MUSE_L2_W_TILE_MAX_ELEMS,
    MUSE_LOGITS_TOPK_MAX,
};
use crate::runtime::cuda_graphs::{MuseDecodeGraphs, MuseGraphKey};
use crate::runtime::gpu_weights::{
    alloc_tracked, DFlash2GpuWeights, MuseGemmCtx, MuseGpuWeights, TokenEmbdStorage,
};

pub const PREFILL_CHUNK_MAX: usize = MUSE_PREFILL_CHUNK_MAX;
pub const DECODE_BATCH_MAX: usize = 8;
pub const MAX_LOGIT_ROWS: usize = 16;
pub const SWA_RING_SLACK: usize = MUSE_SWA_RING_SLACK;
pub const DF_RING_SLACK: usize = MUSE_DFLASH2_RING_SLACK;
pub const MAX_GQA_SPLITS: usize = 16;
pub const ARGMAX_PART_BLOCKS: usize = 64;
pub const LOGITS_TOPK_BLOCKS: usize = 32;
pub const DFLASH2_TOPK_PARTS: usize = 64;
pub const DFLASH2_INJECT_CHUNK: usize = 64;

const HEAD_OUT_TOK_OFF: usize = 0;
const HEAD_OUT_VAL_OFF: usize = MAX_LOGIT_ROWS * 4;
const HEAD_OUT_PROB_OFF: usize = MAX_LOGIT_ROWS * 8;
const HEAD_OUT_ARGMAX_BYTES: usize = MAX_LOGIT_ROWS * 12;
const HEAD_OUT_TOPK_VAL_OFF: usize = 256;
const HEAD_OUT_TOPK_IDX_OFF: usize = HEAD_OUT_TOPK_VAL_OFF + MAX_LOGIT_ROWS * MUSE_LOGITS_TOPK_MAX * 4;
const HEAD_OUT_TOTAL_BYTES: usize = HEAD_OUT_TOPK_IDX_OFF + MAX_LOGIT_ROWS * MUSE_LOGITS_TOPK_MAX * 4;

const STEP_IN_POS_OFF: usize = 0;
const STEP_IN_TOK_OFF: usize = MAX_LOGIT_ROWS * 4;
const STEP_IN_INV_T_OFF: usize = MAX_LOGIT_ROWS * 8;
const STEP_IN_TOP_P_OFF: usize = MAX_LOGIT_ROWS * 12;
const STEP_IN_TOP_K_OFF: usize = MAX_LOGIT_ROWS * 16;
const STEP_IN_TOTAL_BYTES: usize = MAX_LOGIT_ROWS * 20;

const CHECKPOINT_L_OUT_LAYERS: [usize; 9] = [0, 1, 2, 3, 14, 26, 38, 50, 51];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseBatchMode {
    SingleSeqPrefill { slot: usize },
    SingleSeqDecode { slot: usize },
    SpecVerify { slot: usize },
    MultiSlotDecode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseHeadMode {
    FullLogits,
    ArgmaxOnly,
    CompactTopK64,
    Hist1024,
}

#[derive(Clone, Debug)]
pub struct MuseCompactLogitRow {
    pub pairs: Vec<(usize, f32)>,
    pub sum_exp_all: f64,
}

pub fn parse_profile_events_env_with<F>(get_env: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    match get_env("TI_PROFILE_EVENTS") {
        Some(raw) => {
            let v = raw.trim().to_ascii_lowercase();
            v == "1" || v == "true" || v == "yes" || v == "on"
        }
        None => false,
    }
}

pub fn profile_events_enabled_from_env() -> bool {
    parse_profile_events_env_with(|k| std::env::var(k).ok())
}

#[inline]
pub fn elapsed_ms_to_us(ms: f32) -> u64 {
    if !ms.is_finite() || ms <= 0.0 {
        0
    } else {
        (f64::from(ms) * 1000.0).round() as u64
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MuseStepTimings {
    pub attn_us: u64,
    pub ffn_us: u64,
    pub lora_us: u64,
    pub head_us: u64,
    pub dflash2_draft_us: u64,
    pub dflash2_verify_us: u64,
    pub total_us: u64,
    pub events_measured: bool,
}

impl MuseStepTimings {
    pub fn saturating_add_assign(&mut self, other: &Self) {
        self.attn_us = self.attn_us.saturating_add(other.attn_us);
        self.ffn_us = self.ffn_us.saturating_add(other.ffn_us);
        self.lora_us = self.lora_us.saturating_add(other.lora_us);
        self.head_us = self.head_us.saturating_add(other.head_us);
        self.dflash2_draft_us = self.dflash2_draft_us.saturating_add(other.dflash2_draft_us);
        self.dflash2_verify_us = self.dflash2_verify_us.saturating_add(other.dflash2_verify_us);
        self.total_us = self.total_us.saturating_add(other.total_us);
        self.events_measured = self.events_measured || other.events_measured;
    }
}

pub struct MuseProfileEvents {
    pub attn_start: Vec<CudaEvent>,
    pub attn_end: Vec<CudaEvent>,
    pub ffn_start: Vec<CudaEvent>,
    pub ffn_end: Vec<CudaEvent>,
    pub lora_qkvg_start: Vec<CudaEvent>,
    pub lora_qkvg_end: Vec<CudaEvent>,
    pub lora_wo_start: Vec<CudaEvent>,
    pub lora_wo_end: Vec<CudaEvent>,
    pub lora_gu_start: Vec<CudaEvent>,
    pub lora_gu_end: Vec<CudaEvent>,
    pub lora_down_start: Vec<CudaEvent>,
    pub lora_down_end: Vec<CudaEvent>,
    pub head_start: CudaEvent,
    pub head_end: CudaEvent,
    pub df_draft_start: CudaEvent,
    pub df_draft_end: CudaEvent,
}

impl MuseProfileEvents {
    pub fn new(ctx: &CudaContext, n_layers: usize) -> Result<Self, String> {
        let mut attn_start = Vec::with_capacity(n_layers);
        let mut attn_end = Vec::with_capacity(n_layers);
        let mut ffn_start = Vec::with_capacity(n_layers);
        let mut ffn_end = Vec::with_capacity(n_layers);
        let mut lora_qkvg_start = Vec::with_capacity(n_layers);
        let mut lora_qkvg_end = Vec::with_capacity(n_layers);
        let mut lora_wo_start = Vec::with_capacity(n_layers);
        let mut lora_wo_end = Vec::with_capacity(n_layers);
        let mut lora_gu_start = Vec::with_capacity(n_layers);
        let mut lora_gu_end = Vec::with_capacity(n_layers);
        let mut lora_down_start = Vec::with_capacity(n_layers);
        let mut lora_down_end = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            attn_start.push(ctx.new_event()?);
            attn_end.push(ctx.new_event()?);
            ffn_start.push(ctx.new_event()?);
            ffn_end.push(ctx.new_event()?);
            lora_qkvg_start.push(ctx.new_event()?);
            lora_qkvg_end.push(ctx.new_event()?);
            lora_wo_start.push(ctx.new_event()?);
            lora_wo_end.push(ctx.new_event()?);
            lora_gu_start.push(ctx.new_event()?);
            lora_gu_end.push(ctx.new_event()?);
            lora_down_start.push(ctx.new_event()?);
            lora_down_end.push(ctx.new_event()?);
        }
        Ok(Self {
            attn_start,
            attn_end,
            ffn_start,
            ffn_end,
            lora_qkvg_start,
            lora_qkvg_end,
            lora_wo_start,
            lora_wo_end,
            lora_gu_start,
            lora_gu_end,
            lora_down_start,
            lora_down_end,
            head_start: ctx.new_event()?,
            head_end: ctx.new_event()?,
            df_draft_start: ctx.new_event()?,
            df_draft_end: ctx.new_event()?,
        })
    }

    pub fn collect_step_timings(
        &self,
        weights: &MuseGpuWeights,
        lora_active: bool,
        ran_layers: bool,
        ran_head: bool,
        is_spec_verify: bool,
    ) -> Result<MuseStepTimings, String> {
        let mut attn_ms = 0.0f64;
        let mut ffn_ms = 0.0f64;
        let mut lora_ms = 0.0f64;
        if ran_layers {
            let n_layers = weights.layers.len().min(self.attn_start.len());
            for (il, layer) in weights.layers.iter().take(n_layers).enumerate() {
                let mut l_attn_lora = 0.0f64;
                let mut l_ffn_lora = 0.0f64;
                if lora_active {
                    let has_qkvg = layer.attn_q_lora.is_some()
                        || layer.attn_k_lora.is_some()
                        || layer.attn_v_lora.is_some()
                        || layer.attn_gate_lora.is_some();
                    if has_qkvg {
                        l_attn_lora += f64::from(
                            self.lora_qkvg_end[il]
                                .elapsed_ms_since(&self.lora_qkvg_start[il])?
                                .max(0.0),
                        );
                    }
                    if layer.attn_output_lora.is_some() {
                        l_attn_lora += f64::from(
                            self.lora_wo_end[il]
                                .elapsed_ms_since(&self.lora_wo_start[il])?
                                .max(0.0),
                        );
                    }
                    if layer.ffn_gate_lora.is_some() || layer.ffn_up_lora.is_some() {
                        l_ffn_lora += f64::from(
                            self.lora_gu_end[il]
                                .elapsed_ms_since(&self.lora_gu_start[il])?
                                .max(0.0),
                        );
                    }
                    if layer.ffn_down_lora.is_some() {
                        l_ffn_lora += f64::from(
                            self.lora_down_end[il]
                                .elapsed_ms_since(&self.lora_down_start[il])?
                                .max(0.0),
                        );
                    }
                }
                let raw_attn = f64::from(
                    self.attn_end[il]
                        .elapsed_ms_since(&self.attn_start[il])?
                        .max(0.0),
                );
                let raw_ffn = f64::from(
                    self.ffn_end[il]
                        .elapsed_ms_since(&self.ffn_start[il])?
                        .max(0.0),
                );
                attn_ms += (raw_attn - l_attn_lora).max(0.0);
                ffn_ms += (raw_ffn - l_ffn_lora).max(0.0);
                lora_ms += l_attn_lora + l_ffn_lora;
            }
        }
        let head_ms = if ran_head {
            f64::from(self.head_end.elapsed_ms_since(&self.head_start)?.max(0.0))
        } else {
            0.0
        };
        let attn_us = elapsed_ms_to_us(attn_ms as f32);
        let ffn_us = elapsed_ms_to_us(ffn_ms as f32);
        let lora_us = elapsed_ms_to_us(lora_ms as f32);
        let head_us = elapsed_ms_to_us(head_ms as f32);
        let dflash2_verify_us = if is_spec_verify {
            attn_us
                .saturating_add(ffn_us)
                .saturating_add(lora_us)
                .saturating_add(head_us)
        } else {
            0
        };
        Ok(MuseStepTimings {
            attn_us,
            ffn_us,
            lora_us,
            head_us,
            dflash2_draft_us: 0,
            dflash2_verify_us,
            total_us: 0,
            events_measured: true,
        })
    }
}

#[derive(Clone, Debug)]
pub struct MuseGpuBatchOutput {
    pub logits: Vec<f32>,
    pub argmax_tokens: Vec<i32>,
    pub argmax_vals: Vec<f32>,
    pub argmax_probs: Vec<f32>,
    pub compact_rows: Vec<MuseCompactLogitRow>,
    pub checkpoints: BTreeMap<String, Vec<f32>>,
    pub timings: MuseStepTimings,
}

#[derive(Clone, Debug)]
pub struct MuseDFlash2DraftGpuOutput {
    pub draft_tokens: Vec<i32>,
    pub top1_tokens: Vec<i32>,
    pub probs: Vec<f32>,
    pub draft_us: u64,
}

pub struct MuseGpuKvPool {
    pub kv_quant: MuseKvQuant,
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_slots: usize,
    pub swa_window: usize,
    pub swa_ring_slots: usize,
    pub full_slots_per_seq: usize,
    pub layer_is_swa: Vec<bool>,
    pub token_bytes: usize,
    pub k_caches: Vec<Vec<CudaBuffer>>,
    pub v_caches: Vec<Vec<CudaBuffer>>,
    pub slot_lens: Vec<usize>,
    pub df_n_layers: usize,
    pub df_n_kv_heads: usize,
    pub df_head_dim: usize,
    pub df_window: usize,
    pub df_ring_slots: usize,
    pub df_token_bytes: usize,
    pub df_k_caches: Vec<Vec<CudaBuffer>>,
    pub df_v_caches: Vec<Vec<CudaBuffer>>,
    pub slot_df_lens: Vec<usize>,
    pub vram_bytes: usize,
}

impl MuseGpuKvPool {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &CudaContext,
        stream: &CudaStream,
        cfg: &MuseConfig,
        df_cfg: Option<&DFlash2Config>,
        kv_quant: MuseKvQuant,
        max_slots: usize,
        requested_max_context: usize,
        scratch_reserve_bytes: usize,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let vram_start = *vram_used;
        let head_bytes = kv_quant.bytes_per_head_token(cfg.head_dim)?;
        let token_bytes = cfg
            .n_kv_heads
            .checked_mul(head_bytes)
            .ok_or_else(|| "MuseGpuKvPool token_bytes overflow".to_string())?;
        let swa_ring_slots = muse_swa_ring_slots(cfg.sliding_window, requested_max_context);

        let n_swa = cfg.num_swa_layers();
        let n_full = cfg.num_full_layers();
        let swa_total_bytes = n_swa
            .checked_mul(max_slots)
            .and_then(|v| v.checked_mul(swa_ring_slots))
            .and_then(|v| v.checked_mul(token_bytes))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "MuseGpuKvPool swa_total_bytes overflow".to_string())?;

        let (df_n_layers, df_n_kv_heads, df_head_dim, df_window, df_ring_slots, df_token_bytes) =
            if let Some(dc) = df_cfg {
                let d_tb = dc
                    .n_kv_heads
                    .checked_mul(dc.head_dim)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| "DFlash2 KV token_bytes overflow".to_string())?;
                let d_rs = dc
                    .sliding_window
                    .saturating_add(DF_RING_SLACK)
                    .min(requested_max_context.saturating_add(DF_RING_SLACK));
                (
                    dc.n_layers,
                    dc.n_kv_heads,
                    dc.head_dim,
                    dc.sliding_window,
                    d_rs,
                    d_tb,
                )
            } else {
                (0, 0, 0, 0, 0, 0)
            };

        let df_total_bytes = df_n_layers
            .checked_mul(max_slots)
            .and_then(|v| v.checked_mul(df_ring_slots))
            .and_then(|v| v.checked_mul(df_token_bytes))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "MuseGpuKvPool df_total_bytes overflow".to_string())?;

        let fixed_need = vram_used
            .saturating_add(scratch_reserve_bytes)
            .saturating_add(swa_total_bytes)
            .saturating_add(df_total_bytes);
        if fixed_need > vram_cap {
            return Err(format!(
                "MuseGpuKvPool fixed SWA+DFlash2+scratch needs {:.2} MiB > cap {:.2} MiB",
                fixed_need as f64 / (1024.0 * 1024.0),
                vram_cap as f64 / (1024.0 * 1024.0)
            ));
        }

        let full_slots_per_seq = if n_full == 0 {
            requested_max_context
        } else {
            let avail_for_full = vram_cap.saturating_sub(fixed_need);
            let bytes_per_full_pos = n_full
                .checked_mul(max_slots)
                .and_then(|v| v.checked_mul(token_bytes))
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| "MuseGpuKvPool bytes_per_full_pos overflow".to_string())?;
            let max_fitting = if bytes_per_full_pos > 0 {
                avail_for_full / bytes_per_full_pos
            } else {
                requested_max_context
            };
            let aligned = (max_fitting.min(requested_max_context) / 16) * 16;
            let chosen = if aligned >= 64 {
                aligned
            } else {
                max_fitting.min(requested_max_context)
            };
            if chosen == 0 {
                return Err(format!(
                    "MuseGpuKvPool insufficient VRAM for full KV layers (avail {:.2} MiB)",
                    avail_for_full as f64 / (1024.0 * 1024.0)
                ));
            }
            chosen
        };

        let mut k_caches = Vec::with_capacity(max_slots);
        let mut v_caches = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            let mut slot_k = Vec::with_capacity(cfg.n_layers);
            let mut slot_v = Vec::with_capacity(cfg.n_layers);
            for il in 0..cfg.n_layers {
                let slots = if cfg.is_swa_layer(il) {
                    swa_ring_slots
                } else {
                    full_slots_per_seq
                };
                let bytes = slots
                    .checked_mul(token_bytes)
                    .ok_or_else(|| "KV layer buffer bytes overflow".to_string())?;
                let kb = alloc_tracked(ctx, bytes, vram_used, vram_cap)?;
                let vb = alloc_tracked(ctx, bytes, vram_used, vram_cap)?;
                kb.memset_zero_async(0, bytes, stream)?;
                vb.memset_zero_async(0, bytes, stream)?;
                slot_k.push(kb);
                slot_v.push(vb);
            }
            k_caches.push(slot_k);
            v_caches.push(slot_v);
        }

        let mut df_k_caches = Vec::with_capacity(max_slots);
        let mut df_v_caches = Vec::with_capacity(max_slots);
        if df_n_layers > 0 {
            let df_layer_bytes = df_ring_slots
                .checked_mul(df_token_bytes)
                .ok_or_else(|| "DFlash2 KV layer bytes overflow".to_string())?;
            for _ in 0..max_slots {
                let mut sk = Vec::with_capacity(df_n_layers);
                let mut sv = Vec::with_capacity(df_n_layers);
                for _ in 0..df_n_layers {
                    let kb = alloc_tracked(ctx, df_layer_bytes, vram_used, vram_cap)?;
                    let vb = alloc_tracked(ctx, df_layer_bytes, vram_used, vram_cap)?;
                    kb.memset_zero_async(0, df_layer_bytes, stream)?;
                    vb.memset_zero_async(0, df_layer_bytes, stream)?;
                    sk.push(kb);
                    sv.push(vb);
                }
                df_k_caches.push(sk);
                df_v_caches.push(sv);
            }
        }

        stream.synchronize()?;
        let vram_bytes = vram_used.saturating_sub(vram_start);
        Ok(Self {
            kv_quant,
            n_layers: cfg.n_layers,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            max_slots,
            swa_window: cfg.sliding_window,
            swa_ring_slots,
            full_slots_per_seq,
            layer_is_swa: cfg.sliding_window_pattern.clone(),
            token_bytes,
            k_caches,
            v_caches,
            slot_lens: vec![0; max_slots],
            df_n_layers,
            df_n_kv_heads,
            df_head_dim,
            df_window,
            df_ring_slots,
            df_token_bytes,
            df_k_caches,
            df_v_caches,
            slot_df_lens: vec![0; max_slots],
            vram_bytes,
        })
    }

    pub fn clear_slot(&mut self, slot: usize) {
        if slot < self.max_slots {
            self.slot_lens[slot] = 0;
            self.slot_df_lens[slot] = 0;
        }
    }

    pub fn rollback_slot(&mut self, slot: usize, new_len: usize) {
        if slot < self.max_slots {
            if new_len < self.slot_lens[slot] {
                self.slot_lens[slot] = new_len;
            }
            if new_len < self.slot_df_lens[slot] {
                self.slot_df_lens[slot] = new_len;
            }
        }
    }
}

pub struct MuseGpuScratch {
    pub d_h: CudaBuffer,
    pub d_norm_f32: CudaBuffer,
    pub d_x_q8: CudaBuffer,
    pub d_q: CudaBuffer,
    pub d_k: CudaBuffer,
    pub d_v: CudaBuffer,
    pub d_attn_gate: CudaBuffer,
    pub d_sdpa: CudaBuffer,
    pub d_attn_out: CudaBuffer,
    pub d_ffn_gate: CudaBuffer,
    pub d_ffn_up: CudaBuffer,
    pub d_ffn_mid_f32: CudaBuffer,
    pub d_ffn_mid_q8: CudaBuffer,
    pub d_head_in: CudaBuffer,
    pub d_logits: CudaBuffer,
    pub d_x_f16: CudaBuffer,
    pub d_w_f16: CudaBuffer,
    pub w_f16_max_elems: usize,
    pub x_f16_max_elems: usize,
    pub d_pos: CudaBuffer,
    pub d_tok_ids: CudaBuffer,
    pub d_k_ptrs: CudaBuffer,
    pub d_v_ptrs: CudaBuffer,
    pub d_part_m: CudaBuffer,
    pub d_part_l: CudaBuffer,
    pub d_part_o: CudaBuffer,
    pub d_argmax_part_val: CudaBuffer,
    pub d_argmax_part_idx: CudaBuffer,
    pub d_argmax_part_sum: CudaBuffer,
    pub d_head_out: CudaBuffer,
    pub d_topk_part_val: CudaBuffer,
    pub d_topk_part_idx: CudaBuffer,
    pub d_inv_temps: CudaBuffer,
    pub d_hist_part_max: CudaBuffer,
    pub d_hist_part_sum: CudaBuffer,
    pub d_hist_part_best_id: CudaBuffer,
    pub d_hist_top_ps: CudaBuffer,
    pub d_hist_top_ks: CudaBuffer,
    pub d_hist_out: CudaBuffer,
    pub d_ckpt_tmp: CudaBuffer,
    pub d_proj_scales: CudaBuffer,
    pub d_lora_scales: CudaBuffer,
    pub d_lora_h: CudaBuffer,
    pub profile_events: Option<MuseProfileEvents>,
    pub h_head_out_pinned: CudaPinnedBuffer,
    pub h_hist_out_pinned: CudaPinnedBuffer,
    pub h_step_in_pinned: CudaPinnedBuffer,
    pub h_full_logits_pinned: CudaPinnedBuffer,
    pub h_proj_scales_pinned: CudaPinnedBuffer,
    pub h_lora_scales_pinned: CudaPinnedBuffer,
    pub last_inv_temps: [f32; MAX_LOGIT_ROWS],
    pub last_inv_temps_len: usize,
    pub pending_hist_top_ps: [f32; MAX_LOGIT_ROWS],
    pub pending_hist_top_ks: [u32; MAX_LOGIT_ROWS],
    pub pending_hist_len: usize,
    pub last_hist_top_ps: [f32; MAX_LOGIT_ROWS],
    pub last_hist_top_ks: [u32; MAX_LOGIT_ROWS],
    pub last_hist_params_len: usize,
    pub last_proj_scales: [f32; MAX_LOGIT_ROWS],
    pub last_proj_scales_len: usize,
    pub last_lora_scales: [f32; MAX_LOGIT_ROWS],
    pub last_lora_scales_len: usize,
    pub d_taps: Option<CudaBuffer>,
    pub d_taps_q8: Option<CudaBuffer>,
    pub d_df_h: Option<CudaBuffer>,
    pub d_df_norm_f32: Option<CudaBuffer>,
    pub d_df_norm_q8: Option<CudaBuffer>,
    pub d_df_conv_f32: Option<CudaBuffer>,
    pub d_df_conv_q8: Option<CudaBuffer>,
    pub d_df_dyn: Option<CudaBuffer>,
    pub d_df_q: Option<CudaBuffer>,
    pub d_df_k: Option<CudaBuffer>,
    pub d_df_v: Option<CudaBuffer>,
    pub d_df_sdpa: Option<CudaBuffer>,
    pub d_df_sdpa_q8: Option<CudaBuffer>,
    pub d_df_out: Option<CudaBuffer>,
    pub d_df_ffn_gate: Option<CudaBuffer>,
    pub d_df_ffn_up: Option<CudaBuffer>,
    pub d_df_ffn_mid_f32: Option<CudaBuffer>,
    pub d_df_ffn_mid_q8: Option<CudaBuffer>,
    pub d_df_sel_hp: Option<CudaBuffer>,
    pub d_df_top_part_ids: Option<CudaBuffer>,
    pub d_df_top_part_vals: Option<CudaBuffer>,
    pub d_df_top_ids: Option<CudaBuffer>,
    pub d_df_top_vals: Option<CudaBuffer>,
    pub d_df_step_params: Option<CudaBuffer>,
    pub d_df_pos: Option<CudaBuffer>,
    pub d_df_out_path: Option<CudaBuffer>,
    pub d_df_out_top1: Option<CudaBuffer>,
    pub d_df_out_probs: Option<CudaBuffer>,
    pub h_embd_stage: Vec<f32>,
    pub h_k_ptrs_stage: Vec<u64>,
    pub h_v_ptrs_stage: Vec<u64>,
    pub vram_bytes: usize,
}

impl MuseGpuScratch {
    pub fn estimate_vram_bytes(cfg: &MuseConfig, df_cfg: Option<&DFlash2Config>) -> usize {
        let m = PREFILL_CHUNK_MAX;
        let d = cfg.hidden_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let ff = cfg.ffn_size;
        let vocab = cfg.vocab_size;
        let max_k = d.max(qd).max(ff);
        let q8_row_d = (d.max(qd) / 32) * MUSE_BLOCK_Q8_1_BYTES;
        let q8_row_ff = (ff / 32) * MUSE_BLOCK_Q8_1_BYTES;

        let mut total = 0usize;
        total += 4 * m * d * 4;
        total += m * MUSE_LORA_MAX_RANK * 4;
        total += m * q8_row_d;
        total += 3 * m * qd * 4;
        total += 2 * m * kvd * 4;
        total += 3 * m * ff * 4;
        total += m * q8_row_ff;
        total += MAX_LOGIT_ROWS * vocab * 4;
        total += m * max_k * 2;
        total += MUSE_L2_W_TILE_MAX_ELEMS * 2;
        total += DECODE_BATCH_MAX.max(MAX_LOGIT_ROWS) * cfg.n_heads * MAX_GQA_SPLITS * (cfg.head_dim + 2) * 4;
        total += m * d.max(qd) * 4;
        total += 4 * 1024 * 1024;
        if let Some(dc) = df_cfg {
            let n_taps = dc.target_layers.len();
            let df_m = DFLASH2_INJECT_CHUNK.max(MUSE_DFLASH2_BLOCK_MAX);
            total += m * n_taps * d * 4;
            total += DFLASH2_INJECT_CHUNK * ((n_taps * d) / 32) * MUSE_BLOCK_Q8_1_BYTES;
            total += 4 * df_m * d * 4;
            total += 2 * df_m * ((d / 32) * MUSE_BLOCK_Q8_1_BYTES);
            total += df_m * dc.conv_proj_dim() * 4;
            total += df_m * dc.q_dim() * 8;
            total += df_m * dc.kv_dim() * 8;
            total += MUSE_DFLASH2_BLOCK_MAX * dc.ffn_size * 12;
            total += 2 * 1024 * 1024;
        }
        total
    }

    pub fn new(
        ctx: &CudaContext,
        cfg: &MuseConfig,
        df_cfg: Option<&DFlash2Config>,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let vram_start = *vram_used;
        let m = PREFILL_CHUNK_MAX;
        let d = cfg.hidden_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let ff = cfg.ffn_size;
        let vocab = cfg.vocab_size;
        let max_k = d.max(qd).max(ff);
        let max_d_qd = d.max(qd);
        let q8_row_d = (max_d_qd / 32) * MUSE_BLOCK_Q8_1_BYTES;
        let q8_row_ff = (ff / 32) * MUSE_BLOCK_Q8_1_BYTES;

        let d_h = alloc_tracked(ctx, m * d * 4, vram_used, vram_cap)?;
        let d_norm_f32 = alloc_tracked(ctx, m * max_d_qd * 4, vram_used, vram_cap)?;
        let d_x_q8 = alloc_tracked(ctx, m * q8_row_d, vram_used, vram_cap)?;
        let d_q = alloc_tracked(ctx, m * qd * 4, vram_used, vram_cap)?;
        let d_k = alloc_tracked(ctx, m * kvd * 4, vram_used, vram_cap)?;
        let d_v = alloc_tracked(ctx, m * kvd * 4, vram_used, vram_cap)?;
        let d_attn_gate = alloc_tracked(ctx, m * qd * 4, vram_used, vram_cap)?;
        let d_sdpa = alloc_tracked(ctx, m * qd * 4, vram_used, vram_cap)?;
        let d_attn_out = alloc_tracked(ctx, m * d * 4, vram_used, vram_cap)?;
        let d_ffn_gate = alloc_tracked(ctx, m * ff * 4, vram_used, vram_cap)?;
        let d_ffn_up = alloc_tracked(ctx, m * ff * 4, vram_used, vram_cap)?;
        let d_ffn_mid_f32 = alloc_tracked(ctx, m * ff * 4, vram_used, vram_cap)?;
        let d_ffn_mid_q8 = alloc_tracked(ctx, m * q8_row_ff, vram_used, vram_cap)?;
        let d_head_in = alloc_tracked(ctx, MAX_LOGIT_ROWS * d * 4, vram_used, vram_cap)?;
        let d_logits = alloc_tracked(ctx, MAX_LOGIT_ROWS * vocab * 4, vram_used, vram_cap)?;

        let x_f16_max_elems = m * max_k;
        let w_f16_max_elems = MUSE_L2_W_TILE_MAX_ELEMS.max(max_k * 16);
        let d_x_f16 = alloc_tracked(ctx, x_f16_max_elems * 2, vram_used, vram_cap)?;
        let d_w_f16 = alloc_tracked(ctx, w_f16_max_elems * 2, vram_used, vram_cap)?;

        let d_pos = alloc_tracked(ctx, m * 4, vram_used, vram_cap)?;
        let d_tok_ids = alloc_tracked(ctx, m * 4, vram_used, vram_cap)?;
        let ptr_table_elems = cfg.n_layers * DECODE_BATCH_MAX;
        let d_k_ptrs = alloc_tracked(ctx, ptr_table_elems * 8, vram_used, vram_cap)?;
        let d_v_ptrs = alloc_tracked(ctx, ptr_table_elems * 8, vram_used, vram_cap)?;

        let split_rows = DECODE_BATCH_MAX.max(MAX_LOGIT_ROWS);
        let d_part_m = alloc_tracked(
            ctx,
            split_rows * cfg.n_heads * MAX_GQA_SPLITS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_part_l = alloc_tracked(
            ctx,
            split_rows * cfg.n_heads * MAX_GQA_SPLITS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_part_o = alloc_tracked(
            ctx,
            split_rows * cfg.n_heads * MAX_GQA_SPLITS * cfg.head_dim * 4,
            vram_used,
            vram_cap,
        )?;

        let d_argmax_part_val = alloc_tracked(
            ctx,
            MAX_LOGIT_ROWS * ARGMAX_PART_BLOCKS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_argmax_part_idx = alloc_tracked(
            ctx,
            MAX_LOGIT_ROWS * ARGMAX_PART_BLOCKS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_argmax_part_sum = alloc_tracked(
            ctx,
            MAX_LOGIT_ROWS * ARGMAX_PART_BLOCKS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_head_out = alloc_tracked(ctx, HEAD_OUT_TOTAL_BYTES, vram_used, vram_cap)?;
        let topk_part_elems = MAX_LOGIT_ROWS * LOGITS_TOPK_BLOCKS * MUSE_LOGITS_TOPK_MAX;
        let d_topk_part_val = alloc_tracked(ctx, topk_part_elems * 4, vram_used, vram_cap)?;
        let d_topk_part_idx = alloc_tracked(ctx, topk_part_elems * 4, vram_used, vram_cap)?;
        let d_inv_temps = alloc_tracked(ctx, MAX_LOGIT_ROWS * 4, vram_used, vram_cap)?;
        let d_hist_part_max = alloc_tracked(
            ctx,
            MAX_LOGIT_ROWS * MUSE_HIST1024_PARTS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_hist_part_sum = alloc_tracked(
            ctx,
            MAX_LOGIT_ROWS * MUSE_HIST1024_PARTS * 8,
            vram_used,
            vram_cap,
        )?;
        let d_hist_part_best_id = alloc_tracked(
            ctx,
            MAX_LOGIT_ROWS * MUSE_HIST1024_PARTS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_hist_top_ps = alloc_tracked(ctx, MAX_LOGIT_ROWS * 4, vram_used, vram_cap)?;
        let d_hist_top_ks = alloc_tracked(ctx, MAX_LOGIT_ROWS * 4, vram_used, vram_cap)?;
        let hist_out_bytes = MAX_LOGIT_ROWS * core::mem::size_of::<MuseHist1024Wire>();
        let d_hist_out = alloc_tracked(ctx, hist_out_bytes, vram_used, vram_cap)?;
        let d_ckpt_tmp = alloc_tracked(ctx, m * max_d_qd * 4, vram_used, vram_cap)?;
        let d_proj_scales = alloc_tracked(ctx, m * 4, vram_used, vram_cap)?;
        let d_lora_scales = alloc_tracked(ctx, m * 4, vram_used, vram_cap)?;
        let d_lora_h = alloc_tracked(ctx, m * MUSE_LORA_MAX_RANK * 4, vram_used, vram_cap)?;
        let profile_events = if profile_events_enabled_from_env() {
            Some(MuseProfileEvents::new(ctx, cfg.n_layers)?)
        } else {
            None
        };
        let h_head_out_pinned = ctx.alloc_pinned_bytes(HEAD_OUT_TOTAL_BYTES)?;
        let h_hist_out_pinned = ctx.alloc_pinned_bytes(hist_out_bytes)?;
        let h_step_in_pinned = ctx.alloc_pinned_bytes(STEP_IN_TOTAL_BYTES)?;
        let h_full_logits_pinned = ctx.alloc_pinned_bytes(vocab.saturating_mul(4).max(4))?;
        let h_proj_scales_pinned = ctx.alloc_pinned_bytes(m * 4)?;
        let h_lora_scales_pinned = ctx.alloc_pinned_bytes(m * 4)?;

        let mut d_taps = None;
        let mut d_taps_q8 = None;
        let mut d_df_h = None;
        let mut d_df_norm_f32 = None;
        let mut d_df_norm_q8 = None;
        let mut d_df_conv_f32 = None;
        let mut d_df_conv_q8 = None;
        let mut d_df_dyn = None;
        let mut d_df_q = None;
        let mut d_df_k = None;
        let mut d_df_v = None;
        let mut d_df_sdpa = None;
        let mut d_df_sdpa_q8 = None;
        let mut d_df_out = None;
        let mut d_df_ffn_gate = None;
        let mut d_df_ffn_up = None;
        let mut d_df_ffn_mid_f32 = None;
        let mut d_df_ffn_mid_q8 = None;
        let mut d_df_sel_hp = None;
        let mut d_df_top_part_ids = None;
        let mut d_df_top_part_vals = None;
        let mut d_df_top_ids = None;
        let mut d_df_top_vals = None;
        let mut d_df_step_params = None;
        let mut d_df_pos = None;
        let mut d_df_out_path = None;
        let mut d_df_out_top1 = None;
        let mut d_df_out_probs = None;

        if let Some(dc) = df_cfg {
            let n_taps = dc.target_layers.len();
            let df_m = DFLASH2_INJECT_CHUNK.max(MUSE_DFLASH2_BLOCK_MAX);
            let df_b = MUSE_DFLASH2_BLOCK_MAX;
            let df_d = dc.hidden_size;
            let df_qd = dc.q_dim();
            let df_kvd = dc.kv_dim();
            let df_ff = dc.ffn_size;
            let df_q8_d = (df_d / 32) * MUSE_BLOCK_Q8_1_BYTES;
            let df_q8_qd = (df_qd / 32) * MUSE_BLOCK_Q8_1_BYTES;
            let df_q8_ff = (df_ff / 32) * MUSE_BLOCK_Q8_1_BYTES;
            let df_q8_taps = ((n_taps * df_d) / 32) * MUSE_BLOCK_Q8_1_BYTES;
            let k_sel = dc.selector_top_k.min(MUSE_DFLASH2_TOPK_MAX);

            d_taps = Some(alloc_tracked(ctx, m * n_taps * df_d * 4, vram_used, vram_cap)?);
            d_taps_q8 = Some(alloc_tracked(
                ctx,
                DFLASH2_INJECT_CHUNK * df_q8_taps,
                vram_used,
                vram_cap,
            )?);
            d_df_h = Some(alloc_tracked(ctx, df_m * df_d * 4, vram_used, vram_cap)?);
            d_df_norm_f32 = Some(alloc_tracked(ctx, df_m * df_d * 4, vram_used, vram_cap)?);
            d_df_norm_q8 = Some(alloc_tracked(ctx, df_m * df_q8_d, vram_used, vram_cap)?);
            d_df_conv_f32 = Some(alloc_tracked(ctx, df_b * df_d * 4, vram_used, vram_cap)?);
            d_df_conv_q8 = Some(alloc_tracked(ctx, df_b * df_q8_d, vram_used, vram_cap)?);
            d_df_dyn = Some(alloc_tracked(
                ctx,
                df_b * dc.conv_proj_dim() * 4,
                vram_used,
                vram_cap,
            )?);
            d_df_q = Some(alloc_tracked(ctx, df_b * df_qd * 4, vram_used, vram_cap)?);
            d_df_k = Some(alloc_tracked(ctx, df_m * df_kvd * 4, vram_used, vram_cap)?);
            d_df_v = Some(alloc_tracked(ctx, df_m * df_kvd * 4, vram_used, vram_cap)?);
            d_df_sdpa = Some(alloc_tracked(ctx, df_b * df_qd * 4, vram_used, vram_cap)?);
            d_df_sdpa_q8 = Some(alloc_tracked(ctx, df_b * df_q8_qd, vram_used, vram_cap)?);
            d_df_out = Some(alloc_tracked(ctx, df_b * df_d * 4, vram_used, vram_cap)?);
            d_df_ffn_gate = Some(alloc_tracked(ctx, df_b * df_ff * 4, vram_used, vram_cap)?);
            d_df_ffn_up = Some(alloc_tracked(ctx, df_b * df_ff * 4, vram_used, vram_cap)?);
            d_df_ffn_mid_f32 = Some(alloc_tracked(ctx, df_b * df_ff * 4, vram_used, vram_cap)?);
            d_df_ffn_mid_q8 = Some(alloc_tracked(ctx, df_b * df_q8_ff, vram_used, vram_cap)?);
            d_df_sel_hp = Some(alloc_tracked(
                ctx,
                df_b * dc.selector_rank * 4,
                vram_used,
                vram_cap,
            )?);
            d_df_top_part_ids = Some(alloc_tracked(
                ctx,
                df_b * DFLASH2_TOPK_PARTS * k_sel * 4,
                vram_used,
                vram_cap,
            )?);
            d_df_top_part_vals = Some(alloc_tracked(
                ctx,
                df_b * DFLASH2_TOPK_PARTS * k_sel * 4,
                vram_used,
                vram_cap,
            )?);
            d_df_top_ids = Some(alloc_tracked(ctx, df_b * k_sel * 4, vram_used, vram_cap)?);
            d_df_top_vals = Some(alloc_tracked(ctx, df_b * k_sel * 4, vram_used, vram_cap)?);
            d_df_step_params = Some(alloc_tracked(
                ctx,
                core::mem::size_of::<MuseDflash2StepParams>(),
                vram_used,
                vram_cap,
            )?);
            d_df_pos = Some(alloc_tracked(ctx, df_m * 4, vram_used, vram_cap)?);
            d_df_out_path = Some(alloc_tracked(ctx, df_b * 4, vram_used, vram_cap)?);
            d_df_out_top1 = Some(alloc_tracked(ctx, df_b * 4, vram_used, vram_cap)?);
            d_df_out_probs = Some(alloc_tracked(ctx, df_b * 4, vram_used, vram_cap)?);
        }

        let vram_bytes = vram_used.saturating_sub(vram_start);
        Ok(Self {
            d_h,
            d_norm_f32,
            d_x_q8,
            d_q,
            d_k,
            d_v,
            d_attn_gate,
            d_sdpa,
            d_attn_out,
            d_ffn_gate,
            d_ffn_up,
            d_ffn_mid_f32,
            d_ffn_mid_q8,
            d_head_in,
            d_logits,
            d_x_f16,
            d_w_f16,
            w_f16_max_elems,
            x_f16_max_elems,
            d_pos,
            d_tok_ids,
            d_k_ptrs,
            d_v_ptrs,
            d_part_m,
            d_part_l,
            d_part_o,
            d_argmax_part_val,
            d_argmax_part_idx,
            d_argmax_part_sum,
            d_head_out,
            d_topk_part_val,
            d_topk_part_idx,
            d_inv_temps,
            d_hist_part_max,
            d_hist_part_sum,
            d_hist_part_best_id,
            d_hist_top_ps,
            d_hist_top_ks,
            d_hist_out,
            d_ckpt_tmp,
            d_proj_scales,
            d_lora_scales,
            d_lora_h,
            profile_events,
            h_head_out_pinned,
            h_hist_out_pinned,
            h_step_in_pinned,
            h_full_logits_pinned,
            h_proj_scales_pinned,
            h_lora_scales_pinned,
            last_inv_temps: [f32::NAN; MAX_LOGIT_ROWS],
            last_inv_temps_len: 0,
            pending_hist_top_ps: [1.0f32; MAX_LOGIT_ROWS],
            pending_hist_top_ks: [0u32; MAX_LOGIT_ROWS],
            pending_hist_len: 0,
            last_hist_top_ps: [f32::NAN; MAX_LOGIT_ROWS],
            last_hist_top_ks: [u32::MAX; MAX_LOGIT_ROWS],
            last_hist_params_len: 0,
            last_proj_scales: [f32::NAN; MAX_LOGIT_ROWS],
            last_proj_scales_len: 0,
            last_lora_scales: [f32::NAN; MAX_LOGIT_ROWS],
            last_lora_scales_len: 0,
            d_taps,
            d_taps_q8,
            d_df_h,
            d_df_norm_f32,
            d_df_norm_q8,
            d_df_conv_f32,
            d_df_conv_q8,
            d_df_dyn,
            d_df_q,
            d_df_k,
            d_df_v,
            d_df_sdpa,
            d_df_sdpa_q8,
            d_df_out,
            d_df_ffn_gate,
            d_df_ffn_up,
            d_df_ffn_mid_f32,
            d_df_ffn_mid_q8,
            d_df_sel_hp,
            d_df_top_part_ids,
            d_df_top_part_vals,
            d_df_top_ids,
            d_df_top_vals,
            d_df_step_params,
            d_df_pos,
            d_df_out_path,
            d_df_out_top1,
            d_df_out_probs,
            h_embd_stage: vec![0.0f32; m * d],
            h_k_ptrs_stage: vec![0u64; ptr_table_elems],
            h_v_ptrs_stage: vec![0u64; ptr_table_elems],
            vram_bytes,
        })
    }

    #[inline]
    pub fn d_argmax_tok_ptr(&self) -> CUdeviceptr {
        self.d_head_out.as_device_ptr() + HEAD_OUT_TOK_OFF as u64
    }

    #[inline]
    pub fn d_argmax_val_ptr(&self) -> CUdeviceptr {
        self.d_head_out.as_device_ptr() + HEAD_OUT_VAL_OFF as u64
    }

    #[inline]
    pub fn d_argmax_prob_ptr(&self) -> CUdeviceptr {
        self.d_head_out.as_device_ptr() + HEAD_OUT_PROB_OFF as u64
    }

    #[inline]
    pub fn d_topk_out_val_ptr(&self) -> CUdeviceptr {
        self.d_head_out.as_device_ptr() + HEAD_OUT_TOPK_VAL_OFF as u64
    }

    #[inline]
    pub fn d_topk_out_idx_ptr(&self) -> CUdeviceptr {
        self.d_head_out.as_device_ptr() + HEAD_OUT_TOPK_IDX_OFF as u64
    }

    pub fn upload_step_pos_pinned(
        &mut self,
        positions: &[i32],
        stream: &CudaStream,
    ) -> Result<(), String> {
        if positions.is_empty() {
            return Ok(());
        }
        if positions.len() > MAX_LOGIT_ROWS {
            return self.d_pos.upload_async(positions, stream);
        }
        let nbytes = positions.len() * 4;
        let dst = &mut self.h_step_in_pinned.as_mut_slice()[STEP_IN_POS_OFF..STEP_IN_POS_OFF + nbytes];
        for (i, &p) in positions.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
        self.d_pos.upload_at_async(
            0,
            &self.h_step_in_pinned.as_slice()[STEP_IN_POS_OFF..STEP_IN_POS_OFF + nbytes],
            stream,
        )
    }

    pub fn upload_step_tok_ids_pinned(
        &mut self,
        tokens: &[i32],
        stream: &CudaStream,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() > MAX_LOGIT_ROWS {
            return self.d_tok_ids.upload_async(tokens, stream);
        }
        let nbytes = tokens.len() * 4;
        let dst = &mut self.h_step_in_pinned.as_mut_slice()[STEP_IN_TOK_OFF..STEP_IN_TOK_OFF + nbytes];
        for (i, &t) in tokens.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
        }
        self.d_tok_ids.upload_at_async(
            0,
            &self.h_step_in_pinned.as_slice()[STEP_IN_TOK_OFF..STEP_IN_TOK_OFF + nbytes],
            stream,
        )
    }

    pub fn upload_inv_temps_pinned_if_changed(
        &mut self,
        inv_temps: &[f32],
        n_rows: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let n = n_rows.min(MAX_LOGIT_ROWS);
        if n == 0 {
            return Ok(());
        }
        let mut stage = [0.0f32; MAX_LOGIT_ROWS];
        for (dst, &src) in stage.iter_mut().take(n).zip(inv_temps.iter()) {
            *dst = src;
        }
        let unchanged = self.last_inv_temps_len >= n
            && (0..n).all(|i| self.last_inv_temps[i].to_bits() == stage[i].to_bits());
        if unchanged {
            return Ok(());
        }
        let nbytes = n * 4;
        let dst =
            &mut self.h_step_in_pinned.as_mut_slice()[STEP_IN_INV_T_OFF..STEP_IN_INV_T_OFF + nbytes];
        for (i, &v) in stage.iter().take(n).enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            self.last_inv_temps[i] = v;
        }
        self.last_inv_temps_len = n;
        self.d_inv_temps.upload_at_async(
            0,
            &self.h_step_in_pinned.as_slice()[STEP_IN_INV_T_OFF..STEP_IN_INV_T_OFF + nbytes],
            stream,
        )
    }

    pub fn set_pending_hist1024_params(&mut self, top_ps: &[f32], top_ks: &[u32]) {
        let n = top_ps.len().min(top_ks.len()).min(MAX_LOGIT_ROWS);
        self.pending_hist_len = n;
        for i in 0..n {
            self.pending_hist_top_ps[i] = top_ps[i];
            self.pending_hist_top_ks[i] = top_ks[i];
        }
    }

    pub fn upload_hist1024_params_pinned_if_changed(
        &mut self,
        offset: usize,
        n_rows: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let n = n_rows.min(MAX_LOGIT_ROWS);
        if n == 0 {
            return Ok(());
        }
        let mut tp_stage = [1.0f32; MAX_LOGIT_ROWS];
        let mut tk_stage = [0u32; MAX_LOGIT_ROWS];
        for i in 0..n {
            let src_i = offset + i;
            if src_i < self.pending_hist_len {
                tp_stage[i] = self.pending_hist_top_ps[src_i];
                tk_stage[i] = self.pending_hist_top_ks[src_i];
            }
        }
        let unchanged = self.last_hist_params_len >= n
            && (0..n).all(|i| {
                self.last_hist_top_ps[i].to_bits() == tp_stage[i].to_bits()
                    && self.last_hist_top_ks[i] == tk_stage[i]
            });
        if unchanged {
            return Ok(());
        }
        let nbytes = n * 4;
        {
            let sl = self.h_step_in_pinned.as_mut_slice();
            for i in 0..n {
                sl[STEP_IN_TOP_P_OFF + i * 4..STEP_IN_TOP_P_OFF + i * 4 + 4]
                    .copy_from_slice(&tp_stage[i].to_le_bytes());
                sl[STEP_IN_TOP_K_OFF + i * 4..STEP_IN_TOP_K_OFF + i * 4 + 4]
                    .copy_from_slice(&tk_stage[i].to_le_bytes());
                self.last_hist_top_ps[i] = tp_stage[i];
                self.last_hist_top_ks[i] = tk_stage[i];
            }
        }
        self.last_hist_params_len = n;
        let sl = self.h_step_in_pinned.as_slice();
        self.d_hist_top_ps.upload_at_async(
            0,
            &sl[STEP_IN_TOP_P_OFF..STEP_IN_TOP_P_OFF + nbytes],
            stream,
        )?;
        self.d_hist_top_ks.upload_at_async(
            0,
            &sl[STEP_IN_TOP_K_OFF..STEP_IN_TOP_K_OFF + nbytes],
            stream,
        )
    }

    pub fn upload_proj_scales_pinned(
        &mut self,
        row_proj_scales: &[f32],
        offset: usize,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if m > PREFILL_CHUNK_MAX {
            return Err(format!(
                "upload_proj_scales_pinned m={m} exceeds PREFILL_CHUNK_MAX={PREFILL_CHUNK_MAX}"
            ));
        }
        if m <= MAX_LOGIT_ROWS {
            let mut stage = [0.0f32; MAX_LOGIT_ROWS];
            for (i, dst) in stage.iter_mut().take(m).enumerate() {
                *dst = if offset + i < row_proj_scales.len() {
                    row_proj_scales[offset + i]
                } else if row_proj_scales.len() == 1 {
                    row_proj_scales[0]
                } else {
                    0.0
                };
            }
            let unchanged = self.last_proj_scales_len >= m
                && (0..m).all(|i| self.last_proj_scales[i].to_bits() == stage[i].to_bits());
            if unchanged {
                return Ok(());
            }
            let nbytes = m * 4;
            let dst = &mut self.h_proj_scales_pinned.as_mut_slice()[..nbytes];
            for (i, &v) in stage.iter().take(m).enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                self.last_proj_scales[i] = v;
            }
            self.last_proj_scales_len = m;
            return self.d_proj_scales.upload_at_async(
                0,
                &self.h_proj_scales_pinned.as_slice()[..nbytes],
                stream,
            );
        }
        self.last_proj_scales_len = 0;
        let nbytes = m * 4;
        let dst = &mut self.h_proj_scales_pinned.as_mut_slice()[..nbytes];
        for i in 0..m {
            let v = if offset + i < row_proj_scales.len() {
                row_proj_scales[offset + i]
            } else if row_proj_scales.len() == 1 {
                row_proj_scales[0]
            } else {
                0.0
            };
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.d_proj_scales.upload_at_async(
            0,
            &self.h_proj_scales_pinned.as_slice()[..nbytes],
            stream,
        )
    }

    pub fn upload_lora_scales_pinned(
        &mut self,
        row_lora_scales: &[f32],
        offset: usize,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if m > PREFILL_CHUNK_MAX {
            return Err(format!(
                "upload_lora_scales_pinned m={m} exceeds PREFILL_CHUNK_MAX={PREFILL_CHUNK_MAX}"
            ));
        }
        if m <= MAX_LOGIT_ROWS {
            let mut stage = [0.0f32; MAX_LOGIT_ROWS];
            for (i, dst) in stage.iter_mut().take(m).enumerate() {
                *dst = if offset + i < row_lora_scales.len() {
                    row_lora_scales[offset + i]
                } else if row_lora_scales.len() == 1 {
                    row_lora_scales[0]
                } else {
                    0.0
                };
            }
            let unchanged = self.last_lora_scales_len >= m
                && (0..m).all(|i| self.last_lora_scales[i].to_bits() == stage[i].to_bits());
            if unchanged {
                return Ok(());
            }
            let nbytes = m * 4;
            let dst = &mut self.h_lora_scales_pinned.as_mut_slice()[..nbytes];
            for (i, &v) in stage.iter().take(m).enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                self.last_lora_scales[i] = v;
            }
            self.last_lora_scales_len = m;
            return self.d_lora_scales.upload_at_async(
                0,
                &self.h_lora_scales_pinned.as_slice()[..nbytes],
                stream,
            );
        }
        self.last_lora_scales_len = 0;
        let nbytes = m * 4;
        let dst = &mut self.h_lora_scales_pinned.as_mut_slice()[..nbytes];
        for i in 0..m {
            let v = if offset + i < row_lora_scales.len() {
                row_lora_scales[offset + i]
            } else if row_lora_scales.len() == 1 {
                row_lora_scales[0]
            } else {
                0.0
            };
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.d_lora_scales.upload_at_async(
            0,
            &self.h_lora_scales_pinned.as_slice()[..nbytes],
            stream,
        )
    }
}

#[inline]
fn read_i32_le(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn choose_gqa_splits(m: usize, max_pos: i32, is_swa: bool, swa_window: usize) -> usize {
    if m == 0 || m > MAX_LOGIT_ROWS {
        return 1;
    }
    let eff_len = if is_swa {
        ((max_pos.max(0) as usize) + 1).min(swa_window)
    } else {
        (max_pos.max(0) as usize) + 1
    };
    if m <= 4 {
        if eff_len >= 512 {
            16
        } else if eff_len >= 128 {
            8
        } else if eff_len >= 64 {
            4
        } else {
            1
        }
    } else if eff_len >= 512 {
        8
    } else if eff_len >= 128 {
        4
    } else if eff_len >= 64 {
        2
    } else {
        1
    }
}

#[inline]
fn kv_bucket_for_splits(swa_splits: usize, full_splits: usize) -> u16 {
    ((swa_splits as u16) << 8) | (full_splits as u16)
}

#[allow(clippy::too_many_arguments)]
fn run_target_layers_on_stream(
    ptx: &MusePtx,
    ortho_ptx: Option<&OrthoProjPtx>,
    lora_active: bool,
    record_profile_events: bool,
    weights: &MuseGpuWeights,
    kv_pool: &MuseGpuKvPool,
    scratch: &MuseGpuScratch,
    cfg: &MuseConfig,
    gemm: &MuseGemmCtx<'_>,
    m: usize,
    single_slot: Option<usize>,
    swa_splits: usize,
    full_splits: usize,
    tap_layers: &[usize],
    stream: &CudaStream,
) -> Result<(), String> {
    let d = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let hd = cfg.head_dim;
    let ff = cfg.ffn_size;
    let n_taps = tap_layers.len();
    let d_taps_ptr = scratch.d_taps.as_ref().map(|b| b.as_device_ptr()).unwrap_or(0);
    let d_lora_h_ptr = scratch.d_lora_h.as_device_ptr();
    let prof = if record_profile_events {
        scratch.profile_events.as_ref()
    } else {
        None
    };

    ptx.rmsnorm_f32(
        scratch.d_h.as_device_ptr(),
        0,
        scratch.d_h.as_device_ptr(),
        m,
        d,
        cfg.rms_eps,
        stream,
    )?;

    for (il, layer) in weights.layers.iter().enumerate() {
        if let Some(pe) = prof {
            if let Some(ev) = pe.attn_start.get(il) {
                ev.record(stream)?;
            }
        }
        if d_taps_ptr != 0 && n_taps > 0 {
            for (tap_idx, &tl) in tap_layers.iter().enumerate() {
                if tl == il {
                    ptx.dflash2_tap_copy_f32(
                        scratch.d_h.as_device_ptr(),
                        d_taps_ptr,
                        m,
                        d,
                        n_taps,
                        tap_idx,
                        stream,
                    )?;
                }
            }
        }

        ptx.rmsnorm_q8_1(
            scratch.d_h.as_device_ptr(),
            layer.attn_norm.as_device_ptr(),
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            m,
            d,
            cfg.rms_eps,
            stream,
        )?;

        let qkv_f16_ready = gemm.prefer_f16_tc_prefill
            && m >= 128
            && layer.attn_q.can_use_f16_tc(gemm, m);
        let can_hfused_qkvg = ptx.ptxgen_active()
            && !qkv_f16_ready
            && m <= 16
            && d % 256 == 0
            && layer.attn_q.ty == GgmlType::Q4_K
            && layer.attn_k.ty == GgmlType::Q4_K
            && layer.attn_v.ty == GgmlType::Q4_K
            && layer.attn_gate.ty == GgmlType::Q4_K;
        if can_hfused_qkvg {
            ptx.ptxgen_hfused_qkvg_q4_k(
                layer.attn_q.as_device_ptr(),
                layer.attn_k.as_device_ptr(),
                layer.attn_v.as_device_ptr(),
                layer.attn_gate.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                scratch.d_q.as_device_ptr(),
                scratch.d_k.as_device_ptr(),
                scratch.d_v.as_device_ptr(),
                scratch.d_attn_gate.as_device_ptr(),
                qd,
                kvd,
                kvd,
                qd,
                m,
                d,
                stream,
            )?;
        } else {
            if qkv_f16_ready {
                ptx.f32_to_f16(
                    scratch.d_norm_f32.as_device_ptr(),
                    gemm.d_x_f16,
                    (m.saturating_mul(d)) as u64,
                    stream,
                )?;
            }
            layer.attn_q.matmul_from_q8_1_ext(
                ptx,
                gemm,
                scratch.d_norm_f32.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                scratch.d_q.as_device_ptr(),
                m,
                qkv_f16_ready,
                stream,
            )?;
            layer.attn_k.matmul_from_q8_1_ext(
                ptx,
                gemm,
                scratch.d_norm_f32.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                scratch.d_k.as_device_ptr(),
                m,
                qkv_f16_ready,
                stream,
            )?;
            layer.attn_v.matmul_from_q8_1_ext(
                ptx,
                gemm,
                scratch.d_norm_f32.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                scratch.d_v.as_device_ptr(),
                m,
                qkv_f16_ready,
                stream,
            )?;
            layer.attn_gate.matmul_from_q8_1_ext(
                ptx,
                gemm,
                scratch.d_norm_f32.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                scratch.d_attn_gate.as_device_ptr(),
                m,
                qkv_f16_ready,
                stream,
            )?;
        }
        if lora_active {
            let has_qkvg_lora = layer.attn_q_lora.is_some()
                || layer.attn_k_lora.is_some()
                || layer.attn_v_lora.is_some()
                || layer.attn_gate_lora.is_some();
            if has_qkvg_lora {
                if let Some(pe) = prof {
                    if let Some(ev) = pe.lora_qkvg_start.get(il) {
                        ev.record(stream)?;
                    }
                }
                let ls_ptr = scratch.d_lora_scales.as_device_ptr();
                if let Some(ref lp) = layer.attn_q_lora {
                    lp.apply_f32_2stage(
                        ptx,
                        scratch.d_norm_f32.as_device_ptr(),
                        d_lora_h_ptr,
                        scratch.d_q.as_device_ptr(),
                        ls_ptr,
                        m,
                        0.0,
                        stream,
                    )?;
                }
                if let Some(ref lp) = layer.attn_k_lora {
                    lp.apply_f32_2stage(
                        ptx,
                        scratch.d_norm_f32.as_device_ptr(),
                        d_lora_h_ptr,
                        scratch.d_k.as_device_ptr(),
                        ls_ptr,
                        m,
                        0.0,
                        stream,
                    )?;
                }
                if let Some(ref lp) = layer.attn_v_lora {
                    lp.apply_f32_2stage(
                        ptx,
                        scratch.d_norm_f32.as_device_ptr(),
                        d_lora_h_ptr,
                        scratch.d_v.as_device_ptr(),
                        ls_ptr,
                        m,
                        0.0,
                        stream,
                    )?;
                }
                if let Some(ref lp) = layer.attn_gate_lora {
                    lp.apply_f32_2stage(
                        ptx,
                        scratch.d_norm_f32.as_device_ptr(),
                        d_lora_h_ptr,
                        scratch.d_attn_gate.as_device_ptr(),
                        ls_ptr,
                        m,
                        0.0,
                        stream,
                    )?;
                }
                if let Some(pe) = prof {
                    if let Some(ev) = pe.lora_qkvg_end.get(il) {
                        ev.record(stream)?;
                    }
                }
            }
        }

        ptx.qk_norm_rope_norm_f32(
            scratch.d_q.as_device_ptr(),
            scratch.d_k.as_device_ptr(),
            layer.attn_q_norm.as_device_ptr(),
            layer.attn_k_norm.as_device_ptr(),
            scratch.d_pos.as_device_ptr(),
            0,
            m,
            cfg.n_heads,
            cfg.n_kv_heads,
            hd,
            layer.is_swa,
            cfg.rms_eps,
            cfg.rope_freq_base_swa,
            stream,
        )?;

        let ring_slots = if layer.is_swa {
            kv_pool.swa_ring_slots
        } else {
            0
        };
        let window = if layer.is_swa {
            kv_pool.swa_window
        } else {
            0
        };
        let n_splits = if layer.is_swa {
            swa_splits
        } else {
            full_splits
        };

        if let Some(slot) = single_slot {
            let kc_ptr = kv_pool.k_caches[slot][il].as_device_ptr();
            let vc_ptr = kv_pool.v_caches[slot][il].as_device_ptr();
            match kv_pool.kv_quant {
                MuseKvQuant::Q8_0 => {
                    ptx.kv_append_q8_0(
                        scratch.d_k.as_device_ptr(),
                        scratch.d_v.as_device_ptr(),
                        kc_ptr,
                        vc_ptr,
                        scratch.d_pos.as_device_ptr(),
                        0,
                        m,
                        cfg.n_kv_heads,
                        hd,
                        ring_slots,
                        stream,
                    )?;
                    ptx.gqa_attn_q8_0_mh8(
                        scratch.d_q.as_device_ptr(),
                        kc_ptr,
                        vc_ptr,
                        0,
                        0,
                        scratch.d_pos.as_device_ptr(),
                        0,
                        scratch.d_sdpa.as_device_ptr(),
                        scratch.d_part_m.as_device_ptr(),
                        scratch.d_part_l.as_device_ptr(),
                        scratch.d_part_o.as_device_ptr(),
                        m,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        hd,
                        window,
                        ring_slots,
                        n_splits,
                        stream,
                    )?;
                }
                MuseKvQuant::F16 => {
                    ptx.kv_append_f16(
                        scratch.d_k.as_device_ptr(),
                        scratch.d_v.as_device_ptr(),
                        kc_ptr,
                        vc_ptr,
                        scratch.d_pos.as_device_ptr(),
                        0,
                        m,
                        cfg.n_kv_heads,
                        hd,
                        ring_slots,
                        stream,
                    )?;
                    ptx.gqa_attn_f16_mh8(
                        scratch.d_q.as_device_ptr(),
                        kc_ptr,
                        vc_ptr,
                        0,
                        0,
                        scratch.d_pos.as_device_ptr(),
                        0,
                        scratch.d_sdpa.as_device_ptr(),
                        scratch.d_part_m.as_device_ptr(),
                        scratch.d_part_l.as_device_ptr(),
                        scratch.d_part_o.as_device_ptr(),
                        m,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        hd,
                        window,
                        ring_slots,
                        n_splits,
                        stream,
                    )?;
                }
            }
        } else {
            let ptr_off = (il * DECODE_BATCH_MAX * 8) as u64;
            let kp_ptr = scratch.d_k_ptrs.as_device_ptr() + ptr_off;
            let vp_ptr = scratch.d_v_ptrs.as_device_ptr() + ptr_off;
            match kv_pool.kv_quant {
                MuseKvQuant::Q8_0 => {
                    ptx.kv_append_q8_0_batched(
                        scratch.d_k.as_device_ptr(),
                        scratch.d_v.as_device_ptr(),
                        kp_ptr,
                        vp_ptr,
                        scratch.d_pos.as_device_ptr(),
                        m,
                        cfg.n_kv_heads,
                        hd,
                        ring_slots,
                        stream,
                    )?;
                    ptx.gqa_attn_q8_0_mh8(
                        scratch.d_q.as_device_ptr(),
                        0,
                        0,
                        kp_ptr,
                        vp_ptr,
                        scratch.d_pos.as_device_ptr(),
                        0,
                        scratch.d_sdpa.as_device_ptr(),
                        scratch.d_part_m.as_device_ptr(),
                        scratch.d_part_l.as_device_ptr(),
                        scratch.d_part_o.as_device_ptr(),
                        m,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        hd,
                        window,
                        ring_slots,
                        n_splits,
                        stream,
                    )?;
                }
                MuseKvQuant::F16 => {
                    ptx.kv_append_f16_batched(
                        scratch.d_k.as_device_ptr(),
                        scratch.d_v.as_device_ptr(),
                        kp_ptr,
                        vp_ptr,
                        scratch.d_pos.as_device_ptr(),
                        m,
                        cfg.n_kv_heads,
                        hd,
                        ring_slots,
                        stream,
                    )?;
                    ptx.gqa_attn_f16_mh8(
                        scratch.d_q.as_device_ptr(),
                        0,
                        0,
                        kp_ptr,
                        vp_ptr,
                        scratch.d_pos.as_device_ptr(),
                        0,
                        scratch.d_sdpa.as_device_ptr(),
                        scratch.d_part_m.as_device_ptr(),
                        scratch.d_part_l.as_device_ptr(),
                        scratch.d_part_o.as_device_ptr(),
                        m,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        hd,
                        window,
                        ring_slots,
                        n_splits,
                        stream,
                    )?;
                }
            }
        }

        let need_f32_wo = layer.attn_output.ty == GgmlType::F32
            || layer.attn_output.can_use_f16_tc(gemm, m)
            || (lora_active && layer.attn_output_lora.is_some());
        ptx.attn_gate_sigmoid_mul_q8_1(
            scratch.d_sdpa.as_device_ptr(),
            scratch.d_attn_gate.as_device_ptr(),
            if need_f32_wo {
                scratch.d_norm_f32.as_device_ptr()
            } else {
                0
            },
            0,
            scratch.d_x_q8.as_device_ptr(),
            m,
            qd,
            stream,
        )?;
        layer.attn_output.matmul_from_q8_1(
            ptx,
            gemm,
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            scratch.d_attn_out.as_device_ptr(),
            m,
            stream,
        )?;
        if lora_active {
            if let Some(ref lp) = layer.attn_output_lora {
                if let Some(pe) = prof {
                    if let Some(ev) = pe.lora_wo_start.get(il) {
                        ev.record(stream)?;
                    }
                }
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_norm_f32.as_device_ptr(),
                    d_lora_h_ptr,
                    scratch.d_attn_out.as_device_ptr(),
                    scratch.d_lora_scales.as_device_ptr(),
                    m,
                    0.0,
                    stream,
                )?;
                if let Some(pe) = prof {
                    if let Some(ev) = pe.lora_wo_end.get(il) {
                        ev.record(stream)?;
                    }
                }
            }
        }
        ptx.rmsnorm_res_add_f32(
            scratch.d_attn_out.as_device_ptr(),
            layer.post_attention_norm.as_device_ptr(),
            scratch.d_h.as_device_ptr(),
            0,
            m,
            d,
            cfg.post_norm_eps,
            stream,
        )?;
        if let Some(pe) = prof {
            if let Some(ev) = pe.attn_end.get(il) {
                ev.record(stream)?;
            }
            if let Some(ev) = pe.ffn_start.get(il) {
                ev.record(stream)?;
            }
        }

        ptx.rmsnorm_q8_1(
            scratch.d_h.as_device_ptr(),
            layer.ffn_norm.as_device_ptr(),
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            m,
            d,
            cfg.rms_eps,
            stream,
        )?;

        let ffn_gu_lora = lora_active
            && (layer.ffn_gate_lora.is_some() || layer.ffn_up_lora.is_some());
        let need_f32_down = layer.ffn_down.ty == GgmlType::F32
            || layer.ffn_down.can_use_f16_tc(gemm, m)
            || (lora_active && layer.ffn_down_lora.is_some());
        let can_ptxgen_swiglu = ptx.ptxgen_active()
            && !ffn_gu_lora
            && m <= 16
            && layer.ffn_gate.ty == GgmlType::Q4_K
            && layer.ffn_up.ty == GgmlType::Q4_K
            && d % 256 == 0
            && ff % 32 == 0;
        let can_fused_swiglu_mt = m <= 16
            && !ffn_gu_lora
            && layer.ffn_gate.ty == GgmlType::Q4_K
            && layer.ffn_up.ty == GgmlType::Q4_K
            && d % 256 == 0
            && ff % 32 == 0;
        let can_fused_swiglu_i8tc = gemm.use_int8_tc
            && !ffn_gu_lora
            && !(gemm.prefer_f16_tc_prefill && m >= 128 && layer.ffn_gate.can_use_f16_tc(gemm, m))
            && m >= 17
            && layer.ffn_gate.ty == GgmlType::Q4_K
            && layer.ffn_up.ty == GgmlType::Q4_K
            && d % 256 == 0
            && ff % 32 == 0;
        if can_ptxgen_swiglu {
            ptx.ptxgen_gate_up_swiglu_q8_q4_k(
                layer.ffn_gate.as_device_ptr(),
                layer.ffn_up.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                if need_f32_down {
                    scratch.d_ffn_mid_f32.as_device_ptr()
                } else {
                    0
                },
                scratch.d_ffn_mid_q8.as_device_ptr(),
                m,
                ff,
                d,
                stream,
            )?;
        } else if can_fused_swiglu_mt {
            ptx.gemv_q4_k_swiglu_q8_1_mt(
                layer.ffn_gate.as_device_ptr(),
                layer.ffn_up.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                if need_f32_down {
                    scratch.d_ffn_mid_f32.as_device_ptr()
                } else {
                    0
                },
                scratch.d_ffn_mid_q8.as_device_ptr(),
                m,
                ff,
                d,
                stream,
            )?;
        } else if can_fused_swiglu_i8tc {
            ptx.gemm_q4_k_swiglu_q8_1_i8tc(
                layer.ffn_gate.as_device_ptr(),
                layer.ffn_up.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                if need_f32_down {
                    scratch.d_ffn_mid_f32.as_device_ptr()
                } else {
                    0
                },
                scratch.d_ffn_mid_q8.as_device_ptr(),
                m,
                ff,
                d,
                stream,
            )?;
        } else {
            let ffn_f16_ready = gemm.prefer_f16_tc_prefill
                && m >= 128
                && layer.ffn_gate.can_use_f16_tc(gemm, m);
            if ffn_f16_ready {
                ptx.f32_to_f16(
                    scratch.d_norm_f32.as_device_ptr(),
                    gemm.d_x_f16,
                    (m.saturating_mul(d)) as u64,
                    stream,
                )?;
            }
            layer.ffn_gate.matmul_from_q8_1_ext(
                ptx,
                gemm,
                scratch.d_norm_f32.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                scratch.d_ffn_gate.as_device_ptr(),
                m,
                ffn_f16_ready,
                stream,
            )?;
            layer.ffn_up.matmul_from_q8_1_ext(
                ptx,
                gemm,
                scratch.d_norm_f32.as_device_ptr(),
                scratch.d_x_q8.as_device_ptr(),
                scratch.d_ffn_up.as_device_ptr(),
                m,
                ffn_f16_ready,
                stream,
            )?;
            if ffn_gu_lora {
                if let Some(pe) = prof {
                    if let Some(ev) = pe.lora_gu_start.get(il) {
                        ev.record(stream)?;
                    }
                }
                let ls_ptr = scratch.d_lora_scales.as_device_ptr();
                if let Some(ref lp) = layer.ffn_gate_lora {
                    lp.apply_f32_2stage(
                        ptx,
                        scratch.d_norm_f32.as_device_ptr(),
                        d_lora_h_ptr,
                        scratch.d_ffn_gate.as_device_ptr(),
                        ls_ptr,
                        m,
                        0.0,
                        stream,
                    )?;
                }
                if let Some(ref lp) = layer.ffn_up_lora {
                    lp.apply_f32_2stage(
                        ptx,
                        scratch.d_norm_f32.as_device_ptr(),
                        d_lora_h_ptr,
                        scratch.d_ffn_up.as_device_ptr(),
                        ls_ptr,
                        m,
                        0.0,
                        stream,
                    )?;
                }
                if let Some(pe) = prof {
                    if let Some(ev) = pe.lora_gu_end.get(il) {
                        ev.record(stream)?;
                    }
                }
            }
            ptx.swiglu_q8_1(
                scratch.d_ffn_gate.as_device_ptr(),
                scratch.d_ffn_up.as_device_ptr(),
                if need_f32_down {
                    scratch.d_ffn_mid_f32.as_device_ptr()
                } else {
                    0
                },
                scratch.d_ffn_mid_q8.as_device_ptr(),
                m,
                ff,
                stream,
            )?;
        }

        layer.ffn_down.matmul_from_q8_1(
            ptx,
            gemm,
            scratch.d_ffn_mid_f32.as_device_ptr(),
            scratch.d_ffn_mid_q8.as_device_ptr(),
            scratch.d_attn_out.as_device_ptr(),
            m,
            stream,
        )?;
        if lora_active {
            if let Some(ref lp) = layer.ffn_down_lora {
                if let Some(pe) = prof {
                    if let Some(ev) = pe.lora_down_start.get(il) {
                        ev.record(stream)?;
                    }
                }
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_ffn_mid_f32.as_device_ptr(),
                    d_lora_h_ptr,
                    scratch.d_attn_out.as_device_ptr(),
                    scratch.d_lora_scales.as_device_ptr(),
                    m,
                    0.0,
                    stream,
                )?;
                if let Some(pe) = prof {
                    if let Some(ev) = pe.lora_down_end.get(il) {
                        ev.record(stream)?;
                    }
                }
            }
        }
        ptx.rmsnorm_res_add_f32(
            scratch.d_attn_out.as_device_ptr(),
            layer.post_ffw_norm.as_device_ptr(),
            scratch.d_h.as_device_ptr(),
            0,
            m,
            d,
            cfg.post_norm_eps,
            stream,
        )?;
        if let Some(op) = ortho_ptx {
            if let Some(Some(proj_layer)) = weights.ortho_proj_layers.get(il) {
                op.apply_layer_f32(
                    scratch.d_h.as_device_ptr(),
                    proj_layer,
                    scratch.d_proj_scales.as_device_ptr(),
                    m,
                    1,
                    weights.ortho_proj_mode.is_half_space(),
                    stream,
                )?;
            }
        }
        if let Some(pe) = prof {
            if let Some(ev) = pe.ffn_end.get(il) {
                ev.record(stream)?;
            }
        }
    }
    let _ = kvd;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_head_on_stream(
    ptx: &MusePtx,
    weights: &MuseGpuWeights,
    scratch: &MuseGpuScratch,
    cfg: &MuseConfig,
    gemm: &MuseGemmCtx<'_>,
    h_in: CUdeviceptr,
    n_rows: usize,
    head_mode: MuseHeadMode,
    stream: &CudaStream,
) -> Result<(), String> {
    if n_rows == 0 {
        return Ok(());
    }
    let d = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    ptx.rmsnorm_q8_1(
        h_in,
        weights.output_norm.as_device_ptr(),
        scratch.d_norm_f32.as_device_ptr(),
        scratch.d_x_q8.as_device_ptr(),
        n_rows,
        d,
        cfg.rms_eps,
        stream,
    )?;
    weights.output.matmul_from_q8_1(
        ptx,
        gemm,
        scratch.d_norm_f32.as_device_ptr(),
        scratch.d_x_q8.as_device_ptr(),
        scratch.d_logits.as_device_ptr(),
        n_rows,
        stream,
    )?;
    ptx.logit_scale_softcap_f32(
        scratch.d_logits.as_device_ptr(),
        (n_rows as u64).saturating_mul(vocab as u64),
        cfg.logit_scale,
        cfg.final_logit_softcapping,
        stream,
    )?;
    let d_inv_temps_ptr = if matches!(head_mode, MuseHeadMode::CompactTopK64 | MuseHeadMode::Hist1024) {
        scratch.d_inv_temps.as_device_ptr()
    } else {
        0
    };
    ptx.argmax_prob_logits_inv_t(
        scratch.d_logits.as_device_ptr(),
        d_inv_temps_ptr,
        scratch.d_argmax_part_val.as_device_ptr(),
        scratch.d_argmax_part_idx.as_device_ptr(),
        scratch.d_argmax_part_sum.as_device_ptr(),
        scratch.d_argmax_tok_ptr(),
        scratch.d_argmax_val_ptr(),
        scratch.d_argmax_prob_ptr(),
        n_rows,
        vocab,
        ARGMAX_PART_BLOCKS,
        stream,
    )?;
    if head_mode == MuseHeadMode::CompactTopK64 {
        ptx.logits_topk(
            scratch.d_logits.as_device_ptr(),
            scratch.d_topk_part_val.as_device_ptr(),
            scratch.d_topk_part_idx.as_device_ptr(),
            scratch.d_topk_out_val_ptr(),
            scratch.d_topk_out_idx_ptr(),
            n_rows,
            vocab,
            MUSE_LOGITS_TOPK_MAX,
            LOGITS_TOPK_BLOCKS,
            stream,
        )?;
    } else if head_mode == MuseHeadMode::Hist1024 {
        ptx.logits_hist1024(
            scratch.d_logits.as_device_ptr(),
            scratch.d_inv_temps.as_device_ptr(),
            scratch.d_hist_top_ps.as_device_ptr(),
            scratch.d_hist_top_ks.as_device_ptr(),
            0.0,
            1.0,
            0,
            scratch.d_hist_part_max.as_device_ptr(),
            scratch.d_hist_part_sum.as_device_ptr(),
            scratch.d_hist_part_best_id.as_device_ptr(),
            scratch.d_hist_out.as_device_ptr(),
            n_rows,
            vocab,
            MUSE_HIST1024_PARTS,
            stream,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn readback_head_outputs(
    scratch: &mut MuseGpuScratch,
    n_rows: usize,
    vocab: usize,
    head_mode: MuseHeadMode,
    inv_temps: &[f32],
    download_full_for_ckpt: bool,
    stream: &CudaStream,
) -> Result<(Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<MuseCompactLogitRow>), String> {
    if n_rows == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    }
    let copy_bytes = if head_mode == MuseHeadMode::CompactTopK64 {
        HEAD_OUT_TOTAL_BYTES
    } else {
        HEAD_OUT_ARGMAX_BYTES
    };
    scratch.d_head_out.download_at_async(
        0,
        &mut scratch.h_head_out_pinned.as_mut_slice()[..copy_bytes],
        stream,
    )?;
    if head_mode == MuseHeadMode::Hist1024 {
        let hist_bytes = n_rows.saturating_mul(core::mem::size_of::<MuseHist1024Wire>());
        scratch.d_hist_out.download_at_async(
            0,
            &mut scratch.h_hist_out_pinned.as_mut_slice()[..hist_bytes],
            stream,
        )?;
    }

    let need_full = head_mode == MuseHeadMode::FullLogits || download_full_for_ckpt;
    let mut full_logits = if need_full {
        let mut lv = vec![0.0f32; n_rows.saturating_mul(vocab)];
        scratch.d_logits.download_async(&mut lv, stream)?;
        lv
    } else {
        Vec::new()
    };

    stream.synchronize()?;
    let raw = scratch.h_head_out_pinned.as_slice();
    let mut am_tok = Vec::with_capacity(n_rows);
    let mut am_val = Vec::with_capacity(n_rows);
    let mut am_prob = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        am_tok.push(read_i32_le(raw, HEAD_OUT_TOK_OFF + r * 4));
        am_val.push(read_f32_le(raw, HEAD_OUT_VAL_OFF + r * 4));
        am_prob.push(read_f32_le(raw, HEAD_OUT_PROB_OFF + r * 4));
    }

    let mut compact_rows = Vec::new();
    match head_mode {
        MuseHeadMode::CompactTopK64 => {
            let k = MUSE_LOGITS_TOPK_MAX;
            compact_rows.reserve(n_rows);
            for r in 0..n_rows {
                let mut pairs = Vec::with_capacity(k);
                let row_off = r * k * 4;
                for j in 0..k {
                    let elem_off = row_off + j * 4;
                    let id = read_i32_le(raw, HEAD_OUT_TOPK_IDX_OFF + elem_off);
                    let val = read_f32_le(raw, HEAD_OUT_TOPK_VAL_OFF + elem_off);
                    if id >= 0 && (id as usize) < vocab && val.is_finite() {
                        pairs.push((id as usize, val));
                    }
                }
                if pairs.is_empty() {
                    let tok = am_tok[r].max(0) as usize;
                    pairs.push((tok.min(vocab.saturating_sub(1)), am_val[r]));
                }
                let inv_t = inv_temps.get(r).copied().unwrap_or(0.0);
                let sum_exp_all = if inv_t > 0.0
                    && am_prob[r].is_finite()
                    && am_prob[r] > 0.0
                {
                    1.0 / (am_prob[r] as f64)
                } else {
                    0.0
                };
                compact_rows.push(MuseCompactLogitRow { pairs, sum_exp_all });
            }
        }
        MuseHeadMode::Hist1024 => {
            compact_rows.reserve(n_rows);
            // SAFETY: h_hist_out_pinned is page-aligned (4 KiB >= 16 B) and stream.synchronize() completed DMA of n_rows MuseHist1024Wire entries.
            let wires = unsafe {
                core::slice::from_raw_parts(
                    scratch.h_hist_out_pinned.as_ptr() as *const MuseHist1024Wire,
                    n_rows,
                )
            };
            for w in wires {
                if let Some((pairs, sum_exp_all)) = w.to_pairs_and_z(vocab) {
                    compact_rows.push(MuseCompactLogitRow { pairs, sum_exp_all });
                } else {
                    compact_rows.push(MuseCompactLogitRow {
                        pairs: Vec::new(),
                        sum_exp_all: 0.0,
                    });
                }
            }
        }
        MuseHeadMode::ArgmaxOnly => {
            compact_rows.reserve(n_rows);
            for r in 0..n_rows {
                let tok = am_tok[r].max(0) as usize;
                compact_rows.push(MuseCompactLogitRow {
                    pairs: vec![(tok.min(vocab.saturating_sub(1)), am_val[r])],
                    sum_exp_all: 0.0,
                });
            }
        }
        MuseHeadMode::FullLogits => {}
    }
    if head_mode != MuseHeadMode::FullLogits && !download_full_for_ckpt {
        full_logits.clear();
    }
    Ok((am_tok, am_val, am_prob, full_logits, compact_rows))
}

fn download_f32_slice(
    buf: &CudaBuffer,
    count: usize,
    stream: &CudaStream,
) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; count];
    buf.download_async(&mut out, stream)?;
    stream.synchronize()?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_target_layers_with_checkpoints(
    ptx: &MusePtx,
    ortho_ptx: Option<&OrthoProjPtx>,
    lora_active: bool,
    weights: &MuseGpuWeights,
    kv_pool: &MuseGpuKvPool,
    scratch: &MuseGpuScratch,
    cfg: &MuseConfig,
    gemm: &MuseGemmCtx<'_>,
    m: usize,
    slot: usize,
    tap_layers: &[usize],
    stream: &CudaStream,
    checkpoints: &mut BTreeMap<String, Vec<f32>>,
    mut extract_last_tok: Option<&mut Vec<Vec<f32>>>,
) -> Result<(), String> {
    let d = cfg.hidden_size;
    let qd = cfg.q_dim();
    let hd = cfg.head_dim;
    let ff = cfg.ffn_size;
    let n_taps = tap_layers.len();
    let d_taps_ptr = scratch.d_taps.as_ref().map(|b| b.as_device_ptr()).unwrap_or(0);

    ptx.rmsnorm_f32(
        scratch.d_h.as_device_ptr(),
        0,
        scratch.d_h.as_device_ptr(),
        m,
        d,
        cfg.rms_eps,
        stream,
    )?;
    if extract_last_tok.is_none() {
        checkpoints.insert(
            "embd_norm".to_string(),
            download_f32_slice(&scratch.d_h, m * d, stream)?,
        );
    }

    for (il, layer) in weights.layers.iter().enumerate() {
        if d_taps_ptr != 0 && n_taps > 0 {
            for (tap_idx, &tl) in tap_layers.iter().enumerate() {
                if tl == il {
                    ptx.dflash2_tap_copy_f32(
                        scratch.d_h.as_device_ptr(),
                        d_taps_ptr,
                        m,
                        d,
                        n_taps,
                        tap_idx,
                        stream,
                    )?;
                }
            }
        }

        ptx.rmsnorm_q8_1(
            scratch.d_h.as_device_ptr(),
            layer.attn_norm.as_device_ptr(),
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            m,
            d,
            cfg.rms_eps,
            stream,
        )?;
        if il == 0 {
            checkpoints.insert(
                "attn_norm-0".to_string(),
                download_f32_slice(&scratch.d_norm_f32, m * d, stream)?,
            );
        }

        let qkv_f16_ready = gemm.prefer_f16_tc_prefill
            && m >= 128
            && layer.attn_q.can_use_f16_tc(gemm, m);
        if qkv_f16_ready {
            ptx.f32_to_f16(
                scratch.d_norm_f32.as_device_ptr(),
                gemm.d_x_f16,
                (m.saturating_mul(d)) as u64,
                stream,
            )?;
        }
        layer.attn_q.matmul_from_q8_1_ext(
            ptx,
            gemm,
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            scratch.d_q.as_device_ptr(),
            m,
            qkv_f16_ready,
            stream,
        )?;
        layer.attn_k.matmul_from_q8_1_ext(
            ptx,
            gemm,
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            scratch.d_k.as_device_ptr(),
            m,
            qkv_f16_ready,
            stream,
        )?;
        layer.attn_v.matmul_from_q8_1_ext(
            ptx,
            gemm,
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            scratch.d_v.as_device_ptr(),
            m,
            qkv_f16_ready,
            stream,
        )?;
        layer.attn_gate.matmul_from_q8_1_ext(
            ptx,
            gemm,
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            scratch.d_attn_gate.as_device_ptr(),
            m,
            qkv_f16_ready,
            stream,
        )?;
        if lora_active {
            let ls_ptr = scratch.d_lora_scales.as_device_ptr();
            let lh_ptr = scratch.d_lora_h.as_device_ptr();
            if let Some(ref lp) = layer.attn_q_lora {
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_norm_f32.as_device_ptr(),
                    lh_ptr,
                    scratch.d_q.as_device_ptr(),
                    ls_ptr,
                    m,
                    0.0,
                    stream,
                )?;
            }
            if let Some(ref lp) = layer.attn_k_lora {
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_norm_f32.as_device_ptr(),
                    lh_ptr,
                    scratch.d_k.as_device_ptr(),
                    ls_ptr,
                    m,
                    0.0,
                    stream,
                )?;
            }
            if let Some(ref lp) = layer.attn_v_lora {
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_norm_f32.as_device_ptr(),
                    lh_ptr,
                    scratch.d_v.as_device_ptr(),
                    ls_ptr,
                    m,
                    0.0,
                    stream,
                )?;
            }
            if let Some(ref lp) = layer.attn_gate_lora {
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_norm_f32.as_device_ptr(),
                    lh_ptr,
                    scratch.d_attn_gate.as_device_ptr(),
                    ls_ptr,
                    m,
                    0.0,
                    stream,
                )?;
            }
        }

        if il == 0 {
            ptx.copy_f32_bulk(
                scratch.d_q.as_device_ptr(),
                scratch.d_ckpt_tmp.as_device_ptr(),
                (m * qd) as u64,
                stream,
            )?;
            ptx.qk_norm_rope_norm_f32(
                scratch.d_ckpt_tmp.as_device_ptr(),
                scratch.d_k.as_device_ptr(),
                layer.attn_q_norm.as_device_ptr(),
                layer.attn_k_norm.as_device_ptr(),
                scratch.d_pos.as_device_ptr(),
                0,
                m,
                cfg.n_heads,
                0,
                hd,
                false,
                cfg.rms_eps,
                cfg.rope_freq_base_swa,
                stream,
            )?;
            checkpoints.insert(
                "Qcur_normed-0".to_string(),
                download_f32_slice(&scratch.d_ckpt_tmp, m * qd, stream)?,
            );
        }

        ptx.qk_norm_rope_norm_f32(
            scratch.d_q.as_device_ptr(),
            scratch.d_k.as_device_ptr(),
            layer.attn_q_norm.as_device_ptr(),
            layer.attn_k_norm.as_device_ptr(),
            scratch.d_pos.as_device_ptr(),
            0,
            m,
            cfg.n_heads,
            cfg.n_kv_heads,
            hd,
            layer.is_swa,
            cfg.rms_eps,
            cfg.rope_freq_base_swa,
            stream,
        )?;
        if il == 0 && layer.is_swa {
            checkpoints.insert(
                "Qcur_rope-0".to_string(),
                download_f32_slice(&scratch.d_q, m * qd, stream)?,
            );
        }

        let ring_slots = if layer.is_swa {
            kv_pool.swa_ring_slots
        } else {
            0
        };
        let window = if layer.is_swa {
            kv_pool.swa_window
        } else {
            0
        };
        let kc_ptr = kv_pool.k_caches[slot][il].as_device_ptr();
        let vc_ptr = kv_pool.v_caches[slot][il].as_device_ptr();
        match kv_pool.kv_quant {
            MuseKvQuant::Q8_0 => {
                ptx.kv_append_q8_0(
                    scratch.d_k.as_device_ptr(),
                    scratch.d_v.as_device_ptr(),
                    kc_ptr,
                    vc_ptr,
                    scratch.d_pos.as_device_ptr(),
                    0,
                    m,
                    cfg.n_kv_heads,
                    hd,
                    ring_slots,
                    stream,
                )?;
                ptx.gqa_attn_q8_0_mh8(
                    scratch.d_q.as_device_ptr(),
                    kc_ptr,
                    vc_ptr,
                    0,
                    0,
                    scratch.d_pos.as_device_ptr(),
                    0,
                    scratch.d_sdpa.as_device_ptr(),
                    scratch.d_part_m.as_device_ptr(),
                    scratch.d_part_l.as_device_ptr(),
                    scratch.d_part_o.as_device_ptr(),
                    m,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    window,
                    ring_slots,
                    1,
                    stream,
                )?;
            }
            MuseKvQuant::F16 => {
                ptx.kv_append_f16(
                    scratch.d_k.as_device_ptr(),
                    scratch.d_v.as_device_ptr(),
                    kc_ptr,
                    vc_ptr,
                    scratch.d_pos.as_device_ptr(),
                    0,
                    m,
                    cfg.n_kv_heads,
                    hd,
                    ring_slots,
                    stream,
                )?;
                ptx.gqa_attn_f16_mh8(
                    scratch.d_q.as_device_ptr(),
                    kc_ptr,
                    vc_ptr,
                    0,
                    0,
                    scratch.d_pos.as_device_ptr(),
                    0,
                    scratch.d_sdpa.as_device_ptr(),
                    scratch.d_part_m.as_device_ptr(),
                    scratch.d_part_l.as_device_ptr(),
                    scratch.d_part_o.as_device_ptr(),
                    m,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    window,
                    ring_slots,
                    1,
                    stream,
                )?;
            }
        }

        let need_f32_wo = layer.attn_output.ty == GgmlType::F32
            || layer.attn_output.can_use_f16_tc(gemm, m)
            || (lora_active && layer.attn_output_lora.is_some());
        ptx.attn_gate_sigmoid_mul_q8_1(
            scratch.d_sdpa.as_device_ptr(),
            scratch.d_attn_gate.as_device_ptr(),
            if need_f32_wo {
                scratch.d_norm_f32.as_device_ptr()
            } else {
                0
            },
            if il == 0 {
                scratch.d_ckpt_tmp.as_device_ptr()
            } else {
                0
            },
            scratch.d_x_q8.as_device_ptr(),
            m,
            qd,
            stream,
        )?;
        if il == 0 {
            checkpoints.insert(
                "attn_gate_sig-0".to_string(),
                download_f32_slice(&scratch.d_ckpt_tmp, m * qd, stream)?,
            );
        }

        layer.attn_output.matmul_from_q8_1(
            ptx,
            gemm,
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            scratch.d_attn_out.as_device_ptr(),
            m,
            stream,
        )?;
        if lora_active {
            if let Some(ref lp) = layer.attn_output_lora {
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_norm_f32.as_device_ptr(),
                    scratch.d_lora_h.as_device_ptr(),
                    scratch.d_attn_out.as_device_ptr(),
                    scratch.d_lora_scales.as_device_ptr(),
                    m,
                    0.0,
                    stream,
                )?;
            }
        }
        ptx.rmsnorm_res_add_f32(
            scratch.d_attn_out.as_device_ptr(),
            layer.post_attention_norm.as_device_ptr(),
            scratch.d_h.as_device_ptr(),
            if il == 0 {
                scratch.d_ckpt_tmp.as_device_ptr()
            } else {
                0
            },
            m,
            d,
            cfg.post_norm_eps,
            stream,
        )?;
        if il == 0 {
            checkpoints.insert(
                "attn_post_norm-0".to_string(),
                download_f32_slice(&scratch.d_ckpt_tmp, m * d, stream)?,
            );
        }

        ptx.rmsnorm_q8_1(
            scratch.d_h.as_device_ptr(),
            layer.ffn_norm.as_device_ptr(),
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            m,
            d,
            cfg.rms_eps,
            stream,
        )?;

        let need_f32_down = layer.ffn_down.ty == GgmlType::F32
            || layer.ffn_down.can_use_f16_tc(gemm, m)
            || (lora_active && layer.ffn_down_lora.is_some());
        layer.ffn_gate.matmul_from_q8_1(
            ptx,
            gemm,
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            scratch.d_ffn_gate.as_device_ptr(),
            m,
            stream,
        )?;
        layer.ffn_up.matmul_from_q8_1(
            ptx,
            gemm,
            scratch.d_norm_f32.as_device_ptr(),
            scratch.d_x_q8.as_device_ptr(),
            scratch.d_ffn_up.as_device_ptr(),
            m,
            stream,
        )?;
        if lora_active {
            let ls_ptr = scratch.d_lora_scales.as_device_ptr();
            let lh_ptr = scratch.d_lora_h.as_device_ptr();
            if let Some(ref lp) = layer.ffn_gate_lora {
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_norm_f32.as_device_ptr(),
                    lh_ptr,
                    scratch.d_ffn_gate.as_device_ptr(),
                    ls_ptr,
                    m,
                    0.0,
                    stream,
                )?;
            }
            if let Some(ref lp) = layer.ffn_up_lora {
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_norm_f32.as_device_ptr(),
                    lh_ptr,
                    scratch.d_ffn_up.as_device_ptr(),
                    ls_ptr,
                    m,
                    0.0,
                    stream,
                )?;
            }
        }
        ptx.swiglu_q8_1(
            scratch.d_ffn_gate.as_device_ptr(),
            scratch.d_ffn_up.as_device_ptr(),
            if need_f32_down {
                scratch.d_ffn_mid_f32.as_device_ptr()
            } else {
                0
            },
            scratch.d_ffn_mid_q8.as_device_ptr(),
            m,
            ff,
            stream,
        )?;
        layer.ffn_down.matmul_from_q8_1(
            ptx,
            gemm,
            scratch.d_ffn_mid_f32.as_device_ptr(),
            scratch.d_ffn_mid_q8.as_device_ptr(),
            scratch.d_attn_out.as_device_ptr(),
            m,
            stream,
        )?;
        if lora_active {
            if let Some(ref lp) = layer.ffn_down_lora {
                lp.apply_f32_2stage(
                    ptx,
                    scratch.d_ffn_mid_f32.as_device_ptr(),
                    scratch.d_lora_h.as_device_ptr(),
                    scratch.d_attn_out.as_device_ptr(),
                    scratch.d_lora_scales.as_device_ptr(),
                    m,
                    0.0,
                    stream,
                )?;
            }
        }
        ptx.rmsnorm_res_add_f32(
            scratch.d_attn_out.as_device_ptr(),
            layer.post_ffw_norm.as_device_ptr(),
            scratch.d_h.as_device_ptr(),
            if il == 0 {
                scratch.d_ckpt_tmp.as_device_ptr()
            } else {
                0
            },
            m,
            d,
            cfg.post_norm_eps,
            stream,
        )?;
        if let Some(op) = ortho_ptx {
            if let Some(Some(proj_layer)) = weights.ortho_proj_layers.get(il) {
                op.apply_layer_f32(
                    scratch.d_h.as_device_ptr(),
                    proj_layer,
                    scratch.d_proj_scales.as_device_ptr(),
                    m,
                    1,
                    weights.ortho_proj_mode.is_half_space(),
                    stream,
                )?;
            }
        }
        if let Some(ref mut out_res) = extract_last_tok {
            let mut row = vec![0.0f32; d];
            let byte_off = (m - 1).saturating_mul(d).saturating_mul(4);
            scratch.d_h.download_at_async(byte_off, &mut row, stream)?;
            stream.synchronize()?;
            out_res.push(row);
        }
        if il == 0 && extract_last_tok.is_none() {
            checkpoints.insert(
                "ffn_post_norm-0".to_string(),
                download_f32_slice(&scratch.d_ckpt_tmp, m * d, stream)?,
            );
        }
        if extract_last_tok.is_none()
            && (CHECKPOINT_L_OUT_LAYERS.contains(&il) || il + 1 == weights.layers.len())
        {
            checkpoints.insert(
                format!("l_out-{il}"),
                download_f32_slice(&scratch.d_h, m * d, stream)?,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_inject_from_taps_gpu(
    ptx: &MusePtx,
    df_weights: &DFlash2GpuWeights,
    kv_pool: &mut MuseGpuKvPool,
    scratch: &MuseGpuScratch,
    graphs: &mut MuseDecodeGraphs,
    cublas: Option<&CublasHandle>,
    use_int8_tc: bool,
    slot: usize,
    positions: &[i32],
    stream: &CudaStream,
) -> Result<(), String> {
    if positions.is_empty() {
        return Ok(());
    }
    if slot >= kv_pool.max_slots || kv_pool.df_n_layers == 0 {
        return Err(format!("dflash2_inject invalid slot={slot}"));
    }
    let df_cfg = &df_weights.cfg;
    let d = df_cfg.hidden_size;
    let n_taps = df_cfg.target_layers.len();
    let fc_in = n_taps
        .checked_mul(d)
        .ok_or_else(|| "dflash2 fc_in overflow".to_string())?;
    let nkv = df_cfg.n_kv_heads;
    let hd = df_cfg.head_dim;
    let ring_slots = kv_pool.df_ring_slots;

    let d_taps = scratch
        .d_taps
        .as_ref()
        .ok_or_else(|| "missing d_taps scratch".to_string())?;
    let d_taps_q8 = scratch
        .d_taps_q8
        .as_ref()
        .ok_or_else(|| "missing d_taps_q8 scratch".to_string())?;
    let d_df_h = scratch
        .d_df_h
        .as_ref()
        .ok_or_else(|| "missing d_df_h scratch".to_string())?;
    let d_df_norm_f32 = scratch
        .d_df_norm_f32
        .as_ref()
        .ok_or_else(|| "missing d_df_norm_f32 scratch".to_string())?;
    let d_df_norm_q8 = scratch
        .d_df_norm_q8
        .as_ref()
        .ok_or_else(|| "missing d_df_norm_q8 scratch".to_string())?;
    let d_df_k = scratch
        .d_df_k
        .as_ref()
        .ok_or_else(|| "missing d_df_k scratch".to_string())?;
    let d_df_v = scratch
        .d_df_v
        .as_ref()
        .ok_or_else(|| "missing d_df_v scratch".to_string())?;
    let d_df_pos = scratch
        .d_df_pos
        .as_ref()
        .ok_or_else(|| "missing d_df_pos scratch".to_string())?;

    let n_total = positions.len();
    let can_graph = n_total <= MUSE_DFLASH2_BLOCK_MAX && graphs.is_enabled();
    let gemm = MuseGemmCtx {
        cublas,
        d_x_f16: scratch.d_x_f16.as_device_ptr(),
        d_w_f16: scratch.d_w_f16.as_device_ptr(),
        w_f16_max_elems: scratch.w_f16_max_elems,
        x_f16_max_elems: scratch.x_f16_max_elems,
        use_int8_tc,
        prefer_f16_tc_prefill: false,
        allow_cublas: !can_graph,
    };

    if can_graph {
        d_df_pos.upload_async(positions, stream)?;
        let key = MuseGraphKey::DFlash2Inject {
            slot: slot as u16,
            m: n_total as u16,
        };
        let df_k_ptrs: Vec<CUdeviceptr> = kv_pool.df_k_caches[slot]
            .iter()
            .map(CudaBuffer::as_device_ptr)
            .collect();
        let df_v_ptrs: Vec<CUdeviceptr> = kv_pool.df_v_caches[slot]
            .iter()
            .map(CudaBuffer::as_device_ptr)
            .collect();
        graphs.run_or_capture(key, stream, |s| {
            ptx.quantize_q8_1(
                d_taps.as_device_ptr(),
                d_taps_q8.as_device_ptr(),
                n_total,
                fc_in,
                s,
            )?;
            df_weights.fc.matmul_from_q8_1(
                ptx,
                &gemm,
                d_taps.as_device_ptr(),
                d_taps_q8.as_device_ptr(),
                d_df_h.as_device_ptr(),
                n_total,
                s,
            )?;
            ptx.rmsnorm_q8_1(
                d_df_h.as_device_ptr(),
                df_weights.enc_output_norm.as_device_ptr(),
                d_df_norm_f32.as_device_ptr(),
                d_df_norm_q8.as_device_ptr(),
                n_total,
                d,
                df_cfg.rms_eps,
                s,
            )?;
            for (il, layer) in df_weights.layers.iter().enumerate() {
                layer.attn_k.matmul_from_q8_1(
                    ptx,
                    &gemm,
                    d_df_norm_f32.as_device_ptr(),
                    d_df_norm_q8.as_device_ptr(),
                    d_df_k.as_device_ptr(),
                    n_total,
                    s,
                )?;
                layer.attn_v.matmul_from_q8_1(
                    ptx,
                    &gemm,
                    d_df_norm_f32.as_device_ptr(),
                    d_df_norm_q8.as_device_ptr(),
                    d_df_v.as_device_ptr(),
                    n_total,
                    s,
                )?;
                ptx.dflash2_ctx_kv_write_f16(
                    d_df_k.as_device_ptr(),
                    d_df_v.as_device_ptr(),
                    layer.attn_k_norm.as_device_ptr(),
                    d_df_pos.as_device_ptr(),
                    0,
                    df_k_ptrs[il],
                    df_v_ptrs[il],
                    n_total,
                    nkv,
                    hd,
                    ring_slots,
                    df_cfg.rms_eps,
                    df_cfg.rope_freq_base,
                    s,
                )?;
            }
            Ok(())
        })?;
    } else {
        let mut off = 0usize;
        while off < n_total {
            let chunk = (n_total - off).min(DFLASH2_INJECT_CHUNK);
            d_df_pos.upload_async(&positions[off..off + chunk], stream)?;
            let taps_ptr = d_taps.as_device_ptr() + (off * fc_in * 4) as u64;
            ptx.quantize_q8_1(taps_ptr, d_taps_q8.as_device_ptr(), chunk, fc_in, stream)?;
            df_weights.fc.matmul_from_q8_1(
                ptx,
                &gemm,
                taps_ptr,
                d_taps_q8.as_device_ptr(),
                d_df_h.as_device_ptr(),
                chunk,
                stream,
            )?;
            ptx.rmsnorm_q8_1(
                d_df_h.as_device_ptr(),
                df_weights.enc_output_norm.as_device_ptr(),
                d_df_norm_f32.as_device_ptr(),
                d_df_norm_q8.as_device_ptr(),
                chunk,
                d,
                df_cfg.rms_eps,
                stream,
            )?;
            for (il, layer) in df_weights.layers.iter().enumerate() {
                layer.attn_k.matmul_from_q8_1(
                    ptx,
                    &gemm,
                    d_df_norm_f32.as_device_ptr(),
                    d_df_norm_q8.as_device_ptr(),
                    d_df_k.as_device_ptr(),
                    chunk,
                    stream,
                )?;
                layer.attn_v.matmul_from_q8_1(
                    ptx,
                    &gemm,
                    d_df_norm_f32.as_device_ptr(),
                    d_df_norm_q8.as_device_ptr(),
                    d_df_v.as_device_ptr(),
                    chunk,
                    stream,
                )?;
                ptx.dflash2_ctx_kv_write_f16(
                    d_df_k.as_device_ptr(),
                    d_df_v.as_device_ptr(),
                    layer.attn_k_norm.as_device_ptr(),
                    d_df_pos.as_device_ptr(),
                    0,
                    kv_pool.df_k_caches[slot][il].as_device_ptr(),
                    kv_pool.df_v_caches[slot][il].as_device_ptr(),
                    chunk,
                    nkv,
                    hd,
                    ring_slots,
                    df_cfg.rms_eps,
                    df_cfg.rope_freq_base,
                    stream,
                )?;
            }
            off += chunk;
        }
    }

    if let Some(&last_pos) = positions.last() {
        if last_pos >= 0 {
            let next_len = (last_pos as usize).saturating_add(1);
            if next_len > kv_pool.slot_df_lens[slot] {
                kv_pool.slot_df_lens[slot] = next_len;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_draft_gpu(
    ptx: &MusePtx,
    target_weights: &MuseGpuWeights,
    df_weights: &DFlash2GpuWeights,
    kv_pool: &MuseGpuKvPool,
    scratch: &mut MuseGpuScratch,
    graphs: &mut MuseDecodeGraphs,
    cublas: Option<&CublasHandle>,
    use_int8_tc: bool,
    slot: usize,
    anchor_tok: i32,
    use_device_argmax_anchor: bool,
    start_pos: usize,
    n_draft: usize,
    stream: &CudaStream,
) -> Result<MuseDFlash2DraftGpuOutput, String> {
    let df_cfg = &df_weights.cfg;
    if n_draft == 0 {
        return Ok(MuseDFlash2DraftGpuOutput {
            draft_tokens: Vec::new(),
            top1_tokens: Vec::new(),
            probs: Vec::new(),
            draft_us: 0,
        });
    }
    if slot >= kv_pool.max_slots || kv_pool.df_n_layers == 0 {
        return Err(format!("dflash2_draft_gpu invalid slot={slot}"));
    }
    if df_weights.pred_cb_dtype != df_weights.succ_cb_dtype {
        return Err(format!(
            "dflash2 codebook dtype mismatch: pred={} succ={}",
            df_weights.pred_cb_dtype, df_weights.succ_cb_dtype
        ));
    }

    let draft_rows = n_draft.min(df_cfg.max_draft_tokens()).min(MUSE_DFLASH2_BLOCK_MAX - 1);
    let block_size = draft_rows + 1;
    let d = df_cfg.hidden_size;
    let qd = df_cfg.q_dim();
    let nh = df_cfg.n_heads;
    let nkv = df_cfg.n_kv_heads;
    let hd = df_cfg.head_dim;
    let ff = df_cfg.ffn_size;
    let ks = df_cfg.conv_kernel_size;
    let gs = df_cfg.conv_group_size;
    let rank = df_cfg.selector_rank;
    let k_sel = df_cfg.selector_top_k.min(MUSE_DFLASH2_TOPK_MAX);
    let vocab = df_cfg.vocab_size;
    let ring_slots = kv_pool.df_ring_slots;
    let window = kv_pool.df_window;

    let d_df_h = scratch
        .d_df_h
        .as_ref()
        .ok_or_else(|| "missing d_df_h scratch".to_string())?
        .as_device_ptr();
    let d_df_norm_f32 = scratch
        .d_df_norm_f32
        .as_ref()
        .ok_or_else(|| "missing d_df_norm_f32 scratch".to_string())?
        .as_device_ptr();
    let d_df_norm_q8 = scratch
        .d_df_norm_q8
        .as_ref()
        .ok_or_else(|| "missing d_df_norm_q8 scratch".to_string())?
        .as_device_ptr();
    let d_df_conv_f32 = scratch
        .d_df_conv_f32
        .as_ref()
        .ok_or_else(|| "missing d_df_conv_f32 scratch".to_string())?
        .as_device_ptr();
    let d_df_conv_q8 = scratch
        .d_df_conv_q8
        .as_ref()
        .ok_or_else(|| "missing d_df_conv_q8 scratch".to_string())?
        .as_device_ptr();
    let d_df_dyn = scratch
        .d_df_dyn
        .as_ref()
        .ok_or_else(|| "missing d_df_dyn scratch".to_string())?
        .as_device_ptr();
    let d_df_q = scratch
        .d_df_q
        .as_ref()
        .ok_or_else(|| "missing d_df_q scratch".to_string())?
        .as_device_ptr();
    let d_df_k = scratch
        .d_df_k
        .as_ref()
        .ok_or_else(|| "missing d_df_k scratch".to_string())?
        .as_device_ptr();
    let d_df_v = scratch
        .d_df_v
        .as_ref()
        .ok_or_else(|| "missing d_df_v scratch".to_string())?
        .as_device_ptr();
    let d_df_sdpa = scratch
        .d_df_sdpa
        .as_ref()
        .ok_or_else(|| "missing d_df_sdpa scratch".to_string())?
        .as_device_ptr();
    let d_df_sdpa_q8 = scratch
        .d_df_sdpa_q8
        .as_ref()
        .ok_or_else(|| "missing d_df_sdpa_q8 scratch".to_string())?
        .as_device_ptr();
    let d_df_out = scratch
        .d_df_out
        .as_ref()
        .ok_or_else(|| "missing d_df_out scratch".to_string())?
        .as_device_ptr();
    let d_df_ffn_gate = scratch
        .d_df_ffn_gate
        .as_ref()
        .ok_or_else(|| "missing d_df_ffn_gate scratch".to_string())?
        .as_device_ptr();
    let d_df_ffn_up = scratch
        .d_df_ffn_up
        .as_ref()
        .ok_or_else(|| "missing d_df_ffn_up scratch".to_string())?
        .as_device_ptr();
    let d_df_ffn_mid_f32 = scratch
        .d_df_ffn_mid_f32
        .as_ref()
        .ok_or_else(|| "missing d_df_ffn_mid_f32 scratch".to_string())?
        .as_device_ptr();
    let d_df_ffn_mid_q8 = scratch
        .d_df_ffn_mid_q8
        .as_ref()
        .ok_or_else(|| "missing d_df_ffn_mid_q8 scratch".to_string())?
        .as_device_ptr();
    let d_df_sel_hp = scratch
        .d_df_sel_hp
        .as_ref()
        .ok_or_else(|| "missing d_df_sel_hp scratch".to_string())?
        .as_device_ptr();
    let d_df_top_part_ids = scratch
        .d_df_top_part_ids
        .as_ref()
        .ok_or_else(|| "missing d_df_top_part_ids scratch".to_string())?
        .as_device_ptr();
    let d_df_top_part_vals = scratch
        .d_df_top_part_vals
        .as_ref()
        .ok_or_else(|| "missing d_df_top_part_vals scratch".to_string())?
        .as_device_ptr();
    let d_df_top_ids = scratch
        .d_df_top_ids
        .as_ref()
        .ok_or_else(|| "missing d_df_top_ids scratch".to_string())?
        .as_device_ptr();
    let d_df_top_vals = scratch
        .d_df_top_vals
        .as_ref()
        .ok_or_else(|| "missing d_df_top_vals scratch".to_string())?
        .as_device_ptr();
    let d_df_step_params_buf = scratch
        .d_df_step_params
        .as_ref()
        .ok_or_else(|| "missing d_df_step_params scratch".to_string())?;
    let d_df_pos_buf = scratch
        .d_df_pos
        .as_ref()
        .ok_or_else(|| "missing d_df_pos scratch".to_string())?;

    let mut pos_vec = [0i32; MUSE_DFLASH2_BLOCK_MAX];
    for (i, p) in pos_vec.iter_mut().take(block_size).enumerate() {
        *p = (start_pos + i) as i32;
    }
    d_df_pos_buf.upload_async(&pos_vec[..block_size], stream)?;

    let gpu_embd_on_device = target_weights.token_embd.is_gpu();
    if use_device_argmax_anchor && gpu_embd_on_device {
        let ctx_end = start_pos.min(kv_pool.slot_df_lens[slot]);
        let eff_start = ctx_end as i32;
        ptx.dflash2_prepare_step_from_argmax(
            scratch.d_argmax_tok_ptr(),
            d_df_step_params_buf.as_device_ptr(),
            anchor_tok,
            df_cfg.mask_token_id,
            block_size,
            eff_start,
            window,
            slot as i32,
            df_cfg.causal,
            stream,
        )?;
    } else {
        let mut params = MuseDflash2StepParams::default();
        params.tok_ids[0] = anchor_tok;
        for tid in params.tok_ids.iter_mut().take(block_size).skip(1) {
            *tid = df_cfg.mask_token_id;
        }
        let ctx_end = start_pos.min(kv_pool.slot_df_lens[slot]);
        let c_lo = ctx_end.saturating_sub(window);
        let c_len = ctx_end.saturating_sub(c_lo);
        params.start_pos = start_pos as i32;
        params.c_lo = c_lo as i32;
        params.c_len = c_len as i32;
        params.anchor_tok = anchor_tok;
        params.rslot = slot as i32;
        params.causal = i32::from(df_cfg.causal);
        d_df_step_params_buf.upload_async(core::slice::from_ref(&params), stream)?;

        if !gpu_embd_on_device {
            let need = block_size * d;
            target_weights
                .token_embd
                .lookup_host_into(&params.tok_ids[..block_size], &mut scratch.h_embd_stage[..need])?;
            let d_df_h_buf = scratch
                .d_df_h
                .as_ref()
                .ok_or_else(|| "missing d_df_h scratch".to_string())?;
            d_df_h_buf.upload_async(&scratch.h_embd_stage[..need], stream)?;
        }
    }

    let d_df_step_params_ptr = d_df_step_params_buf.as_device_ptr();
    let d_df_pos_ptr = d_df_pos_buf.as_device_ptr();
    let d_df_out_path_ptr = scratch
        .d_df_out_path
        .as_ref()
        .ok_or_else(|| "missing d_df_out_path scratch".to_string())?
        .as_device_ptr();
    let d_df_out_top1_ptr = scratch
        .d_df_out_top1
        .as_ref()
        .ok_or_else(|| "missing d_df_out_top1 scratch".to_string())?
        .as_device_ptr();
    let d_df_out_probs_ptr = scratch
        .d_df_out_probs
        .as_ref()
        .ok_or_else(|| "missing d_df_out_probs scratch".to_string())?
        .as_device_ptr();

    let df_k_ptrs: Vec<CUdeviceptr> = kv_pool.df_k_caches[slot]
        .iter()
        .map(CudaBuffer::as_device_ptr)
        .collect();
    let df_v_ptrs: Vec<CUdeviceptr> = kv_pool.df_v_caches[slot]
        .iter()
        .map(CudaBuffer::as_device_ptr)
        .collect();

    let gemm = MuseGemmCtx {
        cublas,
        d_x_f16: scratch.d_x_f16.as_device_ptr(),
        d_w_f16: scratch.d_w_f16.as_device_ptr(),
        w_f16_max_elems: scratch.w_f16_max_elems,
        x_f16_max_elems: scratch.x_f16_max_elems,
        use_int8_tc,
        prefer_f16_tc_prefill: false,
        allow_cublas: !graphs.is_enabled(),
    };
    let d_logits_ptr = scratch.d_logits.as_device_ptr();

    let key = MuseGraphKey::DFlash2Draft {
        slot: slot as u16,
        block_size: block_size as u16,
    };

    if let Some(pe) = scratch.profile_events.as_ref() {
        pe.df_draft_start.record(stream)?;
    }
    graphs.run_or_capture(key, stream, |s| {
        if let TokenEmbdStorage::Gpu {
            buf,
            embed_code,
            vocab_size,
            ..
        } = &target_weights.token_embd
        {
            ptx.embed_gather_f32(
                buf.as_device_ptr(),
                d_df_step_params_ptr,
                d_df_h,
                block_size,
                d,
                *vocab_size,
                *embed_code,
                s,
            )?;
        }

        for (il, layer) in df_weights.layers.iter().enumerate() {
            ptx.rmsnorm_q8_1(
                d_df_h,
                layer.attn_norm.as_device_ptr(),
                d_df_norm_f32,
                d_df_norm_q8,
                block_size,
                d,
                df_cfg.rms_eps,
                s,
            )?;
            layer.attn_conv_proj.matmul_from_q8_1(
                ptx,
                &gemm,
                d_df_norm_f32,
                d_df_norm_q8,
                d_df_dyn,
                block_size,
                s,
            )?;
            ptx.dflash2_conv_prep_q8_1(
                d_df_norm_f32,
                d_df_dyn,
                layer.attn_conv_base.as_device_ptr(),
                d_df_conv_f32,
                d_df_conv_q8,
                block_size,
                d,
                ks,
                gs,
                s,
            )?;
            layer.attn_q.matmul_from_q8_1(
                ptx,
                &gemm,
                d_df_conv_f32,
                d_df_conv_q8,
                d_df_q,
                block_size,
                s,
            )?;
            layer.attn_k.matmul_from_q8_1(
                ptx,
                &gemm,
                d_df_conv_f32,
                d_df_conv_q8,
                d_df_k,
                block_size,
                s,
            )?;
            layer.attn_v.matmul_from_q8_1(
                ptx,
                &gemm,
                d_df_conv_f32,
                d_df_conv_q8,
                d_df_v,
                block_size,
                s,
            )?;
            ptx.qk_norm_rope_neox_f32(
                d_df_q,
                d_df_k,
                layer.attn_q_norm.as_device_ptr(),
                layer.attn_k_norm.as_device_ptr(),
                d_df_pos_ptr,
                0,
                block_size,
                nh,
                nkv,
                hd,
                df_cfg.rms_eps,
                df_cfg.rope_freq_base,
                s,
            )?;
            ptx.dflash2_sw_gqa_attn_f16(
                d_df_q,
                d_df_k,
                d_df_v,
                df_k_ptrs[il],
                df_v_ptrs[il],
                d_df_step_params_ptr,
                d_df_sdpa,
                block_size,
                nh,
                nkv,
                hd,
                ring_slots,
                if df_cfg.is_swa_layer(il) { window } else { 0 },
                s,
            )?;
            ptx.quantize_q8_1(d_df_sdpa, d_df_sdpa_q8, block_size, qd, s)?;
            layer.attn_output.matmul_from_q8_1(
                ptx,
                &gemm,
                d_df_sdpa,
                d_df_sdpa_q8,
                d_df_out,
                block_size,
                s,
            )?;
            ptx.dflash2_conv_finish_add(
                d_df_out,
                d_df_dyn,
                layer.attn_conv_base.as_device_ptr(),
                d_df_h,
                block_size,
                d,
                ks,
                gs,
                s,
            )?;

            ptx.rmsnorm_q8_1(
                d_df_h,
                layer.ffn_norm.as_device_ptr(),
                d_df_norm_f32,
                d_df_norm_q8,
                block_size,
                d,
                df_cfg.rms_eps,
                s,
            )?;
            layer.ffn_conv_proj.matmul_from_q8_1(
                ptx,
                &gemm,
                d_df_norm_f32,
                d_df_norm_q8,
                d_df_dyn,
                block_size,
                s,
            )?;
            ptx.dflash2_conv_prep_q8_1(
                d_df_norm_f32,
                d_df_dyn,
                layer.ffn_conv_base.as_device_ptr(),
                d_df_conv_f32,
                d_df_conv_q8,
                block_size,
                d,
                ks,
                gs,
                s,
            )?;
            let can_df_ptxgen_swiglu = ptx.ptxgen_active()
                && block_size <= 16
                && layer.ffn_gate.ty == GgmlType::Q4_K
                && layer.ffn_up.ty == GgmlType::Q4_K
                && d % 256 == 0
                && ff % 32 == 0;
            let can_df_fused_swiglu_mt = block_size <= 16
                && layer.ffn_gate.ty == GgmlType::Q4_K
                && layer.ffn_up.ty == GgmlType::Q4_K
                && d % 256 == 0
                && ff % 32 == 0;
            if can_df_ptxgen_swiglu {
                let need_df_f32 = layer.ffn_down.ty == GgmlType::F32
                    || layer.ffn_down.can_use_f16_tc(&gemm, block_size);
                ptx.ptxgen_gate_up_swiglu_q8_q4_k(
                    layer.ffn_gate.as_device_ptr(),
                    layer.ffn_up.as_device_ptr(),
                    d_df_conv_q8,
                    if need_df_f32 { d_df_ffn_mid_f32 } else { 0 },
                    d_df_ffn_mid_q8,
                    block_size,
                    ff,
                    d,
                    s,
                )?;
            } else if can_df_fused_swiglu_mt {
                let need_df_f32 = layer.ffn_down.ty == GgmlType::F32
                    || layer.ffn_down.can_use_f16_tc(&gemm, block_size);
                ptx.gemv_q4_k_swiglu_q8_1_mt(
                    layer.ffn_gate.as_device_ptr(),
                    layer.ffn_up.as_device_ptr(),
                    d_df_conv_q8,
                    if need_df_f32 { d_df_ffn_mid_f32 } else { 0 },
                    d_df_ffn_mid_q8,
                    block_size,
                    ff,
                    d,
                    s,
                )?;
            } else {
                layer.ffn_gate.matmul_from_q8_1(
                    ptx,
                    &gemm,
                    d_df_conv_f32,
                    d_df_conv_q8,
                    d_df_ffn_gate,
                    block_size,
                    s,
                )?;
                layer.ffn_up.matmul_from_q8_1(
                    ptx,
                    &gemm,
                    d_df_conv_f32,
                    d_df_conv_q8,
                    d_df_ffn_up,
                    block_size,
                    s,
                )?;
                ptx.swiglu_q8_1(
                    d_df_ffn_gate,
                    d_df_ffn_up,
                    d_df_ffn_mid_f32,
                    d_df_ffn_mid_q8,
                    block_size,
                    ff,
                    s,
                )?;
            }
            layer.ffn_down.matmul_from_q8_1(
                ptx,
                &gemm,
                d_df_ffn_mid_f32,
                d_df_ffn_mid_q8,
                d_df_out,
                block_size,
                s,
            )?;
            ptx.dflash2_conv_finish_add(
                d_df_out,
                d_df_dyn,
                layer.ffn_conv_base.as_device_ptr(),
                d_df_h,
                block_size,
                d,
                ks,
                gs,
                s,
            )?;
        }

        let draft_h_ptr = d_df_h + (d * 4) as u64;
        ptx.rmsnorm_q8_1(
            draft_h_ptr,
            df_weights.output_norm.as_device_ptr(),
            d_df_norm_f32,
            d_df_norm_q8,
            draft_rows,
            d,
            df_cfg.rms_eps,
            s,
        )?;
        df_weights.selector_hidden.matmul_from_q8_1(
            ptx,
            &gemm,
            d_df_norm_f32,
            d_df_norm_q8,
            d_df_sel_hp,
            draft_rows,
            s,
        )?;
        target_weights.output.matmul_from_q8_1(
            ptx,
            &gemm,
            d_df_norm_f32,
            d_df_norm_q8,
            d_logits_ptr,
            draft_rows,
            s,
        )?;
        if df_cfg.logit_scale != 0.0
            || (df_cfg.final_logit_softcapping > 0.0 && !df_cfg.selector_softcap_after_correction)
        {
            let ls = if df_cfg.logit_scale != 0.0 {
                df_cfg.logit_scale
            } else {
                1.0
            };
            let sc = if df_cfg.selector_softcap_after_correction {
                0.0
            } else {
                df_cfg.final_logit_softcapping
            };
            ptx.logit_scale_softcap_f32(
                d_logits_ptr,
                (draft_rows as u64).saturating_mul(vocab as u64),
                ls,
                sc,
                s,
            )?;
        }
        ptx.dflash2_topk(
            d_logits_ptr,
            0,
            d_df_top_part_ids,
            d_df_top_part_vals,
            d_df_top_ids,
            d_df_top_vals,
            draft_rows,
            vocab,
            k_sel,
            DFLASH2_TOPK_PARTS,
            s,
        )?;
        ptx.dflash2_select_path(
            d_df_step_params_ptr,
            df_weights.selector_predecessor.as_device_ptr(),
            df_weights.selector_successor.as_device_ptr(),
            d_df_sel_hp,
            d_df_top_ids,
            d_df_top_vals,
            d_df_out_path_ptr,
            d_df_out_top1_ptr,
            d_df_out_probs_ptr,
            draft_rows,
            rank,
            k_sel,
            df_weights.pred_cb_dtype,
            s,
        )?;
        Ok(())
    })?;
    if let Some(pe) = scratch.profile_events.as_ref() {
        pe.df_draft_end.record(stream)?;
    }

    let mut draft_tokens = vec![0i32; draft_rows];
    let mut top1_tokens = vec![0i32; draft_rows];
    let mut probs = vec![0.0f32; draft_rows];
    if let Some(buf) = scratch.d_df_out_path.as_ref() {
        buf.download_async(&mut draft_tokens, stream)?;
    }
    if let Some(buf) = scratch.d_df_out_top1.as_ref() {
        buf.download_async(&mut top1_tokens, stream)?;
    }
    if let Some(buf) = scratch.d_df_out_probs.as_ref() {
        buf.download_async(&mut probs, stream)?;
    }
    stream.synchronize()?;

    let draft_us = if let Some(pe) = scratch.profile_events.as_ref() {
        elapsed_ms_to_us(pe.df_draft_end.elapsed_ms_since(&pe.df_draft_start)?)
    } else {
        0
    };

    Ok(MuseDFlash2DraftGpuOutput {
        draft_tokens,
        top1_tokens,
        probs,
        draft_us,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn forward_batch_gpu(
    ptx: &MusePtx,
    weights: &MuseGpuWeights,
    df_weights: Option<&DFlash2GpuWeights>,
    kv_pool: &mut MuseGpuKvPool,
    scratch: &mut MuseGpuScratch,
    graphs: &mut MuseDecodeGraphs,
    cublas: Option<&CublasHandle>,
    cfg: &MuseConfig,
    mode: MuseBatchMode,
    tokens: &[i32],
    positions: &[i32],
    slot_ids: &[usize],
    logit_rows: &[usize],
    use_int8_tc: bool,
    prefer_f16_tc_prefill: bool,
    head_mode: MuseHeadMode,
    inv_temps: &[f32],
    record_checkpoints: bool,
    auto_inject_dflash2: bool,
    stream: &CudaStream,
) -> Result<MuseGpuBatchOutput, String> {
    forward_batch_gpu_with_proj(
        ptx,
        None,
        weights,
        df_weights,
        kv_pool,
        scratch,
        graphs,
        cublas,
        cfg,
        mode,
        tokens,
        positions,
        slot_ids,
        logit_rows,
        &[],
        use_int8_tc,
        prefer_f16_tc_prefill,
        head_mode,
        inv_temps,
        record_checkpoints,
        auto_inject_dflash2,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_batch_gpu_with_proj(
    ptx: &MusePtx,
    ortho_ptx: Option<&OrthoProjPtx>,
    weights: &MuseGpuWeights,
    df_weights: Option<&DFlash2GpuWeights>,
    kv_pool: &mut MuseGpuKvPool,
    scratch: &mut MuseGpuScratch,
    graphs: &mut MuseDecodeGraphs,
    cublas: Option<&CublasHandle>,
    cfg: &MuseConfig,
    mode: MuseBatchMode,
    tokens: &[i32],
    positions: &[i32],
    slot_ids: &[usize],
    logit_rows: &[usize],
    row_proj_scales: &[f32],
    use_int8_tc: bool,
    prefer_f16_tc_prefill: bool,
    head_mode: MuseHeadMode,
    inv_temps: &[f32],
    record_checkpoints: bool,
    auto_inject_dflash2: bool,
    stream: &CudaStream,
) -> Result<MuseGpuBatchOutput, String> {
    forward_batch_gpu_with_adapters(
        ptx,
        ortho_ptx,
        weights,
        df_weights,
        kv_pool,
        scratch,
        graphs,
        cublas,
        cfg,
        mode,
        tokens,
        positions,
        slot_ids,
        logit_rows,
        row_proj_scales,
        &[],
        use_int8_tc,
        prefer_f16_tc_prefill,
        head_mode,
        inv_temps,
        record_checkpoints,
        auto_inject_dflash2,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_batch_gpu_with_adapters(
    ptx: &MusePtx,
    ortho_ptx: Option<&OrthoProjPtx>,
    weights: &MuseGpuWeights,
    df_weights: Option<&DFlash2GpuWeights>,
    kv_pool: &mut MuseGpuKvPool,
    scratch: &mut MuseGpuScratch,
    graphs: &mut MuseDecodeGraphs,
    cublas: Option<&CublasHandle>,
    cfg: &MuseConfig,
    mode: MuseBatchMode,
    tokens: &[i32],
    positions: &[i32],
    slot_ids: &[usize],
    logit_rows: &[usize],
    row_proj_scales: &[f32],
    row_lora_scales: &[f32],
    use_int8_tc: bool,
    prefer_f16_tc_prefill: bool,
    head_mode: MuseHeadMode,
    inv_temps: &[f32],
    record_checkpoints: bool,
    auto_inject_dflash2: bool,
    stream: &CudaStream,
) -> Result<MuseGpuBatchOutput, String> {
    if tokens.is_empty() {
        return Ok(MuseGpuBatchOutput {
            logits: Vec::new(),
            argmax_tokens: Vec::new(),
            argmax_vals: Vec::new(),
            argmax_probs: Vec::new(),
            compact_rows: Vec::new(),
            checkpoints: BTreeMap::new(),
            timings: MuseStepTimings::default(),
        });
    }
    if tokens.len() != positions.len() {
        return Err(format!(
            "forward_batch_gpu tokens len {} != positions len {}",
            tokens.len(),
            positions.len()
        ));
    }

    let t_total = Instant::now();
    let d = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let has_proj = ortho_ptx.is_some() && weights.ortho_proj_active_layers > 0;
    let eff_ortho_ptx = if has_proj { ortho_ptx } else { None };
    let lora_active =
        weights.lora_pair_count > 0 && row_lora_scales.iter().any(|&s| s != 0.0);
    let tap_layers: &[usize] = df_weights
        .map(|dw| dw.cfg.target_layers.as_slice())
        .unwrap_or(&[]);
    let eff_head_mode = if record_checkpoints {
        MuseHeadMode::FullLogits
    } else {
        head_mode
    };

    let mut checkpoints = BTreeMap::new();
    let mut logits_out = if eff_head_mode == MuseHeadMode::FullLogits {
        Vec::with_capacity(logit_rows.len().saturating_mul(vocab))
    } else {
        Vec::new()
    };
    let mut argmax_tokens = Vec::with_capacity(logit_rows.len());
    let mut argmax_vals = Vec::with_capacity(logit_rows.len());
    let mut argmax_probs = Vec::with_capacity(logit_rows.len());
    let mut compact_rows = Vec::with_capacity(logit_rows.len());
    let profile_active = scratch.profile_events.is_some();
    let mut measured_timings = MuseStepTimings::default();

    match mode {
        MuseBatchMode::SingleSeqPrefill { slot } => {
            if slot >= kv_pool.max_slots {
                return Err(format!("prefill invalid slot={slot}"));
            }
            let total_m = tokens.len();
            let safe_swa_chunk = if kv_pool.swa_ring_slots >= kv_pool.full_slots_per_seq {
                PREFILL_CHUNK_MAX
            } else {
                kv_pool
                    .swa_ring_slots
                    .saturating_sub(kv_pool.swa_window)
                    .max(1)
            };
            let max_chunk = PREFILL_CHUNK_MAX.min(safe_swa_chunk);
            let mut chunk_start = 0usize;
            let mut lrow_cursor = 0usize;
            while chunk_start < total_m {
                let chunk_len = (total_m - chunk_start).min(max_chunk);
                let chunk_end = chunk_start + chunk_len;
                let chunk_toks = &tokens[chunk_start..chunk_end];
                let chunk_pos = &positions[chunk_start..chunk_end];

                for &p in chunk_pos {
                    if p < 0 || (p as usize) >= kv_pool.full_slots_per_seq {
                        return Err(format!(
                            "prefill pos={p} exceeds GPU full KV capacity {}",
                            kv_pool.full_slots_per_seq
                        ));
                    }
                }

                scratch.d_pos.upload_async(chunk_pos, stream)?;
                if has_proj {
                    scratch.upload_proj_scales_pinned(row_proj_scales, chunk_start, chunk_len, stream)?;
                }
                if lora_active {
                    scratch.upload_lora_scales_pinned(row_lora_scales, chunk_start, chunk_len, stream)?;
                }
                match &weights.token_embd {
                    TokenEmbdStorage::Gpu {
                        buf,
                        embed_code,
                        vocab_size,
                        ..
                    } => {
                        scratch.d_tok_ids.upload_async(chunk_toks, stream)?;
                        ptx.embed_gather_f32(
                            buf.as_device_ptr(),
                            scratch.d_tok_ids.as_device_ptr(),
                            scratch.d_h.as_device_ptr(),
                            chunk_len,
                            d,
                            *vocab_size,
                            *embed_code,
                            stream,
                        )?;
                    }
                    TokenEmbdStorage::Host { .. } => {
                        let need = chunk_len * d;
                        weights
                            .token_embd
                            .lookup_host_into(chunk_toks, &mut scratch.h_embd_stage[..need])?;
                        scratch
                            .d_h
                            .upload_async(&scratch.h_embd_stage[..need], stream)?;
                    }
                }

                let gemm = MuseGemmCtx {
                    cublas,
                    d_x_f16: scratch.d_x_f16.as_device_ptr(),
                    d_w_f16: scratch.d_w_f16.as_device_ptr(),
                    w_f16_max_elems: scratch.w_f16_max_elems,
                    x_f16_max_elems: scratch.x_f16_max_elems,
                    use_int8_tc,
                    prefer_f16_tc_prefill,
                    allow_cublas: true,
                };

                let mut chunk_profile_layers = false;
                if record_checkpoints && chunk_start == 0 && chunk_end == total_m {
                    run_target_layers_with_checkpoints(
                        ptx,
                        eff_ortho_ptx,
                        lora_active,
                        weights,
                        kv_pool,
                        scratch,
                        cfg,
                        &gemm,
                        chunk_len,
                        slot,
                        tap_layers,
                        stream,
                        &mut checkpoints,
                        None,
                    )?;
                } else {
                    chunk_profile_layers = profile_active;
                    run_target_layers_on_stream(
                        ptx,
                        eff_ortho_ptx,
                        lora_active,
                        chunk_profile_layers,
                        weights,
                        kv_pool,
                        scratch,
                        cfg,
                        &gemm,
                        chunk_len,
                        Some(slot),
                        1,
                        1,
                        tap_layers,
                        stream,
                    )?;
                }
                if chunk_profile_layers {
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        stream.synchronize()?;
                        let ct = pe.collect_step_timings(
                            weights,
                            lora_active,
                            true,
                            false,
                            false,
                        )?;
                        measured_timings.saturating_add_assign(&ct);
                    }
                }

                if let Some(&lp) = chunk_pos.last() {
                    let nl = (lp as usize).saturating_add(1);
                    if nl > kv_pool.slot_lens[slot] {
                        kv_pool.slot_lens[slot] = nl;
                    }
                }

                if auto_inject_dflash2 {
                    if let Some(dfw) = df_weights {
                        dflash2_inject_from_taps_gpu(
                            ptx,
                            dfw,
                            kv_pool,
                            scratch,
                            graphs,
                            cublas,
                            use_int8_tc,
                            slot,
                            chunk_pos,
                            stream,
                        )?;
                    }
                }

                let mut chunk_lrows: Vec<usize> = Vec::new();
                while lrow_cursor < logit_rows.len() && logit_rows[lrow_cursor] < chunk_end {
                    let r = logit_rows[lrow_cursor];
                    if r >= chunk_start {
                        chunk_lrows.push(r - chunk_start);
                    }
                    lrow_cursor += 1;
                }

                let mut sub0 = 0usize;
                let lrow_out_base = argmax_tokens.len();
                while sub0 < chunk_lrows.len() {
                    let sub_n = (chunk_lrows.len() - sub0).min(MAX_LOGIT_ROWS);
                    for (dst_r, &src_r) in chunk_lrows[sub0..sub0 + sub_n].iter().enumerate() {
                        let src_ptr = scratch.d_h.as_device_ptr() + (src_r * d * 4) as u64;
                        let dst_off = dst_r * d * 4;
                        scratch
                            .d_head_in
                            .copy_from_dev_async(dst_off, src_ptr, d * 4, stream)?;
                    }
                    let inv_slice_start = lrow_out_base + sub0;
                    let sub_inv: &[f32] = if inv_slice_start < inv_temps.len() {
                        &inv_temps[inv_slice_start..(inv_slice_start + sub_n).min(inv_temps.len())]
                    } else {
                        &[]
                    };
                    if matches!(eff_head_mode, MuseHeadMode::CompactTopK64 | MuseHeadMode::Hist1024) {
                        scratch.upload_inv_temps_pinned_if_changed(sub_inv, sub_n, stream)?;
                    }
                    if eff_head_mode == MuseHeadMode::Hist1024 {
                        scratch.upload_hist1024_params_pinned_if_changed(inv_slice_start, sub_n, stream)?;
                    }
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_start.record(stream)?;
                    }
                    run_head_on_stream(
                        ptx,
                        weights,
                        scratch,
                        cfg,
                        &gemm,
                        scratch.d_head_in.as_device_ptr(),
                        sub_n,
                        eff_head_mode,
                        stream,
                    )?;
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_end.record(stream)?;
                    }
                    if record_checkpoints && sub0 + sub_n == chunk_lrows.len() && chunk_end == total_m
                    {
                        checkpoints.insert(
                            "result_norm".to_string(),
                            download_f32_slice(&scratch.d_norm_f32, sub_n * d, stream)?,
                        );
                    }
                    let (am_tok, am_val, am_prob, lv, crows) = readback_head_outputs(
                        scratch,
                        sub_n,
                        vocab,
                        eff_head_mode,
                        sub_inv,
                        record_checkpoints,
                        stream,
                    )?;
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_end.synchronize()?;
                        let h_us = elapsed_ms_to_us(pe.head_end.elapsed_ms_since(&pe.head_start)?);
                        measured_timings.head_us = measured_timings.head_us.saturating_add(h_us);
                        measured_timings.events_measured = true;
                    }
                    if record_checkpoints
                        && sub0 + sub_n == chunk_lrows.len()
                        && chunk_end == total_m
                    {
                        checkpoints.insert("result_output".to_string(), lv.clone());
                    }
                    if eff_head_mode == MuseHeadMode::FullLogits {
                        logits_out.extend_from_slice(&lv);
                    }
                    argmax_tokens.extend_from_slice(&am_tok);
                    argmax_vals.extend_from_slice(&am_val);
                    argmax_probs.extend_from_slice(&am_prob);
                    compact_rows.extend(crows);
                    sub0 += sub_n;
                }

                chunk_start = chunk_end;
            }
        }
        MuseBatchMode::SingleSeqDecode { slot } | MuseBatchMode::SpecVerify { slot } => {
            if slot >= kv_pool.max_slots {
                return Err(format!("decode/verify invalid slot={slot}"));
            }
            let m = tokens.len();
            if m > MAX_LOGIT_ROWS {
                return Err(format!(
                    "SingleSeqDecode/SpecVerify m={m} exceeds MAX_LOGIT_ROWS={MAX_LOGIT_ROWS}"
                ));
            }
            let mut max_pos = 0i32;
            for &p in positions {
                if p < 0 || (p as usize) >= kv_pool.full_slots_per_seq {
                    return Err(format!(
                        "decode/verify pos={p} exceeds GPU full KV capacity {}",
                        kv_pool.full_slots_per_seq
                    ));
                }
                if p > max_pos {
                    max_pos = p;
                }
            }

            let use_pinned_in = !logit_rows.is_empty();
            if use_pinned_in {
                scratch.upload_step_pos_pinned(positions, stream)?;
            } else {
                scratch.d_pos.upload_async(positions, stream)?;
            }
            if matches!(eff_head_mode, MuseHeadMode::CompactTopK64 | MuseHeadMode::Hist1024)
                && !logit_rows.is_empty()
            {
                scratch.upload_inv_temps_pinned_if_changed(inv_temps, logit_rows.len(), stream)?;
            }
            if eff_head_mode == MuseHeadMode::Hist1024 && !logit_rows.is_empty() {
                scratch.upload_hist1024_params_pinned_if_changed(0, logit_rows.len(), stream)?;
            }
            if has_proj {
                scratch.upload_proj_scales_pinned(row_proj_scales, 0, m, stream)?;
            }
            if lora_active {
                scratch.upload_lora_scales_pinned(row_lora_scales, 0, m, stream)?;
            }
            let gpu_embd = weights.token_embd.is_gpu();
            if gpu_embd {
                if use_pinned_in {
                    scratch.upload_step_tok_ids_pinned(tokens, stream)?;
                } else {
                    scratch.d_tok_ids.upload_async(tokens, stream)?;
                }
            } else {
                let need = m * d;
                weights
                    .token_embd
                    .lookup_host_into(tokens, &mut scratch.h_embd_stage[..need])?;
                scratch
                    .d_h
                    .upload_async(&scratch.h_embd_stage[..need], stream)?;
            }

            let swa_splits = choose_gqa_splits(m, max_pos, true, kv_pool.swa_window);
            let full_splits = choose_gqa_splits(m, max_pos, false, kv_pool.swa_window);
            let kv_bucket = kv_bucket_for_splits(swa_splits, full_splits);
            let all_rows_logits = logit_rows.len() == m
                && logit_rows.iter().enumerate().all(|(i, &r)| i == r);

            let is_spec_verify = matches!(mode, MuseBatchMode::SpecVerify { .. });
            let can_graph =
                !record_checkpoints && !profile_active && all_rows_logits && graphs.is_enabled();
            let gemm = MuseGemmCtx {
                cublas,
                d_x_f16: scratch.d_x_f16.as_device_ptr(),
                d_w_f16: scratch.d_w_f16.as_device_ptr(),
                w_f16_max_elems: scratch.w_f16_max_elems,
                x_f16_max_elems: scratch.x_f16_max_elems,
                use_int8_tc,
                prefer_f16_tc_prefill: false,
                allow_cublas: !can_graph,
            };

            let mut profiled_layers = false;
            let mut profiled_head = false;
            if can_graph {
                let key = MuseGraphKey::TargetDecode {
                    slot: slot as u16,
                    m: m as u16,
                    kv_bucket,
                    tap_dflash2: u8::from(!tap_layers.is_empty()),
                    topk_mode: match eff_head_mode {
                        MuseHeadMode::CompactTopK64 => 1,
                        MuseHeadMode::Hist1024 => 2,
                        _ => 0,
                    },
                    lora_active: u8::from(lora_active),
                };
                graphs.run_or_capture(key, stream, |s| {
                    if let TokenEmbdStorage::Gpu {
                        buf,
                        embed_code,
                        vocab_size,
                        ..
                    } = &weights.token_embd
                    {
                        ptx.embed_gather_f32(
                            buf.as_device_ptr(),
                            scratch.d_tok_ids.as_device_ptr(),
                            scratch.d_h.as_device_ptr(),
                            m,
                            d,
                            *vocab_size,
                            *embed_code,
                            s,
                        )?;
                    }
                    run_target_layers_on_stream(
                        ptx,
                        eff_ortho_ptx,
                        lora_active,
                        false,
                        weights,
                        kv_pool,
                        scratch,
                        cfg,
                        &gemm,
                        m,
                        Some(slot),
                        swa_splits,
                        full_splits,
                        tap_layers,
                        s,
                    )?;
                    run_head_on_stream(
                        ptx,
                        weights,
                        scratch,
                        cfg,
                        &gemm,
                        scratch.d_h.as_device_ptr(),
                        m,
                        eff_head_mode,
                        s,
                    )?;
                    Ok(())
                })?;
            } else {
                if let TokenEmbdStorage::Gpu {
                    buf,
                    embed_code,
                    vocab_size,
                    ..
                } = &weights.token_embd
                {
                    ptx.embed_gather_f32(
                        buf.as_device_ptr(),
                        scratch.d_tok_ids.as_device_ptr(),
                        scratch.d_h.as_device_ptr(),
                        m,
                        d,
                        *vocab_size,
                        *embed_code,
                        stream,
                    )?;
                }
                if record_checkpoints {
                    run_target_layers_with_checkpoints(
                        ptx,
                        eff_ortho_ptx,
                        lora_active,
                        weights,
                        kv_pool,
                        scratch,
                        cfg,
                        &gemm,
                        m,
                        slot,
                        tap_layers,
                        stream,
                        &mut checkpoints,
                        None,
                    )?;
                } else {
                    profiled_layers = profile_active;
                    run_target_layers_on_stream(
                        ptx,
                        eff_ortho_ptx,
                        lora_active,
                        profiled_layers,
                        weights,
                        kv_pool,
                        scratch,
                        cfg,
                        &gemm,
                        m,
                        Some(slot),
                        swa_splits,
                        full_splits,
                        tap_layers,
                        stream,
                    )?;
                }
                if all_rows_logits {
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_start.record(stream)?;
                        profiled_head = true;
                    }
                    run_head_on_stream(
                        ptx,
                        weights,
                        scratch,
                        cfg,
                        &gemm,
                        scratch.d_h.as_device_ptr(),
                        m,
                        eff_head_mode,
                        stream,
                    )?;
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_end.record(stream)?;
                    }
                } else if !logit_rows.is_empty() {
                    for (dst_r, &src_r) in logit_rows.iter().enumerate() {
                        let src_ptr = scratch.d_h.as_device_ptr() + (src_r * d * 4) as u64;
                        scratch
                            .d_head_in
                            .copy_from_dev_async(dst_r * d * 4, src_ptr, d * 4, stream)?;
                    }
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_start.record(stream)?;
                        profiled_head = true;
                    }
                    run_head_on_stream(
                        ptx,
                        weights,
                        scratch,
                        cfg,
                        &gemm,
                        scratch.d_head_in.as_device_ptr(),
                        logit_rows.len(),
                        eff_head_mode,
                        stream,
                    )?;
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_end.record(stream)?;
                    }
                }
                if record_checkpoints && !logit_rows.is_empty() {
                    checkpoints.insert(
                        "result_norm".to_string(),
                        download_f32_slice(&scratch.d_norm_f32, logit_rows.len() * d, stream)?,
                    );
                }
            }

            let next_len = (max_pos as usize).saturating_add(1);
            if next_len > kv_pool.slot_lens[slot] {
                kv_pool.slot_lens[slot] = next_len;
            }

            if auto_inject_dflash2 {
                if let Some(dfw) = df_weights {
                    dflash2_inject_from_taps_gpu(
                        ptx,
                        dfw,
                        kv_pool,
                        scratch,
                        graphs,
                        cublas,
                        use_int8_tc,
                        slot,
                        positions,
                        stream,
                    )?;
                }
            }

            let n_out = logit_rows.len();
            if n_out > 0 {
                let (am_tok, am_val, am_prob, lv, crows) = readback_head_outputs(
                    scratch,
                    n_out,
                    vocab,
                    eff_head_mode,
                    inv_temps,
                    record_checkpoints,
                    stream,
                )?;
                if record_checkpoints {
                    checkpoints.insert("result_output".to_string(), lv.clone());
                }
                if eff_head_mode == MuseHeadMode::FullLogits {
                    logits_out = lv;
                }
                argmax_tokens = am_tok;
                argmax_vals = am_val;
                argmax_probs = am_prob;
                compact_rows = crows;
            }
            if profiled_layers || profiled_head {
                if let Some(pe) = scratch.profile_events.as_ref() {
                    stream.synchronize()?;
                    let ct = pe.collect_step_timings(
                        weights,
                        lora_active,
                        profiled_layers,
                        profiled_head,
                        is_spec_verify,
                    )?;
                    measured_timings.saturating_add_assign(&ct);
                }
            }
        }
        MuseBatchMode::MultiSlotDecode => {
            let m = tokens.len();
            if m > DECODE_BATCH_MAX || slot_ids.len() != m {
                return Err(format!(
                    "MultiSlotDecode invalid m={m}, slot_ids={}",
                    slot_ids.len()
                ));
            }
            let mut max_pos = 0i32;
            for (t, (&p, &sl)) in positions.iter().zip(slot_ids.iter()).enumerate() {
                if sl >= kv_pool.max_slots {
                    return Err(format!("MultiSlotDecode invalid slot {sl}"));
                }
                if p < 0 || (p as usize) >= kv_pool.full_slots_per_seq {
                    return Err(format!(
                        "MultiSlotDecode pos={p} exceeds full KV capacity {}",
                        kv_pool.full_slots_per_seq
                    ));
                }
                if p > max_pos {
                    max_pos = p;
                }
                for il in 0..cfg.n_layers {
                    let idx = il * DECODE_BATCH_MAX + t;
                    scratch.h_k_ptrs_stage[idx] = kv_pool.k_caches[sl][il].as_device_ptr();
                    scratch.h_v_ptrs_stage[idx] = kv_pool.v_caches[sl][il].as_device_ptr();
                }
            }
            scratch.d_k_ptrs.upload_async(&scratch.h_k_ptrs_stage, stream)?;
            scratch.d_v_ptrs.upload_async(&scratch.h_v_ptrs_stage, stream)?;
            let use_pinned_in = !logit_rows.is_empty();
            if use_pinned_in {
                scratch.upload_step_pos_pinned(positions, stream)?;
            } else {
                scratch.d_pos.upload_async(positions, stream)?;
            }
            if matches!(eff_head_mode, MuseHeadMode::CompactTopK64 | MuseHeadMode::Hist1024)
                && !logit_rows.is_empty()
            {
                scratch.upload_inv_temps_pinned_if_changed(inv_temps, logit_rows.len(), stream)?;
            }
            if eff_head_mode == MuseHeadMode::Hist1024 && !logit_rows.is_empty() {
                scratch.upload_hist1024_params_pinned_if_changed(0, logit_rows.len(), stream)?;
            }
            if has_proj {
                scratch.upload_proj_scales_pinned(row_proj_scales, 0, m, stream)?;
            }
            if lora_active {
                scratch.upload_lora_scales_pinned(row_lora_scales, 0, m, stream)?;
            }
            if weights.token_embd.is_gpu() {
                if use_pinned_in {
                    scratch.upload_step_tok_ids_pinned(tokens, stream)?;
                } else {
                    scratch.d_tok_ids.upload_async(tokens, stream)?;
                }
            } else {
                let need = m * d;
                weights
                    .token_embd
                    .lookup_host_into(tokens, &mut scratch.h_embd_stage[..need])?;
                scratch
                    .d_h
                    .upload_async(&scratch.h_embd_stage[..need], stream)?;
            }

            let swa_splits = choose_gqa_splits(m, max_pos, true, kv_pool.swa_window);
            let full_splits = choose_gqa_splits(m, max_pos, false, kv_pool.swa_window);
            let kv_bucket = kv_bucket_for_splits(swa_splits, full_splits);
            let all_rows_logits = logit_rows.len() == m
                && logit_rows.iter().enumerate().all(|(i, &r)| i == r);

            let can_graph = !profile_active && all_rows_logits && graphs.is_enabled();
            let gemm = MuseGemmCtx {
                cublas,
                d_x_f16: scratch.d_x_f16.as_device_ptr(),
                d_w_f16: scratch.d_w_f16.as_device_ptr(),
                w_f16_max_elems: scratch.w_f16_max_elems,
                x_f16_max_elems: scratch.x_f16_max_elems,
                use_int8_tc,
                prefer_f16_tc_prefill: false,
                allow_cublas: !can_graph,
            };

            let mut profiled_layers = false;
            let mut profiled_head = false;
            if can_graph {
                let key = MuseGraphKey::TargetMultiSlot {
                    m: m as u16,
                    active_mask: kv_bucket,
                    topk_mode: match eff_head_mode {
                        MuseHeadMode::CompactTopK64 => 1,
                        MuseHeadMode::Hist1024 => 2,
                        _ => 0,
                    },
                    lora_active: u8::from(lora_active),
                };
                graphs.run_or_capture(key, stream, |s| {
                    if let TokenEmbdStorage::Gpu {
                        buf,
                        embed_code,
                        vocab_size,
                        ..
                    } = &weights.token_embd
                    {
                        ptx.embed_gather_f32(
                            buf.as_device_ptr(),
                            scratch.d_tok_ids.as_device_ptr(),
                            scratch.d_h.as_device_ptr(),
                            m,
                            d,
                            *vocab_size,
                            *embed_code,
                            s,
                        )?;
                    }
                    run_target_layers_on_stream(
                        ptx,
                        eff_ortho_ptx,
                        lora_active,
                        false,
                        weights,
                        kv_pool,
                        scratch,
                        cfg,
                        &gemm,
                        m,
                        None,
                        swa_splits,
                        full_splits,
                        tap_layers,
                        s,
                    )?;
                    run_head_on_stream(
                        ptx,
                        weights,
                        scratch,
                        cfg,
                        &gemm,
                        scratch.d_h.as_device_ptr(),
                        m,
                        eff_head_mode,
                        s,
                    )?;
                    Ok(())
                })?;
            } else {
                if let TokenEmbdStorage::Gpu {
                    buf,
                    embed_code,
                    vocab_size,
                    ..
                } = &weights.token_embd
                {
                    ptx.embed_gather_f32(
                        buf.as_device_ptr(),
                        scratch.d_tok_ids.as_device_ptr(),
                        scratch.d_h.as_device_ptr(),
                        m,
                        d,
                        *vocab_size,
                        *embed_code,
                        stream,
                    )?;
                }
                profiled_layers = profile_active;
                run_target_layers_on_stream(
                    ptx,
                    eff_ortho_ptx,
                    lora_active,
                    profiled_layers,
                    weights,
                    kv_pool,
                    scratch,
                    cfg,
                    &gemm,
                    m,
                    None,
                    swa_splits,
                    full_splits,
                    tap_layers,
                    stream,
                )?;
                if all_rows_logits {
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_start.record(stream)?;
                        profiled_head = true;
                    }
                    run_head_on_stream(
                        ptx,
                        weights,
                        scratch,
                        cfg,
                        &gemm,
                        scratch.d_h.as_device_ptr(),
                        m,
                        eff_head_mode,
                        stream,
                    )?;
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_end.record(stream)?;
                    }
                } else if !logit_rows.is_empty() {
                    for (dst_r, &src_r) in logit_rows.iter().enumerate() {
                        let src_ptr = scratch.d_h.as_device_ptr() + (src_r * d * 4) as u64;
                        scratch
                            .d_head_in
                            .copy_from_dev_async(dst_r * d * 4, src_ptr, d * 4, stream)?;
                    }
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_start.record(stream)?;
                        profiled_head = true;
                    }
                    run_head_on_stream(
                        ptx,
                        weights,
                        scratch,
                        cfg,
                        &gemm,
                        scratch.d_head_in.as_device_ptr(),
                        logit_rows.len(),
                        eff_head_mode,
                        stream,
                    )?;
                    if let Some(pe) = scratch.profile_events.as_ref() {
                        pe.head_end.record(stream)?;
                    }
                }
            }

            for (&p, &sl) in positions.iter().zip(slot_ids.iter()) {
                let nl = (p as usize).saturating_add(1);
                if nl > kv_pool.slot_lens[sl] {
                    kv_pool.slot_lens[sl] = nl;
                }
            }

            if auto_inject_dflash2 {
                if let Some(dfw) = df_weights {
                    let n_taps = dfw.cfg.target_layers.len();
                    let fc_in = n_taps * d;
                    if let Some(d_taps) = scratch.d_taps.as_ref() {
                        let d_taps_ptr = d_taps.as_device_ptr();
                        for (t, (&p, &sl)) in positions.iter().zip(slot_ids.iter()).enumerate() {
                            if t > 0 {
                                let src = d_taps_ptr + (t * fc_in * 4) as u64;
                                d_taps.copy_from_dev_async(0, src, fc_in * 4, stream)?;
                            }
                            dflash2_inject_from_taps_gpu(
                                ptx,
                                dfw,
                                kv_pool,
                                scratch,
                                graphs,
                                cublas,
                                use_int8_tc,
                                sl,
                                &[p],
                                stream,
                            )?;
                        }
                    }
                }
            }

            let n_out = logit_rows.len();
            if n_out > 0 {
                let (am_tok, am_val, am_prob, lv, crows) = readback_head_outputs(
                    scratch,
                    n_out,
                    vocab,
                    eff_head_mode,
                    inv_temps,
                    false,
                    stream,
                )?;
                if eff_head_mode == MuseHeadMode::FullLogits {
                    logits_out = lv;
                }
                argmax_tokens = am_tok;
                argmax_vals = am_val;
                argmax_probs = am_prob;
                compact_rows = crows;
            }
            if profiled_layers || profiled_head {
                if let Some(pe) = scratch.profile_events.as_ref() {
                    stream.synchronize()?;
                    let ct = pe.collect_step_timings(
                        weights,
                        lora_active,
                        profiled_layers,
                        profiled_head,
                        false,
                    )?;
                    measured_timings.saturating_add_assign(&ct);
                }
            }
        }
    }

    let total_us = t_total.elapsed().as_micros() as u64;
    let timings = if measured_timings.events_measured {
        MuseStepTimings {
            total_us,
            ..measured_timings
        }
    } else {
        MuseStepTimings {
            total_us,
            ..MuseStepTimings::default()
        }
    };
    Ok(MuseGpuBatchOutput {
        logits: logits_out,
        argmax_tokens,
        argmax_vals,
        argmax_probs,
        compact_rows,
        checkpoints,
        timings,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn extract_layer_residuals_gpu(
    ptx: &MusePtx,
    weights: &MuseGpuWeights,
    kv_pool: &mut MuseGpuKvPool,
    scratch: &mut MuseGpuScratch,
    cublas: Option<&CublasHandle>,
    cfg: &MuseConfig,
    slot: usize,
    tokens: &[i32],
    use_int8_tc: bool,
    prefer_f16_tc_prefill: bool,
    stream: &CudaStream,
) -> Result<Vec<Vec<f32>>, String> {
    if tokens.is_empty() {
        return Err("extract_layer_residuals_gpu requires non-empty tokens".to_string());
    }
    if slot >= kv_pool.max_slots {
        return Err(format!("extract_layer_residuals_gpu invalid slot={slot}"));
    }
    kv_pool.clear_slot(slot);
    let d = cfg.hidden_size;
    let total_m = tokens.len();
    let positions: Vec<i32> = (0..total_m).map(|i| i as i32).collect();
    let safe_swa_chunk = if kv_pool.swa_ring_slots >= kv_pool.full_slots_per_seq {
        PREFILL_CHUNK_MAX
    } else {
        kv_pool
            .swa_ring_slots
            .saturating_sub(kv_pool.swa_window)
            .max(1)
    };
    let max_chunk = PREFILL_CHUNK_MAX.min(safe_swa_chunk);
    let mut chunk_start = 0usize;
    let mut out_residuals = Vec::with_capacity(cfg.n_layers);
    let mut dummy_ckpts = BTreeMap::new();

    while chunk_start < total_m {
        let chunk_len = (total_m - chunk_start).min(max_chunk);
        let chunk_end = chunk_start + chunk_len;
        let chunk_toks = &tokens[chunk_start..chunk_end];
        let chunk_pos = &positions[chunk_start..chunk_end];
        for &p in chunk_pos {
            if p < 0 || (p as usize) >= kv_pool.full_slots_per_seq {
                return Err(format!(
                    "extract_layer_residuals_gpu pos={p} exceeds GPU full KV capacity {}",
                    kv_pool.full_slots_per_seq
                ));
            }
        }
        scratch.d_pos.upload_async(chunk_pos, stream)?;
        match &weights.token_embd {
            TokenEmbdStorage::Gpu {
                buf,
                embed_code,
                vocab_size,
                ..
            } => {
                scratch.d_tok_ids.upload_async(chunk_toks, stream)?;
                ptx.embed_gather_f32(
                    buf.as_device_ptr(),
                    scratch.d_tok_ids.as_device_ptr(),
                    scratch.d_h.as_device_ptr(),
                    chunk_len,
                    d,
                    *vocab_size,
                    *embed_code,
                    stream,
                )?;
            }
            TokenEmbdStorage::Host { .. } => {
                let need = chunk_len * d;
                weights
                    .token_embd
                    .lookup_host_into(chunk_toks, &mut scratch.h_embd_stage[..need])?;
                scratch
                    .d_h
                    .upload_async(&scratch.h_embd_stage[..need], stream)?;
            }
        }
        let gemm = MuseGemmCtx {
            cublas,
            d_x_f16: scratch.d_x_f16.as_device_ptr(),
            d_w_f16: scratch.d_w_f16.as_device_ptr(),
            w_f16_max_elems: scratch.w_f16_max_elems,
            x_f16_max_elems: scratch.x_f16_max_elems,
            use_int8_tc,
            prefer_f16_tc_prefill,
            allow_cublas: true,
        };
        if chunk_end == total_m {
            run_target_layers_with_checkpoints(
                ptx,
                None,
                false,
                weights,
                kv_pool,
                scratch,
                cfg,
                &gemm,
                chunk_len,
                slot,
                &[],
                stream,
                &mut dummy_ckpts,
                Some(&mut out_residuals),
            )?;
        } else {
            run_target_layers_on_stream(
                ptx,
                None,
                false,
                false,
                weights,
                kv_pool,
                scratch,
                cfg,
                &gemm,
                chunk_len,
                Some(slot),
                1,
                1,
                &[],
                stream,
            )?;
        }
        if let Some(&lp) = chunk_pos.last() {
            let nl = (lp as usize).saturating_add(1);
            if nl > kv_pool.slot_lens[slot] {
                kv_pool.slot_lens[slot] = nl;
            }
        }
        chunk_start = chunk_end;
    }
    Ok(out_residuals)
}
