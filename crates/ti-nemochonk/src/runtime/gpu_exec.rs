use std::collections::BTreeMap;
use std::time::Instant;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaBuffer, CudaContext, CudaStream};
use ti_format::gguf::GgmlType;

use crate::config::{NemoChonkConfig, NemoChonkKvQuant, NEMOCHONK_DEFAULT_L2_EPS};
use crate::cpu_moe::{CpuMoePrecision, CpuMoeScratch, NemochonkCpuMoeDispatcher};
use crate::forward_cpu::RawWeightMatrix;
use crate::ptx::{
    NemoChonkPtx, NcMoeTopKDesc, NC_BLOCK_Q8_1_BYTES, NC_MOE_TOPK_MAX, NC_Q8_0_BLOCK_BYTES,
};
use crate::repack_r4::NemochonkCpuArena;
use crate::vcache::NemoChonkVcache;

use super::gpu_weights::{
    alloc_tracked, GpuFfnWeights, GpuGdpWeights, GpuLatentMoeWeights, GpuMixerWeights,
    GpuModelWeights, GpuMqaDsaWeights,
};

pub const MAX_MQA_SPLITS: usize = 8;

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuStepTimings {
    pub gpu_moe_us: u64,
    pub cpu_moe_us: u64,
    pub attn_router_us: u64,
    pub head_us: u64,
    pub vram_hits: u64,
    pub zone_a_hits: u64,
    pub zone_a_bytes_read: u64,
    pub wdown_skipped_cols: u64,
    pub wdown_total_cols: u64,
}

#[derive(Clone, Debug)]
pub struct GpuStepTrace {
    pub h_final: Vec<f32>,
    pub logits: Vec<f32>,
    pub checkpoints: BTreeMap<String, Vec<f32>>,
    pub moe_topk: BTreeMap<usize, Vec<(usize, f32)>>,
    pub timings: GpuStepTimings,
}

pub struct GpuSlotState {
    pub gdp_conv_states: Vec<CudaBuffer>,
    pub gdp_s_states: Vec<CudaBuffer>,
    pub gdp_layer_slot: Vec<Option<usize>>,
    pub d_gdp_conv_ptrs: CudaBuffer,
    pub d_gdp_s_ptrs: CudaBuffer,
    pub mqa_k_caches: Vec<CudaBuffer>,
    pub mqa_v_caches: Vec<CudaBuffer>,
    pub mqa_idx_k_caches: Vec<CudaBuffer>,
    pub mqa_layer_slot: Vec<Option<usize>>,
    pub mtp_k_cache: Option<CudaBuffer>,
    pub mtp_v_cache: Option<CudaBuffer>,
    pub mtp_idx_k_cache: Option<CudaBuffer>,
    pub max_context: usize,
    pub kv_quant: NemoChonkKvQuant,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub last_h_final: Vec<f32>,
    pub in_use: bool,
}

fn kv_row_bytes(dim: usize, kv_quant: NemoChonkKvQuant) -> Result<usize, String> {
    match kv_quant {
        NemoChonkKvQuant::F16 => Ok(dim.saturating_mul(2)),
        NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => {
            if dim % 32 != 0 {
                return Err(format!("Q8 KV cache requires dim % 32 == 0, got {dim}"));
            }
            Ok((dim / 32).saturating_mul(NC_Q8_0_BLOCK_BYTES))
        }
    }
}

impl GpuSlotState {
    pub fn allocate(
        ctx: &CudaContext,
        stream: &CudaStream,
        cfg: &NemoChonkConfig,
        max_context: usize,
        kv_quant: NemoChonkKvQuant,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let block_count = cfg.block_count();
        let conv_ch = cfg.gdp_conv_channels();
        let conv_bytes = (cfg.ssm_conv_kernel.saturating_sub(1))
            .saturating_mul(conv_ch)
            .saturating_mul(4);
        let s_bytes = cfg
            .ssm_group_count
            .saturating_mul(cfg.gdp_v_head_dim())
            .saturating_mul(cfg.ssm_state_size)
            .saturating_mul(4);

        let kv_row_b = kv_row_bytes(cfg.head_dim, kv_quant)?;
        let v_row_b = kv_row_bytes(cfg.value_head_dim, kv_quant)?;
        let idx_row_b = kv_row_bytes(cfg.indexer_head_dim, kv_quant)?;
        let k_cache_b = max_context.saturating_mul(kv_row_b);
        let v_cache_b = max_context.saturating_mul(v_row_b);
        let idx_cache_b = max_context.saturating_mul(idx_row_b);

        let mut gdp_conv_states = Vec::new();
        let mut gdp_s_states = Vec::new();
        let mut gdp_layer_slot = vec![None; block_count];
        let mut mqa_k_caches = Vec::new();
        let mut mqa_v_caches = Vec::new();
        let mut mqa_idx_k_caches = Vec::new();
        let mut mqa_layer_slot = vec![None; block_count];

        for il in 0..cfg.n_layer {
            if cfg.is_gdp_layer(il) {
                let slot = gdp_conv_states.len();
                let cbuf = alloc_tracked(ctx, conv_bytes, vram_used, vram_cap)?;
                cbuf.memset_zero_async(0, conv_bytes, stream)?;
                let sbuf = alloc_tracked(ctx, s_bytes, vram_used, vram_cap)?;
                sbuf.memset_zero_async(0, s_bytes, stream)?;
                gdp_conv_states.push(cbuf);
                gdp_s_states.push(sbuf);
                gdp_layer_slot[il] = Some(slot);
            } else {
                let slot = mqa_k_caches.len();
                let kbuf = alloc_tracked(ctx, k_cache_b, vram_used, vram_cap)?;
                let vbuf = alloc_tracked(ctx, v_cache_b, vram_used, vram_cap)?;
                let ibuf = alloc_tracked(ctx, idx_cache_b, vram_used, vram_cap)?;
                mqa_k_caches.push(kbuf);
                mqa_v_caches.push(vbuf);
                mqa_idx_k_caches.push(ibuf);
                mqa_layer_slot[il] = Some(slot);
            }
        }

        let conv_ptrs_h: Vec<u64> = gdp_conv_states
            .iter()
            .map(CudaBuffer::as_device_ptr)
            .collect();
        let s_ptrs_h: Vec<u64> = gdp_s_states
            .iter()
            .map(CudaBuffer::as_device_ptr)
            .collect();
        let d_gdp_conv_ptrs = alloc_tracked(
            ctx,
            conv_ptrs_h.len().max(1).saturating_mul(8),
            vram_used,
            vram_cap,
        )?;
        let d_gdp_s_ptrs = alloc_tracked(
            ctx,
            s_ptrs_h.len().max(1).saturating_mul(8),
            vram_used,
            vram_cap,
        )?;
        if !conv_ptrs_h.is_empty() {
            d_gdp_conv_ptrs.upload_async(&conv_ptrs_h, stream)?;
            d_gdp_s_ptrs.upload_async(&s_ptrs_h, stream)?;
        }

        let (mtp_k_cache, mtp_v_cache, mtp_idx_k_cache) = if cfg.has_mtp() {
            (
                Some(alloc_tracked(ctx, k_cache_b, vram_used, vram_cap)?),
                Some(alloc_tracked(ctx, v_cache_b, vram_used, vram_cap)?),
                Some(alloc_tracked(ctx, idx_cache_b, vram_used, vram_cap)?),
            )
        } else {
            (None, None, None)
        };

        Ok(Self {
            gdp_conv_states,
            gdp_s_states,
            gdp_layer_slot,
            d_gdp_conv_ptrs,
            d_gdp_s_ptrs,
            mqa_k_caches,
            mqa_v_caches,
            mqa_idx_k_caches,
            mqa_layer_slot,
            mtp_k_cache,
            mtp_v_cache,
            mtp_idx_k_cache,
            max_context,
            kv_quant,
            seq_len: 0,
            mtp_seq_len: 0,
            last_h_final: vec![0.0f32; cfg.n_embd],
            in_use: false,
        })
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), String> {
        for b in &self.gdp_conv_states {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        for b in &self.gdp_s_states {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        self.seq_len = 0;
        self.mtp_seq_len = 0;
        self.last_h_final.fill(0.0);
        Ok(())
    }
}

pub struct GpuGdpSnapshotSet {
    pub conv_bufs: Vec<CudaBuffer>,
    pub s_bufs: Vec<CudaBuffer>,
    pub d_conv_ptrs: CudaBuffer,
    pub d_s_ptrs: CudaBuffer,
    pub h_final: Vec<f32>,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
}

pub struct GpuSpecSnapshots {
    pub sets: Vec<GpuGdpSnapshotSet>,
    pub n_gdp_layers: usize,
    pub conv_elems: u64,
    pub s_elems: u64,
}

impl GpuSpecSnapshots {
    pub fn allocate(
        ctx: &CudaContext,
        stream: &CudaStream,
        cfg: &NemoChonkConfig,
        count: usize,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let n_gdp = cfg.n_gdp_layers();
        let conv_elems =
            (cfg.ssm_conv_kernel.saturating_sub(1)).saturating_mul(cfg.gdp_conv_channels());
        let s_elems = cfg
            .ssm_group_count
            .saturating_mul(cfg.gdp_v_head_dim())
            .saturating_mul(cfg.ssm_state_size);
        let conv_bytes = conv_elems.saturating_mul(4);
        let s_bytes = s_elems.saturating_mul(4);

        let mut sets = Vec::with_capacity(count);
        for _ in 0..count {
            let mut conv_bufs = Vec::with_capacity(n_gdp);
            let mut s_bufs = Vec::with_capacity(n_gdp);
            for _ in 0..n_gdp {
                conv_bufs.push(alloc_tracked(ctx, conv_bytes, vram_used, vram_cap)?);
                s_bufs.push(alloc_tracked(ctx, s_bytes, vram_used, vram_cap)?);
            }
            let conv_ptrs_h: Vec<u64> = conv_bufs.iter().map(CudaBuffer::as_device_ptr).collect();
            let s_ptrs_h: Vec<u64> = s_bufs.iter().map(CudaBuffer::as_device_ptr).collect();
            let d_conv_ptrs = alloc_tracked(
                ctx,
                conv_ptrs_h.len().max(1).saturating_mul(8),
                vram_used,
                vram_cap,
            )?;
            let d_s_ptrs = alloc_tracked(
                ctx,
                s_ptrs_h.len().max(1).saturating_mul(8),
                vram_used,
                vram_cap,
            )?;
            if !conv_ptrs_h.is_empty() {
                d_conv_ptrs.upload_async(&conv_ptrs_h, stream)?;
                d_s_ptrs.upload_async(&s_ptrs_h, stream)?;
            }
            sets.push(GpuGdpSnapshotSet {
                conv_bufs,
                s_bufs,
                d_conv_ptrs,
                d_s_ptrs,
                h_final: vec![0.0f32; cfg.n_embd],
                seq_len: 0,
                mtp_seq_len: 0,
            });
        }
        Ok(Self {
            sets,
            n_gdp_layers: n_gdp,
            conv_elems: conv_elems as u64,
            s_elems: s_elems as u64,
        })
    }

    pub fn capture_from_slot(
        &mut self,
        ptx: &NemoChonkPtx,
        slot: &GpuSlotState,
        idx: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let n_sets = self.sets.len();
        let set = self
            .sets
            .get_mut(idx)
            .ok_or_else(|| format!("spec snapshot idx {idx} out of range {n_sets}"))?;
        if self.n_gdp_layers > 0 {
            ptx.gdp_checkpoint_layers(
                slot.d_gdp_conv_ptrs.as_device_ptr(),
                set.d_conv_ptrs.as_device_ptr(),
                self.n_gdp_layers,
                self.conv_elems,
                stream,
            )?;
            ptx.gdp_checkpoint_layers(
                slot.d_gdp_s_ptrs.as_device_ptr(),
                set.d_s_ptrs.as_device_ptr(),
                self.n_gdp_layers,
                self.s_elems,
                stream,
            )?;
        }
        set.h_final.copy_from_slice(&slot.last_h_final);
        set.seq_len = slot.seq_len;
        set.mtp_seq_len = slot.mtp_seq_len;
        Ok(())
    }

    pub fn restore_to_slot(
        &self,
        ptx: &NemoChonkPtx,
        slot: &mut GpuSlotState,
        idx: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let set = self
            .sets
            .get(idx)
            .ok_or_else(|| format!("spec snapshot idx {idx} out of range {}", self.sets.len()))?;
        if self.n_gdp_layers > 0 {
            ptx.gdp_checkpoint_layers(
                set.d_conv_ptrs.as_device_ptr(),
                slot.d_gdp_conv_ptrs.as_device_ptr(),
                self.n_gdp_layers,
                self.conv_elems,
                stream,
            )?;
            ptx.gdp_checkpoint_layers(
                set.d_s_ptrs.as_device_ptr(),
                slot.d_gdp_s_ptrs.as_device_ptr(),
                self.n_gdp_layers,
                self.s_elems,
                stream,
            )?;
        }
        slot.last_h_final.copy_from_slice(&set.h_final);
        slot.seq_len = set.seq_len;
        Ok(())
    }
}

pub struct GpuScratch {
    pub d_emb: CudaBuffer,
    pub d_streams: CudaBuffer,
    pub d_cur: CudaBuffer,
    pub d_shortcut: CudaBuffer,
    pub d_q: CudaBuffer,
    pub d_k: CudaBuffer,
    pub d_v: CudaBuffer,
    pub d_qkv_mixed: CudaBuffer,
    pub d_alpha: CudaBuffer,
    pub d_beta: CudaBuffer,
    pub d_gate: CudaBuffer,
    pub d_gdp_out: CudaBuffer,
    pub d_mixer_out: CudaBuffer,
    pub d_idx_q_ln: CudaBuffer,
    pub d_idx_q: CudaBuffer,
    pub d_idx_k: CudaBuffer,
    pub d_idx_k_ln: CudaBuffer,
    pub d_idx_w: CudaBuffer,
    pub d_dsa_scores: CudaBuffer,
    pub d_dsa_topk: CudaBuffer,
    pub d_mqa_out: CudaBuffer,
    pub d_part_m: CudaBuffer,
    pub d_part_l: CudaBuffer,
    pub d_part_o: CudaBuffer,
    pub d_ffn_mid: CudaBuffer,
    pub d_ffn_out: CudaBuffer,
    pub d_routed_out: CudaBuffer,
    pub d_router_logits: CudaBuffer,
    pub d_z_lat: CudaBuffer,
    pub d_z_q8_1: CudaBuffer,
    pub d_x_q8_1: CudaBuffer,
    pub d_moe_ids: CudaBuffer,
    pub d_moe_weights: CudaBuffer,
    pub d_moe_desc: CudaBuffer,
    pub d_moe_mid_q8_1: CudaBuffer,
    pub d_moe_tmp_down: CudaBuffer,
    pub d_cpu_miss_lat: CudaBuffer,
    pub d_y_lat: CudaBuffer,
    pub d_h_final: CudaBuffer,
    pub d_logits: CudaBuffer,
    pub d_pos: CudaBuffer,
    pub d_mtp_eh: CudaBuffer,
    pub d_mtp_x: CudaBuffer,
    pub d_mtp_res: CudaBuffer,
    pub d_mtp_prev_h: CudaBuffer,
    pub h_emb: Vec<f32>,
    pub h_z_lat: Vec<f32>,
    pub h_moe_ids: Vec<i32>,
    pub h_moe_weights: Vec<f32>,
    pub h_cpu_miss_lat: Vec<f32>,
    pub h_h_final: Vec<f32>,
    pub h_logits: Vec<f32>,
    pub cpu_moe_scratch: Option<CpuMoeScratch>,
}

impl GpuScratch {
    pub fn allocate(
        ctx: &CudaContext,
        cfg: &NemoChonkConfig,
        max_context: usize,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let d = cfg.n_embd;
        let s_cnt = cfg.wide_stream_count;
        let dl = cfg.moe_latent_size.max(32);
        let max_dense_ff = cfg
            .feed_forward_length
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        let max_exp_ff = cfg
            .expert_feed_forward_length
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        let max_ff = max_dense_ff.max(max_exp_ff).max(d);
        let max_q8_cols = max_ff
            .max(2 * d)
            .max(cfg.n_head * cfg.value_head_dim)
            .max(cfg.ssm_inner_size)
            .max(32);
        let max_q_dim = cfg.gdp_q_dim().max(cfg.n_head * cfg.head_dim).max(1);
        let max_k_dim = cfg.gdp_k_dim().max(cfg.head_dim).max(1);
        let max_v_dim = cfg.gdp_v_dim().max(cfg.value_head_dim).max(1);
        let conv_ch = cfg.gdp_conv_channels().max(1);
        let h_cnt = cfg.ssm_group_count.max(1);
        let r_cnt = cfg.ssm_num_householder.max(1);
        let inner = cfg.ssm_inner_size.max(1);
        let idx_h = cfg.indexer_n_head.max(1);
        let idx_d = cfg.indexer_head_dim.max(1);
        let top_k = cfg.indexer_top_k.max(1);

        let d_emb = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_streams = alloc_tracked(ctx, s_cnt * d * 4, vram_used, vram_cap)?;
        let d_cur = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_shortcut = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_q = alloc_tracked(ctx, max_q_dim * 4, vram_used, vram_cap)?;
        let d_k = alloc_tracked(ctx, max_k_dim * 4, vram_used, vram_cap)?;
        let d_v = alloc_tracked(ctx, max_v_dim * 4, vram_used, vram_cap)?;
        let d_qkv_mixed = alloc_tracked(ctx, conv_ch * 4, vram_used, vram_cap)?;
        let d_alpha = alloc_tracked(ctx, h_cnt * 4, vram_used, vram_cap)?;
        let d_beta = alloc_tracked(ctx, h_cnt * r_cnt * 4, vram_used, vram_cap)?;
        let d_gate = alloc_tracked(ctx, inner * 4, vram_used, vram_cap)?;
        let d_gdp_out = alloc_tracked(ctx, inner * 4, vram_used, vram_cap)?;
        let d_mixer_out = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_idx_q_ln = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_idx_q = alloc_tracked(ctx, idx_h * idx_d * 4, vram_used, vram_cap)?;
        let d_idx_k = alloc_tracked(ctx, idx_d * 4, vram_used, vram_cap)?;
        let d_idx_k_ln = alloc_tracked(ctx, idx_d * 4, vram_used, vram_cap)?;
        let d_idx_w = alloc_tracked(ctx, idx_h * 4, vram_used, vram_cap)?;
        let d_dsa_scores = alloc_tracked(ctx, max_context * 4, vram_used, vram_cap)?;
        let d_dsa_topk = alloc_tracked(ctx, top_k * 4, vram_used, vram_cap)?;
        let d_mqa_out = alloc_tracked(ctx, cfg.n_head.max(1) * cfg.value_head_dim.max(1) * 4, vram_used, vram_cap)?;
        let d_part_m = alloc_tracked(ctx, cfg.n_head.max(1) * MAX_MQA_SPLITS * 4, vram_used, vram_cap)?;
        let d_part_l = alloc_tracked(ctx, cfg.n_head.max(1) * MAX_MQA_SPLITS * 4, vram_used, vram_cap)?;
        let d_part_o = alloc_tracked(
            ctx,
            cfg.n_head.max(1) * MAX_MQA_SPLITS * cfg.value_head_dim.max(1) * 4,
            vram_used,
            vram_cap,
        )?;
        let d_ffn_mid = alloc_tracked(ctx, max_ff * 4, vram_used, vram_cap)?;
        let d_ffn_out = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_routed_out = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_router_logits = alloc_tracked(ctx, cfg.n_expert.max(1) * 4, vram_used, vram_cap)?;
        let d_z_lat = alloc_tracked(ctx, dl * 4, vram_used, vram_cap)?;
        let d_z_q8_1 = alloc_tracked(
            ctx,
            dl.div_ceil(32).saturating_mul(NC_BLOCK_Q8_1_BYTES),
            vram_used,
            vram_cap,
        )?;
        let d_x_q8_1 = alloc_tracked(
            ctx,
            max_q8_cols.div_ceil(32).saturating_mul(NC_BLOCK_Q8_1_BYTES),
            vram_used,
            vram_cap,
        )?;
        let d_moe_ids = alloc_tracked(ctx, NC_MOE_TOPK_MAX * 4, vram_used, vram_cap)?;
        let d_moe_weights = alloc_tracked(ctx, NC_MOE_TOPK_MAX * 4, vram_used, vram_cap)?;
        let d_moe_desc = alloc_tracked(ctx, core::mem::size_of::<NcMoeTopKDesc>(), vram_used, vram_cap)?;
        let d_moe_mid_q8_1 = alloc_tracked(
            ctx,
            NC_MOE_TOPK_MAX
                .saturating_mul(max_exp_ff.max(32).div_ceil(32))
                .saturating_mul(NC_BLOCK_Q8_1_BYTES),
            vram_used,
            vram_cap,
        )?;
        let d_moe_tmp_down = alloc_tracked(ctx, NC_MOE_TOPK_MAX * dl * 4, vram_used, vram_cap)?;
        let d_cpu_miss_lat = alloc_tracked(ctx, dl * 4, vram_used, vram_cap)?;
        let d_y_lat = alloc_tracked(ctx, dl * 4, vram_used, vram_cap)?;
        let d_h_final = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_logits = alloc_tracked(ctx, cfg.vocab_size * 4, vram_used, vram_cap)?;
        let d_pos = alloc_tracked(ctx, 4, vram_used, vram_cap)?;
        let d_mtp_eh = alloc_tracked(ctx, 2 * d * 4, vram_used, vram_cap)?;
        let d_mtp_x = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_mtp_res = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_mtp_prev_h = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;

        let cpu_moe_scratch = if max_exp_ff > 0 && cfg.moe_latent_size > 0 && cfg.moe_latent_size % 32 == 0 {
            Some(CpuMoeScratch::new(
                cfg.moe_latent_size,
                max_exp_ff,
                cfg.n_expert_used.max(1),
            )?)
        } else {
            None
        };

        Ok(Self {
            d_emb,
            d_streams,
            d_cur,
            d_shortcut,
            d_q,
            d_k,
            d_v,
            d_qkv_mixed,
            d_alpha,
            d_beta,
            d_gate,
            d_gdp_out,
            d_mixer_out,
            d_idx_q_ln,
            d_idx_q,
            d_idx_k,
            d_idx_k_ln,
            d_idx_w,
            d_dsa_scores,
            d_dsa_topk,
            d_mqa_out,
            d_part_m,
            d_part_l,
            d_part_o,
            d_ffn_mid,
            d_ffn_out,
            d_routed_out,
            d_router_logits,
            d_z_lat,
            d_z_q8_1,
            d_x_q8_1,
            d_moe_ids,
            d_moe_weights,
            d_moe_desc,
            d_moe_mid_q8_1,
            d_moe_tmp_down,
            d_cpu_miss_lat,
            d_y_lat,
            d_h_final,
            d_logits,
            d_pos,
            d_mtp_eh,
            d_mtp_x,
            d_mtp_res,
            d_mtp_prev_h,
            h_emb: vec![0.0f32; d],
            h_z_lat: vec![0.0f32; cfg.moe_latent_size.max(1)],
            h_moe_ids: vec![0i32; NC_MOE_TOPK_MAX],
            h_moe_weights: vec![0.0f32; NC_MOE_TOPK_MAX],
            h_cpu_miss_lat: vec![0.0f32; cfg.moe_latent_size.max(1)],
            h_h_final: vec![0.0f32; d],
            h_logits: vec![0.0f32; cfg.vocab_size],
            cpu_moe_scratch,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gdp_mixer_gpu(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    w: &GpuGdpWeights,
    conv_state: CUdeviceptr,
    s_state: CUdeviceptr,
    x_in: CUdeviceptr,
    out_dptr: CUdeviceptr,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let q_dim = cfg.gdp_q_dim();
    let k_dim = cfg.gdp_k_dim();
    let v_dim = cfg.gdp_v_dim();
    let x_q8 = sc.d_x_q8_1.as_device_ptr();

    w.attn_q.gemv(ptx, x_in, x_q8, sc.d_q.as_device_ptr(), 1, stream)?;
    w.attn_k.gemv(ptx, x_in, x_q8, sc.d_k.as_device_ptr(), 1, stream)?;
    w.attn_v.gemv(ptx, x_in, x_q8, sc.d_v.as_device_ptr(), 1, stream)?;
    w.ssm_alpha.gemv(ptx, x_in, x_q8, sc.d_alpha.as_device_ptr(), 1, stream)?;
    w.ssm_beta.gemv(ptx, x_in, x_q8, sc.d_beta.as_device_ptr(), 1, stream)?;
    w.attn_gate.gemv(ptx, x_in, x_q8, sc.d_gate.as_device_ptr(), 1, stream)?;

    ptx.gdp_conv1d_silu(
        sc.d_q.as_device_ptr(),
        sc.d_k.as_device_ptr(),
        sc.d_v.as_device_ptr(),
        w.ssm_conv1d.as_device_ptr(),
        conv_state,
        sc.d_qkv_mixed.as_device_ptr(),
        0,
        1,
        1,
        q_dim,
        k_dim,
        v_dim,
        stream,
    )?;

    ptx.gdp_step_fused(
        sc.d_qkv_mixed.as_device_ptr(),
        sc.d_alpha.as_device_ptr(),
        sc.d_beta.as_device_ptr(),
        w.ssm_dt_bias.as_device_ptr(),
        w.ssm_a.as_device_ptr(),
        sc.d_gate.as_device_ptr(),
        w.ssm_norm.as_device_ptr(),
        s_state,
        sc.d_gdp_out.as_device_ptr(),
        0,
        1,
        1,
        cfg.ssm_group_count,
        cfg.ssm_state_size,
        cfg.gdp_v_head_dim(),
        cfg.ssm_num_householder,
        cfg.ssm_decay_min,
        NEMOCHONK_DEFAULT_L2_EPS,
        cfg.rms_eps,
        stream,
    )?;

    w.attn_output
        .gemv(ptx, sc.d_gdp_out.as_device_ptr(), x_q8, out_dptr, 1, stream)
}

#[allow(clippy::too_many_arguments)]
fn run_mqa_dsa_mixer_gpu(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    w: &GpuMqaDsaWeights,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    idx_k_cache: CUdeviceptr,
    kv_quant: NemoChonkKvQuant,
    pos: usize,
    x_in: CUdeviceptr,
    out_dptr: CUdeviceptr,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let pos_i32 = [pos as i32];
    sc.d_pos.upload_async(&pos_i32, stream)?;

    w.attn_q.gemv(ptx, x_in, x_q8, sc.d_q.as_device_ptr(), 1, stream)?;
    w.attn_k.gemv(ptx, x_in, x_q8, sc.d_k.as_device_ptr(), 1, stream)?;
    w.attn_v.gemv(ptx, x_in, x_q8, sc.d_v.as_device_ptr(), 1, stream)?;

    w.idx_attn_k.gemv(ptx, x_in, x_q8, sc.d_idx_k.as_device_ptr(), 1, stream)?;
    ptx.layernorm_f32(
        sc.d_idx_k.as_device_ptr(),
        w.idx_k_norm_w.as_device_ptr(),
        w.idx_k_norm_b.as_device_ptr(),
        sc.d_idx_k_ln.as_device_ptr(),
        1,
        cfg.indexer_head_dim,
        cfg.ln_eps,
        stream,
    )?;

    match kv_quant {
        NemoChonkKvQuant::F16 => {
            ptx.kv_append_f16(
                sc.d_k.as_device_ptr(),
                sc.d_v.as_device_ptr(),
                k_cache,
                v_cache,
                sc.d_pos.as_device_ptr(),
                1,
                cfg.head_dim,
                stream,
            )?;
            ptx.kv_append_f16(
                sc.d_idx_k_ln.as_device_ptr(),
                0,
                idx_k_cache,
                0,
                sc.d_pos.as_device_ptr(),
                1,
                cfg.indexer_head_dim,
                stream,
            )?;
        }
        NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => {
            ptx.kv_append_q8_0(
                sc.d_k.as_device_ptr(),
                sc.d_v.as_device_ptr(),
                k_cache,
                v_cache,
                sc.d_pos.as_device_ptr(),
                1,
                cfg.head_dim,
                stream,
            )?;
            ptx.kv_append_q8_0(
                sc.d_idx_k_ln.as_device_ptr(),
                0,
                idx_k_cache,
                0,
                sc.d_pos.as_device_ptr(),
                1,
                cfg.indexer_head_dim,
                stream,
            )?;
        }
    }

    let n_kv = pos + 1;
    let use_sparse = n_kv > cfg.indexer_top_k;
    let topk_ptr = if use_sparse {
        ptx.layernorm_f32(
            x_in,
            w.idx_q_norm_w.as_device_ptr(),
            w.idx_q_norm_b.as_device_ptr(),
            sc.d_idx_q_ln.as_device_ptr(),
            1,
            cfg.n_embd,
            cfg.ln_eps,
            stream,
        )?;
        w.idx_attn_q_b.gemv(
            ptx,
            sc.d_idx_q_ln.as_device_ptr(),
            x_q8,
            sc.d_idx_q.as_device_ptr(),
            1,
            stream,
        )?;
        w.idx_proj.gemv(ptx, x_in, x_q8, sc.d_idx_w.as_device_ptr(), 1, stream)?;
        match kv_quant {
            NemoChonkKvQuant::F16 => ptx.dsa_indexer_score_f16(
                sc.d_idx_q.as_device_ptr(),
                idx_k_cache,
                sc.d_idx_w.as_device_ptr(),
                sc.d_pos.as_device_ptr(),
                sc.d_dsa_scores.as_device_ptr(),
                1,
                n_kv,
                cfg.indexer_n_head,
                cfg.indexer_head_dim,
                stream,
            )?,
            NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => ptx.dsa_indexer_score_q8_0(
                sc.d_idx_q.as_device_ptr(),
                idx_k_cache,
                sc.d_idx_w.as_device_ptr(),
                sc.d_pos.as_device_ptr(),
                sc.d_dsa_scores.as_device_ptr(),
                1,
                n_kv,
                cfg.indexer_n_head,
                cfg.indexer_head_dim,
                stream,
            )?,
        }
        ptx.dsa_topk_select(
            sc.d_dsa_scores.as_device_ptr(),
            sc.d_pos.as_device_ptr(),
            sc.d_dsa_topk.as_device_ptr(),
            1,
            n_kv,
            cfg.indexer_top_k,
            stream,
        )?;
        sc.d_dsa_topk.as_device_ptr()
    } else {
        0
    };

    let eff_kv = if use_sparse { cfg.indexer_top_k } else { n_kv };
    let n_splits = if eff_kv <= 128 {
        1
    } else {
        eff_kv.div_ceil(256).clamp(1, MAX_MQA_SPLITS)
    };
    match kv_quant {
        NemoChonkKvQuant::F16 => ptx.mqa_attn_f16(
            sc.d_q.as_device_ptr(),
            k_cache,
            v_cache,
            sc.d_pos.as_device_ptr(),
            topk_ptr,
            sc.d_mqa_out.as_device_ptr(),
            sc.d_part_m.as_device_ptr(),
            sc.d_part_l.as_device_ptr(),
            sc.d_part_o.as_device_ptr(),
            1,
            cfg.n_head,
            cfg.head_dim,
            cfg.indexer_top_k,
            n_splits,
            stream,
        )?,
        NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => ptx.mqa_attn_q8_0(
            sc.d_q.as_device_ptr(),
            k_cache,
            v_cache,
            sc.d_pos.as_device_ptr(),
            topk_ptr,
            sc.d_mqa_out.as_device_ptr(),
            sc.d_part_m.as_device_ptr(),
            sc.d_part_l.as_device_ptr(),
            sc.d_part_o.as_device_ptr(),
            1,
            cfg.n_head,
            cfg.head_dim,
            cfg.indexer_top_k,
            n_splits,
            stream,
        )?,
    }

    w.attn_output
        .gemv(ptx, sc.d_mqa_out.as_device_ptr(), x_q8, out_dptr, 1, stream)
}

#[allow(clippy::too_many_arguments)]
fn prepare_moe_routing_and_z(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    vcache: &NemoChonkVcache,
    moe: &GpuLatentMoeWeights,
    routed_in: CUdeviceptr,
    sc: &mut GpuScratch,
    stream: &CudaStream,
) -> Result<(NcMoeTopKDesc, Vec<(usize, f32)>, Vec<(usize, f32)>), String> {
    let top_k = cfg.n_expert_used;
    let dl = cfg.moe_latent_size;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();

    if moe.ffn_gate_inp.ty == GgmlType::F32 {
        ptx.moe_router_gemv_topk(
            moe.ffn_gate_inp.buf.as_device_ptr(),
            routed_in,
            moe.exp_probs_b.as_device_ptr(),
            sc.d_moe_ids.as_device_ptr(),
            sc.d_moe_weights.as_device_ptr(),
            1,
            cfg.n_embd,
            cfg.n_expert,
            top_k,
            cfg.router_bias_space,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
            stream,
        )?;
    } else {
        moe.ffn_gate_inp
            .gemv(ptx, routed_in, x_q8, sc.d_router_logits.as_device_ptr(), 1, stream)?;
        ptx.moe_router_topk(
            sc.d_router_logits.as_device_ptr(),
            moe.exp_probs_b.as_device_ptr(),
            sc.d_moe_ids.as_device_ptr(),
            sc.d_moe_weights.as_device_ptr(),
            1,
            cfg.n_expert,
            top_k,
            cfg.router_bias_space,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
            stream,
        )?;
    }

    moe.ffn_latent_down
        .gemv(ptx, routed_in, x_q8, sc.d_z_lat.as_device_ptr(), 1, stream)?;
    ptx.quantize_q8_1(sc.d_z_lat.as_device_ptr(), sc.d_z_q8_1.as_device_ptr(), 1, dl, stream)?;

    sc.d_moe_ids.download_async(&mut sc.h_moe_ids[..top_k], stream)?;
    sc.d_moe_weights
        .download_async(&mut sc.h_moe_weights[..top_k], stream)?;
    sc.d_z_lat.download_async(&mut sc.h_z_lat[..dl], stream)?;
    stream.synchronize()?;

    let mut desc = NcMoeTopKDesc::default();
    let mut cpu_misses = Vec::with_capacity(top_k);
    let mut all_selected = Vec::with_capacity(top_k);
    for j in 0..top_k {
        let eid = usize::try_from(sc.h_moe_ids[j])
            .map_err(|_| format!("negative routed expert id {}", sc.h_moe_ids[j]))?;
        let wt = sc.h_moe_weights[j];
        all_selected.push((eid, wt));
        if let Some((up_p, dn_p)) = weights.vram_experts.lookup_ptrs(vcache, moe.moe_idx, eid) {
            let h_idx = desc.n_hits as usize;
            if h_idx < NC_MOE_TOPK_MAX {
                desc.up_ptrs[h_idx] = up_p;
                desc.down_ptrs[h_idx] = dn_p;
                desc.weights[h_idx] = wt;
                desc.n_hits += 1;
            } else {
                cpu_misses.push((eid, wt));
            }
        } else {
            cpu_misses.push((eid, wt));
        }
    }

    Ok((desc, cpu_misses, all_selected))
}

#[allow(clippy::too_many_arguments)]
fn launch_gpu_moe_hits_and_shared(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    moe: &GpuLatentMoeWeights,
    desc: &NcMoeTopKDesc,
    shared_x_in: CUdeviceptr,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let dl = cfg.moe_latent_size;
    let fe = moe.expert_ff;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();

    moe.ffn_up_shexp.gemv_relu2(
        ptx,
        shared_x_in,
        x_q8,
        sc.d_ffn_mid.as_device_ptr(),
        1,
        cfg.relu2_tanh_clamp,
        stream,
    )?;
    moe.ffn_down_shexp
        .gemv(ptx, sc.d_ffn_mid.as_device_ptr(), x_q8, sc.d_ffn_out.as_device_ptr(), 1, stream)?;

    let n_hits = desc.n_hits as usize;
    if n_hits > 0 {
        let desc_arr = [*desc];
        sc.d_moe_desc.upload_async(&desc_arr, stream)?;
        let soa16 = weights.vram_experts.is_soa16(moe.moe_idx);
        ptx.moe_topk_mxfp4_up_relu2_q8(
            sc.d_moe_desc.as_device_ptr(),
            sc.d_z_q8_1.as_device_ptr(),
            sc.d_moe_mid_q8_1.as_device_ptr(),
            n_hits,
            fe,
            dl,
            cfg.relu2_tanh_clamp,
            soa16,
            stream,
        )?;
        ptx.moe_topk_mxfp4_down_p4(
            sc.d_moe_desc.as_device_ptr(),
            sc.d_moe_mid_q8_1.as_device_ptr(),
            sc.d_moe_tmp_down.as_device_ptr(),
            n_hits,
            dl,
            fe,
            soa16,
            stream,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_cpu_moe_misses(
    arena: Option<&NemochonkCpuArena>,
    layer_idx: usize,
    dl: usize,
    cpu_misses: &[(usize, f32)],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    pool: Option<&PinnedWorkerPool>,
    sc: &mut GpuScratch,
    timings: &mut GpuStepTimings,
) -> Result<bool, String> {
    if cpu_misses.is_empty() {
        return Ok(false);
    }
    let ar = arena.ok_or_else(|| {
        format!(
            "CPU MoE miss on blk.{layer_idx} ({} experts) but Zone-A arena is absent",
            cpu_misses.len()
        )
    })?;
    let csc = sc
        .cpu_moe_scratch
        .as_mut()
        .ok_or_else(|| "missing CpuMoeScratch for CPU MoE misses".to_string())?;
    let t0 = Instant::now();
    let dispatcher = NemochonkCpuMoeDispatcher::new(precision, relu2_clamp);
    let st = dispatcher.dispatch_m1(
        ar,
        layer_idx,
        &sc.h_z_lat[..dl],
        cpu_misses,
        &mut sc.h_cpu_miss_lat[..dl],
        false,
        csc,
        pool,
    )?;
    timings.cpu_moe_us = timings
        .cpu_moe_us
        .saturating_add(t0.elapsed().as_micros() as u64);
    timings.zone_a_hits = timings.zone_a_hits.saturating_add(st.experts_evaluated as u64);
    timings.zone_a_bytes_read = timings
        .zone_a_bytes_read
        .saturating_add(st.wdown_stats.bytes_read as u64);
    timings.wdown_skipped_cols = timings
        .wdown_skipped_cols
        .saturating_add(st.wdown_stats.skipped_cols as u64);
    timings.wdown_total_cols = timings
        .wdown_total_cols
        .saturating_add(st.wdown_stats.total_cols as u64);
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn finish_moe_combine_gpu(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    moe: &GpuLatentMoeWeights,
    n_hits: usize,
    has_cpu_miss: bool,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let dl = cfg.moe_latent_size;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let cpu_ptr = if has_cpu_miss {
        sc.d_cpu_miss_lat.upload_async(&sc.h_cpu_miss_lat[..dl], stream)?;
        sc.d_cpu_miss_lat.as_device_ptr()
    } else {
        0
    };
    ptx.moe_reduce_routed_norm_f32(
        sc.d_moe_tmp_down.as_device_ptr(),
        cpu_ptr,
        moe.ffn_routed_norm.as_device_ptr(),
        sc.d_y_lat.as_device_ptr(),
        n_hits,
        dl,
        cfg.rms_eps,
        stream,
    )?;
    moe.ffn_latent_up
        .gemv(ptx, sc.d_y_lat.as_device_ptr(), x_q8, sc.d_routed_out.as_device_ptr(), 1, stream)?;
    ptx.add_inplace_f32(
        sc.d_ffn_out.as_device_ptr(),
        sc.d_routed_out.as_device_ptr(),
        cfg.n_embd,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_token_gpu(
    ptx: &NemoChonkPtx,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&NemochonkCpuArena>,
    vcache: &mut NemoChonkVcache,
    slot: &mut GpuSlotState,
    sc: &mut GpuScratch,
    pool: Option<&PinnedWorkerPool>,
    token_id: u32,
    precision: CpuMoePrecision,
    collect_checkpoints: bool,
    stream: &CudaStream,
) -> Result<GpuStepTrace, String> {
    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count;
    let tok = token_id as usize;
    if tok >= cfg.vocab_size {
        return Err(format!(
            "forward_token_gpu token_id {tok} >= vocab_size {}",
            cfg.vocab_size
        ));
    }
    if slot.seq_len >= slot.max_context {
        return Err(format!(
            "forward_token_gpu seq_len {} >= max_context {}",
            slot.seq_len, slot.max_context
        ));
    }

    let pos = slot.seq_len;
    let mut timings = GpuStepTimings::default();
    let mut checkpoints: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut moe_topk: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
    let x_q8 = sc.d_x_q8_1.as_device_ptr();

    token_embd.dequant_row(tok, &mut sc.h_emb[..d])?;
    sc.d_emb.upload_async(&sc.h_emb[..d], stream)?;
    ptx.embed_broadcast_streams(
        sc.d_emb.as_device_ptr(),
        sc.d_streams.as_device_ptr(),
        1,
        d,
        s_cnt,
        stream,
    )?;

    for layer in &weights.layers {
        let il = layer.layer_idx;
        let t_layer = Instant::now();

        let shortcut_moe_plan = if let (GpuFfnWeights::LatentMoE(moe), Some(hc_moe_read)) =
            (&layer.ffn, &layer.hc_moe_read)
        {
            if let Some(pre_norm) = &moe.ffn_pre_exp_norm {
                ptx.hc_read_rmsnorm(
                    sc.d_streams.as_device_ptr(),
                    hc_moe_read.as_device_ptr(),
                    pre_norm.as_device_ptr(),
                    sc.d_shortcut.as_device_ptr(),
                    0,
                    1,
                    d,
                    s_cnt,
                    cfg.rms_eps,
                    stream,
                )?;
                let (desc, cpu_misses, selected) = prepare_moe_routing_and_z(
                    ptx,
                    cfg,
                    weights,
                    vcache,
                    moe,
                    sc.d_shortcut.as_device_ptr(),
                    sc,
                    stream,
                )?;
                timings.vram_hits = timings.vram_hits.saturating_add(desc.n_hits as u64);
                if collect_checkpoints {
                    moe_topk.insert(il, selected);
                }
                Some((desc, cpu_misses))
            } else {
                None
            }
        } else {
            None
        };

        ptx.hc_read_rmsnorm(
            sc.d_streams.as_device_ptr(),
            layer.hc_attn_read.as_device_ptr(),
            layer.attn_norm.as_device_ptr(),
            sc.d_cur.as_device_ptr(),
            0,
            1,
            d,
            s_cnt,
            cfg.rms_eps,
            stream,
        )?;

        match &layer.mixer {
            GpuMixerWeights::Gdp(g) => {
                let gslot = slot
                    .gdp_layer_slot
                    .get(il)
                    .and_then(|x| *x)
                    .ok_or_else(|| format!("missing GPU GDP slot for blk.{il}"))?;
                run_gdp_mixer_gpu(
                    ptx,
                    cfg,
                    g,
                    slot.gdp_conv_states[gslot].as_device_ptr(),
                    slot.gdp_s_states[gslot].as_device_ptr(),
                    sc.d_cur.as_device_ptr(),
                    sc.d_mixer_out.as_device_ptr(),
                    sc,
                    stream,
                )?;
            }
            GpuMixerWeights::MqaDsa(mqa) => {
                let mslot = slot
                    .mqa_layer_slot
                    .get(il)
                    .and_then(|x| *x)
                    .ok_or_else(|| format!("missing GPU MQA slot for blk.{il}"))?;
                run_mqa_dsa_mixer_gpu(
                    ptx,
                    cfg,
                    mqa,
                    slot.mqa_k_caches[mslot].as_device_ptr(),
                    slot.mqa_v_caches[mslot].as_device_ptr(),
                    slot.mqa_idx_k_caches[mslot].as_device_ptr(),
                    slot.kv_quant,
                    pos,
                    sc.d_cur.as_device_ptr(),
                    sc.d_mixer_out.as_device_ptr(),
                    sc,
                    stream,
                )?;
            }
        }

        ptx.hc_write_mix(
            sc.d_streams.as_device_ptr(),
            layer.hc_attn_mix.as_device_ptr(),
            layer.hc_attn_write.as_device_ptr(),
            sc.d_mixer_out.as_device_ptr(),
            1,
            d,
            s_cnt,
            stream,
        )?;
        timings.attn_router_us = timings
            .attn_router_us
            .saturating_add(t_layer.elapsed().as_micros() as u64);

        match &layer.ffn {
            GpuFfnWeights::None => {}
            GpuFfnWeights::Dense {
                ffn_norm,
                ffn_up,
                ffn_down,
                ..
            } => {
                let t_ffn = Instant::now();
                let wf = layer
                    .hc_ffn
                    .as_ref()
                    .ok_or_else(|| format!("missing hc_ffn on dense blk.{il}"))?;
                ptx.hc_read_rmsnorm(
                    sc.d_streams.as_device_ptr(),
                    wf.hc_ffn_read.as_device_ptr(),
                    ffn_norm.as_device_ptr(),
                    sc.d_cur.as_device_ptr(),
                    0,
                    1,
                    d,
                    s_cnt,
                    cfg.rms_eps,
                    stream,
                )?;
                ffn_up.gemv_relu2(
                    ptx,
                    sc.d_cur.as_device_ptr(),
                    x_q8,
                    sc.d_ffn_mid.as_device_ptr(),
                    1,
                    cfg.relu2_tanh_clamp,
                    stream,
                )?;
                ffn_down.gemv(
                    ptx,
                    sc.d_ffn_mid.as_device_ptr(),
                    x_q8,
                    sc.d_ffn_out.as_device_ptr(),
                    1,
                    stream,
                )?;
                ptx.hc_write_mix(
                    sc.d_streams.as_device_ptr(),
                    wf.hc_ffn_mix.as_device_ptr(),
                    wf.hc_ffn_write.as_device_ptr(),
                    sc.d_ffn_out.as_device_ptr(),
                    1,
                    d,
                    s_cnt,
                    stream,
                )?;
                timings.gpu_moe_us = timings
                    .gpu_moe_us
                    .saturating_add(t_ffn.elapsed().as_micros() as u64);
            }
            GpuFfnWeights::LatentMoE(moe) => {
                let t_moe = Instant::now();
                let wf = layer
                    .hc_ffn
                    .as_ref()
                    .ok_or_else(|| format!("missing hc_ffn on MoE blk.{il}"))?;
                ptx.hc_read_rmsnorm(
                    sc.d_streams.as_device_ptr(),
                    wf.hc_ffn_read.as_device_ptr(),
                    moe.ffn_norm.as_device_ptr(),
                    sc.d_cur.as_device_ptr(),
                    0,
                    1,
                    d,
                    s_cnt,
                    cfg.rms_eps,
                    stream,
                )?;
                let (desc, cpu_misses) = if let Some(plan) = shortcut_moe_plan {
                    plan
                } else {
                    let (desc, misses, selected) = prepare_moe_routing_and_z(
                        ptx,
                        cfg,
                        weights,
                        vcache,
                        moe,
                        sc.d_cur.as_device_ptr(),
                        sc,
                        stream,
                    )?;
                    timings.vram_hits = timings.vram_hits.saturating_add(desc.n_hits as u64);
                    if collect_checkpoints {
                        moe_topk.insert(il, selected);
                    }
                    (desc, misses)
                };

                launch_gpu_moe_hits_and_shared(
                    ptx,
                    cfg,
                    weights,
                    moe,
                    &desc,
                    sc.d_cur.as_device_ptr(),
                    sc,
                    stream,
                )?;

                let has_cpu_miss = eval_cpu_moe_misses(
                    arena,
                    il,
                    cfg.moe_latent_size,
                    &cpu_misses,
                    precision,
                    cfg.relu2_tanh_clamp,
                    pool,
                    sc,
                    &mut timings,
                )?;

                finish_moe_combine_gpu(
                    ptx,
                    cfg,
                    moe,
                    desc.n_hits as usize,
                    has_cpu_miss,
                    sc,
                    stream,
                )?;

                ptx.hc_write_mix(
                    sc.d_streams.as_device_ptr(),
                    wf.hc_ffn_mix.as_device_ptr(),
                    wf.hc_ffn_write.as_device_ptr(),
                    sc.d_ffn_out.as_device_ptr(),
                    1,
                    d,
                    s_cnt,
                    stream,
                )?;
                timings.gpu_moe_us = timings
                    .gpu_moe_us
                    .saturating_add(t_moe.elapsed().as_micros() as u64);
            }
        }

        if collect_checkpoints {
            let mut st_host = vec![0.0f32; s_cnt * d];
            sc.d_streams.download_async(&mut st_host, stream)?;
            stream.synchronize()?;
            checkpoints.insert(format!("l_out-{il}"), st_host);
        }
    }

    let t_head = Instant::now();
    ptx.hc_head_read_rmsnorm(
        sc.d_streams.as_device_ptr(),
        weights.hc_head_read.as_device_ptr(),
        weights.output_norm.as_device_ptr(),
        sc.d_h_final.as_device_ptr(),
        1,
        d,
        s_cnt,
        cfg.rms_eps,
        stream,
    )?;
    weights.output.gemv(
        ptx,
        sc.d_h_final.as_device_ptr(),
        x_q8,
        sc.d_logits.as_device_ptr(),
        1,
        stream,
    )?;
    sc.d_h_final.download_async(&mut sc.h_h_final[..d], stream)?;
    sc.d_logits
        .download_async(&mut sc.h_logits[..cfg.vocab_size], stream)?;
    stream.synchronize()?;
    timings.head_us = timings
        .head_us
        .saturating_add(t_head.elapsed().as_micros() as u64);

    slot.last_h_final.copy_from_slice(&sc.h_h_final[..d]);
    slot.seq_len += 1;

    if collect_checkpoints {
        checkpoints.insert("result_norm".to_string(), sc.h_h_final[..d].to_vec());
        checkpoints.insert(
            "result_output".to_string(),
            sc.h_logits[..cfg.vocab_size].to_vec(),
        );
    }

    Ok(GpuStepTrace {
        h_final: sc.h_h_final[..d].to_vec(),
        logits: sc.h_logits[..cfg.vocab_size].to_vec(),
        checkpoints,
        moe_topk,
        timings,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn forward_mtp_step_gpu(
    ptx: &NemoChonkPtx,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&NemochonkCpuArena>,
    vcache: &NemoChonkVcache,
    slot: &mut GpuSlotState,
    sc: &mut GpuScratch,
    pool: Option<&PinnedWorkerPool>,
    token_id: u32,
    prev_h: &[f32],
    precision: CpuMoePrecision,
    stream: &CudaStream,
) -> Result<(Vec<f32>, Vec<f32>, GpuStepTimings), String> {
    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    let tok = token_id as usize;
    if tok >= cfg.vocab_size {
        return Err(format!(
            "forward_mtp_step_gpu token_id {tok} >= vocab_size {}",
            cfg.vocab_size
        ));
    }
    if prev_h.len() != d {
        return Err(format!(
            "forward_mtp_step_gpu prev_h len {} != n_embd {d}",
            prev_h.len()
        ));
    }
    if slot.mtp_seq_len >= slot.max_context {
        return Err(format!(
            "forward_mtp_step_gpu mtp_seq_len {} >= max_context {}",
            slot.mtp_seq_len, slot.max_context
        ));
    }
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| "GPU model has no MTP blk.M weights".to_string())?;
    let (k_cache, v_cache, idx_cache) = match (
        &slot.mtp_k_cache,
        &slot.mtp_v_cache,
        &slot.mtp_idx_k_cache,
    ) {
        (Some(k), Some(v), Some(i)) => (k.as_device_ptr(), v.as_device_ptr(), i.as_device_ptr()),
        _ => return Err("GPU slot has no MTP KV caches".to_string()),
    };

    let mut timings = GpuStepTimings::default();
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let pos = slot.mtp_seq_len;

    token_embd.dequant_row(tok, &mut sc.h_emb[..d])?;
    sc.d_emb.upload_async(&sc.h_emb[..d], stream)?;
    sc.d_mtp_prev_h.upload_async(prev_h, stream)?;

    ptx.mtp_concat_rmsnorm_eh(
        sc.d_emb.as_device_ptr(),
        sc.d_mtp_prev_h.as_device_ptr(),
        mtp.nextn_enorm.as_device_ptr(),
        mtp.nextn_hnorm.as_device_ptr(),
        sc.d_mtp_eh.as_device_ptr(),
        0,
        1,
        d,
        cfg.rms_eps,
        stream,
    )?;

    mtp.nextn_eh_proj
        .gemv(ptx, sc.d_mtp_eh.as_device_ptr(), x_q8, sc.d_mtp_x.as_device_ptr(), 1, stream)?;

    ptx.rmsnorm_f32(
        sc.d_mtp_x.as_device_ptr(),
        mtp.attn_norm.as_device_ptr(),
        sc.d_cur.as_device_ptr(),
        1,
        d,
        cfg.rms_eps,
        stream,
    )?;

    run_mqa_dsa_mixer_gpu(
        ptx,
        cfg,
        &mtp.mixer,
        k_cache,
        v_cache,
        idx_cache,
        slot.kv_quant,
        pos,
        sc.d_cur.as_device_ptr(),
        sc.d_mixer_out.as_device_ptr(),
        sc,
        stream,
    )?;

    ptx.add2_f32(
        sc.d_mtp_x.as_device_ptr(),
        sc.d_mixer_out.as_device_ptr(),
        sc.d_mtp_res.as_device_ptr(),
        d,
        stream,
    )?;

    ptx.rmsnorm_f32(
        sc.d_mtp_res.as_device_ptr(),
        mtp.moe.ffn_norm.as_device_ptr(),
        sc.d_cur.as_device_ptr(),
        1,
        d,
        cfg.rms_eps,
        stream,
    )?;

    let routed_ptr = if let Some(pre_norm) = &mtp.moe.ffn_pre_exp_norm {
        ptx.rmsnorm_f32(
            sc.d_mtp_x.as_device_ptr(),
            pre_norm.as_device_ptr(),
            sc.d_shortcut.as_device_ptr(),
            1,
            d,
            cfg.rms_eps,
            stream,
        )?;
        sc.d_shortcut.as_device_ptr()
    } else {
        sc.d_cur.as_device_ptr()
    };

    let (desc, cpu_misses, _) = prepare_moe_routing_and_z(
        ptx, cfg, weights, vcache, &mtp.moe, routed_ptr, sc, stream,
    )?;
    timings.vram_hits = timings.vram_hits.saturating_add(desc.n_hits as u64);

    launch_gpu_moe_hits_and_shared(
        ptx,
        cfg,
        weights,
        &mtp.moe,
        &desc,
        sc.d_cur.as_device_ptr(),
        sc,
        stream,
    )?;

    let has_cpu_miss = eval_cpu_moe_misses(
        arena,
        mtp.layer_idx,
        cfg.moe_latent_size,
        &cpu_misses,
        precision,
        cfg.relu2_tanh_clamp,
        pool,
        sc,
        &mut timings,
    )?;

    finish_moe_combine_gpu(
        ptx,
        cfg,
        &mtp.moe,
        desc.n_hits as usize,
        has_cpu_miss,
        sc,
        stream,
    )?;

    ptx.add_inplace_f32(
        sc.d_mtp_res.as_device_ptr(),
        sc.d_ffn_out.as_device_ptr(),
        d,
        stream,
    )?;

    ptx.rmsnorm_f32(
        sc.d_mtp_res.as_device_ptr(),
        mtp.nextn_shared_head_norm.as_device_ptr(),
        sc.d_h_final.as_device_ptr(),
        1,
        d,
        cfg.rms_eps,
        stream,
    )?;

    weights.output.gemv(
        ptx,
        sc.d_h_final.as_device_ptr(),
        x_q8,
        sc.d_logits.as_device_ptr(),
        1,
        stream,
    )?;
    sc.d_h_final.download_async(&mut sc.h_h_final[..d], stream)?;
    sc.d_logits
        .download_async(&mut sc.h_logits[..cfg.vocab_size], stream)?;
    stream.synchronize()?;

    slot.mtp_seq_len += 1;
    Ok((
        sc.h_h_final[..d].to_vec(),
        sc.h_logits[..cfg.vocab_size].to_vec(),
        timings,
    ))
}
