use std::collections::BTreeMap;
use std::time::Instant;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::cublas::CublasHandle;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaBuffer, CudaContext, CudaEvent, CudaStream};
use ti_format::gguf::GgmlType;

use crate::config::NemoChonkConfig;
use crate::cpu_moe::{
    accumulate_span_expert_groups_parallel, CpuMoePrecision, SpanExpertGroup,
};
use crate::forward_cpu::RawWeightMatrix;
use crate::ptx::{Mxfp4WeightLayout, NemoChonkPtx, SpanExpertTcSpec, NC_MOE_TOPK_MAX};
use crate::repack_r4::{
    col_major_mxfp4_bytes, r4_matrix_bytes, NemochonkCpuArena, OptaneDaxDirectStore,
};
use crate::vcache::NemoChonkVcache;

use super::gpu_exec::{
    gdp_has_q8_proj, launch_gpu_shared_expert, launch_layer1_engram_graft_gpu,
    launch_layer_ffn_prefix_gpu, launch_moe_route_and_z_gpu, maybe_promote_vcache_layer,
    mqa_has_q8_proj, run_gdp_mixer_batch_gpu, run_mqa_core_attn_gpu, run_mqa_pre_attn_gpu,
    GpuBatchMode, GpuBatchOutput, GpuScratch, GpuSlotPool, GpuStepTimings, PinnedBuf,
    VcacheLayerPromoteMode,
};
use super::gpu_weights::{
    alloc_tracked, GpuFfnWeights, GpuMixerWeights, GpuModelWeights, GpuPoolSlab,
};
use super::span_prefill::{
    partition_span_misses_for_borrowed_owners, plan_span_layer_moe, select_span_vram_borrow_plan,
    BorrowedVramSlot, SpanActSlabLayout, SpanPrefillConfig, SpanVramBorrowPlan, VcacheBorrowState,
    DEFAULT_SPAN_BORROW_SLOTS, DEFAULT_SPAN_PREFILL_TOKENS,
};

const SPAN_CHUNK_EMB_MAX_CAP: usize = 512;

enum SpanActBacking<'a> {
    BorrowedPool {
        buf: &'a GpuPoolSlab,
        base_off: usize,
    },
    Dedicated(&'a CudaBuffer),
}

impl<'a> SpanActBacking<'a> {
    #[inline]
    fn ptr_at(&self, rel_off: usize) -> CUdeviceptr {
        match *self {
            Self::BorrowedPool { buf, base_off } => {
                buf.as_device_ptr() + base_off.saturating_add(rel_off) as u64
            }
            Self::Dedicated(buf) => buf.as_device_ptr() + rel_off as u64,
        }
    }

    #[inline]
    fn memset_zero_async(
        &self,
        rel_off: usize,
        nbytes: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match *self {
            Self::BorrowedPool { buf, base_off } => {
                buf.memset_zero_async(base_off.saturating_add(rel_off), nbytes, stream)
            }
            Self::Dedicated(buf) => buf.memset_zero_async(rel_off, nbytes, stream),
        }
    }

    #[inline]
    fn upload_at_async<T>(
        &self,
        rel_off: usize,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        match *self {
            Self::BorrowedPool { buf, base_off } => {
                buf.upload_at_async(base_off.saturating_add(rel_off), src, stream)
            }
            Self::Dedicated(buf) => buf.upload_at_async(rel_off, src, stream),
        }
    }
}

pub struct SpanPrefillGpuWorkspace {
    pub d_fallback_slab: Option<CudaBuffer>,
    pub dma_stream: CudaStream,
    pub dma_done_up: [CudaEvent; DEFAULT_SPAN_BORROW_SLOTS],
    pub dma_done_dn: [CudaEvent; DEFAULT_SPAN_BORROW_SLOTS],
    pub comp_done_up: [CudaEvent; DEFAULT_SPAN_BORROW_SLOTS],
    pub comp_done_dn: [CudaEvent; DEFAULT_SPAN_BORROW_SLOTS],
    pub slab_backup_done: CudaEvent,
    pub h_dma_stage: Vec<PinnedBuf<u8>>,
    pub h_borrow_backup: PinnedBuf<u8>,
    pub h_slab_backup: PinnedBuf<u8>,
    pub borrow_slot_stride: usize,
    pub h_span_row_ids: PinnedBuf<i32>,
    pub h_span_weights: PinnedBuf<f32>,
    pub h_span_streams: PinnedBuf<f32>,
    pub h_span_z_lat: PinnedBuf<f32>,
    pub h_span_cpu_y_lat: PinnedBuf<f32>,
    pub h_span_eids: PinnedBuf<i32>,
    pub h_span_topk_w: PinnedBuf<f32>,
    pub h_span_pos: PinnedBuf<i32>,
    pub h_span_lora_scales: PinnedBuf<f32>,
    pub h_span_steer_scales: PinnedBuf<f32>,
    pub h_span_h_final: PinnedBuf<f32>,
    pub h_chunk_tok_offsets: PinnedBuf<i32>,
    pub h_chunk_tok_counts: PinnedBuf<i32>,
    pub h_chunk_emb: [PinnedBuf<f32>; 2],
    pub emb_h2d_done: [CudaEvent; 2],
    pub chunk_emb_cap: usize,
    pub borrow_state: VcacheBorrowState,
    pub span_cap: usize,
    pub host_cap: usize,
    pub stage_bytes: usize,
    pub vram_cap: usize,
    pub base_vram_used: usize,
}

impl SpanPrefillGpuWorkspace {
    pub fn allocate(
        ctx: &CudaContext,
        cfg: &NemoChonkConfig,
        weights: &GpuModelWeights,
        span_cap: usize,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let cap = span_cap.max(1);
        let init_host_cap = cap.min(DEFAULT_SPAN_PREFILL_TOKENS).max(1);
        let d = cfg.n_embd;
        let s_cnt = cfg.wide_stream_count;
        let dl = cfg.moe_latent_size.max(32);
        let top_k = cfg.n_expert_used.max(1).min(NC_MOE_TOPK_MAX);
        let assign_cap = init_host_cap.saturating_mul(top_k);
        let chunk_emb_cap = cap.min(SPAN_CHUNK_EMB_MAX_CAP).max(1);

        let mut max_stage_b = weights
            .vram_experts
            .max_exp_up_bytes
            .saturating_add(weights.vram_experts.max_exp_dn_bytes);
        for l in &weights.layers {
            if let GpuFfnWeights::LatentMoE(moe) = &l.ffn {
                let fe = moe.expert_ff;
                if fe > 0 && dl % 32 == 0 && fe % 32 == 0 {
                    let r4_b = r4_matrix_bytes(fe, dl).unwrap_or(0);
                    let col_b = col_major_mxfp4_bytes(dl, fe).unwrap_or(0);
                    let raw_up = weights
                        .vram_experts
                        .moe_up_bytes
                        .get(moe.moe_idx)
                        .copied()
                        .unwrap_or(0);
                    let raw_dn = weights
                        .vram_experts
                        .moe_down_bytes
                        .get(moe.moe_idx)
                        .copied()
                        .unwrap_or(0);
                    let up_max = raw_up.max(r4_b);
                    let dn_max = raw_dn.max(col_b);
                    max_stage_b = max_stage_b.max(up_max.saturating_add(dn_max));
                }
            }
        }
        let stage_bytes = max_stage_b.max(64);
        let borrow_slot_stride = weights
            .vram_experts
            .pool_strides
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(64);
        let dma_stream = ctx.new_stream()?;
        let dma_done_up = [
            ctx.new_event()?,
            ctx.new_event()?,
            ctx.new_event()?,
            ctx.new_event()?,
        ];
        let dma_done_dn = [
            ctx.new_event()?,
            ctx.new_event()?,
            ctx.new_event()?,
            ctx.new_event()?,
        ];
        let comp_done_up = [
            ctx.new_event()?,
            ctx.new_event()?,
            ctx.new_event()?,
            ctx.new_event()?,
        ];
        let comp_done_dn = [
            ctx.new_event()?,
            ctx.new_event()?,
            ctx.new_event()?,
            ctx.new_event()?,
        ];
        let slab_backup_done = ctx.new_event()?;
        let mut h_dma_stage = Vec::with_capacity(DEFAULT_SPAN_BORROW_SLOTS);
        for _ in 0..DEFAULT_SPAN_BORROW_SLOTS {
            h_dma_stage.push(PinnedBuf::alloc_zeroed(ctx, stage_bytes)?);
        }
        let h_borrow_backup = PinnedBuf::alloc_zeroed(
            ctx,
            DEFAULT_SPAN_BORROW_SLOTS.saturating_mul(borrow_slot_stride),
        )?;
        let h_slab_backup = PinnedBuf::alloc_zeroed(ctx, 0)?;
        let h_span_row_ids = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
        let h_span_weights = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
        let h_span_streams =
            PinnedBuf::alloc_zeroed(ctx, init_host_cap.saturating_mul(s_cnt).saturating_mul(d))?;
        let h_span_z_lat = PinnedBuf::alloc_zeroed(ctx, init_host_cap.saturating_mul(dl))?;
        let h_span_cpu_y_lat = PinnedBuf::alloc_zeroed(ctx, init_host_cap.saturating_mul(dl))?;
        let h_span_eids = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
        let h_span_topk_w = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
        let h_span_pos = PinnedBuf::alloc_zeroed(ctx, init_host_cap)?;
        let h_span_lora_scales = PinnedBuf::alloc_zeroed(ctx, init_host_cap)?;
        let h_span_steer_scales = PinnedBuf::alloc_zeroed(ctx, init_host_cap)?;
        let h_span_h_final = PinnedBuf::alloc_zeroed(ctx, init_host_cap.saturating_mul(d))?;
        let h_chunk_tok_offsets = PinnedBuf::alloc_zeroed(ctx, 1)?;
        let h_chunk_tok_counts = PinnedBuf::alloc_zeroed(ctx, init_host_cap)?;
        let h_chunk_emb = [
            PinnedBuf::alloc_zeroed(ctx, chunk_emb_cap.saturating_mul(d))?,
            PinnedBuf::alloc_zeroed(ctx, chunk_emb_cap.saturating_mul(d))?,
        ];
        let emb_h2d_done = [ctx.new_event()?, ctx.new_event()?];
        let base_vram_used = *vram_used;
        Ok(Self {
            d_fallback_slab: None,
            dma_stream,
            dma_done_up,
            dma_done_dn,
            comp_done_up,
            comp_done_dn,
            slab_backup_done,
            h_dma_stage,
            h_borrow_backup,
            h_slab_backup,
            borrow_slot_stride,
            h_span_row_ids,
            h_span_weights,
            h_span_streams,
            h_span_z_lat,
            h_span_cpu_y_lat,
            h_span_eids,
            h_span_topk_w,
            h_span_pos,
            h_span_lora_scales,
            h_span_steer_scales,
            h_span_h_final,
            h_chunk_tok_offsets,
            h_chunk_tok_counts,
            h_chunk_emb,
            emb_h2d_done,
            chunk_emb_cap,
            borrow_state: VcacheBorrowState::new(),
            span_cap: cap,
            host_cap: init_host_cap,
            stage_bytes,
            vram_cap,
            base_vram_used,
        })
    }

    fn ensure_host_capacity(
        &mut self,
        ctx: &CudaContext,
        cfg: &NemoChonkConfig,
        need_span: usize,
        need_slab_backup_bytes: usize,
    ) -> Result<(), String> {
        if need_span > self.span_cap {
            return Err(format!(
                "SpanPrefillGpuWorkspace need_span={need_span} exceeds span_cap={}",
                self.span_cap
            ));
        }
        if need_span > self.host_cap {
            let d = cfg.n_embd;
            let s_cnt = cfg.wide_stream_count;
            let dl = cfg.moe_latent_size.max(32);
            let top_k = cfg.n_expert_used.max(1).min(NC_MOE_TOPK_MAX);
            let assign_cap = need_span.saturating_mul(top_k);
            self.h_span_row_ids = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
            self.h_span_weights = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
            self.h_span_streams =
                PinnedBuf::alloc_zeroed(ctx, need_span.saturating_mul(s_cnt).saturating_mul(d))?;
            self.h_span_z_lat = PinnedBuf::alloc_zeroed(ctx, need_span.saturating_mul(dl))?;
            self.h_span_cpu_y_lat = PinnedBuf::alloc_zeroed(ctx, need_span.saturating_mul(dl))?;
            self.h_span_eids = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
            self.h_span_topk_w = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
            self.h_span_pos = PinnedBuf::alloc_zeroed(ctx, need_span)?;
            self.h_span_lora_scales = PinnedBuf::alloc_zeroed(ctx, need_span)?;
            self.h_span_steer_scales = PinnedBuf::alloc_zeroed(ctx, need_span)?;
            self.h_span_h_final = PinnedBuf::alloc_zeroed(ctx, need_span.saturating_mul(d))?;
            self.h_chunk_tok_counts = PinnedBuf::alloc_zeroed(ctx, need_span)?;
            self.host_cap = need_span;
        }
        if need_slab_backup_bytes > self.h_slab_backup.len() {
            self.h_slab_backup = PinnedBuf::alloc_zeroed(ctx, need_slab_backup_bytes)?;
        }
        Ok(())
    }

    fn ensure_fallback_slab(
        &mut self,
        ctx: &CudaContext,
        need_bytes: usize,
    ) -> Result<(), String> {
        let cur_bytes = self.d_fallback_slab.as_ref().map_or(0, CudaBuffer::bytes);
        if cur_bytes >= need_bytes {
            return Ok(());
        }
        self.d_fallback_slab = None;
        let mut tracked = self.base_vram_used;
        let buf = alloc_tracked(ctx, need_bytes, &mut tracked, self.vram_cap)?;
        self.d_fallback_slab = Some(buf);
        Ok(())
    }
}

#[inline]
fn span_tc_subbatch_cap(sc: &GpuScratch, dl: usize, fe: usize) -> usize {
    if dl == 0 || fe == 0 {
        return 0;
    }
    (sc.d_cur.bytes() / (dl.saturating_mul(2)))
        .min(sc.d_ffn_mid.bytes() / (fe.saturating_mul(4)))
        .min(sc.x_f16_max_elems / fe)
        .min(sc.d_routed_out.bytes() / (dl.saturating_mul(4)))
        .min(sc.max_batch)
}

#[allow(clippy::too_many_arguments)]
fn launch_span_expert_tc_chunked(
    ptx: &NemoChonkPtx,
    cublas: &CublasHandle,
    sc: &GpuScratch,
    d_span_z: CUdeviceptr,
    d_span_y_lat: CUdeviceptr,
    d_span_w_f16: CUdeviceptr,
    w_f16_max_elems: usize,
    up_layout: Mxfp4WeightLayout,
    down_layout: Mxfp4WeightLayout,
    d_w_up: CUdeviceptr,
    d_w_down: CUdeviceptr,
    d_row_ids_base: CUdeviceptr,
    d_weights_base: CUdeviceptr,
    n_tok: usize,
    dl: usize,
    fe: usize,
    relu2_clamp: f32,
    stream: &CudaStream,
) -> Result<(), String> {
    if n_tok == 0 {
        return Ok(());
    }
    let sub_m = span_tc_subbatch_cap(sc, dl, fe);
    if sub_m == 0 {
        return Err(format!("span_tc_subbatch_cap == 0 for dl={dl} fe={fe}"));
    }
    if w_f16_max_elems < fe.saturating_mul(dl) {
        return Err(format!(
            "d_span_w_f16 elems {w_f16_max_elems} < fe*dl {}",
            fe.saturating_mul(dl)
        ));
    }
    let mut off = 0usize;
    while off < n_tok {
        let cnt = (n_tok - off).min(sub_m);
        let spec = SpanExpertTcSpec {
            up_layout,
            down_layout,
            d_w_up,
            d_w_down,
            d_span_z,
            span_z_is_f16: true,
            d_row_ids: d_row_ids_base + (off.saturating_mul(4)) as u64,
            d_weights: d_weights_base + (off.saturating_mul(4)) as u64,
            d_span_y_lat,
            d_z_e_f16: sc.d_cur.as_device_ptr(),
            d_w_f16: d_span_w_f16,
            d_mid_f32: sc.d_ffn_mid.as_device_ptr(),
            d_mid_f16: sc.d_x_f16.as_device_ptr(),
            d_out_e_f32: sc.d_routed_out.as_device_ptr(),
            n_tok: cnt,
            dl,
            fe,
            relu2_clamp,
        };
        ptx.moe_span_expert_tc_f16(cublas, &spec, stream)?;
        off += cnt;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_span_expert_tc_split_join(
    ptx: &NemoChonkPtx,
    cublas: &CublasHandle,
    sc: &GpuScratch,
    d_span_z: CUdeviceptr,
    d_span_y_lat: CUdeviceptr,
    d_span_w_f16: CUdeviceptr,
    w_f16_max_elems: usize,
    up_layout: Mxfp4WeightLayout,
    down_layout: Mxfp4WeightLayout,
    d_w_up: CUdeviceptr,
    d_w_down: CUdeviceptr,
    d_row_ids_base: CUdeviceptr,
    d_weights_base: CUdeviceptr,
    n_tok: usize,
    dl: usize,
    fe: usize,
    relu2_clamp: f32,
    dma_done_up: &CudaEvent,
    dma_done_dn: &CudaEvent,
    comp_done_up: &CudaEvent,
    comp_done_dn: &CudaEvent,
    stream: &CudaStream,
) -> Result<(), String> {
    if n_tok == 0 {
        stream.wait_event(dma_done_up)?;
        comp_done_up.record(stream)?;
        stream.wait_event(dma_done_dn)?;
        comp_done_dn.record(stream)?;
        return Ok(());
    }
    let sub_m = span_tc_subbatch_cap(sc, dl, fe);
    if sub_m == 0 {
        return Err(format!("span_tc_subbatch_cap == 0 for dl={dl} fe={fe}"));
    }
    if w_f16_max_elems < fe.saturating_mul(dl) {
        return Err(format!(
            "d_span_w_f16 elems {w_f16_max_elems} < fe*dl {}",
            fe.saturating_mul(dl)
        ));
    }
    if n_tok <= sub_m {
        let spec = SpanExpertTcSpec {
            up_layout,
            down_layout,
            d_w_up,
            d_w_down,
            d_span_z,
            span_z_is_f16: true,
            d_row_ids: d_row_ids_base,
            d_weights: d_weights_base,
            d_span_y_lat,
            d_z_e_f16: sc.d_cur.as_device_ptr(),
            d_w_f16: d_span_w_f16,
            d_mid_f32: sc.d_ffn_mid.as_device_ptr(),
            d_mid_f16: sc.d_x_f16.as_device_ptr(),
            d_out_e_f32: sc.d_routed_out.as_device_ptr(),
            n_tok,
            dl,
            fe,
            relu2_clamp,
        };
        stream.wait_event(dma_done_up)?;
        ptx.moe_span_expert_tc_up_f16(cublas, &spec, stream)?;
        comp_done_up.record(stream)?;
        stream.wait_event(dma_done_dn)?;
        ptx.moe_span_expert_tc_down_f16(cublas, &spec, stream)?;
        comp_done_dn.record(stream)?;
        return Ok(());
    }
    stream.wait_event(dma_done_up)?;
    stream.wait_event(dma_done_dn)?;
    let mut off = 0usize;
    while off < n_tok {
        let cnt = (n_tok - off).min(sub_m);
        let spec = SpanExpertTcSpec {
            up_layout,
            down_layout,
            d_w_up,
            d_w_down,
            d_span_z,
            span_z_is_f16: true,
            d_row_ids: d_row_ids_base + (off.saturating_mul(4)) as u64,
            d_weights: d_weights_base + (off.saturating_mul(4)) as u64,
            d_span_y_lat,
            d_z_e_f16: sc.d_cur.as_device_ptr(),
            d_w_f16: d_span_w_f16,
            d_mid_f32: sc.d_ffn_mid.as_device_ptr(),
            d_mid_f16: sc.d_x_f16.as_device_ptr(),
            d_out_e_f32: sc.d_routed_out.as_device_ptr(),
            n_tok: cnt,
            dl,
            fe,
            relu2_clamp,
        };
        ptx.moe_span_expert_tc_up_f16(cublas, &spec, stream)?;
        ptx.moe_span_expert_tc_down_f16(cublas, &spec, stream)?;
        off += cnt;
    }
    comp_done_up.record(stream)?;
    comp_done_dn.record(stream)?;
    Ok(())
}

#[derive(Clone, Copy)]
struct StagedPcieExpert {
    up_layout: Mxfp4WeightLayout,
    dn_layout: Mxfp4WeightLayout,
    up_len: usize,
    dn_len: usize,
    za_exps: u64,
    za_bytes: u64,
    dax_exps: u64,
}

#[allow(clippy::too_many_arguments)]
fn stage_pcie_expert_into_buf(
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    n_il: usize,
    moe_idx: usize,
    eid: usize,
    vram_up_layout: Mxfp4WeightLayout,
    vram_dn_layout: Mxfp4WeightLayout,
    raw_up_b: usize,
    raw_dn_b: usize,
    up_slot_bytes: usize,
    borrow_plan: &SpanVramBorrowPlan,
    h_borrow_backup: &[u8],
    borrow_slot_stride: usize,
    h_slab_backup: &[u8],
    stage_buf: &mut [u8],
) -> Result<StagedPcieExpert, String> {
    if let Some(bi) = borrow_plan
        .pcie_slots
        .iter()
        .position(|b| b.owner_moe_idx == moe_idx && b.owner_eid == eid)
    {
        let bak_off = bi.saturating_mul(borrow_slot_stride);
        let bak_end = bak_off.saturating_add(raw_up_b).saturating_add(raw_dn_b);
        let end = up_slot_bytes.saturating_add(raw_dn_b);
        if raw_up_b > up_slot_bytes
            || end > stage_buf.len()
            || bak_end > h_borrow_backup.len()
            || raw_up_b.saturating_add(raw_dn_b) > borrow_slot_stride
        {
            return Err(format!(
                "span backup stage overflow bi={bi} up={raw_up_b} dn={raw_dn_b} up_slot={up_slot_bytes} stride={borrow_slot_stride} cap={}",
                stage_buf.len()
            ));
        }
        stage_buf[..raw_up_b].copy_from_slice(&h_borrow_backup[bak_off..bak_off + raw_up_b]);
        stage_buf[up_slot_bytes..end]
            .copy_from_slice(&h_borrow_backup[bak_off + raw_up_b..bak_end]);
        return Ok(StagedPcieExpert {
            up_layout: vram_up_layout,
            dn_layout: vram_dn_layout,
            up_len: raw_up_b,
            dn_len: raw_dn_b,
            za_exps: 0,
            za_bytes: 0,
            dax_exps: 0,
        });
    }
    if let (Some(sb), Some(rel_slot)) = (
        borrow_plan.slab,
        borrow_plan.lookup_slab_owner_rel_slot(moe_idx, eid),
    ) {
        let bak_off = rel_slot.saturating_mul(sb.slot_stride);
        let bak_end = bak_off.saturating_add(raw_up_b).saturating_add(raw_dn_b);
        let end = up_slot_bytes.saturating_add(raw_dn_b);
        if raw_up_b > up_slot_bytes
            || end > stage_buf.len()
            || bak_end > h_slab_backup.len()
            || raw_up_b.saturating_add(raw_dn_b) > sb.slot_stride
        {
            return Err(format!(
                "span slab backup stage overflow rel={rel_slot} up={raw_up_b} dn={raw_dn_b} up_slot={up_slot_bytes} stride={} cap={}",
                sb.slot_stride,
                stage_buf.len()
            ));
        }
        stage_buf[..raw_up_b].copy_from_slice(&h_slab_backup[bak_off..bak_off + raw_up_b]);
        stage_buf[up_slot_bytes..end].copy_from_slice(&h_slab_backup[bak_off + raw_up_b..bak_end]);
        return Ok(StagedPcieExpert {
            up_layout: vram_up_layout,
            dn_layout: vram_dn_layout,
            up_len: raw_up_b,
            dn_len: raw_dn_b,
            za_exps: 0,
            za_bytes: 0,
            dax_exps: 0,
        });
    }
    if let Some(view) = arena.and_then(|a| a.get_expert(n_il, eid)) {
        let up_b = core::mem::size_of_val(view.w_up_r4);
        let dn_b = view.w_down_col.data.len();
        let end = up_slot_bytes.saturating_add(dn_b);
        if up_b > up_slot_bytes || end > stage_buf.len() {
            return Err(format!(
                "span DMA stage overflow up_b={up_b} up_slot={up_slot_bytes} end={end} cap={}",
                stage_buf.len()
            ));
        }
        // SAFETY: BlockMxfp4R4 is POD #[repr(C)] with align 1 and up_b == size_of_val(view.w_up_r4).
        let up_bytes =
            unsafe { core::slice::from_raw_parts(view.w_up_r4.as_ptr() as *const u8, up_b) };
        stage_buf[..up_b].copy_from_slice(up_bytes);
        stage_buf[up_slot_bytes..end].copy_from_slice(view.w_down_col.data);
        return Ok(StagedPcieExpert {
            up_layout: Mxfp4WeightLayout::R4,
            dn_layout: Mxfp4WeightLayout::ColMajor,
            up_len: up_b,
            dn_len: dn_b,
            za_exps: 1,
            za_bytes: up_b.saturating_add(dn_b) as u64,
            dax_exps: 0,
        });
    }
    if let Some(dax_s) = dax {
        let Some(view) = dax_s.get_expert_checked(n_il, eid)? else {
            return Err(format!(
                "span prefill missing DAX expert blk.{n_il} eid={eid}"
            ));
        };
        let up_b = view.raw_w_up.len();
        let dn_b = view.raw_w_down.len();
        let end = up_slot_bytes.saturating_add(dn_b);
        if up_b > up_slot_bytes || end > stage_buf.len() {
            return Err(format!(
                "span DAX DMA stage overflow up_b={up_b} up_slot={up_slot_bytes} end={end} cap={}",
                stage_buf.len()
            ));
        }
        stage_buf[..up_b].copy_from_slice(view.raw_w_up);
        stage_buf[up_slot_bytes..end].copy_from_slice(view.raw_w_down);
        dax_s.record_cold_read(1, up_b.saturating_add(dn_b));
        return Ok(StagedPcieExpert {
            up_layout: Mxfp4WeightLayout::Raw,
            dn_layout: Mxfp4WeightLayout::Raw,
            up_len: up_b,
            dn_len: dn_b,
            za_exps: 0,
            za_bytes: 0,
            dax_exps: 1,
        });
    }
    Err(format!(
        "span prefill missing Zone-A/DAX expert blk.{n_il} eid={eid}"
    ))
}

#[allow(clippy::too_many_arguments)]
fn enqueue_pcie_expert_split_dma(
    weights: &GpuModelWeights,
    bslot: BorrowedVramSlot,
    up_slot_bytes: usize,
    staged: StagedPcieExpert,
    stage_buf: &[u8],
    wait_comp: bool,
    comp_done_up: &CudaEvent,
    comp_done_dn: &CudaEvent,
    dma_done_up: &CudaEvent,
    dma_done_dn: &CudaEvent,
    dma_stream: &CudaStream,
) -> Result<(CUdeviceptr, CUdeviceptr), String> {
    let Some((slot_dptr, stride)) = weights
        .vram_experts
        .slot_device_ptr_and_stride(bslot.pool_idx, bslot.slot)
    else {
        return Err(format!(
            "span invalid borrowed slot pool={} slot={}",
            bslot.pool_idx, bslot.slot
        ));
    };
    let end = up_slot_bytes.saturating_add(staged.dn_len);
    if end > stride {
        return Err(format!(
            "span borrowed slot stride {stride} < expert span bytes {end}"
        ));
    }
    let slot_off = bslot.slot.saturating_mul(stride);
    if wait_comp {
        dma_stream.wait_event(comp_done_up)?;
    }
    weights.vram_experts.pool_bufs[bslot.pool_idx].upload_at_async(
        slot_off,
        &stage_buf[..staged.up_len],
        dma_stream,
    )?;
    dma_done_up.record(dma_stream)?;
    if wait_comp {
        dma_stream.wait_event(comp_done_dn)?;
    }
    weights.vram_experts.pool_bufs[bslot.pool_idx].upload_at_async(
        slot_off.saturating_add(up_slot_bytes),
        &stage_buf[up_slot_bytes..end],
        dma_stream,
    )?;
    dma_done_dn.record(dma_stream)?;
    Ok((slot_dptr, slot_dptr + up_slot_bytes as u64))
}

#[allow(clippy::too_many_arguments)]
fn run_chunk_mixer_and_ffn_prefix(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    cfg: &NemoChonkConfig,
    layer: &super::gpu_weights::GpuTrunkLayer,
    slot_pool: &GpuSlotPool,
    mode: GpuBatchMode<'_>,
    cm: usize,
    lora_active: bool,
    run_ffn_prefix: bool,
    sc: &GpuScratch,
    timings: &mut GpuStepTimings,
    stream: &CudaStream,
) -> Result<(), String> {
    let il = layer.layer_idx;
    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let gemm = sc.gemm_ctx(cublas);
    let t_mix = Instant::now();
    match &layer.mixer {
        GpuMixerWeights::Gdp(g) => {
            let gslot = slot_pool
                .gdp_layer_slot
                .get(il)
                .and_then(|x| *x)
                .ok_or_else(|| format!("missing GPU GDP slot for blk.{il}"))?;
            let want_q8 = cm < 16 && d % 32 == 0 && gdp_has_q8_proj(g);
            ptx.hc_read_rmsnorm(
                sc.d_streams.as_device_ptr(),
                layer.hc_attn_read.as_device_ptr(),
                layer.attn_norm.as_device_ptr(),
                sc.d_cur.as_device_ptr(),
                if want_q8 { x_q8 } else { 0 },
                cm,
                d,
                s_cnt,
                cfg.rms_eps,
                stream,
            )?;
            run_gdp_mixer_batch_gpu(
                ptx,
                &gemm,
                cfg,
                g,
                slot_pool,
                gslot,
                mode,
                cm,
                None,
                sc.d_cur.as_device_ptr(),
                want_q8,
                sc.d_mixer_out.as_device_ptr(),
                lora_active,
                sc,
                stream,
            )?;
            ptx.hc_write_mix(
                sc.d_streams.as_device_ptr(),
                layer.hc_attn_mix.as_device_ptr(),
                layer.hc_attn_write.as_device_ptr(),
                sc.d_mixer_out.as_device_ptr(),
                cm,
                d,
                s_cnt,
                stream,
            )?;
            if run_ffn_prefix {
                launch_layer_ffn_prefix_gpu(ptx, &gemm, cfg, layer, cm, lora_active, sc, stream)?;
            }
            timings.gdp_us = timings
                .gdp_us
                .saturating_add(t_mix.elapsed().as_micros() as u64);
        }
        GpuMixerWeights::MqaDsa(mqa) => {
            let mslot = slot_pool
                .mqa_layer_slot
                .get(il)
                .and_then(|x| *x)
                .ok_or_else(|| format!("missing GPU MQA slot for blk.{il}"))?;
            let want_q8 = cm < 16 && d % 32 == 0 && mqa_has_q8_proj(mqa);
            ptx.hc_read_rmsnorm(
                sc.d_streams.as_device_ptr(),
                layer.hc_attn_read.as_device_ptr(),
                layer.attn_norm.as_device_ptr(),
                sc.d_cur.as_device_ptr(),
                if want_q8 { x_q8 } else { 0 },
                cm,
                d,
                s_cnt,
                cfg.rms_eps,
                stream,
            )?;
            run_mqa_pre_attn_gpu(
                ptx,
                &gemm,
                cfg,
                mqa,
                cm,
                sc.d_cur.as_device_ptr(),
                want_q8,
                sc,
                stream,
            )?;
            run_mqa_core_attn_gpu(
                ptx,
                &gemm,
                cfg,
                mqa,
                slot_pool,
                mslot,
                mode,
                cm,
                sc.d_cur.as_device_ptr(),
                sc,
                stream,
            )?;
            mqa.attn_output.gemm_or_gemv(
                ptx,
                &gemm,
                sc.d_mqa_out.as_device_ptr(),
                x_q8,
                sc.d_mixer_out.as_device_ptr(),
                cm,
                stream,
            )?;
            if lora_active {
                if let Some(ref lp) = mqa.attn_output_lora {
                    lp.apply_f32(
                        ptx,
                        sc.d_mqa_out.as_device_ptr(),
                        sc.d_mixer_out.as_device_ptr(),
                        sc.d_lora_scales.as_device_ptr(),
                        cm,
                        stream,
                    )?;
                }
            }
            ptx.hc_write_mix(
                sc.d_streams.as_device_ptr(),
                layer.hc_attn_mix.as_device_ptr(),
                layer.hc_attn_write.as_device_ptr(),
                sc.d_mixer_out.as_device_ptr(),
                cm,
                d,
                s_cnt,
                stream,
            )?;
            if run_ffn_prefix {
                launch_layer_ffn_prefix_gpu(ptx, &gemm, cfg, layer, cm, lora_active, sc, stream)?;
            }
            timings.attn_dsa_us = timings
                .attn_dsa_us
                .saturating_add(t_mix.elapsed().as_micros() as u64);
        }
    }
    Ok(())
}

fn choose_pcie_vs_cpu_split(
    pcie_candidates: &[usize],
    cpu_base_eids: &[usize],
    buckets: &[super::span_prefill::SpanExpertBucket],
    n_vram_experts: usize,
    expert_bytes: usize,
    has_cpu_pool: bool,
) -> usize {
    if pcie_candidates.is_empty() {
        return 0;
    }
    if !has_cpu_pool {
        return pcie_candidates.len();
    }
    let vram_gpu_us = (n_vram_experts as f64) * 32.0;
    let t_pcie_per_exp = ((expert_bytes as f64) / 10.5e9) * 1.0e6 + 20.0;
    let t_cpu_read_per_exp = ((expert_bytes as f64) / 55.0e9) * 1.0e6;
    let mut cpu_base_us = 0.0f64;
    for &eid in cpu_base_eids {
        cpu_base_us += t_cpu_read_per_exp + 6.5 * (buckets[eid].len() as f64);
    }
    let mut suffix_cpu = vec![0.0f64; pcie_candidates.len() + 1];
    for i in (0..pcie_candidates.len()).rev() {
        let eid = pcie_candidates[i];
        suffix_cpu[i] =
            suffix_cpu[i + 1] + t_cpu_read_per_exp + 6.5 * (buckets[eid].len() as f64);
    }
    let mut best_k = pcie_candidates.len();
    let mut best_ms = f64::INFINITY;
    for k in 0..=pcie_candidates.len() {
        let t_gpu = vram_gpu_us + (k as f64) * t_pcie_per_exp;
        let t_cpu = cpu_base_us + suffix_cpu[k];
        let ms = t_gpu.max(t_cpu);
        if ms < best_ms {
            best_ms = ms;
            best_k = k;
        }
    }
    best_k
}

#[allow(clippy::too_many_arguments)]
pub fn forward_span_prefill_gpu(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    cublas: &CublasHandle,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    sc: &mut GpuScratch,
    ws: &mut SpanPrefillGpuWorkspace,
    pool: Option<&PinnedWorkerPool>,
    slot: usize,
    start_pos: usize,
    tokens: &[u32],
    row_lora_scales: &[f32],
    logit_rows: &[usize],
    precision: CpuMoePrecision,
    span_cfg: &SpanPrefillConfig,
    prefill_swaps_per_span: usize,
    stream: &CudaStream,
) -> Result<GpuBatchOutput, String> {
    forward_span_prefill_gpu_with_adapters(
        ctx,
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        sc,
        ws,
        pool,
        slot,
        start_pos,
        tokens,
        row_lora_scales,
        &[],
        None,
        logit_rows,
        precision,
        span_cfg,
        prefill_swaps_per_span,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_span_prefill_gpu_with_adapters(
    ctx: &CudaContext,
    ptx: &NemoChonkPtx,
    cublas: &CublasHandle,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    sc: &mut GpuScratch,
    ws: &mut SpanPrefillGpuWorkspace,
    pool: Option<&PinnedWorkerPool>,
    slot: usize,
    start_pos: usize,
    tokens: &[u32],
    row_lora_scales: &[f32],
    row_steer_scales: &[f32],
    mut engram_chunk_hook: Option<&mut dyn FnMut(usize, usize, &CudaStream) -> Result<bool, String>>,
    logit_rows: &[usize],
    precision: CpuMoePrecision,
    span_cfg: &SpanPrefillConfig,
    prefill_swaps_per_span: usize,
    stream: &CudaStream,
) -> Result<GpuBatchOutput, String> {
    span_cfg.validate()?;
    let span_len = tokens.len();
    if span_len == 0 {
        return Ok(GpuBatchOutput {
            h_finals: Vec::new(),
            logits: Vec::new(),
            compact_wires: Vec::new(),
            argmax_ids: Vec::new(),
            checkpoints: BTreeMap::new(),
            timings: GpuStepTimings::default(),
        });
    }
    if span_len > sc.span_cap || span_len > ws.span_cap {
        return Err(format!(
            "forward_span_prefill_gpu span_len={span_len} exceeds span_cap ({}, {})",
            sc.span_cap, ws.span_cap
        ));
    }
    if slot >= slot_pool.max_slots {
        return Err(format!(
            "forward_span_prefill_gpu invalid slot {slot} >= {}",
            slot_pool.max_slots
        ));
    }
    if start_pos + span_len > slot_pool.max_context {
        return Err(format!(
            "forward_span_prefill_gpu {}..{} exceeds max_context {}",
            start_pos,
            start_pos + span_len,
            slot_pool.max_context
        ));
    }
    if !row_lora_scales.is_empty() && row_lora_scales.len() != span_len {
        return Err(format!(
            "forward_span_prefill_gpu row_lora_scales len {} != span_len {span_len}",
            row_lora_scales.len()
        ));
    }
    if !row_steer_scales.is_empty() && row_steer_scales.len() != span_len {
        return Err(format!(
            "forward_span_prefill_gpu row_steer_scales len {} != span_len {span_len}",
            row_steer_scales.len()
        ));
    }
    for &s in row_steer_scales {
        if !s.is_finite() {
            return Err(format!("non-finite row steer_scale {s}"));
        }
    }
    for &r in logit_rows {
        if r >= span_len {
            return Err(format!(
                "forward_span_prefill_gpu logit_row {r} >= span_len {span_len}"
            ));
        }
    }

    let mut span_lora_any_active = false;
    if !row_lora_scales.is_empty() && weights.lora_pair_count > 0 {
        for &s in row_lora_scales {
            if !s.is_finite() {
                return Err(format!("non-finite row lora_scale {s}"));
            }
            if s != 0.0 {
                span_lora_any_active = true;
            }
        }
    }

    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count;
    let dl = cfg.moe_latent_size;
    let top_k = cfg.n_expert_used;
    let vocab = cfg.vocab_size;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();

    let mut moe_block_indices = Vec::new();
    let mut max_need_slot_bytes = 0usize;
    let mut max_exp_w_f16_elems = 0usize;
    for layer in &weights.layers {
        if let GpuFfnWeights::LatentMoE(moe) = &layer.ffn {
            if span_tc_subbatch_cap(sc, dl, moe.expert_ff) == 0 {
                return Err(format!(
                    "forward_span_prefill_gpu scratch insufficient for MoE blk.{} fe={} dl={dl}",
                    layer.layer_idx, moe.expert_ff
                ));
            }
            max_exp_w_f16_elems = max_exp_w_f16_elems.max(moe.expert_ff.saturating_mul(dl));
            let raw_up_b = weights.vram_experts.moe_up_bytes[moe.moe_idx];
            let raw_dn_b = weights.vram_experts.moe_down_bytes[moe.moe_idx];
            let r4_up_b = r4_matrix_bytes(moe.expert_ff, dl).unwrap_or(usize::MAX);
            let col_dn_b = col_major_mxfp4_bytes(dl, moe.expert_ff).unwrap_or(usize::MAX);
            let need_b = raw_up_b.max(r4_up_b).saturating_add(raw_dn_b.max(col_dn_b));
            max_need_slot_bytes = max_need_slot_bytes.max(need_b);
            moe_block_indices.push(layer.layer_idx);
        }
    }

    let need_slab_w_f16_elems = if max_exp_w_f16_elems > sc.w_f16_max_elems {
        max_exp_w_f16_elems
    } else {
        0
    };
    let slab_lay = SpanActSlabLayout::compute_with_w_f16(span_len, dl, top_k, need_slab_w_f16_elems)?;
    let want_borrow = span_cfg.borrow_slots.min(DEFAULT_SPAN_BORROW_SLOTS);
    let borrow_plan: SpanVramBorrowPlan = if want_borrow > 0
        && !moe_block_indices.is_empty()
        && (arena.is_some() || dax.is_some())
        && max_need_slot_bytes <= ws.stage_bytes
    {
        let mut pool_caps = Vec::with_capacity(weights.vram_experts.pool_bufs.len());
        for (p_idx, buf) in weights.vram_experts.pool_bufs.iter().enumerate() {
            let stride = weights
                .vram_experts
                .pool_strides
                .get(p_idx)
                .copied()
                .unwrap_or(0);
            let n_slots = if stride > 0 { buf.bytes() / stride } else { 0 };
            pool_caps.push((n_slots, stride));
        }
        select_span_vram_borrow_plan(
            vcache,
            &pool_caps,
            slab_lay.total_bytes,
            want_borrow,
            max_need_slot_bytes,
            ws.borrow_slot_stride,
        )
    } else {
        SpanVramBorrowPlan {
            pcie_slots: Vec::new(),
            slab: None,
            slab_owners: Vec::new(),
        }
    };

    let need_slab_backup_bytes = borrow_plan.slab.map_or(0, |sb| sb.backup_bytes);
    ws.ensure_host_capacity(ctx, cfg, span_len, need_slab_backup_bytes)?;
    if borrow_plan.slab.is_none() {
        ws.ensure_fallback_slab(ctx, slab_lay.total_bytes)?;
    }

    let n_trunk_moe = moe_block_indices.len().max(1);
    let promote_start = sc.vcache_promote_cursor % n_trunk_moe;
    let mut promote_budget = prefill_swaps_per_span;
    let step_allows_promote = promote_budget > 0;
    let n_turn_layers = promote_budget.saturating_mul(2).min(n_trunk_moe).max(1);
    let defer_promotions = !vcache.is_deterministic()
        && (step_allows_promote || !vcache.is_profile_prewarmed());

    let chunk_max = sc.max_batch.min(ws.chunk_emb_cap).max(1);
    for t in 0..span_len {
        ws.h_span_pos[t] = (start_pos + t) as i32;
    }
    if span_lora_any_active {
        ws.h_span_lora_scales[..span_len].copy_from_slice(row_lora_scales);
    }
    let has_router_steer = weights.router_steer_active_layers > 0;
    if has_router_steer {
        if row_steer_scales.is_empty() {
            ws.h_span_steer_scales[..span_len].fill(0.0);
        } else {
            ws.h_span_steer_scales[..span_len].copy_from_slice(row_steer_scales);
        }
    }
    ws.h_chunk_tok_offsets[0] = 0;
    {
        let mut cs = 0usize;
        let mut ci = 0usize;
        while cs < span_len {
            let cm = (span_len - cs).min(chunk_max);
            ws.h_chunk_tok_counts[ci] = cm as i32;
            cs += cm;
            ci += 1;
        }
    }

    let all_borrowed_slots = borrow_plan.all_borrowed_slots();
    let mut timings = GpuStepTimings::default();
    let mut h_finals = vec![0.0f32; span_len.saturating_mul(d)];
    let mut logits_out = vec![0.0f32; logit_rows.len().saturating_mul(vocab)];
    let mut deferred_promote_layers: Vec<(usize, Vec<usize>)> = Vec::new();

    let (span_run_res, restore_res) = {
        let SpanPrefillGpuWorkspace {
            d_fallback_slab,
            dma_stream,
            dma_done_up,
            dma_done_dn,
            comp_done_up,
            comp_done_dn,
            slab_backup_done,
            h_dma_stage,
            h_borrow_backup,
            h_slab_backup,
            borrow_slot_stride,
            h_span_row_ids,
            h_span_weights,
            h_span_streams,
            h_span_z_lat,
            h_span_cpu_y_lat,
            h_span_eids,
            h_span_topk_w,
            h_span_pos,
            h_span_lora_scales,
            h_span_steer_scales,
            h_span_h_final,
            h_chunk_tok_offsets,
            h_chunk_tok_counts,
            h_chunk_emb,
            emb_h2d_done,
            borrow_state,
            ..
        } = ws;

        let act_backing = if let Some(sb) = borrow_plan.slab {
            let pool_buf = weights
                .vram_experts
                .pool_bufs
                .get(sb.pool_idx)
                .ok_or_else(|| format!("span slab invalid pool_idx {}", sb.pool_idx))?;
            SpanActBacking::BorrowedPool {
                buf: pool_buf,
                base_off: sb.aligned_byte_off,
            }
        } else {
            let fb = d_fallback_slab
                .as_ref()
                .ok_or_else(|| "span fallback slab buffer missing".to_string())?;
            SpanActBacking::Dedicated(fb)
        };
        let d_span_z_ptr = act_backing.ptr_at(slab_lay.z_lat_off);
        let d_span_y_ptr = act_backing.ptr_at(slab_lay.y_lat_off);
        let d_rids_base = act_backing.ptr_at(slab_lay.row_ids_off);
        let d_wts_base = act_backing.ptr_at(slab_lay.weights_off);
        let (slab_w_f16_ptr, slab_w_f16_elems) = if need_slab_w_f16_elems > 0 {
            (act_backing.ptr_at(slab_lay.w_f16_off), need_slab_w_f16_elems)
        } else {
            (sc.d_w_f16.as_device_ptr(), sc.w_f16_max_elems)
        };

        let span_borrow_guard = if !all_borrowed_slots.is_empty() {
            Some(borrow_state.acquire(&all_borrowed_slots)?)
        } else {
            None
        };
        let mut slab_backup_ready = false;
        let mut slab_stream_waited = borrow_plan.slab.is_none();
        let mut slab_written = false;
        let mut pcie_backup_ready = false;
        let mut any_pcie_used = false;
        let mut backup_synced = borrow_plan.slab.is_none() && borrow_plan.pcie_slots.is_empty();

        let span_run_res: Result<(), String> = (|| {
            if borrow_plan.slab.is_some() || !borrow_plan.pcie_slots.is_empty() {
                comp_done_dn[0].record(stream)?;
                dma_stream.wait_event(&comp_done_dn[0])?;
                if let Some(sb) = borrow_plan.slab {
                    weights.vram_experts.pool_bufs[sb.pool_idx].download_at_async(
                        sb.base_byte_off,
                        &mut h_slab_backup[..sb.backup_bytes],
                        dma_stream,
                    )?;
                    slab_backup_done.record(dma_stream)?;
                    slab_backup_ready = true;
                }
                for (bi, &bslot) in borrow_plan.pcie_slots.iter().enumerate() {
                    let Some((_, stride)) = weights
                        .vram_experts
                        .slot_device_ptr_and_stride(bslot.pool_idx, bslot.slot)
                    else {
                        return Err(format!(
                            "span backup invalid borrowed slot pool={} slot={}",
                            bslot.pool_idx, bslot.slot
                        ));
                    };
                    let slot_off = bslot.slot.saturating_mul(stride);
                    let bak_off = bi.saturating_mul(*borrow_slot_stride);
                    weights.vram_experts.pool_bufs[bslot.pool_idx].download_at_async(
                        slot_off,
                        &mut h_borrow_backup[bak_off..bak_off + stride],
                        dma_stream,
                    )?;
                }
                pcie_backup_ready = !borrow_plan.pcie_slots.is_empty();
            }

            let mut prev_had_cpu_miss = false;
            let n_stages = moe_block_indices.len() + 1;
            for stage_idx in 0..n_stages {
                let prev_moe_il = if stage_idx == 0 {
                    None
                } else {
                    Some(moe_block_indices[stage_idx - 1])
                };
                let next_moe_il = moe_block_indices.get(stage_idx).copied();
                let middle_start = prev_moe_il.map_or(0, |p| p + 1);
                let middle_end = next_moe_il.unwrap_or(weights.layers.len());

                let mut c_start = 0usize;
                let mut chunk_idx = 0usize;
                while c_start < span_len {
                    let cm = (span_len - c_start).min(chunk_max);
                    let lora_active = span_lora_any_active
                        && row_lora_scales[c_start..c_start + cm]
                            .iter()
                            .any(|&s| s != 0.0);
                    if lora_active {
                        sc.d_lora_scales.upload_at_async(
                            0,
                            &h_span_lora_scales[c_start..c_start + cm],
                            stream,
                        )?;
                    }
                    if has_router_steer {
                        sc.d_steer_scales.upload_at_async(
                            0,
                            &h_span_steer_scales[c_start..c_start + cm],
                            stream,
                        )?;
                    }
                    sc.d_pos.upload_at_async(
                        0,
                        &h_span_pos[c_start..c_start + cm],
                        stream,
                    )?;
                    sc.d_tok_offsets
                        .upload_at_async(0, &h_chunk_tok_offsets[..1], stream)?;
                    sc.d_tok_counts.upload_at_async(
                        0,
                        &h_chunk_tok_counts[chunk_idx..chunk_idx + 1],
                        stream,
                    )?;

                    let chunk_mode = GpuBatchMode::SingleSeqPrefill {
                        slot,
                        start_pos: start_pos + c_start,
                    };
                    let gemm = sc.gemm_ctx(Some(cublas));

                    if let Some(p_il) = prev_moe_il {
                        let p_layer = &weights.layers[p_il];
                        let GpuFfnWeights::LatentMoE(prev_moe) = &p_layer.ffn else {
                            return Err(format!("span stage expected MoE at blk.{p_il}"));
                        };
                        let prev_wf = p_layer
                            .hc_ffn
                            .as_ref()
                            .ok_or_else(|| format!("missing hc_ffn on MoE blk.{p_il}"))?;
                        let st_off = c_start * s_cnt * d;
                        let st_len = cm * s_cnt * d;
                        sc.d_streams.upload_at_async(
                            0,
                            &h_span_streams[st_off..st_off + st_len],
                            stream,
                        )?;
                        let shexp_want_q8 = cm < 16
                            && d % 32 == 0
                            && matches!(
                                prev_moe.ffn_up_shexp.ty,
                                GgmlType::Q8_0 | GgmlType::Q4_K
                            );
                        ptx.hc_read_rmsnorm(
                            sc.d_streams.as_device_ptr(),
                            prev_wf.hc_ffn_read.as_device_ptr(),
                            prev_moe.ffn_norm.as_device_ptr(),
                            sc.d_cur.as_device_ptr(),
                            if shexp_want_q8 { x_q8 } else { 0 },
                            cm,
                            d,
                            s_cnt,
                            cfg.rms_eps,
                            stream,
                        )?;
                        launch_gpu_shared_expert(
                            ptx,
                            &gemm,
                            cfg,
                            prev_moe,
                            sc.d_cur.as_device_ptr(),
                            shexp_want_q8,
                            cm,
                            lora_active,
                            sc,
                            stream,
                        )?;
                        let d_y_chunk = d_span_y_ptr
                            + (c_start.saturating_mul(dl) * 4) as u64;
                        if prev_had_cpu_miss {
                            let y_off = c_start * dl;
                            sc.d_cpu_miss_lat.upload_at_async(
                                0,
                                &h_span_cpu_y_lat[y_off..y_off + cm * dl],
                                stream,
                            )?;
                            ptx.add_inplace_f32(
                                d_y_chunk,
                                sc.d_cpu_miss_lat.as_device_ptr(),
                                cm.saturating_mul(dl),
                                stream,
                            )?;
                        }
                        ptx.rmsnorm_f32(
                            d_y_chunk,
                            prev_moe.ffn_routed_norm.as_device_ptr(),
                            sc.d_y_lat.as_device_ptr(),
                            cm,
                            dl,
                            cfg.rms_eps,
                            stream,
                        )?;
                        prev_moe.ffn_latent_up.gemm_or_gemv(
                            ptx,
                            &gemm,
                            sc.d_y_lat.as_device_ptr(),
                            x_q8,
                            sc.d_routed_out.as_device_ptr(),
                            cm,
                            stream,
                        )?;
                        if lora_active {
                            if let Some(ref lp) = prev_moe.ffn_latent_up_lora {
                                lp.apply_f32(
                                    ptx,
                                    sc.d_y_lat.as_device_ptr(),
                                    sc.d_routed_out.as_device_ptr(),
                                    sc.d_lora_scales.as_device_ptr(),
                                    cm,
                                    stream,
                                )?;
                            }
                        }
                        ptx.add_inplace_f32(
                            sc.d_ffn_out.as_device_ptr(),
                            sc.d_routed_out.as_device_ptr(),
                            cm.saturating_mul(d),
                            stream,
                        )?;
                        ptx.hc_write_mix(
                            sc.d_streams.as_device_ptr(),
                            prev_wf.hc_ffn_mix.as_device_ptr(),
                            prev_wf.hc_ffn_write.as_device_ptr(),
                            sc.d_ffn_out.as_device_ptr(),
                            cm,
                            d,
                            s_cnt,
                            stream,
                        )?;
                    } else {
                        let p_slot = chunk_idx & 1;
                        if chunk_idx >= 2 {
                            emb_h2d_done[p_slot].synchronize()?;
                        }
                        for t in 0..cm {
                            let tok = tokens[c_start + t] as usize;
                            if tok >= vocab {
                                return Err(format!(
                                    "forward_span_prefill_gpu token_id {tok} >= vocab_size {vocab}"
                                ));
                            }
                            token_embd
                                .dequant_row(tok, &mut h_chunk_emb[p_slot][t * d..(t + 1) * d])?;
                        }
                        sc.d_emb.upload_at_async(
                            0,
                            &h_chunk_emb[p_slot][..cm * d],
                            stream,
                        )?;
                        emb_h2d_done[p_slot].record(stream)?;
                        ptx.embed_broadcast_streams(
                            sc.d_emb.as_device_ptr(),
                            sc.d_streams.as_device_ptr(),
                            cm,
                            d,
                            s_cnt,
                            stream,
                        )?;
                    }

                    for mid_il in middle_start..middle_end {
                        if mid_il == 1 {
                            if let (Some(hook), Some(graft)) = (
                                engram_chunk_hook.as_deref_mut(),
                                weights.engram_graft.as_ref(),
                            ) {
                                if hook(c_start, cm, stream)? {
                                    launch_layer1_engram_graft_gpu(
                                        ptx, &gemm, cfg, graft, cm, sc, stream,
                                    )?;
                                }
                            }
                        }
                        run_chunk_mixer_and_ffn_prefix(
                            ptx,
                            Some(cublas),
                            cfg,
                            &weights.layers[mid_il],
                            slot_pool,
                            chunk_mode,
                            cm,
                            lora_active,
                            true,
                            sc,
                            &mut timings,
                            stream,
                        )?;
                    }

                    if let Some(n_il) = next_moe_il {
                        if n_il == 1 {
                            if let (Some(hook), Some(graft)) = (
                                engram_chunk_hook.as_deref_mut(),
                                weights.engram_graft.as_ref(),
                            ) {
                                if hook(c_start, cm, stream)? {
                                    launch_layer1_engram_graft_gpu(
                                        ptx, &gemm, cfg, graft, cm, sc, stream,
                                    )?;
                                }
                            }
                        }
                        let n_layer = &weights.layers[n_il];
                        let GpuFfnWeights::LatentMoE(next_moe) = &n_layer.ffn else {
                            return Err(format!("span stage expected MoE at blk.{n_il}"));
                        };
                        let has_shortcut =
                            n_layer.hc_moe_read.is_some() && next_moe.ffn_pre_exp_norm.is_some();
                        let slot_off = c_start * top_k;
                        let z_off = c_start * dl;
                        if has_shortcut {
                            if let (Some(hc_moe_read), Some(pre_norm)) =
                                (&n_layer.hc_moe_read, &next_moe.ffn_pre_exp_norm)
                            {
                                let want_q8 = cm < 16
                                    && d % 32 == 0
                                    && (matches!(
                                        next_moe.ffn_latent_down.ty,
                                        GgmlType::Q8_0 | GgmlType::Q4_K
                                    ) || matches!(
                                        next_moe.ffn_gate_inp.ty,
                                        GgmlType::Q8_0 | GgmlType::Q4_K
                                    ));
                                ptx.hc_read_rmsnorm(
                                    sc.d_streams.as_device_ptr(),
                                    hc_moe_read.as_device_ptr(),
                                    pre_norm.as_device_ptr(),
                                    sc.d_shortcut.as_device_ptr(),
                                    if want_q8 { x_q8 } else { 0 },
                                    cm,
                                    d,
                                    s_cnt,
                                    cfg.rms_eps,
                                    stream,
                                )?;
                                launch_moe_route_and_z_gpu(
                                    ptx,
                                    &gemm,
                                    cfg,
                                    next_moe,
                                    sc.d_shortcut.as_device_ptr(),
                                    want_q8,
                                    cm,
                                    sc,
                                    stream,
                                )?;
                            }
                            if slab_backup_ready && !slab_stream_waited {
                                stream.wait_event(slab_backup_done)?;
                                slab_stream_waited = true;
                                slab_written = true;
                            }
                            ptx.f32_to_f16(
                                sc.d_z_lat.as_device_ptr(),
                                d_span_z_ptr + (c_start.saturating_mul(dl).saturating_mul(2)) as u64,
                                cm.saturating_mul(dl) as u64,
                                stream,
                            )?;
                            sc.d_moe_ids.download_at_async(
                                0,
                                &mut h_span_eids[slot_off..slot_off + cm * top_k],
                                stream,
                            )?;
                            sc.d_moe_weights.download_at_async(
                                0,
                                &mut h_span_topk_w[slot_off..slot_off + cm * top_k],
                                stream,
                            )?;
                            sc.d_z_lat.download_at_async(
                                0,
                                &mut h_span_z_lat[z_off..z_off + cm * dl],
                                stream,
                            )?;
                            run_chunk_mixer_and_ffn_prefix(
                                ptx,
                                Some(cublas),
                                cfg,
                                n_layer,
                                slot_pool,
                                chunk_mode,
                                cm,
                                lora_active,
                                false,
                                sc,
                                &mut timings,
                                stream,
                            )?;
                        } else {
                            run_chunk_mixer_and_ffn_prefix(
                                ptx,
                                Some(cublas),
                                cfg,
                                n_layer,
                                slot_pool,
                                chunk_mode,
                                cm,
                                lora_active,
                                false,
                                sc,
                                &mut timings,
                                stream,
                            )?;
                            let wf = n_layer
                                .hc_ffn
                                .as_ref()
                                .ok_or_else(|| format!("missing hc_ffn on MoE blk.{n_il}"))?;
                            let want_q8 = cm < 16
                                && d % 32 == 0
                                && (matches!(
                                    next_moe.ffn_latent_down.ty,
                                    GgmlType::Q8_0 | GgmlType::Q4_K
                                ) || matches!(
                                    next_moe.ffn_gate_inp.ty,
                                    GgmlType::Q8_0 | GgmlType::Q4_K
                                ));
                            ptx.hc_read_rmsnorm(
                                sc.d_streams.as_device_ptr(),
                                wf.hc_ffn_read.as_device_ptr(),
                                next_moe.ffn_norm.as_device_ptr(),
                                sc.d_cur.as_device_ptr(),
                                if want_q8 { x_q8 } else { 0 },
                                cm,
                                d,
                                s_cnt,
                                cfg.rms_eps,
                                stream,
                            )?;
                            launch_moe_route_and_z_gpu(
                                ptx,
                                &gemm,
                                cfg,
                                next_moe,
                                sc.d_cur.as_device_ptr(),
                                want_q8,
                                cm,
                                sc,
                                stream,
                            )?;
                            if slab_backup_ready && !slab_stream_waited {
                                stream.wait_event(slab_backup_done)?;
                                slab_stream_waited = true;
                                slab_written = true;
                            }
                            ptx.f32_to_f16(
                                sc.d_z_lat.as_device_ptr(),
                                d_span_z_ptr + (c_start.saturating_mul(dl).saturating_mul(2)) as u64,
                                cm.saturating_mul(dl) as u64,
                                stream,
                            )?;
                            sc.d_moe_ids.download_at_async(
                                0,
                                &mut h_span_eids[slot_off..slot_off + cm * top_k],
                                stream,
                            )?;
                            sc.d_moe_weights.download_at_async(
                                0,
                                &mut h_span_topk_w[slot_off..slot_off + cm * top_k],
                                stream,
                            )?;
                            sc.d_z_lat.download_at_async(
                                0,
                                &mut h_span_z_lat[z_off..z_off + cm * dl],
                                stream,
                            )?;
                        }
                        let st_off = c_start * s_cnt * d;
                        sc.d_streams.download_at_async(
                            0,
                            &mut h_span_streams[st_off..st_off + cm * s_cnt * d],
                            stream,
                        )?;
                    } else {
                        let t_head = Instant::now();
                        ptx.hc_head_read_rmsnorm(
                            sc.d_streams.as_device_ptr(),
                            weights.hc_head_read.as_device_ptr(),
                            weights.output_norm.as_device_ptr(),
                            sc.d_h_final.as_device_ptr(),
                            cm,
                            d,
                            s_cnt,
                            cfg.rms_eps,
                            stream,
                        )?;
                        sc.d_h_final.download_at_async(
                            0,
                            &mut h_span_h_final[c_start * d..(c_start + cm) * d],
                            stream,
                        )?;
                        let mut local_lrs: Vec<(usize, usize)> = Vec::new();
                        for (lr_idx, &gr) in logit_rows.iter().enumerate() {
                            if gr >= c_start && gr < c_start + cm {
                                local_lrs.push((lr_idx, gr - c_start));
                            }
                        }
                        if !local_lrs.is_empty() {
                            let mut off_lr = 0usize;
                            while off_lr < local_lrs.len() {
                                let cnt = (local_lrs.len() - off_lr).min(sc.max_logit_batch);
                                let sub = &local_lrs[off_lr..off_lr + cnt];
                                let h_ptr = if cnt == 1 {
                                    sc.d_h_final.as_device_ptr() + (sub[0].1 * d * 4) as u64
                                } else {
                                    for (i, &(_, row)) in sub.iter().enumerate() {
                                        sc.h_logit_row_ids[i] = row as i32;
                                    }
                                    sc.d_logit_row_ids.upload_at_async(
                                        0,
                                        &sc.h_logit_row_ids[..cnt],
                                        stream,
                                    )?;
                                    ptx.gather_rows_f32(
                                        sc.d_h_final.as_device_ptr(),
                                        sc.d_logit_row_ids.as_device_ptr(),
                                        sc.d_cur.as_device_ptr(),
                                        cnt,
                                        d,
                                        stream,
                                    )?;
                                    sc.d_cur.as_device_ptr()
                                };
                                weights.output.gemm_or_gemv(
                                    ptx,
                                    &gemm,
                                    h_ptr,
                                    x_q8,
                                    sc.d_logits.as_device_ptr(),
                                    cnt,
                                    stream,
                                )?;
                                sc.d_logits.download_at_async(
                                    0,
                                    &mut sc.h_logits[..cnt * vocab],
                                    stream,
                                )?;
                                stream.synchronize()?;
                                for (i, &(lr_idx, _)) in sub.iter().enumerate() {
                                    logits_out[lr_idx * vocab..(lr_idx + 1) * vocab]
                                        .copy_from_slice(
                                            &sc.h_logits[i * vocab..(i + 1) * vocab],
                                        );
                                }
                                off_lr += cnt;
                            }
                        }
                        timings.head_us = timings
                            .head_us
                            .saturating_add(t_head.elapsed().as_micros() as u64);
                    }

                    c_start += cm;
                    chunk_idx += 1;
                }

                stream.synchronize()?;

                let Some(n_il) = next_moe_il else {
                    h_finals.copy_from_slice(&h_span_h_final[..span_len * d]);
                    continue;
                };
                let GpuFfnWeights::LatentMoE(moe) = &weights.layers[n_il].ffn else {
                    return Err(format!("span Sub-pass B expected MoE at blk.{n_il}"));
                };
                let moe_idx = moe.moe_idx;
                let fe = moe.expert_ff;
                let soa16 = weights.vram_experts.is_soa16(moe_idx);
                let vram_up_layout = if soa16 {
                    Mxfp4WeightLayout::Soa16
                } else {
                    Mxfp4WeightLayout::Raw
                };
                let vram_dn_layout = if weights.vram_experts.is_down_col_major(moe_idx) {
                    Mxfp4WeightLayout::ColMajor
                } else {
                    vram_up_layout
                };

                let plan = plan_span_layer_moe(
                    span_len,
                    top_k,
                    cfg.n_expert,
                    &h_span_eids[..span_len * top_k],
                    &h_span_topk_w[..span_len * top_k],
                    span_cfg,
                    |eid| {
                        vcache.lookup_vram_slot(moe_idx, eid).is_some_and(|(p, s)| {
                            !all_borrowed_slots
                                .iter()
                                .any(|b| b.pool_idx == p && b.slot == s)
                                && borrow_plan.slab.is_none_or(|sb| {
                                    p != sb.pool_idx
                                        || s < sb.slot_start
                                        || s >= sb.slot_start.saturating_add(sb.n_slots)
                                })
                        }) && weights.vram_experts.lookup_ptrs(vcache, moe_idx, eid).is_some()
                    },
                )?;

                let raw_up_b = weights.vram_experts.moe_up_bytes[moe_idx];
                let raw_dn_b = weights.vram_experts.moe_down_bytes[moe_idx];
                let r4_up_b = r4_matrix_bytes(fe, dl).unwrap_or(usize::MAX);
                let col_dn_b = col_major_mxfp4_bytes(dl, fe).unwrap_or(usize::MAX);
                let up_slot_bytes = raw_up_b.max(r4_up_b);
                let need_slot_bytes = up_slot_bytes.saturating_add(raw_dn_b.max(col_dn_b));

                let (gpu_miss_eids, cpu_miss_eids): (Vec<usize>, Vec<usize>) =
                    if borrow_plan.pcie_slots.is_empty() || (arena.is_none() && dax.is_none()) {
                        let mut all_cpu = Vec::with_capacity(
                            plan.miss_pcie_tc_eids.len() + plan.miss_cpu_eids.len(),
                        );
                        all_cpu.extend_from_slice(&plan.miss_pcie_tc_eids);
                        all_cpu.extend_from_slice(&plan.miss_cpu_eids);
                        (Vec::new(), all_cpu)
                    } else {
                        let (forced_backup_gpu, non_backup_pcie, non_backup_cpu) =
                            partition_span_misses_for_borrowed_owners(
                                moe_idx,
                                &all_borrowed_slots,
                                &plan.miss_pcie_tc_eids,
                                &plan.miss_cpu_eids,
                            );
                        let has_pool = pool.is_some_and(|p| p.n_threads() > 1);
                        let split_k = choose_pcie_vs_cpu_split(
                            &non_backup_pcie,
                            &non_backup_cpu,
                            &plan.buckets,
                            plan.vram_tc_eids.len() + plan.vram_gemv_eids.len(),
                            need_slot_bytes,
                            has_pool,
                        );
                        let mut gpu_part =
                            Vec::with_capacity(forced_backup_gpu.len() + split_k);
                        gpu_part.extend_from_slice(&forced_backup_gpu);
                        gpu_part.extend_from_slice(&non_backup_pcie[..split_k]);
                        let mut cpu_part = Vec::with_capacity(
                            (non_backup_pcie.len() - split_k) + non_backup_cpu.len(),
                        );
                        cpu_part.extend_from_slice(&non_backup_pcie[split_k..]);
                        cpu_part.extend_from_slice(&non_backup_cpu);
                        (gpu_part, cpu_part)
                    };

                let mut gpu_vram_eids =
                    Vec::with_capacity(plan.vram_tc_eids.len() + plan.vram_gemv_eids.len());
                gpu_vram_eids.extend_from_slice(&plan.vram_tc_eids);
                gpu_vram_eids.extend_from_slice(&plan.vram_gemv_eids);

                let mut pack_off = 0usize;
                let mut vram_ranges: Vec<(usize, usize, usize)> =
                    Vec::with_capacity(gpu_vram_eids.len());
                for &eid in &gpu_vram_eids {
                    let b = &plan.buckets[eid];
                    let cnt = b.len();
                    for i in 0..cnt {
                        h_span_row_ids[pack_off + i] = b.tok_indices[i] as i32;
                        h_span_weights[pack_off + i] = b.weights[i];
                    }
                    vram_ranges.push((eid, pack_off, cnt));
                    pack_off += cnt;
                }
                let mut pcie_ranges: Vec<(usize, usize, usize)> =
                    Vec::with_capacity(gpu_miss_eids.len());
                for &eid in &gpu_miss_eids {
                    let b = &plan.buckets[eid];
                    let cnt = b.len();
                    for i in 0..cnt {
                        h_span_row_ids[pack_off + i] = b.tok_indices[i] as i32;
                        h_span_weights[pack_off + i] = b.weights[i];
                    }
                    pcie_ranges.push((eid, pack_off, cnt));
                    pack_off += cnt;
                }

                let mut cpu_tok_vecs: Vec<Vec<usize>> = Vec::with_capacity(cpu_miss_eids.len());
                for &eid in &cpu_miss_eids {
                    let b = &plan.buckets[eid];
                    let v: Vec<usize> = b.tok_indices.iter().map(|&t| t as usize).collect();
                    cpu_tok_vecs.push(v);
                }
                let mut cpu_groups: Vec<SpanExpertGroup<'_>> =
                    Vec::with_capacity(cpu_miss_eids.len());
                for (i, &eid) in cpu_miss_eids.iter().enumerate() {
                    cpu_groups.push(SpanExpertGroup {
                        expert_id: eid,
                        token_indices: &cpu_tok_vecs[i],
                        token_weights: &plan.buckets[eid].weights,
                    });
                }

                if slab_backup_ready && !slab_stream_waited {
                    stream.wait_event(slab_backup_done)?;
                    slab_stream_waited = true;
                    slab_written = true;
                }
                act_backing.memset_zero_async(
                    slab_lay.y_lat_off,
                    span_len.saturating_mul(dl).saturating_mul(4),
                    stream,
                )?;
                if pack_off > 0 {
                    act_backing.upload_at_async(slab_lay.row_ids_off, &h_span_row_ids[..pack_off], stream)?;
                    act_backing.upload_at_async(slab_lay.weights_off, &h_span_weights[..pack_off], stream)?;
                }

                let has_cpu_work = !cpu_groups.is_empty();
                if has_cpu_work {
                    h_span_cpu_y_lat[..span_len * dl].fill(0.0);
                }
                if !pcie_ranges.is_empty() && !borrow_plan.pcie_slots.is_empty() {
                    if !backup_synced {
                        dma_stream.synchronize()?;
                        backup_synced = true;
                    }
                    any_pcie_used = true;
                }

                let t_moe = Instant::now();
                let (gpu_res, cpu_res, cpu_us) = {
                    let d_span_w_f16_ptr = slab_w_f16_ptr;
                    let w_f16_max_elems_v = slab_w_f16_elems;
                    let h_span_z_ref = &h_span_z_lat[..span_len * dl];
                    let h_span_cpu_y_mut = &mut h_span_cpu_y_lat[..span_len * dl];
                    let dma_stream_ref: &CudaStream = dma_stream;
                    let dma_done_up_ref = &*dma_done_up;
                    let dma_done_dn_ref = &*dma_done_dn;
                    let comp_done_up_ref = &*comp_done_up;
                    let comp_done_dn_ref = &*comp_done_dn;
                    let h_dma_stage_mut = &mut *h_dma_stage;
                    let cpu_groups_ref = &cpu_groups;
                    let relu2_clamp = cfg.relu2_tanh_clamp;
                    let vcache_ref: &NemoChonkVcache = vcache;
                    let borrow_plan_ref = &borrow_plan;
                    let pcie_slots_ref = &borrow_plan.pcie_slots;
                    let h_borrow_backup_ref = &h_borrow_backup[..];
                    let h_slab_backup_ref = &h_slab_backup[..];
                    let borrow_stride_v = *borrow_slot_stride;

                    std::thread::scope(|scope| {
                        let cpu_handle = if has_cpu_work {
                            Some(scope.spawn(move || {
                                let tc = Instant::now();
                                let r = accumulate_span_expert_groups_parallel(
                                    pool,
                                    arena,
                                    dax,
                                    n_il,
                                    h_span_z_ref,
                                    span_len,
                                    cpu_groups_ref,
                                    precision,
                                    relu2_clamp,
                                    h_span_cpu_y_mut,
                                );
                                (r, tc.elapsed().as_micros() as u64)
                            }))
                        } else {
                            None
                        };

                        let gpu_out = (|| -> Result<(u64, u64, u64, u64), String> {
                            ctx.set_current()?;
                            let mut vram_hit_assigns = 0u64;
                            let mut pcie_zone_a_exps = 0u64;
                            let mut pcie_zone_a_bytes = 0u64;
                            let mut pcie_dax_exps = 0u64;

                            let n_b = pcie_slots_ref.len();
                            let pre_n = if n_b > 0 {
                                pcie_ranges.len().min(n_b)
                            } else {
                                0
                            };
                            let mut slot_meta: Vec<
                                Option<(StagedPcieExpert, CUdeviceptr, CUdeviceptr)>,
                            > = vec![None; n_b];

                            for b in 0..pre_n {
                                let (eid, _, _) = pcie_ranges[b];
                                let staged = stage_pcie_expert_into_buf(
                                    arena,
                                    dax,
                                    n_il,
                                    moe_idx,
                                    eid,
                                    vram_up_layout,
                                    vram_dn_layout,
                                    raw_up_b,
                                    raw_dn_b,
                                    up_slot_bytes,
                                    borrow_plan_ref,
                                    h_borrow_backup_ref,
                                    borrow_stride_v,
                                    h_slab_backup_ref,
                                    &mut h_dma_stage_mut[b][..],
                                )?;
                                pcie_zone_a_exps =
                                    pcie_zone_a_exps.saturating_add(staged.za_exps);
                                pcie_zone_a_bytes =
                                    pcie_zone_a_bytes.saturating_add(staged.za_bytes);
                                pcie_dax_exps = pcie_dax_exps.saturating_add(staged.dax_exps);
                                let (up_dptr, dn_dptr) = enqueue_pcie_expert_split_dma(
                                    weights,
                                    pcie_slots_ref[b],
                                    up_slot_bytes,
                                    staged,
                                    &h_dma_stage_mut[b][..],
                                    false,
                                    &comp_done_up_ref[b],
                                    &comp_done_dn_ref[b],
                                    &dma_done_up_ref[b],
                                    &dma_done_dn_ref[b],
                                    dma_stream_ref,
                                )?;
                                slot_meta[b] = Some((staged, up_dptr, dn_dptr));
                            }

                            for &(eid, off, cnt) in &vram_ranges {
                                let Some((up_p, dn_p)) =
                                    weights.vram_experts.lookup_ptrs(vcache_ref, moe_idx, eid)
                                else {
                                    return Err(format!(
                                        "span prefill missing VRAM ptr for moe_idx={moe_idx} eid={eid}"
                                    ));
                                };
                                launch_span_expert_tc_chunked(
                                    ptx,
                                    cublas,
                                    sc,
                                    d_span_z_ptr,
                                    d_span_y_ptr,
                                    d_span_w_f16_ptr,
                                    w_f16_max_elems_v,
                                    vram_up_layout,
                                    vram_dn_layout,
                                    up_p,
                                    dn_p,
                                    d_rids_base + (off * 4) as u64,
                                    d_wts_base + (off * 4) as u64,
                                    cnt,
                                    dl,
                                    fe,
                                    relu2_clamp,
                                    stream,
                                )?;
                                vram_hit_assigns = vram_hit_assigns.saturating_add(cnt as u64);
                            }

                            if pre_n > 0 {
                                for (idx, &(_, off, cnt)) in pcie_ranges.iter().enumerate() {
                                    let b = idx % n_b;
                                    let Some((staged, up_dptr, dn_dptr)) = slot_meta[b].take()
                                    else {
                                        return Err(format!(
                                            "span prefill missing staged slot meta idx={idx} b={b}"
                                        ));
                                    };
                                    launch_span_expert_tc_split_join(
                                        ptx,
                                        cublas,
                                        sc,
                                        d_span_z_ptr,
                                        d_span_y_ptr,
                                        d_span_w_f16_ptr,
                                        w_f16_max_elems_v,
                                        staged.up_layout,
                                        staged.dn_layout,
                                        up_dptr,
                                        dn_dptr,
                                        d_rids_base + (off * 4) as u64,
                                        d_wts_base + (off * 4) as u64,
                                        cnt,
                                        dl,
                                        fe,
                                        relu2_clamp,
                                        &dma_done_up_ref[b],
                                        &dma_done_dn_ref[b],
                                        &comp_done_up_ref[b],
                                        &comp_done_dn_ref[b],
                                        stream,
                                    )?;
                                    let next_idx = idx + n_b;
                                    if next_idx < pcie_ranges.len() {
                                        dma_done_dn_ref[b].synchronize()?;
                                        let (next_eid, _, _) = pcie_ranges[next_idx];
                                        let next_staged = stage_pcie_expert_into_buf(
                                            arena,
                                            dax,
                                            n_il,
                                            moe_idx,
                                            next_eid,
                                            vram_up_layout,
                                            vram_dn_layout,
                                            raw_up_b,
                                            raw_dn_b,
                                            up_slot_bytes,
                                            borrow_plan_ref,
                                            h_borrow_backup_ref,
                                            borrow_stride_v,
                                            h_slab_backup_ref,
                                            &mut h_dma_stage_mut[b][..],
                                        )?;
                                        pcie_zone_a_exps = pcie_zone_a_exps
                                            .saturating_add(next_staged.za_exps);
                                        pcie_zone_a_bytes = pcie_zone_a_bytes
                                            .saturating_add(next_staged.za_bytes);
                                        pcie_dax_exps =
                                            pcie_dax_exps.saturating_add(next_staged.dax_exps);
                                        let (n_up, n_dn) = enqueue_pcie_expert_split_dma(
                                            weights,
                                            pcie_slots_ref[b],
                                            up_slot_bytes,
                                            next_staged,
                                            &h_dma_stage_mut[b][..],
                                            true,
                                            &comp_done_up_ref[b],
                                            &comp_done_dn_ref[b],
                                            &dma_done_up_ref[b],
                                            &dma_done_dn_ref[b],
                                            dma_stream_ref,
                                        )?;
                                        slot_meta[b] = Some((next_staged, n_up, n_dn));
                                    }
                                }
                            }

                            stream.synchronize()?;
                            dma_stream_ref.synchronize()?;
                            Ok((
                                vram_hit_assigns,
                                pcie_zone_a_exps,
                                pcie_zone_a_bytes,
                                pcie_dax_exps,
                            ))
                        })();

                        let (cpu_out, cpu_elapsed) = if let Some(h) = cpu_handle {
                            match h.join() {
                                Ok((r, us)) => (r, us),
                                Err(_) => {
                                    (Err("span CPU MoE worker thread panicked".to_string()), 0u64)
                                }
                            }
                        } else {
                            (Ok(crate::cpu_moe::CpuMoeDispatchStats::default()), 0u64)
                        };
                        (gpu_out, cpu_out, cpu_elapsed)
                    })
                };

                let (vram_hit_assigns, pcie_za_exps, pcie_za_bytes, pcie_dax_exps) = gpu_res?;
                let cpu_stats = cpu_res?;

                let moe_wall_us = t_moe.elapsed().as_micros() as u64;
                timings.gpu_moe_us = timings.gpu_moe_us.saturating_add(moe_wall_us);
                timings.cpu_moe_us = timings.cpu_moe_us.saturating_add(cpu_us);
                timings.vram_hits = timings.vram_hits.saturating_add(vram_hit_assigns);
                timings.zone_a_hits = timings
                    .zone_a_hits
                    .saturating_add(cpu_stats.zone_a_experts as u64)
                    .saturating_add(pcie_za_exps);
                timings.zone_a_bytes_read = timings
                    .zone_a_bytes_read
                    .saturating_add(cpu_stats.zone_a_bytes_read as u64)
                    .saturating_add(pcie_za_bytes);
                timings.optane_hits = timings
                    .optane_hits
                    .saturating_add(cpu_stats.optane_hits as u64)
                    .saturating_add(pcie_dax_exps);
                timings.optane_bytes_read = timings
                    .optane_bytes_read
                    .saturating_add(cpu_stats.optane_bytes_read as u64);
                timings.wdown_skipped_cols = timings
                    .wdown_skipped_cols
                    .saturating_add(cpu_stats.wdown_stats.skipped_cols as u64);
                timings.wdown_total_cols = timings
                    .wdown_total_cols
                    .saturating_add(cpu_stats.wdown_stats.total_cols as u64);

                prev_had_cpu_miss = has_cpu_work;

                if defer_promotions {
                    let mut eids = Vec::with_capacity(span_len * top_k);
                    for &eid_i in &h_span_eids[..span_len * top_k] {
                        if eid_i >= 0 {
                            eids.push(eid_i as usize);
                        }
                    }
                    deferred_promote_layers.push((n_il, eids));
                } else {
                    sc.h_all_eids.clear();
                    for &eid_i in &h_span_eids[..span_len * top_k] {
                        if eid_i >= 0 {
                            sc.h_all_eids.push(eid_i as usize);
                        }
                    }
                    vcache.record_routing_counts(moe_idx, &sc.h_all_eids);
                }
            }
            Ok(())
        })();

        let restore_res = if let Some(guard) = span_borrow_guard {
            let _ = stream.synchronize();
            let _ = dma_stream.synchronize();
            let slab_restore_res = if slab_backup_ready && slab_written {
                if let Some(sb) = borrow_plan.slab {
                    weights.vram_experts.pool_bufs[sb.pool_idx].upload_at_async(
                        sb.base_byte_off,
                        &h_slab_backup[..sb.backup_bytes],
                        dma_stream,
                    )
                } else {
                    Ok(())
                }
            } else {
                Ok(())
            };
            let need_pcie_restore = pcie_backup_ready && any_pcie_used;
            let pcie_restore_res = if need_pcie_restore {
                let pcie_cnt = borrow_plan.pcie_slots.len();
                let mut bi = 0usize;
                guard.restore_with(|bslot| {
                    let idx = bi;
                    bi += 1;
                    if idx >= pcie_cnt {
                        return Ok(());
                    }
                    let Some((_, stride)) = weights
                        .vram_experts
                        .slot_device_ptr_and_stride(bslot.pool_idx, bslot.slot)
                    else {
                        return Err(format!(
                            "span restore invalid borrowed slot pool={} slot={}",
                            bslot.pool_idx, bslot.slot
                        ));
                    };
                    let slot_off = bslot.slot.saturating_mul(stride);
                    let bak_off = idx.saturating_mul(*borrow_slot_stride);
                    weights.vram_experts.pool_bufs[bslot.pool_idx].upload_at_async(
                        slot_off,
                        &h_borrow_backup[bak_off..bak_off + stride],
                        dma_stream,
                    )
                })
            } else {
                drop(guard);
                Ok(0)
            };
            let sync_res = if (slab_backup_ready && slab_written) || need_pcie_restore {
                dma_stream.synchronize()
            } else {
                Ok(())
            };
            match (slab_restore_res, pcie_restore_res, sync_res) {
                (Err(e), _, _) => Err(e),
                (Ok(()), Err(e), _) => Err(e),
                (Ok(()), Ok(_), Err(e)) => Err(e),
                (Ok(()), Ok(n), Ok(())) => Ok(n),
            }
        } else {
            Ok(0)
        };

        (span_run_res, restore_res)
    };

    if ws.borrow_state.active_borrowed() != 0 {
        return Err(format!(
            "VcacheBorrowState leaked {} borrowed slots at span exit",
            ws.borrow_state.active_borrowed()
        ));
    }

    restore_res?;
    span_run_res?;

    for (n_il, layer_eids) in deferred_promote_layers {
        let GpuFfnWeights::LatentMoE(moe) = &weights.layers[n_il].ffn else {
            continue;
        };
        sc.h_all_eids.clear();
        sc.h_all_eids.extend_from_slice(&layer_eids);
        let layer_turn =
            (moe.moe_idx + n_trunk_moe - promote_start) % n_trunk_moe < n_turn_layers;
        let min_hits = (span_len / 20).max(8);
        let promote_mode = if vcache.is_profile_prewarmed() {
            VcacheLayerPromoteMode::PrefillHot {
                min_chunk_hits: min_hits,
            }
        } else {
            VcacheLayerPromoteMode::Standard
        };
        maybe_promote_vcache_layer(
            ptx,
            cfg,
            weights,
            arena,
            dax,
            pool,
            vcache,
            moe,
            promote_mode,
            step_allows_promote,
            layer_turn,
            &mut promote_budget,
            sc,
            &mut timings,
            stream,
        )?;
    }

    if step_allows_promote {
        sc.vcache_promote_cursor = sc
            .vcache_promote_cursor
            .wrapping_add(prefill_swaps_per_span.max(1));
    }

    slot_pool.seq_len[slot] = start_pos + span_len;
    slot_pool.last_h_final[slot].copy_from_slice(&h_finals[(span_len - 1) * d..span_len * d]);

    Ok(GpuBatchOutput {
        h_finals,
        logits: logits_out,
        compact_wires: Vec::new(),
        argmax_ids: Vec::new(),
        checkpoints: BTreeMap::new(),
        timings,
    })
}
