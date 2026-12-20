use std::collections::BTreeMap;
use std::time::Instant;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::cublas::CublasHandle;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaBuffer, CudaContext, CudaEvent, CudaStream};
use ti_format::gguf::GgmlType;
use ti_moe::vcache_policy::PromoteCmd;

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
    gdp_has_q8_proj, launch_layer_ffn_prefix_gpu, launch_moe_route_and_z_gpu,
    maybe_promote_vcache_layer, mqa_has_q8_proj, run_gdp_mixer_batch_gpu, run_mqa_core_attn_gpu,
    run_mqa_pre_attn_gpu, GpuBatchMode, GpuBatchOutput, GpuScratch, GpuSlotPool, GpuStepTimings,
    PinnedBuf, VcacheLayerPromoteMode,
};
use super::gpu_weights::{alloc_tracked, GpuFfnWeights, GpuMixerWeights, GpuModelWeights};
use super::span_prefill::{
    plan_span_layer_moe, select_borrow_candidates, BorrowedVramSlot, SpanPrefillConfig,
    VcacheBorrowState, DEFAULT_SPAN_BORROW_SLOTS,
};

pub struct SpanPrefillGpuWorkspace {
    pub d_span_z_lat: CudaBuffer,
    pub d_span_y_lat: CudaBuffer,
    pub d_span_row_ids: CudaBuffer,
    pub d_span_weights: CudaBuffer,
    pub d_span_w_f16: CudaBuffer,
    pub w_f16_max_elems: usize,
    pub dma_stream: CudaStream,
    pub dma_done: [CudaEvent; DEFAULT_SPAN_BORROW_SLOTS],
    pub comp_done: [CudaEvent; DEFAULT_SPAN_BORROW_SLOTS],
    pub h_dma_stage: Vec<PinnedBuf<u8>>,
    pub h_span_row_ids: PinnedBuf<i32>,
    pub h_span_weights: PinnedBuf<f32>,
    pub h_span_streams: Vec<f32>,
    pub h_span_shexp_out: Vec<f32>,
    pub h_span_z_lat: Vec<f32>,
    pub h_span_cpu_y_lat: Vec<f32>,
    pub h_span_eids: Vec<i32>,
    pub h_span_topk_w: Vec<f32>,
    pub borrow_state: VcacheBorrowState,
    pub span_cap: usize,
    pub stage_bytes: usize,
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
        let d = cfg.n_embd;
        let s_cnt = cfg.wide_stream_count;
        let dl = cfg.moe_latent_size.max(32);
        let top_k = cfg.n_expert_used.max(1).min(NC_MOE_TOPK_MAX);
        let assign_cap = cap.saturating_mul(top_k);

        let mut next_vram = *vram_used;
        let d_span_z_lat = alloc_tracked(
            ctx,
            cap.saturating_mul(dl).saturating_mul(4),
            &mut next_vram,
            vram_cap,
        )?;
        let d_span_y_lat = alloc_tracked(
            ctx,
            cap.saturating_mul(dl).saturating_mul(4),
            &mut next_vram,
            vram_cap,
        )?;
        let d_span_row_ids =
            alloc_tracked(ctx, assign_cap.saturating_mul(4), &mut next_vram, vram_cap)?;
        let d_span_weights =
            alloc_tracked(ctx, assign_cap.saturating_mul(4), &mut next_vram, vram_cap)?;

        let mut max_exp_ff = 0usize;
        let mut max_stage_b = weights
            .vram_experts
            .max_exp_up_bytes
            .saturating_add(weights.vram_experts.max_exp_dn_bytes);
        for l in &weights.layers {
            if let GpuFfnWeights::LatentMoE(moe) = &l.ffn {
                let fe = moe.expert_ff;
                max_exp_ff = max_exp_ff.max(fe);
                if fe > 0 && dl % 32 == 0 && fe % 32 == 0 {
                    let r4_b = r4_matrix_bytes(fe, dl).unwrap_or(0);
                    let col_b = col_major_mxfp4_bytes(dl, fe).unwrap_or(0);
                    max_stage_b = max_stage_b.max(r4_b.saturating_add(col_b));
                }
            }
        }
        let w_f16_max_elems = max_exp_ff.saturating_mul(dl).max(256);
        let d_span_w_f16 = alloc_tracked(
            ctx,
            w_f16_max_elems.saturating_mul(2),
            &mut next_vram,
            vram_cap,
        )?;
        let stage_bytes = max_stage_b.max(64);
        let dma_stream = ctx.new_stream()?;
        let dma_done = [ctx.new_event()?, ctx.new_event()?];
        let comp_done = [ctx.new_event()?, ctx.new_event()?];
        let mut h_dma_stage = Vec::with_capacity(DEFAULT_SPAN_BORROW_SLOTS);
        for _ in 0..DEFAULT_SPAN_BORROW_SLOTS {
            h_dma_stage.push(PinnedBuf::alloc_zeroed(ctx, stage_bytes)?);
        }
        let h_span_row_ids = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
        let h_span_weights = PinnedBuf::alloc_zeroed(ctx, assign_cap)?;
        *vram_used = next_vram;
        Ok(Self {
            d_span_z_lat,
            d_span_y_lat,
            d_span_row_ids,
            d_span_weights,
            d_span_w_f16,
            w_f16_max_elems,
            dma_stream,
            dma_done,
            comp_done,
            h_dma_stage,
            h_span_row_ids,
            h_span_weights,
            h_span_streams: vec![0.0f32; cap.saturating_mul(s_cnt).saturating_mul(d)],
            h_span_shexp_out: vec![0.0f32; cap.saturating_mul(d)],
            h_span_z_lat: vec![0.0f32; cap.saturating_mul(dl)],
            h_span_cpu_y_lat: vec![0.0f32; cap.saturating_mul(dl)],
            h_span_eids: vec![0i32; assign_cap],
            h_span_topk_w: vec![0.0f32; assign_cap],
            borrow_state: VcacheBorrowState::new(),
            span_cap: cap,
            stage_bytes,
        })
    }
}

fn find_moe_expert_ff(weights: &GpuModelWeights, moe_idx: usize) -> Option<usize> {
    for l in &weights.layers {
        if let GpuFfnWeights::LatentMoE(moe) = &l.ffn {
            if moe.moe_idx == moe_idx {
                return Some(moe.expert_ff);
            }
        }
    }
    if let Some(mtp) = &weights.mtp {
        if mtp.moe.moe_idx == moe_idx {
            return Some(mtp.moe.expert_ff);
        }
    }
    None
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
        return Err(format!(
            "span_tc_subbatch_cap == 0 for dl={dl} fe={fe}"
        ));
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
            span_z_is_f16: false,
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
fn run_chunk_mixer_and_ffn_prefix(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    cfg: &NemoChonkConfig,
    layer: &super::gpu_weights::GpuTrunkLayer,
    slot_pool: &GpuSlotPool,
    mode: GpuBatchMode<'_>,
    cm: usize,
    lora_active: bool,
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
            launch_layer_ffn_prefix_gpu(ptx, &gemm, cfg, layer, cm, lora_active, sc, stream)?;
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
            launch_layer_ffn_prefix_gpu(ptx, &gemm, cfg, layer, cm, lora_active, sc, stream)?;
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
    let t_pcie_per_exp = ((expert_bytes as f64) / 10.5e9) * 1.0e6 + 25.0;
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
fn restore_borrowed_vram_slot(
    ptx: &NemoChonkPtx,
    weights: &GpuModelWeights,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    pool: Option<&PinnedWorkerPool>,
    bslot: BorrowedVramSlot,
    dl: usize,
    up_scratch: &mut [u8],
    dn_scratch: &mut [u8],
    stream: &CudaStream,
) -> Result<(), String> {
    let owner_fe = find_moe_expert_ff(weights, bslot.owner_moe_idx).ok_or_else(|| {
        format!(
            "restore_borrowed_vram_slot missing expert_ff for owner_moe_idx={}",
            bslot.owner_moe_idx
        )
    })?;
    let cmd = PromoteCmd {
        pool_idx: bslot.pool_idx,
        slot: bslot.slot,
        new_il: bslot.owner_moe_idx,
        new_eid: bslot.owner_eid,
        victim_il: usize::MAX,
        victim_eid: usize::MAX,
    };
    let mut restored = if let Some(ar) = arena {
        weights.vram_experts.promote_expert_from_arena(
            ptx,
            ar,
            &weights.moe_layer_indices,
            cmd,
            owner_fe,
            dl,
            up_scratch,
            dn_scratch,
            pool,
            stream,
        )?
    } else {
        0
    };
    if restored == 0 {
        if let Some(dax_s) = dax {
            restored = weights.vram_experts.promote_expert_from_dax(
                ptx,
                dax_s,
                &weights.moe_layer_indices,
                cmd,
                owner_fe,
                dl,
                up_scratch,
                dn_scratch,
                stream,
            )?;
        }
    }
    if restored == 0 {
        return Err(format!(
            "restore_borrowed_vram_slot failed for owner_moe_idx={} owner_eid={} (pool={} slot={})",
            bslot.owner_moe_idx, bslot.owner_eid, bslot.pool_idx, bslot.slot
        ));
    }
    Ok(())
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
    span_cfg.validate()?;
    let span_len = tokens.len();
    if span_len == 0 {
        return Ok(GpuBatchOutput {
            h_finals: Vec::new(),
            logits: Vec::new(),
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
    for &r in logit_rows {
        if r >= span_len {
            return Err(format!(
                "forward_span_prefill_gpu logit_row {r} >= span_len {span_len}"
            ));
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
    for layer in &weights.layers {
        if let GpuFfnWeights::LatentMoE(moe) = &layer.ffn {
            if span_tc_subbatch_cap(sc, dl, moe.expert_ff) == 0
                || ws.w_f16_max_elems < moe.expert_ff.saturating_mul(dl)
            {
                return Err(format!(
                    "forward_span_prefill_gpu scratch insufficient for MoE blk.{} fe={} dl={dl}",
                    layer.layer_idx, moe.expert_ff
                ));
            }
            moe_block_indices.push(layer.layer_idx);
        }
    }

    let n_trunk_moe = moe_block_indices.len().max(1);
    let promote_start = sc.vcache_promote_cursor % n_trunk_moe;
    let mut promote_budget = prefill_swaps_per_span;
    let step_allows_promote = promote_budget > 0;
    let n_turn_layers = promote_budget.saturating_mul(2).min(n_trunk_moe).max(1);

    let mut timings = GpuStepTimings::default();
    let mut h_finals = vec![0.0f32; span_len.saturating_mul(d)];
    let mut logits_out = vec![0.0f32; logit_rows.len().saturating_mul(vocab)];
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
        while c_start < span_len {
            let cm = (span_len - c_start).min(sc.max_batch);
            let chunk_scales: &[f32] = if row_lora_scales.len() == span_len {
                &row_lora_scales[c_start..c_start + cm]
            } else {
                &[]
            };
            let lora_active =
                sc.prepare_lora_scales(chunk_scales, weights.lora_pair_count > 0, stream)?;
            for t in 0..cm {
                sc.h_pos[t] = (start_pos + c_start + t) as i32;
            }
            sc.h_tok_offsets[0] = 0;
            sc.h_tok_counts[0] = cm as i32;
            sc.d_pos.upload_at_async(0, &sc.h_pos[..cm], stream)?;
            sc.d_tok_offsets
                .upload_at_async(0, &sc.h_tok_offsets[..1], stream)?;
            sc.d_tok_counts
                .upload_at_async(0, &sc.h_tok_counts[..1], stream)?;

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
                    &ws.h_span_streams[st_off..st_off + st_len],
                    stream,
                )?;
                let sh_off = c_start * d;
                sc.d_ffn_out.upload_at_async(
                    0,
                    &ws.h_span_shexp_out[sh_off..sh_off + cm * d],
                    stream,
                )?;
                let d_y_chunk =
                    ws.d_span_y_lat.as_device_ptr() + (c_start.saturating_mul(dl) * 4) as u64;
                if prev_had_cpu_miss {
                    let y_off = c_start * dl;
                    sc.d_cpu_miss_lat.upload_at_async(
                        0,
                        &ws.h_span_cpu_y_lat[y_off..y_off + cm * dl],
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
                for t in 0..cm {
                    let tok = tokens[c_start + t] as usize;
                    if tok >= vocab {
                        return Err(format!(
                            "forward_span_prefill_gpu token_id {tok} >= vocab_size {vocab}"
                        ));
                    }
                    token_embd.dequant_row(tok, &mut sc.h_emb[t * d..(t + 1) * d])?;
                }
                sc.d_emb.upload_at_async(0, &sc.h_emb[..cm * d], stream)?;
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
                run_chunk_mixer_and_ffn_prefix(
                    ptx,
                    Some(cublas),
                    cfg,
                    &weights.layers[mid_il],
                    slot_pool,
                    chunk_mode,
                    cm,
                    lora_active,
                    sc,
                    &mut timings,
                    stream,
                )?;
            }

            if let Some(n_il) = next_moe_il {
                let n_layer = &weights.layers[n_il];
                let GpuFfnWeights::LatentMoE(next_moe) = &n_layer.ffn else {
                    return Err(format!("span stage expected MoE at blk.{n_il}"));
                };
                let has_shortcut =
                    n_layer.hc_moe_read.is_some() && next_moe.ffn_pre_exp_norm.is_some();
                if has_shortcut {
                    if let (Some(hc_moe_read), Some(pre_norm)) =
                        (&n_layer.hc_moe_read, &next_moe.ffn_pre_exp_norm)
                    {
                        let want_q8 = cm < 16
                            && d % 32 == 0
                            && (next_moe.ffn_latent_down.ty == GgmlType::Q8_0
                                || next_moe.ffn_gate_inp.ty == GgmlType::Q8_0);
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
                    ws.d_span_z_lat.copy_from_dev_async(
                        c_start.saturating_mul(dl).saturating_mul(4),
                        sc.d_z_lat.as_device_ptr(),
                        cm.saturating_mul(dl).saturating_mul(4),
                        stream,
                    )?;
                    sc.d_moe_ids
                        .download_at_async(0, &mut sc.h_moe_ids[..cm * top_k], stream)?;
                    sc.d_moe_weights.download_at_async(
                        0,
                        &mut sc.h_moe_weights[..cm * top_k],
                        stream,
                    )?;
                    let z_off = c_start * dl;
                    sc.d_z_lat.download_at_async(
                        0,
                        &mut ws.h_span_z_lat[z_off..z_off + cm * dl],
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
                        sc,
                        &mut timings,
                        stream,
                    )?;
                    launch_moe_route_and_z_gpu(
                        ptx,
                        &gemm,
                        cfg,
                        next_moe,
                        sc.d_cur.as_device_ptr(),
                        false,
                        cm,
                        sc,
                        stream,
                    )?;
                    ws.d_span_z_lat.copy_from_dev_async(
                        c_start.saturating_mul(dl).saturating_mul(4),
                        sc.d_z_lat.as_device_ptr(),
                        cm.saturating_mul(dl).saturating_mul(4),
                        stream,
                    )?;
                    sc.d_moe_ids
                        .download_at_async(0, &mut sc.h_moe_ids[..cm * top_k], stream)?;
                    sc.d_moe_weights.download_at_async(
                        0,
                        &mut sc.h_moe_weights[..cm * top_k],
                        stream,
                    )?;
                    let z_off = c_start * dl;
                    sc.d_z_lat.download_at_async(
                        0,
                        &mut ws.h_span_z_lat[z_off..z_off + cm * dl],
                        stream,
                    )?;
                }
                let sh_off = c_start * d;
                sc.d_ffn_out.download_at_async(
                    0,
                    &mut ws.h_span_shexp_out[sh_off..sh_off + cm * d],
                    stream,
                )?;
                let st_off = c_start * s_cnt * d;
                sc.d_streams.download_at_async(
                    0,
                    &mut ws.h_span_streams[st_off..st_off + cm * s_cnt * d],
                    stream,
                )?;
                stream.synchronize()?;
                let slot_off = c_start * top_k;
                ws.h_span_eids[slot_off..slot_off + cm * top_k]
                    .copy_from_slice(&sc.h_moe_ids[..cm * top_k]);
                ws.h_span_topk_w[slot_off..slot_off + cm * top_k]
                    .copy_from_slice(&sc.h_moe_weights[..cm * top_k]);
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
                    &mut h_finals[c_start * d..(c_start + cm) * d],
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
                                .copy_from_slice(&sc.h_logits[i * vocab..(i + 1) * vocab]);
                        }
                        off_lr += cnt;
                    }
                } else {
                    stream.synchronize()?;
                }
                timings.head_us = timings
                    .head_us
                    .saturating_add(t_head.elapsed().as_micros() as u64);
            }

            c_start += cm;
        }

        let Some(n_il) = next_moe_il else {
            continue;
        };
        let GpuFfnWeights::LatentMoE(moe) = &weights.layers[n_il].ffn else {
            return Err(format!("span Sub-pass B expected MoE at blk.{n_il}"));
        };
        let moe_idx = moe.moe_idx;
        let fe = moe.expert_ff;
        let soa16 = weights.vram_experts.is_soa16(moe_idx);
        let vram_layout = if soa16 {
            Mxfp4WeightLayout::Soa16
        } else {
            Mxfp4WeightLayout::Raw
        };

        let plan = plan_span_layer_moe(
            span_len,
            top_k,
            cfg.n_expert,
            &ws.h_span_eids[..span_len * top_k],
            &ws.h_span_topk_w[..span_len * top_k],
            span_cfg,
            |eid| weights.vram_experts.lookup_ptrs(vcache, moe_idx, eid).is_some(),
        )?;

        let raw_up_b = weights.vram_experts.moe_up_bytes[moe_idx];
        let raw_dn_b = weights.vram_experts.moe_down_bytes[moe_idx];
        let r4_up_b = r4_matrix_bytes(fe, dl).unwrap_or(usize::MAX);
        let col_dn_b = col_major_mxfp4_bytes(dl, fe).unwrap_or(usize::MAX);
        let need_slot_bytes = raw_up_b
            .saturating_add(raw_dn_b)
            .max(r4_up_b.saturating_add(col_dn_b));

        let raw_candidates = select_borrow_candidates(
            vcache,
            moe_idx,
            span_cfg.borrow_slots.min(DEFAULT_SPAN_BORROW_SLOTS),
        );
        let valid_candidates: Vec<BorrowedVramSlot> = raw_candidates
            .into_iter()
            .filter(|c| {
                let Some((_, stride)) = weights
                    .vram_experts
                    .slot_device_ptr_and_stride(c.pool_idx, c.slot)
                else {
                    return false;
                };
                if stride < need_slot_bytes || need_slot_bytes > ws.stage_bytes {
                    return false;
                }
                let Some(&owner_il) = weights.moe_layer_indices.get(c.owner_moe_idx) else {
                    return false;
                };
                let has_arena = arena.is_some_and(|a| a.get_expert(owner_il, c.owner_eid).is_some());
                let has_dax = dax.is_some();
                has_arena || has_dax
            })
            .collect();

        let (gpu_miss_eids, cpu_miss_eids): (Vec<usize>, Vec<usize>) =
            if valid_candidates.is_empty() || (arena.is_none() && dax.is_none()) {
                let mut all_cpu = Vec::with_capacity(
                    plan.miss_pcie_tc_eids.len() + plan.miss_cpu_eids.len(),
                );
                all_cpu.extend_from_slice(&plan.miss_pcie_tc_eids);
                all_cpu.extend_from_slice(&plan.miss_cpu_eids);
                (Vec::new(), all_cpu)
            } else {
                let has_pool = pool.is_some_and(|p| p.n_threads() > 1);
                let split_k = choose_pcie_vs_cpu_split(
                    &plan.miss_pcie_tc_eids,
                    &plan.miss_cpu_eids,
                    &plan.buckets,
                    plan.vram_tc_eids.len() + plan.vram_gemv_eids.len(),
                    need_slot_bytes,
                    has_pool,
                );
                let gpu_part = plan.miss_pcie_tc_eids[..split_k].to_vec();
                let mut cpu_part = Vec::with_capacity(
                    (plan.miss_pcie_tc_eids.len() - split_k) + plan.miss_cpu_eids.len(),
                );
                cpu_part.extend_from_slice(&plan.miss_pcie_tc_eids[split_k..]);
                cpu_part.extend_from_slice(&plan.miss_cpu_eids);
                (gpu_part, cpu_part)
            };

        let mut gpu_vram_eids = Vec::with_capacity(plan.vram_tc_eids.len() + plan.vram_gemv_eids.len());
        gpu_vram_eids.extend_from_slice(&plan.vram_tc_eids);
        gpu_vram_eids.extend_from_slice(&plan.vram_gemv_eids);

        let mut pack_off = 0usize;
        let mut vram_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(gpu_vram_eids.len());
        for &eid in &gpu_vram_eids {
            let b = &plan.buckets[eid];
            let cnt = b.len();
            for i in 0..cnt {
                ws.h_span_row_ids[pack_off + i] = b.tok_indices[i] as i32;
                ws.h_span_weights[pack_off + i] = b.weights[i];
            }
            vram_ranges.push((eid, pack_off, cnt));
            pack_off += cnt;
        }
        let mut pcie_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(gpu_miss_eids.len());
        for &eid in &gpu_miss_eids {
            let b = &plan.buckets[eid];
            let cnt = b.len();
            for i in 0..cnt {
                ws.h_span_row_ids[pack_off + i] = b.tok_indices[i] as i32;
                ws.h_span_weights[pack_off + i] = b.weights[i];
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
        let mut cpu_groups: Vec<SpanExpertGroup<'_>> = Vec::with_capacity(cpu_miss_eids.len());
        for (i, &eid) in cpu_miss_eids.iter().enumerate() {
            cpu_groups.push(SpanExpertGroup {
                expert_id: eid,
                token_indices: &cpu_tok_vecs[i],
                token_weights: &plan.buckets[eid].weights,
            });
        }

        ws.d_span_y_lat
            .memset_zero_async(0, span_len.saturating_mul(dl).saturating_mul(4), stream)?;
        if pack_off > 0 {
            ws.d_span_row_ids
                .upload_at_async(0, &ws.h_span_row_ids[..pack_off], stream)?;
            ws.d_span_weights
                .upload_at_async(0, &ws.h_span_weights[..pack_off], stream)?;
        }

        let has_cpu_work = !cpu_groups.is_empty();
        if has_cpu_work {
            ws.h_span_cpu_y_lat[..span_len * dl].fill(0.0);
        }

        let t_moe = Instant::now();
        let (gpu_res, cpu_res, cpu_us, restore_res) = {
            let borrow_guard = if !pcie_ranges.is_empty() {
                Some(ws.borrow_state.acquire(&valid_candidates)?)
            } else {
                None
            };

            let borrowed_slots_copy: Vec<BorrowedVramSlot> = borrow_guard
                .as_ref()
                .map_or_else(Vec::new, |g| g.slots().to_vec());

            let (gpu_res, cpu_res, cpu_us) = {
                let d_span_z_ptr = ws.d_span_z_lat.as_device_ptr();
                let d_span_y_ptr = ws.d_span_y_lat.as_device_ptr();
                let d_span_w_f16_ptr = ws.d_span_w_f16.as_device_ptr();
                let w_f16_max_elems = ws.w_f16_max_elems;
                let d_rids_base = ws.d_span_row_ids.as_device_ptr();
                let d_wts_base = ws.d_span_weights.as_device_ptr();
                let h_span_z_ref = &ws.h_span_z_lat[..span_len * dl];
                let h_span_cpu_y_mut = &mut ws.h_span_cpu_y_lat[..span_len * dl];
                let dma_stream_ref = &ws.dma_stream;
                let dma_done_ref = &ws.dma_done;
                let comp_done_ref = &ws.comp_done;
                let h_dma_stage_mut = &mut ws.h_dma_stage;
                let cpu_groups_ref = &cpu_groups;
                let relu2_clamp = cfg.relu2_tanh_clamp;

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

                        for &(eid, off, cnt) in &vram_ranges {
                            let Some((up_p, dn_p)) =
                                weights.vram_experts.lookup_ptrs(vcache, moe_idx, eid)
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
                                w_f16_max_elems,
                                vram_layout,
                                vram_layout,
                                up_p,
                                dn_p,
                                d_rids_base + (off * 4) as u64,
                                d_wts_base + (off * 4) as u64,
                                cnt,
                                dl,
                                fe,
                                cfg.relu2_tanh_clamp,
                                stream,
                            )?;
                            vram_hit_assigns = vram_hit_assigns.saturating_add(cnt as u64);
                        }

                    if !pcie_ranges.is_empty() && !borrowed_slots_copy.is_empty() {
                        let n_b = borrowed_slots_copy.len();
                        for b in 0..n_b {
                            comp_done_ref[b].record(stream)?;
                        }
                        for (idx, &(eid, off, cnt)) in pcie_ranges.iter().enumerate() {
                            let b = idx % n_b;
                            let bslot = borrowed_slots_copy[b];
                            if idx >= n_b {
                                dma_done_ref[b].synchronize()?;
                            }
                            let (up_layout, dn_layout, up_len, dn_len) =
                                if let Some(view) = arena.and_then(|a| a.get_expert(n_il, eid)) {
                                    let up_b = core::mem::size_of_val(view.w_up_r4);
                                    let dn_b = view.w_down_col.data.len();
                                    let tot = up_b.saturating_add(dn_b);
                                    if tot > h_dma_stage_mut[b].len() {
                                        return Err(format!(
                                            "span DMA stage len {} < {tot}",
                                            h_dma_stage_mut[b].len()
                                        ));
                                    }
                                    // SAFETY: BlockMxfp4R4 is POD #[repr(C)] and up_b == size_of_val(view.w_up_r4).
                                    let up_bytes = unsafe {
                                        core::slice::from_raw_parts(
                                            view.w_up_r4.as_ptr() as *const u8,
                                            up_b,
                                        )
                                    };
                                    h_dma_stage_mut[b][..up_b].copy_from_slice(up_bytes);
                                    h_dma_stage_mut[b][up_b..tot]
                                        .copy_from_slice(view.w_down_col.data);
                                    pcie_zone_a_exps = pcie_zone_a_exps.saturating_add(1);
                                    pcie_zone_a_bytes =
                                        pcie_zone_a_bytes.saturating_add(tot as u64);
                                    (
                                        Mxfp4WeightLayout::R4,
                                        Mxfp4WeightLayout::ColMajor,
                                        up_b,
                                        dn_b,
                                    )
                                } else if let Some(dax_s) = dax {
                                    let Some(view) = dax_s.get_expert_checked(n_il, eid)? else {
                                        return Err(format!(
                                            "span prefill missing DAX expert blk.{n_il} eid={eid}"
                                        ));
                                    };
                                    let up_b = view.raw_w_up.len();
                                    let dn_b = view.raw_w_down.len();
                                    let tot = up_b.saturating_add(dn_b);
                                    if tot > h_dma_stage_mut[b].len() {
                                        return Err(format!(
                                            "span DAX DMA stage len {} < {tot}",
                                            h_dma_stage_mut[b].len()
                                        ));
                                    }
                                    h_dma_stage_mut[b][..up_b].copy_from_slice(view.raw_w_up);
                                    h_dma_stage_mut[b][up_b..tot]
                                        .copy_from_slice(view.raw_w_down);
                                    dax_s.record_cold_read(1, tot);
                                    pcie_dax_exps = pcie_dax_exps.saturating_add(1);
                                    (Mxfp4WeightLayout::Raw, Mxfp4WeightLayout::Raw, up_b, dn_b)
                                } else {
                                    return Err(format!(
                                        "span prefill missing Zone-A/DAX expert blk.{n_il} eid={eid}"
                                    ));
                                };

                            let tot = up_len.saturating_add(dn_len);
                            let Some((slot_dptr, stride)) = weights
                                .vram_experts
                                .slot_device_ptr_and_stride(bslot.pool_idx, bslot.slot)
                            else {
                                return Err(format!(
                                    "span invalid borrowed slot pool={} slot={}",
                                    bslot.pool_idx, bslot.slot
                                ));
                            };
                            if tot > stride {
                                return Err(format!(
                                    "span borrowed slot stride {stride} < expert bytes {tot}"
                                ));
                            }
                            let slot_off = bslot.slot.saturating_mul(stride);
                            dma_stream_ref.wait_event(&comp_done_ref[b])?;
                            weights.vram_experts.pool_bufs[bslot.pool_idx].upload_at_async(
                                slot_off,
                                &h_dma_stage_mut[b][..tot],
                                dma_stream_ref,
                            )?;
                            dma_done_ref[b].record(dma_stream_ref)?;
                            stream.wait_event(&dma_done_ref[b])?;

                            launch_span_expert_tc_chunked(
                                ptx,
                                cublas,
                                sc,
                                d_span_z_ptr,
                                d_span_y_ptr,
                                d_span_w_f16_ptr,
                                w_f16_max_elems,
                                up_layout,
                                dn_layout,
                                slot_dptr,
                                slot_dptr + up_len as u64,
                                d_rids_base + (off * 4) as u64,
                                d_wts_base + (off * 4) as u64,
                                cnt,
                                dl,
                                fe,
                                cfg.relu2_tanh_clamp,
                                stream,
                            )?;
                            comp_done_ref[b].record(stream)?;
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
                        Err(_) => (Err("span CPU MoE worker thread panicked".to_string()), 0u64),
                    }
                } else {
                    (Ok(crate::cpu_moe::CpuMoeDispatchStats::default()), 0u64)
                };
                (gpu_out, cpu_out, cpu_elapsed)
            })
        };

            if borrow_guard.is_some() {
                let _ = stream.synchronize();
                let _ = ws.dma_stream.synchronize();
            }
            let restore_res = if let Some(guard) = borrow_guard {
                guard.restore_with(|bslot| {
                    restore_borrowed_vram_slot(
                        ptx,
                        weights,
                        arena,
                        dax,
                        pool,
                        bslot,
                        dl,
                        &mut sc.h_promote_up,
                        &mut sc.h_promote_dn,
                        stream,
                    )
                })
            } else {
                Ok(0)
            };
            (gpu_res, cpu_res, cpu_us, restore_res)
        };

        if ws.borrow_state.active_borrowed() != 0 {
            return Err(format!(
                "VcacheBorrowState leaked {} borrowed slots on blk.{n_il}",
                ws.borrow_state.active_borrowed()
            ));
        }

        restore_res?;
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

        sc.h_all_eids.clear();
        for &eid_i in &ws.h_span_eids[..span_len * top_k] {
            if eid_i >= 0 {
                sc.h_all_eids.push(eid_i as usize);
            }
        }
        let layer_turn =
            (moe_idx + n_trunk_moe - promote_start) % n_trunk_moe < n_turn_layers;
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
        checkpoints: BTreeMap::new(),
        timings,
    })
}
