use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use std::time::Instant;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::cublas::CublasHandle;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaBuffer, CudaContext, CudaPinnedBuffer, CudaStream, CudaVmmChunk, CudaVmmRange};
use ti_format::gguf::GgmlType;
use ti_sched::{DraftCandidate, SamplingParams};

use crate::config::{
    elastic_kv_target_chunks, NemoChonkConfig, NemoChonkKvQuant, NC_KV_VMM_INIT_TOKENS,
    NEMOCHONK_DEFAULT_L2_EPS,
};
use crate::cpu_moe::{
    AsyncCpuMoeGuard, AsyncCpuMoeRunner, BatchExpertRoute, CpuMoePrecision,
};
use crate::forward_cpu::RawWeightMatrix;
use crate::ptx::{
    MoePlanPublishGrouped4Args, MoePlanPublishGrouped8Args, MoePlanPublishM1Args,
    NcCompactLogitsWire, NcHist1024Wire, NcMoeGroup4Desc, NcMoeGroup8Desc, NcMoeTopKDesc,
    NemoChonkPtx, NC_BLOCK_Q8_1_BYTES, NC_COMPACT_LOGITS_PARTS, NC_HIST1024_PARTS,
    NC_LOGITS_TOPK_MAX, NC_MOE_GROUP4_MAX, NC_MOE_GROUP8_MAX, NC_MOE_TOPK_MAX,
    NC_Q8_0_BLOCK_BYTES,
};
use crate::repack_r4::{
    moe_mid_sparse_alias_layout, NemochonkCpuArena, OptaneDaxDirectStore,
    MOE_MID_SPARSE_MASK_ALIGN_BYTES,
};
use crate::vcache::NemoChonkVcache;

use super::cuda_graphs::{GraphSegmentKey, NemoChonkDecodeGraphs, GRAPH_MULTI_SLOT_TAG};
use super::gpu_weights::{
    alloc_tracked, max_trunk_gemm_weight_elems, GpuEngramGraft, GpuFfnWeights, GpuGdpWeights,
    GpuGemmCtx, GpuLatentMoeWeights, GpuMixerWeights, GpuModelWeights, GpuMqaDsaWeights,
    GpuTrunkLayer, GpuWideResFfn, SharedF16X,
};
use super::hybrid_graph::{
    kv_bucket_for_max_n_kv, run_whole_step_poll_loop, whole_graph_task_tag_for_layer,
    NcWholeStepResources, WholeStepGraphKey,
};
use super::span_prefill::MAX_SINGLE_PASS_SPAN_TOKENS;
use super::{sample_draft_candidate, sample_draft_from_topk};

pub const MAX_MQA_SPLITS: usize = 8;
pub const PREFILL_CHUNK_MAX: usize = 256;
pub const DECODE_BATCH_MAX: usize = 8;
pub const MTP_CATCHUP_CHUNK_MAX: usize = 64;
pub const DSA_SCORE_SCRATCH_TARGET_BYTES: usize = 8 * 1024 * 1024;

#[inline]
pub fn dsa_scores_scratch_bytes(max_batch: usize, max_context: usize) -> usize {
    let full = max_batch.saturating_mul(max_context).saturating_mul(4);
    let min_decode = DECODE_BATCH_MAX
        .min(max_batch)
        .max(1)
        .saturating_mul(max_context)
        .saturating_mul(4);
    let cap = DSA_SCORE_SCRATCH_TARGET_BYTES.max(min_decode);
    full.min(cap).max(4)
}

#[inline]
pub fn dsa_scores_tile_m(
    score_buf_bytes: usize,
    m: usize,
    n_kv: usize,
    idx_heads: usize,
    idx_dim: usize,
) -> Result<usize, String> {
    if m == 0 || n_kv == 0 {
        return Ok(0);
    }
    let row_bytes = n_kv
        .checked_mul(4)
        .ok_or_else(|| format!("dsa_scores_tile_m row_bytes overflow n_kv={n_kv}"))?;
    let max_rows = score_buf_bytes / row_bytes;
    if max_rows == 0 {
        return Err(format!(
            "d_dsa_scores buffer too small: bytes={score_buf_bytes} < row_bytes={row_bytes} (n_kv={n_kv})"
        ));
    }
    if max_rows >= m {
        return Ok(m);
    }
    let q_elems = idx_heads.saturating_mul(idx_dim);
    let kernel_m_tile = if q_elems > 0 && q_elems <= 4096 {
        (4096 / q_elems).clamp(1, 8)
    } else {
        1
    };
    if max_rows >= kernel_m_tile {
        Ok((max_rows / kernel_m_tile) * kernel_m_tile)
    } else {
        Ok(max_rows)
    }
}
const GPU_SAMPLE_BLOCKS_MAX: usize = 64;
const PREFILL_WARMUP_MIN_TOKENS: usize = 64;
const VCACHE_PROFILED_DECAY: f32 = 0.998;
const VCACHE_PROFILED_HYSTERESIS: f32 = 2.0;
const VCACHE_PREFILL_HOT_DECAY: f32 = 0.995;
const VCACHE_PREFILL_HOT_HYSTERESIS: f32 = 1.6;
const VCACHE_UNPROFILED_DECAY: f32 = 0.992;
const VCACHE_UNPROFILED_HYSTERESIS: f32 = 1.15;

pub trait PinnedPod: Copy {}
impl PinnedPod for u8 {}
impl PinnedPod for u32 {}
impl PinnedPod for i32 {}
impl PinnedPod for u64 {}
impl PinnedPod for f32 {}
impl PinnedPod for NcMoeTopKDesc {}
impl PinnedPod for NcMoeGroup4Desc {}
impl PinnedPod for NcMoeGroup8Desc {}
impl PinnedPod for NcCompactLogitsWire {}
impl PinnedPod for NcHist1024Wire {}

pub enum GpuMtpDraftShortlist {
    Full,
    Prefix(usize),
    Custom {
        h_ids: Vec<u32>,
        d_ids: CudaBuffer,
    },
}

impl GpuMtpDraftShortlist {
    #[inline]
    pub fn effective_vocab(&self, full_vocab: usize) -> usize {
        match self {
            Self::Full => full_vocab,
            Self::Prefix(n) => (*n).min(full_vocab).max(1),
            Self::Custom { h_ids, .. } => h_ids.len().max(1),
        }
    }

    #[inline]
    pub fn remap_id(&self, local_id: i32) -> Result<i32, String> {
        match self {
            Self::Full | Self::Prefix(_) => Ok(local_id),
            Self::Custom { h_ids, .. } => {
                let idx = usize::try_from(local_id)
                    .map_err(|_| format!("negative shortlist local_id {local_id}"))?;
                let full_id = *h_ids.get(idx).ok_or_else(|| {
                    format!(
                        "shortlist local_id {idx} out of range 0..{}",
                        h_ids.len()
                    )
                })?;
                i32::try_from(full_id)
                    .map_err(|_| format!("shortlist token id {full_id} overflows i32"))
            }
        }
    }
}

pub struct PinnedBuf<T: PinnedPod> {
    raw: CudaPinnedBuffer,
    len: usize,
    _marker: core::marker::PhantomData<T>,
}

impl<T: PinnedPod> PinnedBuf<T> {
    pub fn alloc_zeroed(ctx: &CudaContext, len: usize) -> Result<Self, String> {
        let elem_size = core::mem::size_of::<T>();
        let elem_align = core::mem::align_of::<T>();
        let bytes = len
            .checked_mul(elem_size)
            .ok_or_else(|| "PinnedBuf byte size overflow".to_string())?
            .max(elem_align.max(4));
        let mut raw = ctx.alloc_pinned_bytes(bytes)?;
        if (raw.as_ptr() as usize) % elem_align != 0 {
            return Err(format!(
                "CudaPinnedBuffer ptr {:p} not aligned to {elem_align}",
                raw.as_ptr()
            ));
        }
        raw.as_mut_slice().fill(0);
        Ok(Self {
            raw,
            len,
            _marker: core::marker::PhantomData,
        })
    }
}

impl<T: PinnedPod> Deref for PinnedBuf<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        // SAFETY: raw is aligned to align_of::<T>(), zero-initialized, and covers len * size_of::<T>() bytes for PinnedPod T.
        unsafe { core::slice::from_raw_parts(self.raw.as_ptr() as *const T, self.len) }
    }
}

impl<T: PinnedPod> DerefMut for PinnedBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: raw is exclusively owned, aligned to align_of::<T>(), zero-initialized, and covers len * size_of::<T>() bytes for PinnedPod T.
        unsafe { core::slice::from_raw_parts_mut(self.raw.as_mut_ptr() as *mut T, self.len) }
    }
}

#[inline]
pub fn use_fused_gdp_conv(cfg: &NemoChonkConfig) -> bool {
    cfg.ssm_state_size == 128
        && cfg.gdp_v_head_dim() == 64
        && cfg.ssm_num_householder == 3
        && cfg.ssm_conv_kernel == 4
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuStepTimings {
    pub gpu_trunk_us: u64,
    pub gdp_us: u64,
    pub attn_dsa_us: u64,
    pub gpu_moe_us: u64,
    pub cpu_moe_us: u64,
    pub overlap_saved_us: u64,
    pub head_us: u64,
    pub vram_hits: u64,
    pub zone_a_hits: u64,
    pub optane_hits: u64,
    pub zone_a_bytes_read: u64,
    pub optane_bytes_read: u64,
    pub wdown_skipped_cols: u64,
    pub wdown_total_cols: u64,
    pub vcache_promotes: u64,
    pub vcache_promote_us: u64,
    pub vcache_promote_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub enum GpuLogitReadout<'a> {
    Full,
    GreedyArgmax,
    CompactWithZ {
        inv_temps: &'a [f32],
        top_k: usize,
    },
    Hist1024 {
        inv_temps: &'a [f32],
        top_ps: &'a [f32],
        top_ks: &'a [u32],
    },
}

#[derive(Clone, Debug)]
pub struct GpuStepTrace {
    pub h_final: Vec<f32>,
    pub logits: Vec<f32>,
    pub compact_wires: Vec<NcCompactLogitsWire>,
    pub argmax_ids: Vec<u32>,
    pub checkpoints: BTreeMap<String, Vec<f32>>,
    pub moe_topk: BTreeMap<usize, Vec<(usize, f32)>>,
    pub timings: GpuStepTimings,
}

#[derive(Clone, Debug)]
pub struct GpuBatchOutput {
    pub h_finals: Vec<f32>,
    pub logits: Vec<f32>,
    pub compact_wires: Vec<NcCompactLogitsWire>,
    pub argmax_ids: Vec<u32>,
    pub checkpoints: BTreeMap<String, Vec<f32>>,
    pub timings: GpuStepTimings,
}

fn collect_greedy_argmax_ids(raw_ids: &[i32], vocab: usize) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(raw_ids.len());
    for (row, &id) in raw_ids.iter().enumerate() {
        if id < 0 || (id as usize) >= vocab {
            return Err(format!(
                "GPU greedy argmax row {row} produced out-of-range id {id} for vocab {vocab}"
            ));
        }
        out.push(id as u32);
    }
    Ok(out)
}

fn download_ckpt_f32(
    buf: &CudaBuffer,
    n: usize,
    stream: &CudaStream,
) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; n];
    if n > 0 {
        buf.download_at_async(0, &mut out, stream)?;
        stream.synchronize()?;
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub enum GpuBatchMode<'a> {
    SingleSeqPrefill {
        slot: usize,
        start_pos: usize,
    },
    MultiSlotDecode {
        slots: &'a [usize],
        positions: &'a [i32],
    },
    SpecVerify {
        slot: usize,
        start_pos: usize,
    },
}

pub enum GpuKvBuffer {
    Eager(CudaBuffer),
    Vmm {
        range: CudaVmmRange,
        row_bytes: usize,
        max_context: usize,
    },
}

impl GpuKvBuffer {
    #[inline]
    pub fn as_device_ptr(&self) -> CUdeviceptr {
        match self {
            Self::Eager(b) => b.as_device_ptr(),
            Self::Vmm { range, .. } => range.as_device_ptr(),
        }
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        match self {
            Self::Eager(b) => b.bytes(),
            Self::Vmm { range, .. } => range.mapped_bytes(),
        }
    }

    #[inline]
    pub fn is_vmm(&self) -> bool {
        matches!(self, Self::Vmm { .. })
    }

    #[inline]
    pub fn granularity(&self) -> usize {
        match self {
            Self::Eager(_) => 0,
            Self::Vmm { range, .. } => range.granularity(),
        }
    }

    pub fn needed_vmm_chunks(&self, needed_tokens: usize) -> usize {
        let Self::Vmm {
            range,
            row_bytes,
            max_context,
        } = self
        else {
            return 0;
        };
        let want = elastic_kv_target_chunks(
            needed_tokens,
            *max_context,
            *row_bytes,
            range.granularity(),
            range.capacity_chunks(),
        );
        want.saturating_sub(range.mapped_chunks())
    }

    pub fn grow_vmm_to(
        &mut self,
        ctx: &CudaContext,
        needed_tokens: usize,
        donors: &mut Vec<CudaVmmChunk>,
    ) -> Result<usize, String> {
        let Self::Vmm {
            range,
            row_bytes,
            max_context,
        } = self
        else {
            return Ok(0);
        };
        let gran = range.granularity();
        let want = elastic_kv_target_chunks(
            needed_tokens,
            *max_context,
            *row_bytes,
            gran,
            range.capacity_chunks(),
        );
        let mut added = 0usize;
        while range.mapped_chunks() < want {
            let ch = match donors.pop() {
                Some(c) => c,
                None => ctx.create_vmm_chunk(gran)?,
            };
            if let Err((_c, e)) = range.map_chunk(ch) {
                return Err(e);
            }
            added += 1;
        }
        Ok(added)
    }

    pub fn shrink_vmm_to(&mut self, keep_tokens: usize) -> Result<Vec<CudaVmmChunk>, String> {
        let Self::Vmm {
            range,
            row_bytes,
            max_context,
        } = self
        else {
            return Ok(Vec::new());
        };
        let want = elastic_kv_target_chunks(
            keep_tokens,
            *max_context,
            *row_bytes,
            range.granularity(),
            range.capacity_chunks(),
        );
        let mut freed = Vec::new();
        while range.mapped_chunks() > want {
            if let Some(ch) = range.unmap_pop()? {
                freed.push(ch);
            } else {
                break;
            }
        }
        Ok(freed)
    }

    pub fn upload_at_async<T>(
        &self,
        byte_offset: usize,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        match self {
            Self::Eager(b) => b.upload_at_async(byte_offset, src, stream),
            Self::Vmm { range, .. } => range.upload_at_async(byte_offset, src, stream),
        }
    }

    pub fn download_at_async<T>(
        &self,
        byte_offset: usize,
        dst: &mut [T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        match self {
            Self::Eager(b) => b.download_at_async(byte_offset, dst, stream),
            Self::Vmm { range, .. } => range.download_at_async(byte_offset, dst, stream),
        }
    }
}

fn alloc_kv_buffer(
    ctx: &CudaContext,
    max_context: usize,
    row_bytes: usize,
    vmm_gran: Option<usize>,
    init_tokens: usize,
    vram_used: &mut usize,
    vram_cap: usize,
) -> Result<GpuKvBuffer, String> {
    let total_bytes = max_context.saturating_mul(row_bytes);
    if let Some(gran) = vmm_gran.filter(|&g| g > 0 && total_bytes > 0) {
        let mut range = ctx.reserve_vmm_range(total_bytes)?;
        let want_chunks = elastic_kv_target_chunks(
            init_tokens,
            max_context,
            row_bytes,
            gran,
            range.capacity_chunks(),
        );
        let add_bytes = want_chunks
            .checked_mul(gran)
            .ok_or_else(|| "VMM KV init bytes overflow".to_string())?;
        let next = vram_used
            .checked_add(add_bytes)
            .ok_or_else(|| "VRAM usage counter overflow".to_string())?;
        if next > vram_cap {
            return Err(format!(
                "NemoChonk VRAM budget exceeded: need {} MiB > cap {} MiB (VMM KV init)",
                next >> 20,
                vram_cap >> 20
            ));
        }
        for _ in 0..want_chunks {
            let ch = ctx.create_vmm_chunk(gran)?;
            if let Err((_c, e)) = range.map_chunk(ch) {
                return Err(e);
            }
        }
        *vram_used = next;
        Ok(GpuKvBuffer::Vmm {
            range,
            row_bytes,
            max_context,
        })
    } else {
        Ok(GpuKvBuffer::Eager(alloc_tracked(
            ctx,
            total_bytes,
            vram_used,
            vram_cap,
        )?))
    }
}

pub struct GpuSlotPool {
    pub gdp_conv_pools: Vec<CudaBuffer>,
    pub gdp_s_pools: Vec<CudaBuffer>,
    pub gdp_layer_slot: Vec<Option<usize>>,
    pub gdp_conv_slot_bytes: usize,
    pub gdp_s_slot_bytes: usize,
    pub d_slot_conv_ptrs: Vec<CudaBuffer>,
    pub d_slot_s_ptrs: Vec<CudaBuffer>,
    pub mqa_k_caches: Vec<Vec<GpuKvBuffer>>,
    pub mqa_v_caches: Vec<Vec<GpuKvBuffer>>,
    pub mqa_idx_k_caches: Vec<Vec<GpuKvBuffer>>,
    pub mqa_layer_slot: Vec<Option<usize>>,
    pub mtp_k_caches: Vec<Option<GpuKvBuffer>>,
    pub mtp_v_caches: Vec<Option<GpuKvBuffer>>,
    pub mtp_idx_k_caches: Vec<Option<GpuKvBuffer>>,
    pub max_slots: usize,
    pub max_context: usize,
    pub kv_quant: NemoChonkKvQuant,
    pub vmm_kv_enabled: bool,
    pub vmm_granularity: usize,
    pub seq_len: Vec<usize>,
    pub mtp_seq_len: Vec<usize>,
    pub last_h_final: Vec<Vec<f32>>,
    pub in_use: Vec<bool>,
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

impl GpuSlotPool {
    #[allow(clippy::too_many_arguments)]
    pub fn allocate(
        ctx: &CudaContext,
        stream: &CudaStream,
        cfg: &NemoChonkConfig,
        max_slots: usize,
        max_context: usize,
        kv_quant: NemoChonkKvQuant,
        use_vmm_kv: bool,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let slots = max_slots.max(1);
        let vmm_gran = if use_vmm_kv {
            ctx.vmm_granularity()?
        } else {
            None
        };
        let block_count = cfg.block_count();
        let conv_ch = cfg.gdp_conv_channels();
        let conv_slot_bytes = (cfg.ssm_conv_kernel.saturating_sub(1))
            .saturating_mul(conv_ch)
            .saturating_mul(4);
        let s_slot_bytes = cfg
            .ssm_group_count
            .saturating_mul(cfg.gdp_v_head_dim())
            .saturating_mul(cfg.ssm_state_size)
            .saturating_mul(4);

        let kv_row_b = kv_row_bytes(cfg.head_dim, kv_quant)?;
        let v_row_b = kv_row_bytes(cfg.value_head_dim, kv_quant)?;
        let idx_row_b = kv_row_bytes(cfg.indexer_head_dim, kv_quant)?;

        let mut gdp_conv_pools = Vec::new();
        let mut gdp_s_pools = Vec::new();
        let mut gdp_layer_slot = vec![None; block_count];
        let mut mqa_layer_slot = vec![None; block_count];
        let mut n_mqa_trunk = 0usize;

        for il in 0..cfg.n_layer {
            if cfg.is_gdp_layer(il) {
                let gslot = gdp_conv_pools.len();
                let cb = alloc_tracked(
                    ctx,
                    slots.saturating_mul(conv_slot_bytes),
                    vram_used,
                    vram_cap,
                )?;
                let sb = alloc_tracked(
                    ctx,
                    slots.saturating_mul(s_slot_bytes),
                    vram_used,
                    vram_cap,
                )?;
                cb.memset_zero_async(0, cb.bytes(), stream)?;
                sb.memset_zero_async(0, sb.bytes(), stream)?;
                gdp_conv_pools.push(cb);
                gdp_s_pools.push(sb);
                gdp_layer_slot[il] = Some(gslot);
            } else {
                mqa_layer_slot[il] = Some(n_mqa_trunk);
                n_mqa_trunk += 1;
            }
        }

        let n_gdp = gdp_conv_pools.len();
        let mut d_slot_conv_ptrs = Vec::with_capacity(slots);
        let mut d_slot_s_ptrs = Vec::with_capacity(slots);
        let mut mqa_k_caches = Vec::with_capacity(slots);
        let mut mqa_v_caches = Vec::with_capacity(slots);
        let mut mqa_idx_k_caches = Vec::with_capacity(slots);
        let mut mtp_k_caches = Vec::with_capacity(slots);
        let mut mtp_v_caches = Vec::with_capacity(slots);
        let mut mtp_idx_k_caches = Vec::with_capacity(slots);

        for slot in 0..slots {
            let mut conv_ptrs_h = Vec::with_capacity(n_gdp);
            let mut s_ptrs_h = Vec::with_capacity(n_gdp);
            for g in 0..n_gdp {
                conv_ptrs_h.push(
                    gdp_conv_pools[g].as_device_ptr()
                        + (slot.saturating_mul(conv_slot_bytes)) as u64,
                );
                s_ptrs_h.push(
                    gdp_s_pools[g].as_device_ptr() + (slot.saturating_mul(s_slot_bytes)) as u64,
                );
            }
            let d_cp = alloc_tracked(ctx, n_gdp.max(1) * 8, vram_used, vram_cap)?;
            let d_sp = alloc_tracked(ctx, n_gdp.max(1) * 8, vram_used, vram_cap)?;
            if !conv_ptrs_h.is_empty() {
                d_cp.upload_async(&conv_ptrs_h, stream)?;
                d_sp.upload_async(&s_ptrs_h, stream)?;
            }
            d_slot_conv_ptrs.push(d_cp);
            d_slot_s_ptrs.push(d_sp);

            let init_toks = if slot == 0 {
                max_context.min(NC_KV_VMM_INIT_TOKENS)
            } else {
                0
            };
            let mut mk = Vec::with_capacity(n_mqa_trunk);
            let mut mv = Vec::with_capacity(n_mqa_trunk);
            let mut mi = Vec::with_capacity(n_mqa_trunk);
            for _ in 0..n_mqa_trunk {
                mk.push(alloc_kv_buffer(
                    ctx,
                    max_context,
                    kv_row_b,
                    vmm_gran,
                    init_toks,
                    vram_used,
                    vram_cap,
                )?);
                mv.push(alloc_kv_buffer(
                    ctx,
                    max_context,
                    v_row_b,
                    vmm_gran,
                    init_toks,
                    vram_used,
                    vram_cap,
                )?);
                mi.push(alloc_kv_buffer(
                    ctx,
                    max_context,
                    idx_row_b,
                    vmm_gran,
                    init_toks,
                    vram_used,
                    vram_cap,
                )?);
            }
            mqa_k_caches.push(mk);
            mqa_v_caches.push(mv);
            mqa_idx_k_caches.push(mi);

            if cfg.has_mtp() {
                mtp_k_caches.push(Some(alloc_kv_buffer(
                    ctx,
                    max_context,
                    kv_row_b,
                    vmm_gran,
                    init_toks,
                    vram_used,
                    vram_cap,
                )?));
                mtp_v_caches.push(Some(alloc_kv_buffer(
                    ctx,
                    max_context,
                    v_row_b,
                    vmm_gran,
                    init_toks,
                    vram_used,
                    vram_cap,
                )?));
                mtp_idx_k_caches.push(Some(alloc_kv_buffer(
                    ctx,
                    max_context,
                    idx_row_b,
                    vmm_gran,
                    init_toks,
                    vram_used,
                    vram_cap,
                )?));
            } else {
                mtp_k_caches.push(None);
                mtp_v_caches.push(None);
                mtp_idx_k_caches.push(None);
            }
        }

        Ok(Self {
            gdp_conv_pools,
            gdp_s_pools,
            gdp_layer_slot,
            gdp_conv_slot_bytes: conv_slot_bytes,
            gdp_s_slot_bytes: s_slot_bytes,
            d_slot_conv_ptrs,
            d_slot_s_ptrs,
            mqa_k_caches,
            mqa_v_caches,
            mqa_idx_k_caches,
            mqa_layer_slot,
            mtp_k_caches,
            mtp_v_caches,
            mtp_idx_k_caches,
            max_slots: slots,
            max_context,
            kv_quant,
            vmm_kv_enabled: vmm_gran.is_some(),
            vmm_granularity: vmm_gran.unwrap_or(0),
            seq_len: vec![0; slots],
            mtp_seq_len: vec![0; slots],
            last_h_final: vec![vec![0.0f32; cfg.n_embd]; slots],
            in_use: vec![false; slots],
        })
    }

    pub fn mapped_kv_bytes(&self) -> usize {
        let mut total = 0usize;
        for s in 0..self.max_slots {
            for b in &self.mqa_k_caches[s] {
                total = total.saturating_add(b.mapped_bytes());
            }
            for b in &self.mqa_v_caches[s] {
                total = total.saturating_add(b.mapped_bytes());
            }
            for b in &self.mqa_idx_k_caches[s] {
                total = total.saturating_add(b.mapped_bytes());
            }
            if let Some(b) = &self.mtp_k_caches[s] {
                total = total.saturating_add(b.mapped_bytes());
            }
            if let Some(b) = &self.mtp_v_caches[s] {
                total = total.saturating_add(b.mapped_bytes());
            }
            if let Some(b) = &self.mtp_idx_k_caches[s] {
                total = total.saturating_add(b.mapped_bytes());
            }
        }
        total
    }

    pub fn slot_needed_vmm_chunks(&self, slot: usize, needed_tokens: usize) -> usize {
        if !self.vmm_kv_enabled || slot >= self.max_slots || needed_tokens == 0 {
            return 0;
        }
        let mut need = 0usize;
        for b in &self.mqa_k_caches[slot] {
            need = need.saturating_add(b.needed_vmm_chunks(needed_tokens));
        }
        for b in &self.mqa_v_caches[slot] {
            need = need.saturating_add(b.needed_vmm_chunks(needed_tokens));
        }
        for b in &self.mqa_idx_k_caches[slot] {
            need = need.saturating_add(b.needed_vmm_chunks(needed_tokens));
        }
        if let Some(b) = &self.mtp_k_caches[slot] {
            need = need.saturating_add(b.needed_vmm_chunks(needed_tokens));
        }
        if let Some(b) = &self.mtp_v_caches[slot] {
            need = need.saturating_add(b.needed_vmm_chunks(needed_tokens));
        }
        if let Some(b) = &self.mtp_idx_k_caches[slot] {
            need = need.saturating_add(b.needed_vmm_chunks(needed_tokens));
        }
        need
    }

    pub fn grow_slot_vmm_to(
        &mut self,
        ctx: &CudaContext,
        slot: usize,
        needed_tokens: usize,
        donors: &mut Vec<CudaVmmChunk>,
    ) -> Result<usize, String> {
        if !self.vmm_kv_enabled || slot >= self.max_slots || needed_tokens == 0 {
            return Ok(0);
        }
        let mut added = 0usize;
        for b in &mut self.mqa_k_caches[slot] {
            added += b.grow_vmm_to(ctx, needed_tokens, donors)?;
        }
        for b in &mut self.mqa_v_caches[slot] {
            added += b.grow_vmm_to(ctx, needed_tokens, donors)?;
        }
        for b in &mut self.mqa_idx_k_caches[slot] {
            added += b.grow_vmm_to(ctx, needed_tokens, donors)?;
        }
        if let Some(b) = &mut self.mtp_k_caches[slot] {
            added += b.grow_vmm_to(ctx, needed_tokens, donors)?;
        }
        if let Some(b) = &mut self.mtp_v_caches[slot] {
            added += b.grow_vmm_to(ctx, needed_tokens, donors)?;
        }
        if let Some(b) = &mut self.mtp_idx_k_caches[slot] {
            added += b.grow_vmm_to(ctx, needed_tokens, donors)?;
        }
        Ok(added)
    }

    pub fn shrink_slot_vmm_to(
        &mut self,
        slot: usize,
        keep_tokens: usize,
    ) -> Result<Vec<CudaVmmChunk>, String> {
        if !self.vmm_kv_enabled || slot >= self.max_slots {
            return Ok(Vec::new());
        }
        let mut freed = Vec::new();
        for b in &mut self.mqa_k_caches[slot] {
            freed.extend(b.shrink_vmm_to(keep_tokens)?);
        }
        for b in &mut self.mqa_v_caches[slot] {
            freed.extend(b.shrink_vmm_to(keep_tokens)?);
        }
        for b in &mut self.mqa_idx_k_caches[slot] {
            freed.extend(b.shrink_vmm_to(keep_tokens)?);
        }
        if let Some(b) = &mut self.mtp_k_caches[slot] {
            freed.extend(b.shrink_vmm_to(keep_tokens)?);
        }
        if let Some(b) = &mut self.mtp_v_caches[slot] {
            freed.extend(b.shrink_vmm_to(keep_tokens)?);
        }
        if let Some(b) = &mut self.mtp_idx_k_caches[slot] {
            freed.extend(b.shrink_vmm_to(keep_tokens)?);
        }
        Ok(freed)
    }

    #[inline]
    pub fn gdp_conv_ptr(&self, gslot: usize, slot: usize) -> CUdeviceptr {
        self.gdp_conv_pools[gslot].as_device_ptr()
            + (slot.saturating_mul(self.gdp_conv_slot_bytes)) as u64
    }

    #[inline]
    pub fn gdp_s_ptr(&self, gslot: usize, slot: usize) -> CUdeviceptr {
        self.gdp_s_pools[gslot].as_device_ptr()
            + (slot.saturating_mul(self.gdp_s_slot_bytes)) as u64
    }

    pub fn reset_slot(&mut self, slot: usize, stream: &CudaStream) -> Result<(), String> {
        if slot >= self.max_slots {
            return Err(format!("reset_slot {slot} >= max_slots {}", self.max_slots));
        }
        let conv_off = slot.saturating_mul(self.gdp_conv_slot_bytes);
        let s_off = slot.saturating_mul(self.gdp_s_slot_bytes);
        for cb in &self.gdp_conv_pools {
            cb.memset_zero_async(conv_off, self.gdp_conv_slot_bytes, stream)?;
        }
        for sb in &self.gdp_s_pools {
            sb.memset_zero_async(s_off, self.gdp_s_slot_bytes, stream)?;
        }
        self.seq_len[slot] = 0;
        self.mtp_seq_len[slot] = 0;
        self.last_h_final[slot].fill(0.0);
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
    pub d_layer_snap_conv_ptrs: Vec<CudaBuffer>,
    pub d_layer_snap_s_ptrs: Vec<CudaBuffer>,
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
        let conv_ch = cfg.gdp_conv_channels();
        let conv_elems = (cfg.ssm_conv_kernel.saturating_sub(1)).saturating_mul(conv_ch);
        let s_elems = cfg
            .ssm_group_count
            .saturating_mul(cfg.gdp_v_head_dim())
            .saturating_mul(cfg.ssm_state_size);

        let mut sets = Vec::with_capacity(count);
        for _ in 0..count {
            let mut conv_bufs = Vec::with_capacity(n_gdp);
            let mut s_bufs = Vec::with_capacity(n_gdp);
            let mut conv_ptrs_h = Vec::with_capacity(n_gdp);
            let mut s_ptrs_h = Vec::with_capacity(n_gdp);
            for _ in 0..n_gdp {
                let cb = alloc_tracked(ctx, conv_elems.saturating_mul(4), vram_used, vram_cap)?;
                let sb = alloc_tracked(ctx, s_elems.saturating_mul(4), vram_used, vram_cap)?;
                conv_ptrs_h.push(cb.as_device_ptr());
                s_ptrs_h.push(sb.as_device_ptr());
                conv_bufs.push(cb);
                s_bufs.push(sb);
            }
            let d_conv_ptrs = alloc_tracked(ctx, n_gdp.max(1) * 8, vram_used, vram_cap)?;
            let d_s_ptrs = alloc_tracked(ctx, n_gdp.max(1) * 8, vram_used, vram_cap)?;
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

        let mut d_layer_snap_conv_ptrs = Vec::with_capacity(n_gdp);
        let mut d_layer_snap_s_ptrs = Vec::with_capacity(n_gdp);
        for g in 0..n_gdp {
            let mut c_ptrs = Vec::with_capacity(count);
            let mut s_ptrs = Vec::with_capacity(count);
            for set in &sets {
                c_ptrs.push(set.conv_bufs[g].as_device_ptr());
                s_ptrs.push(set.s_bufs[g].as_device_ptr());
            }
            let dc = alloc_tracked(ctx, count.max(1) * 8, vram_used, vram_cap)?;
            let ds = alloc_tracked(ctx, count.max(1) * 8, vram_used, vram_cap)?;
            if !c_ptrs.is_empty() {
                dc.upload_async(&c_ptrs, stream)?;
                ds.upload_async(&s_ptrs, stream)?;
            }
            d_layer_snap_conv_ptrs.push(dc);
            d_layer_snap_s_ptrs.push(ds);
        }

        Ok(Self {
            sets,
            d_layer_snap_conv_ptrs,
            d_layer_snap_s_ptrs,
            n_gdp_layers: n_gdp,
            conv_elems: conv_elems as u64,
            s_elems: s_elems as u64,
        })
    }

    pub fn capture_from_slot(
        &mut self,
        ptx: &NemoChonkPtx,
        pool: &GpuSlotPool,
        slot: usize,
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
                pool.d_slot_conv_ptrs[slot].as_device_ptr(),
                set.d_conv_ptrs.as_device_ptr(),
                self.n_gdp_layers,
                self.conv_elems,
                stream,
            )?;
            ptx.gdp_checkpoint_layers(
                pool.d_slot_s_ptrs[slot].as_device_ptr(),
                set.d_s_ptrs.as_device_ptr(),
                self.n_gdp_layers,
                self.s_elems,
                stream,
            )?;
        }
        set.h_final.copy_from_slice(&pool.last_h_final[slot]);
        set.seq_len = pool.seq_len[slot];
        set.mtp_seq_len = pool.mtp_seq_len[slot];
        Ok(())
    }

    pub fn restore_to_slot(
        &self,
        ptx: &NemoChonkPtx,
        pool: &mut GpuSlotPool,
        slot: usize,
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
                pool.d_slot_conv_ptrs[slot].as_device_ptr(),
                self.n_gdp_layers,
                self.conv_elems,
                stream,
            )?;
            ptx.gdp_checkpoint_layers(
                set.d_s_ptrs.as_device_ptr(),
                pool.d_slot_s_ptrs[slot].as_device_ptr(),
                self.n_gdp_layers,
                self.s_elems,
                stream,
            )?;
        }
        pool.last_h_final[slot].copy_from_slice(&set.h_final);
        pool.seq_len[slot] = set.seq_len;
        Ok(())
    }
}

pub struct GpuCpuMoeWork {
    pub h_z_lat: PinnedBuf<f32>,
    pub h_cpu_miss_lat: PinnedBuf<f32>,
    pub async_runner: Option<AsyncCpuMoeRunner>,
}

impl GpuCpuMoeWork {
    pub fn allocate(
        ctx: &CudaContext,
        cfg: &NemoChonkConfig,
        max_batch: usize,
    ) -> Result<Self, String> {
        let dl = cfg.moe_latent_size.max(32);
        let max_exp_ff = cfg
            .expert_feed_forward_length
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        let async_runner =
            if max_exp_ff > 0 && cfg.moe_latent_size > 0 && cfg.moe_latent_size % 32 == 0 {
                Some(AsyncCpuMoeRunner::new(
                    cfg.moe_latent_size,
                    max_exp_ff,
                    cfg.n_expert_used.max(1),
                    max_batch.max(1),
                )?)
            } else {
                None
            };
        Ok(Self {
            h_z_lat: PinnedBuf::alloc_zeroed(ctx, max_batch.saturating_mul(dl))?,
            h_cpu_miss_lat: PinnedBuf::alloc_zeroed(ctx, max_batch.saturating_mul(dl))?,
            async_runner,
        })
    }
}

struct GpuScratchLayout {
    max_batch: usize,
    span_cap: usize,
    mtp_max_batch: usize,
    max_logit_batch: usize,
    split_batch: usize,
    top_k_cap: usize,
    max_moe_slots: usize,
    w_f16_max_elems: usize,
    x_f16_max_elems: usize,
    d: usize,
    s_cnt: usize,
    dl: usize,
    max_ff: usize,
    moe_mid_bytes: usize,
    ffn_mid_mask_bytes: usize,
    ffn_union_mask_bytes: usize,
    ffn_sum_y_sub_bytes: usize,
    max_q8_cols: usize,
    max_q_dim: usize,
    max_k_dim: usize,
    max_v_dim: usize,
    qkv_mixed_bytes: usize,
    h_cnt: usize,
    r_cnt: usize,
    inner: usize,
    idx_h: usize,
    idx_d: usize,
    top_k: usize,
    n_gdp: usize,
    n_mqa: usize,
}

impl GpuScratchLayout {
    fn compute(cfg: &NemoChonkConfig, max_context: usize) -> Self {
        let d = cfg.n_embd;
        let s_cnt = cfg.wide_stream_count;
        let dl = cfg.moe_latent_size.max(32);
        let max_batch = max_context.min(PREFILL_CHUNK_MAX).max(DECODE_BATCH_MAX);
        let span_cap = max_context.min(MAX_SINGLE_PASS_SPAN_TOKENS).max(max_batch);
        let mtp_max_batch = max_batch.min(MTP_CATCHUP_CHUNK_MAX).max(1);
        let max_logit_batch = DECODE_BATCH_MAX;
        let split_batch = DECODE_BATCH_MAX.min(max_batch);
        let top_k_cap = cfg.n_expert_used.max(1).min(NC_MOE_TOPK_MAX);
        let max_moe_slots = max_batch.saturating_mul(top_k_cap);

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
        let qkv_mixed_bytes = if use_fused_gdp_conv(cfg) {
            4
        } else {
            max_batch.saturating_mul(conv_ch).saturating_mul(4)
        };
        let h_cnt = cfg.ssm_group_count.max(1);
        let r_cnt = cfg.ssm_num_householder.max(1);
        let inner = cfg.ssm_inner_size.max(1);
        let idx_h = cfg.indexer_n_head.max(1);
        let idx_d = cfg.indexer_head_dim.max(1);
        let top_k = cfg.indexer_top_k.max(1);
        let n_gdp = cfg.n_gdp_layers().max(1);
        let n_mqa = cfg.n_mqa_dsa_layers().max(1);
        let w_f16_max_elems = max_trunk_gemm_weight_elems(cfg).max(256);
        let x_f16_max_elems = max_batch.saturating_mul(max_q8_cols).max(256);
        let q8_mid_bytes = max_moe_slots
            .saturating_mul(max_exp_ff.max(32).div_ceil(32))
            .saturating_mul(NC_BLOCK_Q8_1_BYTES);
        let sparse_decode_slots = DECODE_BATCH_MAX.saturating_mul(top_k_cap);
        let sparse_f32_bytes = sparse_decode_slots
            .saturating_mul(max_exp_ff.max(32))
            .saturating_mul(4);
        let sparse_f32_aligned = sparse_f32_bytes
            .saturating_add(MOE_MID_SPARSE_MASK_ALIGN_BYTES - 1)
            & !(MOE_MID_SPARSE_MASK_ALIGN_BYTES - 1);
        let sparse_mask_bytes = sparse_decode_slots
            .saturating_mul(max_exp_ff.max(32).div_ceil(32))
            .saturating_mul(4);
        let moe_mid_bytes = q8_mid_bytes.max(sparse_f32_aligned.saturating_add(sparse_mask_bytes));
        let max_ff_nb32 = max_ff.max(32).div_ceil(32);
        let ffn_mid_mask_bytes = DECODE_BATCH_MAX.saturating_mul(max_ff_nb32).saturating_mul(4);
        let ffn_union_mask_bytes = max_ff_nb32.saturating_mul(4);
        let ffn_sum_y_sub_bytes = DECODE_BATCH_MAX.saturating_mul(max_ff_nb32).saturating_mul(4);

        Self {
            max_batch,
            span_cap,
            mtp_max_batch,
            max_logit_batch,
            split_batch,
            top_k_cap,
            max_moe_slots,
            w_f16_max_elems,
            x_f16_max_elems,
            d,
            s_cnt,
            dl,
            max_ff,
            moe_mid_bytes,
            ffn_mid_mask_bytes,
            ffn_union_mask_bytes,
            ffn_sum_y_sub_bytes,
            max_q8_cols,
            max_q_dim,
            max_k_dim,
            max_v_dim,
            qkv_mixed_bytes,
            h_cnt,
            r_cnt,
            inner,
            idx_h,
            idx_d,
            top_k,
            n_gdp,
            n_mqa,
        }
    }

    fn total_vram_bytes(&self, cfg: &NemoChonkConfig, max_context: usize) -> usize {
        let mut tot = 0usize;
        let mut add = |b: usize| {
            tot = tot.saturating_add(b.max(4));
        };
        add(self.w_f16_max_elems.saturating_mul(2));
        add(self.x_f16_max_elems.saturating_mul(2));
        add(self.max_batch * self.d * 4);
        add(self.max_batch * self.s_cnt * self.d * 4);
        add(self.max_batch * self.d * 4);
        add(self.max_batch * self.d * 4);
        add(self.max_batch * self.max_q_dim * 4);
        add(self.max_batch * self.max_k_dim * 4);
        add(self.max_batch * self.max_v_dim * 4);
        add(self.qkv_mixed_bytes);
        add(self.max_batch * self.h_cnt * 4);
        add(self.max_batch * self.h_cnt * self.r_cnt * 4);
        add(self.max_batch * self.inner * 4);
        add(self.max_batch * self.inner * 4);
        add(self.max_batch * self.d * 4);
        add(self.max_batch * self.d * 4);
        add(self.max_batch * self.idx_h * self.idx_d * 4);
        add(self.max_batch * self.idx_d * 4);
        add(self.max_batch * self.idx_d * 4);
        add(self.max_batch * self.idx_h * 4);
        add(dsa_scores_scratch_bytes(self.max_batch, max_context));
        add(self.max_batch * self.top_k * 4);
        add(self.max_batch * cfg.n_head.max(1) * cfg.value_head_dim.max(1) * 4);
        add(self.split_batch * cfg.n_head.max(1) * MAX_MQA_SPLITS * 4);
        add(self.split_batch * cfg.n_head.max(1) * MAX_MQA_SPLITS * 4);
        add(
            self.split_batch
                * cfg.n_head.max(1)
                * MAX_MQA_SPLITS
                * cfg.value_head_dim.max(1)
                * 4,
        );
        add(self.max_batch * self.max_ff * 4);
        add(self.ffn_mid_mask_bytes);
        add(self.ffn_union_mask_bytes);
        add(self.ffn_sum_y_sub_bytes);
        add(self.max_batch * self.d * 4);
        add(self.max_batch * self.d * 4);
        add(self.max_batch * cfg.n_expert.max(1) * 4);
        add(self.max_batch * self.dl * 4);
        add(self
            .max_batch
            .saturating_mul(self.dl.div_ceil(32))
            .saturating_mul(NC_BLOCK_Q8_1_BYTES));
        add(self
            .max_batch
            .saturating_mul(self.max_q8_cols.div_ceil(32))
            .saturating_mul(NC_BLOCK_Q8_1_BYTES));
        add(self.max_moe_slots * 4);
        add(self.max_moe_slots * 4);
        add(core::mem::size_of::<NcMoeTopKDesc>());
        add(self
            .max_moe_slots
            .saturating_mul(core::mem::size_of::<NcMoeGroup8Desc>()));
        add(self.max_batch * 4);
        add(self.moe_mid_bytes);
        add(self.max_moe_slots.saturating_mul(self.dl).saturating_mul(4));
        add(self.max_batch * self.dl * 4);
        add(self.max_batch * self.dl * 4);
        add(self.max_batch * self.d * 4);
        add(self.max_logit_batch * cfg.vocab_size * 4);
        add(self.max_batch * 4);
        add(DECODE_BATCH_MAX * 4);
        add(DECODE_BATCH_MAX * 4);
        add(self.n_gdp * DECODE_BATCH_MAX * 8);
        add(self.n_gdp * DECODE_BATCH_MAX * 8);
        add(self.n_mqa * DECODE_BATCH_MAX * 8);
        add(self.n_mqa * DECODE_BATCH_MAX * 8);
        add(self.n_mqa * DECODE_BATCH_MAX * 8);
        add(self.max_logit_batch * 4);
        add(self.mtp_max_batch * 2 * self.d * 4);
        add(self.mtp_max_batch * self.d * 4);
        add(self.d * 4);
        add(self.mtp_max_batch * self.d * 4);
        add(GPU_SAMPLE_BLOCKS_MAX * NC_LOGITS_TOPK_MAX * 4);
        add(GPU_SAMPLE_BLOCKS_MAX * NC_LOGITS_TOPK_MAX * 4);
        add(NC_LOGITS_TOPK_MAX * 4);
        add(NC_LOGITS_TOPK_MAX * 4);
        add(self.max_batch * 4);
        add(self.max_batch * 4);
        add(self.max_batch * 4);
        add(self.max_logit_batch * 4);
        add(self.max_logit_batch * NC_COMPACT_LOGITS_PARTS * 4);
        add(self.max_logit_batch * NC_COMPACT_LOGITS_PARTS * 4);
        add(self.max_logit_batch * NC_COMPACT_LOGITS_PARTS * NC_LOGITS_TOPK_MAX * 4);
        add(self.max_logit_batch * NC_COMPACT_LOGITS_PARTS * NC_LOGITS_TOPK_MAX * 4);
        add(self
            .max_logit_batch
            .saturating_mul(core::mem::size_of::<NcCompactLogitsWire>()));
        add(self.max_logit_batch * NC_HIST1024_PARTS * 8);
        add(self.max_logit_batch * NC_HIST1024_PARTS * 4);
        add(self.max_logit_batch * 4);
        add(self.max_logit_batch * 4);
        add(self
            .max_logit_batch
            .saturating_mul(core::mem::size_of::<NcHist1024Wire>()));
        tot
    }
}

pub struct GpuScratch {
    pub max_batch: usize,
    pub span_cap: usize,
    pub mtp_max_batch: usize,
    pub top_k_cap: usize,
    pub max_ff: usize,
    pub max_q8_cols: usize,
    pub d_w_f16: CudaBuffer,
    pub d_x_f16: CudaBuffer,
    pub w_f16_max_elems: usize,
    pub x_f16_max_elems: usize,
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
    pub d_ffn_mid_mask: CudaBuffer,
    pub d_ffn_union_mask: CudaBuffer,
    pub d_ffn_sum_y_sub: CudaBuffer,
    pub d_ffn_out: CudaBuffer,
    pub d_routed_out: CudaBuffer,
    pub d_router_logits: CudaBuffer,
    pub d_z_lat: CudaBuffer,
    pub d_z_q8_1: CudaBuffer,
    pub d_x_q8_1: CudaBuffer,
    pub d_moe_ids: CudaBuffer,
    pub d_moe_weights: CudaBuffer,
    pub d_moe_desc: CudaBuffer,
    pub d_moe_group8_descs: CudaBuffer,
    pub d_moe_hit_masks: CudaBuffer,
    pub d_moe_mid_q8_1: CudaBuffer,
    pub d_moe_tmp_down: CudaBuffer,
    pub d_cpu_miss_lat: CudaBuffer,
    pub d_y_lat: CudaBuffer,
    pub d_h_final: CudaBuffer,
    pub d_logits: CudaBuffer,
    pub d_pos: CudaBuffer,
    pub d_tok_offsets: CudaBuffer,
    pub d_tok_counts: CudaBuffer,
    pub d_batch_gdp_conv_ptrs: CudaBuffer,
    pub d_batch_gdp_s_ptrs: CudaBuffer,
    pub d_batch_mqa_k_ptrs: CudaBuffer,
    pub d_batch_mqa_v_ptrs: CudaBuffer,
    pub d_batch_mqa_idx_k_ptrs: CudaBuffer,
    pub d_logit_row_ids: CudaBuffer,
    pub d_mtp_eh: CudaBuffer,
    pub d_mtp_x: CudaBuffer,
    pub d_mtp_res: CudaBuffer,
    pub d_mtp_prev_h: CudaBuffer,
    pub d_sample_part_val: CudaBuffer,
    pub d_sample_part_idx: CudaBuffer,
    pub d_sample_out_val: CudaBuffer,
    pub d_sample_out_idx: CudaBuffer,
    pub d_lora_scales: CudaBuffer,
    pub d_proj_scales: CudaBuffer,
    pub d_steer_scales: CudaBuffer,
    pub d_compact_inv_temps: CudaBuffer,
    pub d_compact_part_max: CudaBuffer,
    pub d_compact_part_sum: CudaBuffer,
    pub d_compact_part_ids: CudaBuffer,
    pub d_compact_part_vals: CudaBuffer,
    pub d_compact_out: CudaBuffer,
    pub d_hist_part_sum: CudaBuffer,
    pub d_hist_part_best_id: CudaBuffer,
    pub d_hist_top_ps: CudaBuffer,
    pub d_hist_top_ks: CudaBuffer,
    pub d_hist_out: CudaBuffer,
    pub h_emb: PinnedBuf<f32>,
    pub h_moe_ids: PinnedBuf<i32>,
    pub h_moe_weights: PinnedBuf<f32>,
    pub h_moe_desc: PinnedBuf<NcMoeTopKDesc>,
    pub h_moe_hit_masks: PinnedBuf<u32>,
    pub h_group4_descs: PinnedBuf<NcMoeGroup4Desc>,
    pub h_group8_descs: PinnedBuf<NcMoeGroup8Desc>,
    pub h_h_final: PinnedBuf<f32>,
    pub h_logits: PinnedBuf<f32>,
    pub h_pos: PinnedBuf<i32>,
    pub h_tok_offsets: PinnedBuf<i32>,
    pub h_tok_counts: PinnedBuf<i32>,
    pub h_batch_gdp_conv_ptrs: PinnedBuf<u64>,
    pub h_batch_gdp_s_ptrs: PinnedBuf<u64>,
    pub h_batch_mqa_k_ptrs: PinnedBuf<u64>,
    pub h_batch_mqa_v_ptrs: PinnedBuf<u64>,
    pub h_batch_mqa_idx_k_ptrs: PinnedBuf<u64>,
    pub h_logit_row_ids: PinnedBuf<i32>,
    pub h_mtp_prev_h: PinnedBuf<f32>,
    pub h_sample_val: PinnedBuf<f32>,
    pub h_sample_idx: PinnedBuf<i32>,
    pub h_lora_scales: PinnedBuf<f32>,
    pub h_proj_scales: PinnedBuf<f32>,
    pub h_steer_scales: PinnedBuf<f32>,
    pub h_compact_inv_temps: PinnedBuf<f32>,
    pub h_compact_out: PinnedBuf<NcCompactLogitsWire>,
    pub h_hist_top_ps: PinnedBuf<f32>,
    pub h_hist_top_ks: PinnedBuf<u32>,
    pub h_hist_out: PinnedBuf<NcHist1024Wire>,
    pub h_cpu_miss_m1: Vec<(usize, f32)>,
    pub h_cpu_miss_routes: Vec<BatchExpertRoute>,
    pub h_all_eids: Vec<usize>,
    pub h_gpu_hits: Vec<(usize, i32, i32, f32, CUdeviceptr, CUdeviceptr)>,
    pub h_chunk_counts: Vec<u16>,
    pub h_prefill_policy_eids: Vec<usize>,
    pub h_promote_up: PinnedBuf<u8>,
    pub h_promote_dn: PinnedBuf<u8>,
    pub vcache_promote_cursor: usize,
    pub max_logit_batch: usize,
}

impl GpuScratch {
    pub fn estimate_vram_bytes(cfg: &NemoChonkConfig, max_context: usize) -> usize {
        GpuScratchLayout::compute(cfg, max_context).total_vram_bytes(cfg, max_context)
    }

    pub fn allocate(
        ctx: &CudaContext,
        cfg: &NemoChonkConfig,
        max_context: usize,
        max_exp_up_bytes: usize,
        max_exp_dn_bytes: usize,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let lay = GpuScratchLayout::compute(cfg, max_context);
        let d = lay.d;
        let s_cnt = lay.s_cnt;
        let dl = lay.dl;
        let max_batch = lay.max_batch;
        let mtp_max_batch = lay.mtp_max_batch;
        let max_logit_batch = lay.max_logit_batch;
        let split_batch = lay.split_batch;
        let top_k_cap = lay.top_k_cap;
        let max_moe_slots = lay.max_moe_slots;
        let w_f16_max_elems = lay.w_f16_max_elems;
        let x_f16_max_elems = lay.x_f16_max_elems;

        let d_w_f16 = alloc_tracked(ctx, w_f16_max_elems.saturating_mul(2), vram_used, vram_cap)?;
        let d_x_f16 = alloc_tracked(ctx, x_f16_max_elems.saturating_mul(2), vram_used, vram_cap)?;

        let d_emb = alloc_tracked(ctx, max_batch * d * 4, vram_used, vram_cap)?;
        let d_streams = alloc_tracked(ctx, max_batch * s_cnt * d * 4, vram_used, vram_cap)?;
        let d_cur = alloc_tracked(ctx, max_batch * d * 4, vram_used, vram_cap)?;
        let d_shortcut = alloc_tracked(ctx, max_batch * d * 4, vram_used, vram_cap)?;
        let d_q = alloc_tracked(ctx, max_batch * lay.max_q_dim * 4, vram_used, vram_cap)?;
        let d_k = alloc_tracked(ctx, max_batch * lay.max_k_dim * 4, vram_used, vram_cap)?;
        let d_v = alloc_tracked(ctx, max_batch * lay.max_v_dim * 4, vram_used, vram_cap)?;
        let d_qkv_mixed = alloc_tracked(ctx, lay.qkv_mixed_bytes, vram_used, vram_cap)?;
        let d_alpha = alloc_tracked(ctx, max_batch * lay.h_cnt * 4, vram_used, vram_cap)?;
        let d_beta = alloc_tracked(
            ctx,
            max_batch * lay.h_cnt * lay.r_cnt * 4,
            vram_used,
            vram_cap,
        )?;
        let d_gate = alloc_tracked(ctx, max_batch * lay.inner * 4, vram_used, vram_cap)?;
        let d_gdp_out = alloc_tracked(ctx, max_batch * lay.inner * 4, vram_used, vram_cap)?;
        let d_mixer_out = alloc_tracked(ctx, max_batch * d * 4, vram_used, vram_cap)?;
        let d_idx_q_ln = alloc_tracked(ctx, max_batch * d * 4, vram_used, vram_cap)?;
        let d_idx_q = alloc_tracked(
            ctx,
            max_batch * lay.idx_h * lay.idx_d * 4,
            vram_used,
            vram_cap,
        )?;
        let d_idx_k = alloc_tracked(ctx, max_batch * lay.idx_d * 4, vram_used, vram_cap)?;
        let d_idx_k_ln = alloc_tracked(ctx, max_batch * lay.idx_d * 4, vram_used, vram_cap)?;
        let d_idx_w = alloc_tracked(ctx, max_batch * lay.idx_h * 4, vram_used, vram_cap)?;
        let d_dsa_scores = alloc_tracked(
            ctx,
            dsa_scores_scratch_bytes(max_batch, max_context),
            vram_used,
            vram_cap,
        )?;
        let d_dsa_topk = alloc_tracked(ctx, max_batch * lay.top_k * 4, vram_used, vram_cap)?;
        let d_mqa_out = alloc_tracked(
            ctx,
            max_batch * cfg.n_head.max(1) * cfg.value_head_dim.max(1) * 4,
            vram_used,
            vram_cap,
        )?;
        let d_part_m = alloc_tracked(
            ctx,
            split_batch * cfg.n_head.max(1) * MAX_MQA_SPLITS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_part_l = alloc_tracked(
            ctx,
            split_batch * cfg.n_head.max(1) * MAX_MQA_SPLITS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_part_o = alloc_tracked(
            ctx,
            split_batch * cfg.n_head.max(1) * MAX_MQA_SPLITS * cfg.value_head_dim.max(1) * 4,
            vram_used,
            vram_cap,
        )?;
        let d_ffn_mid = alloc_tracked(ctx, max_batch * lay.max_ff * 4, vram_used, vram_cap)?;
        let d_ffn_mid_mask = alloc_tracked(ctx, lay.ffn_mid_mask_bytes, vram_used, vram_cap)?;
        let d_ffn_union_mask = alloc_tracked(ctx, lay.ffn_union_mask_bytes, vram_used, vram_cap)?;
        let d_ffn_sum_y_sub = alloc_tracked(ctx, lay.ffn_sum_y_sub_bytes, vram_used, vram_cap)?;
        let d_ffn_out = alloc_tracked(ctx, max_batch * d * 4, vram_used, vram_cap)?;
        let d_routed_out = alloc_tracked(ctx, max_batch * d * 4, vram_used, vram_cap)?;
        let d_router_logits =
            alloc_tracked(ctx, max_batch * cfg.n_expert.max(1) * 4, vram_used, vram_cap)?;
        let d_z_lat = alloc_tracked(ctx, max_batch * dl * 4, vram_used, vram_cap)?;
        let d_z_q8_1 = alloc_tracked(
            ctx,
            max_batch
                .saturating_mul(dl.div_ceil(32))
                .saturating_mul(NC_BLOCK_Q8_1_BYTES),
            vram_used,
            vram_cap,
        )?;
        let d_x_q8_1 = alloc_tracked(
            ctx,
            max_batch
                .saturating_mul(lay.max_q8_cols.div_ceil(32))
                .saturating_mul(NC_BLOCK_Q8_1_BYTES),
            vram_used,
            vram_cap,
        )?;
        let d_moe_ids = alloc_tracked(ctx, max_moe_slots * 4, vram_used, vram_cap)?;
        let d_moe_weights = alloc_tracked(ctx, max_moe_slots * 4, vram_used, vram_cap)?;
        let d_moe_desc =
            alloc_tracked(ctx, core::mem::size_of::<NcMoeTopKDesc>(), vram_used, vram_cap)?;
        let d_moe_group8_descs = alloc_tracked(
            ctx,
            max_moe_slots.saturating_mul(core::mem::size_of::<NcMoeGroup8Desc>()),
            vram_used,
            vram_cap,
        )?;
        let d_moe_hit_masks = alloc_tracked(ctx, max_batch * 4, vram_used, vram_cap)?;
        let d_moe_mid_q8_1 = alloc_tracked(ctx, lay.moe_mid_bytes, vram_used, vram_cap)?;
        let d_moe_tmp_down = alloc_tracked(
            ctx,
            max_moe_slots.saturating_mul(dl).saturating_mul(4),
            vram_used,
            vram_cap,
        )?;
        let d_cpu_miss_lat = alloc_tracked(ctx, max_batch * dl * 4, vram_used, vram_cap)?;
        let d_y_lat = alloc_tracked(ctx, max_batch * dl * 4, vram_used, vram_cap)?;
        let d_h_final = alloc_tracked(ctx, max_batch * d * 4, vram_used, vram_cap)?;
        let d_logits =
            alloc_tracked(ctx, max_logit_batch * cfg.vocab_size * 4, vram_used, vram_cap)?;
        let d_pos = alloc_tracked(ctx, max_batch * 4, vram_used, vram_cap)?;
        let d_tok_offsets = alloc_tracked(ctx, DECODE_BATCH_MAX * 4, vram_used, vram_cap)?;
        let d_tok_counts = alloc_tracked(ctx, DECODE_BATCH_MAX * 4, vram_used, vram_cap)?;
        let d_batch_gdp_conv_ptrs =
            alloc_tracked(ctx, lay.n_gdp * DECODE_BATCH_MAX * 8, vram_used, vram_cap)?;
        let d_batch_gdp_s_ptrs =
            alloc_tracked(ctx, lay.n_gdp * DECODE_BATCH_MAX * 8, vram_used, vram_cap)?;
        let d_batch_mqa_k_ptrs =
            alloc_tracked(ctx, lay.n_mqa * DECODE_BATCH_MAX * 8, vram_used, vram_cap)?;
        let d_batch_mqa_v_ptrs =
            alloc_tracked(ctx, lay.n_mqa * DECODE_BATCH_MAX * 8, vram_used, vram_cap)?;
        let d_batch_mqa_idx_k_ptrs =
            alloc_tracked(ctx, lay.n_mqa * DECODE_BATCH_MAX * 8, vram_used, vram_cap)?;
        let d_logit_row_ids = alloc_tracked(ctx, max_logit_batch * 4, vram_used, vram_cap)?;
        let d_mtp_eh = alloc_tracked(ctx, mtp_max_batch * 2 * d * 4, vram_used, vram_cap)?;
        let d_mtp_x = alloc_tracked(ctx, mtp_max_batch * d * 4, vram_used, vram_cap)?;
        let d_mtp_res = alloc_tracked(ctx, d * 4, vram_used, vram_cap)?;
        let d_mtp_prev_h = alloc_tracked(ctx, mtp_max_batch * d * 4, vram_used, vram_cap)?;
        let d_sample_part_val = alloc_tracked(
            ctx,
            GPU_SAMPLE_BLOCKS_MAX * NC_LOGITS_TOPK_MAX * 4,
            vram_used,
            vram_cap,
        )?;
        let d_sample_part_idx = alloc_tracked(
            ctx,
            GPU_SAMPLE_BLOCKS_MAX * NC_LOGITS_TOPK_MAX * 4,
            vram_used,
            vram_cap,
        )?;
        let d_sample_out_val = alloc_tracked(ctx, NC_LOGITS_TOPK_MAX * 4, vram_used, vram_cap)?;
        let d_sample_out_idx = alloc_tracked(ctx, NC_LOGITS_TOPK_MAX * 4, vram_used, vram_cap)?;
        let d_lora_scales = alloc_tracked(ctx, max_batch * 4, vram_used, vram_cap)?;
        let d_proj_scales = alloc_tracked(ctx, max_batch * 4, vram_used, vram_cap)?;
        let d_steer_scales = alloc_tracked(ctx, max_batch * 4, vram_used, vram_cap)?;
        let d_compact_inv_temps = alloc_tracked(ctx, max_logit_batch * 4, vram_used, vram_cap)?;
        let d_compact_part_max = alloc_tracked(
            ctx,
            max_logit_batch * NC_COMPACT_LOGITS_PARTS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_compact_part_sum = alloc_tracked(
            ctx,
            max_logit_batch * NC_COMPACT_LOGITS_PARTS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_compact_part_ids = alloc_tracked(
            ctx,
            max_logit_batch * NC_COMPACT_LOGITS_PARTS * NC_LOGITS_TOPK_MAX * 4,
            vram_used,
            vram_cap,
        )?;
        let d_compact_part_vals = alloc_tracked(
            ctx,
            max_logit_batch * NC_COMPACT_LOGITS_PARTS * NC_LOGITS_TOPK_MAX * 4,
            vram_used,
            vram_cap,
        )?;
        let d_compact_out = alloc_tracked(
            ctx,
            max_logit_batch.saturating_mul(core::mem::size_of::<NcCompactLogitsWire>()),
            vram_used,
            vram_cap,
        )?;
        let d_hist_part_sum = alloc_tracked(
            ctx,
            max_logit_batch * NC_HIST1024_PARTS * 8,
            vram_used,
            vram_cap,
        )?;
        let d_hist_part_best_id = alloc_tracked(
            ctx,
            max_logit_batch * NC_HIST1024_PARTS * 4,
            vram_used,
            vram_cap,
        )?;
        let d_hist_top_ps = alloc_tracked(ctx, max_logit_batch * 4, vram_used, vram_cap)?;
        let d_hist_top_ks = alloc_tracked(ctx, max_logit_batch * 4, vram_used, vram_cap)?;
        let d_hist_out = alloc_tracked(
            ctx,
            max_logit_batch.saturating_mul(core::mem::size_of::<NcHist1024Wire>()),
            vram_used,
            vram_cap,
        )?;
        let span_cap = lay.span_cap;

        Ok(Self {
            max_batch,
            span_cap,
            mtp_max_batch,
            top_k_cap,
            max_ff: lay.max_ff,
            max_q8_cols: lay.max_q8_cols,
            d_w_f16,
            d_x_f16,
            w_f16_max_elems,
            x_f16_max_elems,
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
            d_ffn_mid_mask,
            d_ffn_union_mask,
            d_ffn_sum_y_sub,
            d_ffn_out,
            d_routed_out,
            d_router_logits,
            d_z_lat,
            d_z_q8_1,
            d_x_q8_1,
            d_moe_ids,
            d_moe_weights,
            d_moe_desc,
            d_moe_group8_descs,
            d_moe_hit_masks,
            d_moe_mid_q8_1,
            d_moe_tmp_down,
            d_cpu_miss_lat,
            d_y_lat,
            d_h_final,
            d_logits,
            d_pos,
            d_tok_offsets,
            d_tok_counts,
            d_batch_gdp_conv_ptrs,
            d_batch_gdp_s_ptrs,
            d_batch_mqa_k_ptrs,
            d_batch_mqa_v_ptrs,
            d_batch_mqa_idx_k_ptrs,
            d_logit_row_ids,
            d_mtp_eh,
            d_mtp_x,
            d_mtp_res,
            d_mtp_prev_h,
            d_sample_part_val,
            d_sample_part_idx,
            d_sample_out_val,
            d_sample_out_idx,
            d_lora_scales,
            d_proj_scales,
            d_steer_scales,
            d_compact_inv_temps,
            d_compact_part_max,
            d_compact_part_sum,
            d_compact_part_ids,
            d_compact_part_vals,
            d_compact_out,
            d_hist_part_sum,
            d_hist_part_best_id,
            d_hist_top_ps,
            d_hist_top_ks,
            d_hist_out,
            h_emb: PinnedBuf::alloc_zeroed(ctx, max_batch * d)?,
            h_moe_ids: PinnedBuf::alloc_zeroed(ctx, max_moe_slots)?,
            h_moe_weights: PinnedBuf::alloc_zeroed(ctx, max_moe_slots)?,
            h_moe_desc: PinnedBuf::alloc_zeroed(ctx, 1)?,
            h_moe_hit_masks: PinnedBuf::alloc_zeroed(ctx, max_batch)?,
            h_group4_descs: PinnedBuf::alloc_zeroed(ctx, max_moe_slots)?,
            h_group8_descs: PinnedBuf::alloc_zeroed(ctx, max_moe_slots)?,
            h_h_final: PinnedBuf::alloc_zeroed(ctx, max_batch * d)?,
            h_logits: PinnedBuf::alloc_zeroed(ctx, max_logit_batch * cfg.vocab_size)?,
            h_pos: PinnedBuf::alloc_zeroed(ctx, max_batch)?,
            h_tok_offsets: PinnedBuf::alloc_zeroed(ctx, DECODE_BATCH_MAX)?,
            h_tok_counts: PinnedBuf::alloc_zeroed(ctx, DECODE_BATCH_MAX)?,
            h_batch_gdp_conv_ptrs: PinnedBuf::alloc_zeroed(ctx, lay.n_gdp * DECODE_BATCH_MAX)?,
            h_batch_gdp_s_ptrs: PinnedBuf::alloc_zeroed(ctx, lay.n_gdp * DECODE_BATCH_MAX)?,
            h_batch_mqa_k_ptrs: PinnedBuf::alloc_zeroed(ctx, lay.n_mqa * DECODE_BATCH_MAX)?,
            h_batch_mqa_v_ptrs: PinnedBuf::alloc_zeroed(ctx, lay.n_mqa * DECODE_BATCH_MAX)?,
            h_batch_mqa_idx_k_ptrs: PinnedBuf::alloc_zeroed(ctx, lay.n_mqa * DECODE_BATCH_MAX)?,
            h_logit_row_ids: PinnedBuf::alloc_zeroed(ctx, max_logit_batch)?,
            h_mtp_prev_h: PinnedBuf::alloc_zeroed(ctx, mtp_max_batch * d)?,
            h_sample_val: PinnedBuf::alloc_zeroed(ctx, NC_LOGITS_TOPK_MAX)?,
            h_sample_idx: PinnedBuf::alloc_zeroed(ctx, NC_LOGITS_TOPK_MAX)?,
            h_lora_scales: PinnedBuf::alloc_zeroed(ctx, max_batch)?,
            h_proj_scales: PinnedBuf::alloc_zeroed(ctx, max_batch)?,
            h_steer_scales: PinnedBuf::alloc_zeroed(ctx, max_batch)?,
            h_compact_inv_temps: PinnedBuf::alloc_zeroed(ctx, max_logit_batch)?,
            h_compact_out: PinnedBuf::alloc_zeroed(ctx, max_logit_batch)?,
            h_hist_top_ps: PinnedBuf::alloc_zeroed(ctx, max_logit_batch)?,
            h_hist_top_ks: PinnedBuf::alloc_zeroed(ctx, max_logit_batch)?,
            h_hist_out: PinnedBuf::alloc_zeroed(ctx, max_logit_batch)?,
            h_cpu_miss_m1: Vec::with_capacity(top_k_cap),
            h_cpu_miss_routes: Vec::with_capacity(max_moe_slots),
            h_all_eids: Vec::with_capacity(max_moe_slots),
            h_gpu_hits: Vec::with_capacity(max_moe_slots),
            h_chunk_counts: vec![0u16; cfg.n_expert.max(1)],
            h_prefill_policy_eids: Vec::with_capacity(max_moe_slots),
            h_promote_up: PinnedBuf::alloc_zeroed(ctx, max_exp_up_bytes)?,
            h_promote_dn: PinnedBuf::alloc_zeroed(ctx, max_exp_dn_bytes)?,
            vcache_promote_cursor: 0,
            max_logit_batch,
        })
    }

    #[inline]
    pub fn gemm_ctx<'a>(&self, cublas: Option<&'a CublasHandle>) -> GpuGemmCtx<'a> {
        GpuGemmCtx {
            cublas,
            d_w_f16: self.d_w_f16.as_device_ptr(),
            d_x_f16: self.d_x_f16.as_device_ptr(),
            w_f16_max_elems: self.w_f16_max_elems,
            x_f16_max_elems: self.x_f16_max_elems,
        }
    }

    pub fn prepare_lora_scales(
        &mut self,
        row_scales: &[f32],
        weights_has_lora: bool,
        stream: &CudaStream,
    ) -> Result<bool, String> {
        if !weights_has_lora || row_scales.is_empty() {
            return Ok(false);
        }
        let mut any_active = false;
        for &s in row_scales {
            if !s.is_finite() {
                return Err(format!("non-finite row lora_scale {s}"));
            }
            if s != 0.0 {
                any_active = true;
            }
        }
        if !any_active {
            return Ok(false);
        }
        let m = row_scales.len();
        if m > self.max_batch {
            return Err(format!(
                "prepare_lora_scales m={m} exceeds max_batch={}",
                self.max_batch
            ));
        }
        self.h_lora_scales[..m].copy_from_slice(row_scales);
        self.d_lora_scales
            .upload_at_async(0, &self.h_lora_scales[..m], stream)?;
        Ok(true)
    }

    pub fn prepare_proj_scales(
        &mut self,
        row_scales: &[f32],
        m: usize,
        weights_has_proj: bool,
        stream: &CudaStream,
    ) -> Result<bool, String> {
        if !weights_has_proj || m == 0 {
            return Ok(false);
        }
        if m > self.max_batch {
            return Err(format!(
                "prepare_proj_scales m={m} exceeds max_batch={}",
                self.max_batch
            ));
        }
        let mut any_active = false;
        if row_scales.is_empty() {
            self.h_proj_scales[..m].fill(0.0);
        } else if row_scales.len() == 1 {
            let s = row_scales[0];
            if !s.is_finite() {
                return Err(format!("non-finite row proj_scale {s}"));
            }
            if s != 0.0 {
                any_active = true;
            }
            self.h_proj_scales[..m].fill(s);
        } else if row_scales.len() == m {
            for &s in row_scales {
                if !s.is_finite() {
                    return Err(format!("non-finite row proj_scale {s}"));
                }
                if s != 0.0 {
                    any_active = true;
                }
            }
            self.h_proj_scales[..m].copy_from_slice(row_scales);
        } else {
            return Err(format!(
                "prepare_proj_scales row_scales len {} != m {m}",
                row_scales.len()
            ));
        }
        self.d_proj_scales
            .upload_at_async(0, &self.h_proj_scales[..m], stream)?;
        Ok(any_active)
    }

    pub fn prepare_steer_scales(
        &mut self,
        row_scales: &[f32],
        m: usize,
        weights_has_steer: bool,
        stream: &CudaStream,
    ) -> Result<bool, String> {
        if !weights_has_steer || m == 0 {
            return Ok(false);
        }
        if m > self.max_batch {
            return Err(format!(
                "prepare_steer_scales m={m} exceeds max_batch={}",
                self.max_batch
            ));
        }
        let mut any_active = false;
        if row_scales.is_empty() {
            self.h_steer_scales[..m].fill(0.0);
        } else if row_scales.len() == 1 {
            let s = row_scales[0];
            if !s.is_finite() {
                return Err(format!("non-finite row steer_scale {s}"));
            }
            if s != 0.0 {
                any_active = true;
            }
            self.h_steer_scales[..m].fill(s);
        } else if row_scales.len() == m {
            for &s in row_scales {
                if !s.is_finite() {
                    return Err(format!("non-finite row steer_scale {s}"));
                }
                if s != 0.0 {
                    any_active = true;
                }
            }
            self.h_steer_scales[..m].copy_from_slice(row_scales);
        } else {
            return Err(format!(
                "prepare_steer_scales row_scales len {} != m {m}",
                row_scales.len()
            ));
        }
        self.d_steer_scales
            .upload_at_async(0, &self.h_steer_scales[..m], stream)?;
        Ok(any_active)
    }

    pub fn run_compact_logits_z(
        &mut self,
        ptx: &NemoChonkPtx,
        n_rows: usize,
        vocab: usize,
        inv_temps: &[f32],
        top_k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_rows == 0 {
            return Ok(());
        }
        if n_rows > self.max_logit_batch {
            return Err(format!(
                "run_compact_logits_z n_rows={n_rows} exceeds max_logit_batch={}",
                self.max_logit_batch
            ));
        }
        if inv_temps.len() != n_rows {
            return Err(format!(
                "run_compact_logits_z inv_temps len {} != n_rows {n_rows}",
                inv_temps.len()
            ));
        }
        self.h_compact_inv_temps[..n_rows].copy_from_slice(inv_temps);
        self.d_compact_inv_temps
            .upload_at_async(0, &self.h_compact_inv_temps[..n_rows], stream)?;
        ptx.logits_topk64_z(
            self.d_logits.as_device_ptr(),
            self.d_compact_inv_temps.as_device_ptr(),
            0.0,
            top_k,
            self.d_compact_part_max.as_device_ptr(),
            self.d_compact_part_sum.as_device_ptr(),
            self.d_compact_part_ids.as_device_ptr(),
            self.d_compact_part_vals.as_device_ptr(),
            self.d_compact_out.as_device_ptr(),
            n_rows,
            vocab,
            NC_COMPACT_LOGITS_PARTS,
            stream,
        )?;
        self.d_compact_out
            .download_at_async(0, &mut self.h_compact_out[..n_rows], stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_hist1024_logits(
        &mut self,
        ptx: &NemoChonkPtx,
        n_rows: usize,
        vocab: usize,
        inv_temps: &[f32],
        top_ps: &[f32],
        top_ks: &[u32],
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_rows == 0 {
            return Ok(());
        }
        if n_rows > self.max_logit_batch {
            return Err(format!(
                "run_hist1024_logits n_rows={n_rows} exceeds max_logit_batch={}",
                self.max_logit_batch
            ));
        }
        if inv_temps.len() != n_rows || top_ps.len() != n_rows || top_ks.len() != n_rows {
            return Err(format!(
                "run_hist1024_logits slice len mismatch (inv={}, tp={}, tk={}, n_rows={n_rows})",
                inv_temps.len(),
                top_ps.len(),
                top_ks.len(),
            ));
        }
        self.h_compact_inv_temps[..n_rows].copy_from_slice(inv_temps);
        self.h_hist_top_ps[..n_rows].copy_from_slice(top_ps);
        self.h_hist_top_ks[..n_rows].copy_from_slice(top_ks);
        self.d_compact_inv_temps
            .upload_at_async(0, &self.h_compact_inv_temps[..n_rows], stream)?;
        self.d_hist_top_ps
            .upload_at_async(0, &self.h_hist_top_ps[..n_rows], stream)?;
        self.d_hist_top_ks
            .upload_at_async(0, &self.h_hist_top_ks[..n_rows], stream)?;
        ptx.logits_hist1024(
            self.d_logits.as_device_ptr(),
            self.d_compact_inv_temps.as_device_ptr(),
            self.d_hist_top_ps.as_device_ptr(),
            self.d_hist_top_ks.as_device_ptr(),
            0.0,
            1.0,
            0,
            self.d_compact_part_max.as_device_ptr(),
            self.d_hist_part_sum.as_device_ptr(),
            self.d_hist_part_best_id.as_device_ptr(),
            self.d_hist_out.as_device_ptr(),
            n_rows,
            vocab,
            NC_HIST1024_PARTS,
            stream,
        )?;
        self.d_hist_out
            .download_at_async(0, &mut self.h_hist_out[..n_rows], stream)
    }

    pub fn run_greedy_argmax(
        &mut self,
        ptx: &NemoChonkPtx,
        n_rows: usize,
        vocab: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_rows == 0 {
            return Ok(());
        }
        if n_rows > self.max_logit_batch || n_rows > self.h_sample_idx.len() {
            return Err(format!(
                "run_greedy_argmax n_rows={n_rows} exceeds cap (max_logit_batch={}, h_sample_idx={})",
                self.max_logit_batch,
                self.h_sample_idx.len(),
            ));
        }
        if vocab == 0 {
            return Err("run_greedy_argmax vocab must be > 0".to_string());
        }
        let n_blocks = vocab.div_ceil(2048).clamp(1, GPU_SAMPLE_BLOCKS_MAX);
        ptx.argmax_logits(
            self.d_logits.as_device_ptr(),
            self.d_sample_part_val.as_device_ptr(),
            self.d_sample_part_idx.as_device_ptr(),
            self.d_sample_out_idx.as_device_ptr(),
            0,
            n_rows,
            vocab,
            n_blocks,
            stream,
        )?;
        self.d_sample_out_idx
            .download_at_async(0, &mut self.h_sample_idx[..n_rows], stream)
    }

    pub fn download_single_logit_row(
        &mut self,
        row_idx: usize,
        vocab: usize,
        stream: &CudaStream,
    ) -> Result<Vec<f32>, String> {
        if row_idx >= self.max_logit_batch {
            return Err(format!(
                "download_single_logit_row row_idx={row_idx} >= max_logit_batch={}",
                self.max_logit_batch
            ));
        }
        let byte_off = row_idx.saturating_mul(vocab).saturating_mul(4);
        self.d_logits
            .download_at_async(byte_off, &mut self.h_logits[..vocab], stream)?;
        stream.synchronize()?;
        Ok(self.h_logits[..vocab].to_vec())
    }
}

pub(super) fn launch_layer1_engram_graft_gpu(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    graft: &GpuEngramGraft,
    m: usize,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 {
        return Ok(());
    }
    if m > graft.max_batch {
        return Err(format!(
            "launch_layer1_engram_graft_gpu m={m} > graft.max_batch={}",
            graft.max_batch
        ));
    }
    let kv_out_dptr = if graft.kv_rows <= sc.max_ff {
        sc.d_ffn_mid.as_device_ptr()
    } else if let Some(ref fb) = graft.d_kv_fallback {
        fb.as_device_ptr()
    } else {
        return Err(format!(
            "launch_layer1_engram_graft_gpu kv_rows={} exceeds sc.max_ff={} with no fallback",
            graft.kv_rows, sc.max_ff
        ));
    };
    let x_q8_dptr = if graft.row_dim <= sc.max_q8_cols {
        sc.d_x_q8_1.as_device_ptr()
    } else if let Some(ref fb) = graft.d_x_q8_fallback {
        fb.as_device_ptr()
    } else {
        return Err(format!(
            "launch_layer1_engram_graft_gpu row_dim={} exceeds sc.max_q8_cols={} with no fallback",
            graft.row_dim, sc.max_q8_cols
        ));
    };
    graft.w_kv.gemm_or_gemv(
        ptx,
        gemm,
        graft.d_rows.as_device_ptr(),
        x_q8_dptr,
        kv_out_dptr,
        m,
        stream,
    )?;
    ptx.engram_gate_inject_f32(
        sc.d_streams.as_device_ptr(),
        kv_out_dptr,
        graft.w_gate.as_device_ptr(),
        graft.d_smask.as_device_ptr(),
        graft.d_keep.as_device_ptr(),
        graft.d_alphas.as_device_ptr(),
        m,
        graft.hidden_dim,
        graft.n_streams,
        graft.shared_key,
        cfg.rms_eps,
        graft.tau,
        graft.smooth_temp,
        stream,
    )
}

#[inline]
fn launch_layer_ortho_proj_gpu(
    weights: &GpuModelWeights,
    il: usize,
    m: usize,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    if let (Some(op), Some(Some(proj))) = (
        weights.ortho_ptx.as_ref(),
        weights.ortho_proj_layers.get(il),
    ) {
        op.apply_layer_f32(
            sc.d_streams.as_device_ptr(),
            proj,
            sc.d_proj_scales.as_device_ptr(),
            m,
            weights.cfg.wide_stream_count,
            weights.ortho_proj_mode.is_half_space(),
            stream,
        )?;
    }
    Ok(())
}

struct InFlightCpuMoe<'a> {
    guard: Option<AsyncCpuMoeGuard<'a>>,
    has_work: bool,
    spawn_at: Instant,
    dispatched_bg: bool,
}

impl<'a> InFlightCpuMoe<'a> {
    fn none() -> Self {
        Self {
            guard: None,
            has_work: false,
            spawn_at: Instant::now(),
            dispatched_bg: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        runner: Option<&'a mut AsyncCpuMoeRunner>,
        arena: Option<&'a NemochonkCpuArena>,
        dax: Option<&'a OptaneDaxDirectStore>,
        pool: Option<&'a PinnedWorkerPool>,
        layer_idx: usize,
        m: usize,
        dl: usize,
        z_lat: &[f32],
        miss_m1: &[(usize, f32)],
        miss_routes: &[BatchExpertRoute],
        precision: CpuMoePrecision,
        relu2_clamp: f32,
    ) -> Result<Self, String> {
        let has_work = if m == 1 {
            !miss_m1.is_empty()
        } else {
            !miss_routes.is_empty()
        };
        if !has_work {
            return Ok(Self::none());
        }
        if arena.is_none() && dax.is_none() {
            return Err(format!(
                "CPU MoE miss on blk.{layer_idx} but both NemochonkCpuArena and OptaneDaxDirectStore are missing"
            ));
        }
        let r = runner.ok_or_else(|| {
            format!("CPU MoE miss on blk.{layer_idx} but AsyncCpuMoeRunner is missing")
        })?;
        let dispatched_bg = pool.is_some_and(|p| p.n_threads() > 1);
        let spawn_at = Instant::now();
        let guard = match (arena, dax) {
            (Some(ar), None) => {
                if m == 1 {
                    r.spawn_async_m1(ar, pool, layer_idx, &z_lat[..dl], miss_m1, precision, relu2_clamp)?
                } else {
                    r.spawn_async_batch_grouped(
                        ar,
                        pool,
                        layer_idx,
                        &z_lat[..m * dl],
                        m,
                        miss_routes,
                        precision,
                        relu2_clamp,
                    )?
                }
            }
            (ar_opt, dax_opt) => {
                if m == 1 {
                    r.spawn_async_m1_tiered(
                        ar_opt,
                        dax_opt,
                        pool,
                        layer_idx,
                        &z_lat[..dl],
                        miss_m1,
                        precision,
                        relu2_clamp,
                    )?
                } else {
                    r.spawn_async_batch_grouped_tiered(
                        ar_opt,
                        dax_opt,
                        pool,
                        layer_idx,
                        &z_lat[..m * dl],
                        m,
                        miss_routes,
                        precision,
                        relu2_clamp,
                    )?
                }
            }
        };
        Ok(Self {
            guard: Some(guard),
            has_work: true,
            spawn_at,
            dispatched_bg,
        })
    }

    fn join(
        self,
        h_cpu_miss_dst: &mut [f32],
        timings: &mut GpuStepTimings,
    ) -> Result<bool, String> {
        let Some(guard) = self.guard else {
            return Ok(false);
        };
        let t_wait = Instant::now();
        let overlapped_us = if self.dispatched_bg {
            t_wait.saturating_duration_since(self.spawn_at).as_micros() as u64
        } else {
            0
        };
        let stats = guard.join_into(h_cpu_miss_dst, false)?;
        let wait_us = t_wait.elapsed().as_micros() as u64;
        if self.dispatched_bg {
            timings.cpu_moe_us = timings.cpu_moe_us.saturating_add(wait_us);
            timings.overlap_saved_us = timings.overlap_saved_us.saturating_add(overlapped_us);
        } else {
            let total_us = self.spawn_at.elapsed().as_micros() as u64;
            timings.cpu_moe_us = timings.cpu_moe_us.saturating_add(total_us);
        }
        timings.zone_a_hits = timings
            .zone_a_hits
            .saturating_add(stats.zone_a_experts as u64);
        timings.zone_a_bytes_read = timings
            .zone_a_bytes_read
            .saturating_add(stats.zone_a_bytes_read as u64);
        timings.optane_hits = timings
            .optane_hits
            .saturating_add(stats.optane_hits as u64);
        timings.optane_bytes_read = timings
            .optane_bytes_read
            .saturating_add(stats.optane_bytes_read as u64);
        timings.wdown_skipped_cols = timings
            .wdown_skipped_cols
            .saturating_add(stats.wdown_stats.skipped_cols as u64);
        timings.wdown_total_cols = timings
            .wdown_total_cols
            .saturating_add(stats.wdown_stats.total_cols as u64);
        Ok(self.has_work)
    }
}

#[inline]
fn run_maybe_graphed<F>(
    graphs: &mut NemoChonkDecodeGraphs,
    can_graph: bool,
    key: GraphSegmentKey,
    stream: &CudaStream,
    mut record_fn: F,
) -> Result<(), String>
where
    F: FnMut(&CudaStream) -> Result<(), String>,
{
    if can_graph {
        graphs.run_or_capture(key, stream, record_fn)
    } else {
        record_fn(stream)
    }
}

#[inline]
fn prepare_shared_f16(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    x_in: CUdeviceptr,
    m: usize,
    k: usize,
    need_split2: bool,
    stream: &CudaStream,
) -> Result<SharedF16X, String> {
    if m < 16 || gemm.cublas.is_none() || gemm.d_x_f16 == 0 {
        return Ok(SharedF16X::None);
    }
    let x_elems = m.saturating_mul(k);
    if need_split2 {
        let x_lo_off = x_elems.saturating_add(7) & !7usize;
        if x_lo_off.saturating_add(x_elems) <= gemm.x_f16_max_elems {
            let x_hi = gemm.d_x_f16;
            let x_lo = gemm.d_x_f16 + (x_lo_off.saturating_mul(2)) as u64;
            ptx.f32_to_f16_split2(x_in, x_hi, x_lo, x_elems as u64, stream)?;
            return Ok(SharedF16X::Split2 { hi: x_hi, lo: x_lo });
        }
        return Ok(SharedF16X::None);
    }
    if x_elems <= gemm.x_f16_max_elems {
        ptx.f32_to_f16(x_in, gemm.d_x_f16, x_elems as u64, stream)?;
        Ok(SharedF16X::OnePass(gemm.d_x_f16))
    } else {
        Ok(SharedF16X::None)
    }
}

#[inline]
pub(super) fn gdp_has_q8_proj(w: &GpuGdpWeights) -> bool {
    w.attn_q.uses_q8_1_act()
        || w.attn_k.uses_q8_1_act()
        || w.attn_v.uses_q8_1_act()
        || w.attn_gate.uses_q8_1_act()
}

#[inline]
fn gdp_needs_split2(w: &GpuGdpWeights) -> bool {
    w.attn_q.ty == GgmlType::BF16
        || w.attn_k.ty == GgmlType::BF16
        || w.attn_v.ty == GgmlType::BF16
        || w.attn_gate.ty == GgmlType::BF16
}

#[inline]
pub(super) fn mqa_has_q8_proj(w: &GpuMqaDsaWeights) -> bool {
    w.attn_q.uses_q8_1_act()
        || w.attn_k.uses_q8_1_act()
        || w.attn_v.uses_q8_1_act()
        || w.idx_attn_k.uses_q8_1_act()
}

#[inline]
fn mqa_needs_split2(w: &GpuMqaDsaWeights) -> bool {
    w.attn_q.ty == GgmlType::BF16
        || w.attn_k.ty == GgmlType::BF16
        || w.attn_v.ty == GgmlType::BF16
        || w.idx_attn_k.ty == GgmlType::BF16
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gdp_mixer_batch_gpu(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    w: &GpuGdpWeights,
    slot_pool: &GpuSlotPool,
    gslot: usize,
    mode: GpuBatchMode<'_>,
    m: usize,
    spec_snapshots: Option<&GpuSpecSnapshots>,
    x_in: CUdeviceptr,
    x_q8_prequant: bool,
    out_dptr: CUdeviceptr,
    lora_active: bool,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let shared_f16 = prepare_shared_f16(
        ptx,
        gemm,
        x_in,
        m,
        cfg.n_embd,
        gdp_needs_split2(w),
        stream,
    )?;

    w.attn_q.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_q.as_device_ptr(),
        m,
        stream,
    )?;
    w.attn_k.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_k.as_device_ptr(),
        m,
        stream,
    )?;
    w.attn_v.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_v.as_device_ptr(),
        m,
        stream,
    )?;
    w.attn_gate.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_gate.as_device_ptr(),
        m,
        stream,
    )?;
    w.ssm_alpha.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_alpha.as_device_ptr(),
        m,
        stream,
    )?;
    w.ssm_beta.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_beta.as_device_ptr(),
        m,
        stream,
    )?;

    let (conv_ptrs_d, s_ptrs_d, n_seqs, snap_conv_d, snap_s_d, n_snaps) = match mode {
        GpuBatchMode::SingleSeqPrefill { slot, .. } => (
            slot_pool.d_slot_conv_ptrs[slot].as_device_ptr() + (gslot * 8) as u64,
            slot_pool.d_slot_s_ptrs[slot].as_device_ptr() + (gslot * 8) as u64,
            1usize,
            0u64,
            0u64,
            0usize,
        ),
        GpuBatchMode::MultiSlotDecode { .. } => {
            let off = (gslot * DECODE_BATCH_MAX * 8) as u64;
            (
                sc.d_batch_gdp_conv_ptrs.as_device_ptr() + off,
                sc.d_batch_gdp_s_ptrs.as_device_ptr() + off,
                m,
                0u64,
                0u64,
                0usize,
            )
        }
        GpuBatchMode::SpecVerify { slot, .. } => {
            let (sc_p, ss_p, ns) = if let Some(snap) = spec_snapshots {
                let ns = m.min(snap.sets.len());
                (
                    snap.d_layer_snap_conv_ptrs[gslot].as_device_ptr(),
                    snap.d_layer_snap_s_ptrs[gslot].as_device_ptr(),
                    ns,
                )
            } else {
                (0, 0, 0)
            };
            (
                slot_pool.d_slot_conv_ptrs[slot].as_device_ptr() + (gslot * 8) as u64,
                slot_pool.d_slot_s_ptrs[slot].as_device_ptr() + (gslot * 8) as u64,
                1usize,
                sc_p,
                ss_p,
                ns,
            )
        }
    };

    if use_fused_gdp_conv(cfg) {
        if m >= 8 && n_seqs == 1 {
            ptx.gdp_conv_step_fused_split2_ragged(
                sc.d_q.as_device_ptr(),
                sc.d_k.as_device_ptr(),
                sc.d_v.as_device_ptr(),
                w.ssm_conv1d.as_device_ptr(),
                sc.d_alpha.as_device_ptr(),
                sc.d_beta.as_device_ptr(),
                w.ssm_dt_bias.as_device_ptr(),
                w.ssm_a.as_device_ptr(),
                sc.d_gate.as_device_ptr(),
                w.ssm_norm.as_device_ptr(),
                conv_ptrs_d,
                s_ptrs_d,
                sc.d_gdp_out.as_device_ptr(),
                sc.d_tok_offsets.as_device_ptr(),
                sc.d_tok_counts.as_device_ptr(),
                snap_conv_d,
                snap_s_d,
                m,
                n_seqs,
                n_snaps,
                cfg.ssm_group_count,
                cfg.ssm_decay_min,
                NEMOCHONK_DEFAULT_L2_EPS,
                cfg.rms_eps,
                stream,
            )?;
        } else {
            ptx.gdp_conv_step_fused_ragged(
                sc.d_q.as_device_ptr(),
                sc.d_k.as_device_ptr(),
                sc.d_v.as_device_ptr(),
                w.ssm_conv1d.as_device_ptr(),
                sc.d_alpha.as_device_ptr(),
                sc.d_beta.as_device_ptr(),
                w.ssm_dt_bias.as_device_ptr(),
                w.ssm_a.as_device_ptr(),
                sc.d_gate.as_device_ptr(),
                w.ssm_norm.as_device_ptr(),
                conv_ptrs_d,
                s_ptrs_d,
                sc.d_gdp_out.as_device_ptr(),
                sc.d_tok_offsets.as_device_ptr(),
                sc.d_tok_counts.as_device_ptr(),
                snap_conv_d,
                snap_s_d,
                n_seqs,
                n_snaps,
                cfg.ssm_group_count,
                cfg.ssm_decay_min,
                NEMOCHONK_DEFAULT_L2_EPS,
                cfg.rms_eps,
                stream,
            )?;
        }
    } else {
        ptx.gdp_conv1d_silu_ragged(
            sc.d_q.as_device_ptr(),
            sc.d_k.as_device_ptr(),
            sc.d_v.as_device_ptr(),
            w.ssm_conv1d.as_device_ptr(),
            conv_ptrs_d,
            sc.d_qkv_mixed.as_device_ptr(),
            sc.d_tok_offsets.as_device_ptr(),
            sc.d_tok_counts.as_device_ptr(),
            snap_conv_d,
            n_seqs,
            n_snaps,
            cfg.gdp_q_dim(),
            cfg.gdp_k_dim(),
            cfg.gdp_v_dim(),
            stream,
        )?;
        ptx.gdp_step_fused_ragged(
            sc.d_qkv_mixed.as_device_ptr(),
            sc.d_alpha.as_device_ptr(),
            sc.d_beta.as_device_ptr(),
            w.ssm_dt_bias.as_device_ptr(),
            w.ssm_a.as_device_ptr(),
            sc.d_gate.as_device_ptr(),
            w.ssm_norm.as_device_ptr(),
            s_ptrs_d,
            sc.d_gdp_out.as_device_ptr(),
            sc.d_tok_offsets.as_device_ptr(),
            sc.d_tok_counts.as_device_ptr(),
            snap_s_d,
            n_seqs,
            n_snaps,
            cfg.ssm_group_count,
            cfg.ssm_state_size,
            cfg.gdp_v_head_dim(),
            cfg.ssm_num_householder,
            cfg.ssm_decay_min,
            NEMOCHONK_DEFAULT_L2_EPS,
            cfg.rms_eps,
            stream,
        )?;
    }

    w.attn_output
        .gemm_or_gemv(ptx, gemm, sc.d_gdp_out.as_device_ptr(), x_q8, out_dptr, m, stream)?;
    if lora_active {
        if let Some(ref lp) = w.attn_output_lora {
            lp.apply_f32(
                ptx,
                sc.d_gdp_out.as_device_ptr(),
                out_dptr,
                sc.d_lora_scales.as_device_ptr(),
                m,
                stream,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_dsa_score_and_topk_single_gpu(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    kv_quant: NemoChonkKvQuant,
    d_idx_q: CUdeviceptr,
    idx_k_cache: CUdeviceptr,
    d_idx_w: CUdeviceptr,
    d_pos: CUdeviceptr,
    m: usize,
    n_kv: usize,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 || n_kv == 0 {
        return Ok(());
    }
    let tile_m = dsa_scores_tile_m(
        sc.d_dsa_scores.bytes(),
        m,
        n_kv,
        cfg.indexer_n_head,
        cfg.indexer_head_dim,
    )?;
    let q_elems = cfg.indexer_n_head.saturating_mul(cfg.indexer_head_dim);
    let mut t0 = 0usize;
    while t0 < m {
        let tm = (m - t0).min(tile_m);
        let q_off = (t0.saturating_mul(q_elems).saturating_mul(4)) as u64;
        let w_off = (t0.saturating_mul(cfg.indexer_n_head).saturating_mul(4)) as u64;
        let p_off = (t0.saturating_mul(4)) as u64;
        let tk_off = (t0.saturating_mul(cfg.indexer_top_k).saturating_mul(4)) as u64;
        match kv_quant {
            NemoChonkKvQuant::F16 => ptx.dsa_indexer_score_f16(
                d_idx_q + q_off,
                idx_k_cache,
                d_idx_w + w_off,
                d_pos + p_off,
                sc.d_dsa_scores.as_device_ptr(),
                tm,
                n_kv,
                cfg.indexer_n_head,
                cfg.indexer_head_dim,
                stream,
            )?,
            NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => ptx.dsa_indexer_score_q8_0(
                d_idx_q + q_off,
                idx_k_cache,
                d_idx_w + w_off,
                d_pos + p_off,
                sc.d_dsa_scores.as_device_ptr(),
                tm,
                n_kv,
                cfg.indexer_n_head,
                cfg.indexer_head_dim,
                stream,
            )?,
        }
        ptx.dsa_topk_select(
            sc.d_dsa_scores.as_device_ptr(),
            d_pos + p_off,
            sc.d_dsa_topk.as_device_ptr() + tk_off,
            tm,
            n_kv,
            cfg.indexer_top_k,
            stream,
        )?;
        t0 = t0.saturating_add(tm);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_dsa_score_and_topk_batched_gpu(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    kv_quant: NemoChonkKvQuant,
    d_idx_q: CUdeviceptr,
    idx_k_ptrs_d: CUdeviceptr,
    d_idx_w: CUdeviceptr,
    d_pos: CUdeviceptr,
    m: usize,
    max_n_kv: usize,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 || max_n_kv == 0 {
        return Ok(());
    }
    let tile_m = dsa_scores_tile_m(
        sc.d_dsa_scores.bytes(),
        m,
        max_n_kv,
        cfg.indexer_n_head,
        cfg.indexer_head_dim,
    )?;
    let q_elems = cfg.indexer_n_head.saturating_mul(cfg.indexer_head_dim);
    let mut t0 = 0usize;
    while t0 < m {
        let tm = (m - t0).min(tile_m);
        let q_off = (t0.saturating_mul(q_elems).saturating_mul(4)) as u64;
        let k_ptr_off = (t0.saturating_mul(8)) as u64;
        let w_off = (t0.saturating_mul(cfg.indexer_n_head).saturating_mul(4)) as u64;
        let p_off = (t0.saturating_mul(4)) as u64;
        let tk_off = (t0.saturating_mul(cfg.indexer_top_k).saturating_mul(4)) as u64;
        match kv_quant {
            NemoChonkKvQuant::F16 => ptx.dsa_indexer_score_f16_batched(
                d_idx_q + q_off,
                idx_k_ptrs_d + k_ptr_off,
                d_idx_w + w_off,
                d_pos + p_off,
                sc.d_dsa_scores.as_device_ptr(),
                tm,
                max_n_kv,
                cfg.indexer_n_head,
                cfg.indexer_head_dim,
                stream,
            )?,
            NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => ptx.dsa_indexer_score_q8_0_batched(
                d_idx_q + q_off,
                idx_k_ptrs_d + k_ptr_off,
                d_idx_w + w_off,
                d_pos + p_off,
                sc.d_dsa_scores.as_device_ptr(),
                tm,
                max_n_kv,
                cfg.indexer_n_head,
                cfg.indexer_head_dim,
                stream,
            )?,
        }
        ptx.dsa_topk_select(
            sc.d_dsa_scores.as_device_ptr(),
            d_pos + p_off,
            sc.d_dsa_topk.as_device_ptr() + tk_off,
            tm,
            max_n_kv,
            cfg.indexer_top_k,
            stream,
        )?;
        t0 = t0.saturating_add(tm);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_mqa_single_cache_attn_gpu(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    idx_k_cache: CUdeviceptr,
    kv_quant: NemoChonkKvQuant,
    d_q: CUdeviceptr,
    d_k: CUdeviceptr,
    d_v: CUdeviceptr,
    d_idx_k_ln: CUdeviceptr,
    d_idx_q: CUdeviceptr,
    d_idx_w: CUdeviceptr,
    d_pos: CUdeviceptr,
    d_mqa_out: CUdeviceptr,
    m: usize,
    max_pos_in_batch: usize,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    match kv_quant {
        NemoChonkKvQuant::F16 => {
            ptx.kv_append_f16(d_k, d_v, k_cache, v_cache, d_pos, m, cfg.head_dim, stream)?;
            ptx.kv_append_f16(
                d_idx_k_ln,
                0,
                idx_k_cache,
                0,
                d_pos,
                m,
                cfg.indexer_head_dim,
                stream,
            )?;
        }
        NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => {
            ptx.kv_append_q8_0(d_k, d_v, k_cache, v_cache, d_pos, m, cfg.head_dim, stream)?;
            ptx.kv_append_q8_0(
                d_idx_k_ln,
                0,
                idx_k_cache,
                0,
                d_pos,
                m,
                cfg.indexer_head_dim,
                stream,
            )?;
        }
    }

    let n_kv = max_pos_in_batch + 1;
    let use_sparse = n_kv > cfg.indexer_top_k;
    let topk_ptr = if use_sparse {
        launch_dsa_score_and_topk_single_gpu(
            ptx,
            cfg,
            kv_quant,
            d_idx_q,
            idx_k_cache,
            d_idx_w,
            d_pos,
            m,
            n_kv,
            sc,
            stream,
        )?;
        sc.d_dsa_topk.as_device_ptr()
    } else {
        0
    };

    let eff_kv = if use_sparse { cfg.indexer_top_k } else { n_kv };
    let n_splits = if m > DECODE_BATCH_MAX || eff_kv <= 128 {
        1
    } else {
        eff_kv.div_ceil(256).clamp(1, MAX_MQA_SPLITS)
    };
    match kv_quant {
        NemoChonkKvQuant::F16 => ptx.mqa_attn_f16(
            d_q,
            k_cache,
            v_cache,
            d_pos,
            topk_ptr,
            d_mqa_out,
            sc.d_part_m.as_device_ptr(),
            sc.d_part_l.as_device_ptr(),
            sc.d_part_o.as_device_ptr(),
            m,
            cfg.n_head,
            cfg.head_dim,
            cfg.indexer_top_k,
            n_splits,
            stream,
        ),
        NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => ptx.mqa_attn_q8_0(
            d_q,
            k_cache,
            v_cache,
            d_pos,
            topk_ptr,
            d_mqa_out,
            sc.d_part_m.as_device_ptr(),
            sc.d_part_l.as_device_ptr(),
            sc.d_part_o.as_device_ptr(),
            m,
            cfg.n_head,
            cfg.head_dim,
            cfg.indexer_top_k,
            n_splits,
            stream,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_mqa_pre_attn_gpu(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    w: &GpuMqaDsaWeights,
    m: usize,
    x_in: CUdeviceptr,
    x_q8_prequant: bool,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let shared_f16 = prepare_shared_f16(
        ptx,
        gemm,
        x_in,
        m,
        cfg.n_embd,
        mqa_needs_split2(w),
        stream,
    )?;

    w.attn_q.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_q.as_device_ptr(),
        m,
        stream,
    )?;
    w.attn_k.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_k.as_device_ptr(),
        m,
        stream,
    )?;
    w.attn_v.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_v.as_device_ptr(),
        m,
        stream,
    )?;
    w.idx_attn_k.gemm_or_gemv_from_shared(
        ptx,
        gemm,
        x_in,
        shared_f16,
        x_q8,
        x_q8_prequant,
        sc.d_idx_k.as_device_ptr(),
        m,
        stream,
    )?;
    ptx.layernorm_f32(
        sc.d_idx_k.as_device_ptr(),
        w.idx_k_norm_w.as_device_ptr(),
        w.idx_k_norm_b.as_device_ptr(),
        sc.d_idx_k_ln.as_device_ptr(),
        m,
        cfg.indexer_head_dim,
        cfg.ln_eps,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_mqa_core_attn_gpu(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    w: &GpuMqaDsaWeights,
    slot_pool: &GpuSlotPool,
    mslot: usize,
    mode: GpuBatchMode<'_>,
    m: usize,
    x_in: CUdeviceptr,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let x_q8 = sc.d_x_q8_1.as_device_ptr();

    let any_sparse = match mode {
        GpuBatchMode::SingleSeqPrefill { start_pos, .. }
        | GpuBatchMode::SpecVerify { start_pos, .. } => start_pos + m > cfg.indexer_top_k,
        GpuBatchMode::MultiSlotDecode { positions, .. } => positions
            .iter()
            .any(|&p| p >= 0 && (p as usize) + 1 > cfg.indexer_top_k),
    };
    if any_sparse {
        ptx.layernorm_f32(
            x_in,
            w.idx_q_norm_w.as_device_ptr(),
            w.idx_q_norm_b.as_device_ptr(),
            sc.d_idx_q_ln.as_device_ptr(),
            m,
            cfg.n_embd,
            cfg.ln_eps,
            stream,
        )?;
        w.idx_attn_q_b.gemm_or_gemv(
            ptx,
            gemm,
            sc.d_idx_q_ln.as_device_ptr(),
            x_q8,
            sc.d_idx_q.as_device_ptr(),
            m,
            stream,
        )?;
        w.idx_proj
            .gemm_or_gemv(ptx, gemm, x_in, x_q8, sc.d_idx_w.as_device_ptr(), m, stream)?;
    }

    match mode {
        GpuBatchMode::SingleSeqPrefill { slot, start_pos }
        | GpuBatchMode::SpecVerify { slot, start_pos } => {
            let max_pos_in_batch = start_pos + m.saturating_sub(1);
            run_mqa_single_cache_attn_gpu(
                ptx,
                cfg,
                slot_pool.mqa_k_caches[slot][mslot].as_device_ptr(),
                slot_pool.mqa_v_caches[slot][mslot].as_device_ptr(),
                slot_pool.mqa_idx_k_caches[slot][mslot].as_device_ptr(),
                slot_pool.kv_quant,
                sc.d_q.as_device_ptr(),
                sc.d_k.as_device_ptr(),
                sc.d_v.as_device_ptr(),
                sc.d_idx_k_ln.as_device_ptr(),
                sc.d_idx_q.as_device_ptr(),
                sc.d_idx_w.as_device_ptr(),
                sc.d_pos.as_device_ptr(),
                sc.d_mqa_out.as_device_ptr(),
                m,
                max_pos_in_batch,
                sc,
                stream,
            )?;
        }
        GpuBatchMode::MultiSlotDecode { slots, positions } => {
            if cfg.head_dim == 256 {
                let off = (mslot * DECODE_BATCH_MAX * 8) as u64;
                let k_ptrs_d = sc.d_batch_mqa_k_ptrs.as_device_ptr() + off;
                let v_ptrs_d = sc.d_batch_mqa_v_ptrs.as_device_ptr() + off;
                let idx_k_ptrs_d = sc.d_batch_mqa_idx_k_ptrs.as_device_ptr() + off;
                match slot_pool.kv_quant {
                    NemoChonkKvQuant::F16 => {
                        ptx.kv_append_f16_batched(
                            sc.d_k.as_device_ptr(),
                            sc.d_v.as_device_ptr(),
                            k_ptrs_d,
                            v_ptrs_d,
                            sc.d_pos.as_device_ptr(),
                            m,
                            cfg.head_dim,
                            stream,
                        )?;
                        ptx.kv_append_f16_batched(
                            sc.d_idx_k_ln.as_device_ptr(),
                            0,
                            idx_k_ptrs_d,
                            0,
                            sc.d_pos.as_device_ptr(),
                            m,
                            cfg.indexer_head_dim,
                            stream,
                        )?;
                    }
                    NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => {
                        ptx.kv_append_q8_0_batched(
                            sc.d_k.as_device_ptr(),
                            sc.d_v.as_device_ptr(),
                            k_ptrs_d,
                            v_ptrs_d,
                            sc.d_pos.as_device_ptr(),
                            m,
                            cfg.head_dim,
                            stream,
                        )?;
                        ptx.kv_append_q8_0_batched(
                            sc.d_idx_k_ln.as_device_ptr(),
                            0,
                            idx_k_ptrs_d,
                            0,
                            sc.d_pos.as_device_ptr(),
                            m,
                            cfg.indexer_head_dim,
                            stream,
                        )?;
                    }
                }
                let max_pos = positions
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(0) as usize;
                let max_n_kv = max_pos + 1;
                let topk_ptr = if any_sparse {
                    launch_dsa_score_and_topk_batched_gpu(
                        ptx,
                        cfg,
                        slot_pool.kv_quant,
                        sc.d_idx_q.as_device_ptr(),
                        idx_k_ptrs_d,
                        sc.d_idx_w.as_device_ptr(),
                        sc.d_pos.as_device_ptr(),
                        m,
                        max_n_kv,
                        sc,
                        stream,
                    )?;
                    sc.d_dsa_topk.as_device_ptr()
                } else {
                    0
                };
                let eff_kv = if any_sparse {
                    cfg.indexer_top_k
                } else {
                    max_n_kv
                };
                let n_splits = if eff_kv <= 128 {
                    1
                } else {
                    eff_kv.div_ceil(256).clamp(1, MAX_MQA_SPLITS)
                };
                match slot_pool.kv_quant {
                    NemoChonkKvQuant::F16 => ptx.mqa_attn_f16_mh8(
                        sc.d_q.as_device_ptr(),
                        0,
                        0,
                        k_ptrs_d,
                        v_ptrs_d,
                        sc.d_pos.as_device_ptr(),
                        topk_ptr,
                        sc.d_mqa_out.as_device_ptr(),
                        sc.d_part_m.as_device_ptr(),
                        sc.d_part_l.as_device_ptr(),
                        sc.d_part_o.as_device_ptr(),
                        m,
                        cfg.n_head,
                        cfg.indexer_top_k,
                        n_splits,
                        stream,
                    )?,
                    NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => ptx.mqa_attn_q8_0_mh8(
                        sc.d_q.as_device_ptr(),
                        0,
                        0,
                        k_ptrs_d,
                        v_ptrs_d,
                        sc.d_pos.as_device_ptr(),
                        topk_ptr,
                        sc.d_mqa_out.as_device_ptr(),
                        sc.d_part_m.as_device_ptr(),
                        sc.d_part_l.as_device_ptr(),
                        sc.d_part_o.as_device_ptr(),
                        m,
                        cfg.n_head,
                        cfg.indexer_top_k,
                        n_splits,
                        stream,
                    )?,
                }
            } else {
                let q_stride = cfg.n_head * cfg.head_dim * 4;
                let k_stride = cfg.head_dim * 4;
                let v_stride = cfg.value_head_dim * 4;
                let idx_k_stride = cfg.indexer_head_dim * 4;
                let idx_q_stride = cfg.indexer_n_head * cfg.indexer_head_dim * 4;
                let idx_w_stride = cfg.indexer_n_head * 4;
                let out_stride = cfg.n_head * cfg.value_head_dim * 4;
                for t in 0..m {
                    let slot = slots[t];
                    let pos_t = usize::try_from(positions[t]).map_err(|_| {
                        format!("negative position {} in MultiSlotDecode", positions[t])
                    })?;
                    run_mqa_single_cache_attn_gpu(
                        ptx,
                        cfg,
                        slot_pool.mqa_k_caches[slot][mslot].as_device_ptr(),
                        slot_pool.mqa_v_caches[slot][mslot].as_device_ptr(),
                        slot_pool.mqa_idx_k_caches[slot][mslot].as_device_ptr(),
                        slot_pool.kv_quant,
                        sc.d_q.as_device_ptr() + (t * q_stride) as u64,
                        sc.d_k.as_device_ptr() + (t * k_stride) as u64,
                        sc.d_v.as_device_ptr() + (t * v_stride) as u64,
                        sc.d_idx_k_ln.as_device_ptr() + (t * idx_k_stride) as u64,
                        sc.d_idx_q.as_device_ptr() + (t * idx_q_stride) as u64,
                        sc.d_idx_w.as_device_ptr() + (t * idx_w_stride) as u64,
                        sc.d_pos.as_device_ptr() + (t * 4) as u64,
                        sc.d_mqa_out.as_device_ptr() + (t * out_stride) as u64,
                        1,
                        pos_t,
                        sc,
                        stream,
                    )?;
                }
            }
        }
    }

    Ok(())
}

#[derive(Clone, Copy)]
enum GpuHitPlan {
    M1(NcMoeTopKDesc),
    Grouped4 { n_descs: usize, total_hits: usize },
    Grouped8 { n_descs: usize, total_hits: usize },
}

#[derive(Clone, Copy, Debug)]
struct RouterCachePriorParams {
    resident_bits_dptr: CUdeviceptr,
    protected_k: usize,
    bonus_bps: u16,
}

#[inline]
fn layer_cache_prior(
    vcache: &NemoChonkVcache,
    weights: &GpuModelWeights,
    moe: &GpuLatentMoeWeights,
    is_prefill: bool,
) -> Option<RouterCachePriorParams> {
    if is_prefill || !vcache.allow_optane_dax() || vcache.is_deterministic() {
        return None;
    }
    let dec = vcache.cache_prior_decision_for_step(false, moe.layer_idx);
    if !dec.cache_prior_active {
        return None;
    }
    let resident_bits_dptr = weights.vram_experts.resident_mask_layer_ptr(moe.moe_idx)?;
    Some(RouterCachePriorParams {
        resident_bits_dptr,
        protected_k: dec.protected_top_k as usize,
        bonus_bps: dec.cache_prior_bonus_bps,
    })
}

struct PreparedMoeInfo {
    gpu_plan: GpuHitPlan,
    first_tok_selected: Vec<(usize, f32)>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_moe_route_and_z_gpu(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    moe: &GpuLatentMoeWeights,
    routed_in: CUdeviceptr,
    x_q8_prequant: bool,
    m: usize,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    launch_moe_route_and_z_gpu_with_cache_prior(
        ptx,
        gemm,
        cfg,
        moe,
        routed_in,
        x_q8_prequant,
        m,
        None,
        sc,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_moe_route_and_z_gpu_with_cache_prior(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    moe: &GpuLatentMoeWeights,
    routed_in: CUdeviceptr,
    x_q8_prequant: bool,
    m: usize,
    cache_prior: Option<RouterCachePriorParams>,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let top_k = cfg.n_expert_used;
    let dl = cfg.moe_latent_size;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let (steer_bias_dptr, steer_scales_dptr, steer_logit_space) = match &moe.router_steer_bias {
        Some(sb) => (
            sb.as_device_ptr(),
            sc.d_steer_scales.as_device_ptr(),
            moe.router_steer_logit_space,
        ),
        None => (0u64, 0u64, false),
    };

    if moe.ffn_gate_inp.ty == GgmlType::F32 {
        if let Some(cp) = cache_prior {
            ptx.moe_router_gemv_topk_cache_prior_steered(
                moe.ffn_gate_inp.buf.as_device_ptr(),
                routed_in,
                moe.exp_probs_b.as_device_ptr(),
                cp.resident_bits_dptr,
                sc.d_moe_ids.as_device_ptr(),
                sc.d_moe_weights.as_device_ptr(),
                m,
                cfg.n_embd,
                cfg.n_expert,
                top_k,
                cp.protected_k,
                cp.bonus_bps,
                cfg.router_bias_space,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                steer_bias_dptr,
                steer_scales_dptr,
                steer_logit_space,
                stream,
            )?;
        } else {
            ptx.moe_router_gemv_topk_steered(
                moe.ffn_gate_inp.buf.as_device_ptr(),
                routed_in,
                moe.exp_probs_b.as_device_ptr(),
                sc.d_moe_ids.as_device_ptr(),
                sc.d_moe_weights.as_device_ptr(),
                m,
                cfg.n_embd,
                cfg.n_expert,
                top_k,
                cfg.router_bias_space,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                steer_bias_dptr,
                steer_scales_dptr,
                steer_logit_space,
                stream,
            )?;
        }
    } else {
        moe.ffn_gate_inp.gemm_or_gemv_from_q8_1(
            ptx,
            gemm,
            routed_in,
            x_q8,
            x_q8_prequant,
            sc.d_router_logits.as_device_ptr(),
            m,
            stream,
        )?;
        if let Some(cp) = cache_prior {
            ptx.moe_router_topk_cache_prior_steered(
                sc.d_router_logits.as_device_ptr(),
                moe.exp_probs_b.as_device_ptr(),
                cp.resident_bits_dptr,
                sc.d_moe_ids.as_device_ptr(),
                sc.d_moe_weights.as_device_ptr(),
                m,
                cfg.n_expert,
                top_k,
                cp.protected_k,
                cp.bonus_bps,
                cfg.router_bias_space,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                steer_bias_dptr,
                steer_scales_dptr,
                steer_logit_space,
                stream,
            )?;
        } else {
            ptx.moe_router_topk_steered(
                sc.d_router_logits.as_device_ptr(),
                moe.exp_probs_b.as_device_ptr(),
                sc.d_moe_ids.as_device_ptr(),
                sc.d_moe_weights.as_device_ptr(),
                m,
                cfg.n_expert,
                top_k,
                cfg.router_bias_space,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                steer_bias_dptr,
                steer_scales_dptr,
                steer_logit_space,
                stream,
            )?;
        }
    }

    moe.ffn_latent_down.gemm_or_gemv_from_q8_1(
        ptx,
        gemm,
        routed_in,
        x_q8,
        x_q8_prequant,
        sc.d_z_lat.as_device_ptr(),
        m,
        stream,
    )?;
    ptx.quantize_q8_1(
        sc.d_z_lat.as_device_ptr(),
        sc.d_z_q8_1.as_device_ptr(),
        m,
        dl,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn download_and_plan_moe_batch(
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    vcache: &NemoChonkVcache,
    moe: &GpuLatentMoeWeights,
    m: usize,
    sc: &mut GpuScratch,
    h_z_lat: &mut [f32],
    collect_first_tok: bool,
    stream: &CudaStream,
) -> Result<PreparedMoeInfo, String> {
    let top_k = cfg.n_expert_used;
    let dl = cfg.moe_latent_size;

    let total_slots = m.saturating_mul(top_k);
    sc.d_moe_ids
        .download_at_async(0, &mut sc.h_moe_ids[..total_slots], stream)?;
    sc.d_moe_weights
        .download_at_async(0, &mut sc.h_moe_weights[..total_slots], stream)?;
    sc.d_z_lat
        .download_at_async(0, &mut h_z_lat[..m * dl], stream)?;
    stream.synchronize()?;

    sc.h_all_eids.clear();
    sc.h_cpu_miss_m1.clear();
    sc.h_cpu_miss_routes.clear();
    let mut first_tok_selected = if collect_first_tok {
        Vec::with_capacity(top_k)
    } else {
        Vec::new()
    };

    if m == 1 {
        let mut desc = NcMoeTopKDesc::default();
        for j in 0..top_k {
            let eid = usize::try_from(sc.h_moe_ids[j])
                .map_err(|_| format!("negative routed expert id {}", sc.h_moe_ids[j]))?;
            let wt = sc.h_moe_weights[j];
            sc.h_all_eids.push(eid);
            if collect_first_tok {
                first_tok_selected.push((eid, wt));
            }
            if let Some((up_p, dn_p)) = weights.vram_experts.lookup_ptrs(vcache, moe.moe_idx, eid) {
                let h_idx = desc.n_hits as usize;
                if h_idx < NC_MOE_TOPK_MAX {
                    desc.up_ptrs[h_idx] = up_p;
                    desc.down_ptrs[h_idx] = dn_p;
                    desc.weights[h_idx] = wt;
                    desc.n_hits += 1;
                } else {
                    sc.h_cpu_miss_m1.push((eid, wt));
                }
            } else {
                sc.h_cpu_miss_m1.push((eid, wt));
            }
        }
        return Ok(PreparedMoeInfo {
            gpu_plan: GpuHitPlan::M1(desc),
            first_tok_selected,
        });
    }

    sc.h_gpu_hits.clear();
    for t in 0..m {
        let base = t * top_k;
        let mut mask = 0u32;
        for j in 0..top_k {
            let eid = usize::try_from(sc.h_moe_ids[base + j])
                .map_err(|_| format!("negative routed expert id {}", sc.h_moe_ids[base + j]))?;
            let wt = sc.h_moe_weights[base + j];
            sc.h_all_eids.push(eid);
            if collect_first_tok && t == 0 {
                first_tok_selected.push((eid, wt));
            }
            if let Some((up_p, dn_p)) = weights.vram_experts.lookup_ptrs(vcache, moe.moe_idx, eid) {
                mask |= 1u32 << j;
                sc.h_gpu_hits
                    .push((eid, t as i32, j as i32, wt, up_p, dn_p));
            } else {
                sc.h_cpu_miss_routes.push(BatchExpertRoute {
                    token_idx: t,
                    slot_idx: j,
                    expert_id: eid,
                    weight: wt,
                });
            }
        }
        sc.h_moe_hit_masks[t] = mask;
    }

    sc.h_gpu_hits
        .sort_unstable_by_key(|&(eid, tid, sid, _, _, _)| (eid, tid, sid));
    let total_hits = sc.h_gpu_hits.len();
    if m <= NC_MOE_GROUP4_MAX {
        let mut n_descs = 0usize;
        let mut mid_base = 0i32;
        let mut idx = 0usize;
        while idx < total_hits {
            let (eid, _, _, _, up_p, dn_p) = sc.h_gpu_hits[idx];
            let mut gdesc = NcMoeGroup4Desc {
                up_ptr: up_p,
                down_ptr: dn_p,
                m_cnt: 0,
                mid_base,
                tok_ids: [0; NC_MOE_GROUP4_MAX],
                slot_ids: [0; NC_MOE_GROUP4_MAX],
                weights: [0.0; NC_MOE_GROUP4_MAX],
            };
            let mut cnt = 0usize;
            while idx < total_hits && sc.h_gpu_hits[idx].0 == eid && cnt < NC_MOE_GROUP4_MAX {
                gdesc.tok_ids[cnt] = sc.h_gpu_hits[idx].1;
                gdesc.slot_ids[cnt] = sc.h_gpu_hits[idx].2;
                gdesc.weights[cnt] = sc.h_gpu_hits[idx].3;
                cnt += 1;
                idx += 1;
            }
            gdesc.m_cnt = cnt as i32;
            mid_base += cnt as i32;
            sc.h_group4_descs[n_descs] = gdesc;
            n_descs += 1;
        }
        return Ok(PreparedMoeInfo {
            gpu_plan: GpuHitPlan::Grouped4 {
                n_descs,
                total_hits,
            },
            first_tok_selected,
        });
    }

    let mut n_descs = 0usize;
    let mut mid_base = 0i32;
    let mut idx = 0usize;
    while idx < total_hits {
        let (eid, _, _, _, up_p, dn_p) = sc.h_gpu_hits[idx];
        let mut gdesc = NcMoeGroup8Desc {
            up_ptr: up_p,
            down_ptr: dn_p,
            m_cnt: 0,
            mid_base,
            tok_ids: [0; NC_MOE_GROUP8_MAX],
            slot_ids: [0; NC_MOE_GROUP8_MAX],
            weights: [0.0; NC_MOE_GROUP8_MAX],
        };
        let mut cnt = 0usize;
        while idx < total_hits && sc.h_gpu_hits[idx].0 == eid && cnt < NC_MOE_GROUP8_MAX {
            gdesc.tok_ids[cnt] = sc.h_gpu_hits[idx].1;
            gdesc.slot_ids[cnt] = sc.h_gpu_hits[idx].2;
            gdesc.weights[cnt] = sc.h_gpu_hits[idx].3;
            cnt += 1;
            idx += 1;
        }
        gdesc.m_cnt = cnt as i32;
        mid_base += cnt as i32;
        sc.h_group8_descs[n_descs] = gdesc;
        n_descs += 1;
    }

    Ok(PreparedMoeInfo {
        gpu_plan: GpuHitPlan::Grouped8 {
            n_descs,
            total_hits,
        },
        first_tok_selected,
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_moe_routing_and_z_batch(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    vcache: &NemoChonkVcache,
    moe: &GpuLatentMoeWeights,
    routed_in: CUdeviceptr,
    m: usize,
    cache_prior: Option<RouterCachePriorParams>,
    sc: &mut GpuScratch,
    h_z_lat: &mut [f32],
    collect_first_tok: bool,
    stream: &CudaStream,
) -> Result<PreparedMoeInfo, String> {
    launch_moe_route_and_z_gpu_with_cache_prior(
        ptx,
        gemm,
        cfg,
        moe,
        routed_in,
        false,
        m,
        cache_prior,
        sc,
        stream,
    )?;
    download_and_plan_moe_batch(
        cfg,
        weights,
        vcache,
        moe,
        m,
        sc,
        h_z_lat,
        collect_first_tok,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_gpu_moe_hits(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    moe: &GpuLatentMoeWeights,
    plan: GpuHitPlan,
    m: usize,
    sc: &mut GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let dl = cfg.moe_latent_size;
    let fe = moe.expert_ff;
    let soa16 = weights.vram_experts.is_soa16(moe.moe_idx);
    let down_col = weights.vram_experts.is_down_col_major(moe.moe_idx);
    match plan {
        GpuHitPlan::M1(desc) => {
            let n_hits = desc.n_hits as usize;
            sc.h_moe_desc[0] = desc;
            sc.d_moe_desc.upload_at_async(0, &sc.h_moe_desc[..1], stream)?;
            if n_hits > 0 {
                if down_col {
                    let (mask_off, _) =
                        moe_mid_sparse_alias_layout(n_hits, fe, sc.d_moe_mid_q8_1.bytes())
                            .ok_or_else(|| {
                                format!(
                                    "d_moe_mid_q8_1 ({} B) too small for M1 sparse alias (n_hits={n_hits}, fe={fe})",
                                    sc.d_moe_mid_q8_1.bytes()
                                )
                            })?;
                    let mid_f32 = sc.d_moe_mid_q8_1.as_device_ptr();
                    let mid_mask = mid_f32 + mask_off as u64;
                    ptx.moe_topk_mxfp4_up_relu2_sparse(
                        sc.d_moe_desc.as_device_ptr(),
                        sc.d_z_q8_1.as_device_ptr(),
                        mid_f32,
                        mid_mask,
                        n_hits,
                        fe,
                        dl,
                        cfg.relu2_tanh_clamp,
                        soa16,
                        stream,
                    )?;
                    ptx.moe_topk_mxfp4_col_sparse_down(
                        sc.d_moe_desc.as_device_ptr(),
                        mid_f32,
                        mid_mask,
                        sc.d_moe_tmp_down.as_device_ptr(),
                        n_hits,
                        dl,
                        fe,
                        stream,
                    )?;
                } else {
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
            }
        }
        GpuHitPlan::Grouped4 { n_descs, total_hits } => {
            sc.d_moe_hit_masks
                .upload_at_async(0, &sc.h_moe_hit_masks[..m], stream)?;
            if n_descs > 0 {
                sc.d_moe_group8_descs
                    .upload_at_async(0, &sc.h_group4_descs[..n_descs], stream)?;
                if down_col {
                    let (mask_off, _) =
                        moe_mid_sparse_alias_layout(total_hits, fe, sc.d_moe_mid_q8_1.bytes())
                            .ok_or_else(|| {
                                format!(
                                    "d_moe_mid_q8_1 ({} B) too small for Grouped4 sparse alias (total_hits={total_hits}, fe={fe})",
                                    sc.d_moe_mid_q8_1.bytes()
                                )
                            })?;
                    let mid_f32 = sc.d_moe_mid_q8_1.as_device_ptr();
                    let mid_mask = mid_f32 + mask_off as u64;
                    ptx.moe_grouped4_mxfp4_up_relu2_sparse(
                        sc.d_moe_group8_descs.as_device_ptr(),
                        sc.d_z_q8_1.as_device_ptr(),
                        mid_f32,
                        mid_mask,
                        n_descs,
                        fe,
                        dl,
                        cfg.relu2_tanh_clamp,
                        soa16,
                        stream,
                    )?;
                    ptx.moe_grouped4_mxfp4_col_sparse_down(
                        sc.d_moe_group8_descs.as_device_ptr(),
                        mid_f32,
                        mid_mask,
                        sc.d_moe_tmp_down.as_device_ptr(),
                        n_descs,
                        cfg.n_expert_used,
                        dl,
                        fe,
                        stream,
                    )?;
                } else {
                    ptx.moe_grouped4_mxfp4_up_relu2_q8(
                        sc.d_moe_group8_descs.as_device_ptr(),
                        sc.d_z_q8_1.as_device_ptr(),
                        sc.d_moe_mid_q8_1.as_device_ptr(),
                        n_descs,
                        fe,
                        dl,
                        cfg.relu2_tanh_clamp,
                        soa16,
                        stream,
                    )?;
                    ptx.moe_grouped4_mxfp4_down_det(
                        sc.d_moe_group8_descs.as_device_ptr(),
                        sc.d_moe_mid_q8_1.as_device_ptr(),
                        sc.d_moe_tmp_down.as_device_ptr(),
                        n_descs,
                        cfg.n_expert_used,
                        dl,
                        fe,
                        soa16,
                        stream,
                    )?;
                }
            }
        }
        GpuHitPlan::Grouped8 { n_descs, total_hits } => {
            sc.d_moe_hit_masks
                .upload_at_async(0, &sc.h_moe_hit_masks[..m], stream)?;
            if n_descs > 0 {
                sc.d_moe_group8_descs
                    .upload_at_async(0, &sc.h_group8_descs[..n_descs], stream)?;
                if down_col {
                    if let Some((mask_off, _)) =
                        moe_mid_sparse_alias_layout(total_hits, fe, sc.d_moe_mid_q8_1.bytes())
                    {
                        let mid_f32 = sc.d_moe_mid_q8_1.as_device_ptr();
                        let mid_mask = mid_f32 + mask_off as u64;
                        ptx.moe_grouped8_mxfp4_up_relu2_sparse(
                            sc.d_moe_group8_descs.as_device_ptr(),
                            sc.d_z_q8_1.as_device_ptr(),
                            mid_f32,
                            mid_mask,
                            n_descs,
                            fe,
                            dl,
                            cfg.relu2_tanh_clamp,
                            soa16,
                            stream,
                        )?;
                        ptx.moe_grouped8_mxfp4_col_sparse_down(
                            sc.d_moe_group8_descs.as_device_ptr(),
                            mid_f32,
                            mid_mask,
                            sc.d_moe_tmp_down.as_device_ptr(),
                            n_descs,
                            cfg.n_expert_used,
                            dl,
                            fe,
                            stream,
                        )?;
                    } else {
                        ptx.moe_grouped8_mxfp4_up_relu2_q8(
                            sc.d_moe_group8_descs.as_device_ptr(),
                            sc.d_z_q8_1.as_device_ptr(),
                            sc.d_moe_mid_q8_1.as_device_ptr(),
                            n_descs,
                            fe,
                            dl,
                            cfg.relu2_tanh_clamp,
                            soa16,
                            stream,
                        )?;
                        ptx.moe_grouped8_mxfp4_col_down_q8_det(
                            sc.d_moe_group8_descs.as_device_ptr(),
                            sc.d_moe_mid_q8_1.as_device_ptr(),
                            sc.d_moe_tmp_down.as_device_ptr(),
                            n_descs,
                            cfg.n_expert_used,
                            dl,
                            fe,
                            stream,
                        )?;
                    }
                } else {
                    ptx.moe_grouped8_mxfp4_up_relu2_q8(
                        sc.d_moe_group8_descs.as_device_ptr(),
                        sc.d_z_q8_1.as_device_ptr(),
                        sc.d_moe_mid_q8_1.as_device_ptr(),
                        n_descs,
                        fe,
                        dl,
                        cfg.relu2_tanh_clamp,
                        soa16,
                        stream,
                    )?;
                    ptx.moe_grouped8_mxfp4_down_det(
                        sc.d_moe_group8_descs.as_device_ptr(),
                        sc.d_moe_mid_q8_1.as_device_ptr(),
                        sc.d_moe_tmp_down.as_device_ptr(),
                        n_descs,
                        cfg.n_expert_used,
                        dl,
                        fe,
                        soa16,
                        stream,
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_gpu_shared_expert(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    moe: &GpuLatentMoeWeights,
    shared_x_in: CUdeviceptr,
    x_q8_prequant: bool,
    m: usize,
    lora_active: bool,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    moe.ffn_up_shexp.gemm_or_gemv_relu2_from_q8_1(
        ptx,
        gemm,
        shared_x_in,
        x_q8,
        x_q8_prequant,
        sc.d_ffn_mid.as_device_ptr(),
        m,
        cfg.relu2_tanh_clamp,
        stream,
    )?;
    moe.ffn_down_shexp.gemm_or_sparse_gemv(
        ptx,
        gemm,
        sc.d_ffn_mid.as_device_ptr(),
        x_q8,
        sc.d_ffn_mid_mask.as_device_ptr(),
        sc.d_ffn_union_mask.as_device_ptr(),
        sc.d_ffn_sum_y_sub.as_device_ptr(),
        sc.d_ffn_out.as_device_ptr(),
        m,
        stream,
    )?;
    if lora_active {
        if let Some(ref lp) = moe.ffn_down_shexp_lora {
            lp.apply_f32(
                ptx,
                sc.d_ffn_mid.as_device_ptr(),
                sc.d_ffn_out.as_device_ptr(),
                sc.d_lora_scales.as_device_ptr(),
                m,
                stream,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_layer_ffn_prefix_gpu(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    layer: &GpuTrunkLayer,
    m: usize,
    lora_active: bool,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let il = layer.layer_idx;
    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    match &layer.ffn {
        GpuFfnWeights::None => Ok(()),
        GpuFfnWeights::Dense {
            ffn_norm,
            ffn_up,
            ffn_down,
            ..
        } => {
            let wf = layer
                .hc_ffn
                .as_ref()
                .ok_or_else(|| format!("missing hc_ffn on Dense blk.{il}"))?;
            let want_q8 = m < 16 && d % 32 == 0 && ffn_up.uses_q8_1_act();
            ptx.hc_read_rmsnorm(
                sc.d_streams.as_device_ptr(),
                wf.hc_ffn_read.as_device_ptr(),
                ffn_norm.as_device_ptr(),
                sc.d_cur.as_device_ptr(),
                if want_q8 { x_q8 } else { 0 },
                m,
                d,
                s_cnt,
                cfg.rms_eps,
                stream,
            )?;
            ffn_up.gemm_or_gemv_relu2_from_q8_1(
                ptx,
                gemm,
                sc.d_cur.as_device_ptr(),
                x_q8,
                want_q8,
                sc.d_ffn_mid.as_device_ptr(),
                m,
                cfg.relu2_tanh_clamp,
                stream,
            )?;
            ffn_down.gemm_or_sparse_gemv(
                ptx,
                gemm,
                sc.d_ffn_mid.as_device_ptr(),
                x_q8,
                sc.d_ffn_mid_mask.as_device_ptr(),
                sc.d_ffn_union_mask.as_device_ptr(),
                sc.d_ffn_sum_y_sub.as_device_ptr(),
                sc.d_ffn_out.as_device_ptr(),
                m,
                stream,
            )?;
            ptx.hc_write_mix(
                sc.d_streams.as_device_ptr(),
                wf.hc_ffn_mix.as_device_ptr(),
                wf.hc_ffn_write.as_device_ptr(),
                sc.d_ffn_out.as_device_ptr(),
                m,
                d,
                s_cnt,
                stream,
            )
        }
        GpuFfnWeights::LatentMoE(moe) => {
            let wf = layer
                .hc_ffn
                .as_ref()
                .ok_or_else(|| format!("missing hc_ffn on MoE blk.{il}"))?;
            let want_q8 = m < 16 && d % 32 == 0 && moe.ffn_up_shexp.uses_q8_1_act();
            ptx.hc_read_rmsnorm(
                sc.d_streams.as_device_ptr(),
                wf.hc_ffn_read.as_device_ptr(),
                moe.ffn_norm.as_device_ptr(),
                sc.d_cur.as_device_ptr(),
                if want_q8 { x_q8 } else { 0 },
                m,
                d,
                s_cnt,
                cfg.rms_eps,
                stream,
            )?;
            launch_gpu_shared_expert(
                ptx,
                gemm,
                cfg,
                moe,
                sc.d_cur.as_device_ptr(),
                want_q8,
                m,
                lora_active,
                sc,
                stream,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_moe_combine_kernels_gpu(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    moe: &GpuLatentMoeWeights,
    plan: GpuHitPlan,
    has_cpu_miss: bool,
    m: usize,
    lora_active: bool,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let dl = cfg.moe_latent_size;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let cpu_ptr = if has_cpu_miss {
        sc.d_cpu_miss_lat.as_device_ptr()
    } else {
        0
    };
    let y_q8_prequant = match plan {
        GpuHitPlan::M1(_) => {
            let want_q8 = dl % 32 == 0 && moe.ffn_latent_up.uses_q8_1_act();
            ptx.moe_reduce_routed_norm_from_desc_f32(
                sc.d_moe_tmp_down.as_device_ptr(),
                sc.d_moe_desc.as_device_ptr(),
                cpu_ptr,
                moe.ffn_routed_norm.as_device_ptr(),
                sc.d_y_lat.as_device_ptr(),
                if want_q8 { x_q8 } else { 0 },
                dl,
                cfg.rms_eps,
                stream,
            )?;
            want_q8
        }
        GpuHitPlan::Grouped4 { .. } | GpuHitPlan::Grouped8 { .. } => {
            ptx.moe_reduce_routed_norm_batched_f32(
                sc.d_moe_tmp_down.as_device_ptr(),
                sc.d_moe_hit_masks.as_device_ptr(),
                cpu_ptr,
                moe.ffn_routed_norm.as_device_ptr(),
                sc.d_y_lat.as_device_ptr(),
                m,
                cfg.n_expert_used,
                dl,
                cfg.rms_eps,
                stream,
            )?;
            false
        }
    };
    moe.ffn_latent_up.gemm_or_gemv_from_q8_1(
        ptx,
        gemm,
        sc.d_y_lat.as_device_ptr(),
        x_q8,
        y_q8_prequant,
        sc.d_routed_out.as_device_ptr(),
        m,
        stream,
    )?;
    if lora_active {
        if let Some(ref lp) = moe.ffn_latent_up_lora {
            lp.apply_f32(
                ptx,
                sc.d_y_lat.as_device_ptr(),
                sc.d_routed_out.as_device_ptr(),
                sc.d_lora_scales.as_device_ptr(),
                m,
                stream,
            )?;
        }
    }
    ptx.add_inplace_f32(
        sc.d_ffn_out.as_device_ptr(),
        sc.d_routed_out.as_device_ptr(),
        m.saturating_mul(cfg.n_embd),
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_moe_combine_and_write_gpu(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    moe: &GpuLatentMoeWeights,
    wf: &GpuWideResFfn,
    plan: GpuHitPlan,
    has_cpu_miss: bool,
    m: usize,
    lora_active: bool,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    launch_moe_combine_kernels_gpu(
        ptx,
        gemm,
        cfg,
        moe,
        plan,
        has_cpu_miss,
        m,
        lora_active,
        sc,
        stream,
    )?;
    ptx.hc_write_mix(
        sc.d_streams.as_device_ptr(),
        wf.hc_ffn_mix.as_device_ptr(),
        wf.hc_ffn_write.as_device_ptr(),
        sc.d_ffn_out.as_device_ptr(),
        m,
        cfg.n_embd,
        cfg.wide_stream_count,
        stream,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VcacheLayerPromoteMode {
    Standard,
    PrefillHot { min_chunk_hits: usize },
}

#[allow(clippy::too_many_arguments)]
pub(super) fn maybe_promote_vcache_layer(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    pool: Option<&PinnedWorkerPool>,
    vcache: &mut NemoChonkVcache,
    moe: &GpuLatentMoeWeights,
    promote_mode: VcacheLayerPromoteMode,
    step_allows_promote: bool,
    allow_promote_this_layer: bool,
    promote_budget: &mut usize,
    sc: &mut GpuScratch,
    timings: &mut GpuStepTimings,
    stream: &CudaStream,
) -> Result<(), String> {
    if vcache.arena_exclusive() {
        vcache.record_routing_counts(moe.moe_idx, &sc.h_all_eids);
        return Ok(());
    }
    maybe_promote_vcache_layer_impl(
        ptx,
        cfg,
        weights,
        arena,
        None,
        dax,
        pool,
        vcache,
        moe,
        promote_mode,
        step_allows_promote,
        allow_promote_this_layer,
        promote_budget,
        sc,
        timings,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn maybe_promote_vcache_layer_mut(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    pool: Option<&PinnedWorkerPool>,
    vcache: &mut NemoChonkVcache,
    moe: &GpuLatentMoeWeights,
    promote_mode: VcacheLayerPromoteMode,
    step_allows_promote: bool,
    allow_promote_this_layer: bool,
    promote_budget: &mut usize,
    sc: &mut GpuScratch,
    timings: &mut GpuStepTimings,
    stream: &CudaStream,
) -> Result<(), String> {
    maybe_promote_vcache_layer_impl(
        ptx,
        cfg,
        weights,
        None,
        arena,
        dax,
        pool,
        vcache,
        moe,
        promote_mode,
        step_allows_promote,
        allow_promote_this_layer,
        promote_budget,
        sc,
        timings,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn maybe_promote_vcache_layer_impl(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    arena_ro: Option<&NemochonkCpuArena>,
    mut arena_mut: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    pool: Option<&PinnedWorkerPool>,
    vcache: &mut NemoChonkVcache,
    moe: &GpuLatentMoeWeights,
    promote_mode: VcacheLayerPromoteMode,
    step_allows_promote: bool,
    allow_promote_this_layer: bool,
    promote_budget: &mut usize,
    sc: &mut GpuScratch,
    timings: &mut GpuStepTimings,
    stream: &CudaStream,
) -> Result<(), String> {
    if vcache.is_deterministic() || (!step_allows_promote && vcache.is_profile_prewarmed()) {
        vcache.record_routing_counts(moe.moe_idx, &sc.h_all_eids);
        return Ok(());
    }
    let has_backing = arena_ro.is_some() || arena_mut.is_some() || dax.is_some();
    let cur_optane_temp_c = vcache.dax_throttle().last_temp_c();
    let cur_media_all_ok = vcache.dax_throttle().media_all_ok();
    let t_prom = Instant::now();
    let (cmds, _) = match promote_mode {
        VcacheLayerPromoteMode::PrefillHot { min_chunk_hits } => {
            let free_slots = if allow_promote_this_layer && *promote_budget > 0 && has_backing {
                (*promote_budget).min(1)
            } else {
                0
            };
            let n_exp = cfg.n_expert.min(sc.h_chunk_counts.len());
            sc.h_chunk_counts[..n_exp].fill(0);
            for &eid in &sc.h_all_eids {
                if eid < n_exp {
                    sc.h_chunk_counts[eid] = sc.h_chunk_counts[eid].saturating_add(1);
                }
            }
            sc.h_prefill_policy_eids.clear();
            for &eid in &sc.h_all_eids {
                if eid < n_exp
                    && (vcache.lookup_vram_slot(moe.moe_idx, eid).is_some()
                        || (sc.h_chunk_counts[eid] as usize) >= min_chunk_hits)
                {
                    sc.h_prefill_policy_eids.push(eid);
                }
            }
            vcache.record_step_prefill_hot(
                moe.moe_idx,
                &sc.h_all_eids,
                &sc.h_prefill_policy_eids,
                0,
                1,
                cur_optane_temp_c,
                cur_media_all_ok,
                free_slots,
                VCACHE_PREFILL_HOT_DECAY,
                VCACHE_PREFILL_HOT_HYSTERESIS,
            )
        }
        VcacheLayerPromoteMode::Standard => {
            let free_slots = if allow_promote_this_layer && *promote_budget > 0 && has_backing {
                (*promote_budget).min(2)
            } else {
                0
            };
            let (decay, hysteresis) = if vcache.is_profile_prewarmed() {
                (VCACHE_PROFILED_DECAY, VCACHE_PROFILED_HYSTERESIS)
            } else {
                (VCACHE_UNPROFILED_DECAY, VCACHE_UNPROFILED_HYSTERESIS)
            };
            vcache.record_step(
                moe.moe_idx,
                &sc.h_all_eids,
                0,
                1,
                cur_optane_temp_c,
                cur_media_all_ok,
                free_slots,
                decay,
                hysteresis,
            )
        }
    };
    if !has_backing {
        timings.vcache_promote_us = timings
            .vcache_promote_us
            .saturating_add(t_prom.elapsed().as_micros() as u64);
        return Ok(());
    }
    let n_moe = weights.moe_layer_indices.len();
    for cmd in cmds {
        if *promote_budget == 0 {
            break;
        }
        let victim_backup = if vcache.arena_exclusive()
            && dax.is_none()
            && arena_mut.is_some()
            && cmd.victim_il < n_moe
            && cmd.victim_eid < cfg.n_expert
        {
            let v_global_il = weights.moe_layer_indices[cmd.victim_il];
            let v_fe = cfg.expert_feed_forward_length[v_global_il];
            weights
                .vram_experts
                .download_victim_raw_expert(cmd, v_fe, cfg.moe_latent_size, stream)?
        } else {
            None
        };
        let arena_ref = arena_mut.as_deref().or(arena_ro);
        let mut promoted_bytes = if let Some(ar) = arena_ref {
            weights.vram_experts.promote_expert_from_arena(
                ptx,
                ar,
                &weights.moe_layer_indices,
                cmd,
                moe.expert_ff,
                cfg.moe_latent_size,
                &mut sc.h_promote_up,
                &mut sc.h_promote_dn,
                pool,
                stream,
            )?
        } else {
            0
        };
        if promoted_bytes == 0 {
            if let Some(dax_s) = dax {
                promoted_bytes = weights.vram_experts.promote_expert_from_dax(
                    ptx,
                    dax_s,
                    &weights.moe_layer_indices,
                    cmd,
                    moe.expert_ff,
                    cfg.moe_latent_size,
                    &mut sc.h_promote_up,
                    &mut sc.h_promote_dn,
                    stream,
                )?;
            }
        }
        if promoted_bytes > 0 {
            vcache.complete_promotion(cmd);
            weights.vram_experts.sync_vram_table_after_promote(cmd, stream)?;
            if vcache.arena_exclusive()
                && cmd.new_il < n_moe
                && cmd.victim_il < n_moe
                && cmd.victim_eid < cfg.n_expert
            {
                let new_global_il = weights.moe_layer_indices[cmd.new_il];
                let victim_global_il = weights.moe_layer_indices[cmd.victim_il];
                if let Some(ar) = arena_mut.as_deref_mut() {
                    let recycled = if let Some(dax_s) = dax {
                        ar.replace_expert_slot_from_dax(
                            new_global_il,
                            cmd.new_eid,
                            victim_global_il,
                            cmd.victim_eid,
                            dax_s,
                            pool,
                        )?
                    } else if let Some((raw_up, raw_dn)) = victim_backup {
                        let victim_fe = cfg.expert_feed_forward_length[victim_global_il];
                        ar.replace_expert_slot_from_raw(
                            new_global_il,
                            cmd.new_eid,
                            victim_global_il,
                            cmd.victim_eid,
                            &raw_up,
                            &raw_dn,
                            cfg.moe_latent_size,
                            victim_fe,
                            pool,
                        )?
                    } else {
                        false
                    };
                    if recycled {
                        let _ = vcache.mark_zone_a_recycle(
                            cmd.new_il,
                            cmd.new_eid,
                            cmd.victim_il,
                            cmd.victim_eid,
                        );
                    }
                }
            }
            weights
                .vram_experts
                .sync_resident_mask_layer(vcache, cmd.new_il, stream)?;
            if cmd.victim_il < n_moe && cmd.victim_il != cmd.new_il {
                weights
                    .vram_experts
                    .sync_resident_mask_layer(vcache, cmd.victim_il, stream)?;
            }
            *promote_budget = promote_budget.saturating_sub(1);
            timings.vcache_promotes = timings.vcache_promotes.saturating_add(1);
            timings.vcache_promote_bytes = timings
                .vcache_promote_bytes
                .saturating_add(promoted_bytes as u64);
        }
    }
    timings.vcache_promote_us = timings
        .vcache_promote_us
        .saturating_add(t_prom.elapsed().as_micros() as u64);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_mqa_core_attn_bucketed_gpu(
    ptx: &NemoChonkPtx,
    gemm: &GpuGemmCtx<'_>,
    cfg: &NemoChonkConfig,
    w: &GpuMqaDsaWeights,
    slot_pool: &GpuSlotPool,
    mslot: usize,
    mode: GpuBatchMode<'_>,
    m: usize,
    use_sparse: bool,
    bucketed_max_n_kv: usize,
    n_splits: usize,
    x_in: CUdeviceptr,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    if use_sparse {
        ptx.layernorm_f32(
            x_in,
            w.idx_q_norm_w.as_device_ptr(),
            w.idx_q_norm_b.as_device_ptr(),
            sc.d_idx_q_ln.as_device_ptr(),
            m,
            cfg.n_embd,
            cfg.ln_eps,
            stream,
        )?;
        w.idx_attn_q_b.gemm_or_gemv(
            ptx,
            gemm,
            sc.d_idx_q_ln.as_device_ptr(),
            x_q8,
            sc.d_idx_q.as_device_ptr(),
            m,
            stream,
        )?;
        w.idx_proj
            .gemm_or_gemv(ptx, gemm, x_in, x_q8, sc.d_idx_w.as_device_ptr(), m, stream)?;
    }

    match mode {
        GpuBatchMode::SingleSeqPrefill { slot, .. } | GpuBatchMode::SpecVerify { slot, .. } => {
            let k_cache = slot_pool.mqa_k_caches[slot][mslot].as_device_ptr();
            let v_cache = slot_pool.mqa_v_caches[slot][mslot].as_device_ptr();
            let idx_k_cache = slot_pool.mqa_idx_k_caches[slot][mslot].as_device_ptr();
            match slot_pool.kv_quant {
                NemoChonkKvQuant::F16 => {
                    ptx.kv_append_f16(
                        sc.d_k.as_device_ptr(),
                        sc.d_v.as_device_ptr(),
                        k_cache,
                        v_cache,
                        sc.d_pos.as_device_ptr(),
                        m,
                        cfg.head_dim,
                        stream,
                    )?;
                    ptx.kv_append_f16(
                        sc.d_idx_k_ln.as_device_ptr(),
                        0,
                        idx_k_cache,
                        0,
                        sc.d_pos.as_device_ptr(),
                        m,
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
                        m,
                        cfg.head_dim,
                        stream,
                    )?;
                    ptx.kv_append_q8_0(
                        sc.d_idx_k_ln.as_device_ptr(),
                        0,
                        idx_k_cache,
                        0,
                        sc.d_pos.as_device_ptr(),
                        m,
                        cfg.indexer_head_dim,
                        stream,
                    )?;
                }
            }
            let topk_ptr = if use_sparse {
                launch_dsa_score_and_topk_single_gpu(
                    ptx,
                    cfg,
                    slot_pool.kv_quant,
                    sc.d_idx_q.as_device_ptr(),
                    idx_k_cache,
                    sc.d_idx_w.as_device_ptr(),
                    sc.d_pos.as_device_ptr(),
                    m,
                    bucketed_max_n_kv,
                    sc,
                    stream,
                )?;
                sc.d_dsa_topk.as_device_ptr()
            } else {
                0
            };
            match slot_pool.kv_quant {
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
                    m,
                    cfg.n_head,
                    cfg.head_dim,
                    cfg.indexer_top_k,
                    n_splits,
                    stream,
                ),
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
                    m,
                    cfg.n_head,
                    cfg.head_dim,
                    cfg.indexer_top_k,
                    n_splits,
                    stream,
                ),
            }
        }
        GpuBatchMode::MultiSlotDecode { .. } => {
            if cfg.head_dim != 256 {
                return Err(format!(
                    "whole-step MultiSlotDecode requires head_dim=256, got {}",
                    cfg.head_dim
                ));
            }
            let off = (mslot * DECODE_BATCH_MAX * 8) as u64;
            let k_ptrs_d = sc.d_batch_mqa_k_ptrs.as_device_ptr() + off;
            let v_ptrs_d = sc.d_batch_mqa_v_ptrs.as_device_ptr() + off;
            let idx_k_ptrs_d = sc.d_batch_mqa_idx_k_ptrs.as_device_ptr() + off;
            match slot_pool.kv_quant {
                NemoChonkKvQuant::F16 => {
                    ptx.kv_append_f16_batched(
                        sc.d_k.as_device_ptr(),
                        sc.d_v.as_device_ptr(),
                        k_ptrs_d,
                        v_ptrs_d,
                        sc.d_pos.as_device_ptr(),
                        m,
                        cfg.head_dim,
                        stream,
                    )?;
                    ptx.kv_append_f16_batched(
                        sc.d_idx_k_ln.as_device_ptr(),
                        0,
                        idx_k_ptrs_d,
                        0,
                        sc.d_pos.as_device_ptr(),
                        m,
                        cfg.indexer_head_dim,
                        stream,
                    )?;
                }
                NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => {
                    ptx.kv_append_q8_0_batched(
                        sc.d_k.as_device_ptr(),
                        sc.d_v.as_device_ptr(),
                        k_ptrs_d,
                        v_ptrs_d,
                        sc.d_pos.as_device_ptr(),
                        m,
                        cfg.head_dim,
                        stream,
                    )?;
                    ptx.kv_append_q8_0_batched(
                        sc.d_idx_k_ln.as_device_ptr(),
                        0,
                        idx_k_ptrs_d,
                        0,
                        sc.d_pos.as_device_ptr(),
                        m,
                        cfg.indexer_head_dim,
                        stream,
                    )?;
                }
            }
            let topk_ptr = if use_sparse {
                launch_dsa_score_and_topk_batched_gpu(
                    ptx,
                    cfg,
                    slot_pool.kv_quant,
                    sc.d_idx_q.as_device_ptr(),
                    idx_k_ptrs_d,
                    sc.d_idx_w.as_device_ptr(),
                    sc.d_pos.as_device_ptr(),
                    m,
                    bucketed_max_n_kv,
                    sc,
                    stream,
                )?;
                sc.d_dsa_topk.as_device_ptr()
            } else {
                0
            };
            match slot_pool.kv_quant {
                NemoChonkKvQuant::F16 => ptx.mqa_attn_f16_mh8(
                    sc.d_q.as_device_ptr(),
                    0,
                    0,
                    k_ptrs_d,
                    v_ptrs_d,
                    sc.d_pos.as_device_ptr(),
                    topk_ptr,
                    sc.d_mqa_out.as_device_ptr(),
                    sc.d_part_m.as_device_ptr(),
                    sc.d_part_l.as_device_ptr(),
                    sc.d_part_o.as_device_ptr(),
                    m,
                    cfg.n_head,
                    cfg.indexer_top_k,
                    n_splits,
                    stream,
                ),
                NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => ptx.mqa_attn_q8_0_mh8(
                    sc.d_q.as_device_ptr(),
                    0,
                    0,
                    k_ptrs_d,
                    v_ptrs_d,
                    sc.d_pos.as_device_ptr(),
                    topk_ptr,
                    sc.d_mqa_out.as_device_ptr(),
                    sc.d_part_m.as_device_ptr(),
                    sc.d_part_l.as_device_ptr(),
                    sc.d_part_o.as_device_ptr(),
                    m,
                    cfg.n_head,
                    cfg.indexer_top_k,
                    n_splits,
                    stream,
                ),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_whole_step_moe_plan_and_hits_gpu(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    moe: &GpuLatentMoeWeights,
    ws: &NcWholeStepResources,
    m: usize,
    sc: &GpuScratch,
    stream: &CudaStream,
) -> Result<(), String> {
    let dl = cfg.moe_latent_size;
    let fe = moe.expert_ff;
    let top_k = cfg.n_expert_used;
    let soa16 = weights.vram_experts.is_soa16(moe.moe_idx);
    let down_col = weights.vram_experts.is_down_col_major(moe.moe_idx);
    let tbl_ptr = weights
        .vram_experts
        .vram_table_layer_ptr(moe.moe_idx)
        .ok_or_else(|| format!("missing d_vram_table ptr for moe_idx {}", moe.moe_idx))?;
    let up_bytes = *weights
        .vram_experts
        .moe_up_bytes
        .get(moe.moe_idx)
        .ok_or_else(|| format!("missing moe_up_bytes for moe_idx {}", moe.moe_idx))?
        as u64;
    let task_tag = whole_graph_task_tag_for_layer(moe.layer_idx);

    if m == 1 {
        let args = MoePlanPublishM1Args {
            d_moe_ids: sc.d_moe_ids.as_device_ptr(),
            d_moe_weights: sc.d_moe_weights.as_device_ptr(),
            d_z_lat: sc.d_z_lat.as_device_ptr(),
            d_vram_layer_table: tbl_ptr,
            d_moe_desc: sc.d_moe_desc.as_device_ptr(),
            d_has_cpu: ws.d_has_cpu.as_device_ptr(),
            io_z_lat: ws.io.d_io_z_lat(),
            io_miss_eids: ws.io.d_io_miss_eids(),
            io_miss_toks: ws.io.d_io_miss_toks(),
            io_miss_weights: ws.io.d_io_miss_weights(),
            io_n_misses: ws.io.d_io_n_misses(),
            io_ready: ws.io.d_io_ready(),
            io_done: ws.io.d_io_done(),
            up_bytes,
            task_tag,
            top_k,
            n_expert: cfg.n_expert,
            dl,
        };
        ptx.moe_plan_and_publish(&args, stream)?;
        if down_col {
            let (mask_off, _) =
                moe_mid_sparse_alias_layout(top_k, fe, sc.d_moe_mid_q8_1.bytes()).ok_or_else(
                    || {
                        format!(
                            "d_moe_mid_q8_1 ({} B) too small for whole-step M1 sparse alias (top_k={top_k}, fe={fe})",
                            sc.d_moe_mid_q8_1.bytes()
                        )
                    },
                )?;
            let mid_f32 = sc.d_moe_mid_q8_1.as_device_ptr();
            let mid_mask = mid_f32 + mask_off as u64;
            ptx.moe_topk_mxfp4_up_relu2_sparse(
                sc.d_moe_desc.as_device_ptr(),
                sc.d_z_q8_1.as_device_ptr(),
                mid_f32,
                mid_mask,
                top_k,
                fe,
                dl,
                cfg.relu2_tanh_clamp,
                soa16,
                stream,
            )?;
            ptx.moe_topk_mxfp4_col_sparse_down(
                sc.d_moe_desc.as_device_ptr(),
                mid_f32,
                mid_mask,
                sc.d_moe_tmp_down.as_device_ptr(),
                top_k,
                dl,
                fe,
                stream,
            )
        } else {
            ptx.moe_topk_mxfp4_up_relu2_q8(
                sc.d_moe_desc.as_device_ptr(),
                sc.d_z_q8_1.as_device_ptr(),
                sc.d_moe_mid_q8_1.as_device_ptr(),
                top_k,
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
                top_k,
                dl,
                fe,
                soa16,
                stream,
            )
        }
    } else if m <= NC_MOE_GROUP4_MAX {
        let max_descs = m.saturating_mul(top_k);
        let args = MoePlanPublishGrouped4Args {
            d_moe_ids: sc.d_moe_ids.as_device_ptr(),
            d_moe_weights: sc.d_moe_weights.as_device_ptr(),
            d_z_lat: sc.d_z_lat.as_device_ptr(),
            d_vram_layer_table: tbl_ptr,
            d_group4_descs: sc.d_moe_group8_descs.as_device_ptr(),
            d_n_descs: ws.d_n_descs.as_device_ptr(),
            d_hit_masks: sc.d_moe_hit_masks.as_device_ptr(),
            d_has_cpu: ws.d_has_cpu.as_device_ptr(),
            io_z_lat: ws.io.d_io_z_lat(),
            io_miss_eids: ws.io.d_io_miss_eids(),
            io_miss_toks: ws.io.d_io_miss_toks(),
            io_miss_weights: ws.io.d_io_miss_weights(),
            io_n_misses: ws.io.d_io_n_misses(),
            io_ready: ws.io.d_io_ready(),
            io_done: ws.io.d_io_done(),
            up_bytes,
            task_tag,
            m,
            top_k,
            n_expert: cfg.n_expert,
            dl,
        };
        ptx.moe_plan_and_publish_grouped4(&args, stream)?;
        if down_col {
            let (mask_off, _) =
                moe_mid_sparse_alias_layout(max_descs, fe, sc.d_moe_mid_q8_1.bytes()).ok_or_else(
                    || {
                        format!(
                            "d_moe_mid_q8_1 ({} B) too small for whole-step Grouped4 sparse alias (max_descs={max_descs}, fe={fe})",
                            sc.d_moe_mid_q8_1.bytes()
                        )
                    },
                )?;
            let mid_f32 = sc.d_moe_mid_q8_1.as_device_ptr();
            let mid_mask = mid_f32 + mask_off as u64;
            ptx.moe_grouped4_mxfp4_up_relu2_sparse_devcount(
                sc.d_moe_group8_descs.as_device_ptr(),
                sc.d_z_q8_1.as_device_ptr(),
                mid_f32,
                mid_mask,
                ws.d_n_descs.as_device_ptr(),
                max_descs,
                fe,
                dl,
                cfg.relu2_tanh_clamp,
                soa16,
                stream,
            )?;
            ptx.moe_grouped4_mxfp4_col_sparse_down_devcount(
                sc.d_moe_group8_descs.as_device_ptr(),
                mid_f32,
                mid_mask,
                sc.d_moe_tmp_down.as_device_ptr(),
                ws.d_n_descs.as_device_ptr(),
                max_descs,
                top_k,
                dl,
                fe,
                stream,
            )
        } else {
            ptx.moe_grouped4_mxfp4_up_relu2_q8_devcount(
                sc.d_moe_group8_descs.as_device_ptr(),
                sc.d_z_q8_1.as_device_ptr(),
                sc.d_moe_mid_q8_1.as_device_ptr(),
                ws.d_n_descs.as_device_ptr(),
                max_descs,
                fe,
                dl,
                cfg.relu2_tanh_clamp,
                soa16,
                stream,
            )?;
            ptx.moe_grouped4_mxfp4_down_det_devcount(
                sc.d_moe_group8_descs.as_device_ptr(),
                sc.d_moe_mid_q8_1.as_device_ptr(),
                sc.d_moe_tmp_down.as_device_ptr(),
                ws.d_n_descs.as_device_ptr(),
                max_descs,
                top_k,
                dl,
                fe,
                soa16,
                stream,
            )
        }
    } else {
        let max_descs = m.saturating_mul(top_k);
        let args = MoePlanPublishGrouped8Args {
            d_moe_ids: sc.d_moe_ids.as_device_ptr(),
            d_moe_weights: sc.d_moe_weights.as_device_ptr(),
            d_z_lat: sc.d_z_lat.as_device_ptr(),
            d_vram_layer_table: tbl_ptr,
            d_group8_descs: sc.d_moe_group8_descs.as_device_ptr(),
            d_n_descs: ws.d_n_descs.as_device_ptr(),
            d_hit_masks: sc.d_moe_hit_masks.as_device_ptr(),
            d_has_cpu: ws.d_has_cpu.as_device_ptr(),
            io_z_lat: ws.io.d_io_z_lat(),
            io_miss_eids: ws.io.d_io_miss_eids(),
            io_miss_toks: ws.io.d_io_miss_toks(),
            io_miss_weights: ws.io.d_io_miss_weights(),
            io_n_misses: ws.io.d_io_n_misses(),
            io_ready: ws.io.d_io_ready(),
            io_done: ws.io.d_io_done(),
            up_bytes,
            task_tag,
            m,
            top_k,
            n_expert: cfg.n_expert,
            dl,
        };
        ptx.moe_plan_and_publish_grouped8(&args, stream)?;
        if down_col {
            let (mask_off, _) =
                moe_mid_sparse_alias_layout(max_descs, fe, sc.d_moe_mid_q8_1.bytes()).ok_or_else(
                    || {
                        format!(
                            "d_moe_mid_q8_1 ({} B) too small for whole-step Grouped8 sparse alias (max_descs={max_descs}, fe={fe})",
                            sc.d_moe_mid_q8_1.bytes()
                        )
                    },
                )?;
            let mid_f32 = sc.d_moe_mid_q8_1.as_device_ptr();
            let mid_mask = mid_f32 + mask_off as u64;
            ptx.moe_grouped8_mxfp4_up_relu2_sparse_devcount(
                sc.d_moe_group8_descs.as_device_ptr(),
                sc.d_z_q8_1.as_device_ptr(),
                mid_f32,
                mid_mask,
                ws.d_n_descs.as_device_ptr(),
                max_descs,
                fe,
                dl,
                cfg.relu2_tanh_clamp,
                soa16,
                stream,
            )?;
            ptx.moe_grouped8_mxfp4_col_sparse_down_devcount(
                sc.d_moe_group8_descs.as_device_ptr(),
                mid_f32,
                mid_mask,
                sc.d_moe_tmp_down.as_device_ptr(),
                ws.d_n_descs.as_device_ptr(),
                max_descs,
                top_k,
                dl,
                fe,
                stream,
            )
        } else {
            ptx.moe_grouped8_mxfp4_up_relu2_q8_devcount(
                sc.d_moe_group8_descs.as_device_ptr(),
                sc.d_z_q8_1.as_device_ptr(),
                sc.d_moe_mid_q8_1.as_device_ptr(),
                ws.d_n_descs.as_device_ptr(),
                max_descs,
                fe,
                dl,
                cfg.relu2_tanh_clamp,
                soa16,
                stream,
            )?;
            ptx.moe_grouped8_mxfp4_down_det_devcount(
                sc.d_moe_group8_descs.as_device_ptr(),
                sc.d_moe_mid_q8_1.as_device_ptr(),
                sc.d_moe_tmp_down.as_device_ptr(),
                ws.d_n_descs.as_device_ptr(),
                max_descs,
                top_k,
                dl,
                fe,
                soa16,
                stream,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn maybe_promote_vcache_after_whole_step(
    ptx: &NemoChonkPtx,
    cfg: &NemoChonkConfig,
    weights: &GpuModelWeights,
    mut arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    pool: Option<&PinnedWorkerPool>,
    vcache: &mut NemoChonkVcache,
    ws: &NcWholeStepResources,
    max_swaps_per_step: usize,
    sc: &mut GpuScratch,
    timings: &mut GpuStepTimings,
    stream: &CudaStream,
) -> Result<(), String> {
    if max_swaps_per_step == 0 || vcache.is_deterministic() || ws.step_miss_log.is_empty() {
        return Ok(());
    }
    let n_trunk_moe = ws.n_trunk_moe.max(1);
    let promote_start = sc.vcache_promote_cursor % n_trunk_moe;
    let mut promote_budget = max_swaps_per_step;
    for layer in &weights.layers {
        let GpuFfnWeights::LatentMoE(moe) = &layer.ffn else {
            continue;
        };
        sc.h_all_eids.clear();
        for &(m_idx, eid) in &ws.step_miss_log {
            if m_idx == moe.moe_idx {
                sc.h_all_eids.push(eid);
            }
        }
        if sc.h_all_eids.is_empty() {
            continue;
        }
        let layer_turn = (moe.moe_idx + n_trunk_moe - promote_start) % n_trunk_moe
            < max_swaps_per_step.max(1);
        maybe_promote_vcache_layer_mut(
            ptx,
            cfg,
            weights,
            arena.as_deref_mut(),
            dax,
            pool,
            vcache,
            moe,
            VcacheLayerPromoteMode::Standard,
            true,
            layer_turn,
            &mut promote_budget,
            sc,
            timings,
            stream,
        )?;
        if promote_budget == 0 {
            break;
        }
    }
    sc.vcache_promote_cursor = sc
        .vcache_promote_cursor
        .wrapping_add(max_swaps_per_step.max(1));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_whole_step_graph_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    mut arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &GpuSlotPool,
    spec_snapshots: Option<&GpuSpecSnapshots>,
    sc: &mut GpuScratch,
    graphs: &mut NemoChonkDecodeGraphs,
    ws: &mut NcWholeStepResources,
    pool: Option<&PinnedWorkerPool>,
    mode: GpuBatchMode<'_>,
    m: usize,
    lora_active: bool,
    engram_active: bool,
    readout: GpuLogitReadout<'_>,
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    timings: &mut GpuStepTimings,
    stream: &CudaStream,
) -> Result<(), String> {
    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count;
    let dl = cfg.moe_latent_size;
    let top_k = cfg.n_expert_used;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let gemm = sc.gemm_ctx(cublas);

    let (slot_tag, snap_cnt, max_n_kv) = match mode {
        GpuBatchMode::SingleSeqPrefill { slot, start_pos } => {
            (slot as u16, 0u16, start_pos + m)
        }
        GpuBatchMode::SpecVerify { slot, start_pos } => {
            let ns = spec_snapshots.map_or(0, |s| m.min(s.sets.len()));
            (slot as u16, ns as u16, start_pos + m)
        }
        GpuBatchMode::MultiSlotDecode { positions, .. } => {
            let max_p = positions.iter().copied().max().unwrap_or(0).max(0) as usize;
            (GRAPH_MULTI_SLOT_TAG, 0u16, max_p + 1)
        }
    };
    let (kv_bucket, use_sparse, bucketed_max_n_kv, n_splits) =
        kv_bucket_for_max_n_kv(max_n_kv, cfg.indexer_top_k, slot_pool.max_context);
    let step_cache_prior = !vcache.is_deterministic()
        && vcache.allow_optane_dax()
        && weights.vram_experts.d_resident_masks.is_some()
        && vcache.cache_prior_decision().cache_prior_active;
    let engram_graph_active = engram_active && weights.engram_graft.is_some();
    let key = WholeStepGraphKey {
        m: m as u16,
        slot_tag,
        kv_bucket,
        snap_cnt,
        lora_active: u8::from(lora_active),
        cache_prior_active: u8::from(step_cache_prior),
        engram_active: u8::from(engram_graph_active),
    };

    let t_step = Instant::now();
    ws.io.reset_for_step();
    {
        let ws_ref: &NcWholeStepResources = &*ws;
        let sc_ref: &GpuScratch = &*sc;
        let vcache_ref: &NemoChonkVcache = &*vcache;
        graphs.run_or_capture_whole(key, stream, |s| {
            ptx.embed_broadcast_streams(
                sc_ref.d_emb.as_device_ptr(),
                sc_ref.d_streams.as_device_ptr(),
                m,
                d,
                s_cnt,
                s,
            )?;

            for layer in &weights.layers {
                let il = layer.layer_idx;
                if il == 1 && engram_graph_active {
                    if let Some(ref graft) = weights.engram_graft {
                        launch_layer1_engram_graft_gpu(ptx, &gemm, cfg, graft, m, sc_ref, s)?;
                    }
                }
                let has_shortcut = match (&layer.ffn, &layer.hc_moe_read) {
                    (GpuFfnWeights::LatentMoE(moe), Some(hc_moe_read)) => {
                        if let Some(pre_norm) = &moe.ffn_pre_exp_norm {
                            let want_q8 = m < 16
                                && d % 32 == 0
                                && (moe.ffn_latent_down.uses_q8_1_act()
                                    || moe.ffn_gate_inp.uses_q8_1_act());
                            let cp = if step_cache_prior {
                                layer_cache_prior(vcache_ref, weights, moe, false)
                            } else {
                                None
                            };
                            ptx.hc_read_rmsnorm(
                                sc_ref.d_streams.as_device_ptr(),
                                hc_moe_read.as_device_ptr(),
                                pre_norm.as_device_ptr(),
                                sc_ref.d_shortcut.as_device_ptr(),
                                if want_q8 { x_q8 } else { 0 },
                                m,
                                d,
                                s_cnt,
                                cfg.rms_eps,
                                s,
                            )?;
                            launch_moe_route_and_z_gpu_with_cache_prior(
                                ptx,
                                &gemm,
                                cfg,
                                moe,
                                sc_ref.d_shortcut.as_device_ptr(),
                                want_q8,
                                m,
                                cp,
                                sc_ref,
                                s,
                            )?;
                            launch_whole_step_moe_plan_and_hits_gpu(
                                ptx, cfg, weights, moe, ws_ref, m, sc_ref, s,
                            )?;
                            true
                        } else {
                            false
                        }
                    }
                    _ => false,
                };

                match &layer.mixer {
                    GpuMixerWeights::Gdp(g) => {
                        let gslot = slot_pool
                            .gdp_layer_slot
                            .get(il)
                            .and_then(|x| *x)
                            .ok_or_else(|| format!("missing GPU GDP slot for blk.{il}"))?;
                        let want_q8 = m < 16 && d % 32 == 0 && gdp_has_q8_proj(g);
                        ptx.hc_read_rmsnorm(
                            sc_ref.d_streams.as_device_ptr(),
                            layer.hc_attn_read.as_device_ptr(),
                            layer.attn_norm.as_device_ptr(),
                            sc_ref.d_cur.as_device_ptr(),
                            if want_q8 { x_q8 } else { 0 },
                            m,
                            d,
                            s_cnt,
                            cfg.rms_eps,
                            s,
                        )?;
                        run_gdp_mixer_batch_gpu(
                            ptx,
                            &gemm,
                            cfg,
                            g,
                            slot_pool,
                            gslot,
                            mode,
                            m,
                            spec_snapshots,
                            sc_ref.d_cur.as_device_ptr(),
                            want_q8,
                            sc_ref.d_mixer_out.as_device_ptr(),
                            lora_active,
                            sc_ref,
                            s,
                        )?;
                        ptx.hc_write_mix(
                            sc_ref.d_streams.as_device_ptr(),
                            layer.hc_attn_mix.as_device_ptr(),
                            layer.hc_attn_write.as_device_ptr(),
                            sc_ref.d_mixer_out.as_device_ptr(),
                            m,
                            d,
                            s_cnt,
                            s,
                        )?;
                        launch_layer_ffn_prefix_gpu(
                            ptx,
                            &gemm,
                            cfg,
                            layer,
                            m,
                            lora_active,
                            sc_ref,
                            s,
                        )?;
                        if !matches!(layer.ffn, GpuFfnWeights::LatentMoE(_)) {
                            launch_layer_ortho_proj_gpu(weights, il, m, sc_ref, s)?;
                        }
                    }
                    GpuMixerWeights::MqaDsa(mqa) => {
                        let mslot = slot_pool
                            .mqa_layer_slot
                            .get(il)
                            .and_then(|x| *x)
                            .ok_or_else(|| format!("missing GPU MQA slot for blk.{il}"))?;
                        let want_q8 = m < 16 && d % 32 == 0 && mqa_has_q8_proj(mqa);
                        ptx.hc_read_rmsnorm(
                            sc_ref.d_streams.as_device_ptr(),
                            layer.hc_attn_read.as_device_ptr(),
                            layer.attn_norm.as_device_ptr(),
                            sc_ref.d_cur.as_device_ptr(),
                            if want_q8 { x_q8 } else { 0 },
                            m,
                            d,
                            s_cnt,
                            cfg.rms_eps,
                            s,
                        )?;
                        run_mqa_pre_attn_gpu(
                            ptx,
                            &gemm,
                            cfg,
                            mqa,
                            m,
                            sc_ref.d_cur.as_device_ptr(),
                            want_q8,
                            sc_ref,
                            s,
                        )?;
                        run_mqa_core_attn_bucketed_gpu(
                            ptx,
                            &gemm,
                            cfg,
                            mqa,
                            slot_pool,
                            mslot,
                            mode,
                            m,
                            use_sparse,
                            bucketed_max_n_kv,
                            n_splits,
                            sc_ref.d_cur.as_device_ptr(),
                            sc_ref,
                            s,
                        )?;
                        mqa.attn_output.gemm_or_gemv(
                            ptx,
                            &gemm,
                            sc_ref.d_mqa_out.as_device_ptr(),
                            x_q8,
                            sc_ref.d_mixer_out.as_device_ptr(),
                            m,
                            s,
                        )?;
                        if lora_active {
                            if let Some(ref lp) = mqa.attn_output_lora {
                                lp.apply_f32(
                                    ptx,
                                    sc_ref.d_mqa_out.as_device_ptr(),
                                    sc_ref.d_mixer_out.as_device_ptr(),
                                    sc_ref.d_lora_scales.as_device_ptr(),
                                    m,
                                    s,
                                )?;
                            }
                        }
                        ptx.hc_write_mix(
                            sc_ref.d_streams.as_device_ptr(),
                            layer.hc_attn_mix.as_device_ptr(),
                            layer.hc_attn_write.as_device_ptr(),
                            sc_ref.d_mixer_out.as_device_ptr(),
                            m,
                            d,
                            s_cnt,
                            s,
                        )?;
                        launch_layer_ffn_prefix_gpu(
                            ptx,
                            &gemm,
                            cfg,
                            layer,
                            m,
                            lora_active,
                            sc_ref,
                            s,
                        )?;
                        if !matches!(layer.ffn, GpuFfnWeights::LatentMoE(_)) {
                            launch_layer_ortho_proj_gpu(weights, il, m, sc_ref, s)?;
                        }
                    }
                }

                if let GpuFfnWeights::LatentMoE(moe) = &layer.ffn {
                    let wf = layer
                        .hc_ffn
                        .as_ref()
                        .ok_or_else(|| format!("missing hc_ffn on MoE blk.{il}"))?;
                    if !has_shortcut {
                        let cp = if step_cache_prior {
                            layer_cache_prior(vcache_ref, weights, moe, false)
                        } else {
                            None
                        };
                        launch_moe_route_and_z_gpu_with_cache_prior(
                            ptx,
                            &gemm,
                            cfg,
                            moe,
                            sc_ref.d_cur.as_device_ptr(),
                            false,
                            m,
                            cp,
                            sc_ref,
                            s,
                        )?;
                        launch_whole_step_moe_plan_and_hits_gpu(
                            ptx, cfg, weights, moe, ws_ref, m, sc_ref, s,
                        )?;
                    }

                    s.wait_value64_geq(ws_ref.io.d_io_done(), 1, true)?;

                    let y_q8_prequant = if m == 1 {
                        let want_q8 = dl % 32 == 0 && moe.ffn_latent_up.uses_q8_1_act();
                        ptx.moe_reduce_routed_norm_from_mapped_desc_guarded_f32(
                            sc_ref.d_moe_tmp_down.as_device_ptr(),
                            sc_ref.d_moe_desc.as_device_ptr(),
                            ws_ref.io.d_io_y_lat(),
                            ws_ref.d_has_cpu.as_device_ptr(),
                            moe.ffn_routed_norm.as_device_ptr(),
                            sc_ref.d_y_lat.as_device_ptr(),
                            if want_q8 { x_q8 } else { 0 },
                            dl,
                            cfg.rms_eps,
                            s,
                        )?;
                        want_q8
                    } else {
                        ptx.moe_reduce_routed_norm_from_mapped_guarded_f32(
                            sc_ref.d_moe_tmp_down.as_device_ptr(),
                            sc_ref.d_moe_hit_masks.as_device_ptr(),
                            ws_ref.io.d_io_y_lat(),
                            ws_ref.d_has_cpu.as_device_ptr(),
                            moe.ffn_routed_norm.as_device_ptr(),
                            sc_ref.d_y_lat.as_device_ptr(),
                            m,
                            top_k,
                            dl,
                            cfg.rms_eps,
                            s,
                        )?;
                        false
                    };
                    moe.ffn_latent_up.gemm_or_gemv_from_q8_1(
                        ptx,
                        &gemm,
                        sc_ref.d_y_lat.as_device_ptr(),
                        x_q8,
                        y_q8_prequant,
                        sc_ref.d_routed_out.as_device_ptr(),
                        m,
                        s,
                    )?;
                    if lora_active {
                        if let Some(ref lp) = moe.ffn_latent_up_lora {
                            lp.apply_f32(
                                ptx,
                                sc_ref.d_y_lat.as_device_ptr(),
                                sc_ref.d_routed_out.as_device_ptr(),
                                sc_ref.d_lora_scales.as_device_ptr(),
                                m,
                                s,
                            )?;
                        }
                    }
                    ptx.add_inplace_f32(
                        sc_ref.d_ffn_out.as_device_ptr(),
                        sc_ref.d_routed_out.as_device_ptr(),
                        m.saturating_mul(d),
                        s,
                    )?;
                    ptx.hc_write_mix(
                        sc_ref.d_streams.as_device_ptr(),
                        wf.hc_ffn_mix.as_device_ptr(),
                        wf.hc_ffn_write.as_device_ptr(),
                        sc_ref.d_ffn_out.as_device_ptr(),
                        m,
                        d,
                        s_cnt,
                        s,
                    )?;
                    launch_layer_ortho_proj_gpu(weights, il, m, sc_ref, s)?;
                }
            }

            let want_q8 = m < 16 && d % 32 == 0 && weights.output.uses_q8_1_act();
            if want_q8 {
                ptx.hc_head_read_rmsnorm_q8_1(
                    sc_ref.d_streams.as_device_ptr(),
                    weights.hc_head_read.as_device_ptr(),
                    weights.output_norm.as_device_ptr(),
                    sc_ref.d_h_final.as_device_ptr(),
                    x_q8,
                    m,
                    d,
                    s_cnt,
                    cfg.rms_eps,
                    s,
                )?;
                weights.output.gemv_from_q8_1(
                    ptx,
                    sc_ref.d_h_final.as_device_ptr(),
                    x_q8,
                    sc_ref.d_logits.as_device_ptr(),
                    m,
                    s,
                )?;
            } else {
                ptx.hc_head_read_rmsnorm(
                    sc_ref.d_streams.as_device_ptr(),
                    weights.hc_head_read.as_device_ptr(),
                    weights.output_norm.as_device_ptr(),
                    sc_ref.d_h_final.as_device_ptr(),
                    m,
                    d,
                    s_cnt,
                    cfg.rms_eps,
                    s,
                )?;
                weights.output.gemm_or_gemv(
                    ptx,
                    &gemm,
                    sc_ref.d_h_final.as_device_ptr(),
                    x_q8,
                    sc_ref.d_logits.as_device_ptr(),
                    m,
                    s,
                )?;
            }
            s.write_value64(ws_ref.io.d_io_step_done(), 1)
        })?;
    }

    ws.step_done_event.record(stream)?;
    run_whole_step_poll_loop(
        ptx,
        weights,
        ws,
        cfg,
        arena.as_deref(),
        dax,
        pool,
        m,
        precision,
        timings,
        stream,
    )?;
    sc.d_h_final
        .download_at_async(0, &mut sc.h_h_final[..m * d], stream)?;
    match readout {
        GpuLogitReadout::Full => {
            sc.d_logits
                .download_at_async(0, &mut sc.h_logits[..m * cfg.vocab_size], stream)?;
        }
        GpuLogitReadout::GreedyArgmax => {
            sc.run_greedy_argmax(ptx, m, cfg.vocab_size, stream)?;
        }
        GpuLogitReadout::CompactWithZ { inv_temps, top_k } => {
            sc.run_compact_logits_z(ptx, m, cfg.vocab_size, inv_temps, top_k, stream)?;
        }
        GpuLogitReadout::Hist1024 {
            inv_temps,
            top_ps,
            top_ks,
        } => {
            sc.run_hist1024_logits(ptx, m, cfg.vocab_size, inv_temps, top_ps, top_ks, stream)?;
        }
    }
    stream.synchronize()?;

    let total_us = t_step.elapsed().as_micros() as u64;
    timings.gpu_trunk_us = timings
        .gpu_trunk_us
        .saturating_add(total_us.saturating_sub(timings.cpu_moe_us));

    maybe_promote_vcache_after_whole_step(
        ptx,
        cfg,
        weights,
        arena.as_deref_mut(),
        dax,
        pool,
        vcache,
        ws,
        max_swaps_per_step,
        sc,
        timings,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_token_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    pool: Option<&PinnedWorkerPool>,
    token_id: u32,
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    collect_checkpoints: bool,
    stream: &CudaStream,
) -> Result<GpuStepTrace, String> {
    forward_token_gpu_with_lora(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        slot,
        sc,
        cpu_work,
        graphs,
        None,
        pool,
        token_id,
        0.0,
        precision,
        max_swaps_per_step,
        collect_checkpoints,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_token_gpu_with_lora(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    whole_step: Option<&mut NcWholeStepResources>,
    pool: Option<&PinnedWorkerPool>,
    token_id: u32,
    lora_scale: f32,
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    collect_checkpoints: bool,
    stream: &CudaStream,
) -> Result<GpuStepTrace, String> {
    forward_token_gpu_with_adapters(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        slot,
        sc,
        cpu_work,
        graphs,
        whole_step,
        pool,
        token_id,
        lora_scale,
        0.0,
        precision,
        max_swaps_per_step,
        collect_checkpoints,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_token_gpu_with_adapters(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    whole_step: Option<&mut NcWholeStepResources>,
    pool: Option<&PinnedWorkerPool>,
    token_id: u32,
    lora_scale: f32,
    proj_scale: f32,
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    collect_checkpoints: bool,
    stream: &CudaStream,
) -> Result<GpuStepTrace, String> {
    forward_token_gpu_with_adapters_ext(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        slot,
        sc,
        cpu_work,
        graphs,
        whole_step,
        pool,
        token_id,
        lora_scale,
        proj_scale,
        0.0,
        false,
        GpuLogitReadout::Full,
        precision,
        max_swaps_per_step,
        collect_checkpoints,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_token_gpu_with_adapters_ext(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    mut arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    whole_step: Option<&mut NcWholeStepResources>,
    pool: Option<&PinnedWorkerPool>,
    token_id: u32,
    lora_scale: f32,
    proj_scale: f32,
    steer_scale: f32,
    engram_active: bool,
    readout: GpuLogitReadout<'_>,
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    collect_checkpoints: bool,
    stream: &CudaStream,
) -> Result<GpuStepTrace, String> {
    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count;
    let dl = cfg.moe_latent_size;
    let tok = token_id as usize;
    if tok >= cfg.vocab_size {
        return Err(format!(
            "forward_token_gpu token_id {tok} >= vocab_size {}",
            cfg.vocab_size
        ));
    }
    if slot >= slot_pool.max_slots {
        return Err(format!(
            "forward_token_gpu slot {slot} >= max_slots {}",
            slot_pool.max_slots
        ));
    }
    let pos = slot_pool.seq_len[slot];
    if pos >= slot_pool.max_context {
        return Err(format!(
            "forward_token_gpu seq_len {} >= max_context {}",
            pos, slot_pool.max_context
        ));
    }

    let mut timings = GpuStepTimings::default();
    let mut checkpoints = BTreeMap::new();
    let mut moe_topk = BTreeMap::new();
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let gemm = sc.gemm_ctx(cublas);
    let can_graph =
        !collect_checkpoints && graphs.is_enabled() && slot < GRAPH_MULTI_SLOT_TAG as usize;
    let lora_active = sc.prepare_lora_scales(&[lora_scale], weights.lora_pair_count > 0, stream)?;
    let _proj_active = sc.prepare_proj_scales(
        &[proj_scale],
        1,
        weights.ortho_proj_active_layers > 0,
        stream,
    )?;
    let _steer_active = sc.prepare_steer_scales(
        &[steer_scale],
        1,
        weights.router_steer_active_layers > 0,
        stream,
    )?;
    let lora_active_u8 = u8::from(lora_active);

    token_embd.dequant_row(tok, &mut sc.h_emb[..d])?;
    sc.d_emb.upload_at_async(0, &sc.h_emb[..d], stream)?;
    sc.h_pos[0] = pos as i32;
    sc.h_tok_offsets[0] = 0;
    sc.h_tok_counts[0] = 1;
    sc.d_pos.upload_at_async(0, &sc.h_pos[..1], stream)?;
    sc.d_tok_offsets
        .upload_at_async(0, &sc.h_tok_offsets[..1], stream)?;
    sc.d_tok_counts
        .upload_at_async(0, &sc.h_tok_counts[..1], stream)?;

    let mode = GpuBatchMode::SingleSeqPrefill {
        slot,
        start_pos: pos,
    };

    if can_graph && weights.vram_experts.d_vram_table.is_some() {
        if let Some(ws) = whole_step {
            if ws.enabled {
                run_whole_step_graph_gpu(
                    ptx,
                    cublas,
                    weights,
                    arena,
                    dax,
                    vcache,
                    slot_pool,
                    None,
                    sc,
                    graphs,
                    ws,
                    pool,
                    mode,
                    1,
                    lora_active,
                    engram_active,
                    readout,
                    precision,
                    max_swaps_per_step,
                    &mut timings,
                    stream,
                )?;
                slot_pool.last_h_final[slot].copy_from_slice(&sc.h_h_final[..d]);
                slot_pool.seq_len[slot] += 1;
                let (logits, compact_wires, argmax_ids) = match readout {
                    GpuLogitReadout::Full => {
                        (sc.h_logits[..cfg.vocab_size].to_vec(), Vec::new(), Vec::new())
                    }
                    GpuLogitReadout::GreedyArgmax => (
                        Vec::new(),
                        Vec::new(),
                        collect_greedy_argmax_ids(&sc.h_sample_idx[..1], cfg.vocab_size)?,
                    ),
                    GpuLogitReadout::CompactWithZ { .. } => {
                        (Vec::new(), sc.h_compact_out[..1].to_vec(), Vec::new())
                    }
                    GpuLogitReadout::Hist1024 { .. } => (Vec::new(), Vec::new(), Vec::new()),
                };
                return Ok(GpuStepTrace {
                    h_final: sc.h_h_final[..d].to_vec(),
                    logits,
                    compact_wires,
                    argmax_ids,
                    checkpoints,
                    moe_topk,
                    timings,
                });
            }
        }
    }

    ptx.embed_broadcast_streams(
        sc.d_emb.as_device_ptr(),
        sc.d_streams.as_device_ptr(),
        1,
        d,
        s_cnt,
        stream,
    )?;
    let n_trunk_moe = weights
        .layers
        .iter()
        .filter(|l| matches!(l.ffn, GpuFfnWeights::LatentMoE(_)))
        .count()
        .max(1);
    let promote_start = sc.vcache_promote_cursor % n_trunk_moe;
    let mut promote_budget = if collect_checkpoints {
        0
    } else {
        max_swaps_per_step
    };
    let step_allows_promote = promote_budget > 0;

    for layer in &weights.layers {
        let il = layer.layer_idx;
        if il == 1 && engram_active {
            if let Some(ref graft) = weights.engram_graft {
                launch_layer1_engram_graft_gpu(ptx, &gemm, cfg, graft, 1, sc, stream)?;
            }
        }

        let joined_shortcut: Option<(GpuHitPlan, bool)> = {
            let shortcut_state = if let (GpuFfnWeights::LatentMoE(moe), Some(hc_moe_read)) =
                (&layer.ffn, &layer.hc_moe_read)
            {
                if let Some(pre_norm) = &moe.ffn_pre_exp_norm {
                    let t_route = Instant::now();
                    let want_q8 = d % 32 == 0
                        && (moe.ffn_latent_down.uses_q8_1_act()
                            || moe.ffn_gate_inp.uses_q8_1_act());
                    let layer_cp = layer_cache_prior(vcache, weights, moe, false);
                    run_maybe_graphed(
                        graphs,
                        can_graph,
                        GraphSegmentKey::TrunkPreRoute {
                            layer_idx: il as u16,
                            m: 1,
                            cache_prior: u8::from(layer_cp.is_some()),
                        },
                        stream,
                        |s| {
                            ptx.hc_read_rmsnorm(
                                sc.d_streams.as_device_ptr(),
                                hc_moe_read.as_device_ptr(),
                                pre_norm.as_device_ptr(),
                                sc.d_shortcut.as_device_ptr(),
                                if want_q8 { x_q8 } else { 0 },
                                1,
                                d,
                                s_cnt,
                                cfg.rms_eps,
                                s,
                            )?;
                            launch_moe_route_and_z_gpu_with_cache_prior(
                                ptx,
                                &gemm,
                                cfg,
                                moe,
                                sc.d_shortcut.as_device_ptr(),
                                want_q8,
                                1,
                                layer_cp,
                                sc,
                                s,
                            )
                        },
                    )?;
                    let prep = download_and_plan_moe_batch(
                        cfg,
                        weights,
                        vcache,
                        moe,
                        1,
                        sc,
                        &mut cpu_work.h_z_lat,
                        collect_checkpoints,
                        stream,
                    )?;
                    timings.gpu_trunk_us = timings
                        .gpu_trunk_us
                        .saturating_add(t_route.elapsed().as_micros() as u64);
                    if let GpuHitPlan::M1(desc) = prep.gpu_plan {
                        timings.vram_hits = timings.vram_hits.saturating_add(desc.n_hits as u64);
                    }
                    if collect_checkpoints {
                        moe_topk.insert(il, prep.first_tok_selected);
                    }
                    let cpu_flight = InFlightCpuMoe::spawn(
                        cpu_work.async_runner.as_mut(),
                        arena.as_deref(),
                        dax,
                        pool,
                        il,
                        1,
                        dl,
                        &cpu_work.h_z_lat,
                        &sc.h_cpu_miss_m1,
                        &sc.h_cpu_miss_routes,
                        precision,
                        cfg.relu2_tanh_clamp,
                    )?;
                    let t_gmoe = Instant::now();
                    launch_gpu_moe_hits(ptx, cfg, weights, moe, prep.gpu_plan, 1, sc, stream)?;
                    timings.gpu_moe_us = timings
                        .gpu_moe_us
                        .saturating_add(t_gmoe.elapsed().as_micros() as u64);
                    Some((prep.gpu_plan, cpu_flight))
                } else {
                    None
                }
            } else {
                None
            };

            let t_mix = Instant::now();
            match &layer.mixer {
                GpuMixerWeights::Gdp(g) => {
                    let gslot = slot_pool
                        .gdp_layer_slot
                        .get(il)
                        .and_then(|x| *x)
                        .ok_or_else(|| format!("missing GPU GDP slot for blk.{il}"))?;
                    let want_q8 = d % 32 == 0 && gdp_has_q8_proj(g);
                    run_maybe_graphed(
                        graphs,
                        can_graph,
                        GraphSegmentKey::GdpMixerAndFfn {
                            slot: slot as u16,
                            layer_idx: il as u16,
                            m: 1,
                            snap_cnt: 0,
                            lora_active: lora_active_u8,
                        },
                        stream,
                        |s| {
                            ptx.hc_read_rmsnorm(
                                sc.d_streams.as_device_ptr(),
                                layer.hc_attn_read.as_device_ptr(),
                                layer.attn_norm.as_device_ptr(),
                                sc.d_cur.as_device_ptr(),
                                if want_q8 { x_q8 } else { 0 },
                                1,
                                d,
                                s_cnt,
                                cfg.rms_eps,
                                s,
                            )?;
                            run_gdp_mixer_batch_gpu(
                                ptx,
                                &gemm,
                                cfg,
                                g,
                                slot_pool,
                                gslot,
                                mode,
                                1,
                                None,
                                sc.d_cur.as_device_ptr(),
                                want_q8,
                                sc.d_mixer_out.as_device_ptr(),
                                lora_active,
                                sc,
                                s,
                            )?;
                            ptx.hc_write_mix(
                                sc.d_streams.as_device_ptr(),
                                layer.hc_attn_mix.as_device_ptr(),
                                layer.hc_attn_write.as_device_ptr(),
                                sc.d_mixer_out.as_device_ptr(),
                                1,
                                d,
                                s_cnt,
                                s,
                            )?;
                            launch_layer_ffn_prefix_gpu(ptx, &gemm, cfg, layer, 1, lora_active, sc, s)?;
                            if !matches!(layer.ffn, GpuFfnWeights::LatentMoE(_)) {
                                launch_layer_ortho_proj_gpu(weights, il, 1, sc, s)?;
                            }
                            Ok(())
                        },
                    )?;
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
                    let want_q8 = d % 32 == 0 && mqa_has_q8_proj(mqa);
                    run_maybe_graphed(
                        graphs,
                        can_graph,
                        GraphSegmentKey::MqaPreAttn {
                            layer_idx: il as u16,
                            m: 1,
                        },
                        stream,
                        |s| {
                            ptx.hc_read_rmsnorm(
                                sc.d_streams.as_device_ptr(),
                                layer.hc_attn_read.as_device_ptr(),
                                layer.attn_norm.as_device_ptr(),
                                sc.d_cur.as_device_ptr(),
                                if want_q8 { x_q8 } else { 0 },
                                1,
                                d,
                                s_cnt,
                                cfg.rms_eps,
                                s,
                            )?;
                            run_mqa_pre_attn_gpu(
                                ptx,
                                &gemm,
                                cfg,
                                mqa,
                                1,
                                sc.d_cur.as_device_ptr(),
                                want_q8,
                                sc,
                                s,
                            )
                        },
                    )?;
                    run_mqa_core_attn_gpu(
                        ptx,
                        &gemm,
                        cfg,
                        mqa,
                        slot_pool,
                        mslot,
                        mode,
                        1,
                        sc.d_cur.as_device_ptr(),
                        sc,
                        stream,
                    )?;
                    run_maybe_graphed(
                        graphs,
                        can_graph,
                        GraphSegmentKey::MqaPostAndFfn {
                            layer_idx: il as u16,
                            m: 1,
                            lora_active: lora_active_u8,
                        },
                        stream,
                        |s| {
                            mqa.attn_output.gemm_or_gemv(
                                ptx,
                                &gemm,
                                sc.d_mqa_out.as_device_ptr(),
                                x_q8,
                                sc.d_mixer_out.as_device_ptr(),
                                1,
                                s,
                            )?;
                            if lora_active {
                                if let Some(ref lp) = mqa.attn_output_lora {
                                    lp.apply_f32(
                                        ptx,
                                        sc.d_mqa_out.as_device_ptr(),
                                        sc.d_mixer_out.as_device_ptr(),
                                        sc.d_lora_scales.as_device_ptr(),
                                        1,
                                        s,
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
                                s,
                            )?;
                            launch_layer_ffn_prefix_gpu(ptx, &gemm, cfg, layer, 1, lora_active, sc, s)?;
                            if !matches!(layer.ffn, GpuFfnWeights::LatentMoE(_)) {
                                launch_layer_ortho_proj_gpu(weights, il, 1, sc, s)?;
                            }
                            Ok(())
                        },
                    )?;
                    timings.attn_dsa_us = timings
                        .attn_dsa_us
                        .saturating_add(t_mix.elapsed().as_micros() as u64);
                }
            }

            match shortcut_state {
                Some((plan, cpu_flight)) => {
                    let has_miss =
                        cpu_flight.join(&mut cpu_work.h_cpu_miss_lat[..dl], &mut timings)?;
                    Some((plan, has_miss))
                }
                None => None,
            }
        };

        if let GpuFfnWeights::LatentMoE(moe) = &layer.ffn {
            let wf = layer
                .hc_ffn
                .as_ref()
                .ok_or_else(|| format!("missing hc_ffn on MoE blk.{il}"))?;
            let (plan, has_cpu_miss) = if let Some(res) = joined_shortcut {
                res
            } else {
                let layer_cp = layer_cache_prior(vcache, weights, moe, false);
                let prep = prepare_moe_routing_and_z_batch(
                    ptx,
                    &gemm,
                    cfg,
                    weights,
                    vcache,
                    moe,
                    sc.d_cur.as_device_ptr(),
                    1,
                    layer_cp,
                    sc,
                    &mut cpu_work.h_z_lat,
                    collect_checkpoints,
                    stream,
                )?;
                if let GpuHitPlan::M1(desc) = prep.gpu_plan {
                    timings.vram_hits = timings.vram_hits.saturating_add(desc.n_hits as u64);
                }
                if collect_checkpoints {
                    moe_topk.insert(il, prep.first_tok_selected);
                }
                let cpu_flight = InFlightCpuMoe::spawn(
                    cpu_work.async_runner.as_mut(),
                    arena.as_deref(),
                    dax,
                    pool,
                    il,
                    1,
                    dl,
                    &cpu_work.h_z_lat,
                    &sc.h_cpu_miss_m1,
                    &sc.h_cpu_miss_routes,
                    precision,
                    cfg.relu2_tanh_clamp,
                )?;
                launch_gpu_moe_hits(ptx, cfg, weights, moe, prep.gpu_plan, 1, sc, stream)?;
                let has_miss =
                    cpu_flight.join(&mut cpu_work.h_cpu_miss_lat[..dl], &mut timings)?;
                (prep.gpu_plan, has_miss)
            };

            let t_comb = Instant::now();
            if has_cpu_miss {
                sc.d_cpu_miss_lat
                    .upload_at_async(0, &cpu_work.h_cpu_miss_lat[..dl], stream)?;
            }
            run_maybe_graphed(
                graphs,
                can_graph,
                GraphSegmentKey::MoeCombineWrite {
                    layer_idx: il as u16,
                    m: 1,
                    has_cpu_miss: u8::from(has_cpu_miss),
                    lora_active: lora_active_u8,
                },
                stream,
                |s| {
                    launch_moe_combine_and_write_gpu(
                        ptx,
                        &gemm,
                        cfg,
                        moe,
                        wf,
                        plan,
                        has_cpu_miss,
                        1,
                        lora_active,
                        sc,
                        s,
                    )?;
                    launch_layer_ortho_proj_gpu(weights, il, 1, sc, s)
                },
            )?;
            timings.gpu_moe_us = timings
                .gpu_moe_us
                .saturating_add(t_comb.elapsed().as_micros() as u64);

            let layer_turn =
                (moe.moe_idx + n_trunk_moe - promote_start) % n_trunk_moe < max_swaps_per_step.max(1);
            maybe_promote_vcache_layer_mut(
                ptx,
                cfg,
                weights,
                arena.as_deref_mut(),
                dax,
                pool,
                vcache,
                moe,
                VcacheLayerPromoteMode::Standard,
                step_allows_promote,
                layer_turn,
                &mut promote_budget,
                sc,
                &mut timings,
                stream,
            )?;
        }

        if collect_checkpoints {
            let mut st_host = vec![0.0f32; s_cnt * d];
            sc.d_streams.download_at_async(0, &mut st_host, stream)?;
            stream.synchronize()?;
            checkpoints.insert(format!("l_out-{il}"), st_host);
        }
    }

    if !collect_checkpoints && max_swaps_per_step > 0 {
        sc.vcache_promote_cursor = sc
            .vcache_promote_cursor
            .wrapping_add(max_swaps_per_step.max(1));
    }

    let t_head = Instant::now();
    run_maybe_graphed(
        graphs,
        can_graph,
        GraphSegmentKey::Head { m: 1, n_logits: 1 },
        stream,
        |s| {
            let want_q8 = d % 32 == 0 && weights.output.uses_q8_1_act();
            if want_q8 {
                ptx.hc_head_read_rmsnorm_q8_1(
                    sc.d_streams.as_device_ptr(),
                    weights.hc_head_read.as_device_ptr(),
                    weights.output_norm.as_device_ptr(),
                    sc.d_h_final.as_device_ptr(),
                    x_q8,
                    1,
                    d,
                    s_cnt,
                    cfg.rms_eps,
                    s,
                )?;
                weights.output.gemv_from_q8_1(
                    ptx,
                    sc.d_h_final.as_device_ptr(),
                    x_q8,
                    sc.d_logits.as_device_ptr(),
                    1,
                    s,
                )
            } else {
                ptx.hc_head_read_rmsnorm(
                    sc.d_streams.as_device_ptr(),
                    weights.hc_head_read.as_device_ptr(),
                    weights.output_norm.as_device_ptr(),
                    sc.d_h_final.as_device_ptr(),
                    1,
                    d,
                    s_cnt,
                    cfg.rms_eps,
                    s,
                )?;
                weights.output.gemv(
                    ptx,
                    sc.d_h_final.as_device_ptr(),
                    x_q8,
                    sc.d_logits.as_device_ptr(),
                    1,
                    s,
                )
            }
        },
    )?;
    sc.d_h_final
        .download_at_async(0, &mut sc.h_h_final[..d], stream)?;
    match readout {
        GpuLogitReadout::Full => {
            sc.d_logits
                .download_at_async(0, &mut sc.h_logits[..cfg.vocab_size], stream)?;
        }
        GpuLogitReadout::GreedyArgmax => {
            sc.run_greedy_argmax(ptx, 1, cfg.vocab_size, stream)?;
        }
        GpuLogitReadout::CompactWithZ { inv_temps, top_k } => {
            sc.run_compact_logits_z(ptx, 1, cfg.vocab_size, inv_temps, top_k, stream)?;
        }
        GpuLogitReadout::Hist1024 {
            inv_temps,
            top_ps,
            top_ks,
        } => {
            sc.run_hist1024_logits(ptx, 1, cfg.vocab_size, inv_temps, top_ps, top_ks, stream)?;
        }
    }
    stream.synchronize()?;
    timings.head_us = timings
        .head_us
        .saturating_add(t_head.elapsed().as_micros() as u64);

    slot_pool.last_h_final[slot].copy_from_slice(&sc.h_h_final[..d]);
    slot_pool.seq_len[slot] += 1;

    let (logits, compact_wires, argmax_ids) = match readout {
        GpuLogitReadout::Full => (sc.h_logits[..cfg.vocab_size].to_vec(), Vec::new(), Vec::new()),
        GpuLogitReadout::GreedyArgmax => (
            Vec::new(),
            Vec::new(),
            collect_greedy_argmax_ids(&sc.h_sample_idx[..1], cfg.vocab_size)?,
        ),
        GpuLogitReadout::CompactWithZ { .. } => {
            (Vec::new(), sc.h_compact_out[..1].to_vec(), Vec::new())
        }
        GpuLogitReadout::Hist1024 { .. } => (Vec::new(), Vec::new(), Vec::new()),
    };

    if collect_checkpoints {
        checkpoints.insert("result_norm".to_string(), sc.h_h_final[..d].to_vec());
        if !logits.is_empty() {
            checkpoints.insert("result_output".to_string(), logits.clone());
        }
    }

    Ok(GpuStepTrace {
        h_final: sc.h_h_final[..d].to_vec(),
        logits,
        compact_wires,
        argmax_ids,
        checkpoints,
        moe_topk,
        timings,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn forward_batch_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    spec_snapshots: Option<&mut GpuSpecSnapshots>,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    pool: Option<&PinnedWorkerPool>,
    tokens: &[u32],
    mode: GpuBatchMode<'_>,
    logit_rows: &[usize],
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    prefill_swaps_per_chunk: usize,
    collect_checkpoints: bool,
    stream: &CudaStream,
) -> Result<GpuBatchOutput, String> {
    forward_batch_gpu_with_lora(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        spec_snapshots,
        sc,
        cpu_work,
        graphs,
        None,
        pool,
        tokens,
        &[],
        mode,
        logit_rows,
        precision,
        max_swaps_per_step,
        prefill_swaps_per_chunk,
        collect_checkpoints,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_batch_gpu_with_lora(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    spec_snapshots: Option<&mut GpuSpecSnapshots>,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    whole_step: Option<&mut NcWholeStepResources>,
    pool: Option<&PinnedWorkerPool>,
    tokens: &[u32],
    row_lora_scales: &[f32],
    mode: GpuBatchMode<'_>,
    logit_rows: &[usize],
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    prefill_swaps_per_chunk: usize,
    collect_checkpoints: bool,
    stream: &CudaStream,
) -> Result<GpuBatchOutput, String> {
    forward_batch_gpu_with_adapters_inner(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        spec_snapshots,
        sc,
        cpu_work,
        graphs,
        whole_step,
        pool,
        tokens,
        row_lora_scales,
        &[],
        &[],
        false,
        GpuLogitReadout::Full,
        mode,
        logit_rows,
        precision,
        max_swaps_per_step,
        prefill_swaps_per_chunk,
        collect_checkpoints,
        None,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_batch_gpu_with_adapters(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    spec_snapshots: Option<&mut GpuSpecSnapshots>,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    whole_step: Option<&mut NcWholeStepResources>,
    pool: Option<&PinnedWorkerPool>,
    tokens: &[u32],
    row_lora_scales: &[f32],
    row_proj_scales: &[f32],
    mode: GpuBatchMode<'_>,
    logit_rows: &[usize],
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    prefill_swaps_per_chunk: usize,
    collect_checkpoints: bool,
    stream: &CudaStream,
) -> Result<GpuBatchOutput, String> {
    forward_batch_gpu_with_adapters_inner(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        spec_snapshots,
        sc,
        cpu_work,
        graphs,
        whole_step,
        pool,
        tokens,
        row_lora_scales,
        row_proj_scales,
        &[],
        false,
        GpuLogitReadout::Full,
        mode,
        logit_rows,
        precision,
        max_swaps_per_step,
        prefill_swaps_per_chunk,
        collect_checkpoints,
        None,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_batch_gpu_with_adapters_ext(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    spec_snapshots: Option<&mut GpuSpecSnapshots>,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    whole_step: Option<&mut NcWholeStepResources>,
    pool: Option<&PinnedWorkerPool>,
    tokens: &[u32],
    row_lora_scales: &[f32],
    row_proj_scales: &[f32],
    row_steer_scales: &[f32],
    engram_active: bool,
    readout: GpuLogitReadout<'_>,
    mode: GpuBatchMode<'_>,
    logit_rows: &[usize],
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    prefill_swaps_per_chunk: usize,
    collect_checkpoints: bool,
    stream: &CudaStream,
) -> Result<GpuBatchOutput, String> {
    forward_batch_gpu_with_adapters_inner(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        spec_snapshots,
        sc,
        cpu_work,
        graphs,
        whole_step,
        pool,
        tokens,
        row_lora_scales,
        row_proj_scales,
        row_steer_scales,
        engram_active,
        readout,
        mode,
        logit_rows,
        precision,
        max_swaps_per_step,
        prefill_swaps_per_chunk,
        collect_checkpoints,
        None,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn extract_chunk_last_tok_residuals_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    pool: Option<&PinnedWorkerPool>,
    tokens: &[u32],
    slot: usize,
    start_pos: usize,
    precision: CpuMoePrecision,
    capture_last_token: bool,
    stream: &CudaStream,
) -> Result<Vec<Vec<f32>>, String> {
    let mut extracted = if capture_last_token {
        Vec::with_capacity(weights.layers.len())
    } else {
        Vec::new()
    };
    let cap_opt = if capture_last_token {
        Some(&mut extracted)
    } else {
        None
    };
    let _ = forward_batch_gpu_with_adapters_inner(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        None,
        sc,
        cpu_work,
        graphs,
        None,
        pool,
        tokens,
        &[],
        &[],
        &[],
        false,
        GpuLogitReadout::Full,
        GpuBatchMode::SingleSeqPrefill { slot, start_pos },
        &[],
        precision,
        0,
        0,
        false,
        cap_opt,
        stream,
    )?;
    Ok(extracted)
}

#[allow(clippy::too_many_arguments)]
fn forward_batch_gpu_with_adapters_inner(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    mut arena: Option<&mut NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    spec_snapshots: Option<&mut GpuSpecSnapshots>,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    whole_step: Option<&mut NcWholeStepResources>,
    pool: Option<&PinnedWorkerPool>,
    tokens: &[u32],
    row_lora_scales: &[f32],
    row_proj_scales: &[f32],
    row_steer_scales: &[f32],
    engram_active: bool,
    readout: GpuLogitReadout<'_>,
    mode: GpuBatchMode<'_>,
    logit_rows: &[usize],
    precision: CpuMoePrecision,
    max_swaps_per_step: usize,
    prefill_swaps_per_chunk: usize,
    collect_checkpoints: bool,
    mut extract_last_tok: Option<&mut Vec<Vec<f32>>>,
    stream: &CudaStream,
) -> Result<GpuBatchOutput, String> {
    let m = tokens.len();
    if m == 0 {
        return Ok(GpuBatchOutput {
            h_finals: Vec::new(),
            logits: Vec::new(),
            compact_wires: Vec::new(),
            argmax_ids: Vec::new(),
            checkpoints: BTreeMap::new(),
            timings: GpuStepTimings::default(),
        });
    }
    if m > sc.max_batch {
        return Err(format!(
            "forward_batch_gpu m={m} exceeds scratch max_batch={}",
            sc.max_batch
        ));
    }
    if logit_rows.len() > sc.max_logit_batch {
        return Err(format!(
            "forward_batch_gpu logit_rows={} exceeds max_logit_batch={}",
            logit_rows.len(),
            sc.max_logit_batch
        ));
    }

    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count;
    let dl = cfg.moe_latent_size;
    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let gemm = sc.gemm_ctx(cublas);
    if !row_lora_scales.is_empty() && row_lora_scales.len() != m {
        return Err(format!(
            "forward_batch_gpu_with_lora row_lora_scales len {} != m {m}",
            row_lora_scales.len()
        ));
    }
    let lora_active =
        sc.prepare_lora_scales(row_lora_scales, weights.lora_pair_count > 0, stream)?;
    let _proj_active = sc.prepare_proj_scales(
        row_proj_scales,
        m,
        weights.ortho_proj_active_layers > 0,
        stream,
    )?;
    let _steer_active = sc.prepare_steer_scales(
        row_steer_scales,
        m,
        weights.router_steer_active_layers > 0,
        stream,
    )?;
    let lora_active_u8 = u8::from(lora_active);

    for (t, &tok_u) in tokens.iter().enumerate() {
        let tok = tok_u as usize;
        if tok >= cfg.vocab_size {
            return Err(format!(
                "forward_batch_gpu token_id {tok} >= vocab_size {}",
                cfg.vocab_size
            ));
        }
        token_embd.dequant_row(tok, &mut sc.h_emb[t * d..(t + 1) * d])?;
    }
    sc.d_emb.upload_at_async(0, &sc.h_emb[..m * d], stream)?;

    match mode {
        GpuBatchMode::SingleSeqPrefill { slot, start_pos }
        | GpuBatchMode::SpecVerify { slot, start_pos } => {
            if slot >= slot_pool.max_slots {
                return Err(format!("invalid slot {slot} >= {}", slot_pool.max_slots));
            }
            if start_pos + m > slot_pool.max_context {
                return Err(format!(
                    "batch {}..{} exceeds max_context {}",
                    start_pos,
                    start_pos + m,
                    slot_pool.max_context
                ));
            }
            for t in 0..m {
                sc.h_pos[t] = (start_pos + t) as i32;
            }
            sc.h_tok_offsets[0] = 0;
            sc.h_tok_counts[0] = m as i32;
            sc.d_pos.upload_at_async(0, &sc.h_pos[..m], stream)?;
            sc.d_tok_offsets
                .upload_at_async(0, &sc.h_tok_offsets[..1], stream)?;
            sc.d_tok_counts
                .upload_at_async(0, &sc.h_tok_counts[..1], stream)?;
        }
        GpuBatchMode::MultiSlotDecode { slots, positions } => {
            if slots.len() != m || positions.len() != m || m > DECODE_BATCH_MAX {
                return Err(format!(
                    "MultiSlotDecode invalid m={m} slots={} positions={}",
                    slots.len(),
                    positions.len()
                ));
            }
            for t in 0..m {
                if slots[t] >= slot_pool.max_slots {
                    return Err(format!(
                        "MultiSlotDecode slot {} >= {}",
                        slots[t], slot_pool.max_slots
                    ));
                }
                if positions[t] < 0 || (positions[t] as usize) >= slot_pool.max_context {
                    return Err(format!(
                        "MultiSlotDecode pos {} out of 0..{}",
                        positions[t], slot_pool.max_context
                    ));
                }
                sc.h_pos[t] = positions[t];
                sc.h_tok_offsets[t] = t as i32;
                sc.h_tok_counts[t] = 1;
            }
            let n_gdp = slot_pool.gdp_conv_pools.len();
            for g in 0..n_gdp {
                let base = g * DECODE_BATCH_MAX;
                for t in 0..m {
                    sc.h_batch_gdp_conv_ptrs[base + t] = slot_pool.gdp_conv_ptr(g, slots[t]);
                    sc.h_batch_gdp_s_ptrs[base + t] = slot_pool.gdp_s_ptr(g, slots[t]);
                }
            }
            let n_mqa = slot_pool.mqa_k_caches[0].len();
            for mslot in 0..n_mqa {
                let base = mslot * DECODE_BATCH_MAX;
                for t in 0..m {
                    let s = slots[t];
                    sc.h_batch_mqa_k_ptrs[base + t] = slot_pool.mqa_k_caches[s][mslot].as_device_ptr();
                    sc.h_batch_mqa_v_ptrs[base + t] = slot_pool.mqa_v_caches[s][mslot].as_device_ptr();
                    sc.h_batch_mqa_idx_k_ptrs[base + t] =
                        slot_pool.mqa_idx_k_caches[s][mslot].as_device_ptr();
                }
            }
            sc.d_pos.upload_at_async(0, &sc.h_pos[..m], stream)?;
            sc.d_tok_offsets
                .upload_at_async(0, &sc.h_tok_offsets[..m], stream)?;
            sc.d_tok_counts
                .upload_at_async(0, &sc.h_tok_counts[..m], stream)?;
            if n_gdp > 0 {
                let cnt = n_gdp * DECODE_BATCH_MAX;
                sc.d_batch_gdp_conv_ptrs
                    .upload_at_async(0, &sc.h_batch_gdp_conv_ptrs[..cnt], stream)?;
                sc.d_batch_gdp_s_ptrs
                    .upload_at_async(0, &sc.h_batch_gdp_s_ptrs[..cnt], stream)?;
            }
            if n_mqa > 0 {
                let cnt = n_mqa * DECODE_BATCH_MAX;
                sc.d_batch_mqa_k_ptrs
                    .upload_at_async(0, &sc.h_batch_mqa_k_ptrs[..cnt], stream)?;
                sc.d_batch_mqa_v_ptrs
                    .upload_at_async(0, &sc.h_batch_mqa_v_ptrs[..cnt], stream)?;
                sc.d_batch_mqa_idx_k_ptrs
                    .upload_at_async(0, &sc.h_batch_mqa_idx_k_ptrs[..cnt], stream)?;
            }
        }
    }

    let mut timings = GpuStepTimings::default();
    let mut checkpoints = BTreeMap::new();
    let full_head_all_rows_early = logit_rows.len() == m
        && logit_rows.iter().enumerate().all(|(i, &r)| r == i);
    let can_whole_mode = match mode {
        GpuBatchMode::SpecVerify { slot, .. } => {
            m <= DECODE_BATCH_MAX && slot < GRAPH_MULTI_SLOT_TAG as usize
        }
        GpuBatchMode::MultiSlotDecode { .. } => m <= DECODE_BATCH_MAX && cfg.head_dim == 256,
        GpuBatchMode::SingleSeqPrefill { .. } => false,
    };
    if !collect_checkpoints
        && extract_last_tok.is_none()
        && graphs.is_enabled()
        && can_whole_mode
        && full_head_all_rows_early
        && weights.vram_experts.d_vram_table.is_some()
    {
        if let Some(ws) = whole_step {
            if ws.enabled {
                let whole_swaps = match mode {
                    GpuBatchMode::MultiSlotDecode { .. } => max_swaps_per_step,
                    _ => 0,
                };
                let snap_ref = spec_snapshots.as_deref();
                run_whole_step_graph_gpu(
                    ptx,
                    cublas,
                    weights,
                    arena,
                    dax,
                    vcache,
                    slot_pool,
                    snap_ref,
                    sc,
                    graphs,
                    ws,
                    pool,
                    mode,
                    m,
                    lora_active,
                    engram_active,
                    readout,
                    precision,
                    whole_swaps,
                    &mut timings,
                    stream,
                )?;
                match mode {
                    GpuBatchMode::SingleSeqPrefill { slot, start_pos } => {
                        slot_pool.seq_len[slot] = start_pos + m;
                        slot_pool.last_h_final[slot]
                            .copy_from_slice(&sc.h_h_final[(m - 1) * d..m * d]);
                    }
                    GpuBatchMode::SpecVerify { slot, start_pos } => {
                        slot_pool.seq_len[slot] = start_pos + m;
                        slot_pool.last_h_final[slot]
                            .copy_from_slice(&sc.h_h_final[(m - 1) * d..m * d]);
                        if let Some(snap) = spec_snapshots {
                            let ns = m.min(snap.sets.len());
                            for r in 0..ns {
                                snap.sets[r]
                                    .h_final
                                    .copy_from_slice(&sc.h_h_final[r * d..(r + 1) * d]);
                                snap.sets[r].seq_len = start_pos + r + 1;
                                snap.sets[r].mtp_seq_len = slot_pool.mtp_seq_len[slot];
                            }
                        }
                    }
                    GpuBatchMode::MultiSlotDecode { slots, positions } => {
                        for t in 0..m {
                            let s = slots[t];
                            slot_pool.seq_len[s] = (positions[t] as usize) + 1;
                            slot_pool.last_h_final[s]
                                .copy_from_slice(&sc.h_h_final[t * d..(t + 1) * d]);
                        }
                    }
                }
                let (logits, compact_wires, argmax_ids) = match readout {
                    GpuLogitReadout::Full => (
                        sc.h_logits[..m * cfg.vocab_size].to_vec(),
                        Vec::new(),
                        Vec::new(),
                    ),
                    GpuLogitReadout::GreedyArgmax => (
                        Vec::new(),
                        Vec::new(),
                        collect_greedy_argmax_ids(&sc.h_sample_idx[..m], cfg.vocab_size)?,
                    ),
                    GpuLogitReadout::CompactWithZ { .. } => {
                        (Vec::new(), sc.h_compact_out[..m].to_vec(), Vec::new())
                    }
                    GpuLogitReadout::Hist1024 { .. } => (Vec::new(), Vec::new(), Vec::new()),
                };
                return Ok(GpuBatchOutput {
                    h_finals: sc.h_h_final[..m * d].to_vec(),
                    logits,
                    compact_wires,
                    argmax_ids,
                    checkpoints,
                    timings,
                });
            }
        }
    }

    ptx.embed_broadcast_streams(
        sc.d_emb.as_device_ptr(),
        sc.d_streams.as_device_ptr(),
        m,
        d,
        s_cnt,
        stream,
    )?;
    let n_trunk_moe = weights
        .layers
        .iter()
        .filter(|l| matches!(l.ffn, GpuFfnWeights::LatentMoE(_)))
        .count()
        .max(1);
    let promote_start = sc.vcache_promote_cursor % n_trunk_moe;
    let (promote_mode, mut promote_budget, n_turn_layers, cursor_step) = if collect_checkpoints {
        (VcacheLayerPromoteMode::Standard, 0usize, 0usize, 0usize)
    } else {
        match mode {
            GpuBatchMode::SpecVerify { .. } => {
                (VcacheLayerPromoteMode::Standard, 0usize, 0usize, 0usize)
            }
            GpuBatchMode::MultiSlotDecode { .. } => {
                let b = max_swaps_per_step;
                (VcacheLayerPromoteMode::Standard, b, b.max(1), b.max(1))
            }
            GpuBatchMode::SingleSeqPrefill { .. } => {
                if vcache.is_profile_prewarmed() {
                    if m >= PREFILL_WARMUP_MIN_TOKENS && prefill_swaps_per_chunk > 0 {
                        let min_hits = (m / 20).max(4);
                        let b = prefill_swaps_per_chunk;
                        let turns = b.saturating_mul(2).min(n_trunk_moe).max(1);
                        (
                            VcacheLayerPromoteMode::PrefillHot {
                                min_chunk_hits: min_hits,
                            },
                            b,
                            turns,
                            b.max(1),
                        )
                    } else {
                        (VcacheLayerPromoteMode::Standard, 0usize, 0usize, 0usize)
                    }
                } else {
                    let b = max_swaps_per_step;
                    (VcacheLayerPromoteMode::Standard, b, b.max(1), b.max(1))
                }
            }
        }
    };
    let step_allows_promote = promote_budget > 0;
    let can_graph = !collect_checkpoints
        && extract_last_tok.is_none()
        && graphs.is_enabled()
        && match mode {
            GpuBatchMode::SpecVerify { slot, .. } => {
                m <= DECODE_BATCH_MAX && slot < GRAPH_MULTI_SLOT_TAG as usize
            }
            GpuBatchMode::MultiSlotDecode { .. } => m <= DECODE_BATCH_MAX,
            GpuBatchMode::SingleSeqPrefill { .. } => false,
        };
    let (slot_tag, snap_cnt) = match mode {
        GpuBatchMode::SingleSeqPrefill { slot, .. } => (slot as u16, 0u16),
        GpuBatchMode::SpecVerify { slot, .. } => {
            let ns = spec_snapshots.as_deref().map_or(0, |s| m.min(s.sets.len()));
            (slot as u16, ns as u16)
        }
        GpuBatchMode::MultiSlotDecode { .. } => (GRAPH_MULTI_SLOT_TAG, 0u16),
    };

    let is_prefill_mode = matches!(mode, GpuBatchMode::SingleSeqPrefill { .. });

    for layer in &weights.layers {
        let il = layer.layer_idx;
        if il == 1 && engram_active {
            if let Some(ref graft) = weights.engram_graft {
                launch_layer1_engram_graft_gpu(ptx, &gemm, cfg, graft, m, sc, stream)?;
            }
        }

        let joined_shortcut: Option<(GpuHitPlan, bool)> = {
            let shortcut_state = if let (GpuFfnWeights::LatentMoE(moe), Some(hc_moe_read)) =
                (&layer.ffn, &layer.hc_moe_read)
            {
                if let Some(pre_norm) = &moe.ffn_pre_exp_norm {
                    let t_route = Instant::now();
                    let want_q8 = m < 16
                        && d % 32 == 0
                        && (moe.ffn_latent_down.uses_q8_1_act()
                            || moe.ffn_gate_inp.uses_q8_1_act());
                    let layer_cp = layer_cache_prior(vcache, weights, moe, is_prefill_mode);
                    run_maybe_graphed(
                        graphs,
                        can_graph,
                        GraphSegmentKey::TrunkPreRoute {
                            layer_idx: il as u16,
                            m: m as u16,
                            cache_prior: u8::from(layer_cp.is_some()),
                        },
                        stream,
                        |s| {
                            ptx.hc_read_rmsnorm(
                                sc.d_streams.as_device_ptr(),
                                hc_moe_read.as_device_ptr(),
                                pre_norm.as_device_ptr(),
                                sc.d_shortcut.as_device_ptr(),
                                if want_q8 { x_q8 } else { 0 },
                                m,
                                d,
                                s_cnt,
                                cfg.rms_eps,
                                s,
                            )?;
                            launch_moe_route_and_z_gpu_with_cache_prior(
                                ptx,
                                &gemm,
                                cfg,
                                moe,
                                sc.d_shortcut.as_device_ptr(),
                                want_q8,
                                m,
                                layer_cp,
                                sc,
                                s,
                            )
                        },
                    )?;
                    let prep = download_and_plan_moe_batch(
                        cfg,
                        weights,
                        vcache,
                        moe,
                        m,
                        sc,
                        &mut cpu_work.h_z_lat,
                        false,
                        stream,
                    )?;
                    timings.gpu_trunk_us = timings
                        .gpu_trunk_us
                        .saturating_add(t_route.elapsed().as_micros() as u64);
                    let hits_cnt = match prep.gpu_plan {
                        GpuHitPlan::M1(desc) => desc.n_hits as u64,
                        GpuHitPlan::Grouped4 { total_hits, .. }
                        | GpuHitPlan::Grouped8 { total_hits, .. } => total_hits as u64,
                    };
                    timings.vram_hits = timings.vram_hits.saturating_add(hits_cnt);
                    let cpu_flight = InFlightCpuMoe::spawn(
                        cpu_work.async_runner.as_mut(),
                        arena.as_deref(),
                        dax,
                        pool,
                        il,
                        m,
                        dl,
                        &cpu_work.h_z_lat,
                        &sc.h_cpu_miss_m1,
                        &sc.h_cpu_miss_routes,
                        precision,
                        cfg.relu2_tanh_clamp,
                    )?;
                    let t_gmoe = Instant::now();
                    launch_gpu_moe_hits(ptx, cfg, weights, moe, prep.gpu_plan, m, sc, stream)?;
                    timings.gpu_moe_us = timings
                        .gpu_moe_us
                        .saturating_add(t_gmoe.elapsed().as_micros() as u64);
                    Some((prep.gpu_plan, cpu_flight))
                } else {
                    None
                }
            } else {
                None
            };

            let t_mix = Instant::now();
            match &layer.mixer {
                GpuMixerWeights::Gdp(g) => {
                    let gslot = slot_pool
                        .gdp_layer_slot
                        .get(il)
                        .and_then(|x| *x)
                        .ok_or_else(|| format!("missing GPU GDP slot for blk.{il}"))?;
                    let want_q8 = m < 16 && d % 32 == 0 && gdp_has_q8_proj(g);
                    let snap_ref = spec_snapshots.as_deref();
                    run_maybe_graphed(
                        graphs,
                        can_graph,
                        GraphSegmentKey::GdpMixerAndFfn {
                            slot: slot_tag,
                            layer_idx: il as u16,
                            m: m as u16,
                            snap_cnt,
                            lora_active: lora_active_u8,
                        },
                        stream,
                        |s| {
                            ptx.hc_read_rmsnorm(
                                sc.d_streams.as_device_ptr(),
                                layer.hc_attn_read.as_device_ptr(),
                                layer.attn_norm.as_device_ptr(),
                                sc.d_cur.as_device_ptr(),
                                if want_q8 { x_q8 } else { 0 },
                                m,
                                d,
                                s_cnt,
                                cfg.rms_eps,
                                s,
                            )?;
                            run_gdp_mixer_batch_gpu(
                                ptx,
                                &gemm,
                                cfg,
                                g,
                                slot_pool,
                                gslot,
                                mode,
                                m,
                                snap_ref,
                                sc.d_cur.as_device_ptr(),
                                want_q8,
                                sc.d_mixer_out.as_device_ptr(),
                                lora_active,
                                sc,
                                s,
                            )?;
                            ptx.hc_write_mix(
                                sc.d_streams.as_device_ptr(),
                                layer.hc_attn_mix.as_device_ptr(),
                                layer.hc_attn_write.as_device_ptr(),
                                sc.d_mixer_out.as_device_ptr(),
                                m,
                                d,
                                s_cnt,
                                s,
                            )?;
                            launch_layer_ffn_prefix_gpu(ptx, &gemm, cfg, layer, m, lora_active, sc, s)?;
                            if !matches!(layer.ffn, GpuFfnWeights::LatentMoE(_)) {
                                launch_layer_ortho_proj_gpu(weights, il, m, sc, s)?;
                            }
                            Ok(())
                        },
                    )?;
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
                    let want_q8 = m < 16 && d % 32 == 0 && mqa_has_q8_proj(mqa);
                    run_maybe_graphed(
                        graphs,
                        can_graph,
                        GraphSegmentKey::MqaPreAttn {
                            layer_idx: il as u16,
                            m: m as u16,
                        },
                        stream,
                        |s| {
                            ptx.hc_read_rmsnorm(
                                sc.d_streams.as_device_ptr(),
                                layer.hc_attn_read.as_device_ptr(),
                                layer.attn_norm.as_device_ptr(),
                                sc.d_cur.as_device_ptr(),
                                if want_q8 { x_q8 } else { 0 },
                                m,
                                d,
                                s_cnt,
                                cfg.rms_eps,
                                s,
                            )?;
                            run_mqa_pre_attn_gpu(
                                ptx,
                                &gemm,
                                cfg,
                                mqa,
                                m,
                                sc.d_cur.as_device_ptr(),
                                want_q8,
                                sc,
                                s,
                            )
                        },
                    )?;
                    run_mqa_core_attn_gpu(
                        ptx,
                        &gemm,
                        cfg,
                        mqa,
                        slot_pool,
                        mslot,
                        mode,
                        m,
                        sc.d_cur.as_device_ptr(),
                        sc,
                        stream,
                    )?;
                    run_maybe_graphed(
                        graphs,
                        can_graph,
                        GraphSegmentKey::MqaPostAndFfn {
                            layer_idx: il as u16,
                            m: m as u16,
                            lora_active: lora_active_u8,
                        },
                        stream,
                        |s| {
                            mqa.attn_output.gemm_or_gemv(
                                ptx,
                                &gemm,
                                sc.d_mqa_out.as_device_ptr(),
                                x_q8,
                                sc.d_mixer_out.as_device_ptr(),
                                m,
                                s,
                            )?;
                            if lora_active {
                                if let Some(ref lp) = mqa.attn_output_lora {
                                    lp.apply_f32(
                                        ptx,
                                        sc.d_mqa_out.as_device_ptr(),
                                        sc.d_mixer_out.as_device_ptr(),
                                        sc.d_lora_scales.as_device_ptr(),
                                        m,
                                        s,
                                    )?;
                                }
                            }
                            ptx.hc_write_mix(
                                sc.d_streams.as_device_ptr(),
                                layer.hc_attn_mix.as_device_ptr(),
                                layer.hc_attn_write.as_device_ptr(),
                                sc.d_mixer_out.as_device_ptr(),
                                m,
                                d,
                                s_cnt,
                                s,
                            )?;
                            launch_layer_ffn_prefix_gpu(ptx, &gemm, cfg, layer, m, lora_active, sc, s)?;
                            if !matches!(layer.ffn, GpuFfnWeights::LatentMoE(_)) {
                                launch_layer_ortho_proj_gpu(weights, il, m, sc, s)?;
                            }
                            Ok(())
                        },
                    )?;
                    timings.attn_dsa_us = timings
                        .attn_dsa_us
                        .saturating_add(t_mix.elapsed().as_micros() as u64);
                }
            }

            match shortcut_state {
                Some((plan, cpu_flight)) => {
                    let has_miss =
                        cpu_flight.join(&mut cpu_work.h_cpu_miss_lat[..m * dl], &mut timings)?;
                    Some((plan, has_miss))
                }
                None => None,
            }
        };

        if let GpuFfnWeights::LatentMoE(moe) = &layer.ffn {
            let wf = layer
                .hc_ffn
                .as_ref()
                .ok_or_else(|| format!("missing hc_ffn on MoE blk.{il}"))?;
            let (plan, has_cpu_miss) = if let Some(res) = joined_shortcut {
                res
            } else {
                let layer_cp = layer_cache_prior(vcache, weights, moe, is_prefill_mode);
                let prep = prepare_moe_routing_and_z_batch(
                    ptx,
                    &gemm,
                    cfg,
                    weights,
                    vcache,
                    moe,
                    sc.d_cur.as_device_ptr(),
                    m,
                    layer_cp,
                    sc,
                    &mut cpu_work.h_z_lat,
                    false,
                    stream,
                )?;
                let hits_cnt = match prep.gpu_plan {
                    GpuHitPlan::M1(desc) => desc.n_hits as u64,
                    GpuHitPlan::Grouped4 { total_hits, .. }
                    | GpuHitPlan::Grouped8 { total_hits, .. } => total_hits as u64,
                };
                timings.vram_hits = timings.vram_hits.saturating_add(hits_cnt);
                let cpu_flight = InFlightCpuMoe::spawn(
                    cpu_work.async_runner.as_mut(),
                    arena.as_deref(),
                    dax,
                    pool,
                    il,
                    m,
                    dl,
                    &cpu_work.h_z_lat,
                    &sc.h_cpu_miss_m1,
                    &sc.h_cpu_miss_routes,
                    precision,
                    cfg.relu2_tanh_clamp,
                )?;
                launch_gpu_moe_hits(ptx, cfg, weights, moe, prep.gpu_plan, m, sc, stream)?;
                let has_miss =
                    cpu_flight.join(&mut cpu_work.h_cpu_miss_lat[..m * dl], &mut timings)?;
                (prep.gpu_plan, has_miss)
            };

            let t_comb = Instant::now();
            if has_cpu_miss {
                sc.d_cpu_miss_lat
                    .upload_at_async(0, &cpu_work.h_cpu_miss_lat[..m * dl], stream)?;
            }
            run_maybe_graphed(
                graphs,
                can_graph,
                GraphSegmentKey::MoeCombineWrite {
                    layer_idx: il as u16,
                    m: m as u16,
                    has_cpu_miss: u8::from(has_cpu_miss),
                    lora_active: lora_active_u8,
                },
                stream,
                |s| {
                    launch_moe_combine_and_write_gpu(
                        ptx,
                        &gemm,
                        cfg,
                        moe,
                        wf,
                        plan,
                        has_cpu_miss,
                        m,
                        lora_active,
                        sc,
                        s,
                    )?;
                    launch_layer_ortho_proj_gpu(weights, il, m, sc, s)
                },
            )?;
            timings.gpu_moe_us = timings
                .gpu_moe_us
                .saturating_add(t_comb.elapsed().as_micros() as u64);

            let layer_turn =
                (moe.moe_idx + n_trunk_moe - promote_start) % n_trunk_moe < n_turn_layers;
            maybe_promote_vcache_layer_mut(
                ptx,
                cfg,
                weights,
                arena.as_deref_mut(),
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

        if let Some(ref mut out_res) = extract_last_tok {
            let mut last_streams = vec![0.0f32; s_cnt * d];
            let byte_off = (m - 1).saturating_mul(s_cnt).saturating_mul(d).saturating_mul(4);
            sc.d_streams
                .download_at_async(byte_off, &mut last_streams, stream)?;
            stream.synchronize()?;
            let inv_s = 1.0f32 / (s_cnt as f32);
            let mut mean = vec![0.0f32; d];
            for s_idx in 0..s_cnt {
                let src = &last_streams[s_idx * d..(s_idx + 1) * d];
                for c in 0..d {
                    mean[c] += src[c];
                }
            }
            for v in &mut mean {
                *v *= inv_s;
            }
            out_res.push(mean);
        }

        if collect_checkpoints {
            checkpoints.insert(
                format!("l_out-{il}"),
                download_ckpt_f32(&sc.d_streams, m * s_cnt * d, stream)?,
            );
        }
    }

    if step_allows_promote {
        sc.vcache_promote_cursor = sc.vcache_promote_cursor.wrapping_add(cursor_step);
    }

    let t_head = Instant::now();
    let n_lr = logit_rows.len();
    let contiguous = n_lr > 0
        && logit_rows
            .iter()
            .enumerate()
            .all(|(i, &r)| r < m && r == logit_rows[0] + i);
    let full_head_all_rows = n_lr == m && contiguous && logit_rows[0] == 0;
    if can_graph && full_head_all_rows {
        run_maybe_graphed(
            graphs,
            true,
            GraphSegmentKey::Head {
                m: m as u16,
                n_logits: n_lr as u16,
            },
            stream,
            |s| {
                let want_q8 = m < 16 && d % 32 == 0 && weights.output.uses_q8_1_act();
                if want_q8 {
                    ptx.hc_head_read_rmsnorm_q8_1(
                        sc.d_streams.as_device_ptr(),
                        weights.hc_head_read.as_device_ptr(),
                        weights.output_norm.as_device_ptr(),
                        sc.d_h_final.as_device_ptr(),
                        x_q8,
                        m,
                        d,
                        s_cnt,
                        cfg.rms_eps,
                        s,
                    )?;
                    weights.output.gemv_from_q8_1(
                        ptx,
                        sc.d_h_final.as_device_ptr(),
                        x_q8,
                        sc.d_logits.as_device_ptr(),
                        m,
                        s,
                    )
                } else {
                    ptx.hc_head_read_rmsnorm(
                        sc.d_streams.as_device_ptr(),
                        weights.hc_head_read.as_device_ptr(),
                        weights.output_norm.as_device_ptr(),
                        sc.d_h_final.as_device_ptr(),
                        m,
                        d,
                        s_cnt,
                        cfg.rms_eps,
                        s,
                    )?;
                    weights.output.gemm_or_gemv(
                        ptx,
                        &gemm,
                        sc.d_h_final.as_device_ptr(),
                        x_q8,
                        sc.d_logits.as_device_ptr(),
                        m,
                        s,
                    )
                }
            },
        )?;
        sc.d_h_final
            .download_at_async(0, &mut sc.h_h_final[..m * d], stream)?;
        match readout {
            GpuLogitReadout::Full => {
                sc.d_logits
                    .download_at_async(0, &mut sc.h_logits[..n_lr * cfg.vocab_size], stream)?;
            }
            GpuLogitReadout::GreedyArgmax => {
                sc.run_greedy_argmax(ptx, n_lr, cfg.vocab_size, stream)?;
            }
            GpuLogitReadout::CompactWithZ { inv_temps, top_k } => {
                sc.run_compact_logits_z(ptx, n_lr, cfg.vocab_size, inv_temps, top_k, stream)?;
            }
            GpuLogitReadout::Hist1024 {
                inv_temps,
                top_ps,
                top_ks,
            } => {
                sc.run_hist1024_logits(
                    ptx,
                    n_lr,
                    cfg.vocab_size,
                    inv_temps,
                    top_ps,
                    top_ks,
                    stream,
                )?;
            }
        }
    } else {
        ptx.hc_head_read_rmsnorm(
            sc.d_streams.as_device_ptr(),
            weights.hc_head_read.as_device_ptr(),
            weights.output_norm.as_device_ptr(),
            sc.d_h_final.as_device_ptr(),
            m,
            d,
            s_cnt,
            cfg.rms_eps,
            stream,
        )?;
        sc.d_h_final
            .download_at_async(0, &mut sc.h_h_final[..m * d], stream)?;

        if n_lr > 0 {
            let h_for_logits = if contiguous {
                sc.d_h_final.as_device_ptr() + (logit_rows[0] * d * 4) as u64
            } else {
                for (i, &r) in logit_rows.iter().enumerate() {
                    if r >= m {
                        return Err(format!("logit_row {r} >= batch size {m}"));
                    }
                    sc.h_logit_row_ids[i] = r as i32;
                }
                sc.d_logit_row_ids
                    .upload_at_async(0, &sc.h_logit_row_ids[..n_lr], stream)?;
                ptx.gather_rows_f32(
                    sc.d_h_final.as_device_ptr(),
                    sc.d_logit_row_ids.as_device_ptr(),
                    sc.d_cur.as_device_ptr(),
                    n_lr,
                    d,
                    stream,
                )?;
                sc.d_cur.as_device_ptr()
            };
            weights.output.gemm_or_gemv(
                ptx,
                &gemm,
                h_for_logits,
                x_q8,
                sc.d_logits.as_device_ptr(),
                n_lr,
                stream,
            )?;
            match readout {
                GpuLogitReadout::Full => {
                    sc.d_logits.download_at_async(
                        0,
                        &mut sc.h_logits[..n_lr * cfg.vocab_size],
                        stream,
                    )?;
                }
                GpuLogitReadout::GreedyArgmax => {
                    sc.run_greedy_argmax(ptx, n_lr, cfg.vocab_size, stream)?;
                }
                GpuLogitReadout::CompactWithZ { inv_temps, top_k } => {
                    sc.run_compact_logits_z(ptx, n_lr, cfg.vocab_size, inv_temps, top_k, stream)?;
                }
                GpuLogitReadout::Hist1024 {
                    inv_temps,
                    top_ps,
                    top_ks,
                } => {
                    sc.run_hist1024_logits(
                        ptx,
                        n_lr,
                        cfg.vocab_size,
                        inv_temps,
                        top_ps,
                        top_ks,
                        stream,
                    )?;
                }
            }
        }
    }
    stream.synchronize()?;
    timings.head_us = timings
        .head_us
        .saturating_add(t_head.elapsed().as_micros() as u64);

    match mode {
        GpuBatchMode::SingleSeqPrefill { slot, start_pos } => {
            slot_pool.seq_len[slot] = start_pos + m;
            slot_pool.last_h_final[slot].copy_from_slice(&sc.h_h_final[(m - 1) * d..m * d]);
        }
        GpuBatchMode::SpecVerify { slot, start_pos } => {
            slot_pool.seq_len[slot] = start_pos + m;
            slot_pool.last_h_final[slot].copy_from_slice(&sc.h_h_final[(m - 1) * d..m * d]);
            if let Some(snap) = spec_snapshots {
                let ns = m.min(snap.sets.len());
                for r in 0..ns {
                    snap.sets[r]
                        .h_final
                        .copy_from_slice(&sc.h_h_final[r * d..(r + 1) * d]);
                    snap.sets[r].seq_len = start_pos + r + 1;
                    snap.sets[r].mtp_seq_len = slot_pool.mtp_seq_len[slot];
                }
            }
        }
        GpuBatchMode::MultiSlotDecode { slots, positions } => {
            for t in 0..m {
                let s = slots[t];
                slot_pool.seq_len[s] = (positions[t] as usize) + 1;
                slot_pool.last_h_final[s].copy_from_slice(&sc.h_h_final[t * d..(t + 1) * d]);
            }
        }
    }

    let (logits, compact_wires, argmax_ids) = match readout {
        GpuLogitReadout::Full => (
            sc.h_logits[..n_lr * cfg.vocab_size].to_vec(),
            Vec::new(),
            Vec::new(),
        ),
        GpuLogitReadout::GreedyArgmax => (
            Vec::new(),
            Vec::new(),
            collect_greedy_argmax_ids(&sc.h_sample_idx[..n_lr], cfg.vocab_size)?,
        ),
        GpuLogitReadout::CompactWithZ { .. } => (
            Vec::new(),
            sc.h_compact_out[..n_lr].to_vec(),
            Vec::new(),
        ),
        GpuLogitReadout::Hist1024 { .. } => (Vec::new(), Vec::new(), Vec::new()),
    };

    if collect_checkpoints {
        checkpoints.insert("result_norm".to_string(), sc.h_h_final[..m * d].to_vec());
        if n_lr > 0 && !logits.is_empty() {
            checkpoints.insert("result_output".to_string(), logits.clone());
        }
    }

    Ok(GpuBatchOutput {
        h_finals: sc.h_h_final[..m * d].to_vec(),
        logits,
        compact_wires,
        argmax_ids,
        checkpoints,
        timings,
    })
}

#[derive(Clone, Copy)]
enum MtpLogitsMode<'a> {
    None,
    Full,
    Shortlist(&'a GpuMtpDraftShortlist),
}

impl<'a> MtpLogitsMode<'a> {
    #[inline]
    fn graph_tag(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Full | Self::Shortlist(GpuMtpDraftShortlist::Full) => 1,
            Self::Shortlist(GpuMtpDraftShortlist::Prefix(_)) => 2,
            Self::Shortlist(GpuMtpDraftShortlist::Custom { .. }) => 3,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mtp_layer_to_logits_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    pool: Option<&PinnedWorkerPool>,
    token_id: u32,
    prev_h_dptr: CUdeviceptr,
    precision: CpuMoePrecision,
    logits_mode: MtpLogitsMode<'_>,
    timings: &mut GpuStepTimings,
    stream: &CudaStream,
) -> Result<(), String> {
    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    let dl = cfg.moe_latent_size;
    let tok = token_id as usize;
    if tok >= cfg.vocab_size {
        return Err(format!(
            "forward_mtp_step_gpu token_id {tok} >= vocab_size {}",
            cfg.vocab_size
        ));
    }
    if slot >= slot_pool.max_slots {
        return Err(format!(
            "forward_mtp_step_gpu slot {slot} >= max_slots {}",
            slot_pool.max_slots
        ));
    }
    let pos = slot_pool.mtp_seq_len[slot];
    if pos >= slot_pool.max_context {
        return Err(format!(
            "forward_mtp_step_gpu mtp_seq_len {} >= max_context {}",
            pos, slot_pool.max_context
        ));
    }
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| "GPU model has no MTP blk.M weights".to_string())?;
    let (k_cache, v_cache, idx_cache) = match (
        &slot_pool.mtp_k_caches[slot],
        &slot_pool.mtp_v_caches[slot],
        &slot_pool.mtp_idx_k_caches[slot],
    ) {
        (Some(k), Some(v), Some(i)) => (k.as_device_ptr(), v.as_device_ptr(), i.as_device_ptr()),
        _ => return Err("GPU slot has no MTP KV caches".to_string()),
    };

    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let gemm = sc.gemm_ctx(cublas);
    let can_graph = graphs.is_enabled();

    token_embd.dequant_row(tok, &mut sc.h_emb[..d])?;
    sc.d_emb.upload_at_async(0, &sc.h_emb[..d], stream)?;
    sc.h_pos[0] = pos as i32;
    sc.d_pos.upload_at_async(0, &sc.h_pos[..1], stream)?;

    let eh_q8 = if mtp.nextn_eh_proj.uses_q8_1_act() && d % 32 == 0 {
        x_q8
    } else {
        0
    };
    let pre_route_q8 = d % 32 == 0
        && (mtp.moe.ffn_latent_down.uses_q8_1_act()
            || mtp.moe.ffn_gate_inp.uses_q8_1_act());
    let step_tag_opt = if prev_h_dptr == sc.d_mtp_prev_h.as_device_ptr() {
        Some(1u8)
    } else if prev_h_dptr == sc.d_h_final.as_device_ptr() {
        Some(0u8)
    } else {
        None
    };
    run_maybe_graphed(
        graphs,
        can_graph && step_tag_opt.is_some(),
        GraphSegmentKey::MtpPreRoute {
            step_from_prev_h: step_tag_opt.unwrap_or(0),
        },
        stream,
        |s| {
            ptx.mtp_concat_rmsnorm_eh(
                sc.d_emb.as_device_ptr(),
                prev_h_dptr,
                mtp.nextn_enorm.as_device_ptr(),
                mtp.nextn_hnorm.as_device_ptr(),
                sc.d_mtp_eh.as_device_ptr(),
                eh_q8,
                1,
                d,
                cfg.rms_eps,
                s,
            )?;
            if eh_q8 != 0 {
                mtp.nextn_eh_proj.gemv_from_q8_1(
                    ptx,
                    sc.d_mtp_eh.as_device_ptr(),
                    x_q8,
                    sc.d_mtp_x.as_device_ptr(),
                    1,
                    s,
                )?;
            } else {
                mtp.nextn_eh_proj.gemv(
                    ptx,
                    sc.d_mtp_eh.as_device_ptr(),
                    x_q8,
                    sc.d_mtp_x.as_device_ptr(),
                    1,
                    s,
                )?;
            }
            if let Some(pre_norm) = &mtp.moe.ffn_pre_exp_norm {
                if pre_route_q8 {
                    ptx.rmsnorm_q8_1(
                        sc.d_mtp_x.as_device_ptr(),
                        pre_norm.as_device_ptr(),
                        sc.d_shortcut.as_device_ptr(),
                        x_q8,
                        1,
                        d,
                        cfg.rms_eps,
                        s,
                    )?;
                } else {
                    ptx.rmsnorm_f32(
                        sc.d_mtp_x.as_device_ptr(),
                        pre_norm.as_device_ptr(),
                        sc.d_shortcut.as_device_ptr(),
                        1,
                        d,
                        cfg.rms_eps,
                        s,
                    )?;
                }
                launch_moe_route_and_z_gpu(
                    ptx,
                    &gemm,
                    cfg,
                    &mtp.moe,
                    sc.d_shortcut.as_device_ptr(),
                    pre_route_q8,
                    1,
                    sc,
                    s,
                )?;
            }
            Ok(())
        },
    )?;

    let joined_shortcut: Option<(GpuHitPlan, bool)> = {
        let shortcut_state = if mtp.moe.ffn_pre_exp_norm.is_some() {
            let prep = download_and_plan_moe_batch(
                cfg,
                weights,
                vcache,
                &mtp.moe,
                1,
                sc,
                &mut cpu_work.h_z_lat,
                false,
                stream,
            )?;
            vcache.record_routing_counts(mtp.moe.moe_idx, &sc.h_all_eids);
            if let GpuHitPlan::M1(desc) = prep.gpu_plan {
                timings.vram_hits = timings.vram_hits.saturating_add(desc.n_hits as u64);
            }
            let cpu_flight = InFlightCpuMoe::spawn(
                cpu_work.async_runner.as_mut(),
                arena,
                dax,
                pool,
                mtp.layer_idx,
                1,
                dl,
                &cpu_work.h_z_lat,
                &sc.h_cpu_miss_m1,
                &sc.h_cpu_miss_routes,
                precision,
                cfg.relu2_tanh_clamp,
            )?;
            launch_gpu_moe_hits(ptx, cfg, weights, &mtp.moe, prep.gpu_plan, 1, sc, stream)?;
            Some((prep.gpu_plan, cpu_flight))
        } else {
            None
        };

        let mtp_qkv_q8 = d % 32 == 0 && mqa_has_q8_proj(&mtp.mixer);
        run_maybe_graphed(graphs, can_graph, GraphSegmentKey::MtpQkv, stream, |s| {
            if mtp_qkv_q8 {
                ptx.rmsnorm_q8_1(
                    sc.d_mtp_x.as_device_ptr(),
                    mtp.attn_norm.as_device_ptr(),
                    sc.d_cur.as_device_ptr(),
                    x_q8,
                    1,
                    d,
                    cfg.rms_eps,
                    s,
                )?;
            } else {
                ptx.rmsnorm_f32(
                    sc.d_mtp_x.as_device_ptr(),
                    mtp.attn_norm.as_device_ptr(),
                    sc.d_cur.as_device_ptr(),
                    1,
                    d,
                    cfg.rms_eps,
                    s,
                )?;
            }
            run_mqa_pre_attn_gpu(
                ptx,
                &gemm,
                cfg,
                &mtp.mixer,
                1,
                sc.d_cur.as_device_ptr(),
                mtp_qkv_q8,
                sc,
                s,
            )
        })?;

        if pos + 1 > cfg.indexer_top_k {
            ptx.layernorm_f32(
                sc.d_cur.as_device_ptr(),
                mtp.mixer.idx_q_norm_w.as_device_ptr(),
                mtp.mixer.idx_q_norm_b.as_device_ptr(),
                sc.d_idx_q_ln.as_device_ptr(),
                1,
                d,
                cfg.ln_eps,
                stream,
            )?;
            mtp.mixer.idx_attn_q_b.gemv(
                ptx,
                sc.d_idx_q_ln.as_device_ptr(),
                x_q8,
                sc.d_idx_q.as_device_ptr(),
                1,
                stream,
            )?;
            mtp.mixer.idx_proj.gemv(
                ptx,
                sc.d_cur.as_device_ptr(),
                x_q8,
                sc.d_idx_w.as_device_ptr(),
                1,
                stream,
            )?;
        }
        run_mqa_single_cache_attn_gpu(
            ptx,
            cfg,
            k_cache,
            v_cache,
            idx_cache,
            slot_pool.kv_quant,
            sc.d_q.as_device_ptr(),
            sc.d_k.as_device_ptr(),
            sc.d_v.as_device_ptr(),
            sc.d_idx_k_ln.as_device_ptr(),
            sc.d_idx_q.as_device_ptr(),
            sc.d_idx_w.as_device_ptr(),
            sc.d_pos.as_device_ptr(),
            sc.d_mqa_out.as_device_ptr(),
            1,
            pos,
            sc,
            stream,
        )?;

        let shexp_q8 = d % 32 == 0 && mtp.moe.ffn_up_shexp.uses_q8_1_act();
        run_maybe_graphed(
            graphs,
            can_graph,
            GraphSegmentKey::MtpPostAndShexp,
            stream,
            |s| {
                mtp.mixer.attn_output.gemv(
                    ptx,
                    sc.d_mqa_out.as_device_ptr(),
                    x_q8,
                    sc.d_mixer_out.as_device_ptr(),
                    1,
                    s,
                )?;
                ptx.add2_f32(
                    sc.d_mtp_x.as_device_ptr(),
                    sc.d_mixer_out.as_device_ptr(),
                    sc.d_mtp_res.as_device_ptr(),
                    d,
                    s,
                )?;
                if shexp_q8 {
                    ptx.rmsnorm_q8_1(
                        sc.d_mtp_res.as_device_ptr(),
                        mtp.moe.ffn_norm.as_device_ptr(),
                        sc.d_cur.as_device_ptr(),
                        x_q8,
                        1,
                        d,
                        cfg.rms_eps,
                        s,
                    )?;
                } else {
                    ptx.rmsnorm_f32(
                        sc.d_mtp_res.as_device_ptr(),
                        mtp.moe.ffn_norm.as_device_ptr(),
                        sc.d_cur.as_device_ptr(),
                        1,
                        d,
                        cfg.rms_eps,
                        s,
                    )?;
                }
                launch_gpu_shared_expert(
                    ptx,
                    &gemm,
                    cfg,
                    &mtp.moe,
                    sc.d_cur.as_device_ptr(),
                    shexp_q8,
                    1,
                    false,
                    sc,
                    s,
                )
            },
        )?;

        match shortcut_state {
            Some((plan, cpu_flight)) => {
                let has_miss = cpu_flight.join(&mut cpu_work.h_cpu_miss_lat[..dl], timings)?;
                Some((plan, has_miss))
            }
            None => None,
        }
    };
    let (plan, has_cpu_miss) = if let Some(res) = joined_shortcut {
        res
    } else {
        let prep = prepare_moe_routing_and_z_batch(
            ptx,
            &gemm,
            cfg,
            weights,
            vcache,
            &mtp.moe,
            sc.d_cur.as_device_ptr(),
            1,
            None,
            sc,
            &mut cpu_work.h_z_lat,
            false,
            stream,
        )?;
        vcache.record_routing_counts(mtp.moe.moe_idx, &sc.h_all_eids);
        if let GpuHitPlan::M1(desc) = prep.gpu_plan {
            timings.vram_hits = timings.vram_hits.saturating_add(desc.n_hits as u64);
        }
        let cpu_flight = InFlightCpuMoe::spawn(
            cpu_work.async_runner.as_mut(),
            arena,
            dax,
            pool,
            mtp.layer_idx,
            1,
            dl,
            &cpu_work.h_z_lat,
            &sc.h_cpu_miss_m1,
            &sc.h_cpu_miss_routes,
            precision,
            cfg.relu2_tanh_clamp,
        )?;
        launch_gpu_moe_hits(ptx, cfg, weights, &mtp.moe, prep.gpu_plan, 1, sc, stream)?;
        let has_miss = cpu_flight.join(&mut cpu_work.h_cpu_miss_lat[..dl], timings)?;
        (prep.gpu_plan, has_miss)
    };

    if has_cpu_miss {
        sc.d_cpu_miss_lat
            .upload_at_async(0, &cpu_work.h_cpu_miss_lat[..dl], stream)?;
    }
    run_maybe_graphed(
        graphs,
        can_graph,
        GraphSegmentKey::MtpCombineHead {
            compute_logits: logits_mode.graph_tag(),
            has_cpu_miss: u8::from(has_cpu_miss),
        },
        stream,
        |s| {
            launch_moe_combine_kernels_gpu(
                ptx,
                &gemm,
                cfg,
                &mtp.moe,
                plan,
                has_cpu_miss,
                1,
                false,
                sc,
                s,
            )?;
            ptx.add_inplace_f32(
                sc.d_mtp_res.as_device_ptr(),
                sc.d_ffn_out.as_device_ptr(),
                d,
                s,
            )?;
            let want_logits = !matches!(logits_mode, MtpLogitsMode::None);
            let want_q8 = want_logits && d % 32 == 0 && weights.output.uses_q8_1_act();
            if want_q8 {
                ptx.rmsnorm_q8_1(
                    sc.d_mtp_res.as_device_ptr(),
                    mtp.nextn_shared_head_norm.as_device_ptr(),
                    sc.d_h_final.as_device_ptr(),
                    x_q8,
                    1,
                    d,
                    cfg.rms_eps,
                    s,
                )?;
            } else {
                ptx.rmsnorm_f32(
                    sc.d_mtp_res.as_device_ptr(),
                    mtp.nextn_shared_head_norm.as_device_ptr(),
                    sc.d_h_final.as_device_ptr(),
                    1,
                    d,
                    cfg.rms_eps,
                    s,
                )?;
            }
            match logits_mode {
                MtpLogitsMode::None => Ok(()),
                MtpLogitsMode::Full | MtpLogitsMode::Shortlist(GpuMtpDraftShortlist::Full) => {
                    if want_q8 {
                        weights.output.gemv_from_q8_1(
                            ptx,
                            sc.d_h_final.as_device_ptr(),
                            x_q8,
                            sc.d_logits.as_device_ptr(),
                            1,
                            s,
                        )
                    } else {
                        weights.output.gemv(
                            ptx,
                            sc.d_h_final.as_device_ptr(),
                            x_q8,
                            sc.d_logits.as_device_ptr(),
                            1,
                            s,
                        )
                    }
                }
                MtpLogitsMode::Shortlist(GpuMtpDraftShortlist::Prefix(rows_limit)) => {
                    let lim = (*rows_limit).min(cfg.vocab_size).max(1);
                    weights.output.gemv_prefix_from_q8_1(
                        ptx,
                        sc.d_h_final.as_device_ptr(),
                        x_q8,
                        want_q8,
                        sc.d_logits.as_device_ptr(),
                        1,
                        lim,
                        s,
                    )
                }
                MtpLogitsMode::Shortlist(GpuMtpDraftShortlist::Custom { h_ids, d_ids }) => {
                    weights.output.gemv_shortlist_from_q8_1(
                        ptx,
                        sc.d_h_final.as_device_ptr(),
                        x_q8,
                        want_q8,
                        d_ids.as_device_ptr(),
                        h_ids.len(),
                        sc.d_logits.as_device_ptr(),
                        1,
                        s,
                    )
                }
            }
        },
    )?;

    slot_pool.mtp_seq_len[slot] += 1;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn calibrate_mtp_routing_step_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    pool: Option<&PinnedWorkerPool>,
    token_id: u32,
    prev_h: &[f32],
    precision: CpuMoePrecision,
    stream: &CudaStream,
) -> Result<GpuStepTimings, String> {
    let d = weights.cfg.n_embd;
    if prev_h.len() != d {
        return Err(format!(
            "calibrate_mtp_routing_step_gpu prev_h len {} != n_embd {d}",
            prev_h.len()
        ));
    }
    sc.h_mtp_prev_h[..d].copy_from_slice(prev_h);
    sc.d_mtp_prev_h
        .upload_at_async(0, &sc.h_mtp_prev_h[..d], stream)?;
    let mut timings = GpuStepTimings::default();
    run_mtp_layer_to_logits_gpu(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        slot,
        sc,
        cpu_work,
        graphs,
        pool,
        token_id,
        sc.d_mtp_prev_h.as_device_ptr(),
        precision,
        MtpLogitsMode::None,
        &mut timings,
        stream,
    )?;
    stream.synchronize()?;
    Ok(timings)
}

#[allow(clippy::too_many_arguments)]
pub fn forward_mtp_step_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    pool: Option<&PinnedWorkerPool>,
    token_id: u32,
    prev_h: &[f32],
    precision: CpuMoePrecision,
    stream: &CudaStream,
) -> Result<(Vec<f32>, Vec<f32>, GpuStepTimings), String> {
    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    if prev_h.len() != d {
        return Err(format!(
            "forward_mtp_step_gpu prev_h len {} != n_embd {d}",
            prev_h.len()
        ));
    }
    sc.h_mtp_prev_h[..d].copy_from_slice(prev_h);
    sc.d_mtp_prev_h
        .upload_at_async(0, &sc.h_mtp_prev_h[..d], stream)?;
    let mut timings = GpuStepTimings::default();
    run_mtp_layer_to_logits_gpu(
        ptx,
        cublas,
        weights,
        token_embd,
        arena,
        dax,
        vcache,
        slot_pool,
        slot,
        sc,
        cpu_work,
        graphs,
        pool,
        token_id,
        sc.d_mtp_prev_h.as_device_ptr(),
        precision,
        MtpLogitsMode::Full,
        &mut timings,
        stream,
    )?;
    sc.d_h_final
        .download_at_async(0, &mut sc.h_h_final[..d], stream)?;
    sc.d_logits
        .download_at_async(0, &mut sc.h_logits[..cfg.vocab_size], stream)?;
    stream.synchronize()?;
    Ok((
        sc.h_h_final[..d].to_vec(),
        sc.h_logits[..cfg.vocab_size].to_vec(),
        timings,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn draft_mtp_greedy_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    pool: Option<&PinnedWorkerPool>,
    anchor_tok: i32,
    initial_h: &[f32],
    depth: usize,
    precision: CpuMoePrecision,
    shortlist: &GpuMtpDraftShortlist,
    stream: &CudaStream,
) -> Result<(Vec<i32>, GpuStepTimings), String> {
    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    if depth == 0 {
        return Ok((Vec::new(), GpuStepTimings::default()));
    }
    if initial_h.len() != d {
        return Err(format!(
            "draft_mtp_greedy_gpu initial_h len {} != n_embd {d}",
            initial_h.len()
        ));
    }
    if slot >= slot_pool.max_slots {
        return Err(format!(
            "draft_mtp_greedy_gpu slot {slot} >= max_slots {}",
            slot_pool.max_slots
        ));
    }
    let saved_mtp_len = slot_pool.mtp_seq_len[slot];
    sc.h_mtp_prev_h[..d].copy_from_slice(initial_h);
    sc.d_mtp_prev_h
        .upload_at_async(0, &sc.h_mtp_prev_h[..d], stream)?;

    let eff_vocab = shortlist.effective_vocab(cfg.vocab_size);
    let n_blocks = eff_vocab.div_ceil(2048).clamp(1, GPU_SAMPLE_BLOCKS_MAX);
    let mut drafts = Vec::with_capacity(depth);
    let mut timings = GpuStepTimings::default();
    let mut cur_tok = anchor_tok;

    let res: Result<(), String> = (|| {
        for step in 0..depth {
            let tok_u32 = u32::try_from(cur_tok)
                .map_err(|_| format!("negative MTP draft input token {cur_tok}"))?;
            let prev_h_dptr = if step == 0 {
                sc.d_mtp_prev_h.as_device_ptr()
            } else {
                sc.d_h_final.as_device_ptr()
            };
            run_mtp_layer_to_logits_gpu(
                ptx,
                cublas,
                weights,
                token_embd,
                arena,
                dax,
                vcache,
                slot_pool,
                slot,
                sc,
                cpu_work,
                graphs,
                pool,
                tok_u32,
                prev_h_dptr,
                precision,
                MtpLogitsMode::Shortlist(shortlist),
                &mut timings,
                stream,
            )?;
            ptx.argmax_logits(
                sc.d_logits.as_device_ptr(),
                sc.d_sample_part_val.as_device_ptr(),
                sc.d_sample_part_idx.as_device_ptr(),
                sc.d_sample_out_idx.as_device_ptr(),
                sc.d_sample_out_val.as_device_ptr(),
                1,
                eff_vocab,
                n_blocks,
                stream,
            )?;
            sc.d_sample_out_idx
                .download_at_async(0, &mut sc.h_sample_idx[..1], stream)?;
            stream.synchronize()?;
            cur_tok = shortlist.remap_id(sc.h_sample_idx[0])?;
            drafts.push(cur_tok);
        }
        Ok(())
    })();

    slot_pool.mtp_seq_len[slot] = saved_mtp_len;
    res?;
    Ok((drafts, timings))
}

#[allow(clippy::too_many_arguments)]
pub fn draft_mtp_stochastic_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    vcache: &mut NemoChonkVcache,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    cpu_work: &mut GpuCpuMoeWork,
    graphs: &mut NemoChonkDecodeGraphs,
    pool: Option<&PinnedWorkerPool>,
    anchor_tok: i32,
    depth: usize,
    sampling: &SamplingParams,
    rng_state: &mut u64,
    precision: CpuMoePrecision,
    shortlist: &GpuMtpDraftShortlist,
    stream: &CudaStream,
) -> Result<(Vec<DraftCandidate>, GpuStepTimings), String> {
    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    if depth == 0 {
        return Ok((Vec::new(), GpuStepTimings::default()));
    }
    if slot >= slot_pool.max_slots {
        return Err(format!(
            "draft_mtp_stochastic_gpu slot {slot} >= max_slots {}",
            slot_pool.max_slots
        ));
    }
    let saved_mtp_len = slot_pool.mtp_seq_len[slot];
    sc.h_mtp_prev_h[..d].copy_from_slice(&slot_pool.last_h_final[slot]);
    sc.d_mtp_prev_h
        .upload_at_async(0, &sc.h_mtp_prev_h[..d], stream)?;

    let eff_vocab = shortlist.effective_vocab(cfg.vocab_size);
    let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
    let use_gpu_topk = !is_greedy
        && ((sampling.top_k > 0 && sampling.top_k <= NC_LOGITS_TOPK_MAX)
            || (sampling.top_k == 0 && sampling.temperature <= 1.2));
    let eff_k = if sampling.top_k > 0 {
        sampling.top_k.min(NC_LOGITS_TOPK_MAX)
    } else {
        NC_LOGITS_TOPK_MAX
    }
    .min(eff_vocab)
    .max(1);
    let n_blocks = eff_vocab.div_ceil(2048).clamp(1, GPU_SAMPLE_BLOCKS_MAX);

    let mut cands = Vec::with_capacity(depth);
    let mut timings = GpuStepTimings::default();
    let mut cur_tok = anchor_tok;

    let res: Result<(), String> = (|| {
        for step in 0..depth {
            let tok_u32 = u32::try_from(cur_tok)
                .map_err(|_| format!("negative MTP draft input token {cur_tok}"))?;
            let prev_h_dptr = if step == 0 {
                sc.d_mtp_prev_h.as_device_ptr()
            } else {
                sc.d_h_final.as_device_ptr()
            };
            run_mtp_layer_to_logits_gpu(
                ptx,
                cublas,
                weights,
                token_embd,
                arena,
                dax,
                vcache,
                slot_pool,
                slot,
                sc,
                cpu_work,
                graphs,
                pool,
                tok_u32,
                prev_h_dptr,
                precision,
                MtpLogitsMode::Shortlist(shortlist),
                &mut timings,
                stream,
            )?;
            let cand = if is_greedy {
                ptx.argmax_logits(
                    sc.d_logits.as_device_ptr(),
                    sc.d_sample_part_val.as_device_ptr(),
                    sc.d_sample_part_idx.as_device_ptr(),
                    sc.d_sample_out_idx.as_device_ptr(),
                    sc.d_sample_out_val.as_device_ptr(),
                    1,
                    eff_vocab,
                    n_blocks,
                    stream,
                )?;
                sc.d_sample_out_idx
                    .download_at_async(0, &mut sc.h_sample_idx[..1], stream)?;
                stream.synchronize()?;
                let tok = shortlist.remap_id(sc.h_sample_idx[0])?;
                DraftCandidate {
                    token_id: tok,
                    q_dist: vec![(tok, 1.0)],
                }
            } else if use_gpu_topk {
                ptx.logits_topk(
                    sc.d_logits.as_device_ptr(),
                    sc.d_sample_part_val.as_device_ptr(),
                    sc.d_sample_part_idx.as_device_ptr(),
                    sc.d_sample_out_val.as_device_ptr(),
                    sc.d_sample_out_idx.as_device_ptr(),
                    1,
                    eff_vocab,
                    eff_k,
                    n_blocks,
                    stream,
                )?;
                sc.d_sample_out_val
                    .download_at_async(0, &mut sc.h_sample_val[..eff_k], stream)?;
                sc.d_sample_out_idx
                    .download_at_async(0, &mut sc.h_sample_idx[..eff_k], stream)?;
                stream.synchronize()?;
                if matches!(shortlist, GpuMtpDraftShortlist::Custom { .. }) {
                    for id_slot in &mut sc.h_sample_idx[..eff_k] {
                        if *id_slot >= 0 {
                            *id_slot = shortlist.remap_id(*id_slot)?;
                        }
                    }
                }
                sample_draft_from_topk(
                    &sc.h_sample_val[..eff_k],
                    &sc.h_sample_idx[..eff_k],
                    sampling,
                    rng_state,
                )?
            } else {
                sc.d_logits
                    .download_at_async(0, &mut sc.h_logits[..eff_vocab], stream)?;
                stream.synchronize()?;
                let mut raw_cand =
                    sample_draft_candidate(&sc.h_logits[..eff_vocab], sampling, rng_state)?;
                if matches!(shortlist, GpuMtpDraftShortlist::Custom { .. }) {
                    raw_cand.token_id = shortlist.remap_id(raw_cand.token_id)?;
                    for (id, _) in &mut raw_cand.q_dist {
                        *id = shortlist.remap_id(*id)?;
                    }
                }
                raw_cand
            };
            cur_tok = cand.token_id;
            cands.push(cand);
        }
        Ok(())
    })();

    slot_pool.mtp_seq_len[slot] = saved_mtp_len;
    res?;
    Ok((cands, timings))
}

#[allow(clippy::too_many_arguments)]
pub fn forward_mtp_kv_catchup_batch_gpu(
    ptx: &NemoChonkPtx,
    cublas: Option<&CublasHandle>,
    weights: &GpuModelWeights,
    token_embd: &RawWeightMatrix,
    slot_pool: &mut GpuSlotPool,
    slot: usize,
    sc: &mut GpuScratch,
    tokens: &[u32],
    prev_hs: &[f32],
    stream: &CudaStream,
) -> Result<(), String> {
    let m = tokens.len();
    if m == 0 {
        return Ok(());
    }
    if m > sc.mtp_max_batch {
        return Err(format!(
            "forward_mtp_kv_catchup_batch_gpu m={m} exceeds mtp_max_batch={}",
            sc.mtp_max_batch
        ));
    }
    let cfg = &weights.cfg;
    let d = cfg.n_embd;
    if prev_hs.len() != m * d {
        return Err(format!(
            "forward_mtp_kv_catchup_batch_gpu prev_hs len {} != {}",
            prev_hs.len(),
            m * d
        ));
    }
    if slot >= slot_pool.max_slots {
        return Err(format!(
            "forward_mtp_kv_catchup_batch_gpu slot {slot} >= max_slots {}",
            slot_pool.max_slots
        ));
    }
    let start_pos = slot_pool.mtp_seq_len[slot];
    if start_pos + m > slot_pool.max_context {
        return Err(format!(
            "forward_mtp_kv_catchup_batch_gpu {}..{} exceeds max_context {}",
            start_pos,
            start_pos + m,
            slot_pool.max_context
        ));
    }
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| "GPU model has no MTP blk.M weights".to_string())?;
    let (k_cache, v_cache, idx_cache) = match (
        &slot_pool.mtp_k_caches[slot],
        &slot_pool.mtp_v_caches[slot],
        &slot_pool.mtp_idx_k_caches[slot],
    ) {
        (Some(k), Some(v), Some(i)) => (k.as_device_ptr(), v.as_device_ptr(), i.as_device_ptr()),
        _ => return Err("GPU slot has no MTP KV caches".to_string()),
    };

    let x_q8 = sc.d_x_q8_1.as_device_ptr();
    let gemm = sc.gemm_ctx(cublas);

    for (t, &tok_u) in tokens.iter().enumerate() {
        let tok = tok_u as usize;
        if tok >= cfg.vocab_size {
            return Err(format!(
                "forward_mtp_kv_catchup_batch_gpu token_id {tok} >= vocab_size {}",
                cfg.vocab_size
            ));
        }
        token_embd.dequant_row(tok, &mut sc.h_emb[t * d..(t + 1) * d])?;
        sc.h_pos[t] = (start_pos + t) as i32;
    }
    sc.d_emb.upload_at_async(0, &sc.h_emb[..m * d], stream)?;
    sc.h_mtp_prev_h[..m * d].copy_from_slice(prev_hs);
    sc.d_mtp_prev_h
        .upload_at_async(0, &sc.h_mtp_prev_h[..m * d], stream)?;
    sc.d_pos.upload_at_async(0, &sc.h_pos[..m], stream)?;

    let eh_q8 = if m < 16 && d % 32 == 0 && mtp.nextn_eh_proj.uses_q8_1_act() {
        x_q8
    } else {
        0
    };
    ptx.mtp_concat_rmsnorm_eh(
        sc.d_emb.as_device_ptr(),
        sc.d_mtp_prev_h.as_device_ptr(),
        mtp.nextn_enorm.as_device_ptr(),
        mtp.nextn_hnorm.as_device_ptr(),
        sc.d_mtp_eh.as_device_ptr(),
        eh_q8,
        m,
        d,
        cfg.rms_eps,
        stream,
    )?;

    mtp.nextn_eh_proj.gemm_or_gemv_from_q8_1(
        ptx,
        &gemm,
        sc.d_mtp_eh.as_device_ptr(),
        x_q8,
        eh_q8 != 0,
        sc.d_mtp_x.as_device_ptr(),
        m,
        stream,
    )?;

    let want_q8 = m < 16
        && d % 32 == 0
        && (mtp.mixer.attn_k.uses_q8_1_act()
            || mtp.mixer.attn_v.uses_q8_1_act()
            || mtp.mixer.idx_attn_k.uses_q8_1_act());
    if want_q8 {
        ptx.rmsnorm_q8_1(
            sc.d_mtp_x.as_device_ptr(),
            mtp.attn_norm.as_device_ptr(),
            sc.d_cur.as_device_ptr(),
            x_q8,
            m,
            d,
            cfg.rms_eps,
            stream,
        )?;
    } else {
        ptx.rmsnorm_f32(
            sc.d_mtp_x.as_device_ptr(),
            mtp.attn_norm.as_device_ptr(),
            sc.d_cur.as_device_ptr(),
            m,
            d,
            cfg.rms_eps,
            stream,
        )?;
    }

    let need_split2 = mtp.mixer.attn_k.ty == GgmlType::BF16
        || mtp.mixer.attn_v.ty == GgmlType::BF16
        || mtp.mixer.idx_attn_k.ty == GgmlType::BF16;
    let shared_f16 = prepare_shared_f16(
        ptx,
        &gemm,
        sc.d_cur.as_device_ptr(),
        m,
        d,
        need_split2,
        stream,
    )?;

    mtp.mixer.attn_k.gemm_or_gemv_from_shared(
        ptx,
        &gemm,
        sc.d_cur.as_device_ptr(),
        shared_f16,
        x_q8,
        want_q8,
        sc.d_k.as_device_ptr(),
        m,
        stream,
    )?;
    mtp.mixer.attn_v.gemm_or_gemv_from_shared(
        ptx,
        &gemm,
        sc.d_cur.as_device_ptr(),
        shared_f16,
        x_q8,
        want_q8,
        sc.d_v.as_device_ptr(),
        m,
        stream,
    )?;
    mtp.mixer.idx_attn_k.gemm_or_gemv_from_shared(
        ptx,
        &gemm,
        sc.d_cur.as_device_ptr(),
        shared_f16,
        x_q8,
        want_q8,
        sc.d_idx_k.as_device_ptr(),
        m,
        stream,
    )?;
    ptx.layernorm_f32(
        sc.d_idx_k.as_device_ptr(),
        mtp.mixer.idx_k_norm_w.as_device_ptr(),
        mtp.mixer.idx_k_norm_b.as_device_ptr(),
        sc.d_idx_k_ln.as_device_ptr(),
        m,
        cfg.indexer_head_dim,
        cfg.ln_eps,
        stream,
    )?;

    match slot_pool.kv_quant {
        NemoChonkKvQuant::F16 => {
            ptx.kv_append_f16(
                sc.d_k.as_device_ptr(),
                sc.d_v.as_device_ptr(),
                k_cache,
                v_cache,
                sc.d_pos.as_device_ptr(),
                m,
                cfg.head_dim,
                stream,
            )?;
            ptx.kv_append_f16(
                sc.d_idx_k_ln.as_device_ptr(),
                0,
                idx_cache,
                0,
                sc.d_pos.as_device_ptr(),
                m,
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
                m,
                cfg.head_dim,
                stream,
            )?;
            ptx.kv_append_q8_0(
                sc.d_idx_k_ln.as_device_ptr(),
                0,
                idx_cache,
                0,
                sc.d_pos.as_device_ptr(),
                m,
                cfg.indexer_head_dim,
                stream,
            )?;
        }
    }

    stream.synchronize()?;
    slot_pool.mtp_seq_len[slot] = start_pos + m;
    Ok(())
}
