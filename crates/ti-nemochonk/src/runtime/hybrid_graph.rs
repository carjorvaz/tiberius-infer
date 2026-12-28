use std::sync::atomic::{fence, AtomicI32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaBuffer, CudaContext, CudaEvent, CudaMappedPinnedBuffer, CudaStream};

use crate::config::NemoChonkConfig;
use crate::cpu_moe::{
    plan_miss_coexec_with_config, split_miss_experts_by_multiplicity, BatchExpertRoute,
    CpuMoeBatchScratch, CpuMoePrecision, CpuMoeScratch, MissCoexecConfig,
    NemochonkCpuMoeDispatcher,
};
use crate::ptx::{NemoChonkPtx, NC_BLOCK_Q8_1_BYTES, NC_MOE_TOPK_MAX};
use crate::repack_r4::{
    moe_mid_sparse_alias_layout, NemochonkCpuArena, OptaneDaxDirectStore,
    MOE_MID_SPARSE_MASK_ALIGN_BYTES,
};

use super::gpu_exec::{GpuStepTimings, PinnedBuf, DECODE_BATCH_MAX, MAX_MQA_SPLITS};
use super::gpu_weights::{alloc_tracked, GpuFfnWeights, GpuModelWeights};

pub const DEFAULT_WHOLE_STEP_GRAPH_CACHE_CAP: usize = 64;
pub const WHOLE_GRAPH_SPARSE_KV_BUCKET_STEP: usize = 2048;
pub const WHOLE_GRAPH_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(30);
const WHOLE_GRAPH_EVENT_POLL_STRIDE: u32 = 4096;

const IO_MAX_MISS_SLOTS: usize = DECODE_BATCH_MAX * NC_MOE_TOPK_MAX;
const IO_OFF_READY: usize = 0;
const IO_OFF_DONE: usize = 64;
const IO_OFF_STEP_DONE: usize = 128;
const IO_OFF_N_MISSES: usize = 192;
const IO_OFF_MISS_EIDS: usize = 256;
const IO_OFF_MISS_TOKS: usize = IO_OFF_MISS_EIDS + IO_MAX_MISS_SLOTS * 4;
const IO_OFF_MISS_WEIGHTS: usize = IO_OFF_MISS_TOKS + IO_MAX_MISS_SLOTS * 4;
const IO_OFF_Z_LAT: usize = IO_OFF_MISS_WEIGHTS + IO_MAX_MISS_SLOTS * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WholeStepGraphKey {
    pub m: u16,
    pub slot_tag: u16,
    pub kv_bucket: u16,
    pub snap_cnt: u16,
    pub lora_active: u8,
    pub cache_prior_active: u8,
    pub engram_active: u8,
}

#[inline]
pub fn kv_bucket_for_max_n_kv(
    max_n_kv: usize,
    indexer_top_k: usize,
    max_context: usize,
) -> (u16, bool, usize, usize) {
    let capped = max_n_kv.min(max_context.max(1)).max(1);
    if capped <= indexer_top_k {
        let n_splits = if capped <= 128 {
            1
        } else {
            capped.div_ceil(256).clamp(1, MAX_MQA_SPLITS)
        };
        (n_splits as u16, false, capped, n_splits)
    } else {
        let bucketed = capped
            .div_ceil(WHOLE_GRAPH_SPARSE_KV_BUCKET_STEP)
            .saturating_mul(WHOLE_GRAPH_SPARSE_KV_BUCKET_STEP)
            .min(max_context.max(capped))
            .max(capped);
        let n_splits = if indexer_top_k <= 128 {
            1
        } else {
            indexer_top_k.div_ceil(256).clamp(1, MAX_MQA_SPLITS)
        };
        let b_idx = bucketed.div_ceil(WHOLE_GRAPH_SPARSE_KV_BUCKET_STEP);
        let bucket = 16u16.saturating_add(u16::try_from(b_idx).unwrap_or(u16::MAX - 16));
        (bucket, true, bucketed, n_splits)
    }
}

#[inline]
fn align_up_64(x: usize) -> Result<usize, String> {
    x.checked_add(63)
        .map(|v| v & !63)
        .ok_or_else(|| "NcHybridIoBlock 64-byte alignment overflow".to_string())
}

pub struct NcHybridIoBlock {
    buf: CudaMappedPinnedBuffer,
    max_m: usize,
    dl: usize,
    off_y_lat: usize,
}

impl NcHybridIoBlock {
    pub fn allocate(ctx: &CudaContext, max_m: usize, dl: usize) -> Result<Self, String> {
        let m_cap = max_m.clamp(1, DECODE_BATCH_MAX);
        let dl_cap = dl.max(32);
        let z_bytes = align_up_64(
            m_cap
                .checked_mul(dl_cap)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "NcHybridIoBlock z_lat byte overflow".to_string())?,
        )?;
        let off_y_lat = IO_OFF_Z_LAT
            .checked_add(z_bytes)
            .ok_or_else(|| "NcHybridIoBlock off_y_lat overflow".to_string())?;
        let total_bytes = off_y_lat
            .checked_add(z_bytes)
            .ok_or_else(|| "NcHybridIoBlock total byte overflow".to_string())?;
        let mut buf = ctx.alloc_mapped_pinned_bytes(total_bytes)?;
        if (buf.as_ptr() as usize) & 63 != 0 || (buf.as_device_ptr() & 63) != 0 {
            return Err(format!(
                "NcHybridIoBlock mapped pinned ptr {:p} / dptr 0x{:x} not 64-byte aligned",
                buf.as_ptr(),
                buf.as_device_ptr()
            ));
        }
        buf.as_mut_slice().fill(0);
        Ok(Self {
            buf,
            max_m: m_cap,
            dl: dl_cap,
            off_y_lat,
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.buf.bytes()
    }

    #[inline]
    pub fn d_io_ready(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + IO_OFF_READY as u64
    }

    #[inline]
    pub fn d_io_done(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + IO_OFF_DONE as u64
    }

    #[inline]
    pub fn d_io_step_done(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + IO_OFF_STEP_DONE as u64
    }

    #[inline]
    pub fn d_io_n_misses(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + IO_OFF_N_MISSES as u64
    }

    #[inline]
    pub fn d_io_miss_eids(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + IO_OFF_MISS_EIDS as u64
    }

    #[inline]
    pub fn d_io_miss_toks(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + IO_OFF_MISS_TOKS as u64
    }

    #[inline]
    pub fn d_io_miss_weights(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + IO_OFF_MISS_WEIGHTS as u64
    }

    #[inline]
    pub fn d_io_z_lat(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + IO_OFF_Z_LAT as u64
    }

    #[inline]
    pub fn d_io_y_lat(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + self.off_y_lat as u64
    }

    #[inline]
    fn atomic_u64_at(&self, byte_off: usize) -> &AtomicU64 {
        // SAFETY: byte_off is 64-byte aligned, within self.buf.bytes(), and mapped pinned memory stays live for &self.
        unsafe { &*(self.buf.as_ptr().add(byte_off) as *const AtomicU64) }
    }

    #[inline]
    fn atomic_i32_at(&self, byte_off: usize) -> &AtomicI32 {
        // SAFETY: byte_off is 64-byte aligned, within self.buf.bytes(), and mapped pinned memory stays live for &self.
        unsafe { &*(self.buf.as_ptr().add(byte_off) as *const AtomicI32) }
    }

    #[inline]
    pub fn reset_for_step(&self) {
        self.atomic_i32_at(IO_OFF_N_MISSES).store(0, Ordering::Relaxed);
        self.atomic_u64_at(IO_OFF_READY).store(0, Ordering::Relaxed);
        self.atomic_u64_at(IO_OFF_DONE).store(0, Ordering::Relaxed);
        self.atomic_u64_at(IO_OFF_STEP_DONE).store(0, Ordering::Release);
        fence(Ordering::SeqCst);
    }

    #[inline]
    pub fn load_ready_acquire(&self) -> u64 {
        self.atomic_u64_at(IO_OFF_READY).load(Ordering::Acquire)
    }

    #[inline]
    pub fn store_done_release(&self, v: u64) {
        fence(Ordering::Release);
        self.atomic_u64_at(IO_OFF_DONE).store(v, Ordering::Release);
    }

    #[inline]
    pub fn load_step_done_acquire(&self) -> u64 {
        self.atomic_u64_at(IO_OFF_STEP_DONE).load(Ordering::Acquire)
    }

    #[inline]
    pub fn load_n_misses_acquire(&self) -> i32 {
        self.atomic_i32_at(IO_OFF_N_MISSES).load(Ordering::Acquire)
    }

    pub fn read_miss_m1(
        &self,
        n_misses: usize,
        n_expert: usize,
        dst: &mut Vec<(usize, f32)>,
    ) -> Result<(), String> {
        if n_misses > NC_MOE_TOPK_MAX || n_misses > IO_MAX_MISS_SLOTS {
            return Err(format!("NcHybridIoBlock M1 n_misses={n_misses} out of bounds"));
        }
        dst.clear();
        // SAFETY: IO_OFF_MISS_EIDS and IO_OFF_MISS_WEIGHTS are 64-byte aligned and sized for IO_MAX_MISS_SLOTS elements.
        let (eids, wts) = unsafe {
            (
                core::slice::from_raw_parts(
                    self.buf.as_ptr().add(IO_OFF_MISS_EIDS) as *const i32,
                    n_misses,
                ),
                core::slice::from_raw_parts(
                    self.buf.as_ptr().add(IO_OFF_MISS_WEIGHTS) as *const f32,
                    n_misses,
                ),
            )
        };
        for i in 0..n_misses {
            let eid_i = eids[i];
            if eid_i < 0 || (eid_i as usize) >= n_expert {
                return Err(format!(
                    "NcHybridIoBlock invalid M1 miss expert id {eid_i} (n_expert={n_expert})"
                ));
            }
            dst.push((eid_i as usize, wts[i]));
        }
        Ok(())
    }

    pub fn read_miss_batch(
        &self,
        n_misses: usize,
        m: usize,
        n_expert: usize,
        dst: &mut Vec<BatchExpertRoute>,
    ) -> Result<(), String> {
        if n_misses > IO_MAX_MISS_SLOTS {
            return Err(format!(
                "NcHybridIoBlock batch n_misses={n_misses} > {IO_MAX_MISS_SLOTS}"
            ));
        }
        dst.clear();
        // SAFETY: IO_OFF_MISS_{EIDS,TOKS,WEIGHTS} are 64-byte aligned and sized for IO_MAX_MISS_SLOTS elements.
        let (eids, toks, wts) = unsafe {
            (
                core::slice::from_raw_parts(
                    self.buf.as_ptr().add(IO_OFF_MISS_EIDS) as *const i32,
                    n_misses,
                ),
                core::slice::from_raw_parts(
                    self.buf.as_ptr().add(IO_OFF_MISS_TOKS) as *const i32,
                    n_misses,
                ),
                core::slice::from_raw_parts(
                    self.buf.as_ptr().add(IO_OFF_MISS_WEIGHTS) as *const f32,
                    n_misses,
                ),
            )
        };
        for i in 0..n_misses {
            let eid_i = eids[i];
            let tok_i = toks[i];
            if eid_i < 0 || (eid_i as usize) >= n_expert {
                return Err(format!(
                    "NcHybridIoBlock invalid batch miss expert id {eid_i} (n_expert={n_expert})"
                ));
            }
            if tok_i < 0 || (tok_i as usize) >= m {
                return Err(format!(
                    "NcHybridIoBlock invalid batch miss tok {tok_i} (m={m})"
                ));
            }
            dst.push(BatchExpertRoute {
                token_idx: tok_i as usize,
                slot_idx: i,
                expert_id: eid_i as usize,
                weight: wts[i],
            });
        }
        Ok(())
    }

    pub fn z_lat_slice(&self, m: usize, dl: usize) -> Result<&[f32], String> {
        if m > self.max_m || dl > self.dl {
            return Err(format!(
                "NcHybridIoBlock z_lat_slice m={m} dl={dl} exceeds cap ({}, {})",
                self.max_m, self.dl
            ));
        }
        let elems = m.saturating_mul(dl);
        // SAFETY: IO_OFF_Z_LAT is 64-byte aligned and covers at least m * dl f32 elements.
        Ok(unsafe {
            core::slice::from_raw_parts(self.buf.as_ptr().add(IO_OFF_Z_LAT) as *const f32, elems)
        })
    }

    pub fn y_lat_slice_mut(&mut self, m: usize, dl: usize) -> Result<&mut [f32], String> {
        if m > self.max_m || dl > self.dl {
            return Err(format!(
                "NcHybridIoBlock y_lat_slice_mut m={m} dl={dl} exceeds cap ({}, {})",
                self.max_m, self.dl
            ));
        }
        let elems = m.saturating_mul(dl);
        // SAFETY: off_y_lat is 64-byte aligned, exclusively borrowed via &mut self, and covers at least m * dl f32 elements.
        Ok(unsafe {
            core::slice::from_raw_parts_mut(
                self.buf.as_mut_ptr().add(self.off_y_lat) as *mut f32,
                elems,
            )
        })
    }

    pub fn z_and_y_lat_slices_mut(
        &mut self,
        m: usize,
        dl: usize,
    ) -> Result<(&[f32], &mut [f32]), String> {
        if m > self.max_m || dl > self.dl {
            return Err(format!(
                "NcHybridIoBlock z_and_y_lat_slices_mut m={m} dl={dl} exceeds cap ({}, {})",
                self.max_m, self.dl
            ));
        }
        let elems = m.saturating_mul(dl);
        let base = self.buf.as_mut_ptr();
        // SAFETY: IO_OFF_Z_LAT and off_y_lat are disjoint 64B-aligned regions within self.buf covering elems f32s each.
        unsafe {
            let z = core::slice::from_raw_parts(base.add(IO_OFF_Z_LAT) as *const f32, elems);
            let y = core::slice::from_raw_parts_mut(base.add(self.off_y_lat) as *mut f32, elems);
            Ok((z, y))
        }
    }
}

pub struct NcMissCoexecResources {
    pub coexec_stream: CudaStream,
    pub d_z_q8_1: CudaBuffer,
    pub d_mid_q8_1: CudaBuffer,
    pub d_y_lat: CudaBuffer,
    pub d_tok_ids: CudaBuffer,
    pub d_weights: CudaBuffer,
    pub h_y_lat: PinnedBuf<f32>,
    pub h_tok_ids: PinnedBuf<i32>,
    pub h_weights: PinnedBuf<f32>,
    pub expert_counts: Vec<(usize, usize)>,
    pub cpu_routes: Vec<BatchExpertRoute>,
    pub gpu_ranges: Vec<(usize, usize, usize)>,
    pub cfg: MissCoexecConfig,
    pub sparse_wdown: bool,
}

impl NcMissCoexecResources {
    #[allow(clippy::too_many_arguments)]
    pub fn allocate(
        ctx: &CudaContext,
        dl: usize,
        max_exp_ff: usize,
        sparse_wdown: bool,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Self, String> {
        let coexec_stream = ctx.new_stream()?;
        let z_q8_bytes = DECODE_BATCH_MAX
            .saturating_mul(dl.div_ceil(32))
            .saturating_mul(NC_BLOCK_Q8_1_BYTES);
        let mid_q8_bytes = DECODE_BATCH_MAX
            .saturating_mul(max_exp_ff.div_ceil(32))
            .saturating_mul(NC_BLOCK_Q8_1_BYTES);
        let mid_sparse_bytes = if sparse_wdown {
            let f32_b = DECODE_BATCH_MAX
                .saturating_mul(max_exp_ff.max(32))
                .saturating_mul(4);
            let f32_a = f32_b.saturating_add(MOE_MID_SPARSE_MASK_ALIGN_BYTES - 1)
                & !(MOE_MID_SPARSE_MASK_ALIGN_BYTES - 1);
            let mask_b = DECODE_BATCH_MAX
                .saturating_mul(max_exp_ff.max(32).div_ceil(32))
                .saturating_mul(4);
            f32_a.saturating_add(mask_b)
        } else {
            0
        };
        let y_bytes = DECODE_BATCH_MAX.saturating_mul(dl).saturating_mul(4);
        let d_z_q8_1 = alloc_tracked(ctx, z_q8_bytes, vram_used, vram_cap)?;
        let d_mid_q8_1 = alloc_tracked(ctx, mid_q8_bytes.max(mid_sparse_bytes), vram_used, vram_cap)?;
        let d_y_lat = alloc_tracked(ctx, y_bytes, vram_used, vram_cap)?;
        let d_tok_ids = alloc_tracked(ctx, IO_MAX_MISS_SLOTS * 4, vram_used, vram_cap)?;
        let d_weights = alloc_tracked(ctx, IO_MAX_MISS_SLOTS * 4, vram_used, vram_cap)?;
        let h_y_lat = PinnedBuf::alloc_zeroed(ctx, DECODE_BATCH_MAX.saturating_mul(dl))?;
        let h_tok_ids = PinnedBuf::alloc_zeroed(ctx, IO_MAX_MISS_SLOTS)?;
        let h_weights = PinnedBuf::alloc_zeroed(ctx, IO_MAX_MISS_SLOTS)?;
        Ok(Self {
            coexec_stream,
            d_z_q8_1,
            d_mid_q8_1,
            d_y_lat,
            d_tok_ids,
            d_weights,
            h_y_lat,
            h_tok_ids,
            h_weights,
            expert_counts: Vec::with_capacity(IO_MAX_MISS_SLOTS),
            cpu_routes: Vec::with_capacity(IO_MAX_MISS_SLOTS),
            gpu_ranges: Vec::with_capacity(IO_MAX_MISS_SLOTS),
            cfg: MissCoexecConfig::default(),
            sparse_wdown,
        })
    }
}

pub struct NcWholeStepResources {
    pub io: NcHybridIoBlock,
    pub d_has_cpu: CudaBuffer,
    pub d_n_descs: CudaBuffer,
    pub step_done_event: CudaEvent,
    pub cpu_scratch_m1: CpuMoeScratch,
    pub cpu_scratch_batch: CpuMoeBatchScratch,
    pub host_miss_m1: Vec<(usize, f32)>,
    pub host_miss_routes: Vec<BatchExpertRoute>,
    pub step_miss_log: Vec<(usize, usize)>,
    pub moe_idx_by_layer: Vec<Option<usize>>,
    pub n_trunk_moe: usize,
    pub coexec: Option<NcMissCoexecResources>,
    pub enabled: bool,
}

impl NcWholeStepResources {
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_if_supported(
        ctx: &CudaContext,
        stream: &CudaStream,
        cfg: &NemoChonkConfig,
        weights: &GpuModelWeights,
        want_whole_graph: bool,
        miss_coexec: bool,
        sparse_wdown: bool,
        vram_used: &mut usize,
        vram_cap: usize,
    ) -> Result<Option<Self>, String> {
        if !want_whole_graph || weights.vram_experts.d_vram_table.is_none() {
            return Ok(None);
        }
        let dl = cfg.moe_latent_size;
        let max_exp_ff = cfg
            .expert_feed_forward_length
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        if dl == 0 || dl % 32 != 0 || max_exp_ff == 0 {
            return Ok(None);
        }
        if !stream.probe_stream_mem_ops_graph_safe(ctx) {
            return Ok(None);
        }
        let io = NcHybridIoBlock::allocate(ctx, DECODE_BATCH_MAX, dl)?;
        let d_has_cpu = alloc_tracked(ctx, 4, vram_used, vram_cap)?;
        let d_n_descs = alloc_tracked(ctx, 4, vram_used, vram_cap)?;
        d_has_cpu.memset_zero_async(0, 4, stream)?;
        d_n_descs.memset_zero_async(0, 4, stream)?;
        let step_done_event = ctx.new_event()?;
        let cpu_scratch_m1 = CpuMoeScratch::new(dl, max_exp_ff, cfg.n_expert_used.max(1))?;
        let cpu_scratch_batch = CpuMoeBatchScratch::new(
            dl,
            max_exp_ff,
            DECODE_BATCH_MAX,
            DECODE_BATCH_MAX.saturating_mul(cfg.n_expert_used.max(1)),
        )?;
        let mut moe_idx_by_layer = vec![None; weights.layers.len()];
        let mut n_trunk_moe = 0usize;
        for l in &weights.layers {
            if let GpuFfnWeights::LatentMoE(moe) = &l.ffn {
                if l.layer_idx < moe_idx_by_layer.len() {
                    moe_idx_by_layer[l.layer_idx] = Some(moe.moe_idx);
                }
                n_trunk_moe += 1;
            }
        }
        let coexec = if miss_coexec {
            Some(NcMissCoexecResources::allocate(
                ctx,
                dl,
                max_exp_ff,
                sparse_wdown,
                vram_used,
                vram_cap,
            )?)
        } else {
            None
        };
        Ok(Some(Self {
            io,
            d_has_cpu,
            d_n_descs,
            step_done_event,
            cpu_scratch_m1,
            cpu_scratch_batch,
            host_miss_m1: Vec::with_capacity(NC_MOE_TOPK_MAX),
            host_miss_routes: Vec::with_capacity(IO_MAX_MISS_SLOTS),
            step_miss_log: Vec::with_capacity(n_trunk_moe.saturating_mul(DECODE_BATCH_MAX * 4)),
            moe_idx_by_layer,
            n_trunk_moe,
            coexec,
            enabled: true,
        }))
    }
}

#[inline]
pub fn whole_graph_task_tag_for_layer(layer_idx: usize) -> u64 {
    ((layer_idx as u64).saturating_add(1)) << 32
}

#[allow(clippy::too_many_arguments)]
pub fn run_whole_step_poll_loop(
    ptx: &NemoChonkPtx,
    weights: &GpuModelWeights,
    ws: &mut NcWholeStepResources,
    cfg: &NemoChonkConfig,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    pool: Option<&PinnedWorkerPool>,
    m: usize,
    precision: CpuMoePrecision,
    timings: &mut GpuStepTimings,
    stream: &CudaStream,
) -> Result<(), String> {
    let dl = cfg.moe_latent_size;
    let n_expert = cfg.n_expert;
    let dispatcher = NemochonkCpuMoeDispatcher::new(precision, cfg.relu2_tanh_clamp);
    ws.step_miss_log.clear();

    let mut last_seen_ready = 0u64;
    let mut total_cpu_misses = 0u64;
    let mut spin_cnt = 0u32;
    let mut first_err: Option<String> = None;
    let t_start = Instant::now();

    loop {
        let cur_ready = ws.io.load_ready_acquire();
        if cur_ready != last_seen_ready && cur_ready != 0 {
            last_seen_ready = cur_ready;
            let layer_tag = cur_ready >> 32;
            let n_misses_word = (cur_ready & 0xFFFF_FFFF) as usize;
            let n_misses_field = ws.io.load_n_misses_acquire();
            let n_misses = if n_misses_field > 0 {
                n_misses_field as usize
            } else {
                n_misses_word
            };
            let layer_idx = layer_tag.saturating_sub(1) as usize;

            if first_err.is_none() {
                let res = (|| -> Result<(), String> {
                    if layer_tag == 0 || layer_idx >= ws.moe_idx_by_layer.len() {
                        return Err(format!(
                            "whole-step poll invalid layer_tag={layer_tag} (cur_ready=0x{cur_ready:x})"
                        ));
                    }
                    if arena.is_none() && dax.is_none() {
                        return Err(format!(
                            "whole-step CPU MoE miss on blk.{layer_idx} with neither arena nor dax"
                        ));
                    }
                    let t_cpu = Instant::now();
                    let mut coexec_za_hits = 0u64;
                    let mut coexec_za_bytes = 0u64;
                    let stats = if m == 1 {
                        ws.io
                            .read_miss_m1(n_misses, n_expert, &mut ws.host_miss_m1)?;
                        if let Some(moe_idx) = ws.moe_idx_by_layer[layer_idx] {
                            for &(eid, _) in &ws.host_miss_m1 {
                                ws.step_miss_log.push((moe_idx, eid));
                            }
                        }
                        let (z_slice, y_slice) = ws.io.z_and_y_lat_slices_mut(1, dl)?;
                        dispatcher.dispatch_m1_tiered(
                            arena,
                            dax,
                            layer_idx,
                            z_slice,
                            &ws.host_miss_m1,
                            y_slice,
                            false,
                            &mut ws.cpu_scratch_m1,
                            pool,
                        )?
                    } else {
                        ws.io.read_miss_batch(
                            n_misses,
                            m,
                            n_expert,
                            &mut ws.host_miss_routes,
                        )?;
                        if let Some(moe_idx) = ws.moe_idx_by_layer[layer_idx] {
                            for r in &ws.host_miss_routes {
                                ws.step_miss_log.push((moe_idx, r.expert_id));
                            }
                        }
                        let d_io_z = ws.io.d_io_z_lat();
                        let (z_slice, y_slice) = ws.io.z_and_y_lat_slices_mut(m, dl)?;
                        let mut ran_coexec = false;
                        let mut cpu_stats = crate::cpu_moe::CpuMoeDispatchStats::default();
                        if let (
                            Some(co),
                            Some(ar),
                            Some(stage_up),
                            Some(stage_dn),
                        ) = (
                            ws.coexec.as_mut(),
                            arena,
                            weights.vram_experts.promote_stage_up.as_ref(),
                            weights.vram_experts.promote_stage_dn.as_ref(),
                        ) {
                            co.expert_counts.clear();
                            let mut sample_exp_bytes = 0usize;
                            let mut dims_ok = dl % 32 == 0;
                            for r in &ws.host_miss_routes {
                                if let Some(view) = ar.get_expert(layer_idx, r.expert_id) {
                                    if sample_exp_bytes == 0 {
                                        let up_b = core::mem::size_of_val(view.w_up_r4);
                                        let dn_b = view.w_down_col.data.len();
                                        sample_exp_bytes = up_b.saturating_add(dn_b);
                                        if view.inter_dim % 32 != 0
                                            || up_b > stage_up.bytes()
                                            || dn_b > stage_dn.bytes()
                                        {
                                            dims_ok = false;
                                        }
                                    }
                                    if let Some(slot) = co
                                        .expert_counts
                                        .iter_mut()
                                        .find(|(e, _)| *e == r.expert_id)
                                    {
                                        slot.1 = slot.1.saturating_add(1);
                                    } else {
                                        co.expert_counts.push((r.expert_id, 1));
                                    }
                                }
                            }
                            if dims_ok && sample_exp_bytes > 0 && !co.expert_counts.is_empty() {
                                let dec = plan_miss_coexec_with_config(
                                    co.expert_counts.len(),
                                    10.5,
                                    55.0,
                                    sample_exp_bytes,
                                    &co.cfg,
                                )?;
                                if dec.n_gpu >= 1 {
                                    let (gpu_eids, _) = split_miss_experts_by_multiplicity(
                                        &co.expert_counts,
                                        &dec,
                                    );
                                    co.cpu_routes.clear();
                                    co.gpu_ranges.clear();
                                    let mut route_off = 0usize;
                                    for &geid in &gpu_eids {
                                        let start = route_off;
                                        for r in &ws.host_miss_routes {
                                            if r.expert_id == geid && route_off < IO_MAX_MISS_SLOTS {
                                                co.h_tok_ids[route_off] = r.token_idx as i32;
                                                co.h_weights[route_off] = r.weight;
                                                route_off += 1;
                                            }
                                        }
                                        if route_off > start {
                                            co.gpu_ranges.push((geid, start, route_off - start));
                                        }
                                    }
                                    for r in &ws.host_miss_routes {
                                        if !gpu_eids.contains(&r.expert_id) {
                                            co.cpu_routes.push(*r);
                                        }
                                    }
                                    if !co.gpu_ranges.is_empty() && route_off > 0 {
                                        ptx.quantize_q8_1(
                                            d_io_z,
                                            co.d_z_q8_1.as_device_ptr(),
                                            m,
                                            dl,
                                            &co.coexec_stream,
                                        )?;
                                        co.d_y_lat.memset_zero_async(
                                            0,
                                            m.saturating_mul(dl).saturating_mul(4),
                                            &co.coexec_stream,
                                        )?;
                                        co.d_tok_ids.upload_at_async(
                                            0,
                                            &co.h_tok_ids[..route_off],
                                            &co.coexec_stream,
                                        )?;
                                        co.d_weights.upload_at_async(
                                            0,
                                            &co.h_weights[..route_off],
                                            &co.coexec_stream,
                                        )?;
                                        for &(geid, r_start, r_cnt) in &co.gpu_ranges {
                                            if let Some(view) = ar.get_expert(layer_idx, geid) {
                                                let up_b = core::mem::size_of_val(view.w_up_r4);
                                                let dn_b = view.w_down_col.data.len();
                                                // SAFETY: BlockMxfp4R4 is POD #[repr(C)] with align 1 and up_b == size_of_val(view.w_up_r4).
                                                let up_bytes = unsafe {
                                                    core::slice::from_raw_parts(
                                                        view.w_up_r4.as_ptr() as *const u8,
                                                        up_b,
                                                    )
                                                };
                                                stage_up.upload_at_async(
                                                    0,
                                                    up_bytes,
                                                    &co.coexec_stream,
                                                )?;
                                                stage_dn.upload_at_async(
                                                    0,
                                                    view.w_down_col.data,
                                                    &co.coexec_stream,
                                                )?;
                                                let tok_ptr = co.d_tok_ids.as_device_ptr()
                                                    + (r_start.saturating_mul(4)) as u64;
                                                let wt_ptr = co.d_weights.as_device_ptr()
                                                    + (r_start.saturating_mul(4)) as u64;
                                                if co.sparse_wdown {
                                                    if let Some((mask_off, _)) =
                                                        moe_mid_sparse_alias_layout(
                                                            r_cnt,
                                                            view.inter_dim,
                                                            co.d_mid_q8_1.bytes(),
                                                        )
                                                    {
                                                        let mid_f32 = co.d_mid_q8_1.as_device_ptr();
                                                        let mid_mask = mid_f32 + mask_off as u64;
                                                        ptx.moe_coexec_r4_up_relu2_sparse(
                                                            stage_up.as_device_ptr(),
                                                            co.d_z_q8_1.as_device_ptr(),
                                                            tok_ptr,
                                                            mid_f32,
                                                            mid_mask,
                                                            r_cnt,
                                                            view.inter_dim,
                                                            dl,
                                                            cfg.relu2_tanh_clamp,
                                                            &co.coexec_stream,
                                                        )?;
                                                        ptx.moe_coexec_col_sparse_down_det(
                                                            stage_dn.as_device_ptr(),
                                                            mid_f32,
                                                            mid_mask,
                                                            wt_ptr,
                                                            tok_ptr,
                                                            co.d_y_lat.as_device_ptr(),
                                                            r_cnt,
                                                            dl,
                                                            view.inter_dim,
                                                            true,
                                                            &co.coexec_stream,
                                                        )?;
                                                    } else {
                                                        ptx.moe_coexec_r4_up_relu2_q8(
                                                            stage_up.as_device_ptr(),
                                                            co.d_z_q8_1.as_device_ptr(),
                                                            tok_ptr,
                                                            co.d_mid_q8_1.as_device_ptr(),
                                                            r_cnt,
                                                            view.inter_dim,
                                                            dl,
                                                            cfg.relu2_tanh_clamp,
                                                            &co.coexec_stream,
                                                        )?;
                                                        ptx.moe_coexec_col_down_det(
                                                            stage_dn.as_device_ptr(),
                                                            co.d_mid_q8_1.as_device_ptr(),
                                                            wt_ptr,
                                                            tok_ptr,
                                                            co.d_y_lat.as_device_ptr(),
                                                            r_cnt,
                                                            dl,
                                                            view.inter_dim,
                                                            true,
                                                            &co.coexec_stream,
                                                        )?;
                                                    }
                                                } else {
                                                    ptx.moe_coexec_r4_up_relu2_q8(
                                                        stage_up.as_device_ptr(),
                                                        co.d_z_q8_1.as_device_ptr(),
                                                        tok_ptr,
                                                        co.d_mid_q8_1.as_device_ptr(),
                                                        r_cnt,
                                                        view.inter_dim,
                                                        dl,
                                                        cfg.relu2_tanh_clamp,
                                                        &co.coexec_stream,
                                                    )?;
                                                    ptx.moe_coexec_col_down_det(
                                                        stage_dn.as_device_ptr(),
                                                        co.d_mid_q8_1.as_device_ptr(),
                                                        wt_ptr,
                                                        tok_ptr,
                                                        co.d_y_lat.as_device_ptr(),
                                                        r_cnt,
                                                        dl,
                                                        view.inter_dim,
                                                        true,
                                                        &co.coexec_stream,
                                                    )?;
                                                }
                                                coexec_za_hits =
                                                    coexec_za_hits.saturating_add(r_cnt as u64);
                                                coexec_za_bytes = coexec_za_bytes.saturating_add(
                                                    up_b.saturating_add(dn_b) as u64,
                                                );
                                            }
                                        }
                                        co.d_y_lat.download_at_async(
                                            0,
                                            &mut co.h_y_lat[..m.saturating_mul(dl)],
                                            &co.coexec_stream,
                                        )?;

                                        if !co.cpu_routes.is_empty() {
                                            cpu_stats = dispatcher.dispatch_batch_grouped_tiered(
                                                arena,
                                                dax,
                                                layer_idx,
                                                z_slice,
                                                m,
                                                &co.cpu_routes,
                                                y_slice,
                                                false,
                                                &mut ws.cpu_scratch_batch,
                                                pool,
                                            )?;
                                        } else {
                                            y_slice.fill(0.0);
                                        }
                                        co.coexec_stream.synchronize()?;
                                        for (dst, &src) in y_slice
                                            .iter_mut()
                                            .zip(co.h_y_lat[..m.saturating_mul(dl)].iter())
                                        {
                                            *dst += src;
                                        }
                                        ran_coexec = true;
                                    }
                                }
                            }
                        }
                        if ran_coexec {
                            cpu_stats
                        } else {
                            dispatcher.dispatch_batch_grouped_tiered(
                                arena,
                                dax,
                                layer_idx,
                                z_slice,
                                m,
                                &ws.host_miss_routes,
                                y_slice,
                                false,
                                &mut ws.cpu_scratch_batch,
                                pool,
                            )?
                        }
                    };
                    let cpu_us = t_cpu.elapsed().as_micros() as u64;
                    timings.cpu_moe_us = timings.cpu_moe_us.saturating_add(cpu_us);
                    timings.zone_a_hits = timings
                        .zone_a_hits
                        .saturating_add(stats.zone_a_experts as u64)
                        .saturating_add(coexec_za_hits);
                    timings.zone_a_bytes_read = timings
                        .zone_a_bytes_read
                        .saturating_add(stats.zone_a_bytes_read as u64)
                        .saturating_add(coexec_za_bytes);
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
                    total_cpu_misses = total_cpu_misses.saturating_add(n_misses as u64);
                    Ok(())
                })();
                if let Err(e) = res {
                    if let Ok(y_slice) = ws.io.y_lat_slice_mut(m, dl) {
                        y_slice.fill(0.0);
                    }
                    first_err = Some(e);
                }
            } else if let Ok(y_slice) = ws.io.y_lat_slice_mut(m, dl) {
                y_slice.fill(0.0);
            }

            ws.io.store_done_release(1);
            spin_cnt = 0;
            continue;
        }

        if ws.io.load_step_done_acquire() != 0 {
            break;
        }

        spin_cnt = spin_cnt.wrapping_add(1);
        if (spin_cnt & (WHOLE_GRAPH_EVENT_POLL_STRIDE - 1)) == 0 {
            if ws.step_done_event.query()? {
                if ws.io.load_step_done_acquire() != 0 {
                    break;
                }
                return Err(
                    "whole-step hybrid graph stream completed without setting io_step_done"
                        .to_string(),
                );
            }
            if t_start.elapsed() > WHOLE_GRAPH_WATCHDOG_TIMEOUT {
                return Err(format!(
                    "whole-step hybrid graph watchdog timeout after {:?} (last_ready=0x{last_seen_ready:x})",
                    t_start.elapsed()
                ));
            }
        }
        core::hint::spin_loop();
    }

    let total_routed = (ws.n_trunk_moe as u64)
        .saturating_mul(m as u64)
        .saturating_mul(cfg.n_expert_used as u64);
    timings.vram_hits = timings
        .vram_hits
        .saturating_add(total_routed.saturating_sub(total_cpu_misses));

    if let Some(err) = first_err {
        let _ = stream.synchronize();
        return Err(err);
    }
    Ok(())
}
