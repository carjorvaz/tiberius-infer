mod cuda_graphs;
mod decode;
mod init;
mod prefill;
mod spec;
pub mod telemetry;

pub use decode::{
    allow_decode_mt_pcie_split, choose_prefill_pcie_take, effective_dsv41_thermal_pace_us,
    rerank_dsv41_cache_prior, rerank_dsv41_cache_prior_into, Dsv41CompactRow, Dsv41HeadReadout,
    DSV41_THERMAL_PACE_ACTIVE_TEMP_C, DSV41_THERMAL_PACE_HARD_TEMP_C,
    DSV41_THERMAL_PACE_MIN_BW_MB_S,
};
pub use prefill::{
    cpu_combine_and_hc_post_inplace, cpu_hc_post_inplace, parse_mem_available_mib,
    plan_gpu_row_slabs, plan_layer_major_prefill_spans, split_cpu_moe_waves, LayerMajorSpan,
};
pub use telemetry::{
    Dsv41PhaseTelemetry, RuntimeStats, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS,
    OPTANE_DAX_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaEvent, CudaFunction, CudaMappedPinnedBuffer,
    CudaModule, CudaPinnedBuffer, CudaStream, CudaTexObject, DeviceOrthoProjLayer, OrthoProjPtx,
};
use ti_format::gguf::{GgmlType, GgufModel};
use ti_format::lora::{validate_lora_scale, LoraAdapter};
use ti_format::ortho_proj::{
    validate_proj_strength, OrthoProjBasis, OrthoProjLayerBasis, OrthoProjMode,
};
use ti_format::router_steer::{validate_steer_strength, RouterSteerBias, RouterSteerSpace};
use ti_moe::cassette::{validate_cassette_beta, CassetteBiasTable};
use ti_moe::dax_throttle::{DaxThermalThrottle, DaxThrottleState};
use ti_moe::isa::align256;
use ti_moe::thermal::OptaneThermalPoller;

use crate::config::{Dsv41Config, Dsv41RuntimeConfig};
use crate::cpu_iq::Dsv41CpuPool;
use crate::forward_cpu::{parse_dsv41_lora_target, Dsv41LoraTarget};
use crate::kv::Dsv41KvCache;
use crate::moe::CpuMoeExperts;
use crate::ptx::{
    Dsv41ArgmaxProbScratchLayout, Dsv41CompactLogitsScratchLayout, Dsv41CompactShortlistPtx,
    Dsv41Hist1024ScratchLayout, Dsv41LoraPtx, DSV41_LORA_MAX_RANK,
};
use crate::vcache::{Dsv41Vcache, VramExpertLoc};

use cuda_graphs::DecodeGraphs;
use telemetry::GpuBreakdown;

const FP16_STAGE_BYTES: usize = 80 * 1024 * 1024;
const DEFAULT_MAX_CHUNK: usize = 4096;
const ATTN_SUBCHUNK: usize = 256;
const IDX_SUBCHUNK: usize = 32;
const GPU_MOE_MAX_M: usize = 512;
pub const BLOCK_Q8_1_BYTES: usize = 40;
const MAX_GROUPED_MOE_DESCS: usize = 64;
const MAX_GROUPED_MOE_SLOTS: usize = 48;

pub const DSV41_MAILBOX_MAX_NT: usize = 8;
pub const DSV41_MAILBOX_MAX_TOPK: usize = 48;
pub const DSV41_MAILBOX_MAX_DIM: usize = 5120;
pub const DSV41_MAILBOX_CUR_LEN: usize = DSV41_MAILBOX_MAX_NT * DSV41_MAILBOX_MAX_DIM;
pub const DSV41_MAILBOX_TIMEOUT_MS: u64 = 500;
pub const DSV41_MAILBOX_OFF_SEQ: usize = 0;
pub const DSV41_MAILBOX_OFF_TOPK_IDS: usize = 64;
pub const DSV41_MAILBOX_OFF_TOPK_WEIGHTS: usize = 64 + DSV41_MAILBOX_MAX_TOPK * 4;
pub const DSV41_MAILBOX_OFF_CUR_F32: usize = 64 + DSV41_MAILBOX_MAX_TOPK * 8;

#[repr(C, align(64))]
pub struct Dsv41HostMailbox {
    pub seq: AtomicU64,
    pub pad0: [u8; 56],
    pub topk_ids: [u32; DSV41_MAILBOX_MAX_TOPK],
    pub topk_weights: [f32; DSV41_MAILBOX_MAX_TOPK],
    pub cur_f32: [f32; DSV41_MAILBOX_CUR_LEN],
}

const _: () = assert!(core::mem::align_of::<Dsv41HostMailbox>() == 64);
const _: () = assert!(core::mem::offset_of!(Dsv41HostMailbox, seq) == DSV41_MAILBOX_OFF_SEQ);
const _: () = assert!(core::mem::offset_of!(Dsv41HostMailbox, topk_ids) == DSV41_MAILBOX_OFF_TOPK_IDS);
const _: () = assert!(core::mem::offset_of!(Dsv41HostMailbox, topk_weights) == DSV41_MAILBOX_OFF_TOPK_WEIGHTS);
const _: () = assert!(core::mem::offset_of!(Dsv41HostMailbox, cur_f32) == DSV41_MAILBOX_OFF_CUR_F32);
const _: () = assert!(core::mem::size_of::<Dsv41HostMailbox>() == 164_288);

impl Dsv41HostMailbox {
    pub fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: Layout is non-zero sized (164,288 B, align 64) and Dsv41HostMailbox is valid when all-zero (AtomicU64/u8/u32/f32).
        let raw = unsafe { std::alloc::alloc_zeroed(layout) as *mut Self };
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        // SAFETY: raw is non-null, 64-byte aligned, zero-initialized, and uniquely owned by the Box.
        unsafe { Box::from_raw(raw) }
    }

    pub fn init_zero(&mut self) {
        self.seq.store(0, Ordering::Release);
        self.pad0.fill(0);
        self.topk_ids.fill(0);
        self.topk_weights.fill(0.0);
        self.cur_f32.fill(0.0);
    }

    #[inline]
    pub fn current_seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    #[inline]
    pub fn publish_seq_for_test(&self, seq: u64) {
        self.seq.store(seq, Ordering::Release);
    }

    pub fn wait_for_seq_with_clock<F: FnMut() -> u64>(
        &self,
        target_seq: u64,
        timeout_ms: u64,
        mut elapsed_ms: F,
    ) -> Result<(), String> {
        if self.seq.load(Ordering::Acquire) >= target_seq {
            return Ok(());
        }
        let mut spins = 0u32;
        loop {
            if self.seq.load(Ordering::Acquire) >= target_seq {
                return Ok(());
            }
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 0xff) == 0 && elapsed_ms() >= timeout_ms {
                let got = self.seq.load(Ordering::Acquire);
                if got >= target_seq {
                    return Ok(());
                }
                return Err(format!(
                    "Dsv41HostMailbox wait timeout after {timeout_ms} ms (got seq {got}, expected >= {target_seq})"
                ));
            }
        }
    }

    pub fn wait_for_seq(&self, target_seq: u64, timeout: Duration) -> Result<(), String> {
        if self.seq.load(Ordering::Acquire) >= target_seq {
            return Ok(());
        }
        let t0 = Instant::now();
        let timeout_ms = timeout.as_millis().min(u64::MAX as u128) as u64;
        self.wait_for_seq_with_clock(target_seq, timeout_ms, || {
            t0.elapsed().as_millis().min(u64::MAX as u128) as u64
        })
    }
}

pub(super) struct MappedHostMailbox {
    buf: CudaMappedPinnedBuffer,
    byte_off: usize,
}

impl MappedHostMailbox {
    pub(super) fn alloc(ctx: &CudaContext) -> Result<Self, String> {
        let size = core::mem::size_of::<Dsv41HostMailbox>();
        let mut buf = ctx.alloc_mapped_pinned_bytes(size + 64)?;
        let addr = buf.as_ptr() as usize;
        let rem = addr & 63;
        let byte_off = if rem == 0 { 0 } else { 64 - rem };
        buf.as_mut_slice()[byte_off..byte_off + size].fill(0);
        Ok(Self { buf, byte_off })
    }

    #[inline]
    pub(super) fn host_ref(&self) -> &Dsv41HostMailbox {
        // SAFETY: byte_off aligns the mapped pinned buffer to 64 B and holds a zero-initialized Dsv41HostMailbox for &self lifetime.
        unsafe { &*(self.buf.as_ptr().add(self.byte_off) as *const Dsv41HostMailbox) }
    }

    #[inline]
    pub(super) fn dptr_seq(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + (self.byte_off + DSV41_MAILBOX_OFF_SEQ) as u64
    }

    #[inline]
    pub(super) fn dptr_topk_ids(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + (self.byte_off + DSV41_MAILBOX_OFF_TOPK_IDS) as u64
    }

    #[inline]
    pub(super) fn dptr_topk_weights(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + (self.byte_off + DSV41_MAILBOX_OFF_TOPK_WEIGHTS) as u64
    }

    #[inline]
    pub(super) fn dptr_cur_f32(&self) -> CUdeviceptr {
        self.buf.as_device_ptr() + (self.byte_off + DSV41_MAILBOX_OFF_CUR_F32) as u64
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct MoeGroupDesc {
    pub gate_ptr: u64,
    pub up_ptr: u64,
    pub down_ptr: u64,
    pub m_cnt: i32,
    pub mid_base: i32,
    pub tok_ids: [i32; 4],
    pub weights: [f32; 4],
}
const _: () = assert!(core::mem::size_of::<MoeGroupDesc>() == 64);

#[derive(Clone, Copy)]
pub(super) struct SlotSubRun {
    pub(super) tok_off: usize,
    pub(super) local_off: usize,
    pub(super) len: usize,
    pub(super) slot: usize,
    pub(super) pos0: usize,
}

pub(super) struct Dsv41DecodeHostScratch {
    pub(super) cand_sub_max: Vec<usize>,
    pub(super) cand_run_max: Vec<usize>,
    pub(super) slot_sub_runs: Vec<SlotSubRun>,
    pub(super) slot_sub_run_ranges: Vec<(usize, usize)>,
    pub(super) promote_per_layer_eids: Vec<Vec<usize>>,
}

impl Dsv41DecodeHostScratch {
    pub(super) fn new(max_chunk: usize, n_layers: usize) -> Self {
        let max_subchunks = (max_chunk + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;
        Self {
            cand_sub_max: Vec::with_capacity(max_subchunks),
            cand_run_max: Vec::with_capacity(max_chunk),
            slot_sub_runs: Vec::with_capacity(max_chunk),
            slot_sub_run_ranges: Vec::with_capacity(max_subchunks),
            promote_per_layer_eids: (0..n_layers).map(|_| Vec::with_capacity(16)).collect(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct DevWeight {
    pub buf_idx: usize,
    pub ty: GgmlType,
    pub n_out: usize,
    pub k_in: usize,
    pub is_q8_0_soa: bool,
}

pub struct Dsv41GpuLoraPair {
    pub a: CudaBuffer,
    pub b_t: CudaBuffer,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl Dsv41GpuLoraPair {
    pub fn upload_from_f32(
        ctx: &CudaContext,
        stream: &CudaStream,
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        a_host: &[f32],
        b_t_host: &[f32],
    ) -> Result<Self, String> {
        if rank == 0 || rank > DSV41_LORA_MAX_RANK {
            return Err(format!(
                "dsv41 GPU LoRA rank {rank} outside supported 1..={DSV41_LORA_MAX_RANK}"
            ));
        }
        if a_host.len() != rank.saturating_mul(in_dim) {
            return Err(format!(
                "dsv41 GPU LoRA A len {} != rank*in_dim ({rank}*{in_dim})",
                a_host.len()
            ));
        }
        if b_t_host.len() != rank.saturating_mul(out_dim) {
            return Err(format!(
                "dsv41 GPU LoRA B_T len {} != rank*out_dim ({rank}*{out_dim})",
                b_t_host.len()
            ));
        }
        let a = ctx.alloc_bytes(a_host.len() * 4)?;
        let b_t = ctx.alloc_bytes(b_t_host.len() * 4)?;
        a.upload_async(a_host, stream)?;
        b_t.upload_async(b_t_host, stream)?;
        Ok(Self {
            a,
            b_t,
            rank,
            in_dim,
            out_dim,
        })
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.a.bytes().saturating_add(self.b_t.bytes())
    }

    #[inline]
    pub fn apply_f32(
        &self,
        ptx: &Dsv41LoraPtx,
        x: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        ptx.lora_add_r8_f32(
            self.a.as_device_ptr(),
            self.b_t.as_device_ptr(),
            x,
            y,
            d_row_scales,
            m,
            self.in_dim,
            self.out_dim,
            self.rank,
            stream,
        )
    }

    #[inline]
    pub fn apply_f16(
        &self,
        ptx: &Dsv41LoraPtx,
        x: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        ptx.lora_add_r8_f16(
            self.a.as_device_ptr(),
            self.b_t.as_device_ptr(),
            x,
            y,
            d_row_scales,
            m,
            self.in_dim,
            self.out_dim,
            self.rank,
            stream,
        )
    }

    #[inline]
    pub fn apply_q8_1(
        &self,
        ptx: &Dsv41LoraPtx,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        ptx.lora_add_r8_q8_1(
            self.a.as_device_ptr(),
            self.b_t.as_device_ptr(),
            x_q8_1,
            y,
            d_row_scales,
            m,
            self.in_dim,
            self.out_dim,
            self.rank,
            stream,
        )
    }
}

pub struct TrunkLayer {
    pub attn_norm: DevWeight,
    pub attn_sinks: DevWeight,
    pub wq_a: DevWeight,
    pub attn_q_a_norm: DevWeight,
    pub wq_b: DevWeight,
    pub wkv: DevWeight,
    pub attn_kv_a_norm: DevWeight,
    pub wo_a: DevWeight,
    pub wo_b: DevWeight,
    pub hc_attn_fn: DevWeight,
    pub hc_attn_base: DevWeight,
    pub hc_attn_scale: DevWeight,
    pub hc_ffn_fn: DevWeight,
    pub hc_ffn_base: DevWeight,
    pub hc_ffn_scale: DevWeight,
    pub ffn_norm: DevWeight,
    pub ffn_gate_inp: DevWeight,
    pub exp_probs_b: DevWeight,
    pub ffn_gate_shexp: DevWeight,
    pub ffn_up_shexp: DevWeight,
    pub ffn_down_shexp: DevWeight,

    pub attn_comp_wkv: Option<DevWeight>,
    pub attn_comp_wgate: Option<DevWeight>,
    pub attn_comp_norm: Option<DevWeight>,
    pub indexer_attn_k: Option<DevWeight>,
    pub indexer_k_norm: Option<DevWeight>,
    pub indexer_attn_q_b: Option<DevWeight>,
    pub indexer_proj: Option<DevWeight>,

    pub engram_kv: Option<DevWeight>,
    pub engram_gate: Option<DevWeight>,

    pub wo_b_lora: Option<Dsv41GpuLoraPair>,
    pub ffn_down_shexp_lora: Option<Dsv41GpuLoraPair>,
    pub engram_kv_lora: Option<Dsv41GpuLoraPair>,
    pub ortho_proj: Option<DeviceOrthoProjLayer>,
    pub ortho_proj_host: Option<OrthoProjLayerBasis>,
    pub router_steer: Option<CudaBuffer>,
    pub cassette_bias: Option<CudaBuffer>,
}

pub struct Kernels {
    pub quantize_q8_1: CudaFunction,
    pub hc_pre_rms_norm_q8_1: CudaFunction,
    pub rms_norm_q8_1: CudaFunction,
    pub rope_dsv41_to_q8_1: CudaFunction,
    pub rope_q_kv_write_raw_f16: CudaFunction,
    pub dsv41_attn_mqa_f16: CudaFunction,
    pub dsv41_attn_split_reduce: CudaFunction,
    pub gemv_q5_k_q8_1: CudaFunction,
    pub gemv_q5_k_q8_1_mt_2rows: CudaFunction,
    pub gemv_q5_k_q8_1_splitk: CudaFunction,
    pub gemv_q5_k_q8_1_m1_2rows: CudaFunction,
    pub gemv_q5_k_q8_1_m1_2rows_halfk: CudaFunction,
    pub gemv_q5_k_q8_1_m1_splitk: CudaFunction,
    pub q5_k_gate_up_swiglu_m1: CudaFunction,
    pub q5_k_gate_up_swiglu_q8_mt: CudaFunction,
    pub grouped_gemv_q5_k_q8_1: CudaFunction,
    pub grouped_gemv_q5_k_q8_1_mt_2rows: CudaFunction,
    pub grouped_gemv_q5_k_q8_1_m1: CudaFunction,
    pub gemv_q6_k_q8_1: CudaFunction,
    pub gemv_q6_k_q8_1_m1: CudaFunction,
    pub gemv_q6_k_q8_1_mt_2rows: CudaFunction,
    pub gemv_q6_k_q8_1_m1_splitk: CudaFunction,
    pub gemv_q6_k_f32: CudaFunction,
    pub dequant_q6_k_f16: CudaFunction,
    pub grouped_gemv_q6_k_q8_1: CudaFunction,
    pub grouped_gemv_q6_k_q8_1_mt_2rows: CudaFunction,
    pub grouped_gemv_q6_k_f32: CudaFunction,
    pub grouped_gemv_q8_0_q8_1: CudaFunction,
    pub grouped_gemv_q8_0_f32: CudaFunction,
    pub grouped_gemv_q8_0_soa_f32: CudaFunction,
    pub grouped_gemv_q8_0_soa_q8_1_mt: CudaFunction,
    pub grouped_gemv_q8_0_soa_q8_1_mt_2rows: CudaFunction,
    pub gemv_q8_0_q8_1: CudaFunction,
    pub gemv_q8_0_q8_1_splitk: CudaFunction,
    pub gemv_q8_0_q8_1_m1: CudaFunction,
    pub gemv_q8_0_q8_1_m1_2rows: CudaFunction,
    pub gemv_q8_0_q8_1_m1_splitk: CudaFunction,
    pub gemv_iq2_xxs_q8_1: CudaFunction,
    pub gemv_iq2_xs_q8_1: CudaFunction,
    pub gemv_iq2_s_q8_1: CudaFunction,
    pub gemv_iq3_xxs_q8_1: CudaFunction,
    pub gemv_iq3_s_q8_1: CudaFunction,
    pub gemv_q3_k_q8_1: CudaFunction,
    pub gemv_mxfp4_q8_1: CudaFunction,
    pub gemv_iq1_m_q8_1: CudaFunction,
    pub moe6_iq2_xxs_gate_up_swiglu: CudaFunction,
    pub moe6_iq2_xxs_down_add: CudaFunction,
    pub moe6_iq2_xs_gate_up_swiglu: CudaFunction,
    pub moe6_iq2_xs_down_add: CudaFunction,
    pub moe6_iq2_s_gate_up_swiglu: CudaFunction,
    pub moe6_iq2_s_down_add: CudaFunction,
    pub moe6_iq3_xxs_gate_up_swiglu: CudaFunction,
    pub moe6_iq3_xxs_down_add: CudaFunction,
    pub moe6_iq3_s_gate_up_swiglu: CudaFunction,
    pub moe6_iq3_s_down_add: CudaFunction,
    pub moe6_q3_k_gate_up_swiglu: CudaFunction,
    pub moe6_q3_k_down_add: CudaFunction,
    pub moe6_mxfp4_gate_up_swiglu: CudaFunction,
    pub moe6_mxfp4_down_add: CudaFunction,
    pub moe6_iq1_m_gate_up_swiglu: CudaFunction,
    pub moe6_iq1_m_down_add: CudaFunction,
    pub moe6_iq1_m_gate_up_swiglu_q8: CudaFunction,
    pub moe6_iq1_m_down_add_p4: CudaFunction,
    pub moe6_reduce_add: CudaFunction,
    pub moe_grouped_iq1_m_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq1_m_down_scatter_add: CudaFunction,
    pub moe_grouped_iq2_xxs_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq2_xxs_down_scatter_add: CudaFunction,
    pub moe_grouped_iq2_xs_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq2_xs_down_scatter_add: CudaFunction,
    pub moe_grouped_iq2_s_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq2_s_down_scatter_add: CudaFunction,
    pub moe_grouped_iq3_xxs_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq3_xxs_down_scatter_add: CudaFunction,
    pub moe_grouped_iq3_s_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq3_s_down_scatter_add: CudaFunction,
    pub moe_grouped_q3_k_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_q3_k_down_scatter_add: CudaFunction,
    pub moe_grouped_mxfp4_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_mxfp4_down_scatter_add: CudaFunction,
    pub dequant_iq2_xxs_f16: CudaFunction,
    pub dequant_iq2_xs_f16: CudaFunction,
    pub dequant_iq2_s_f16: CudaFunction,
    pub dequant_iq3_xxs_f16: CudaFunction,
    pub dequant_iq3_s_f16: CudaFunction,
    pub dequant_q3_k_f16: CudaFunction,
    pub dequant_mxfp4_f16: CudaFunction,
    pub dequant_iq1_m_f16: CudaFunction,
    pub gather_rows_f32: CudaFunction,
    pub gather_rows_f16: CudaFunction,
    pub weighted_add_rows: CudaFunction,

    pub gemv_q5_k_f32: CudaFunction,
    pub grouped_gemv_q5_k_f32: CudaFunction,
    pub dequant_q5_k_f16: CudaFunction,
    pub gemv_q8_0_f32: CudaFunction,
    pub dequant_q8_0_f16: CudaFunction,
    pub gemv_bf16_f32: CudaFunction,
    pub gemv_bf16_f32_vec: CudaFunction,
    pub gemv_bf16_f32_m1_vec: CudaFunction,
    pub gemv_bf16_f32_m1_add: CudaFunction,
    pub dequant_bf16_f16: CudaFunction,
    pub gemv_f32_f32: CudaFunction,
    pub gemv_f32_f32_splitk4_rmsnorm: CudaFunction,
    pub reduce_splitk_rmsnorm_f32: CudaFunction,
    pub reduce_splitk_rmsnorm_hc_mix_m1: CudaFunction,
    pub gemv_f32_f32_splitk_rmsnorm_mt: CudaFunction,
    pub reduce_splitk_rmsnorm_hc_mix_mt: CudaFunction,
    pub gemv_f32_f32_batched: CudaFunction,
    pub f32_to_f16: CudaFunction,
    pub rms_norm_f32: CudaFunction,
    pub rope_dsv41: CudaFunction,
    pub rope_dsv41_to_f16: CudaFunction,
    pub hc_init: CudaFunction,
    pub hc_take0: CudaFunction,
    pub hc_mix_sinkhorn: CudaFunction,
    pub hc_pre: CudaFunction,
    pub hc_post: CudaFunction,
    pub hc_post_inplace: CudaFunction,
    pub engram_apply: CudaFunction,
    pub swiglu_clamp: CudaFunction,
    pub swiglu_clamp_f16: CudaFunction,
    pub add_inplace: CudaFunction,
    pub scale_inplace: CudaFunction,
    pub moe_route: CudaFunction,
    pub moe_route_fast: CudaFunction,
    pub moe_route_warp: CudaFunction,
    pub moe_route_warp_ddio: CudaFunction,
    pub moe_route_steer: CudaFunction,
    pub moe_route_fast_steer: CudaFunction,
    pub moe_route_warp_steer: CudaFunction,
    pub dsv41_mla_latent_frontend: CudaFunction,
    pub kv_write_raw_f16: CudaFunction,
    pub compress_r2_finish: CudaFunction,
    pub pack_comp_cache_f16: CudaFunction,
    pub fill_neg_inf: CudaFunction,
    pub indexer_reduce_relu_w: CudaFunction,
    pub lightning_indexer_score: CudaFunction,
    pub lightning_indexer_score_cand: CudaFunction,
    pub lightning_indexer_score_fast: CudaFunction,
    pub lightning_indexer_score_cand_fast: CudaFunction,
    pub cand_pool_topk: CudaFunction,
    pub indexer_topk_sort: CudaFunction,
    pub gather_attn_kv_f16: CudaFunction,
    pub attn_softmax_sinks_f16: CudaFunction,
    pub gather_raw_span_f16: CudaFunction,
    pub attn_softmax_sinks_swa_f16: CudaFunction,
    pub dsv41_attn_f16: CudaFunction,

    pub dequant_q8_0_soa_f16: CudaFunction,
    pub gemv_q8_0_soa_f32: CudaFunction,
    pub gemv_q8_0_soa_q8_1_m1_sk2: CudaFunction,
    pub gemv_q8_0_soa_q8_1_m1_2rows: CudaFunction,
    pub gemv_q8_0_soa_pair_m1: CudaFunction,
    pub gemv_q8_0_soa_q8_1_mt: CudaFunction,
    pub gemv_q8_0_soa_q8_1_mt_2rows: CudaFunction,
    pub q8_0_soa_gate_up_swiglu_q8_m1: CudaFunction,
    pub q8_0_soa_gate_up_swiglu_q8_mt: CudaFunction,
    pub q5_k_gate_up_swiglu_m1_sk5: CudaFunction,
    pub gemv_q5_k_q8_1_m1_2rows_sk3: CudaFunction,
    pub gemv_q5_k_q8_1_m1_2rows_sk4: CudaFunction,
    pub grouped_gemv_q5_k_q8_1_m1_q8out: CudaFunction,
    pub hc_post_inplace_pre_rms_norm_q8_1: CudaFunction,
    pub gemv_bf16_f32_m1_3rows: CudaFunction,
    pub dsv41_attn_mqa_tc_f16: CudaFunction,
    pub dsv41_attn_split_reduce_f16: CudaFunction,
    pub moe6_iq1_m_gate_up_swiglu_q8_r2: CudaFunction,
    pub moe6_iq1_m_down_p4_r2: CudaFunction,
    pub moe6_iq2_xxs_down_p4_r2: CudaFunction,
    pub moe6_iq2_xs_down_p4_r2: CudaFunction,
    pub pool_mhc_mean: CudaFunction,
    pub dspark_attn_bidir_swa: CudaFunction,

    pub repack_iq1_m_soa16: CudaFunction,
    pub repack_iq2_xxs_soa16: CudaFunction,
    pub repack_iq2_xs_soa16: CudaFunction,
    pub repack_iq2_s_soa16: CudaFunction,
    pub repack_iq3_xxs_soa16: CudaFunction,
    pub repack_iq3_s_soa16_oop: CudaFunction,
    pub repack_q3_k_soa16_oop: CudaFunction,
    pub repack_mxfp4_soa16_oop: CudaFunction,
    pub repack_r4_to_soa16_iq1_m: CudaFunction,
    pub repack_r4_to_soa16_iq2_xxs: CudaFunction,
    pub repack_r4_to_soa16_iq2_xs: CudaFunction,
    pub repack_r4_to_soa16_iq2_s: CudaFunction,
    pub repack_r4_to_soa16_iq3_xxs: CudaFunction,
    pub repack_r4_to_soa16_iq3_s: CudaFunction,
    pub repack_r4_to_soa16_q3_k: CudaFunction,
    pub repack_r4_to_soa16_mxfp4: CudaFunction,
    pub moe6_iq1_m_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe6_iq1_m_soa16_down_p4: CudaFunction,
    pub moe6_iq2_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe6_iq2_xxs_soa16_down_p4: CudaFunction,
    pub moe6_iq2_xs_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe6_iq2_xs_soa16_down_p4: CudaFunction,
    pub moe6_iq2_s_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe6_iq2_s_soa16_down_p4: CudaFunction,
    pub moe6_iq3_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe6_iq3_xxs_soa16_down_p4: CudaFunction,
    pub moe6_iq3_s_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe6_iq3_s_soa16_down_p4: CudaFunction,
    pub moe6_q3_k_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe6_q3_k_soa16_down_p4: CudaFunction,
    pub moe6_mxfp4_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe6_mxfp4_soa16_down_p4: CudaFunction,
    pub moe_grouped_iq1_m_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq1_m_soa16_down_scatter_add: CudaFunction,
    pub moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq2_xxs_soa16_down_scatter_add: CudaFunction,
    pub moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq2_xs_soa16_down_scatter_add: CudaFunction,
    pub moe_grouped_iq2_s_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq2_s_soa16_down_scatter_add: CudaFunction,
    pub moe_grouped_iq3_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq3_xxs_soa16_down_scatter_add: CudaFunction,
    pub moe_grouped_iq3_s_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_iq3_s_soa16_down_scatter_add: CudaFunction,
    pub moe_grouped_q3_k_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_q3_k_soa16_down_scatter_add: CudaFunction,
    pub moe_grouped_mxfp4_soa16_gate_up_swiglu_q8: CudaFunction,
    pub moe_grouped_mxfp4_soa16_down_scatter_add: CudaFunction,
    pub gemv_iq1_m_soa16_q8_1: CudaFunction,
    pub gemv_iq2_xxs_soa16_q8_1: CudaFunction,
    pub gemv_iq2_xs_soa16_q8_1: CudaFunction,
    pub gemv_iq2_s_soa16_q8_1: CudaFunction,
    pub gemv_iq3_xxs_soa16_q8_1: CudaFunction,
    pub gemv_iq3_s_soa16_q8_1: CudaFunction,
    pub gemv_q3_k_soa16_q8_1: CudaFunction,
    pub gemv_mxfp4_soa16_q8_1: CudaFunction,
    pub dequant_iq1_m_soa16_f16: CudaFunction,
    pub dequant_iq2_xxs_soa16_f16: CudaFunction,
    pub dequant_iq2_xs_soa16_f16: CudaFunction,
    pub dequant_iq2_s_soa16_f16: CudaFunction,
    pub dequant_iq3_xxs_soa16_f16: CudaFunction,
    pub dequant_iq3_s_soa16_f16: CudaFunction,
    pub dequant_q3_k_soa16_f16: CudaFunction,
    pub dequant_mxfp4_soa16_f16: CudaFunction,
}

pub struct Dsv41Runtime {
    pub cfg: Dsv41Config,
    pub max_chunk: usize,
    pub max_ctx: usize,
    pub model: GgufModel,
    pub moe: CpuMoeExperts,
    pub vcache: Dsv41Vcache,
    pool: &'static Dsv41CpuPool,
    pub stats: RuntimeStats,
    phase_telemetry: Dsv41PhaseTelemetry,
    cpu_moe_r4_us: u64,
    cpu_moe_dax_us: u64,
    pub profile_phases: bool,
    pub use_cuda_graphs: bool,
    pub use_trunk_q8_1: bool,
    pub use_f32_splitk: bool,
    pub prefill_pcie_frac: f32,
    pub decode_pcie_min: usize,
    pub opt_moe6: u8,
    pub opt_mt: bool,
    pub opt_trunk: bool,
    pub opt_attn: bool,
    pub opt_engram: bool,
    pub opt_r2_moe6: bool,
    pub opt_r2_q5k: bool,
    pub opt_r2_hc: bool,
    pub opt_r2_attn: u8,
    pub opt_r2_q80: bool,
    pub opt_gpu_soa: bool,
    pub decode_mt_pcie_frac: f32,
    pub decode_mt_pcie_min_mult: usize,
    pub deterministic: bool,
    pub runtime_cfg: Dsv41RuntimeConfig,
    debug_stats: bool,
    prefill_profile: bool,

    decode_graphs_slots: Vec<[[Option<DecodeGraphs>; 9]; 2]>,
    decode_graphs_batch: [[Option<DecodeGraphs>; 9]; 2],
    gpu_breakdown: Option<GpuBreakdown>,
    dspark_main_hidden: Option<CudaBuffer>,
    pub(super) dspark_captured_tokens: usize,
    dspark_r4_preload: Option<crate::dspark::DsparkPreloadHandle>,
    _cublas: CublasHandle,
    pub stream: CudaStream,
    stream_d2h: CudaStream,
    stream_pcie: CudaStream,
    stream_soa_repack: CudaStream,
    ev_router_ready: CudaEvent,
    ev_d2h_done: CudaEvent,
    ev_soa_repack: CudaEvent,
    soa_repack_in_flight: bool,
    ev_pcie_ready: [CudaEvent; 4],
    ev_pcie_done: [CudaEvent; 4],
    ev_pcie_h2d_done: [CudaEvent; 4],
    ev_engram_ready: Vec<CudaEvent>,
    pub kernels: Kernels,
    pub lora_ptx: Dsv41LoraPtx,
    pub compact_shortlist_ptx: Dsv41CompactShortlistPtx,
    _module: CudaModule,
    pub weight_bufs: Vec<CudaBuffer>,
    pub kv: Dsv41KvCache,
    pub extra_kv: Vec<Dsv41KvCache>,

    d_iq1s_grid: CudaBuffer,
    tex_iq2xxs_grid: CudaTexObject,
    d_iq2xxs_grid: CudaBuffer,
    d_iq2xs_grid: CudaBuffer,
    d_iq2s_grid: CudaBuffer,
    d_iq3xxs_grid: CudaBuffer,
    d_iq3s_grid: CudaBuffer,
    d_ksigns_iq2xs: CudaBuffer,
    pub d_soa_repack_scratch: Option<CudaBuffer>,
    d_pcie_soa_scratch: Option<CudaBuffer>,

    pub layers: Vec<TrunkLayer>,
    output_norm: DevWeight,
    pub output_weight: DevWeight,

    pub w_f16_stage: CudaBuffer,
    x_f16_stage: CudaBuffer,
    pub x_q8_1: CudaBuffer,
    pub cur_q8_1: CudaBuffer,
    pub inp_buf: CudaBuffer,
    sub_inp_tmp: CudaBuffer,
    pub cur_f32: CudaBuffer,
    pub hc_flat: CudaBuffer,
    pub hc_mixes: CudaBuffer,
    pub attn_pre: CudaBuffer,
    pub attn_post: CudaBuffer,
    pub attn_comb: CudaBuffer,
    pre_prev: CudaBuffer,
    ffn_post: CudaBuffer,
    ffn_comb: CudaBuffer,
    pub qr: CudaBuffer,
    pub q: CudaBuffer,
    pub kv_cur: CudaBuffer,
    pub attn_out: CudaBuffer,
    pub oa: CudaBuffer,
    comp_kv: CudaBuffer,
    comp_score: CudaBuffer,
    comp_latent: CudaBuffer,
    ik_buf: CudaBuffer,
    iq_buf: CudaBuffer,
    iw_buf: CudaBuffer,
    idx_scores: CudaBuffer,
    cand_blocks: CudaBuffer,
    topk_idx: CudaBuffer,
    pub shexp_gate: CudaBuffer,
    pub shexp_up: CudaBuffer,
    gpu_moe_x_tmp: CudaBuffer,
    pub gpu_moe_q8_x: CudaBuffer,
    pub gpu_moe_gate: CudaBuffer,
    gpu_moe_up: CudaBuffer,
    pub gpu_moe_q8_mid: CudaBuffer,
    gpu_moe_down: CudaBuffer,
    d_pcie_scratch: [CudaBuffer; 4],
    d_pcie_r4_stage: Option<CudaBuffer>,
    pcie_slot_stride: usize,
    dev_row_idxs: CudaBuffer,
    dev_row_weights: CudaBuffer,
    pub dev_moe_descs: CudaBuffer,
    pub moe_logits: CudaBuffer,
    pub dev_topk_ids: CudaBuffer,
    pub dev_topk_weights: CudaBuffer,
    pub dev_moe_out: CudaBuffer,
    dev_logits: CudaBuffer,
    compact_topk_layout: Dsv41CompactLogitsScratchLayout,
    compact_argmax_layout: Dsv41ArgmaxProbScratchLayout,
    compact_hist1024_layout: Dsv41Hist1024ScratchLayout,
    dev_compact_scratch: CudaBuffer,
    dev_compact_inv_temps: CudaBuffer,
    dev_compact_top_ps: CudaBuffer,
    dev_compact_top_ks: CudaBuffer,
    dev_compact_out: CudaBuffer,
    dev_hist1024_out: CudaBuffer,
    last_logits_rows: usize,
    pub(super) host_mailbox: MappedHostMailbox,
    pub(super) d_mailbox_seq_counter: CudaBuffer,
    pub(super) mailbox_seq: u64,
    pub(super) ddio_mailbox_layers_total: u64,
    pub dev_pos: CudaBuffer,
    dev_comp_pos: CudaBuffer,
    dev_n_vis_r2: CudaBuffer,
    dev_n_vis_r1: CudaBuffer,
    engram_rows_dev: Vec<CudaBuffer>,
    engram_kv_proj: CudaBuffer,
    pub(super) d_lora_scales: CudaBuffer,
    pub(super) d_proj_scales: CudaBuffer,
    pub(super) d_steer_scales: CudaBuffer,

    pin_emb: CudaPinnedBuffer,
    pin_engram_rows: Vec<CudaPinnedBuffer>,
    pin_pos: CudaPinnedBuffer,
    pin_comp_pos: CudaPinnedBuffer,
    pin_n_vis_r2: CudaPinnedBuffer,
    pin_n_vis_r1: CudaPinnedBuffer,
    pin_row_idxs: CudaPinnedBuffer,
    pin_row_weights: CudaPinnedBuffer,
    pin_moe_descs: CudaPinnedBuffer,
    pin_ids: CudaPinnedBuffer,
    pin_weights: CudaPinnedBuffer,
    pin_moe_logits: CudaPinnedBuffer,
    pin_cur: CudaPinnedBuffer,
    pin_moe_out: CudaPinnedBuffer,
    pin_logits: CudaPinnedBuffer,
    pin_compact_inv_temps: CudaPinnedBuffer,
    pin_compact_top_ps: CudaPinnedBuffer,
    pin_compact_top_ks: CudaPinnedBuffer,
    pin_compact_out: CudaPinnedBuffer,
    pin_hist1024_out: CudaPinnedBuffer,
    pin_lora_scales: CudaPinnedBuffer,
    pin_proj_scales: CudaPinnedBuffer,
    pin_steer_scales: CudaPinnedBuffer,
    h_pcie_stage: [CudaPinnedBuffer; 4],

    pub(super) lora_active: bool,
    lora_hash: u64,
    lora_pair_count: usize,
    lora_vram_bytes: usize,
    lora_skipped_3d_pairs: usize,
    pending_row_lora_scales: Vec<f32>,
    default_lora_scale: f32,

    pub(super) ortho_proj_ptx: Option<OrthoProjPtx>,
    pub(super) ortho_proj_active: bool,
    pub(super) ortho_proj_mode: OrthoProjMode,
    ortho_proj_hash: u64,
    ortho_proj_active_layers: usize,
    ortho_proj_vram_bytes: usize,
    pending_row_proj_scales: Vec<f32>,
    default_proj_scale: f32,

    pub(super) router_steer_active: bool,
    pub(super) router_steer_space: RouterSteerSpace,
    router_steer_hash: u64,
    router_steer_active_layers: usize,
    router_steer_vram_bytes: usize,
    pending_row_steer_scales: Vec<f32>,
    default_steer_scale: f32,

    pub(super) cassette_active: bool,
    cassette_hash: u64,
    cassette_active_layers: usize,
    cassette_vram_bytes: usize,
    pending_row_cassette_betas: Vec<f32>,
    default_cassette_beta: f32,
    d_cassette_betas: Option<CudaBuffer>,
    pin_cassette_betas: Option<CudaPinnedBuffer>,
    pub(super) short_followup_graph_steps: u64,
    pub(super) ced_yoco_skipped_layers: u64,
    pub(super) greedy_argmax_4b_steps: u64,
    pub(super) active_prefill_raw_valid_start: usize,
    pub(super) active_prefill_skip_l20_comp: bool,
    pub(super) active_prompt_end_pos: Option<usize>,

    pub(super) extract_last_tok_residuals: Option<Vec<Vec<f32>>>,

    exp_pairs: Vec<Vec<(usize, f32)>>,
    gpu_hits: Vec<(VramExpertLoc, usize)>,
    pcie_misses: Vec<usize>,
    cpu_misses: Vec<(usize, Vec<(usize, f32)>)>,
    access_eids: Vec<usize>,
    prefill_prompt_counts: Vec<u64>,
    host_engram_ids: Vec<u32>,
    decode_scratch: Dsv41DecodeHostScratch,
    pub vcache_soa_repacks: u64,

    host_exp_probs_b: Vec<Vec<f32>>,
    dax_throttle: DaxThermalThrottle,
    thermal_poller: Option<OptaneThermalPoller>,
    last_dax_epoch_at: Instant,
    last_dax_observed_bytes: u64,
    last_optane_temp_c: i32,
    last_dax_state: DaxThrottleState,
    last_dax_cache_prior_active: bool,

    profile_counts: Option<Vec<u64>>,
    record_profile_path: Option<PathBuf>,

    pub vocab_size: usize,
    pub token_embd_ty: GgmlType,
    pub engram_ty: Option<GgmlType>,
    pub trunk_vram_bytes: usize,
    trunk_non_shexp_vram_bytes: u64,
    trunk_shexp_vram_bytes: u64,
    output_head_vram_bytes: u64,
    pub ctx: CudaContext,
}

pub struct Dsv41DetGuard {
    pub(super) prev_det: bool,
    pub(super) prev_vcache_det: bool,
    pub(super) prev_r4_paused: bool,
    pub(super) _pause_r4: crate::cpu_iq::repack_r4::R4IdlePauseGuard,
}

#[derive(Clone, Debug)]
pub struct Dsv41RuntimeOptions {
    pub max_ctx: usize,
    pub max_slots: usize,
    pub vram_cache_mib: Option<usize>,
    pub prefill_pcie_frac: Option<f32>,
    pub expert_profile_path: Option<PathBuf>,
    pub record_profile_path: Option<PathBuf>,
    pub lora_path: Option<PathBuf>,
    pub lora_include_experts: bool,
    pub draft_shortlist_path: Option<PathBuf>,
}

impl Default for Dsv41RuntimeOptions {
    fn default() -> Self {
        Self {
            max_ctx: 8192,
            max_slots: 1,
            vram_cache_mib: None,
            prefill_pcie_frac: None,
            expert_profile_path: None,
            record_profile_path: None,
            lora_path: None,
            lora_include_experts: false,
            draft_shortlist_path: None,
        }
    }
}

pub(super) fn upload_lora_pairs_into_layers(
    ctx: &CudaContext,
    stream: &CudaStream,
    cfg: &Dsv41Config,
    layers: &mut [TrunkLayer],
    adapter: &LoraAdapter,
    include_experts: bool,
) -> Result<(usize, usize, usize), String> {
    if let Some(arch) = adapter.architecture() {
        if !matches!(arch, "deepseek41" | "deepseek2") {
            return Err(format!(
                "dsv41 LoRA architecture mismatch: expected deepseek41/deepseek2, got {arch}"
            ));
        }
    }
    for lyr in layers.iter_mut() {
        lyr.wo_b_lora = None;
        lyr.ffn_down_shexp_lora = None;
        lyr.engram_kv_lora = None;
    }
    let mut pair_count = 0usize;
    let mut skipped_3d = 0usize;
    let mut vram_bytes = 0usize;
    for (base_name, spec) in adapter.pairs() {
        let Some((il, target)) = parse_dsv41_lora_target(base_name) else {
            if spec.is_3d_experts && !include_experts {
                skipped_3d = skipped_3d.saturating_add(1);
                continue;
            }
            return Err(format!("unsupported dsv41 LoRA target '{base_name}'"));
        };
        if il >= layers.len() || il >= cfg.block_count {
            return Err(format!(
                "dsv41 LoRA target '{base_name}' layer {il} >= block_count {}",
                cfg.block_count
            ));
        }
        if target == Dsv41LoraTarget::FfnDownExps || spec.is_3d_experts {
            if !include_experts {
                skipped_3d = skipped_3d.saturating_add(1);
                continue;
            }
            return Err(format!(
                "dsv41 3D routed expert LoRA '{base_name}' requested via --lora-include-experts is unsupported in live dense-trunk LoRA mode"
            ));
        }
        if spec.rank == 0 || spec.rank > DSV41_LORA_MAX_RANK {
            return Err(format!(
                "dsv41 LoRA '{base_name}' rank {} outside 1..={DSV41_LORA_MAX_RANK}",
                spec.rank
            ));
        }
        let lyr = &mut layers[il];
        let (exp_in, exp_out) = match target {
            Dsv41LoraTarget::AttnOutputB => (lyr.wo_b.k_in, lyr.wo_b.n_out),
            Dsv41LoraTarget::FfnDownShexp => (lyr.ffn_down_shexp.k_in, lyr.ffn_down_shexp.n_out),
            Dsv41LoraTarget::EngramKv => {
                let ekv = lyr.engram_kv.ok_or_else(|| {
                    format!("dsv41 LoRA '{base_name}' targets engram_kv on non-engram layer {il}")
                })?;
                (ekv.k_in, ekv.n_out)
            }
            Dsv41LoraTarget::FfnDownExps => {
                return Err(format!("dsv41 3D routed expert LoRA '{base_name}' unsupported"));
            }
        };
        if spec.in_dim != exp_in || spec.out_dim != exp_out {
            return Err(format!(
                "dsv41 LoRA '{base_name}' shape ({}, {}) != expected ({exp_in}, {exp_out})",
                spec.in_dim, spec.out_dim
            ));
        }
        let (a_host, b_t_host) = adapter.load_pair_f32(base_name)?;
        let gpu_pair = Dsv41GpuLoraPair::upload_from_f32(
            ctx,
            stream,
            spec.rank,
            spec.in_dim,
            spec.out_dim,
            &a_host,
            &b_t_host,
        )?;
        vram_bytes = vram_bytes.saturating_add(gpu_pair.vram_bytes());
        match target {
            Dsv41LoraTarget::AttnOutputB => lyr.wo_b_lora = Some(gpu_pair),
            Dsv41LoraTarget::FfnDownShexp => lyr.ffn_down_shexp_lora = Some(gpu_pair),
            Dsv41LoraTarget::EngramKv => lyr.engram_kv_lora = Some(gpu_pair),
            Dsv41LoraTarget::FfnDownExps => {}
        }
        pair_count = pair_count.saturating_add(1);
    }
    stream.synchronize()?;
    Ok((pair_count, skipped_3d, vram_bytes))
}

impl Dsv41Runtime {
    #[inline]
    pub fn has_lora(&self) -> bool {
        self.lora_pair_count > 0
    }

    #[inline]
    pub fn lora_hash(&self) -> u64 {
        self.lora_hash
    }

    #[inline]
    pub fn lora_pair_count(&self) -> usize {
        self.lora_pair_count
    }

    #[inline]
    pub fn lora_vram_bytes(&self) -> usize {
        self.lora_vram_bytes
    }

    #[inline]
    pub fn lora_skipped_3d_pairs(&self) -> usize {
        self.lora_skipped_3d_pairs
    }

    pub fn set_default_lora_scale(&mut self, scale: f32) -> Result<(), String> {
        let s = validate_lora_scale(scale)?;
        if s != 0.0 && self.lora_pair_count == 0 {
            return Err("non-zero lora_scale requested but no LoRA adapter is loaded".to_string());
        }
        self.default_lora_scale = s;
        self.pending_row_lora_scales.clear();
        Ok(())
    }

    pub fn set_batch_lora_scales(&mut self, row_scales: &[f32]) {
        self.pending_row_lora_scales.clear();
        self.pending_row_lora_scales.extend_from_slice(row_scales);
    }

    pub fn attach_lora(
        &mut self,
        adapter: &LoraAdapter,
        include_experts: bool,
    ) -> Result<usize, String> {
        self.invalidate_decode_graphs();
        let (pair_count, skipped_3d, vram_bytes) = upload_lora_pairs_into_layers(
            &self.ctx,
            &self.stream,
            &self.cfg,
            &mut self.layers,
            adapter,
            include_experts,
        )?;
        self.lora_pair_count = pair_count;
        self.lora_skipped_3d_pairs = skipped_3d;
        self.lora_vram_bytes = vram_bytes;
        self.lora_hash = if pair_count > 0 {
            adapter.adapter_hash_u64()
        } else {
            0
        };
        self.lora_active = false;
        Ok(pair_count)
    }

    pub fn clear_lora(&mut self) {
        self.invalidate_decode_graphs();
        for lyr in self.layers.iter_mut() {
            lyr.wo_b_lora = None;
            lyr.ffn_down_shexp_lora = None;
            lyr.engram_kv_lora = None;
        }
        self.lora_pair_count = 0;
        self.lora_skipped_3d_pairs = 0;
        self.lora_vram_bytes = 0;
        self.lora_hash = 0;
        self.lora_active = false;
        self.default_lora_scale = 0.0;
        self.pending_row_lora_scales.clear();
    }

    pub(super) fn prepare_lora_scales_for_batch(&mut self, nt: usize) -> Result<bool, String> {
        if self.lora_pair_count == 0 || nt == 0 {
            self.pending_row_lora_scales.clear();
            self.lora_active = false;
            return Ok(false);
        }
        if nt > self.max_chunk {
            return Err(format!(
                "prepare_lora_scales_for_batch: nt ({nt}) exceeds max_chunk ({})",
                self.max_chunk
            ));
        }
        if self.pending_row_lora_scales.len() == nt {
            let mut any_nonzero = false;
            for &s in &self.pending_row_lora_scales[..nt] {
                if validate_lora_scale(s)? != 0.0 {
                    any_nonzero = true;
                }
            }
            if !any_nonzero {
                self.pending_row_lora_scales.clear();
                self.lora_active = false;
                return Ok(false);
            }
            // SAFETY: pin_lora_scales holds max_chunk f32 elements and nt <= max_chunk.
            let dst = unsafe { pin_mut_slice::<f32>(&mut self.pin_lora_scales, nt) };
            dst.copy_from_slice(&self.pending_row_lora_scales[..nt]);
            self.d_lora_scales.upload_at_async(0, dst, &self.stream)?;
            self.pending_row_lora_scales.clear();
            self.lora_active = true;
            return Ok(true);
        }
        self.pending_row_lora_scales.clear();
        let s = self.default_lora_scale;
        if s == 0.0 {
            self.lora_active = false;
            return Ok(false);
        }
        // SAFETY: pin_lora_scales holds max_chunk f32 elements and nt <= max_chunk.
        let dst = unsafe { pin_mut_slice::<f32>(&mut self.pin_lora_scales, nt) };
        dst.fill(s);
        self.d_lora_scales.upload_at_async(0, dst, &self.stream)?;
        self.lora_active = true;
        Ok(true)
    }

    #[inline]
    pub(super) fn lora_scales_ptr(&self, row_off: usize) -> CUdeviceptr {
        self.d_lora_scales.as_device_ptr() + (row_off * 4) as u64
    }

    #[inline]
    pub fn has_ortho_proj(&self) -> bool {
        self.ortho_proj_active_layers > 0
    }

    #[inline]
    pub fn ortho_proj_hash(&self) -> u64 {
        self.ortho_proj_hash
    }

    #[inline]
    pub fn ortho_proj_mode(&self) -> OrthoProjMode {
        self.ortho_proj_mode
    }

    #[inline]
    pub fn ortho_proj_active_layers(&self) -> usize {
        self.ortho_proj_active_layers
    }

    #[inline]
    pub fn ortho_proj_vram_bytes(&self) -> usize {
        self.ortho_proj_vram_bytes
    }

    pub fn set_default_proj_scale(&mut self, scale: f32) -> Result<(), String> {
        let s = validate_proj_strength(scale)?;
        if s != 0.0 && self.ortho_proj_active_layers == 0 {
            return Err("non-zero decensor_strength requested but no ortho_proj basis is loaded".to_string());
        }
        self.default_proj_scale = s;
        self.pending_row_proj_scales.clear();
        Ok(())
    }

    pub fn set_batch_proj_scales(&mut self, row_proj_scales: &[f32]) {
        self.pending_row_proj_scales.clear();
        self.pending_row_proj_scales.extend_from_slice(row_proj_scales);
    }

    pub fn attach_ortho_proj(
        &mut self,
        basis: &OrthoProjBasis,
        mode_override: Option<OrthoProjMode>,
    ) -> Result<(), String> {
        let arch = basis.architecture.trim();
        if !arch.is_empty()
            && !arch.eq_ignore_ascii_case("deepseek41")
            && !arch.eq_ignore_ascii_case("dsv41")
        {
            return Err(format!(
                "Dsv41Runtime::attach_ortho_proj architecture mismatch: expected 'deepseek41', got '{arch}'"
            ));
        }
        let d = self.cfg.n_embd;
        if basis.hidden_dim != d {
            return Err(format!(
                "Dsv41Runtime::attach_ortho_proj hidden_dim {} != model n_embd {d}",
                basis.hidden_dim
            ));
        }
        if self.ortho_proj_ptx.is_none() {
            self.ortho_proj_ptx = Some(OrthoProjPtx::load(&self.ctx)?);
        }
        let n_layers = self.layers.len();
        let mut staged_dev: Vec<Option<DeviceOrthoProjLayer>> = (0..n_layers).map(|_| None).collect();
        let mut staged_host: Vec<Option<OrthoProjLayerBasis>> = (0..n_layers).map(|_| None).collect();
        let mut active_count = 0usize;
        let mut vram_bytes = 0usize;
        for (&il, lb) in &basis.layers {
            if il >= n_layers {
                return Err(format!(
                    "Dsv41Runtime::attach_ortho_proj layer {il} out of range 0..{n_layers}"
                ));
            }
            let dev = DeviceOrthoProjLayer::upload(
                &self.ctx,
                &self.stream,
                &lb.basis,
                Some(&lb.thresholds),
                d,
                lb.rank,
            )?;
            vram_bytes = vram_bytes.saturating_add(dev.vram_bytes());
            staged_dev[il] = Some(dev);
            staged_host[il] = Some(lb.clone());
            active_count += 1;
        }
        if active_count == 0 {
            return Err("Dsv41Runtime::attach_ortho_proj basis has 0 active layers".to_string());
        }
        self.stream.synchronize()?;
        self.invalidate_decode_graphs();
        for (il, lyr) in self.layers.iter_mut().enumerate() {
            lyr.ortho_proj = staged_dev[il].take();
            lyr.ortho_proj_host = staged_host[il].take();
        }
        self.ortho_proj_mode = basis.effective_mode(mode_override);
        self.ortho_proj_hash = basis.proj_hash_u64();
        self.ortho_proj_active_layers = active_count;
        self.ortho_proj_vram_bytes = vram_bytes;
        self.ortho_proj_active = false;
        Ok(())
    }

    pub fn clear_ortho_proj(&mut self) {
        self.invalidate_decode_graphs();
        for lyr in self.layers.iter_mut() {
            lyr.ortho_proj = None;
            lyr.ortho_proj_host = None;
        }
        self.ortho_proj_mode = OrthoProjMode::HalfSpace;
        self.ortho_proj_hash = 0;
        self.ortho_proj_active_layers = 0;
        self.ortho_proj_vram_bytes = 0;
        self.ortho_proj_active = false;
        self.default_proj_scale = 0.0;
        self.pending_row_proj_scales.clear();
    }

    pub(super) fn prepare_proj_scales_for_batch(&mut self, nt: usize) -> Result<bool, String> {
        if self.ortho_proj_active_layers == 0 || nt == 0 {
            self.pending_row_proj_scales.clear();
            self.ortho_proj_active = false;
            return Ok(false);
        }
        if nt > self.max_chunk {
            return Err(format!(
                "prepare_proj_scales_for_batch: nt ({nt}) exceeds max_chunk ({})",
                self.max_chunk
            ));
        }
        let mut any_nonzero = false;
        // SAFETY: pin_proj_scales holds max_chunk f32 elements and nt <= max_chunk.
        let dst = unsafe { pin_mut_slice::<f32>(&mut self.pin_proj_scales, nt) };
        if self.pending_row_proj_scales.len() == nt {
            for (slot, &s) in dst.iter_mut().zip(self.pending_row_proj_scales.iter()) {
                let v = validate_proj_strength(s)?;
                *slot = v;
                if v != 0.0 {
                    any_nonzero = true;
                }
            }
        } else {
            let v = self.default_proj_scale;
            dst.fill(v);
            any_nonzero = v != 0.0;
        }
        self.pending_row_proj_scales.clear();
        self.d_proj_scales.upload_at_async(0, dst, &self.stream)?;
        self.ortho_proj_active = any_nonzero;
        Ok(any_nonzero)
    }

    #[inline]
    pub(super) fn proj_scales_ptr(&self, row_off: usize) -> CUdeviceptr {
        self.d_proj_scales.as_device_ptr() + (row_off * 4) as u64
    }

    #[inline]
    pub fn has_router_steer(&self) -> bool {
        self.router_steer_active_layers > 0
    }

    #[inline]
    pub fn router_steer_hash_u64(&self) -> u64 {
        self.router_steer_hash
    }

    #[inline]
    pub fn router_steer_space(&self) -> RouterSteerSpace {
        self.router_steer_space
    }

    #[inline]
    pub fn router_steer_active_layers(&self) -> usize {
        self.router_steer_active_layers
    }

    #[inline]
    pub fn router_steer_vram_bytes(&self) -> usize {
        self.router_steer_vram_bytes
    }

    pub fn set_default_steer_scale(&mut self, scale: f32) -> Result<(), String> {
        let s = validate_steer_strength(scale)?;
        if s != 0.0 && self.router_steer_active_layers == 0 {
            return Err(
                "non-zero router_steer_strength requested but no router_steer bias is loaded"
                    .to_string(),
            );
        }
        self.default_steer_scale = s;
        self.pending_row_steer_scales.clear();
        Ok(())
    }

    pub fn set_batch_steer_scales(&mut self, row_steer_scales: &[f32]) {
        self.pending_row_steer_scales.clear();
        self.pending_row_steer_scales.extend_from_slice(row_steer_scales);
    }

    pub fn attach_router_steer(&mut self, bias: &RouterSteerBias) -> Result<(), String> {
        let arch = bias.architecture.trim();
        if !arch.is_empty()
            && !arch.eq_ignore_ascii_case("deepseek41")
            && !arch.eq_ignore_ascii_case("dsv41")
        {
            return Err(format!(
                "Dsv41Runtime::attach_router_steer architecture mismatch: expected 'deepseek41', got '{arch}'"
            ));
        }
        let n_layers = self.layers.len();
        let n_exp = self.cfg.n_expert;
        if bias.n_experts != n_exp {
            return Err(format!(
                "Dsv41Runtime::attach_router_steer n_experts {} != model n_expert {n_exp}",
                bias.n_experts
            ));
        }
        if bias.n_layers > n_layers {
            return Err(format!(
                "Dsv41Runtime::attach_router_steer n_layers {} > model layers {n_layers}",
                bias.n_layers
            ));
        }
        let mut staged: Vec<Option<CudaBuffer>> = (0..n_layers).map(|_| None).collect();
        let mut active_count = 0usize;
        let mut vram_bytes = 0usize;
        for il in 0..bias.n_layers {
            if !bias.has_nonzero_layer(il) {
                continue;
            }
            if let Some(row) = bias.layer_bias(il) {
                let bytes = n_exp * 4;
                let buf = self.ctx.alloc_bytes(bytes)?;
                buf.upload_at_async(0, row, &self.stream)?;
                vram_bytes = vram_bytes.saturating_add(bytes);
                staged[il] = Some(buf);
                active_count += 1;
            }
        }
        if active_count == 0 {
            return Err("Dsv41Runtime::attach_router_steer bias has 0 non-zero layers".to_string());
        }
        self.stream.synchronize()?;
        self.invalidate_decode_graphs();
        for (il, lyr) in self.layers.iter_mut().enumerate() {
            lyr.router_steer = staged[il].take();
        }
        self.router_steer_space = bias.space;
        self.router_steer_hash = bias.steer_hash_u64();
        self.router_steer_active_layers = active_count;
        self.router_steer_vram_bytes = vram_bytes;
        self.router_steer_active = false;
        Ok(())
    }

    pub fn clear_router_steer(&mut self) {
        self.invalidate_decode_graphs();
        for lyr in self.layers.iter_mut() {
            lyr.router_steer = None;
        }
        self.router_steer_space = RouterSteerSpace::Selection;
        self.router_steer_hash = 0;
        self.router_steer_active_layers = 0;
        self.router_steer_vram_bytes = 0;
        self.router_steer_active = false;
        self.default_steer_scale = 0.0;
        self.pending_row_steer_scales.clear();
    }

    pub(super) fn prepare_steer_scales_for_batch(&mut self, nt: usize) -> Result<bool, String> {
        if self.router_steer_active_layers == 0 || nt == 0 {
            self.pending_row_steer_scales.clear();
            self.router_steer_active = false;
            return Ok(false);
        }
        if nt > self.max_chunk {
            return Err(format!(
                "prepare_steer_scales_for_batch: nt ({nt}) exceeds max_chunk ({})",
                self.max_chunk
            ));
        }
        let mut any_nonzero = false;
        // SAFETY: pin_steer_scales holds max_chunk f32 elements and nt <= max_chunk.
        let dst = unsafe { pin_mut_slice::<f32>(&mut self.pin_steer_scales, nt) };
        if self.pending_row_steer_scales.len() == nt {
            for (slot, &s) in dst.iter_mut().zip(self.pending_row_steer_scales.iter()) {
                let v = validate_steer_strength(s)?;
                *slot = v;
                if v != 0.0 {
                    any_nonzero = true;
                }
            }
        } else {
            let v = self.default_steer_scale;
            dst.fill(v);
            any_nonzero = v != 0.0;
        }
        self.pending_row_steer_scales.clear();
        self.d_steer_scales.upload_at_async(0, dst, &self.stream)?;
        self.router_steer_active = any_nonzero;
        Ok(any_nonzero)
    }

    #[inline]
    pub(super) fn steer_scales_ptr(&self, row_off: usize) -> CUdeviceptr {
        self.d_steer_scales.as_device_ptr() + (row_off * 4) as u64
    }

    #[inline]
    pub fn has_cassette(&self) -> bool {
        self.cassette_active_layers > 0
    }

    #[inline]
    pub fn cassette_hash(&self) -> u64 {
        self.cassette_hash
    }

    #[inline]
    pub fn cassette_vram_bytes(&self) -> usize {
        self.cassette_vram_bytes
    }

    #[inline]
    pub fn dspark_captured_tokens(&self) -> usize {
        self.dspark_captured_tokens
    }

    #[inline]
    pub fn set_active_prompt_end_pos(&mut self, end_pos: Option<usize>) -> Option<usize> {
        core::mem::replace(&mut self.active_prompt_end_pos, end_pos)
    }

    #[inline]
    pub fn short_followup_graph_steps(&self) -> u64 {
        self.short_followup_graph_steps
    }

    #[inline]
    pub fn ced_yoco_skipped_layers(&self) -> u64 {
        self.ced_yoco_skipped_layers
    }

    #[inline]
    pub fn greedy_argmax_4b_steps(&self) -> u64 {
        self.greedy_argmax_4b_steps
    }

    pub fn set_default_cassette_beta(&mut self, beta: f32) -> Result<(), String> {
        let b = validate_cassette_beta(beta).map_err(|e| e.to_string())?;
        if b != 0.0 && self.cassette_active_layers == 0 {
            return Err(
                "non-zero cassette_beta requested but no --cassette is loaded".to_string(),
            );
        }
        self.default_cassette_beta = b;
        self.pending_row_cassette_betas.clear();
        Ok(())
    }

    pub fn set_batch_cassette_betas(&mut self, row_cassette_betas: &[f32]) {
        self.pending_row_cassette_betas.clear();
        self.pending_row_cassette_betas
            .extend_from_slice(row_cassette_betas);
    }

    pub fn attach_cassette_bias_table(&mut self, table: &CassetteBiasTable) -> Result<(), String> {
        if table.is_empty() {
            self.clear_cassette_bias_table();
            return Ok(());
        }
        if table.n_layers() != self.cfg.block_count || table.n_experts() != self.cfg.n_expert {
            return Err(format!(
                "Dsv41Runtime::attach_cassette_bias_table dimension mismatch: got ({}, {}), expected ({}, {})",
                table.n_layers(),
                table.n_experts(),
                self.cfg.block_count,
                self.cfg.n_expert
            ));
        }
        let n_exp = self.cfg.n_expert;
        let mut staged: Vec<Option<CudaBuffer>> = (0..self.cfg.block_count).map(|_| None).collect();
        let mut active_count = 0usize;
        let mut vram_bytes = 0usize;
        for il in 0..self.cfg.block_count {
            if let Some(unit_row) = table.build_layer_unit_bias_vec(il) {
                let bytes = n_exp * 4;
                let buf = self.ctx.alloc_bytes(bytes)?;
                buf.upload_at_async(0, &unit_row, &self.stream)?;
                vram_bytes = vram_bytes.saturating_add(bytes);
                staged[il] = Some(buf);
                active_count += 1;
            }
        }
        let beta_bytes = self.max_chunk * 4;
        let d_betas = self.ctx.alloc_bytes(beta_bytes)?;
        let pin_betas = self.ctx.alloc_pinned_bytes(beta_bytes)?;
        vram_bytes = vram_bytes.saturating_add(beta_bytes);
        self.stream.synchronize()?;
        self.invalidate_decode_graphs();
        for (il, lyr) in self.layers.iter_mut().enumerate() {
            lyr.cassette_bias = staged[il].take();
        }
        self.d_cassette_betas = Some(d_betas);
        self.pin_cassette_betas = Some(pin_betas);
        self.cassette_hash = table.hash64();
        self.cassette_active_layers = active_count;
        self.cassette_vram_bytes = vram_bytes;
        self.cassette_active = false;
        Ok(())
    }

    pub fn clear_cassette_bias_table(&mut self) {
        self.invalidate_decode_graphs();
        for lyr in self.layers.iter_mut() {
            lyr.cassette_bias = None;
        }
        self.d_cassette_betas = None;
        self.pin_cassette_betas = None;
        self.cassette_hash = 0;
        self.cassette_active_layers = 0;
        self.cassette_vram_bytes = 0;
        self.cassette_active = false;
        self.default_cassette_beta = 0.0;
        self.pending_row_cassette_betas.clear();
    }

    pub(super) fn prepare_cassette_betas_for_batch(&mut self, nt: usize) -> Result<bool, String> {
        if self.cassette_active_layers == 0 || nt == 0 {
            self.pending_row_cassette_betas.clear();
            self.cassette_active = false;
            return Ok(false);
        }
        if nt > self.max_chunk {
            return Err(format!(
                "prepare_cassette_betas_for_batch: nt ({nt}) exceeds max_chunk ({})",
                self.max_chunk
            ));
        }
        let (Some(ref mut pin_betas), Some(ref d_betas)) =
            (self.pin_cassette_betas.as_mut(), self.d_cassette_betas.as_ref())
        else {
            self.pending_row_cassette_betas.clear();
            self.cassette_active = false;
            return Ok(false);
        };
        let mut any_nonzero = false;
        // SAFETY: pin_cassette_betas holds max_chunk f32 elements and nt <= max_chunk.
        let dst = unsafe { pin_mut_slice::<f32>(pin_betas, nt) };
        if self.pending_row_cassette_betas.len() == nt {
            for (slot, &b) in dst.iter_mut().zip(self.pending_row_cassette_betas.iter()) {
                let v = validate_cassette_beta(b).map_err(|e| e.to_string())?;
                *slot = v;
                if v != 0.0 {
                    any_nonzero = true;
                }
            }
        } else {
            let v = self.default_cassette_beta;
            dst.fill(v);
            any_nonzero = v != 0.0;
        }
        self.pending_row_cassette_betas.clear();
        d_betas.upload_at_async(0, dst, &self.stream)?;
        self.cassette_active = any_nonzero;
        Ok(any_nonzero)
    }

    #[inline]
    pub(super) fn cassette_betas_ptr(&self, row_off: usize) -> CUdeviceptr {
        match self.d_cassette_betas {
            Some(ref buf) => buf.as_device_ptr() + (row_off * 4) as u64,
            None => 0,
        }
    }

    #[inline]
    pub(super) fn effective_raw_valid_start(&self, il: usize, kv_slot_idx: usize) -> i32 {
        if il < crate::config::DSV41_YOCO_SPLIT_LAYER {
            return 0;
        }
        let kv_vs = self.kv_slot(kv_slot_idx).consumer_raw_valid_start;
        kv_vs.max(self.active_prefill_raw_valid_start) as i32
    }

    pub fn extract_layer_residuals_f32(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>, String> {
        if tokens.is_empty() {
            return Err("Dsv41Runtime::extract_layer_residuals_f32 requires non-empty tokens".to_string());
        }
        self.reset()?;
        let prev_default = self.default_proj_scale;
        let prev_steer = self.default_steer_scale;
        self.default_proj_scale = 0.0;
        self.default_steer_scale = 0.0;
        self.pending_row_proj_scales.clear();
        self.pending_row_steer_scales.clear();
        let n = tokens.len();
        let mut off = 0usize;
        let res = (|| -> Result<Vec<Vec<f32>>, String> {
            while off < n {
                let chunk_len = (n - off).min(self.max_chunk);
                let is_last = off + chunk_len == n;
                if is_last {
                    self.extract_last_tok_residuals = Some(Vec::with_capacity(self.cfg.block_count));
                }
                let _ = self.forward_chunk_impl_slot_readout(
                    0,
                    &tokens[off..off + chunk_len],
                    tokens,
                    off,
                    false,
                    false,
                    false,
                    Dsv41HeadReadout::Full,
                )?;
                off += chunk_len;
            }
            self.extract_last_tok_residuals
                .take()
                .ok_or_else(|| "extract_layer_residuals_f32 produced no residuals".to_string())
        })();
        self.extract_last_tok_residuals = None;
        self.default_proj_scale = prev_default;
        self.default_steer_scale = prev_steer;
        res
    }

    #[inline]
    pub fn max_slots(&self) -> usize {
        1 + self.extra_kv.len()
    }

    #[inline]
    pub fn kv_slot(&self, slot: usize) -> &Dsv41KvCache {
        if slot == 0 {
            &self.kv
        } else {
            &self.extra_kv[slot - 1]
        }
    }

    #[inline]
    pub fn kv_slot_mut(&mut self, slot: usize) -> &mut Dsv41KvCache {
        if slot == 0 {
            &mut self.kv
        } else {
            &mut self.extra_kv[slot - 1]
        }
    }

    #[inline]
    pub fn dax_throttle(&self) -> &DaxThermalThrottle {
        &self.dax_throttle
    }

    #[inline]
    pub fn dax_thermal_state(&self) -> DaxThrottleState {
        self.dax_throttle.state()
    }

    #[inline]
    pub fn dax_cache_prior_active(&self) -> bool {
        self.dax_throttle.cache_prior_decision().cache_prior_active
    }

    #[inline]
    pub fn last_optane_temp_c(&self) -> i32 {
        self.last_optane_temp_c
    }

    #[inline]
    pub fn thermal_poller_live(&self) -> bool {
        self.thermal_poller
            .as_ref()
            .is_some_and(|p| p.snapshot().live_sensor)
    }

    #[inline]
    pub fn host_exp_probs_b(&self, il: usize) -> Option<&[f32]> {
        self.host_exp_probs_b.get(il).map(Vec::as_slice)
    }

    #[inline]
    pub fn pf20_d2d_promotes(&self) -> u64 {
        self.vcache.pf20_d2d_promotes()
    }

    #[inline]
    pub fn ddio_mailbox_layers(&self) -> u64 {
        self.ddio_mailbox_layers_total
    }

    #[inline]
    pub fn hist1024_sampling(&self) -> bool {
        self.runtime_cfg.hist1024_sampling
    }

    #[inline]
    pub fn ddio_mailbox_enabled(&self) -> bool {
        self.runtime_cfg.ddio_mailbox
    }

    #[inline]
    pub(super) fn can_use_ddio_post_attn(&self, nt: usize) -> bool {
        self.runtime_cfg.ddio_mailbox
            && self.opt_trunk
            && nt >= 1
            && nt <= DSV41_MAILBOX_MAX_NT
            && self.cfg.n_expert <= 512
            && self.cfg.n_expert_used.saturating_mul(DSV41_MAILBOX_MAX_NT) <= DSV41_MAILBOX_MAX_TOPK
            && self.cfg.n_embd <= DSV41_MAILBOX_MAX_DIM
    }
}

#[inline]
pub fn div_ceil(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

fn dsv4_rope_attn_factor(freq_scale: f32, ext_factor: f32) -> f32 {
    if ext_factor == 0.0 {
        1.0
    } else {
        1.0 / (1.0 + 0.1 * (1.0 / freq_scale).ln())
    }
}

#[inline]
// SAFETY: caller guarantees len * size_of::<T>() <= buf.bytes(), proper alignment, initialized elements, and no concurrent mutable aliases.
unsafe fn pin_slice<T>(buf: &CudaPinnedBuffer, len: usize) -> &[T] {
    debug_assert!(len * core::mem::size_of::<T>() <= buf.bytes());
    // SAFETY: caller guarantees pinned buffer bounds, alignment, initialization, and aliasing invariants.
    unsafe { core::slice::from_raw_parts(buf.as_ptr() as *const T, len) }
}

#[inline]
// SAFETY: caller guarantees len * size_of::<T>() <= buf.bytes(), proper alignment, and exclusive access without concurrent GPU writes.
unsafe fn pin_mut_slice<T>(buf: &mut CudaPinnedBuffer, len: usize) -> &mut [T] {
    debug_assert!(len * core::mem::size_of::<T>() <= buf.bytes());
    // SAFETY: caller guarantees pinned buffer bounds, alignment, and exclusive mutable access.
    unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut T, len) }
}

impl Drop for Dsv41Runtime {
    fn drop(&mut self) {
        let _ = self.flush_expert_profile();
        let _ = self.stream.synchronize();
        let _ = self.stream_d2h.synchronize();
        let _ = self.stream_pcie.synchronize();
        let _ = self.stream_soa_repack.synchronize();
        let _ = self.vcache.sync_copy_stream();
        self.invalidate_decode_graphs();
        self.moe.wait_cpu_jobs_bg(self.pool);
        self.moe.stop_r4_prewarm();
    }
}

// SAFETY: Dsv41Runtime owns its CUDA context/streams and synchronizes all async work before drop; callers serialize &mut self access.
unsafe impl Send for Dsv41Runtime {}
