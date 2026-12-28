pub mod async_step;
pub mod cuda_graphs;
pub mod decode;
pub mod dflash2_gpu;
pub mod init;
pub mod plan;
pub mod prefill;
pub mod telemetry;
pub mod kernels;
mod ops;
mod slots;

use std::path::PathBuf;

use ti_cuda::{
    CopyEventSlot, CublasHandle, CublasLtHandle, CudaBuffer, CudaContext, CudaEvent,
    CudaMappedPinnedBuffer, CudaModule, CudaPinnedBuffer, CudaStream, CudaVmmRange,
};
use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::{Qwen4Config, Qwen4RuntimeConfig, Qwen4Variant, Qwen4VramPlan};
use crate::cpu_iq::Qwen4CpuPool;
use crate::draft_head_1bit::DraftHead1BitMeta;
use crate::moe::CpuMoeDispatch;
use crate::mtp::Qwen4MtpHeadDev;
use crate::ple::{PleHashConfig, PleTable};
use crate::state::{GdnCheckpointPool, MtpSpecShadow, Qwen4SlotState};
use crate::vcache::{DaxDirectWindow, ExpertSlotPtrs, Qwen4Vcache};

use self::async_step::{PureVramAsyncPipeline, ASYNC_STEP_RING_SLOTS};
use self::cuda_graphs::DecodeGraphs;
use self::dflash2_gpu::Dflash2GpuState;
pub use self::kernels::Kernels;
use self::telemetry::Qwen4Stats;

pub const PREFILL_CHUNK_MAX: usize = 16_384;
pub const PREFILL_GPU_STATIC_MAX: usize = 4096;
pub const PREFILL_SUBCHUNK: usize = 1024;
pub const PREFILL_EXP_MAX_M: usize = 512;
pub const MOE_GROUP_MAX: usize = 256;
pub const MOE_GROUP_MID_MAX: usize = 512;
const _: () = assert!(PREFILL_EXP_MAX_M >= MOE_GROUP_MID_MAX);
pub const DECODE_BATCH_MAX: usize = 8;
pub const QSA_TOPK_MAX_CELLS: usize = 2051;
pub const QSA_IDX_BATCH: usize = 8;
pub const GDN_WY32_CHUNK_SIZE: usize = 32;
pub const QSA_PROMPT_ATTN_SMEM_BYTES: u32 = 16_064;
pub const QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES: u32 = 17_440;
pub const QSA_TOPK_SAMPLE_STEP_SMEM_BYTES: u32 = 17_440;
const _: () = assert!(QSA_PROMPT_ATTN_SMEM_BYTES <= 17_920);
const _: () = assert!(QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES <= 17_920);
const _: () = assert!(QSA_TOPK_SAMPLE_STEP_SMEM_BYTES <= 17_920);
pub const QSA_DECODE_MAX_SPLITS: usize = 32;
pub const Q8_1_BLOCK_BYTES: usize = 40;
pub const W_F16_SCRATCH_ELEMS: usize = 33_554_432;
pub const ARGMAX_PARTS: usize = 68;
pub const COMPACT_LOGITS_TOP_K: usize = 64;
pub const COMPACT_LOGITS_PARTS: usize = 64;
pub const DFLASH2_TAP_LAYERS: [usize; 5] = [5, 15, 25, 35, 45];

pub type Qwen4Engine = Qwen4Runtime;

#[derive(Clone, Debug)]
pub struct CompactLogitsRow {
    pub max_logit: f32,
    pub sum_exp_all: f64,
    pub pairs: Vec<(usize, f32)>,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct BatchSegDesc {
    pub slot_id: i32,
    pub row_off: i32,
    pub row_len: i32,
    pub start_pos: i32,
    pub write_back: i32,
    pub pad0: i32,
    pub pad1: i32,
    pub pad2: i32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct BatchStepDesc {
    pub tok_ids: [i32; 8],
    pub row_pos: [i32; 8],
    pub row_slot: [i32; 8],
    pub row_seg: [i32; 8],
    pub inv_temps: [f32; 8],
    pub n_rows: i32,
    pub n_segs: i32,
    pub top_k_req: i32,
    pub pad0: i32,
    pub segs: [BatchSegDesc; 8],
    pub row_qsa_splits: [i32; 8],
    pub row_qsa_split_off: [i32; 8],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct CompactLogitsWire {
    pub max_logit: f32,
    pub count: i32,
    pub sum_exp_all: f64,
    pub ids: [i32; COMPACT_LOGITS_TOP_K],
    pub vals: [f32; COMPACT_LOGITS_TOP_K],
}

impl Default for CompactLogitsWire {
    fn default() -> Self {
        Self {
            max_logit: f32::NEG_INFINITY,
            count: 0,
            sum_exp_all: 0.0,
            ids: [0; COMPACT_LOGITS_TOP_K],
            vals: [0.0; COMPACT_LOGITS_TOP_K],
        }
    }
}

pub struct SlotPtrTablesDev {
    pub max_slots: usize,
    pub gdn_s: Vec<CudaBuffer>,
    pub gdn_conv: Vec<CudaBuffer>,
    pub gdn_replay_qkv: Vec<CudaBuffer>,
    pub gdn_replay_beta: Vec<CudaBuffer>,
    pub gdn_replay_alpha: Vec<CudaBuffer>,
    pub ple_conv: Vec<CudaBuffer>,
    pub ple_replay_normed: Vec<CudaBuffer>,
    pub qsa_vram_kv: Vec<CudaBuffer>,
    pub qsa_host_kv: Vec<CudaBuffer>,
    pub qsa_page_table: Vec<CudaBuffer>,
    pub qsa_idx_raw: Vec<CudaBuffer>,
    pub qsa_idx_pool: Vec<CudaBuffer>,
    pub qsa_replay_k_idx: Vec<CudaBuffer>,
    pub res_hc_after: CudaBuffer,
}

impl SlotPtrTablesDev {
    pub fn alloc(ctx: &CudaContext, cfg: &Qwen4Config, max_slots: usize) -> Result<Self, String> {
        let n_slots = max_slots.max(1);
        let row_bytes = n_slots * 8;
        let n_gdn = cfg.n_gdn_trunk();
        let n_ple = cfg.ple_layers.len();
        let n_qsa = cfg.n_qsa_total();
        let n_qsa_idx = if cfg.has_indexer() { n_qsa } else { 0 };
        let alloc_vec = |n: usize| -> Result<Vec<CudaBuffer>, String> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(ctx.alloc_bytes(row_bytes)?);
            }
            Ok(v)
        };
        Ok(Self {
            max_slots: n_slots,
            gdn_s: alloc_vec(n_gdn)?,
            gdn_conv: alloc_vec(n_gdn)?,
            gdn_replay_qkv: alloc_vec(n_gdn)?,
            gdn_replay_beta: alloc_vec(n_gdn)?,
            gdn_replay_alpha: alloc_vec(n_gdn)?,
            ple_conv: alloc_vec(n_ple)?,
            ple_replay_normed: alloc_vec(n_ple)?,
            qsa_vram_kv: alloc_vec(n_qsa)?,
            qsa_host_kv: alloc_vec(n_qsa)?,
            qsa_page_table: alloc_vec(n_qsa)?,
            qsa_idx_raw: alloc_vec(n_qsa_idx)?,
            qsa_idx_pool: alloc_vec(n_qsa_idx)?,
            qsa_replay_k_idx: alloc_vec(n_qsa_idx)?,
            res_hc_after: ctx.alloc_bytes(row_bytes)?,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        let sum = |v: &[CudaBuffer]| -> usize { v.iter().map(CudaBuffer::bytes).sum() };
        sum(&self.gdn_s)
            + sum(&self.gdn_conv)
            + sum(&self.gdn_replay_qkv)
            + sum(&self.gdn_replay_beta)
            + sum(&self.gdn_replay_alpha)
            + sum(&self.ple_conv)
            + sum(&self.ple_replay_normed)
            + sum(&self.qsa_vram_kv)
            + sum(&self.qsa_host_kv)
            + sum(&self.qsa_page_table)
            + sum(&self.qsa_idx_raw)
            + sum(&self.qsa_idx_pool)
            + sum(&self.qsa_replay_k_idx)
            + self.res_hc_after.bytes()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MoeTopKDesc {
    pub g_ptrs: [u64; 16],
    pub u_ptrs: [u64; 16],
    pub d_ptrs: [u64; 16],
    pub weights: [f32; 16],
    pub n_hits: i32,
    pub pad0: i32,
}

#[repr(C)]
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

pub struct DevWeight {
    pub buf: CudaBuffer,
    pub ty: GgmlType,
    pub n_rows: usize,
    pub n_cols: usize,
    pub is_q8_soa: bool,
}

impl DevWeight {
    #[inline]
    pub fn dptr(&self) -> u64 {
        self.buf.as_device_ptr()
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.buf.bytes()
    }
}

pub enum HcDownInjectDev {
    Split { down: DevWeight, inject: DevWeight },
    Fused { down_inject: DevWeight },
}

impl HcDownInjectDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Split { down, inject } => down.bytes() + inject.bytes(),
            Self::Fused { down_inject } => down_inject.bytes(),
        }
    }
}

pub enum GdnQkvGateDev {
    Split { qkv: DevWeight, gate: DevWeight },
    Fused { qkv_gate: DevWeight },
}

impl GdnQkvGateDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Split { qkv, gate } => qkv.bytes() + gate.bytes(),
            Self::Fused { qkv_gate } => qkv_gate.bytes(),
        }
    }
}

pub enum GdnBetaAlphaDev {
    Split { beta: DevWeight, alpha: DevWeight },
    Fused { beta_alpha: DevWeight },
}

impl GdnBetaAlphaDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Split { beta, alpha } => beta.bytes() + alpha.bytes(),
            Self::Fused { beta_alpha } => beta_alpha.bytes(),
        }
    }
}

pub struct GdnLayerDev {
    pub gdn_slot: usize,
    pub qkv_gate: GdnQkvGateDev,
    pub beta_alpha: GdnBetaAlphaDev,
    pub ssm_conv1d: CudaBuffer,
    pub ssm_dt_bias: CudaBuffer,
    pub ssm_a: CudaBuffer,
    pub ssm_norm: CudaBuffer,
    pub ssm_out: DevWeight,
}

impl GdnLayerDev {
    pub fn bytes(&self) -> usize {
        self.qkv_gate.bytes()
            + self.beta_alpha.bytes()
            + self.ssm_conv1d.bytes()
            + self.ssm_dt_bias.bytes()
            + self.ssm_a.bytes()
            + self.ssm_norm.bytes()
            + self.ssm_out.bytes()
    }
}

pub struct QsaIndexerDev {
    pub idx_q_proj: DevWeight,
    pub idx_k_proj: DevWeight,
    pub idx_q_norm: CudaBuffer,
    pub idx_k_norm: CudaBuffer,
}

impl QsaIndexerDev {
    pub fn bytes(&self) -> usize {
        self.idx_q_proj.bytes()
            + self.idx_k_proj.bytes()
            + self.idx_q_norm.bytes()
            + self.idx_k_norm.bytes()
    }
}

pub struct QsaLayerDev {
    pub qsa_slot: usize,
    pub attn_q: DevWeight,
    pub attn_k: DevWeight,
    pub attn_v: DevWeight,
    pub attn_output: DevWeight,
    pub attn_q_norm: CudaBuffer,
    pub attn_k_norm: CudaBuffer,
    pub indexer: Option<QsaIndexerDev>,
}

impl QsaLayerDev {
    pub fn bytes(&self) -> usize {
        self.attn_q.bytes()
            + self.attn_k.bytes()
            + self.attn_v.bytes()
            + self.attn_output.bytes()
            + self.attn_q_norm.bytes()
            + self.attn_k_norm.bytes()
            + self.indexer.as_ref().map_or(0, QsaIndexerDev::bytes)
    }
}

pub enum MixerLayerDev {
    Gdn(GdnLayerDev),
    Qsa(QsaLayerDev),
}

impl MixerLayerDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Gdn(g) => g.bytes(),
            Self::Qsa(q) => q.bytes(),
        }
    }
}

pub struct PleLayerDev {
    pub ple_slot: usize,
    pub ple_key: DevWeight,
    pub ple_value: DevWeight,
    pub ple_norm_key: CudaBuffer,
    pub ple_norm_query: CudaBuffer,
    pub ple_norm_conv: CudaBuffer,
    pub ple_conv1d: CudaBuffer,
}

impl PleLayerDev {
    pub fn bytes(&self) -> usize {
        self.ple_key.bytes()
            + self.ple_value.bytes()
            + self.ple_norm_key.bytes()
            + self.ple_norm_query.bytes()
            + self.ple_norm_conv.bytes()
            + self.ple_conv1d.bytes()
    }
}

pub enum LayerResDev {
    Hc {
        hc_attn_norm: CudaBuffer,
        hc_attn_di: HcDownInjectDev,
        hc_attn_up: DevWeight,
        hc_ffn_norm: CudaBuffer,
        hc_ffn_di: HcDownInjectDev,
        hc_ffn_up: DevWeight,
    },
    Standard {
        attn_norm: CudaBuffer,
        post_attention_norm: CudaBuffer,
    },
}

impl LayerResDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Hc {
                hc_attn_norm,
                hc_attn_di,
                hc_attn_up,
                hc_ffn_norm,
                hc_ffn_di,
                hc_ffn_up,
            } => {
                hc_attn_norm.bytes()
                    + hc_attn_di.bytes()
                    + hc_attn_up.bytes()
                    + hc_ffn_norm.bytes()
                    + hc_ffn_di.bytes()
                    + hc_ffn_up.bytes()
            }
            Self::Standard {
                attn_norm,
                post_attention_norm,
            } => attn_norm.bytes() + post_attention_norm.bytes(),
        }
    }
}

pub enum OutputNormDev {
    Hc {
        norm: CudaBuffer,
        down: DevWeight,
        up: DevWeight,
    },
    Standard {
        output_norm: CudaBuffer,
    },
}

impl OutputNormDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Hc { norm, down, up } => norm.bytes() + down.bytes() + up.bytes(),
            Self::Standard { output_norm } => output_norm.bytes(),
        }
    }
}

pub struct DraftHead1BitDev {
    pub sign_bits: CudaBuffer,
    pub row_mu: CudaBuffer,
    pub row_scale: CudaBuffer,
    pub row_err_w: CudaBuffer,
    pub x_sum: CudaBuffer,
    pub x_norm: CudaBuffer,
    pub row_lb: CudaBuffer,
    pub row_ub: CudaBuffer,
    pub blk_max_ub: CudaBuffer,
    pub cand_ids: CudaBuffer,
    pub cand_count_mapped: CudaMappedPinnedBuffer,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub n_blocks: usize,
    pub cand_cap: usize,
}

impl DraftHead1BitDev {
    pub fn upload(
        ctx: &CudaContext,
        meta: &DraftHead1BitMeta,
        stream: &CudaStream,
    ) -> Result<Self, String> {
        let v = meta.vocab_size;
        let d = meta.hidden_dim;
        let n_blocks = meta.n_blocks;
        let cand_cap = v.min(16_384).max(1);
        let sign_bits = ctx.alloc_bytes((meta.sign_bits.len() * 4).max(4))?;
        if !meta.sign_bits.is_empty() {
            sign_bits.upload_async(&meta.sign_bits, stream)?;
        }
        let row_mu = ctx.alloc_bytes((v * 4).max(4))?;
        let row_scale = ctx.alloc_bytes((v * 4).max(4))?;
        let row_err_w = ctx.alloc_bytes((v * 4).max(4))?;
        if v > 0 {
            row_mu.upload_async(&meta.row_mu, stream)?;
            row_scale.upload_async(&meta.row_scale, stream)?;
            row_err_w.upload_async(&meta.row_err_w, stream)?;
        }
        Ok(Self {
            sign_bits,
            row_mu,
            row_scale,
            row_err_w,
            x_sum: ctx.alloc_bytes(DECODE_BATCH_MAX * 4)?,
            x_norm: ctx.alloc_bytes(DECODE_BATCH_MAX * 4)?,
            row_lb: ctx.alloc_bytes((DECODE_BATCH_MAX * v * 4).max(4))?,
            row_ub: ctx.alloc_bytes((DECODE_BATCH_MAX * v * 4).max(4))?,
            blk_max_ub: ctx.alloc_bytes((DECODE_BATCH_MAX * n_blocks * 4).max(4))?,
            cand_ids: ctx.alloc_bytes(cand_cap * 4)?,
            cand_count_mapped: ctx.alloc_mapped_pinned_bytes(64)?,
            vocab_size: v,
            hidden_dim: d,
            n_blocks,
            cand_cap,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.sign_bits.bytes()
            + self.row_mu.bytes()
            + self.row_scale.bytes()
            + self.row_err_w.bytes()
            + self.x_sum.bytes()
            + self.x_norm.bytes()
            + self.row_lb.bytes()
            + self.row_ub.bytes()
            + self.blk_max_ub.bytes()
            + self.cand_ids.bytes()
    }
}

pub struct Qwen4LayerDev {
    pub layer: usize,
    pub res: LayerResDev,
    pub mixer: MixerLayerDev,
    pub ple: Option<PleLayerDev>,
    pub ffn_gate_inp: DevWeight,
    pub ffn_gate_inp_shexp: DevWeight,
    pub ffn_gate_shexp: DevWeight,
    pub ffn_up_shexp: DevWeight,
    pub ffn_down_shexp: DevWeight,
}

impl Qwen4LayerDev {
    pub fn bytes(&self) -> usize {
        self.res.bytes()
            + self.mixer.bytes()
            + self.ple.as_ref().map_or(0, PleLayerDev::bytes)
            + self.ffn_gate_inp.bytes()
            + self.ffn_gate_inp_shexp.bytes()
            + self.ffn_gate_shexp.bytes()
            + self.ffn_up_shexp.bytes()
            + self.ffn_down_shexp.bytes()
    }
}

pub struct DoorbellDev {
    pub m_seq: CudaMappedPinnedBuffer,
    pub m_flag: CudaMappedPinnedBuffer,
    pub m_step: CudaMappedPinnedBuffer,
    pub seed_copy_slot: CopyEventSlot<CudaMappedPinnedBuffer>,
    pub m_batch_desc: CudaMappedPinnedBuffer,
    pub m_compact_logits: CudaMappedPinnedBuffer,
    pub m_commit_n_keep: CudaMappedPinnedBuffer,
    pub m_ids: CudaMappedPinnedBuffer,
    pub m_wts: CudaMappedPinnedBuffer,
    pub m_x: CudaMappedPinnedBuffer,
    pub m_out: CudaMappedPinnedBuffer,
    pub d_step: CudaBuffer,
    pub d_batch_desc: CudaBuffer,
}

impl DoorbellDev {
    pub fn alloc(ctx: &CudaContext, cfg: &Qwen4Config) -> Result<Self, String> {
        let d = cfg.n_embd;
        let k = cfg.n_expert_used.max(16);
        let desc_bytes = core::mem::size_of::<BatchStepDesc>();
        Ok(Self {
            m_seq: ctx.alloc_mapped_pinned_bytes(64)?,
            m_flag: ctx.alloc_mapped_pinned_bytes(64)?,
            m_step: ctx.alloc_mapped_pinned_bytes(256)?,
            seed_copy_slot: CopyEventSlot::new_mapped_pinned(ctx, 64)?,
            m_batch_desc: ctx.alloc_mapped_pinned_bytes(desc_bytes)?,
            m_compact_logits: ctx.alloc_mapped_pinned_bytes(
                DECODE_BATCH_MAX * core::mem::size_of::<CompactLogitsWire>(),
            )?,
            m_commit_n_keep: ctx.alloc_mapped_pinned_bytes(64)?,
            m_ids: ctx.alloc_mapped_pinned_bytes(DECODE_BATCH_MAX * k * 4)?,
            m_wts: ctx.alloc_mapped_pinned_bytes(DECODE_BATCH_MAX * k * 4)?,
            m_x: ctx.alloc_mapped_pinned_bytes(DECODE_BATCH_MAX * d * 4)?,
            m_out: ctx.alloc_mapped_pinned_bytes(DECODE_BATCH_MAX * d * 4)?,
            d_step: ctx.alloc_bytes(64)?,
            d_batch_desc: ctx.alloc_bytes(desc_bytes)?,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.d_step.bytes() + self.d_batch_desc.bytes()
    }
}

pub struct L2PrefetchTable {
    pub d_ptrs: Vec<CudaBuffer>,
    pub d_lens: Vec<CudaBuffer>,
    pub counts: Vec<usize>,
    pub stream_l2pf: CudaStream,
    pub ev_fork: CudaEvent,
    pub ev_join: CudaEvent,
}

impl L2PrefetchTable {
    pub fn build(
        ctx: &CudaContext,
        layers: &[Qwen4LayerDev],
        stream: &CudaStream,
    ) -> Result<Self, String> {
        const MAX_PREFETCH_BYTES: usize = 4 * 1024 * 1024;
        let n_layers = layers.len();
        let mut d_ptrs = Vec::with_capacity(n_layers);
        let mut d_lens = Vec::with_capacity(n_layers);
        let mut counts = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let next_il = il + 1;
            let mut ptrs: Vec<u64> = Vec::new();
            let mut lens: Vec<u64> = Vec::new();
            if next_il < n_layers {
                let l = &layers[next_il];
                let mut budget = MAX_PREFETCH_BYTES;
                let mut push_w = |w: &DevWeight| {
                    if budget == 0 || w.bytes() == 0 {
                        return;
                    }
                    let take = w.bytes().min(budget);
                    ptrs.push(w.dptr());
                    lens.push(take as u64);
                    budget -= take;
                };
                match &l.res {
                    LayerResDev::Hc {
                        hc_attn_di,
                        hc_attn_up,
                        ..
                    } => {
                        match hc_attn_di {
                            HcDownInjectDev::Fused { down_inject } => push_w(down_inject),
                            HcDownInjectDev::Split { down, inject } => {
                                push_w(down);
                                push_w(inject);
                            }
                        }
                        push_w(hc_attn_up);
                    }
                    LayerResDev::Standard { .. } => {}
                }
                match &l.mixer {
                    MixerLayerDev::Gdn(g) => {
                        match &g.qkv_gate {
                            GdnQkvGateDev::Fused { qkv_gate } => push_w(qkv_gate),
                            GdnQkvGateDev::Split { qkv, gate } => {
                                push_w(qkv);
                                push_w(gate);
                            }
                        }
                        push_w(&g.ssm_out);
                    }
                    MixerLayerDev::Qsa(q) => {
                        push_w(&q.attn_q);
                        push_w(&q.attn_k);
                        push_w(&q.attn_v);
                    }
                }
            }
            let cnt = ptrs.len();
            let p_buf = ctx.alloc_bytes((cnt.max(1)) * 8)?;
            let l_buf = ctx.alloc_bytes((cnt.max(1)) * 8)?;
            if cnt > 0 {
                p_buf.upload_async(&ptrs, stream)?;
                l_buf.upload_async(&lens, stream)?;
            }
            d_ptrs.push(p_buf);
            d_lens.push(l_buf);
            counts.push(cnt);
        }
        let stream_l2pf = ctx.new_stream_low_priority()?;
        let ev_fork = ctx.new_event()?;
        let ev_join = ctx.new_event()?;
        Ok(Self {
            d_ptrs,
            d_lens,
            counts,
            stream_l2pf,
            ev_fork,
            ev_join,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.d_ptrs.iter().map(CudaBuffer::bytes).sum::<usize>()
            + self.d_lens.iter().map(CudaBuffer::bytes).sum::<usize>()
    }
}

pub(crate) struct PrefillMacroVmm {
    pub range: CudaVmmRange,
    pub cap_tokens: usize,
    pub res_hc_off: usize,
    pub mixed_f32_off: usize,
    pub block_out_off: usize,
    pub borrowed_from_vcache: bool,
}

pub struct Qwen4Scratch {
    pub tok_ids: CudaBuffer,
    pub tok_emb: CudaBuffer,
    pub res_hc: CudaBuffer,
    pub xn_f32: CudaBuffer,
    pub xn_q8: CudaBuffer,
    pub x_f16: CudaBuffer,
    pub hc_lo_inj: CudaBuffer,
    pub hc_lo_f32: CudaBuffer,
    pub hc_lo_q8: CudaBuffer,
    pub hc_inj: CudaBuffer,
    pub hc_gate: CudaBuffer,
    pub mixed_f32: CudaBuffer,
    pub mixed_q8: CudaBuffer,
    pub block_out: CudaBuffer,
    pub qkv_buf: CudaBuffer,
    pub qkv_silu: CudaBuffer,
    pub z_buf: CudaBuffer,
    pub gdn_o: CudaBuffer,
    pub gdn_o_q8: CudaBuffer,
    pub beta_alpha_raw: CudaBuffer,
    pub beta_raw: CudaBuffer,
    pub alpha_raw: CudaBuffer,
    pub beta: CudaBuffer,
    pub g_decay: CudaBuffer,
    pub gdn_wy32_w: CudaBuffer,
    pub gdn_wy32_u: CudaBuffer,
    pub gdn_wy32_g_cs: CudaBuffer,
    pub gdn_wy32_qk: CudaBuffer,
    pub qsa_k: CudaBuffer,
    pub qsa_v: CudaBuffer,
    pub qsa_q_rot: CudaBuffer,
    pub qsa_gate: CudaBuffer,
    pub qsa_q_idx_raw: CudaBuffer,
    pub qsa_k_idx_raw: CudaBuffer,
    pub qsa_q_idx: CudaBuffer,
    pub qsa_idx_scores_a: CudaBuffer,
    pub qsa_group_blks: CudaBuffer,
    pub qsa_cell_ids: CudaBuffer,
    pub qsa_part_o: CudaBuffer,
    pub qsa_part_ml: CudaBuffer,
    pub ple_emb: CudaBuffer,
    pub ple_emb_q8: CudaBuffer,
    pub ple_val: CudaBuffer,
    pub router_logits: CudaBuffer,
    pub topk_ids: CudaBuffer,
    pub topk_wts: CudaBuffer,
    pub moe_desc: CudaBuffer,
    pub moe_groups: CudaBuffer,
    pub moe_mid_q8: CudaBuffer,
    pub moe_tmp_down: CudaBuffer,
    pub moe_tmp_g: CudaBuffer,
    pub moe_tmp_u: CudaBuffer,
    pub shexp_gate_sc: CudaBuffer,
    pub shexp_g: CudaBuffer,
    pub shexp_u: CudaBuffer,
    pub shexp_mid_q8: CudaBuffer,
    pub shexp_out: CudaBuffer,
    pub cpu_moe_out: CudaBuffer,
    pub fetch_moe_out: CudaBuffer,
    pub fetch_exp_dn: CudaBuffer,
    pub prefill_exp_x_f16: CudaBuffer,
    pub prefill_exp_g: CudaBuffer,
    pub prefill_exp_u: CudaBuffer,
    pub prefill_exp_mid_f16: CudaBuffer,
    pub prefill_exp_dn: CudaBuffer,
    pub prefill_tok_ids: CudaBuffer,
    pub prefill_tok_wts: CudaBuffer,
    pub w_f16: CudaBuffer,
    pub logits: CudaBuffer,
    pub argmax_part_max: CudaBuffer,
    pub argmax_part_sum: CudaBuffer,
    pub argmax_part_idx: CudaBuffer,
    pub compact_part_max: CudaBuffer,
    pub compact_part_sum: CudaBuffer,
    pub compact_part_ids: CudaBuffer,
    pub compact_part_vals: CudaBuffer,
    pub dflash2_taps: CudaBuffer,
    pub h_router_ids: CudaPinnedBuffer,
    pub h_router_wts: CudaPinnedBuffer,
    pub h_prefill_tok_ids: CudaPinnedBuffer,
    pub h_prefill_tok_wts: CudaPinnedBuffer,
    pub h_mixed_f32: CudaPinnedBuffer,
    pub h_cpu_moe_out: CudaMappedPinnedBuffer,
    pub h_moe_desc: CudaPinnedBuffer,
    pub h_moe_groups: CudaPinnedBuffer,
    pub h_ple_emb: CudaPinnedBuffer,
    pub h_logits: CudaPinnedBuffer,
    pub host_macro_cap: usize,
    pub(crate) held_macro_vmm: Option<PrefillMacroVmm>,
    pub(crate) prefill_hist_tokens: usize,
    pub(crate) pending_prefill_promote_tokens: usize,
}

impl Qwen4Scratch {
    pub fn alloc(ctx: &CudaContext, cfg: &Qwen4Config, max_ctx: usize) -> Result<Self, String> {
        let m_macro = PREFILL_GPU_STATIC_MAX;
        let m_sub = PREFILL_SUBCHUNK;
        let m_exp = PREFILL_EXP_MAX_M;
        let d = cfg.n_embd;
        let hc = cfg.hc_mult;
        let hc_dim = cfg.hc_dim();
        let hc_lr = cfg.hc_low_rank;
        let conv_ch = cfg.gdn_conv_ch();
        let val_dim = cfg.gdn_val_dim();
        let h_v = cfg.ssm_time_step_rank;
        let h_q = cfg.n_head;
        let h_kv = cfg.n_head_kv;
        let head_d = cfg.n_embd_head_k;
        let q_full_dim = h_q * 2 * head_d;
        let q_rot_dim = h_q * head_d;
        let max_o_dim = val_dim.max(q_rot_dim);
        let max_f16_k = hc_dim.max(conv_ch).max(max_o_dim);
        let ff = cfg.n_ff_exp;
        let ff_sh = cfg.n_ff_shexp;
        let max_blocks = ((max_ctx + 3) / 4).max(1024);
        let n_wy32_chunks = (m_sub + GDN_WY32_CHUNK_SIZE - 1) / GDN_WY32_CHUNK_SIZE;
        let has_hc = cfg.has_hc();
        let has_idx = cfg.has_indexer();
        let has_ple = !cfg.ple_layers.is_empty();
        let ple_host_bytes = if !has_ple {
            4096
        } else {
            m_macro * d * 4
        };

        Ok(Self {
            tok_ids: ctx.alloc_bytes(PREFILL_CHUNK_MAX * 4)?,
            tok_emb: ctx.alloc_bytes(m_sub * d * 4)?,
            res_hc: ctx.alloc_bytes(m_macro * hc_dim * 4)?,
            xn_f32: ctx.alloc_bytes(m_sub * hc_dim * 4)?,
            xn_q8: ctx.alloc_bytes(m_sub * (hc_dim / 32) * Q8_1_BLOCK_BYTES)?,
            x_f16: ctx.alloc_bytes(m_sub * max_f16_k * 2)?,
            hc_lo_inj: ctx.alloc_bytes(if has_hc { m_sub * (hc_lr + hc) * 4 } else { 256 })?,
            hc_lo_f32: ctx.alloc_bytes(if has_hc { m_sub * hc_lr * 4 } else { 256 })?,
            hc_lo_q8: ctx.alloc_bytes(if has_hc {
                m_sub * ((hc_lr + 31) / 32) * Q8_1_BLOCK_BYTES
            } else {
                256
            })?,
            hc_inj: ctx.alloc_bytes(if has_hc { PREFILL_CHUNK_MAX * hc * 4 } else { 256 })?,
            hc_gate: ctx.alloc_bytes(m_sub * hc_dim.max(conv_ch) * 4)?,
            mixed_f32: ctx.alloc_bytes(m_macro * d * 4)?,
            mixed_q8: ctx.alloc_bytes(m_sub * (d / 32) * Q8_1_BLOCK_BYTES)?,
            block_out: ctx.alloc_bytes(m_macro * d * 4)?,
            qkv_buf: ctx.alloc_bytes(m_sub * (conv_ch + val_dim).max(q_full_dim).max(hc_dim) * 4)?,
            qkv_silu: ctx.alloc_bytes(m_sub * conv_ch * 4)?,
            z_buf: ctx.alloc_bytes(m_sub * val_dim.max(q_rot_dim) * 4)?,
            gdn_o: ctx.alloc_bytes(m_sub * max_o_dim * 4)?,
            gdn_o_q8: ctx.alloc_bytes(m_sub * (max_o_dim / 32) * Q8_1_BLOCK_BYTES)?,
            beta_alpha_raw: ctx.alloc_bytes(m_sub * 2 * h_v * 4)?,
            beta_raw: ctx.alloc_bytes(m_sub * h_v * 4)?,
            alpha_raw: ctx.alloc_bytes(m_sub * h_v * 4)?,
            beta: ctx.alloc_bytes(m_sub * h_v * 4)?,
            g_decay: ctx.alloc_bytes(m_sub * h_v * 4)?,
            gdn_wy32_w: ctx.alloc_bytes(n_wy32_chunks * h_v * 32 * 128 * 4)?,
            gdn_wy32_u: ctx.alloc_bytes(n_wy32_chunks * h_v * 32 * 128 * 4)?,
            gdn_wy32_g_cs: ctx.alloc_bytes(n_wy32_chunks * h_v * 32 * 4)?,
            gdn_wy32_qk: ctx.alloc_bytes(n_wy32_chunks * h_v * 32 * 32 * 4)?,
            qsa_k: ctx.alloc_bytes(m_sub * h_kv * head_d * 4)?,
            qsa_v: ctx.alloc_bytes(m_sub * h_kv * head_d * 4)?,
            qsa_q_rot: ctx.alloc_bytes(m_sub * q_rot_dim * 4)?,
            qsa_gate: ctx.alloc_bytes(m_sub * q_rot_dim * 4)?,
            qsa_q_idx_raw: ctx.alloc_bytes(if has_idx {
                m_sub * cfg.indexer_head_count * cfg.indexer_key_length * 4
            } else {
                256
            })?,
            qsa_k_idx_raw: ctx.alloc_bytes(if has_idx {
                m_sub * cfg.indexer_key_length * 4
            } else {
                256
            })?,
            qsa_q_idx: ctx.alloc_bytes(if has_idx {
                m_sub * cfg.indexer_head_count * cfg.indexer_key_length * 4
            } else {
                256
            })?,
            qsa_idx_scores_a: ctx.alloc_bytes(if has_idx {
                (128usize.saturating_mul(max_blocks).saturating_mul(4))
                    .min(32 * 1024 * 1024)
                    .max(QSA_IDX_BATCH * max_blocks * 4)
            } else {
                256
            })?,
            qsa_group_blks: ctx.alloc_bytes(if has_idx { m_sub * 512 * 4 } else { 256 })?,
            qsa_cell_ids: ctx.alloc_bytes(if has_idx {
                DECODE_BATCH_MAX * QSA_TOPK_MAX_CELLS * 4
            } else {
                256
            })?,
            qsa_part_o: ctx.alloc_bytes(h_q * QSA_DECODE_MAX_SPLITS * head_d * 4)?,
            qsa_part_ml: ctx.alloc_bytes(h_q * QSA_DECODE_MAX_SPLITS * 2 * 4)?,
            ple_emb: ctx.alloc_bytes(if has_ple { m_sub * d * 4 } else { 256 })?,
            ple_emb_q8: ctx.alloc_bytes(if has_ple {
                m_sub * (d / 32) * Q8_1_BLOCK_BYTES
            } else {
                256
            })?,
            ple_val: ctx.alloc_bytes(if has_ple { m_sub * d * 4 } else { 256 })?,
            router_logits: ctx.alloc_bytes(m_sub * cfg.n_expert * 4)?,
            topk_ids: ctx.alloc_bytes(PREFILL_CHUNK_MAX * cfg.n_expert_used * 4)?,
            topk_wts: ctx.alloc_bytes(PREFILL_CHUNK_MAX * cfg.n_expert_used * 4)?,
            moe_desc: ctx.alloc_bytes(core::mem::size_of::<MoeTopKDesc>())?,
            moe_groups: ctx.alloc_bytes(MOE_GROUP_MAX * core::mem::size_of::<MoeGroupDesc>())?,
            moe_mid_q8: ctx.alloc_bytes(MOE_GROUP_MID_MAX * (ff / 32) * Q8_1_BLOCK_BYTES)?,
            moe_tmp_down: ctx.alloc_bytes(16 * d * 4)?,
            moe_tmp_g: ctx.alloc_bytes(DECODE_BATCH_MAX * ff * 4)?,
            moe_tmp_u: ctx.alloc_bytes(DECODE_BATCH_MAX * ff * 4)?,
            shexp_gate_sc: ctx.alloc_bytes(m_sub * 4)?,
            shexp_g: ctx.alloc_bytes(m_sub * ff_sh * 4)?,
            shexp_u: ctx.alloc_bytes(m_sub * ff_sh * 4)?,
            shexp_mid_q8: ctx.alloc_bytes(m_sub * (ff_sh / 32) * Q8_1_BLOCK_BYTES)?,
            shexp_out: ctx.alloc_bytes(m_sub * d * 4)?,
            cpu_moe_out: ctx.alloc_bytes(m_sub * d * 4)?,
            fetch_moe_out: ctx.alloc_bytes(DECODE_BATCH_MAX * d * 4)?,
            fetch_exp_dn: ctx.alloc_bytes(d * 4)?,
            prefill_exp_x_f16: ctx.alloc_bytes(m_exp * d * 2)?,
            prefill_exp_g: ctx.alloc_bytes(m_exp * ff * 4)?,
            prefill_exp_u: ctx.alloc_bytes(m_exp * ff * 4)?,
            prefill_exp_mid_f16: ctx.alloc_bytes(m_exp * ff * 2)?,
            prefill_exp_dn: ctx.alloc_bytes(m_exp * d * 4)?,
            prefill_tok_ids: ctx.alloc_bytes(PREFILL_CHUNK_MAX * cfg.n_expert_used * 4)?,
            prefill_tok_wts: ctx.alloc_bytes(PREFILL_CHUNK_MAX * cfg.n_expert_used * 4)?,
            w_f16: ctx.alloc_bytes(W_F16_SCRATCH_ELEMS * 2)?,
            logits: ctx.alloc_bytes(DECODE_BATCH_MAX * cfg.vocab_size * 4)?,
            argmax_part_max: ctx.alloc_bytes(ARGMAX_PARTS * 4)?,
            argmax_part_sum: ctx.alloc_bytes(ARGMAX_PARTS * 4)?,
            argmax_part_idx: ctx.alloc_bytes(ARGMAX_PARTS * 4)?,
            compact_part_max: ctx.alloc_bytes(DECODE_BATCH_MAX * COMPACT_LOGITS_PARTS * 4)?,
            compact_part_sum: ctx.alloc_bytes(DECODE_BATCH_MAX * COMPACT_LOGITS_PARTS * 4)?,
            compact_part_ids: ctx.alloc_bytes(
                DECODE_BATCH_MAX * COMPACT_LOGITS_PARTS * COMPACT_LOGITS_TOP_K * 4,
            )?,
            compact_part_vals: ctx.alloc_bytes(
                DECODE_BATCH_MAX * COMPACT_LOGITS_PARTS * COMPACT_LOGITS_TOP_K * 4,
            )?,
            dflash2_taps: ctx.alloc_bytes(DECODE_BATCH_MAX * DFLASH2_TAP_LAYERS.len() * d * 4)?,
            h_router_ids: ctx.alloc_pinned_bytes(m_macro * cfg.n_expert_used * 4)?,
            h_router_wts: ctx.alloc_pinned_bytes(m_macro * cfg.n_expert_used * 4)?,
            h_prefill_tok_ids: ctx.alloc_pinned_bytes(m_macro * cfg.n_expert_used * 4)?,
            h_prefill_tok_wts: ctx.alloc_pinned_bytes(m_macro * cfg.n_expert_used * 4)?,
            h_mixed_f32: ctx.alloc_pinned_bytes(m_macro * d * 4)?,
            h_cpu_moe_out: ctx.alloc_mapped_pinned_bytes(m_macro * d * 4)?,
            h_moe_desc: ctx.alloc_pinned_bytes(core::mem::size_of::<MoeTopKDesc>())?,
            h_moe_groups: ctx.alloc_pinned_bytes(MOE_GROUP_MAX * core::mem::size_of::<MoeGroupDesc>())?,
            h_ple_emb: ctx.alloc_pinned_bytes(ple_host_bytes)?,
            h_logits: ctx.alloc_pinned_bytes(DECODE_BATCH_MAX * cfg.vocab_size * 4)?,
            host_macro_cap: m_macro,
            held_macro_vmm: None,
            prefill_hist_tokens: 0,
            pending_prefill_promote_tokens: 0,
        })
    }

    pub fn ensure_host_macro_cap(
        &mut self,
        ctx: &CudaContext,
        cfg: &Qwen4Config,
        need: usize,
    ) -> Result<(), String> {
        let want = need.min(PREFILL_CHUNK_MAX);
        if want <= self.host_macro_cap {
            return Ok(());
        }
        let d = cfg.n_embd;
        let k_top = cfg.n_expert_used;
        self.h_router_ids = ctx.alloc_pinned_bytes(want * k_top * 4)?;
        self.h_router_wts = ctx.alloc_pinned_bytes(want * k_top * 4)?;
        self.h_prefill_tok_ids = ctx.alloc_pinned_bytes(want * k_top * 4)?;
        self.h_prefill_tok_wts = ctx.alloc_pinned_bytes(want * k_top * 4)?;
        self.h_mixed_f32 = ctx.alloc_pinned_bytes(want * d * 4)?;
        self.h_cpu_moe_out = ctx.alloc_mapped_pinned_bytes(want * d * 4)?;
        if !cfg.ple_layers.is_empty() {
            self.h_ple_emb = ctx.alloc_pinned_bytes(want * d * 4)?;
        }
        self.host_macro_cap = want;
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        self.tok_ids.bytes()
            + self.tok_emb.bytes()
            + self.res_hc.bytes()
            + self.xn_f32.bytes()
            + self.xn_q8.bytes()
            + self.x_f16.bytes()
            + self.hc_lo_inj.bytes()
            + self.hc_lo_f32.bytes()
            + self.hc_lo_q8.bytes()
            + self.hc_inj.bytes()
            + self.hc_gate.bytes()
            + self.mixed_f32.bytes()
            + self.mixed_q8.bytes()
            + self.block_out.bytes()
            + self.qkv_buf.bytes()
            + self.qkv_silu.bytes()
            + self.z_buf.bytes()
            + self.gdn_o.bytes()
            + self.gdn_o_q8.bytes()
            + self.beta_alpha_raw.bytes()
            + self.beta_raw.bytes()
            + self.alpha_raw.bytes()
            + self.beta.bytes()
            + self.g_decay.bytes()
            + self.gdn_wy32_w.bytes()
            + self.gdn_wy32_u.bytes()
            + self.gdn_wy32_g_cs.bytes()
            + self.gdn_wy32_qk.bytes()
            + self.qsa_k.bytes()
            + self.qsa_v.bytes()
            + self.qsa_q_rot.bytes()
            + self.qsa_gate.bytes()
            + self.qsa_q_idx_raw.bytes()
            + self.qsa_k_idx_raw.bytes()
            + self.qsa_q_idx.bytes()
            + self.qsa_idx_scores_a.bytes()
            + self.qsa_group_blks.bytes()
            + self.qsa_cell_ids.bytes()
            + self.qsa_part_o.bytes()
            + self.qsa_part_ml.bytes()
            + self.ple_emb.bytes()
            + self.ple_emb_q8.bytes()
            + self.ple_val.bytes()
            + self.router_logits.bytes()
            + self.topk_ids.bytes()
            + self.topk_wts.bytes()
            + self.moe_desc.bytes()
            + self.moe_groups.bytes()
            + self.moe_mid_q8.bytes()
            + self.moe_tmp_down.bytes()
            + self.moe_tmp_g.bytes()
            + self.moe_tmp_u.bytes()
            + self.shexp_gate_sc.bytes()
            + self.shexp_g.bytes()
            + self.shexp_u.bytes()
            + self.shexp_mid_q8.bytes()
            + self.shexp_out.bytes()
            + self.cpu_moe_out.bytes()
            + self.fetch_moe_out.bytes()
            + self.fetch_exp_dn.bytes()
            + self.prefill_exp_x_f16.bytes()
            + self.prefill_exp_g.bytes()
            + self.prefill_exp_u.bytes()
            + self.prefill_exp_mid_f16.bytes()
            + self.prefill_exp_dn.bytes()
            + self.prefill_tok_ids.bytes()
            + self.prefill_tok_wts.bytes()
            + self.w_f16.bytes()
            + self.logits.bytes()
            + self.argmax_part_max.bytes()
            + self.argmax_part_sum.bytes()
            + self.argmax_part_idx.bytes()
            + self.compact_part_max.bytes()
            + self.compact_part_sum.bytes()
            + self.compact_part_ids.bytes()
            + self.compact_part_vals.bytes()
            + self.dflash2_taps.bytes()
    }
}

pub struct GridTablesDev {
    pub iq3s_grid: CudaBuffer,
    pub iq3xxs_grid: CudaBuffer,
    pub iq2s_grid: CudaBuffer,
    pub iq2xs_grid: CudaBuffer,
    pub iq2xxs_grid: CudaBuffer,
    pub iq1s_grid: CudaBuffer,
}

impl GridTablesDev {
    pub fn bytes(&self) -> usize {
        self.iq3s_grid.bytes()
            + self.iq3xxs_grid.bytes()
            + self.iq2s_grid.bytes()
            + self.iq2xs_grid.bytes()
            + self.iq2xxs_grid.bytes()
            + self.iq1s_grid.bytes()
    }
}

pub(crate) struct Qwen4DecodeHostScratch {
    pub(crate) gpu_hit_entries: Vec<(usize, ExpertSlotPtrs, usize, f32)>,
    pub(crate) moe_groups: Vec<MoeGroupDesc>,
    pub(crate) miss_sorted: Vec<(usize, usize, f32)>,
    pub(crate) miss_spans: Vec<(usize, usize, usize)>,
    pub(crate) pcie_staged: Vec<(usize, ExpertSlotPtrs, usize, usize, usize)>,
    pub(crate) dma_batch_buf: Vec<(usize, ExpertSlotPtrs)>,
    pub(crate) missed_by_layer: Vec<(usize, usize)>,
}

impl Qwen4DecodeHostScratch {
    pub(crate) fn new(n_layers: usize, n_expert_used: usize) -> Self {
        let max_k = n_expert_used.saturating_mul(DECODE_BATCH_MAX).max(1);
        Self {
            gpu_hit_entries: Vec::with_capacity(max_k),
            moe_groups: Vec::with_capacity(max_k),
            miss_sorted: Vec::with_capacity(max_k),
            miss_spans: Vec::with_capacity(max_k),
            pcie_staged: Vec::with_capacity(max_k),
            dma_batch_buf: Vec::with_capacity(3),
            missed_by_layer: Vec::with_capacity(n_layers.saturating_mul(max_k)),
        }
    }
}

pub struct Qwen4Runtime {
    pub graphs: DecodeGraphs,
    pub vcache: Qwen4Vcache,
    pub dax_window: DaxDirectWindow,
    pub doorbell: DoorbellDev,
    pub l2pf: L2PrefetchTable,
    pub slot_ptrs: SlotPtrTablesDev,
    pub spec_shadow: Option<MtpSpecShadow>,
    pub spec_shadows_extra: Vec<Option<MtpSpecShadow>>,
    pub slots: Vec<Qwen4SlotState>,
    pub scratch: Qwen4Scratch,
    pub mtp_block: Option<Qwen4LayerDev>,
    pub mtp_head: Option<Qwen4MtpHeadDev>,
    pub dflash2: Option<Dflash2GpuState>,
    pub dflash2_tap_layers: Vec<usize>,
    pub layers: Vec<Qwen4LayerDev>,
    pub output_weight: DevWeight,
    pub draft_head_1bit: Option<DraftHead1BitDev>,
    pub output_norm: OutputNormDev,
    pub token_embd: DevWeight,
    pub grids: GridTablesDev,
    pub ev_compute_done: CudaEvent,
    pub ev_async_done: [CudaEvent; ASYNC_STEP_RING_SLOTS],
    pub ev_engram_done: CudaEvent,
    pub ev_dma_done: CudaEvent,
    pub ev_fetch_done: CudaEvent,
    pub ev_ids_done: CudaEvent,
    pub ev_x_done: CudaEvent,
    pub stream_engram: CudaStream,
    pub stream_dma: CudaStream,
    pub stream_fetch: CudaStream,
    pub stream_compute: CudaStream,
    pub cublas: CublasHandle,
    pub cublas_lt: Option<CublasLtHandle>,
    pub k: Kernels,
    pub _module: CudaModule,
    pub cpu_moe: CpuMoeDispatch,
    pub cpu_pool: &'static Qwen4CpuPool,
    pub ple_cfg: Option<PleHashConfig>,
    pub ple_table: Option<PleTable>,
    pub checkpoints: GdnCheckpointPool,
    pub _gguf: GgufModel,
    pub cfg: Qwen4Config,
    pub rt_cfg: Qwen4RuntimeConfig,
    pub variant: Qwen4Variant,
    pub vram_plan: Qwen4VramPlan,
    pub max_ctx: usize,
    pub vocab_size: usize,
    pub deterministic: bool,
    pub has_pending_promote: bool,
    pub capture_dflash2_taps: bool,
    pub last_logits_m: usize,
    pub expert_profile_path: Option<PathBuf>,
    pub expert_profile_ro: bool,
    pub(crate) dec_ids: Vec<i32>,
    pub(crate) dec_wts: Vec<f32>,
    pub(crate) dec_cpu_jobs: Vec<(usize, usize, f32)>,
    pub(crate) dec_gpu_hits_m1: Vec<(ExpertSlotPtrs, f32)>,
    pub(crate) dec_missed_eids: Vec<usize>,
    pub(crate) dec_host_scratch: Qwen4DecodeHostScratch,
    pub(crate) ple_window_buf: Vec<i32>,
    pub(crate) ple_row_ids_buf: Vec<u32>,
    pub stats: Qwen4Stats,
    pub async_step: PureVramAsyncPipeline,
    pub ctx: CudaContext,
}

impl Drop for Qwen4Runtime {
    fn drop(&mut self) {
        let _ = self.ctx.set_current();
        let _ = self.stream_compute.synchronize();
        let _ = self.stream_fetch.synchronize();
        let _ = self.stream_dma.synchronize();
        let _ = self.stream_engram.synchronize();
        let _ = self.graphs.clear_synced(&self.stream_compute);
        self.async_step.abort_to_idle();
    }
}

#[inline]
pub fn ty_to_embed_code(ty: GgmlType) -> Option<i32> {
    match ty {
        GgmlType::F32 => Some(0),
        GgmlType::F16 => Some(1),
        GgmlType::Q8_0 => Some(8),
        GgmlType::Q2_K => Some(10),
        GgmlType::Q3_K => Some(11),
        GgmlType::Q4_K => Some(12),
        GgmlType::Q5_K => Some(13),
        GgmlType::Q6_K => Some(14),
        GgmlType::IQ4_NL => Some(20),
        GgmlType::IQ4_XS => Some(23),
        GgmlType::BF16 => Some(30),
        GgmlType::MXFP4 => Some(39),
        GgmlType::Q2_0 => Some(42),
        _ => None,
    }
}

#[inline]
pub fn ty_uses_f32_act(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

#[inline]
pub(crate) fn hc_di_needs_q8(di: &HcDownInjectDev) -> bool {
    match di {
        HcDownInjectDev::Fused { down_inject } => !ty_uses_f32_act(down_inject.ty),
        HcDownInjectDev::Split { down, inject } => {
            !ty_uses_f32_act(down.ty) || !ty_uses_f32_act(inject.ty)
        }
    }
}

#[inline]
pub(crate) fn hc_di_exceeds_wf16(di: &HcDownInjectDev) -> bool {
    match di {
        HcDownInjectDev::Fused { down_inject } => {
            down_inject.n_rows * down_inject.n_cols > W_F16_SCRATCH_ELEMS
        }
        HcDownInjectDev::Split { down, inject } => {
            down.n_rows * down.n_cols > W_F16_SCRATCH_ELEMS
                || inject.n_rows * inject.n_cols > W_F16_SCRATCH_ELEMS
        }
    }
}

