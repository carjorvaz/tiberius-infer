mod cuda_graphs;
mod decode;
mod init;
mod prefill;
mod spec;
pub mod telemetry;

pub use decode::{allow_decode_mt_pcie_split, choose_prefill_pcie_take};
pub use telemetry::{
    Dsv41PhaseTelemetry, RuntimeStats, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS,
    OPTANE_DAX_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};

use std::path::PathBuf;

use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaEvent, CudaFunction, CudaModule, CudaPinnedBuffer,
    CudaStream,
};
use ti_format::gguf::{GgmlType, GgufModel};
use ti_moe::isa::align256;

use crate::config::{Dsv41Config, Dsv41RuntimeConfig};
use crate::cpu_iq::Dsv41CpuPool;
use crate::kv::Dsv41KvCache;
use crate::moe::CpuMoeExperts;
use crate::vcache::{Dsv41Vcache, VramExpertLoc};

use cuda_graphs::DecodeGraphs;
use telemetry::GpuBreakdown;

const FP16_STAGE_BYTES: usize = 80 * 1024 * 1024;
const DEFAULT_MAX_CHUNK: usize = 4096;
const ATTN_SUBCHUNK: usize = 256;
const GPU_MOE_MAX_M: usize = 512;
pub const BLOCK_Q8_1_BYTES: usize = 40;
const MAX_GROUPED_MOE_DESCS: usize = 64;
const MAX_GROUPED_MOE_SLOTS: usize = 48;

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

    decode_graphs: [Option<DecodeGraphs>; 9],
    gpu_breakdown: Option<GpuBreakdown>,
    dspark_main_hidden: Option<CudaBuffer>,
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
    _module: CudaModule,
    pub weight_bufs: Vec<CudaBuffer>,
    pub kv: Dsv41KvCache,
    pub extra_kv: Vec<Dsv41KvCache>,

    d_iq1s_grid: CudaBuffer,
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
    pub dev_pos: CudaBuffer,
    dev_comp_pos: CudaBuffer,
    dev_n_vis_r2: CudaBuffer,
    dev_n_vis_r1: CudaBuffer,
    engram_rows_dev: Vec<CudaBuffer>,
    engram_kv_proj: CudaBuffer,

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
    pin_cur: CudaPinnedBuffer,
    pin_moe_out: CudaPinnedBuffer,
    pin_logits: CudaPinnedBuffer,
    h_pcie_stage: [CudaPinnedBuffer; 4],

    exp_pairs: Vec<Vec<(usize, f32)>>,
    gpu_hits: Vec<(VramExpertLoc, usize)>,
    pcie_misses: Vec<usize>,
    cpu_misses: Vec<(usize, Vec<(usize, f32)>)>,
    access_eids: Vec<usize>,
    prefill_prompt_counts: Vec<u64>,
    host_engram_ids: Vec<u32>,
    decode_scratch: Dsv41DecodeHostScratch,
    pub vcache_soa_repacks: u64,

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
        }
    }
}

impl Dsv41Runtime {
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
