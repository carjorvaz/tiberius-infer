use std::ffi::c_void;
use std::path::Path;

use ti_cuda::ffi::CUdeviceptr;
pub use ti_cuda::ptx::audit_ptx_sm75;
use ti_cuda::{
    CublasHandle, CudaContext, CudaFunction, CudaModule, CudaStream, CUBLAS_OP_N, CUBLAS_OP_T,
    CUDA_R_32F, MAX_CTA_SMEM_BYTES,
};

use crate::config::RouterBiasSpace;

pub const NEMOCHONK_CUDA_SRC: &str = concat!(
    include_str!("../kernels/nemochonk_sm75/common.cuh"),
    "\n",
    include_str!("../kernels/nemochonk_sm75/norms_hc.cuh"),
    "\n",
    include_str!("../kernels/nemochonk_sm75/dense_gemv.cuh"),
    "\n",
    include_str!("../kernels/nemochonk_sm75/gdp_sm75.cuh"),
    "\n",
    include_str!("../kernels/nemochonk_sm75/mqa_dsa_sm75.cuh"),
    "\n",
    include_str!("../kernels/nemochonk_sm75/moe_mxfp4_sm75.cuh"),
    "\n",
    include_str!("../kernels/nemochonk_sm75/mtp_sample.cuh"),
);

pub const NEMOCHONK_MAX_CTA_SMEM_BYTES: u32 = 16_928;
pub const NEMOCHONK_SM75_SMEM_CAP_BYTES: u32 = MAX_CTA_SMEM_BYTES;
pub const NEMOCHONK_L2_W_TILE_MAX_ELEMS: usize = 2_400_000;

pub const NC_BLOCK_Q8_1_BYTES: usize = 40;
pub const NC_Q8_0_BLOCK_BYTES: usize = 34;
pub const NC_Q4_K_BLOCK_BYTES: usize = 144;
pub const NC_MXFP4_BLOCK_BYTES: usize = 17;
pub const NC_MXFP4_SOA16_SUPERBLOCK_BYTES: usize = 2_176;
pub const NC_MOE_TOPK_MAX: usize = 16;
pub const NC_MOE_GROUP4_MAX: usize = 4;
pub const NC_MOE_GROUP8_MAX: usize = 8;
pub const NC_LOGITS_TOPK_MAX: usize = 64;
pub const NC_COMPACT_LOGITS_PARTS: usize = 64;
pub const NC_HIST1024_BINS: usize = 1024;
pub const NC_HIST1024_PARTS: usize = 64;
pub const NC_HIST1024_MAX_CANDS: usize = 2048;
pub const NC_HIST1024_RANGE_LOGITS: f32 = 16.0;
pub const NC_LORA_MAX_RANK: usize = 8;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct NcCompactLogitsWire {
    pub max_logit: f32,
    pub count: i32,
    pub sum_exp_all: f64,
    pub ids: [i32; 64],
    pub vals: [f32; 64],
}

const _: () = assert!(core::mem::size_of::<NcCompactLogitsWire>() == 528);
const _: () = assert!(core::mem::align_of::<NcCompactLogitsWire>() == 16);

impl Default for NcCompactLogitsWire {
    fn default() -> Self {
        Self {
            max_logit: f32::NEG_INFINITY,
            count: 0,
            sum_exp_all: 0.0,
            ids: [i32::MAX; 64],
            vals: [f32::NEG_INFINITY; 64],
        }
    }
}

impl NcCompactLogitsWire {
    pub fn to_pairs_and_z(&self, vocab_size: usize) -> (Vec<(usize, f32)>, f64) {
        let n = (self.count.max(0) as usize).min(NC_LOGITS_TOPK_MAX);
        let mut pairs = Vec::with_capacity(n);
        for i in 0..n {
            let id = self.ids[i];
            let v = self.vals[i];
            if id >= 0 && (id as usize) < vocab_size && v.is_finite() {
                pairs.push((id as usize, v));
            }
        }
        let z = if self.sum_exp_all.is_finite() && self.sum_exp_all > 0.0 {
            self.sum_exp_all
        } else {
            0.0
        };
        (pairs, z)
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct NcHist1024Wire {
    pub sum_exp_all: f64,
    pub global_max: f32,
    pub cutoff_bin: i32,
    pub count: u32,
    pub overflow: u32,
    pub log_z: f64,
    pub ids: [i32; NC_HIST1024_MAX_CANDS],
    pub vals: [f32; NC_HIST1024_MAX_CANDS],
}

const _: () = assert!(core::mem::size_of::<NcHist1024Wire>() == 16416);
const _: () = assert!(core::mem::align_of::<NcHist1024Wire>() == 16);

impl Default for NcHist1024Wire {
    fn default() -> Self {
        Self {
            sum_exp_all: 0.0,
            global_max: f32::NEG_INFINITY,
            cutoff_bin: 0,
            count: 0,
            overflow: 1,
            log_z: 0.0,
            ids: [-1; NC_HIST1024_MAX_CANDS],
            vals: [f32::NEG_INFINITY; NC_HIST1024_MAX_CANDS],
        }
    }
}

impl NcHist1024Wire {
    #[inline]
    pub const fn is_overflow(&self) -> bool {
        self.overflow != 0 || (self.count as usize) > NC_HIST1024_MAX_CANDS
    }

    pub fn to_pairs_and_z(&self, vocab_size: usize) -> Option<(Vec<(usize, f32)>, f64)> {
        if self.is_overflow() || !self.sum_exp_all.is_finite() || self.sum_exp_all <= 0.0 {
            return None;
        }
        let n = (self.count as usize).min(NC_HIST1024_MAX_CANDS);
        if n == 0 {
            return None;
        }
        let mut pairs = Vec::with_capacity(n);
        for i in 0..n {
            let id = self.ids[i];
            let v = self.vals[i];
            if id >= 0 && (id as usize) < vocab_size && v.is_finite() {
                pairs.push((id as usize, v));
            }
        }
        if pairs.is_empty() {
            return None;
        }
        Some((pairs, self.sum_exp_all))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NcMoeTopKDesc {
    pub up_ptrs: [u64; 16],
    pub down_ptrs: [u64; 16],
    pub weights: [f32; 16],
    pub n_hits: i32,
    pub pad0: i32,
}

impl Default for NcMoeTopKDesc {
    fn default() -> Self {
        Self {
            up_ptrs: [0; 16],
            down_ptrs: [0; 16],
            weights: [0.0; 16],
            n_hits: 0,
            pad0: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NcMoeGroupDesc {
    pub up_ptr: u64,
    pub down_ptr: u64,
    pub m_cnt: i32,
    pub mid_base: i32,
    pub tok_ids: [i32; 4],
    pub weights: [f32; 4],
}

impl Default for NcMoeGroupDesc {
    fn default() -> Self {
        Self {
            up_ptr: 0,
            down_ptr: 0,
            m_cnt: 0,
            mid_base: 0,
            tok_ids: [0; 4],
            weights: [0.0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NcMoeGroup8Desc {
    pub up_ptr: u64,
    pub down_ptr: u64,
    pub m_cnt: i32,
    pub mid_base: i32,
    pub tok_ids: [i32; 8],
    pub slot_ids: [i32; 8],
    pub weights: [f32; 8],
}

impl Default for NcMoeGroup8Desc {
    fn default() -> Self {
        Self {
            up_ptr: 0,
            down_ptr: 0,
            m_cnt: 0,
            mid_base: 0,
            tok_ids: [0; 8],
            slot_ids: [0; 8],
            weights: [0.0; 8],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NcMoeGroup4Desc {
    pub up_ptr: u64,
    pub down_ptr: u64,
    pub m_cnt: i32,
    pub mid_base: i32,
    pub tok_ids: [i32; 4],
    pub slot_ids: [i32; 4],
    pub weights: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<NcMoeGroup4Desc>() == 72);
const _: () = assert!(std::mem::align_of::<NcMoeGroup4Desc>() == 8);

impl Default for NcMoeGroup4Desc {
    fn default() -> Self {
        Self {
            up_ptr: 0,
            down_ptr: 0,
            m_cnt: 0,
            mid_base: 0,
            tok_ids: [0; 4],
            slot_ids: [0; 4],
            weights: [0.0; 4],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelSmemSpec {
    pub name: &'static str,
    pub static_smem_bytes: u32,
    pub dynamic_smem_bytes: u32,
}

impl KernelSmemSpec {
    #[inline]
    pub const fn total_smem_bytes(self) -> u32 {
        self.static_smem_bytes.saturating_add(self.dynamic_smem_bytes)
    }
}

pub const NEMOCHONK_K_RMSNORM_F32: &str = "k_nc_rmsnorm_f32";
pub const NEMOCHONK_K_RMSNORM_Q8_1: &str = "k_nc_rmsnorm_q8_1";
pub const NEMOCHONK_K_LAYERNORM_F32: &str = "k_nc_layernorm_f32";
pub const NEMOCHONK_K_EMBED_BROADCAST_STREAMS: &str = "k_nc_embed_broadcast_streams";
pub const NEMOCHONK_K_HC_READ_RMSNORM: &str = "k_nc_hc_read_rmsnorm";
pub const NEMOCHONK_K_HC_WRITE_MIX: &str = "k_nc_hc_write_mix";
pub const NEMOCHONK_K_ADD_INPLACE_F32: &str = "k_nc_add_inplace_f32";
pub const NEMOCHONK_K_ADD2_F32: &str = "k_nc_add2_f32";
pub const NEMOCHONK_K_RELU2_TANH16_F32: &str = "k_nc_relu2_tanh16_f32";
pub const NEMOCHONK_K_RELU2_TANH16_TO_F16: &str = "k_nc_relu2_tanh16_to_f16";
pub const NEMOCHONK_K_RELU2_TANH16_TO_Q8_1: &str = "k_nc_relu2_tanh16_to_q8_1";
pub const NEMOCHONK_K_QUANTIZE_Q8_1: &str = "k_nc_quantize_q8_1";
pub const NEMOCHONK_K_F32_TO_F16: &str = "k_nc_f32_to_f16";
pub const NEMOCHONK_K_F32_TO_F16_SPLIT2: &str = "k_nc_f32_to_f16_split2";
pub const NEMOCHONK_K_GATHER_ROWS_F32: &str = "k_nc_gather_rows_f32";
pub const NEMOCHONK_K_GATHER_ROWS_F32_TO_F16: &str = "k_nc_gather_rows_f32_to_f16";
pub const NEMOCHONK_K_GATHER_ROWS_F16: &str = "k_nc_gather_rows_f16";
pub const NEMOCHONK_K_SCATTER_ADD_WEIGHTED_F32: &str = "k_nc_scatter_add_weighted_f32";
pub const NEMOCHONK_K_ENGRAM_GATE_INJECT_F32: &str = "k_nc_engram_gate_inject_f32";
pub const NEMOCHONK_K_GEMV_BF16_F32: &str = "k_nc_gemv_bf16_f32";
pub const NEMOCHONK_K_GEMV_BF16_RELU2_F32: &str = "k_nc_gemv_bf16_relu2_f32";
pub const NEMOCHONK_K_GEMV_BF16_SMALL_N_F32: &str = "k_nc_gemv_bf16_small_n_f32";
pub const NEMOCHONK_K_GEMV_BF16_SMALL_N_BATCHED_F32: &str = "k_nc_gemv_bf16_small_n_batched_f32";
pub const NEMOCHONK_K_GEMV_Q8_0_Q8_1: &str = "k_nc_gemv_q8_0_q8_1";
pub const NEMOCHONK_K_GEMV_Q8_0_RELU2_Q8_1: &str = "k_nc_gemv_q8_0_relu2_q8_1";
pub const NEMOCHONK_K_GEMV_Q8_0_SMALL_N_Q8_1: &str = "k_nc_gemv_q8_0_small_n_q8_1";
pub const NEMOCHONK_K_GEMV_Q4_K_Q8_1: &str = "k_nc_gemv_q4_k_q8_1";
pub const NEMOCHONK_K_GEMV_Q4_K_RELU2_Q8_1: &str = "k_nc_gemv_q4_k_relu2_q8_1";
pub const NEMOCHONK_K_GEMV_Q4_K_SMALL_N_Q8_1: &str = "k_nc_gemv_q4_k_small_n_q8_1";
pub const NEMOCHONK_K_GEMV_F32_F32: &str = "k_nc_gemv_f32_f32";
pub const NEMOCHONK_K_GEMV_F32_SMALL_N_F32: &str = "k_nc_gemv_f32_small_n_f32";
pub const NEMOCHONK_K_GEMV_F32_SMALL_N_BATCHED_F32: &str = "k_nc_gemv_f32_small_n_batched_f32";
pub const NEMOCHONK_K_BF16_TO_F16: &str = "k_nc_bf16_to_f16";
pub const NEMOCHONK_K_Q8_0_TO_F16: &str = "k_nc_q8_0_to_f16";
pub const NEMOCHONK_K_DEQUANT_Q4_K_F16: &str = "k_nc_dequant_q4_k_f16";
pub const NEMOCHONK_K_RELU2_BUILD_MASK_F32: &str = "k_nc_relu2_build_mask_f32";
pub const NEMOCHONK_K_GEMV_COL_Q8_0_SPARSE_F32: &str = "k_nc_gemv_col_q8_0_sparse_f32";
pub const NEMOCHONK_K_GEMV_COL_Q8_0_SPARSE_M8_F32: &str = "k_nc_gemv_col_q8_0_sparse_m8_f32";
pub const NEMOCHONK_K_GEMV_COL_Q4_K_SPARSE_F32: &str = "k_nc_gemv_col_q4_k_sparse_f32";
pub const NEMOCHONK_K_GEMV_COL_Q4_K_SPARSE_M8_F32: &str = "k_nc_gemv_col_q4_k_sparse_m8_f32";
pub const NEMOCHONK_K_GEMV_COL_BF16_SPARSE_F32: &str = "k_nc_gemv_col_bf16_sparse_f32";
pub const NEMOCHONK_K_GEMV_COL_BF16_SPARSE_M8_F32: &str = "k_nc_gemv_col_bf16_sparse_m8_f32";
pub const NEMOCHONK_K_DEQUANT_Q8_0_COL_F16: &str = "k_nc_dequant_q8_0_col_f16";
pub const NEMOCHONK_K_DEQUANT_Q4_K_COL_F16: &str = "k_nc_dequant_q4_k_col_f16";
pub const NEMOCHONK_K_DEQUANT_BF16_COL_F16: &str = "k_nc_dequant_bf16_col_f16";
pub const NEMOCHONK_K_LM_HEAD_SHORTLIST_Q8_0: &str = "k_nc_lm_head_shortlist_q8_0";
pub const NEMOCHONK_K_LM_HEAD_SHORTLIST_Q4_K: &str = "k_nc_lm_head_shortlist_q4_k";
pub const NEMOCHONK_K_LM_HEAD_SHORTLIST_BF16: &str = "k_nc_lm_head_shortlist_bf16";
pub const NEMOCHONK_K_LM_HEAD_SHORTLIST_F32: &str = "k_nc_lm_head_shortlist_f32";
pub const NEMOCHONK_K_GDP_CONV1D_SILU: &str = "k_nc_gdp_conv1d_silu";
pub const NEMOCHONK_K_GDP_STEP_FUSED: &str = "k_nc_gdp_step_fused";
pub const NEMOCHONK_K_GDP_STEP_GENERIC: &str = "k_nc_gdp_step_generic";
pub const NEMOCHONK_K_COPY_F32_BULK: &str = "k_nc_copy_f32_bulk";
pub const NEMOCHONK_K_GDP_CHECKPOINT_LAYERS: &str = "k_nc_gdp_checkpoint_layers";
pub const NEMOCHONK_K_GDP_CONV1D_SILU_RAGGED: &str = "k_nc_gdp_conv1d_silu_ragged";
pub const NEMOCHONK_K_GDP_STEP_FUSED_RAGGED: &str = "k_nc_gdp_step_fused_ragged";
pub const NEMOCHONK_K_GDP_STEP_GENERIC_RAGGED: &str = "k_nc_gdp_step_generic_ragged";
pub const NEMOCHONK_K_GDP_CONV_STEP_FUSED_RAGGED: &str = "k_nc_gdp_conv_step_fused_ragged";
pub const NEMOCHONK_K_GDP_CONV_STEP_FUSED_SPLIT2_RAGGED: &str =
    "k_nc_gdp_conv_step_fused_split2_ragged";
pub const NEMOCHONK_K_GDP_RMSNORM_HEADS_F32: &str = "k_nc_gdp_rmsnorm_heads_f32";
pub const NEMOCHONK_K_KV_APPEND_F16: &str = "k_nc_kv_append_f16";
pub const NEMOCHONK_K_KV_APPEND_Q8_0: &str = "k_nc_kv_append_q8_0";
pub const NEMOCHONK_K_KV_APPEND_F16_BATCHED: &str = "k_nc_kv_append_f16_batched";
pub const NEMOCHONK_K_KV_APPEND_Q8_0_BATCHED: &str = "k_nc_kv_append_q8_0_batched";
pub const NEMOCHONK_K_DSA_INDEXER_SCORE_F16: &str = "k_nc_dsa_indexer_score_f16";
pub const NEMOCHONK_K_DSA_INDEXER_SCORE_Q8_0: &str = "k_nc_dsa_indexer_score_q8_0";
pub const NEMOCHONK_K_DSA_INDEXER_SCORE_F16_TILED: &str = "k_nc_dsa_indexer_score_f16_tiled";
pub const NEMOCHONK_K_DSA_INDEXER_SCORE_Q8_0_TILED: &str = "k_nc_dsa_indexer_score_q8_0_tiled";
pub const NEMOCHONK_K_DSA_INDEXER_SCORE_F16_BATCHED: &str = "k_nc_dsa_indexer_score_f16_batched";
pub const NEMOCHONK_K_DSA_INDEXER_SCORE_Q8_0_BATCHED: &str = "k_nc_dsa_indexer_score_q8_0_batched";
pub const NEMOCHONK_K_DSA_TOPK_SELECT: &str = "k_nc_dsa_topk_select";
pub const NEMOCHONK_K_MQA_ATTN_F16: &str = "k_nc_mqa_attn_f16";
pub const NEMOCHONK_K_MQA_ATTN_Q8_0: &str = "k_nc_mqa_attn_q8_0";
pub const NEMOCHONK_K_MQA_ATTN_F16_MH8: &str = "k_nc_mqa_attn_f16_mh8";
pub const NEMOCHONK_K_MQA_ATTN_Q8_0_MH8: &str = "k_nc_mqa_attn_q8_0_mh8";
pub const NEMOCHONK_K_MQA_SPLITK_COMBINE: &str = "k_nc_mqa_splitk_combine";
pub const NEMOCHONK_K_CAUSAL_SOFTMAX_F32_TO_F16: &str = "k_nc_causal_softmax_f32_to_f16";
pub const NEMOCHONK_K_MOE_ROUTER_TOPK: &str = "k_nc_moe_router_topk";
pub const NEMOCHONK_K_MOE_ROUTER_GEMV_TOPK: &str = "k_nc_moe_router_gemv_topk";
pub const NEMOCHONK_K_MOE_ROUTER_TOPK_CACHE_PRIOR: &str = "k_nc_moe_router_topk_cache_prior";
pub const NEMOCHONK_K_MOE_ROUTER_GEMV_TOPK_CACHE_PRIOR: &str =
    "k_nc_moe_router_gemv_topk_cache_prior";
pub const NEMOCHONK_K_GEMV_MXFP4_Q8_1: &str = "k_nc_gemv_mxfp4_q8_1";
pub const NEMOCHONK_K_DEQUANT_MXFP4_F16: &str = "k_nc_dequant_mxfp4_f16";
pub const NEMOCHONK_K_DEQUANT_MXFP4_R4_F16: &str = "k_nc_dequant_mxfp4_r4_f16";
pub const NEMOCHONK_K_DEQUANT_MXFP4_COL_F16: &str = "k_nc_dequant_mxfp4_col_f16";
pub const NEMOCHONK_K_REPACK_MXFP4_SOA16: &str = "k_nc_repack_mxfp4_soa16";
pub const NEMOCHONK_K_DEQUANT_MXFP4_SOA16_F16: &str = "k_nc_dequant_mxfp4_soa16_f16";
pub const NEMOCHONK_K_MOE_TOPK_MXFP4_UP_RELU2_Q8: &str = "k_nc_moe_topk_mxfp4_up_relu2_q8";
pub const NEMOCHONK_K_MOE_TOPK_MXFP4_DOWN_P4: &str = "k_nc_moe_topk_mxfp4_down_p4";
pub const NEMOCHONK_K_MOE_GROUPED_MXFP4_UP_RELU2_Q8: &str = "k_nc_moe_grouped_mxfp4_up_relu2_q8";
pub const NEMOCHONK_K_MOE_GROUPED_MXFP4_DOWN_SCATTER_ADD: &str =
    "k_nc_moe_grouped_mxfp4_down_scatter_add";
pub const NEMOCHONK_K_MOE_TOPK_MXFP4_SOA16_UP_RELU2_Q8: &str =
    "k_nc_moe_topk_mxfp4_soa16_up_relu2_q8";
pub const NEMOCHONK_K_MOE_TOPK_MXFP4_SOA16_DOWN_P4: &str = "k_nc_moe_topk_mxfp4_soa16_down_p4";
pub const NEMOCHONK_K_MOE_GROUPED_MXFP4_SOA16_UP_RELU2_Q8: &str =
    "k_nc_moe_grouped_mxfp4_soa16_up_relu2_q8";
pub const NEMOCHONK_K_MOE_GROUPED_MXFP4_SOA16_DOWN_SCATTER_ADD: &str =
    "k_nc_moe_grouped_mxfp4_soa16_down_scatter_add";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_Q8: &str =
    "k_nc_moe_grouped8_mxfp4_up_relu2_q8";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_Q8_DEVCOUNT: &str =
    "k_nc_moe_grouped8_mxfp4_up_relu2_q8_devcount";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_DOWN_DET: &str = "k_nc_moe_grouped8_mxfp4_down_det";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_DOWN_DET_DEVCOUNT: &str =
    "k_nc_moe_grouped8_mxfp4_down_det_devcount";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_Q8: &str =
    "k_nc_moe_grouped8_mxfp4_soa16_up_relu2_q8";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_Q8_DEVCOUNT: &str =
    "k_nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_devcount";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_DOWN_DET: &str =
    "k_nc_moe_grouped8_mxfp4_soa16_down_det";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_DOWN_DET_DEVCOUNT: &str =
    "k_nc_moe_grouped8_mxfp4_soa16_down_det_devcount";
pub const NEMOCHONK_K_MOE_PLAN_AND_PUBLISH: &str = "k_nc_moe_plan_and_publish";
pub const NEMOCHONK_K_MOE_PLAN_AND_PUBLISH_GROUPED4: &str = "k_nc_moe_plan_and_publish_grouped4";
pub const NEMOCHONK_K_MOE_PLAN_AND_PUBLISH_GROUPED8: &str = "k_nc_moe_plan_and_publish_grouped8";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_Q8: &str =
    "k_nc_moe_grouped4_mxfp4_up_relu2_q8";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_Q8_DEVCOUNT: &str =
    "k_nc_moe_grouped4_mxfp4_up_relu2_q8_devcount";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_DOWN_DET: &str = "k_nc_moe_grouped4_mxfp4_down_det";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_DOWN_DET_DEVCOUNT: &str =
    "k_nc_moe_grouped4_mxfp4_down_det_devcount";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_Q8: &str =
    "k_nc_moe_grouped4_mxfp4_soa16_up_relu2_q8";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_Q8_DEVCOUNT: &str =
    "k_nc_moe_grouped4_mxfp4_soa16_up_relu2_q8_devcount";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_DOWN_DET: &str =
    "k_nc_moe_grouped4_mxfp4_soa16_down_det";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_DOWN_DET_DEVCOUNT: &str =
    "k_nc_moe_grouped4_mxfp4_soa16_down_det_devcount";
pub const NEMOCHONK_K_MOE_COEXEC_R4_UP_RELU2_Q8: &str = "k_nc_moe_coexec_r4_up_relu2_q8";
pub const NEMOCHONK_K_MOE_COEXEC_COL_DOWN_DET: &str = "k_nc_moe_coexec_col_down_det";
pub const NEMOCHONK_K_REPACK_MXFP4_COL_MAJOR: &str = "k_nc_repack_mxfp4_col_major";
pub const NEMOCHONK_K_MOE_TOPK_MXFP4_UP_RELU2_SPARSE: &str =
    "k_nc_moe_topk_mxfp4_up_relu2_sparse";
pub const NEMOCHONK_K_MOE_TOPK_MXFP4_SOA16_UP_RELU2_SPARSE: &str =
    "k_nc_moe_topk_mxfp4_soa16_up_relu2_sparse";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_SPARSE: &str =
    "k_nc_moe_grouped4_mxfp4_up_relu2_sparse";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_SPARSE_DEVCOUNT: &str =
    "k_nc_moe_grouped4_mxfp4_up_relu2_sparse_devcount";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_SPARSE: &str =
    "k_nc_moe_grouped4_mxfp4_soa16_up_relu2_sparse";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_SPARSE_DEVCOUNT: &str =
    "k_nc_moe_grouped4_mxfp4_soa16_up_relu2_sparse_devcount";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_SPARSE: &str =
    "k_nc_moe_grouped8_mxfp4_up_relu2_sparse";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_SPARSE_DEVCOUNT: &str =
    "k_nc_moe_grouped8_mxfp4_up_relu2_sparse_devcount";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_SPARSE: &str =
    "k_nc_moe_grouped8_mxfp4_soa16_up_relu2_sparse";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_SPARSE_DEVCOUNT: &str =
    "k_nc_moe_grouped8_mxfp4_soa16_up_relu2_sparse_devcount";
pub const NEMOCHONK_K_MOE_COEXEC_R4_UP_RELU2_SPARSE: &str = "k_nc_moe_coexec_r4_up_relu2_sparse";
pub const NEMOCHONK_K_MOE_TOPK_MXFP4_COL_SPARSE_DOWN: &str = "k_nc_moe_topk_mxfp4_col_sparse_down";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_COL_SPARSE_DOWN: &str =
    "k_nc_moe_grouped4_mxfp4_col_sparse_down";
pub const NEMOCHONK_K_MOE_GROUPED4_MXFP4_COL_SPARSE_DOWN_DEVCOUNT: &str =
    "k_nc_moe_grouped4_mxfp4_col_sparse_down_devcount";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_COL_SPARSE_DOWN: &str =
    "k_nc_moe_grouped8_mxfp4_col_sparse_down";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_COL_SPARSE_DOWN_DEVCOUNT: &str =
    "k_nc_moe_grouped8_mxfp4_col_sparse_down_devcount";
pub const NEMOCHONK_K_MOE_GROUPED8_MXFP4_COL_DOWN_Q8_DET: &str =
    "k_nc_moe_grouped8_mxfp4_col_down_q8_det";
pub const NEMOCHONK_K_MOE_COEXEC_COL_SPARSE_DOWN_DET: &str =
    "k_nc_moe_coexec_col_sparse_down_det";
pub const NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_F32: &str = "k_nc_moe_reduce_routed_norm_f32";
pub const NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_DESC_F32: &str =
    "k_nc_moe_reduce_routed_norm_from_desc_f32";
pub const NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_BATCHED_F32: &str =
    "k_nc_moe_reduce_routed_norm_batched_f32";
pub const NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_MAPPED_F32: &str =
    "k_nc_moe_reduce_routed_norm_from_mapped_f32";
pub const NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_MAPPED_DESC_GUARDED_F32: &str =
    "k_nc_moe_reduce_routed_norm_from_mapped_desc_guarded_f32";
pub const NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_MAPPED_GUARDED_F32: &str =
    "k_nc_moe_reduce_routed_norm_from_mapped_guarded_f32";
pub const NEMOCHONK_K_ADD_FROM_MAPPED_F32: &str = "k_nc_add_from_mapped_f32";
pub const NEMOCHONK_K_MTP_CONCAT_RMSNORM_EH: &str = "k_nc_mtp_concat_rmsnorm_eh";
pub const NEMOCHONK_K_ARGMAX_S1: &str = "k_nc_argmax_s1";
pub const NEMOCHONK_K_ARGMAX_S2: &str = "k_nc_argmax_s2";
pub const NEMOCHONK_K_LOGITS_TOPK_S1: &str = "k_nc_logits_topk_s1";
pub const NEMOCHONK_K_LOGITS_TOPK_S2: &str = "k_nc_logits_topk_s2";
pub const NEMOCHONK_K_LOGITS_TOPK64_Z_S1: &str = "k_nc_logits_topk64_z_s1";
pub const NEMOCHONK_K_LOGITS_TOPK64_Z_S2: &str = "k_nc_logits_topk64_z_s2";
pub const NEMOCHONK_K_LOGITS_HIST1024_S1: &str = "k_nc_logits_hist1024_s1";
pub const NEMOCHONK_K_LOGITS_HIST1024_S2: &str = "k_nc_logits_hist1024_s2";
pub const NEMOCHONK_K_LORA_ADD_R8_F32: &str = "k_lora_add_r8_f32";
pub const NEMOCHONK_K_LORA_ADD_R8_F16: &str = "k_lora_add_r8_f16";
pub const NEMOCHONK_K_LORA_ADD_R8_Q8_1: &str = "k_lora_add_r8_q8_1";

pub const NEMOCHONK_KERNEL_SMEM_TABLE: &[KernelSmemSpec] = &[
    KernelSmemSpec { name: NEMOCHONK_K_RMSNORM_F32, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_RMSNORM_Q8_1, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LAYERNORM_F32, static_smem_bytes: 80, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_EMBED_BROADCAST_STREAMS, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_HC_READ_RMSNORM, static_smem_bytes: 68, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_HC_WRITE_MIX, static_smem_bytes: 288, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_ADD_INPLACE_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_ADD2_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_RELU2_TANH16_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_RELU2_TANH16_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_RELU2_TANH16_TO_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_QUANTIZE_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_F32_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_F32_TO_F16_SPLIT2, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GATHER_ROWS_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GATHER_ROWS_F32_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GATHER_ROWS_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_SCATTER_ADD_WEIGHTED_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_ENGRAM_GATE_INJECT_F32, static_smem_bytes: 100, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_BF16_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_BF16_RELU2_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_BF16_SMALL_N_F32, static_smem_bytes: 32, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_BF16_SMALL_N_BATCHED_F32, static_smem_bytes: 256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_Q8_0_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_Q8_0_RELU2_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_Q8_0_SMALL_N_Q8_1, static_smem_bytes: 256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_Q4_K_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_Q4_K_RELU2_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_Q4_K_SMALL_N_Q8_1, static_smem_bytes: 256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_F32_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_F32_SMALL_N_F32, static_smem_bytes: 32, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_F32_SMALL_N_BATCHED_F32, static_smem_bytes: 256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_BF16_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_Q8_0_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DEQUANT_Q4_K_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_RELU2_BUILD_MASK_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_COL_Q8_0_SPARSE_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_COL_Q8_0_SPARSE_M8_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_COL_Q4_K_SPARSE_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_COL_Q4_K_SPARSE_M8_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_COL_BF16_SPARSE_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_COL_BF16_SPARSE_M8_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DEQUANT_Q8_0_COL_F16, static_smem_bytes: 1_184, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DEQUANT_Q4_K_COL_F16, static_smem_bytes: 1_312, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DEQUANT_BF16_COL_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LM_HEAD_SHORTLIST_Q8_0, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LM_HEAD_SHORTLIST_Q4_K, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LM_HEAD_SHORTLIST_BF16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LM_HEAD_SHORTLIST_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_CONV1D_SILU, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_STEP_FUSED, static_smem_bytes: 3_108, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_STEP_GENERIC, static_smem_bytes: 3_860, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_COPY_F32_BULK, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_CHECKPOINT_LAYERS, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_CONV1D_SILU_RAGGED, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_STEP_FUSED_RAGGED, static_smem_bytes: 3_108, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_STEP_GENERIC_RAGGED, static_smem_bytes: 3_860, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_CONV_STEP_FUSED_RAGGED, static_smem_bytes: 3_108, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_CONV_STEP_FUSED_SPLIT2_RAGGED, static_smem_bytes: 2_432, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GDP_RMSNORM_HEADS_F32, static_smem_bytes: 32, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_KV_APPEND_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_KV_APPEND_Q8_0, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_KV_APPEND_F16_BATCHED, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_KV_APPEND_Q8_0_BATCHED, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DSA_INDEXER_SCORE_F16, static_smem_bytes: 4_160, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DSA_INDEXER_SCORE_Q8_0, static_smem_bytes: 4_160, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DSA_INDEXER_SCORE_F16_TILED, static_smem_bytes: 16_928, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DSA_INDEXER_SCORE_Q8_0_TILED, static_smem_bytes: 16_928, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DSA_INDEXER_SCORE_F16_BATCHED, static_smem_bytes: 4_160, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DSA_INDEXER_SCORE_Q8_0_BATCHED, static_smem_bytes: 4_160, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DSA_TOPK_SELECT, static_smem_bytes: 3_088, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MQA_ATTN_F16, static_smem_bytes: 8_256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MQA_ATTN_Q8_0, static_smem_bytes: 8_256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MQA_ATTN_F16_MH8, static_smem_bytes: 8_224, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MQA_ATTN_Q8_0_MH8, static_smem_bytes: 4_640, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MQA_SPLITK_COMBINE, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_CAUSAL_SOFTMAX_F32_TO_F16, static_smem_bytes: 40, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_ROUTER_TOPK, static_smem_bytes: 2_180, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_ROUTER_GEMV_TOPK, static_smem_bytes: 4_228, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_ROUTER_TOPK_CACHE_PRIOR, static_smem_bytes: 2_180, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_ROUTER_GEMV_TOPK_CACHE_PRIOR, static_smem_bytes: 4_228, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_GEMV_MXFP4_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DEQUANT_MXFP4_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DEQUANT_MXFP4_R4_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DEQUANT_MXFP4_COL_F16, static_smem_bytes: 1_184, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_REPACK_MXFP4_SOA16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_DEQUANT_MXFP4_SOA16_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_TOPK_MXFP4_UP_RELU2_Q8, static_smem_bytes: 128, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_TOPK_MXFP4_DOWN_P4, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED_MXFP4_UP_RELU2_Q8, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED_MXFP4_DOWN_SCATTER_ADD, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_TOPK_MXFP4_SOA16_UP_RELU2_Q8, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_TOPK_MXFP4_SOA16_DOWN_P4, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED_MXFP4_SOA16_UP_RELU2_Q8, static_smem_bytes: 2_048, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED_MXFP4_SOA16_DOWN_SCATTER_ADD, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_Q8, static_smem_bytes: 1_024, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_Q8_DEVCOUNT, static_smem_bytes: 1_024, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_DOWN_DET, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_DOWN_DET_DEVCOUNT, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_Q8, static_smem_bytes: 4_096, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_Q8_DEVCOUNT, static_smem_bytes: 4_096, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_DOWN_DET, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_DOWN_DET_DEVCOUNT, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_PLAN_AND_PUBLISH, static_smem_bytes: 4, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_PLAN_AND_PUBLISH_GROUPED4, static_smem_bytes: 2_096, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_PLAN_AND_PUBLISH_GROUPED8, static_smem_bytes: 3_464, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_Q8, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_Q8_DEVCOUNT, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_DOWN_DET, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_DOWN_DET_DEVCOUNT, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_Q8, static_smem_bytes: 2_048, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_Q8_DEVCOUNT, static_smem_bytes: 2_048, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_DOWN_DET, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_DOWN_DET_DEVCOUNT, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_COEXEC_R4_UP_RELU2_Q8, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_COEXEC_COL_DOWN_DET, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_REPACK_MXFP4_COL_MAJOR, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_TOPK_MXFP4_UP_RELU2_SPARSE, static_smem_bytes: 128, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_TOPK_MXFP4_SOA16_UP_RELU2_SPARSE, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_SPARSE, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_SPARSE_DEVCOUNT, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_SPARSE, static_smem_bytes: 2_048, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_SPARSE_DEVCOUNT, static_smem_bytes: 2_048, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_SPARSE, static_smem_bytes: 1_024, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_SPARSE_DEVCOUNT, static_smem_bytes: 1_024, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_SPARSE, static_smem_bytes: 4_096, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_SPARSE_DEVCOUNT, static_smem_bytes: 4_096, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_COEXEC_R4_UP_RELU2_SPARSE, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_TOPK_MXFP4_COL_SPARSE_DOWN, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_COL_SPARSE_DOWN, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED4_MXFP4_COL_SPARSE_DOWN_DEVCOUNT, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_COL_SPARSE_DOWN, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_COL_SPARSE_DOWN_DEVCOUNT, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_GROUPED8_MXFP4_COL_DOWN_Q8_DET, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_COEXEC_COL_SPARSE_DOWN_DET, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_F32, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_DESC_F32, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_BATCHED_F32, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_MAPPED_F32, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_MAPPED_DESC_GUARDED_F32, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_MAPPED_GUARDED_F32, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_ADD_FROM_MAPPED_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_MTP_CONCAT_RMSNORM_EH, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_ARGMAX_S1, static_smem_bytes: 64, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_ARGMAX_S2, static_smem_bytes: 64, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LOGITS_TOPK_S1, static_smem_bytes: 3_088, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LOGITS_TOPK_S2, static_smem_bytes: 584, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LOGITS_TOPK64_Z_S1, static_smem_bytes: 644, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LOGITS_TOPK64_Z_S2, static_smem_bytes: 620, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LOGITS_HIST1024_S1, static_smem_bytes: 128, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LOGITS_HIST1024_S2, static_smem_bytes: 8192, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LORA_ADD_R8_F32, static_smem_bytes: 288, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LORA_ADD_R8_F16, static_smem_bytes: 288, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: NEMOCHONK_K_LORA_ADD_R8_Q8_1, static_smem_bytes: 288, dynamic_smem_bytes: 0 },
];

pub fn validate_smem_caps() -> Result<(), String> {
    if NEMOCHONK_MAX_CTA_SMEM_BYTES > NEMOCHONK_SM75_SMEM_CAP_BYTES {
        return Err(format!(
            "NEMOCHONK_MAX_CTA_SMEM_BYTES {} exceeds sm_75 cap {}",
            NEMOCHONK_MAX_CTA_SMEM_BYTES, NEMOCHONK_SM75_SMEM_CAP_BYTES
        ));
    }
    let mut max_seen = 0u32;
    for spec in NEMOCHONK_KERNEL_SMEM_TABLE {
        let total = spec.total_smem_bytes();
        if total > NEMOCHONK_SM75_SMEM_CAP_BYTES {
            return Err(format!(
                "kernel {} SMEM {} B (static {} + dynamic {}) exceeds Turing sm_75 cap {} B",
                spec.name,
                total,
                spec.static_smem_bytes,
                spec.dynamic_smem_bytes,
                NEMOCHONK_SM75_SMEM_CAP_BYTES
            ));
        }
        if total > max_seen {
            max_seen = total;
        }
    }
    if max_seen > NEMOCHONK_MAX_CTA_SMEM_BYTES {
        return Err(format!(
            "NEMOCHONK_KERNEL_SMEM_TABLE peak {} B exceeds NEMOCHONK_MAX_CTA_SMEM_BYTES {} B",
            max_seen, NEMOCHONK_MAX_CTA_SMEM_BYTES
        ));
    }
    Ok(())
}

fn read_audited_ptx_file(path: &Path) -> Result<Vec<u8>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    audit_ptx_sm75(&text)?;
    let mut bytes = text.into_bytes();
    bytes.push(0);
    Ok(bytes)
}

pub fn load_or_compile_nemochonk_ptx() -> Result<Vec<u8>, String> {
    validate_smem_caps()?;
    if let Ok(path) = std::env::var("TI_NEMOCHONK_PTX_PATH") {
        if !path.is_empty() && Path::new(&path).is_file() {
            return read_audited_ptx_file(Path::new(&path));
        }
    }
    if let Some(dir) = std::env::var_os("TI_PTX_DIR") {
        if !dir.is_empty() {
            let cand = Path::new(&dir).join("nemochonk_sm75.ptx");
            if cand.is_file() {
                return read_audited_ptx_file(&cand);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let cand = parent.join("../share/tiberius-infer/ptx/nemochonk_sm75.ptx");
            if cand.is_file() {
                return read_audited_ptx_file(&cand);
            }
        }
    }
    if let Some(build_ptx) = option_env!("TI_NEMOCHONK_BUILD_PTX") {
        if !build_ptx.is_empty() && Path::new(build_ptx).is_file() {
            return read_audited_ptx_file(Path::new(build_ptx));
        }
    }
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_NEMOCHONK_PTX_PATH",
        stem: "nemochonk_sm75",
        cache_prefix: "ti-nemochonk-ptx",
        src: NEMOCHONK_CUDA_SRC,
    })
}

#[inline]
fn div_ceil_u32(n: usize, d: usize) -> Result<u32, String> {
    if d == 0 {
        return Err("division by zero computing CUDA grid".to_string());
    }
    let blocks = n.saturating_add(d - 1) / d;
    u32::try_from(blocks).map_err(|_| format!("CUDA grid dim {blocks} exceeds u32::MAX"))
}

#[inline]
fn to_i32(v: usize, label: &str) -> Result<i32, String> {
    i32::try_from(v).map_err(|_| format!("CUDA arg {label}={v} exceeds i32::MAX"))
}

#[inline]
fn to_u32_nonzero(v: usize, label: &str) -> Result<u32, String> {
    if v == 0 {
        return Err(format!("CUDA grid dim {label} must be > 0"));
    }
    u32::try_from(v).map_err(|_| format!("CUDA grid dim {label}={v} exceeds u32::MAX"))
}

pub struct NemoChonkPtx {
    module: CudaModule,
    pub rmsnorm_f32: CudaFunction,
    pub rmsnorm_q8_1: CudaFunction,
    pub layernorm_f32: CudaFunction,
    pub embed_broadcast_streams: CudaFunction,
    pub hc_read_rmsnorm: CudaFunction,
    pub hc_write_mix: CudaFunction,
    pub add_inplace_f32: CudaFunction,
    pub add2_f32: CudaFunction,
    pub relu2_tanh16_f32: CudaFunction,
    pub relu2_tanh16_to_f16: CudaFunction,
    pub relu2_tanh16_to_q8_1: CudaFunction,
    pub quantize_q8_1: CudaFunction,
    pub f32_to_f16: CudaFunction,
    pub f32_to_f16_split2: CudaFunction,
    pub gather_rows_f32: CudaFunction,
    pub gather_rows_f32_to_f16: CudaFunction,
    pub gather_rows_f16: CudaFunction,
    pub scatter_add_weighted_f32: CudaFunction,
    pub engram_gate_inject_f32: CudaFunction,
    pub gemv_bf16_f32: CudaFunction,
    pub gemv_bf16_relu2_f32: CudaFunction,
    pub gemv_bf16_small_n_f32: CudaFunction,
    pub gemv_bf16_small_n_batched_f32: CudaFunction,
    pub gemv_q8_0_q8_1: CudaFunction,
    pub gemv_q8_0_relu2_q8_1: CudaFunction,
    pub gemv_q8_0_small_n_q8_1: CudaFunction,
    pub gemv_q4_k_q8_1: CudaFunction,
    pub gemv_q4_k_relu2_q8_1: CudaFunction,
    pub gemv_q4_k_small_n_q8_1: CudaFunction,
    pub gemv_f32_f32: CudaFunction,
    pub gemv_f32_small_n_f32: CudaFunction,
    pub gemv_f32_small_n_batched_f32: CudaFunction,
    pub bf16_to_f16: CudaFunction,
    pub q8_0_to_f16: CudaFunction,
    pub dequant_q4_k_f16: CudaFunction,
    pub relu2_build_mask_f32: CudaFunction,
    pub gemv_col_q8_0_sparse_f32: CudaFunction,
    pub gemv_col_q8_0_sparse_m8_f32: CudaFunction,
    pub gemv_col_q4_k_sparse_f32: CudaFunction,
    pub gemv_col_q4_k_sparse_m8_f32: CudaFunction,
    pub gemv_col_bf16_sparse_f32: CudaFunction,
    pub gemv_col_bf16_sparse_m8_f32: CudaFunction,
    pub dequant_q8_0_col_f16: CudaFunction,
    pub dequant_q4_k_col_f16: CudaFunction,
    pub dequant_bf16_col_f16: CudaFunction,
    pub lm_head_shortlist_q8_0: CudaFunction,
    pub lm_head_shortlist_q4_k: CudaFunction,
    pub lm_head_shortlist_bf16: CudaFunction,
    pub lm_head_shortlist_f32: CudaFunction,
    pub gdp_conv1d_silu: CudaFunction,
    pub gdp_step_fused: CudaFunction,
    pub gdp_step_generic: CudaFunction,
    pub copy_f32_bulk: CudaFunction,
    pub gdp_checkpoint_layers: CudaFunction,
    pub gdp_conv1d_silu_ragged: CudaFunction,
    pub gdp_step_fused_ragged: CudaFunction,
    pub gdp_step_generic_ragged: CudaFunction,
    pub gdp_conv_step_fused_ragged: CudaFunction,
    pub gdp_conv_step_fused_split2_ragged: CudaFunction,
    pub gdp_rmsnorm_heads_f32: CudaFunction,
    pub kv_append_f16: CudaFunction,
    pub kv_append_q8_0: CudaFunction,
    pub kv_append_f16_batched: CudaFunction,
    pub kv_append_q8_0_batched: CudaFunction,
    pub dsa_indexer_score_f16: CudaFunction,
    pub dsa_indexer_score_q8_0: CudaFunction,
    pub dsa_indexer_score_f16_tiled: CudaFunction,
    pub dsa_indexer_score_q8_0_tiled: CudaFunction,
    pub dsa_indexer_score_f16_batched: CudaFunction,
    pub dsa_indexer_score_q8_0_batched: CudaFunction,
    pub dsa_topk_select: CudaFunction,
    pub mqa_attn_f16: CudaFunction,
    pub mqa_attn_q8_0: CudaFunction,
    pub mqa_attn_f16_mh8: CudaFunction,
    pub mqa_attn_q8_0_mh8: CudaFunction,
    pub mqa_splitk_combine: CudaFunction,
    pub causal_softmax_f32_to_f16: CudaFunction,
    pub moe_router_topk: CudaFunction,
    pub moe_router_gemv_topk: CudaFunction,
    pub moe_router_topk_cache_prior: CudaFunction,
    pub moe_router_gemv_topk_cache_prior: CudaFunction,
    pub gemv_mxfp4_q8_1: CudaFunction,
    pub dequant_mxfp4_f16: CudaFunction,
    pub dequant_mxfp4_r4_f16: CudaFunction,
    pub dequant_mxfp4_col_f16: CudaFunction,
    pub repack_mxfp4_soa16: CudaFunction,
    pub dequant_mxfp4_soa16_f16: CudaFunction,
    pub moe_topk_mxfp4_up_relu2_q8: CudaFunction,
    pub moe_topk_mxfp4_down_p4: CudaFunction,
    pub moe_grouped_mxfp4_up_relu2_q8: CudaFunction,
    pub moe_grouped_mxfp4_down_scatter_add: CudaFunction,
    pub moe_topk_mxfp4_soa16_up_relu2_q8: CudaFunction,
    pub moe_topk_mxfp4_soa16_down_p4: CudaFunction,
    pub moe_grouped_mxfp4_soa16_up_relu2_q8: CudaFunction,
    pub moe_grouped_mxfp4_soa16_down_scatter_add: CudaFunction,
    pub moe_grouped8_mxfp4_up_relu2_q8: CudaFunction,
    pub moe_grouped8_mxfp4_up_relu2_q8_devcount: CudaFunction,
    pub moe_grouped8_mxfp4_down_det: CudaFunction,
    pub moe_grouped8_mxfp4_down_det_devcount: CudaFunction,
    pub moe_grouped8_mxfp4_soa16_up_relu2_q8: CudaFunction,
    pub moe_grouped8_mxfp4_soa16_up_relu2_q8_devcount: CudaFunction,
    pub moe_grouped8_mxfp4_soa16_down_det: CudaFunction,
    pub moe_grouped8_mxfp4_soa16_down_det_devcount: CudaFunction,
    pub moe_plan_and_publish: CudaFunction,
    pub moe_plan_and_publish_grouped4: CudaFunction,
    pub moe_plan_and_publish_grouped8: CudaFunction,
    pub moe_grouped4_mxfp4_up_relu2_q8: CudaFunction,
    pub moe_grouped4_mxfp4_up_relu2_q8_devcount: CudaFunction,
    pub moe_grouped4_mxfp4_down_det: CudaFunction,
    pub moe_grouped4_mxfp4_down_det_devcount: CudaFunction,
    pub moe_grouped4_mxfp4_soa16_up_relu2_q8: CudaFunction,
    pub moe_grouped4_mxfp4_soa16_up_relu2_q8_devcount: CudaFunction,
    pub moe_grouped4_mxfp4_soa16_down_det: CudaFunction,
    pub moe_grouped4_mxfp4_soa16_down_det_devcount: CudaFunction,
    pub moe_coexec_r4_up_relu2_q8: CudaFunction,
    pub moe_coexec_col_down_det: CudaFunction,
    pub repack_mxfp4_col_major: CudaFunction,
    pub moe_topk_mxfp4_up_relu2_sparse: CudaFunction,
    pub moe_topk_mxfp4_soa16_up_relu2_sparse: CudaFunction,
    pub moe_grouped4_mxfp4_up_relu2_sparse: CudaFunction,
    pub moe_grouped4_mxfp4_up_relu2_sparse_devcount: CudaFunction,
    pub moe_grouped4_mxfp4_soa16_up_relu2_sparse: CudaFunction,
    pub moe_grouped4_mxfp4_soa16_up_relu2_sparse_devcount: CudaFunction,
    pub moe_grouped8_mxfp4_up_relu2_sparse: CudaFunction,
    pub moe_grouped8_mxfp4_up_relu2_sparse_devcount: CudaFunction,
    pub moe_grouped8_mxfp4_soa16_up_relu2_sparse: CudaFunction,
    pub moe_grouped8_mxfp4_soa16_up_relu2_sparse_devcount: CudaFunction,
    pub moe_coexec_r4_up_relu2_sparse: CudaFunction,
    pub moe_topk_mxfp4_col_sparse_down: CudaFunction,
    pub moe_grouped4_mxfp4_col_sparse_down: CudaFunction,
    pub moe_grouped4_mxfp4_col_sparse_down_devcount: CudaFunction,
    pub moe_grouped8_mxfp4_col_sparse_down: CudaFunction,
    pub moe_grouped8_mxfp4_col_sparse_down_devcount: CudaFunction,
    pub moe_grouped8_mxfp4_col_down_q8_det: CudaFunction,
    pub moe_coexec_col_sparse_down_det: CudaFunction,
    pub moe_reduce_routed_norm_f32: CudaFunction,
    pub moe_reduce_routed_norm_from_desc_f32: CudaFunction,
    pub moe_reduce_routed_norm_batched_f32: CudaFunction,
    pub moe_reduce_routed_norm_from_mapped_f32: CudaFunction,
    pub moe_reduce_routed_norm_from_mapped_desc_guarded_f32: CudaFunction,
    pub moe_reduce_routed_norm_from_mapped_guarded_f32: CudaFunction,
    pub add_from_mapped_f32: CudaFunction,
    pub mtp_concat_rmsnorm_eh: CudaFunction,
    pub argmax_s1: CudaFunction,
    pub argmax_s2: CudaFunction,
    pub logits_topk_s1: CudaFunction,
    pub logits_topk_s2: CudaFunction,
    pub logits_topk64_z_s1: CudaFunction,
    pub logits_topk64_z_s2: CudaFunction,
    pub logits_hist1024_s1: CudaFunction,
    pub logits_hist1024_s2: CudaFunction,
    pub lora_add_r8_f32: CudaFunction,
    pub lora_add_r8_f16: CudaFunction,
    pub lora_add_r8_q8_1: CudaFunction,
}

impl NemoChonkPtx {
    pub fn load(ctx: &CudaContext) -> Result<Self, String> {
        let ptx = load_or_compile_nemochonk_ptx()?;
        let module = ctx.load_ptx(&ptx)?;
        Self::from_module(module)
    }

    pub fn from_module(module: CudaModule) -> Result<Self, String> {
        validate_smem_caps()?;
        let rmsnorm_f32 = module.function(NEMOCHONK_K_RMSNORM_F32)?;
        let rmsnorm_q8_1 = module.function(NEMOCHONK_K_RMSNORM_Q8_1)?;
        let layernorm_f32 = module.function(NEMOCHONK_K_LAYERNORM_F32)?;
        let embed_broadcast_streams = module.function(NEMOCHONK_K_EMBED_BROADCAST_STREAMS)?;
        let hc_read_rmsnorm = module.function(NEMOCHONK_K_HC_READ_RMSNORM)?;
        let hc_write_mix = module.function(NEMOCHONK_K_HC_WRITE_MIX)?;
        let add_inplace_f32 = module.function(NEMOCHONK_K_ADD_INPLACE_F32)?;
        let add2_f32 = module.function(NEMOCHONK_K_ADD2_F32)?;
        let relu2_tanh16_f32 = module.function(NEMOCHONK_K_RELU2_TANH16_F32)?;
        let relu2_tanh16_to_f16 = module.function(NEMOCHONK_K_RELU2_TANH16_TO_F16)?;
        let relu2_tanh16_to_q8_1 = module.function(NEMOCHONK_K_RELU2_TANH16_TO_Q8_1)?;
        let quantize_q8_1 = module.function(NEMOCHONK_K_QUANTIZE_Q8_1)?;
        let f32_to_f16 = module.function(NEMOCHONK_K_F32_TO_F16)?;
        let f32_to_f16_split2 = module.function(NEMOCHONK_K_F32_TO_F16_SPLIT2)?;
        let gather_rows_f32 = module.function(NEMOCHONK_K_GATHER_ROWS_F32)?;
        let gather_rows_f32_to_f16 = module.function(NEMOCHONK_K_GATHER_ROWS_F32_TO_F16)?;
        let gather_rows_f16 = module.function(NEMOCHONK_K_GATHER_ROWS_F16)?;
        let scatter_add_weighted_f32 = module.function(NEMOCHONK_K_SCATTER_ADD_WEIGHTED_F32)?;
        let engram_gate_inject_f32 = module.function(NEMOCHONK_K_ENGRAM_GATE_INJECT_F32)?;
        let gemv_bf16_f32 = module.function(NEMOCHONK_K_GEMV_BF16_F32)?;
        let gemv_bf16_relu2_f32 = module.function(NEMOCHONK_K_GEMV_BF16_RELU2_F32)?;
        let gemv_bf16_small_n_f32 = module.function(NEMOCHONK_K_GEMV_BF16_SMALL_N_F32)?;
        let gemv_bf16_small_n_batched_f32 =
            module.function(NEMOCHONK_K_GEMV_BF16_SMALL_N_BATCHED_F32)?;
        let gemv_q8_0_q8_1 = module.function(NEMOCHONK_K_GEMV_Q8_0_Q8_1)?;
        let gemv_q8_0_relu2_q8_1 = module.function(NEMOCHONK_K_GEMV_Q8_0_RELU2_Q8_1)?;
        let gemv_q8_0_small_n_q8_1 = module.function(NEMOCHONK_K_GEMV_Q8_0_SMALL_N_Q8_1)?;
        let gemv_q4_k_q8_1 = module.function(NEMOCHONK_K_GEMV_Q4_K_Q8_1)?;
        let gemv_q4_k_relu2_q8_1 = module.function(NEMOCHONK_K_GEMV_Q4_K_RELU2_Q8_1)?;
        let gemv_q4_k_small_n_q8_1 = module.function(NEMOCHONK_K_GEMV_Q4_K_SMALL_N_Q8_1)?;
        let gemv_f32_f32 = module.function(NEMOCHONK_K_GEMV_F32_F32)?;
        let gemv_f32_small_n_f32 = module.function(NEMOCHONK_K_GEMV_F32_SMALL_N_F32)?;
        let gemv_f32_small_n_batched_f32 =
            module.function(NEMOCHONK_K_GEMV_F32_SMALL_N_BATCHED_F32)?;
        let bf16_to_f16 = module.function(NEMOCHONK_K_BF16_TO_F16)?;
        let q8_0_to_f16 = module.function(NEMOCHONK_K_Q8_0_TO_F16)?;
        let dequant_q4_k_f16 = module.function(NEMOCHONK_K_DEQUANT_Q4_K_F16)?;
        let relu2_build_mask_f32 = module.function(NEMOCHONK_K_RELU2_BUILD_MASK_F32)?;
        let gemv_col_q8_0_sparse_f32 = module.function(NEMOCHONK_K_GEMV_COL_Q8_0_SPARSE_F32)?;
        let gemv_col_q8_0_sparse_m8_f32 =
            module.function(NEMOCHONK_K_GEMV_COL_Q8_0_SPARSE_M8_F32)?;
        let gemv_col_q4_k_sparse_f32 = module.function(NEMOCHONK_K_GEMV_COL_Q4_K_SPARSE_F32)?;
        let gemv_col_q4_k_sparse_m8_f32 =
            module.function(NEMOCHONK_K_GEMV_COL_Q4_K_SPARSE_M8_F32)?;
        let gemv_col_bf16_sparse_f32 = module.function(NEMOCHONK_K_GEMV_COL_BF16_SPARSE_F32)?;
        let gemv_col_bf16_sparse_m8_f32 =
            module.function(NEMOCHONK_K_GEMV_COL_BF16_SPARSE_M8_F32)?;
        let dequant_q8_0_col_f16 = module.function(NEMOCHONK_K_DEQUANT_Q8_0_COL_F16)?;
        let dequant_q4_k_col_f16 = module.function(NEMOCHONK_K_DEQUANT_Q4_K_COL_F16)?;
        let dequant_bf16_col_f16 = module.function(NEMOCHONK_K_DEQUANT_BF16_COL_F16)?;
        let lm_head_shortlist_q8_0 = module.function(NEMOCHONK_K_LM_HEAD_SHORTLIST_Q8_0)?;
        let lm_head_shortlist_q4_k = module.function(NEMOCHONK_K_LM_HEAD_SHORTLIST_Q4_K)?;
        let lm_head_shortlist_bf16 = module.function(NEMOCHONK_K_LM_HEAD_SHORTLIST_BF16)?;
        let lm_head_shortlist_f32 = module.function(NEMOCHONK_K_LM_HEAD_SHORTLIST_F32)?;
        let gdp_conv1d_silu = module.function(NEMOCHONK_K_GDP_CONV1D_SILU)?;
        let gdp_step_fused = module.function(NEMOCHONK_K_GDP_STEP_FUSED)?;
        let gdp_step_generic = module.function(NEMOCHONK_K_GDP_STEP_GENERIC)?;
        let copy_f32_bulk = module.function(NEMOCHONK_K_COPY_F32_BULK)?;
        let gdp_checkpoint_layers = module.function(NEMOCHONK_K_GDP_CHECKPOINT_LAYERS)?;
        let gdp_conv1d_silu_ragged = module.function(NEMOCHONK_K_GDP_CONV1D_SILU_RAGGED)?;
        let gdp_step_fused_ragged = module.function(NEMOCHONK_K_GDP_STEP_FUSED_RAGGED)?;
        let gdp_step_generic_ragged = module.function(NEMOCHONK_K_GDP_STEP_GENERIC_RAGGED)?;
        let gdp_conv_step_fused_ragged = module.function(NEMOCHONK_K_GDP_CONV_STEP_FUSED_RAGGED)?;
        let gdp_conv_step_fused_split2_ragged =
            module.function(NEMOCHONK_K_GDP_CONV_STEP_FUSED_SPLIT2_RAGGED)?;
        let gdp_rmsnorm_heads_f32 = module.function(NEMOCHONK_K_GDP_RMSNORM_HEADS_F32)?;
        let kv_append_f16 = module.function(NEMOCHONK_K_KV_APPEND_F16)?;
        let kv_append_q8_0 = module.function(NEMOCHONK_K_KV_APPEND_Q8_0)?;
        let kv_append_f16_batched = module.function(NEMOCHONK_K_KV_APPEND_F16_BATCHED)?;
        let kv_append_q8_0_batched = module.function(NEMOCHONK_K_KV_APPEND_Q8_0_BATCHED)?;
        let dsa_indexer_score_f16 = module.function(NEMOCHONK_K_DSA_INDEXER_SCORE_F16)?;
        let dsa_indexer_score_q8_0 = module.function(NEMOCHONK_K_DSA_INDEXER_SCORE_Q8_0)?;
        let dsa_indexer_score_f16_tiled =
            module.function(NEMOCHONK_K_DSA_INDEXER_SCORE_F16_TILED)?;
        let dsa_indexer_score_q8_0_tiled =
            module.function(NEMOCHONK_K_DSA_INDEXER_SCORE_Q8_0_TILED)?;
        let dsa_indexer_score_f16_batched =
            module.function(NEMOCHONK_K_DSA_INDEXER_SCORE_F16_BATCHED)?;
        let dsa_indexer_score_q8_0_batched =
            module.function(NEMOCHONK_K_DSA_INDEXER_SCORE_Q8_0_BATCHED)?;
        let dsa_topk_select = module.function(NEMOCHONK_K_DSA_TOPK_SELECT)?;
        let mqa_attn_f16 = module.function(NEMOCHONK_K_MQA_ATTN_F16)?;
        let mqa_attn_q8_0 = module.function(NEMOCHONK_K_MQA_ATTN_Q8_0)?;
        let mqa_attn_f16_mh8 = module.function(NEMOCHONK_K_MQA_ATTN_F16_MH8)?;
        let mqa_attn_q8_0_mh8 = module.function(NEMOCHONK_K_MQA_ATTN_Q8_0_MH8)?;
        let mqa_splitk_combine = module.function(NEMOCHONK_K_MQA_SPLITK_COMBINE)?;
        let causal_softmax_f32_to_f16 = module.function(NEMOCHONK_K_CAUSAL_SOFTMAX_F32_TO_F16)?;
        let moe_router_topk = module.function(NEMOCHONK_K_MOE_ROUTER_TOPK)?;
        let moe_router_gemv_topk = module.function(NEMOCHONK_K_MOE_ROUTER_GEMV_TOPK)?;
        let moe_router_topk_cache_prior =
            module.function(NEMOCHONK_K_MOE_ROUTER_TOPK_CACHE_PRIOR)?;
        let moe_router_gemv_topk_cache_prior =
            module.function(NEMOCHONK_K_MOE_ROUTER_GEMV_TOPK_CACHE_PRIOR)?;
        let gemv_mxfp4_q8_1 = module.function(NEMOCHONK_K_GEMV_MXFP4_Q8_1)?;
        let dequant_mxfp4_f16 = module.function(NEMOCHONK_K_DEQUANT_MXFP4_F16)?;
        let dequant_mxfp4_r4_f16 = module.function(NEMOCHONK_K_DEQUANT_MXFP4_R4_F16)?;
        let dequant_mxfp4_col_f16 = module.function(NEMOCHONK_K_DEQUANT_MXFP4_COL_F16)?;
        let repack_mxfp4_soa16 = module.function(NEMOCHONK_K_REPACK_MXFP4_SOA16)?;
        let dequant_mxfp4_soa16_f16 = module.function(NEMOCHONK_K_DEQUANT_MXFP4_SOA16_F16)?;
        let moe_topk_mxfp4_up_relu2_q8 = module.function(NEMOCHONK_K_MOE_TOPK_MXFP4_UP_RELU2_Q8)?;
        let moe_topk_mxfp4_down_p4 = module.function(NEMOCHONK_K_MOE_TOPK_MXFP4_DOWN_P4)?;
        let moe_grouped_mxfp4_up_relu2_q8 =
            module.function(NEMOCHONK_K_MOE_GROUPED_MXFP4_UP_RELU2_Q8)?;
        let moe_grouped_mxfp4_down_scatter_add =
            module.function(NEMOCHONK_K_MOE_GROUPED_MXFP4_DOWN_SCATTER_ADD)?;
        let moe_topk_mxfp4_soa16_up_relu2_q8 =
            module.function(NEMOCHONK_K_MOE_TOPK_MXFP4_SOA16_UP_RELU2_Q8)?;
        let moe_topk_mxfp4_soa16_down_p4 =
            module.function(NEMOCHONK_K_MOE_TOPK_MXFP4_SOA16_DOWN_P4)?;
        let moe_grouped_mxfp4_soa16_up_relu2_q8 =
            module.function(NEMOCHONK_K_MOE_GROUPED_MXFP4_SOA16_UP_RELU2_Q8)?;
        let moe_grouped_mxfp4_soa16_down_scatter_add =
            module.function(NEMOCHONK_K_MOE_GROUPED_MXFP4_SOA16_DOWN_SCATTER_ADD)?;
        let moe_grouped8_mxfp4_up_relu2_q8 =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_Q8)?;
        let moe_grouped8_mxfp4_up_relu2_q8_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_Q8_DEVCOUNT)?;
        let moe_grouped8_mxfp4_down_det =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_DOWN_DET)?;
        let moe_grouped8_mxfp4_down_det_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_DOWN_DET_DEVCOUNT)?;
        let moe_grouped8_mxfp4_soa16_up_relu2_q8 =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_Q8)?;
        let moe_grouped8_mxfp4_soa16_up_relu2_q8_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_Q8_DEVCOUNT)?;
        let moe_grouped8_mxfp4_soa16_down_det =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_DOWN_DET)?;
        let moe_grouped8_mxfp4_soa16_down_det_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_DOWN_DET_DEVCOUNT)?;
        let moe_plan_and_publish = module.function(NEMOCHONK_K_MOE_PLAN_AND_PUBLISH)?;
        let moe_plan_and_publish_grouped4 =
            module.function(NEMOCHONK_K_MOE_PLAN_AND_PUBLISH_GROUPED4)?;
        let moe_plan_and_publish_grouped8 =
            module.function(NEMOCHONK_K_MOE_PLAN_AND_PUBLISH_GROUPED8)?;
        let moe_grouped4_mxfp4_up_relu2_q8 =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_Q8)?;
        let moe_grouped4_mxfp4_up_relu2_q8_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_Q8_DEVCOUNT)?;
        let moe_grouped4_mxfp4_down_det =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_DOWN_DET)?;
        let moe_grouped4_mxfp4_down_det_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_DOWN_DET_DEVCOUNT)?;
        let moe_grouped4_mxfp4_soa16_up_relu2_q8 =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_Q8)?;
        let moe_grouped4_mxfp4_soa16_up_relu2_q8_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_Q8_DEVCOUNT)?;
        let moe_grouped4_mxfp4_soa16_down_det =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_DOWN_DET)?;
        let moe_grouped4_mxfp4_soa16_down_det_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_DOWN_DET_DEVCOUNT)?;
        let moe_coexec_r4_up_relu2_q8 =
            module.function(NEMOCHONK_K_MOE_COEXEC_R4_UP_RELU2_Q8)?;
        let moe_coexec_col_down_det = module.function(NEMOCHONK_K_MOE_COEXEC_COL_DOWN_DET)?;
        let repack_mxfp4_col_major = module.function(NEMOCHONK_K_REPACK_MXFP4_COL_MAJOR)?;
        let moe_topk_mxfp4_up_relu2_sparse =
            module.function(NEMOCHONK_K_MOE_TOPK_MXFP4_UP_RELU2_SPARSE)?;
        let moe_topk_mxfp4_soa16_up_relu2_sparse =
            module.function(NEMOCHONK_K_MOE_TOPK_MXFP4_SOA16_UP_RELU2_SPARSE)?;
        let moe_grouped4_mxfp4_up_relu2_sparse =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_SPARSE)?;
        let moe_grouped4_mxfp4_up_relu2_sparse_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_UP_RELU2_SPARSE_DEVCOUNT)?;
        let moe_grouped4_mxfp4_soa16_up_relu2_sparse =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_SPARSE)?;
        let moe_grouped4_mxfp4_soa16_up_relu2_sparse_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_SOA16_UP_RELU2_SPARSE_DEVCOUNT)?;
        let moe_grouped8_mxfp4_up_relu2_sparse =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_SPARSE)?;
        let moe_grouped8_mxfp4_up_relu2_sparse_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_UP_RELU2_SPARSE_DEVCOUNT)?;
        let moe_grouped8_mxfp4_soa16_up_relu2_sparse =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_SPARSE)?;
        let moe_grouped8_mxfp4_soa16_up_relu2_sparse_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_SOA16_UP_RELU2_SPARSE_DEVCOUNT)?;
        let moe_coexec_r4_up_relu2_sparse =
            module.function(NEMOCHONK_K_MOE_COEXEC_R4_UP_RELU2_SPARSE)?;
        let moe_topk_mxfp4_col_sparse_down =
            module.function(NEMOCHONK_K_MOE_TOPK_MXFP4_COL_SPARSE_DOWN)?;
        let moe_grouped4_mxfp4_col_sparse_down =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_COL_SPARSE_DOWN)?;
        let moe_grouped4_mxfp4_col_sparse_down_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED4_MXFP4_COL_SPARSE_DOWN_DEVCOUNT)?;
        let moe_grouped8_mxfp4_col_sparse_down =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_COL_SPARSE_DOWN)?;
        let moe_grouped8_mxfp4_col_sparse_down_devcount =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_COL_SPARSE_DOWN_DEVCOUNT)?;
        let moe_grouped8_mxfp4_col_down_q8_det =
            module.function(NEMOCHONK_K_MOE_GROUPED8_MXFP4_COL_DOWN_Q8_DET)?;
        let moe_coexec_col_sparse_down_det =
            module.function(NEMOCHONK_K_MOE_COEXEC_COL_SPARSE_DOWN_DET)?;
        let moe_reduce_routed_norm_f32 =
            module.function(NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_F32)?;
        let moe_reduce_routed_norm_from_desc_f32 =
            module.function(NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_DESC_F32)?;
        let moe_reduce_routed_norm_batched_f32 =
            module.function(NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_BATCHED_F32)?;
        let moe_reduce_routed_norm_from_mapped_f32 =
            module.function(NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_MAPPED_F32)?;
        let moe_reduce_routed_norm_from_mapped_desc_guarded_f32 =
            module.function(NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_MAPPED_DESC_GUARDED_F32)?;
        let moe_reduce_routed_norm_from_mapped_guarded_f32 =
            module.function(NEMOCHONK_K_MOE_REDUCE_ROUTED_NORM_FROM_MAPPED_GUARDED_F32)?;
        let add_from_mapped_f32 = module.function(NEMOCHONK_K_ADD_FROM_MAPPED_F32)?;
        let mtp_concat_rmsnorm_eh = module.function(NEMOCHONK_K_MTP_CONCAT_RMSNORM_EH)?;
        let argmax_s1 = module.function(NEMOCHONK_K_ARGMAX_S1)?;
        let argmax_s2 = module.function(NEMOCHONK_K_ARGMAX_S2)?;
        let logits_topk_s1 = module.function(NEMOCHONK_K_LOGITS_TOPK_S1)?;
        let logits_topk_s2 = module.function(NEMOCHONK_K_LOGITS_TOPK_S2)?;
        let logits_topk64_z_s1 = module.function(NEMOCHONK_K_LOGITS_TOPK64_Z_S1)?;
        let logits_topk64_z_s2 = module.function(NEMOCHONK_K_LOGITS_TOPK64_Z_S2)?;
        let logits_hist1024_s1 = module.function(NEMOCHONK_K_LOGITS_HIST1024_S1)?;
        let logits_hist1024_s2 = module.function(NEMOCHONK_K_LOGITS_HIST1024_S2)?;
        let lora_add_r8_f32 = module.function(NEMOCHONK_K_LORA_ADD_R8_F32)?;
        let lora_add_r8_f16 = module.function(NEMOCHONK_K_LORA_ADD_R8_F16)?;
        let lora_add_r8_q8_1 = module.function(NEMOCHONK_K_LORA_ADD_R8_Q8_1)?;

        Ok(Self {
            module,
            rmsnorm_f32,
            rmsnorm_q8_1,
            layernorm_f32,
            embed_broadcast_streams,
            hc_read_rmsnorm,
            hc_write_mix,
            add_inplace_f32,
            add2_f32,
            relu2_tanh16_f32,
            relu2_tanh16_to_f16,
            relu2_tanh16_to_q8_1,
            quantize_q8_1,
            f32_to_f16,
            f32_to_f16_split2,
            gather_rows_f32,
            gather_rows_f32_to_f16,
            gather_rows_f16,
            scatter_add_weighted_f32,
            engram_gate_inject_f32,
            gemv_bf16_f32,
            gemv_bf16_relu2_f32,
            gemv_bf16_small_n_f32,
            gemv_bf16_small_n_batched_f32,
            gemv_q8_0_q8_1,
            gemv_q8_0_relu2_q8_1,
            gemv_q8_0_small_n_q8_1,
            gemv_q4_k_q8_1,
            gemv_q4_k_relu2_q8_1,
            gemv_q4_k_small_n_q8_1,
            gemv_f32_f32,
            gemv_f32_small_n_f32,
            gemv_f32_small_n_batched_f32,
            bf16_to_f16,
            q8_0_to_f16,
            dequant_q4_k_f16,
            relu2_build_mask_f32,
            gemv_col_q8_0_sparse_f32,
            gemv_col_q8_0_sparse_m8_f32,
            gemv_col_q4_k_sparse_f32,
            gemv_col_q4_k_sparse_m8_f32,
            gemv_col_bf16_sparse_f32,
            gemv_col_bf16_sparse_m8_f32,
            dequant_q8_0_col_f16,
            dequant_q4_k_col_f16,
            dequant_bf16_col_f16,
            lm_head_shortlist_q8_0,
            lm_head_shortlist_q4_k,
            lm_head_shortlist_bf16,
            lm_head_shortlist_f32,
            gdp_conv1d_silu,
            gdp_step_fused,
            gdp_step_generic,
            copy_f32_bulk,
            gdp_checkpoint_layers,
            gdp_conv1d_silu_ragged,
            gdp_step_fused_ragged,
            gdp_step_generic_ragged,
            gdp_conv_step_fused_ragged,
            gdp_conv_step_fused_split2_ragged,
            gdp_rmsnorm_heads_f32,
            kv_append_f16,
            kv_append_q8_0,
            kv_append_f16_batched,
            kv_append_q8_0_batched,
            dsa_indexer_score_f16,
            dsa_indexer_score_q8_0,
            dsa_indexer_score_f16_tiled,
            dsa_indexer_score_q8_0_tiled,
            dsa_indexer_score_f16_batched,
            dsa_indexer_score_q8_0_batched,
            dsa_topk_select,
            mqa_attn_f16,
            mqa_attn_q8_0,
            mqa_attn_f16_mh8,
            mqa_attn_q8_0_mh8,
            mqa_splitk_combine,
            causal_softmax_f32_to_f16,
            moe_router_topk,
            moe_router_gemv_topk,
            moe_router_topk_cache_prior,
            moe_router_gemv_topk_cache_prior,
            gemv_mxfp4_q8_1,
            dequant_mxfp4_f16,
            dequant_mxfp4_r4_f16,
            dequant_mxfp4_col_f16,
            repack_mxfp4_soa16,
            dequant_mxfp4_soa16_f16,
            moe_topk_mxfp4_up_relu2_q8,
            moe_topk_mxfp4_down_p4,
            moe_grouped_mxfp4_up_relu2_q8,
            moe_grouped_mxfp4_down_scatter_add,
            moe_topk_mxfp4_soa16_up_relu2_q8,
            moe_topk_mxfp4_soa16_down_p4,
            moe_grouped_mxfp4_soa16_up_relu2_q8,
            moe_grouped_mxfp4_soa16_down_scatter_add,
            moe_grouped8_mxfp4_up_relu2_q8,
            moe_grouped8_mxfp4_up_relu2_q8_devcount,
            moe_grouped8_mxfp4_down_det,
            moe_grouped8_mxfp4_down_det_devcount,
            moe_grouped8_mxfp4_soa16_up_relu2_q8,
            moe_grouped8_mxfp4_soa16_up_relu2_q8_devcount,
            moe_grouped8_mxfp4_soa16_down_det,
            moe_grouped8_mxfp4_soa16_down_det_devcount,
            moe_plan_and_publish,
            moe_plan_and_publish_grouped4,
            moe_plan_and_publish_grouped8,
            moe_grouped4_mxfp4_up_relu2_q8,
            moe_grouped4_mxfp4_up_relu2_q8_devcount,
            moe_grouped4_mxfp4_down_det,
            moe_grouped4_mxfp4_down_det_devcount,
            moe_grouped4_mxfp4_soa16_up_relu2_q8,
            moe_grouped4_mxfp4_soa16_up_relu2_q8_devcount,
            moe_grouped4_mxfp4_soa16_down_det,
            moe_grouped4_mxfp4_soa16_down_det_devcount,
            moe_coexec_r4_up_relu2_q8,
            moe_coexec_col_down_det,
            repack_mxfp4_col_major,
            moe_topk_mxfp4_up_relu2_sparse,
            moe_topk_mxfp4_soa16_up_relu2_sparse,
            moe_grouped4_mxfp4_up_relu2_sparse,
            moe_grouped4_mxfp4_up_relu2_sparse_devcount,
            moe_grouped4_mxfp4_soa16_up_relu2_sparse,
            moe_grouped4_mxfp4_soa16_up_relu2_sparse_devcount,
            moe_grouped8_mxfp4_up_relu2_sparse,
            moe_grouped8_mxfp4_up_relu2_sparse_devcount,
            moe_grouped8_mxfp4_soa16_up_relu2_sparse,
            moe_grouped8_mxfp4_soa16_up_relu2_sparse_devcount,
            moe_coexec_r4_up_relu2_sparse,
            moe_topk_mxfp4_col_sparse_down,
            moe_grouped4_mxfp4_col_sparse_down,
            moe_grouped4_mxfp4_col_sparse_down_devcount,
            moe_grouped8_mxfp4_col_sparse_down,
            moe_grouped8_mxfp4_col_sparse_down_devcount,
            moe_grouped8_mxfp4_col_down_q8_det,
            moe_coexec_col_sparse_down_det,
            moe_reduce_routed_norm_f32,
            moe_reduce_routed_norm_from_desc_f32,
            moe_reduce_routed_norm_batched_f32,
            moe_reduce_routed_norm_from_mapped_f32,
            moe_reduce_routed_norm_from_mapped_desc_guarded_f32,
            moe_reduce_routed_norm_from_mapped_guarded_f32,
            add_from_mapped_f32,
            mtp_concat_rmsnorm_eh,
            argmax_s1,
            argmax_s2,
            logits_topk_s1,
            logits_topk_s2,
            logits_topk64_z_s1,
            logits_topk64_z_s2,
            logits_hist1024_s1,
            logits_hist1024_s2,
            lora_add_r8_f32,
            lora_add_r8_f16,
            lora_add_r8_q8_1,
        })
    }

    #[inline]
    pub fn module(&self) -> &CudaModule {
        &self.module
    }

    pub fn rmsnorm_f32(
        &self,
        x: CUdeviceptr,
        w: CUdeviceptr,
        out: CUdeviceptr,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x;
        let mut w_p = w;
        let mut o_p = out;
        let mut r_i = to_i32(rows, "rows")?;
        let mut d_i = to_i32(dim, "dim")?;
        let mut e_f = eps;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_rmsnorm_f32 ABI and caller supplies valid device pointers.
        unsafe {
            self.rmsnorm_f32.launch(
                (to_u32_nonzero(rows, "rows")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn rmsnorm_q8_1(
        &self,
        x: CUdeviceptr,
        w: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        if dim % 32 != 0 {
            return Err(format!("rmsnorm_q8_1 requires dim % 32 == 0, got {dim}"));
        }
        let mut x_p = x;
        let mut w_p = w;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut r_i = to_i32(rows, "rows")?;
        let mut d_i = to_i32(dim, "dim")?;
        let mut e_f = eps;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_rmsnorm_q8_1 ABI and dim % 32 == 0 is verified above.
        unsafe {
            self.rmsnorm_q8_1.launch(
                (to_u32_nonzero(rows, "rows")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn layernorm_f32(
        &self,
        x: CUdeviceptr,
        w: CUdeviceptr,
        b: CUdeviceptr,
        out: CUdeviceptr,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x;
        let mut w_p = w;
        let mut b_p = b;
        let mut o_p = out;
        let mut r_i = to_i32(rows, "rows")?;
        let mut d_i = to_i32(dim, "dim")?;
        let mut e_f = eps;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_layernorm_f32 ABI and caller supplies valid device pointers.
        unsafe {
            self.layernorm_f32.launch(
                (to_u32_nonzero(rows, "rows")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn embed_broadcast_streams(
        &self,
        emb_in: CUdeviceptr,
        streams_out: CUdeviceptr,
        m: usize,
        d: usize,
        n_streams: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || d == 0 || n_streams == 0 {
            return Ok(());
        }
        let total = m
            .checked_mul(n_streams)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| "embed_broadcast_streams element count overflow".to_string())?;
        let grid_x = div_ceil_u32(total, 256)?;
        let mut e_p = emb_in;
        let mut s_p = streams_out;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(d, "d")?;
        let mut ns_i = to_i32(n_streams, "n_streams")?;
        let mut params = [
            &mut e_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_embed_broadcast_streams ABI.
        unsafe {
            self.embed_broadcast_streams
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn hc_read_rmsnorm(
        &self,
        streams: CUdeviceptr,
        hc_read: CUdeviceptr,
        norm_w: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        d: usize,
        n_streams: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || d == 0 {
            return Ok(());
        }
        if n_streams == 0 || n_streams > 8 {
            return Err(format!("hc_read_rmsnorm n_streams must be in 1..=8, got {n_streams}"));
        }
        if out_q8_1 != 0 && d % 32 != 0 {
            return Err(format!("hc_read_rmsnorm Q8_1 requires d % 32 == 0, got {d}"));
        }
        let mut st_p = streams;
        let mut hr_p = hc_read;
        let mut nw_p = norm_w;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(d, "d")?;
        let mut ns_i = to_i32(n_streams, "n_streams")?;
        let mut e_f = eps;
        let mut params = [
            &mut st_p as *mut u64 as *mut c_void,
            &mut hr_p as *mut u64 as *mut c_void,
            &mut nw_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_hc_read_rmsnorm ABI and n_streams is bounded in 1..=8.
        unsafe {
            self.hc_read_rmsnorm.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_head_read_rmsnorm(
        &self,
        streams: CUdeviceptr,
        hc_head_read: CUdeviceptr,
        output_norm: CUdeviceptr,
        h_final_out: CUdeviceptr,
        m: usize,
        d: usize,
        n_streams: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.hc_read_rmsnorm(
            streams,
            hc_head_read,
            output_norm,
            h_final_out,
            0,
            m,
            d,
            n_streams,
            eps,
            stream,
        )
    }

    pub fn hc_head_read_rmsnorm_q8_1(
        &self,
        streams: CUdeviceptr,
        hc_head_read: CUdeviceptr,
        output_norm: CUdeviceptr,
        h_final_out: CUdeviceptr,
        h_final_q8_1: CUdeviceptr,
        m: usize,
        d: usize,
        n_streams: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.hc_read_rmsnorm(
            streams,
            hc_head_read,
            output_norm,
            h_final_out,
            h_final_q8_1,
            m,
            d,
            n_streams,
            eps,
            stream,
        )
    }

    pub fn hc_write_mix(
        &self,
        streams: CUdeviceptr,
        hc_mix: CUdeviceptr,
        hc_write: CUdeviceptr,
        u_in: CUdeviceptr,
        m: usize,
        d: usize,
        n_streams: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || d == 0 {
            return Ok(());
        }
        if n_streams == 0 || n_streams > 8 {
            return Err(format!("hc_write_mix n_streams must be in 1..=8, got {n_streams}"));
        }
        let total = m
            .checked_mul(d)
            .ok_or_else(|| "hc_write_mix element count overflow".to_string())?;
        let grid_x = div_ceil_u32(total, 256)?;
        let mut st_p = streams;
        let mut hm_p = hc_mix;
        let mut hw_p = hc_write;
        let mut u_p = u_in;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(d, "d")?;
        let mut ns_i = to_i32(n_streams, "n_streams")?;
        let mut params = [
            &mut st_p as *mut u64 as *mut c_void,
            &mut hm_p as *mut u64 as *mut c_void,
            &mut hw_p as *mut u64 as *mut c_void,
            &mut u_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_hc_write_mix ABI and n_streams is bounded in 1..=8.
        unsafe {
            self.hc_write_mix
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn add_inplace_f32(
        &self,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        n: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(n, 256)?;
        let mut d_p = dst;
        let mut s_p = src;
        let mut n_i = to_i32(n, "n")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_add_inplace_f32 ABI.
        unsafe {
            self.add_inplace_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn add2_f32(
        &self,
        a: CUdeviceptr,
        b: CUdeviceptr,
        out: CUdeviceptr,
        n: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(n, 256)?;
        let mut a_p = a;
        let mut b_p = b;
        let mut o_p = out;
        let mut n_i = to_i32(n, "n")?;
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_add2_f32 ABI.
        unsafe {
            self.add2_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn relu2_tanh16_f32(
        &self,
        x: CUdeviceptr,
        out: CUdeviceptr,
        n: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(n, 256)?;
        let mut x_p = x;
        let mut o_p = out;
        let mut n_i = to_i32(n, "n")?;
        let mut c_f = clamp;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_relu2_tanh16_f32 ABI.
        unsafe {
            self.relu2_tanh16_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn relu2_tanh16_to_f16(
        &self,
        x: CUdeviceptr,
        out_f16: CUdeviceptr,
        n: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(n, 1024)?;
        let mut x_p = x;
        let mut o_p = out_f16;
        let mut n_i = to_i32(n, "n")?;
        let mut c_f = clamp;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_relu2_tanh16_to_f16 ABI.
        unsafe {
            self.relu2_tanh16_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn relu2_tanh16_to_q8_1(
        &self,
        x: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        rows: usize,
        k: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if rows == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("relu2_tanh16_to_q8_1 requires k % 32 == 0, got {k}"));
        }
        let total_blks = rows
            .checked_mul(k / 32)
            .ok_or_else(|| "relu2_tanh16_to_q8_1 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 4)?;
        let mut x_p = x;
        let mut o_p = out_q8_1;
        let mut r_i = to_i32(rows, "rows")?;
        let mut k_i = to_i32(k, "k")?;
        let mut c_f = clamp;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_relu2_tanh16_to_q8_1 ABI and k % 32 == 0 is verified.
        unsafe {
            self.relu2_tanh16_to_q8_1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn quantize_q8_1(
        &self,
        x: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        rows: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if rows == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("quantize_q8_1 requires k % 32 == 0, got {k}"));
        }
        let total_blks = rows
            .checked_mul(k / 32)
            .ok_or_else(|| "quantize_q8_1 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 4)?;
        let mut x_p = x;
        let mut o_p = out_q8_1;
        let mut r_i = to_i32(rows, "rows")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_quantize_q8_1 ABI and k % 32 == 0 is verified.
        unsafe {
            self.quantize_q8_1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn f32_to_f16(
        &self,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        n_elems: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_elems == 0 {
            return Ok(());
        }
        let blocks = n_elems.saturating_add(1023) / 1024;
        let grid_x = u32::try_from(blocks)
            .map_err(|_| format!("f32_to_f16 grid dim {blocks} exceeds u32::MAX"))?;
        let mut s_p = src;
        let mut d_p = dst;
        let mut n_u = n_elems;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_f32_to_f16 ABI.
        unsafe {
            self.f32_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn f32_to_f16_split2(
        &self,
        src: CUdeviceptr,
        dst_hi: CUdeviceptr,
        dst_lo: CUdeviceptr,
        n_elems: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_elems == 0 {
            return Ok(());
        }
        let blocks = n_elems.saturating_add(1023) / 1024;
        let grid_x = u32::try_from(blocks)
            .map_err(|_| format!("f32_to_f16_split2 grid dim {blocks} exceeds u32::MAX"))?;
        let mut s_p = src;
        let mut dh_p = dst_hi;
        let mut dl_p = dst_lo;
        let mut n_u = n_elems;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut dh_p as *mut u64 as *mut c_void,
            &mut dl_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_f32_to_f16_split2 ABI.
        unsafe {
            self.f32_to_f16_split2
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gather_rows_f32(
        &self,
        src: CUdeviceptr,
        row_ids: CUdeviceptr,
        dst: CUdeviceptr,
        n_rows: usize,
        dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(dim, 256)?;
        let grid_y = to_u32_nonzero(n_rows, "n_rows")?;
        let mut s_p = src;
        let mut r_p = row_ids;
        let mut d_p = dst;
        let mut nr_i = to_i32(n_rows, "n_rows")?;
        let mut dm_i = to_i32(dim, "dim")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut r_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut nr_i as *mut i32 as *mut c_void,
            &mut dm_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gather_rows_f32 ABI.
        unsafe {
            self.gather_rows_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_bf16(
        &self,
        w_bf16: CUdeviceptr,
        x_f32: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m == 1 && n <= 256 {
            let mut w_p = w_bf16;
            let mut x_p = x_f32;
            let mut y_p = y_f32;
            let mut n_i = to_i32(n, "n")?;
            let mut k_i = to_i32(k, "k")?;
            let mut params = [
                &mut w_p as *mut u64 as *mut c_void,
                &mut x_p as *mut u64 as *mut c_void,
                &mut y_p as *mut u64 as *mut c_void,
                &mut n_i as *mut i32 as *mut c_void,
                &mut k_i as *mut i32 as *mut c_void,
            ];
            // SAFETY: Parameter types match k_nc_gemv_bf16_small_n_f32 ABI.
            return unsafe {
                self.gemv_bf16_small_n_f32.launch(
                    (to_u32_nonzero(n, "n")?, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let grid_y = div_ceil_u32(m, 8)?;
        if n <= 256 {
            let mut w_p = w_bf16;
            let mut x_p = x_f32;
            let mut y_p = y_f32;
            let mut m_i = to_i32(m, "m")?;
            let mut n_i = to_i32(n, "n")?;
            let mut k_i = to_i32(k, "k")?;
            let mut params = [
                &mut w_p as *mut u64 as *mut c_void,
                &mut x_p as *mut u64 as *mut c_void,
                &mut y_p as *mut u64 as *mut c_void,
                &mut m_i as *mut i32 as *mut c_void,
                &mut n_i as *mut i32 as *mut c_void,
                &mut k_i as *mut i32 as *mut c_void,
            ];
            // SAFETY: Parameter types match k_nc_gemv_bf16_small_n_batched_f32 ABI.
            return unsafe {
                self.gemv_bf16_small_n_batched_f32.launch(
                    (to_u32_nonzero(n, "n")?, grid_y, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let mut w_p = w_bf16;
        let mut x_p = x_f32;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gemv_bf16_f32 ABI.
        unsafe {
            self.gemv_bf16_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_bf16_relu2(
        &self,
        w_bf16: CUdeviceptr,
        x_f32: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_bf16;
        let mut x_p = x_f32;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut c_f = clamp;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gemv_bf16_relu2_f32 ABI.
        unsafe {
            self.gemv_bf16_relu2_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q8_0(
        &self,
        w_q8_0: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("gemv_q8_0 requires k % 32 == 0, got {k}"));
        }
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_q8_0;
        let mut x_p = x_q8_1;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        if n <= 256 {
            // SAFETY: Parameter types match k_nc_gemv_q8_0_small_n_q8_1 ABI and k % 32 == 0 is verified.
            return unsafe {
                self.gemv_q8_0_small_n_q8_1.launch(
                    (to_u32_nonzero(n, "n")?, grid_y, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let grid_x = div_ceil_u32(n, 8)?;
        // SAFETY: Parameter types match k_nc_gemv_q8_0_q8_1 ABI and k % 32 == 0 is verified.
        unsafe {
            self.gemv_q8_0_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q8_0_from_q8_1(
        &self,
        w_q8_0: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.gemv_q8_0(w_q8_0, x_q8_1, y_f32, m, n, k, stream)
    }

    pub fn gemv_q8_0_relu2(
        &self,
        w_q8_0: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("gemv_q8_0_relu2 requires k % 32 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_q8_0;
        let mut x_p = x_q8_1;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut c_f = clamp;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gemv_q8_0_relu2_q8_1 ABI and k % 32 == 0 is verified.
        unsafe {
            self.gemv_q8_0_relu2_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q8_0_relu2_from_q8_1(
        &self,
        w_q8_0: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.gemv_q8_0_relu2(w_q8_0, x_q8_1, y_f32, m, n, k, clamp, stream)
    }

    pub fn gemv_q4_k(
        &self,
        w_q4_k: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_q4_k requires k % 256 == 0, got {k}"));
        }
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_q4_k;
        let mut x_p = x_q8_1;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        if n <= 256 {
            // SAFETY: Parameter types match k_nc_gemv_q4_k_small_n_q8_1 ABI and k % 256 == 0 is verified.
            return unsafe {
                self.gemv_q4_k_small_n_q8_1.launch(
                    (to_u32_nonzero(n, "n")?, grid_y, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let grid_x = div_ceil_u32(n, 8)?;
        // SAFETY: Parameter types match k_nc_gemv_q4_k_q8_1 ABI and k % 256 == 0 is verified.
        unsafe {
            self.gemv_q4_k_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_from_q8_1(
        &self,
        w_q4_k: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.gemv_q4_k(w_q4_k, x_q8_1, y_f32, m, n, k, stream)
    }

    pub fn gemv_q4_k_relu2(
        &self,
        w_q4_k: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_q4_k_relu2 requires k % 256 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_q4_k;
        let mut x_p = x_q8_1;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut c_f = clamp;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gemv_q4_k_relu2_q8_1 ABI and k % 256 == 0 is verified.
        unsafe {
            self.gemv_q4_k_relu2_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_relu2_from_q8_1(
        &self,
        w_q4_k: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.gemv_q4_k_relu2(w_q4_k, x_q8_1, y_f32, m, n, k, clamp, stream)
    }

    pub fn lm_head_shortlist_q8_0(
        &self,
        w_q8_0: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        shortlist_n: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || shortlist_n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("lm_head_shortlist_q8_0 requires k % 32 == 0, got {k}"));
        }
        if vocab_full == 0 {
            return Err("lm_head_shortlist_q8_0 requires vocab_full > 0".to_string());
        }
        let grid_x = div_ceil_u32(shortlist_n, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_q8_0;
        let mut x_p = x_q8_1;
        let mut s_p = shortlist_ids;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut sn_i = to_i32(shortlist_n, "shortlist_n")?;
        let mut vf_i = to_i32(vocab_full, "vocab_full")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut sn_i as *mut i32 as *mut c_void,
            &mut vf_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_lm_head_shortlist_q8_0 ABI and k % 32 == 0 is verified.
        unsafe {
            self.lm_head_shortlist_q8_0
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn lm_head_shortlist_q4_k(
        &self,
        w_q4_k: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        shortlist_n: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || shortlist_n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("lm_head_shortlist_q4_k requires k % 256 == 0, got {k}"));
        }
        if vocab_full == 0 {
            return Err("lm_head_shortlist_q4_k requires vocab_full > 0".to_string());
        }
        let grid_x = div_ceil_u32(shortlist_n, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_q4_k;
        let mut x_p = x_q8_1;
        let mut s_p = shortlist_ids;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut sn_i = to_i32(shortlist_n, "shortlist_n")?;
        let mut vf_i = to_i32(vocab_full, "vocab_full")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut sn_i as *mut i32 as *mut c_void,
            &mut vf_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_lm_head_shortlist_q4_k ABI and k % 256 == 0 is verified.
        unsafe {
            self.lm_head_shortlist_q4_k
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn lm_head_shortlist_bf16(
        &self,
        w_bf16: CUdeviceptr,
        x_f32: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        shortlist_n: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || shortlist_n == 0 || k == 0 {
            return Ok(());
        }
        if vocab_full == 0 {
            return Err("lm_head_shortlist_bf16 requires vocab_full > 0".to_string());
        }
        let grid_x = div_ceil_u32(shortlist_n, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_bf16;
        let mut x_p = x_f32;
        let mut s_p = shortlist_ids;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut sn_i = to_i32(shortlist_n, "shortlist_n")?;
        let mut vf_i = to_i32(vocab_full, "vocab_full")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut sn_i as *mut i32 as *mut c_void,
            &mut vf_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_lm_head_shortlist_bf16 ABI.
        unsafe {
            self.lm_head_shortlist_bf16
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn lm_head_shortlist_f32(
        &self,
        w_f32: CUdeviceptr,
        x_f32: CUdeviceptr,
        shortlist_ids: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        shortlist_n: usize,
        vocab_full: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || shortlist_n == 0 || k == 0 {
            return Ok(());
        }
        if vocab_full == 0 {
            return Err("lm_head_shortlist_f32 requires vocab_full > 0".to_string());
        }
        let grid_x = div_ceil_u32(shortlist_n, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_f32;
        let mut x_p = x_f32;
        let mut s_p = shortlist_ids;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut sn_i = to_i32(shortlist_n, "shortlist_n")?;
        let mut vf_i = to_i32(vocab_full, "vocab_full")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut sn_i as *mut i32 as *mut c_void,
            &mut vf_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_lm_head_shortlist_f32 ABI.
        unsafe {
            self.lm_head_shortlist_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_f32(
        &self,
        w_f32: CUdeviceptr,
        x_f32: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m == 1 && n <= 256 {
            let mut w_p = w_f32;
            let mut x_p = x_f32;
            let mut y_p = y_f32;
            let mut n_i = to_i32(n, "n")?;
            let mut k_i = to_i32(k, "k")?;
            let mut params = [
                &mut w_p as *mut u64 as *mut c_void,
                &mut x_p as *mut u64 as *mut c_void,
                &mut y_p as *mut u64 as *mut c_void,
                &mut n_i as *mut i32 as *mut c_void,
                &mut k_i as *mut i32 as *mut c_void,
            ];
            // SAFETY: Parameter types match k_nc_gemv_f32_small_n_f32 ABI.
            return unsafe {
                self.gemv_f32_small_n_f32.launch(
                    (to_u32_nonzero(n, "n")?, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let grid_y = div_ceil_u32(m, 8)?;
        if n <= 256 {
            let mut w_p = w_f32;
            let mut x_p = x_f32;
            let mut y_p = y_f32;
            let mut m_i = to_i32(m, "m")?;
            let mut n_i = to_i32(n, "n")?;
            let mut k_i = to_i32(k, "k")?;
            let mut params = [
                &mut w_p as *mut u64 as *mut c_void,
                &mut x_p as *mut u64 as *mut c_void,
                &mut y_p as *mut u64 as *mut c_void,
                &mut m_i as *mut i32 as *mut c_void,
                &mut n_i as *mut i32 as *mut c_void,
                &mut k_i as *mut i32 as *mut c_void,
            ];
            // SAFETY: Parameter types match k_nc_gemv_f32_small_n_batched_f32 ABI.
            return unsafe {
                self.gemv_f32_small_n_batched_f32.launch(
                    (to_u32_nonzero(n, "n")?, grid_y, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let mut w_p = w_f32;
        let mut x_p = x_f32;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gemv_f32_f32 ABI.
        unsafe {
            self.gemv_f32_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn bf16_to_f16(
        &self,
        src_bf16: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n_elems: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_elems == 0 {
            return Ok(());
        }
        let blocks = n_elems.saturating_add(2047) / 2048;
        let grid_x = u32::try_from(blocks)
            .map_err(|_| format!("bf16_to_f16 grid dim {blocks} exceeds u32::MAX"))?;
        let mut s_p = src_bf16;
        let mut d_p = dst_f16;
        let mut n_u = n_elems;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_bf16_to_f16 ABI.
        unsafe {
            self.bf16_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn q8_0_to_f16(
        &self,
        src_q8_0: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("q8_0_to_f16 requires k % 32 == 0, got {k}"));
        }
        let total_blks = n
            .checked_mul(k / 32)
            .ok_or_else(|| "q8_0_to_f16 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 32)?;
        let mut s_p = src_q8_0;
        let mut d_p = dst_f16;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_q8_0_to_f16 ABI and k % 32 == 0 is verified.
        unsafe {
            self.q8_0_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn q4_k_to_f16(
        &self,
        src_q4_k: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("q4_k_to_f16 requires k % 256 == 0, got {k}"));
        }
        let total_blks = n
            .checked_mul(k / 256)
            .ok_or_else(|| "q4_k_to_f16 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 8)?;
        let mut s_p = src_q4_k;
        let mut d_p = dst_f16;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dequant_q4_k_f16 ABI and k % 256 == 0 is verified.
        unsafe {
            self.dequant_q4_k_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_bf16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_bf16: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_bf16_tc w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            let w_off = row0
                .checked_mul(k)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| "gemm_bf16_tc weight offset overflow".to_string())?;
            let elems = tn
                .checked_mul(k)
                .ok_or_else(|| "gemm_bf16_tc tile elems overflow".to_string())?;
            self.bf16_to_f16(w_bf16 + w_off as u64, w_f16_stage, elems as u64, stream)?;
            if tn == n {
                cublas.gemm_f16_tn_f32(w_f16_stage, x_f16, y_f32, m, n, k, stream)?;
            } else {
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    tn,
                    m,
                    k,
                    1.0,
                    w_f16_stage,
                    k,
                    0,
                    x_f16,
                    k,
                    0,
                    0.0,
                    y_f32 + (row0 * 4) as u64,
                    CUDA_R_32F,
                    n,
                    0,
                    1,
                    stream,
                )?;
            }
            row0 += tn;
        }
        Ok(())
    }

    pub fn gemm_bf16_tc_split2_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_bf16: CUdeviceptr,
        x_f16_hi: CUdeviceptr,
        x_f16_lo: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_bf16_tc_split2 w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            let w_off = row0
                .checked_mul(k)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| "gemm_bf16_tc_split2 weight offset overflow".to_string())?;
            let elems = tn
                .checked_mul(k)
                .ok_or_else(|| "gemm_bf16_tc_split2 tile elems overflow".to_string())?;
            self.bf16_to_f16(w_bf16 + w_off as u64, w_f16_stage, elems as u64, stream)?;
            let y_tile = y_f32 + (row0 * 4) as u64;
            cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                tn,
                m,
                k,
                8.0,
                w_f16_stage,
                k,
                0,
                x_f16_hi,
                k,
                0,
                0.0,
                y_tile,
                CUDA_R_32F,
                n,
                0,
                1,
                stream,
            )?;
            cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                tn,
                m,
                k,
                8.0 / 2048.0,
                w_f16_stage,
                k,
                0,
                x_f16_lo,
                k,
                0,
                1.0,
                y_tile,
                CUDA_R_32F,
                n,
                0,
                1,
                stream,
            )?;
            row0 += tn;
        }
        Ok(())
    }

    pub fn gemm_bf16_tc(
        &self,
        cublas: &CublasHandle,
        w_bf16: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| "gemm_bf16_tc x_elems overflow".to_string())?;
        let x_lo_reserve = x_elems.saturating_add(7) & !7usize;
        let max_x_lo = w_stage_elems / 2;
        let raw_m_step = if x_lo_reserve <= max_x_lo && w_stage_elems >= x_lo_reserve.saturating_add(k) {
            m
        } else {
            (max_x_lo / k).min(m)
        };
        let m_step = if raw_m_step >= 16 && raw_m_step < m {
            raw_m_step & !15usize
        } else {
            raw_m_step
        };
        if m_step > 0 {
            let mut m0 = 0usize;
            while m0 < m {
                let mc = m_step.min(m - m0);
                let sub_x_elems = mc
                    .checked_mul(k)
                    .ok_or_else(|| "gemm_bf16_tc sub_x_elems overflow".to_string())?;
                let sub_reserve = sub_x_elems.saturating_add(7) & !7usize;
                if w_stage_elems < sub_reserve.saturating_add(k) {
                    return self.gemv_bf16(w_bf16, x_f32, y_f32, m, n, k, stream);
                }
                let w_sub_elems = (w_stage_elems - sub_reserve) & !7usize;
                if w_sub_elems < k {
                    return self.gemv_bf16(w_bf16, x_f32, y_f32, m, n, k, stream);
                }
                let x_lo_ptr = w_f16_stage + (w_sub_elems * 2) as u64;
                let x_off = m0
                    .checked_mul(k)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| "gemm_bf16_tc x offset overflow".to_string())?;
                let y_off = m0
                    .checked_mul(n)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| "gemm_bf16_tc y offset overflow".to_string())?;
                self.f32_to_f16_split2(
                    x_f32 + x_off as u64,
                    x_f16_stage,
                    x_lo_ptr,
                    sub_x_elems as u64,
                    stream,
                )?;
                self.gemm_bf16_tc_split2_from_f16_x(
                    cublas,
                    w_bf16,
                    x_f16_stage,
                    x_lo_ptr,
                    w_f16_stage,
                    y_f32 + y_off as u64,
                    mc,
                    n,
                    k,
                    w_sub_elems,
                    stream,
                )?;
                m0 += mc;
            }
            return Ok(());
        }
        self.gemv_bf16(w_bf16, x_f32, y_f32, m, n, k, stream)
    }

    pub fn gemm_bf16_relu2_tc(
        &self,
        cublas: &CublasHandle,
        w_bf16: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.gemm_bf16_tc(
            cublas,
            w_bf16,
            x_f32,
            x_f16_stage,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )?;
        let y_elems = m
            .checked_mul(n)
            .ok_or_else(|| "gemm_bf16_relu2_tc y_elems overflow".to_string())?;
        self.relu2_tanh16_f32(y_f32, y_f32, y_elems, clamp, stream)
    }

    pub fn gemm_q8_0_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_q8_0: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("gemm_q8_0_tc requires k % 32 == 0, got {k}"));
        }
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_q8_0_tc w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let row_bytes = (k / 32).saturating_mul(NC_Q8_0_BLOCK_BYTES);
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            let w_off = row0
                .checked_mul(row_bytes)
                .ok_or_else(|| "gemm_q8_0_tc weight offset overflow".to_string())?;
            self.q8_0_to_f16(w_q8_0 + w_off as u64, w_f16_stage, tn, k, stream)?;
            if tn == n {
                cublas.gemm_f16_tn_f32(w_f16_stage, x_f16, y_f32, m, n, k, stream)?;
            } else {
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    tn,
                    m,
                    k,
                    1.0,
                    w_f16_stage,
                    k,
                    0,
                    x_f16,
                    k,
                    0,
                    0.0,
                    y_f32 + (row0 * 4) as u64,
                    CUDA_R_32F,
                    n,
                    0,
                    1,
                    stream,
                )?;
            }
            row0 += tn;
        }
        Ok(())
    }

    pub fn gemm_q8_0_tc_split2_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_q8_0: CUdeviceptr,
        x_f16_hi: CUdeviceptr,
        x_f16_lo: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("gemm_q8_0_tc_split2 requires k % 32 == 0, got {k}"));
        }
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_q8_0_tc_split2 w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let row_bytes = (k / 32).saturating_mul(NC_Q8_0_BLOCK_BYTES);
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            let w_off = row0
                .checked_mul(row_bytes)
                .ok_or_else(|| "gemm_q8_0_tc_split2 weight offset overflow".to_string())?;
            self.q8_0_to_f16(w_q8_0 + w_off as u64, w_f16_stage, tn, k, stream)?;
            let y_tile = y_f32 + (row0 * 4) as u64;
            cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                tn,
                m,
                k,
                8.0,
                w_f16_stage,
                k,
                0,
                x_f16_hi,
                k,
                0,
                0.0,
                y_tile,
                CUDA_R_32F,
                n,
                0,
                1,
                stream,
            )?;
            cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                tn,
                m,
                k,
                8.0 / 2048.0,
                w_f16_stage,
                k,
                0,
                x_f16_lo,
                k,
                0,
                1.0,
                y_tile,
                CUDA_R_32F,
                n,
                0,
                1,
                stream,
            )?;
            row0 += tn;
        }
        Ok(())
    }

    pub fn gemm_q8_0_tc(
        &self,
        cublas: &CublasHandle,
        w_q8_0: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| "gemm_q8_0_tc x_elems overflow".to_string())?;
        let x_lo_reserve = x_elems.saturating_add(7) & !7usize;
        let max_x_lo = w_stage_elems / 2;
        let raw_m_step = if x_lo_reserve <= max_x_lo && w_stage_elems >= x_lo_reserve.saturating_add(k) {
            m
        } else {
            (max_x_lo / k).min(m)
        };
        let m_step = if raw_m_step >= 16 && raw_m_step < m {
            raw_m_step & !15usize
        } else {
            raw_m_step
        };
        if m_step > 0 {
            let mut m0 = 0usize;
            let mut can_split2 = true;
            while m0 < m {
                let mc = m_step.min(m - m0);
                let sub_x_elems = mc
                    .checked_mul(k)
                    .ok_or_else(|| "gemm_q8_0_tc sub_x_elems overflow".to_string())?;
                let sub_reserve = sub_x_elems.saturating_add(7) & !7usize;
                if w_stage_elems < sub_reserve.saturating_add(k) {
                    can_split2 = false;
                    break;
                }
                let w_sub_elems = (w_stage_elems - sub_reserve) & !7usize;
                if w_sub_elems < k {
                    can_split2 = false;
                    break;
                }
                let x_lo_ptr = w_f16_stage + (w_sub_elems * 2) as u64;
                let x_off = m0
                    .checked_mul(k)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| "gemm_q8_0_tc x offset overflow".to_string())?;
                let y_off = m0
                    .checked_mul(n)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| "gemm_q8_0_tc y offset overflow".to_string())?;
                self.f32_to_f16_split2(
                    x_f32 + x_off as u64,
                    x_f16_stage,
                    x_lo_ptr,
                    sub_x_elems as u64,
                    stream,
                )?;
                self.gemm_q8_0_tc_split2_from_f16_x(
                    cublas,
                    w_q8_0,
                    x_f16_stage,
                    x_lo_ptr,
                    w_f16_stage,
                    y_f32 + y_off as u64,
                    mc,
                    n,
                    k,
                    w_sub_elems,
                    stream,
                )?;
                m0 += mc;
            }
            if can_split2 {
                return Ok(());
            }
        }
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        self.gemm_q8_0_tc_from_f16_x(
            cublas,
            w_q8_0,
            x_f16_stage,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )
    }

    pub fn gemm_q8_0_relu2_tc(
        &self,
        cublas: &CublasHandle,
        w_q8_0: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.gemm_q8_0_tc(
            cublas,
            w_q8_0,
            x_f32,
            x_f16_stage,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )?;
        let y_elems = m
            .checked_mul(n)
            .ok_or_else(|| "gemm_q8_0_relu2_tc y_elems overflow".to_string())?;
        self.relu2_tanh16_f32(y_f32, y_f32, y_elems, clamp, stream)
    }

    pub fn gemm_q8_0_tc_1pass_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_q8_0: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.gemm_q8_0_tc_from_f16_x(
            cublas,
            w_q8_0,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )
    }

    pub fn gemm_q8_0_tc_1pass(
        &self,
        cublas: &CublasHandle,
        w_q8_0: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| "gemm_q8_0_tc_1pass x_elems overflow".to_string())?;
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        self.gemm_q8_0_tc_from_f16_x(
            cublas,
            w_q8_0,
            x_f16_stage,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )
    }

    pub fn gemm_q8_0_relu2_tc_1pass(
        &self,
        cublas: &CublasHandle,
        w_q8_0: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.gemm_q8_0_tc_1pass(
            cublas,
            w_q8_0,
            x_f32,
            x_f16_stage,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )?;
        let y_elems = m
            .checked_mul(n)
            .ok_or_else(|| "gemm_q8_0_relu2_tc_1pass y_elems overflow".to_string())?;
        self.relu2_tanh16_f32(y_f32, y_f32, y_elems, clamp, stream)
    }

    pub fn gemm_q4_k_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_q4_k: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemm_q4_k_tc requires k % 256 == 0, got {k}"));
        }
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_q4_k_tc w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let row_bytes = (k / 256).saturating_mul(NC_Q4_K_BLOCK_BYTES);
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            let w_off = row0
                .checked_mul(row_bytes)
                .ok_or_else(|| "gemm_q4_k_tc weight offset overflow".to_string())?;
            self.q4_k_to_f16(w_q4_k + w_off as u64, w_f16_stage, tn, k, stream)?;
            if tn == n {
                cublas.gemm_f16_tn_f32(w_f16_stage, x_f16, y_f32, m, n, k, stream)?;
            } else {
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    tn,
                    m,
                    k,
                    1.0,
                    w_f16_stage,
                    k,
                    0,
                    x_f16,
                    k,
                    0,
                    0.0,
                    y_f32 + (row0 * 4) as u64,
                    CUDA_R_32F,
                    n,
                    0,
                    1,
                    stream,
                )?;
            }
            row0 += tn;
        }
        Ok(())
    }

    pub fn gemm_q4_k_tc_split2_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_q4_k: CUdeviceptr,
        x_f16_hi: CUdeviceptr,
        x_f16_lo: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemm_q4_k_tc_split2 requires k % 256 == 0, got {k}"));
        }
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_q4_k_tc_split2 w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let row_bytes = (k / 256).saturating_mul(NC_Q4_K_BLOCK_BYTES);
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            let w_off = row0
                .checked_mul(row_bytes)
                .ok_or_else(|| "gemm_q4_k_tc_split2 weight offset overflow".to_string())?;
            self.q4_k_to_f16(w_q4_k + w_off as u64, w_f16_stage, tn, k, stream)?;
            let y_tile = y_f32 + (row0 * 4) as u64;
            cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                tn,
                m,
                k,
                8.0,
                w_f16_stage,
                k,
                0,
                x_f16_hi,
                k,
                0,
                0.0,
                y_tile,
                CUDA_R_32F,
                n,
                0,
                1,
                stream,
            )?;
            cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                tn,
                m,
                k,
                8.0 / 2048.0,
                w_f16_stage,
                k,
                0,
                x_f16_lo,
                k,
                0,
                1.0,
                y_tile,
                CUDA_R_32F,
                n,
                0,
                1,
                stream,
            )?;
            row0 += tn;
        }
        Ok(())
    }

    pub fn gemm_q4_k_tc(
        &self,
        cublas: &CublasHandle,
        w_q4_k: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| "gemm_q4_k_tc x_elems overflow".to_string())?;
        let x_lo_reserve = x_elems.saturating_add(7) & !7usize;
        let max_x_lo = w_stage_elems / 2;
        let raw_m_step = if x_lo_reserve <= max_x_lo && w_stage_elems >= x_lo_reserve.saturating_add(k) {
            m
        } else {
            (max_x_lo / k).min(m)
        };
        let m_step = if raw_m_step >= 16 && raw_m_step < m {
            raw_m_step & !15usize
        } else {
            raw_m_step
        };
        if m_step > 0 {
            let mut m0 = 0usize;
            let mut can_split2 = true;
            while m0 < m {
                let mc = m_step.min(m - m0);
                let sub_x_elems = mc
                    .checked_mul(k)
                    .ok_or_else(|| "gemm_q4_k_tc sub_x_elems overflow".to_string())?;
                let sub_reserve = sub_x_elems.saturating_add(7) & !7usize;
                if w_stage_elems < sub_reserve.saturating_add(k) {
                    can_split2 = false;
                    break;
                }
                let w_sub_elems = (w_stage_elems - sub_reserve) & !7usize;
                if w_sub_elems < k {
                    can_split2 = false;
                    break;
                }
                let x_lo_ptr = w_f16_stage + (w_sub_elems * 2) as u64;
                let x_off = m0
                    .checked_mul(k)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| "gemm_q4_k_tc x offset overflow".to_string())?;
                let y_off = m0
                    .checked_mul(n)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| "gemm_q4_k_tc y offset overflow".to_string())?;
                self.f32_to_f16_split2(
                    x_f32 + x_off as u64,
                    x_f16_stage,
                    x_lo_ptr,
                    sub_x_elems as u64,
                    stream,
                )?;
                self.gemm_q4_k_tc_split2_from_f16_x(
                    cublas,
                    w_q4_k,
                    x_f16_stage,
                    x_lo_ptr,
                    w_f16_stage,
                    y_f32 + y_off as u64,
                    mc,
                    n,
                    k,
                    w_sub_elems,
                    stream,
                )?;
                m0 += mc;
            }
            if can_split2 {
                return Ok(());
            }
        }
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        self.gemm_q4_k_tc_from_f16_x(
            cublas,
            w_q4_k,
            x_f16_stage,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )
    }

    pub fn gemm_q4_k_relu2_tc(
        &self,
        cublas: &CublasHandle,
        w_q4_k: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.gemm_q4_k_tc(
            cublas,
            w_q4_k,
            x_f32,
            x_f16_stage,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )?;
        let y_elems = m
            .checked_mul(n)
            .ok_or_else(|| "gemm_q4_k_relu2_tc y_elems overflow".to_string())?;
        self.relu2_tanh16_f32(y_f32, y_f32, y_elems, clamp, stream)
    }

    pub fn gemm_q4_k_tc_1pass_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_q4_k: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.gemm_q4_k_tc_from_f16_x(
            cublas,
            w_q4_k,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )
    }

    pub fn gemm_q4_k_tc_1pass(
        &self,
        cublas: &CublasHandle,
        w_q4_k: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| "gemm_q4_k_tc_1pass x_elems overflow".to_string())?;
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        self.gemm_q4_k_tc_from_f16_x(
            cublas,
            w_q4_k,
            x_f16_stage,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )
    }

    pub fn gemm_q4_k_relu2_tc_1pass(
        &self,
        cublas: &CublasHandle,
        w_q4_k: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        clamp: f32,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.gemm_q4_k_tc_1pass(
            cublas,
            w_q4_k,
            x_f32,
            x_f16_stage,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            w_stage_elems,
            stream,
        )?;
        let y_elems = m
            .checked_mul(n)
            .ok_or_else(|| "gemm_q4_k_relu2_tc_1pass y_elems overflow".to_string())?;
        self.relu2_tanh16_f32(y_f32, y_f32, y_elems, clamp, stream)
    }

    pub fn gemm_f32_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_f32: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let raw_tile = (w_stage_elems / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_f32_tc w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            let w_off = row0
                .checked_mul(k)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "gemm_f32_tc weight offset overflow".to_string())?;
            let elems = tn
                .checked_mul(k)
                .ok_or_else(|| "gemm_f32_tc tile elems overflow".to_string())?;
            self.f32_to_f16(w_f32 + w_off as u64, w_f16_stage, elems as u64, stream)?;
            if tn == n {
                cublas.gemm_f16_tn_f32(w_f16_stage, x_f16, y_f32, m, n, k, stream)?;
            } else {
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    tn,
                    m,
                    k,
                    1.0,
                    w_f16_stage,
                    k,
                    0,
                    x_f16,
                    k,
                    0,
                    0.0,
                    y_f32 + (row0 * 4) as u64,
                    CUDA_R_32F,
                    n,
                    0,
                    1,
                    stream,
                )?;
            }
            row0 += tn;
        }
        Ok(())
    }

    pub fn gemm_f32_tc(
        &self,
        _cublas: &CublasHandle,
        w_f32: CUdeviceptr,
        x_f32: CUdeviceptr,
        _x_f16_stage: CUdeviceptr,
        _w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        _w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.gemv_f32(w_f32, x_f32, y_f32, m, n, k, stream)
    }

    pub fn gdp_conv1d_silu(
        &self,
        q_raw: CUdeviceptr,
        k_raw: CUdeviceptr,
        v_raw: CUdeviceptr,
        conv_w: CUdeviceptr,
        conv_state: CUdeviceptr,
        qkv_out: CUdeviceptr,
        slot_ids: CUdeviceptr,
        n_seqs: usize,
        tokens_per_seq: usize,
        q_dim: usize,
        k_dim: usize,
        v_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_seqs == 0 || tokens_per_seq == 0 {
            return Ok(());
        }
        let conv_ch = q_dim
            .checked_add(k_dim)
            .and_then(|v| v.checked_add(v_dim))
            .ok_or_else(|| "gdp_conv1d_silu conv_ch overflow".to_string())?;
        if conv_ch == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(conv_ch, 256)?;
        let grid_y = to_u32_nonzero(n_seqs, "n_seqs")?;
        let mut q_p = q_raw;
        let mut k_p = k_raw;
        let mut v_p = v_raw;
        let mut w_p = conv_w;
        let mut st_p = conv_state;
        let mut o_p = qkv_out;
        let mut sl_p = slot_ids;
        let mut ns_i = to_i32(n_seqs, "n_seqs")?;
        let mut ts_i = to_i32(tokens_per_seq, "tokens_per_seq")?;
        let mut qd_i = to_i32(q_dim, "q_dim")?;
        let mut kd_i = to_i32(k_dim, "k_dim")?;
        let mut vd_i = to_i32(v_dim, "v_dim")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut st_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut sl_p as *mut u64 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut ts_i as *mut i32 as *mut c_void,
            &mut qd_i as *mut i32 as *mut c_void,
            &mut kd_i as *mut i32 as *mut c_void,
            &mut vd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gdp_conv1d_silu ABI.
        unsafe {
            self.gdp_conv1d_silu
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gdp_step_fused(
        &self,
        qkv_mixed: CUdeviceptr,
        alpha_raw: CUdeviceptr,
        beta_raw: CUdeviceptr,
        dt_bias: CUdeviceptr,
        ssm_a: CUdeviceptr,
        gate_raw: CUdeviceptr,
        ssm_norm: CUdeviceptr,
        s_state: CUdeviceptr,
        out: CUdeviceptr,
        slot_ids: CUdeviceptr,
        n_seqs: usize,
        tokens_per_seq: usize,
        n_heads: usize,
        dk: usize,
        dv: usize,
        r_steps: usize,
        decay_min: f32,
        l2_eps: f32,
        rms_eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_seqs == 0 || tokens_per_seq == 0 || n_heads == 0 {
            return Ok(());
        }
        if dk == 0 || dk > 128 || dv == 0 || dv > 64 || r_steps == 0 || r_steps > 4 {
            return Err(format!(
                "gdp_step_fused unsupported dims dk={dk} (1..=128) dv={dv} (1..=64) r={r_steps} (1..=4)"
            ));
        }
        let grid_x = to_u32_nonzero(n_heads, "n_heads")?;
        let grid_y = to_u32_nonzero(n_seqs, "n_seqs")?;
        let mut qkv_p = qkv_mixed;
        let mut a_p = alpha_raw;
        let mut b_p = beta_raw;
        let mut dt_p = dt_bias;
        let mut sa_p = ssm_a;
        let mut g_p = gate_raw;
        let mut sn_p = ssm_norm;
        let mut st_p = s_state;
        let mut o_p = out;
        let mut sl_p = slot_ids;
        let mut ns_i = to_i32(n_seqs, "n_seqs")?;
        let mut ts_i = to_i32(tokens_per_seq, "tokens_per_seq")?;
        let mut h_i = to_i32(n_heads, "n_heads")?;
        let mut dm_f = decay_min;
        let mut l2_f = l2_eps;
        let mut rms_f = rms_eps;

        if dk == 128 && dv == 64 && r_steps == 3 {
            let mut params = [
                &mut qkv_p as *mut u64 as *mut c_void,
                &mut a_p as *mut u64 as *mut c_void,
                &mut b_p as *mut u64 as *mut c_void,
                &mut dt_p as *mut u64 as *mut c_void,
                &mut sa_p as *mut u64 as *mut c_void,
                &mut g_p as *mut u64 as *mut c_void,
                &mut sn_p as *mut u64 as *mut c_void,
                &mut st_p as *mut u64 as *mut c_void,
                &mut o_p as *mut u64 as *mut c_void,
                &mut sl_p as *mut u64 as *mut c_void,
                &mut ns_i as *mut i32 as *mut c_void,
                &mut ts_i as *mut i32 as *mut c_void,
                &mut h_i as *mut i32 as *mut c_void,
                &mut dm_f as *mut f32 as *mut c_void,
                &mut l2_f as *mut f32 as *mut c_void,
                &mut rms_f as *mut f32 as *mut c_void,
            ];
            // SAFETY: Parameter types match k_nc_gdp_step_fused ABI with verified dk=128, dv=64, r=3.
            return unsafe {
                self.gdp_step_fused
                    .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        let mut dk_i = to_i32(dk, "dk")?;
        let mut dv_i = to_i32(dv, "dv")?;
        let mut r_i = to_i32(r_steps, "r_steps")?;
        let mut inv_dv_f = 1.0f32 / (dv as f32);
        let mut params = [
            &mut qkv_p as *mut u64 as *mut c_void,
            &mut a_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut dt_p as *mut u64 as *mut c_void,
            &mut sa_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut sn_p as *mut u64 as *mut c_void,
            &mut st_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut sl_p as *mut u64 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut ts_i as *mut i32 as *mut c_void,
            &mut h_i as *mut i32 as *mut c_void,
            &mut dk_i as *mut i32 as *mut c_void,
            &mut dv_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut dm_f as *mut f32 as *mut c_void,
            &mut l2_f as *mut f32 as *mut c_void,
            &mut rms_f as *mut f32 as *mut c_void,
            &mut inv_dv_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gdp_step_generic ABI and dk/dv/r bounds are checked above.
        unsafe {
            self.gdp_step_generic
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn copy_f32_bulk(
        &self,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        n_elems: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_elems == 0 {
            return Ok(());
        }
        let blocks = n_elems.saturating_add(1023) / 1024;
        let grid_x = u32::try_from(blocks)
            .map_err(|_| format!("copy_f32_bulk grid dim {blocks} exceeds u32::MAX"))?;
        let mut s_p = src;
        let mut d_p = dst;
        let mut n_u = n_elems;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_copy_f32_bulk ABI.
        unsafe {
            self.copy_f32_bulk
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gdp_checkpoint_layers(
        &self,
        src_ptrs: CUdeviceptr,
        dst_ptrs: CUdeviceptr,
        n_layers: usize,
        elems_per_layer: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_layers == 0 || elems_per_layer == 0 {
            return Ok(());
        }
        let blocks_x = elems_per_layer.saturating_add(1023) / 1024;
        let grid_x = u32::try_from(blocks_x)
            .map_err(|_| format!("gdp_checkpoint_layers grid_x {blocks_x} exceeds u32::MAX"))?;
        let grid_y = to_u32_nonzero(n_layers, "n_layers")?;
        let mut sp = src_ptrs;
        let mut dp = dst_ptrs;
        let mut nl_i = to_i32(n_layers, "n_layers")?;
        let mut el_u = elems_per_layer;
        let mut params = [
            &mut sp as *mut u64 as *mut c_void,
            &mut dp as *mut u64 as *mut c_void,
            &mut nl_i as *mut i32 as *mut c_void,
            &mut el_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gdp_checkpoint_layers ABI.
        unsafe {
            self.gdp_checkpoint_layers
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gdp_conv1d_silu_ragged(
        &self,
        q_raw: CUdeviceptr,
        k_raw: CUdeviceptr,
        v_raw: CUdeviceptr,
        conv_w: CUdeviceptr,
        conv_state_ptrs: CUdeviceptr,
        qkv_out: CUdeviceptr,
        tok_offsets: CUdeviceptr,
        tok_counts: CUdeviceptr,
        snap_conv_ptrs: CUdeviceptr,
        n_seqs: usize,
        n_snaps: usize,
        q_dim: usize,
        k_dim: usize,
        v_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_seqs == 0 {
            return Ok(());
        }
        let conv_ch = q_dim
            .checked_add(k_dim)
            .and_then(|v| v.checked_add(v_dim))
            .ok_or_else(|| "gdp_conv1d_silu_ragged conv_ch overflow".to_string())?;
        if conv_ch == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(conv_ch, 256)?;
        let grid_y = to_u32_nonzero(n_seqs, "n_seqs")?;
        let mut q_p = q_raw;
        let mut k_p = k_raw;
        let mut v_p = v_raw;
        let mut w_p = conv_w;
        let mut st_p = conv_state_ptrs;
        let mut o_p = qkv_out;
        let mut to_p = tok_offsets;
        let mut tc_p = tok_counts;
        let mut sn_p = snap_conv_ptrs;
        let mut ns_i = to_i32(n_seqs, "n_seqs")?;
        let mut np_i = to_i32(n_snaps, "n_snaps")?;
        let mut qd_i = to_i32(q_dim, "q_dim")?;
        let mut kd_i = to_i32(k_dim, "k_dim")?;
        let mut vd_i = to_i32(v_dim, "v_dim")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut st_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut to_p as *mut u64 as *mut c_void,
            &mut tc_p as *mut u64 as *mut c_void,
            &mut sn_p as *mut u64 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut qd_i as *mut i32 as *mut c_void,
            &mut kd_i as *mut i32 as *mut c_void,
            &mut vd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gdp_conv1d_silu_ragged ABI.
        unsafe {
            self.gdp_conv1d_silu_ragged
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gdp_step_fused_ragged(
        &self,
        qkv_mixed: CUdeviceptr,
        alpha_raw: CUdeviceptr,
        beta_raw: CUdeviceptr,
        dt_bias: CUdeviceptr,
        ssm_a: CUdeviceptr,
        gate_raw: CUdeviceptr,
        ssm_norm: CUdeviceptr,
        s_state_ptrs: CUdeviceptr,
        out: CUdeviceptr,
        tok_offsets: CUdeviceptr,
        tok_counts: CUdeviceptr,
        snap_s_ptrs: CUdeviceptr,
        n_seqs: usize,
        n_snaps: usize,
        n_heads: usize,
        dk: usize,
        dv: usize,
        r_steps: usize,
        decay_min: f32,
        l2_eps: f32,
        rms_eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_seqs == 0 || n_heads == 0 {
            return Ok(());
        }
        if dk == 0 || dk > 128 || dv == 0 || dv > 64 || r_steps == 0 || r_steps > 4 {
            return Err(format!(
                "gdp_step_fused_ragged unsupported dims dk={dk} (1..=128) dv={dv} (1..=64) r={r_steps} (1..=4)"
            ));
        }
        let grid_x = to_u32_nonzero(n_heads, "n_heads")?;
        let grid_y = to_u32_nonzero(n_seqs, "n_seqs")?;
        let mut qkv_p = qkv_mixed;
        let mut a_p = alpha_raw;
        let mut b_p = beta_raw;
        let mut dt_p = dt_bias;
        let mut sa_p = ssm_a;
        let mut g_p = gate_raw;
        let mut sn_p = ssm_norm;
        let mut st_p = s_state_ptrs;
        let mut o_p = out;
        let mut to_p = tok_offsets;
        let mut tc_p = tok_counts;
        let mut sp_p = snap_s_ptrs;
        let mut ns_i = to_i32(n_seqs, "n_seqs")?;
        let mut np_i = to_i32(n_snaps, "n_snaps")?;
        let mut h_i = to_i32(n_heads, "n_heads")?;
        let mut dm_f = decay_min;
        let mut l2_f = l2_eps;
        let mut rms_f = rms_eps;

        if dk == 128 && dv == 64 && r_steps == 3 {
            let mut params = [
                &mut qkv_p as *mut u64 as *mut c_void,
                &mut a_p as *mut u64 as *mut c_void,
                &mut b_p as *mut u64 as *mut c_void,
                &mut dt_p as *mut u64 as *mut c_void,
                &mut sa_p as *mut u64 as *mut c_void,
                &mut g_p as *mut u64 as *mut c_void,
                &mut sn_p as *mut u64 as *mut c_void,
                &mut st_p as *mut u64 as *mut c_void,
                &mut o_p as *mut u64 as *mut c_void,
                &mut to_p as *mut u64 as *mut c_void,
                &mut tc_p as *mut u64 as *mut c_void,
                &mut sp_p as *mut u64 as *mut c_void,
                &mut ns_i as *mut i32 as *mut c_void,
                &mut np_i as *mut i32 as *mut c_void,
                &mut h_i as *mut i32 as *mut c_void,
                &mut dm_f as *mut f32 as *mut c_void,
                &mut l2_f as *mut f32 as *mut c_void,
                &mut rms_f as *mut f32 as *mut c_void,
            ];
            // SAFETY: Parameter types match k_nc_gdp_step_fused_ragged ABI with dk=128, dv=64, r=3.
            return unsafe {
                self.gdp_step_fused_ragged
                    .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        let mut dk_i = to_i32(dk, "dk")?;
        let mut dv_i = to_i32(dv, "dv")?;
        let mut r_i = to_i32(r_steps, "r_steps")?;
        let mut inv_dv_f = 1.0f32 / (dv as f32);
        let mut params = [
            &mut qkv_p as *mut u64 as *mut c_void,
            &mut a_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut dt_p as *mut u64 as *mut c_void,
            &mut sa_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut sn_p as *mut u64 as *mut c_void,
            &mut st_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut to_p as *mut u64 as *mut c_void,
            &mut tc_p as *mut u64 as *mut c_void,
            &mut sp_p as *mut u64 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut h_i as *mut i32 as *mut c_void,
            &mut dk_i as *mut i32 as *mut c_void,
            &mut dv_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut dm_f as *mut f32 as *mut c_void,
            &mut l2_f as *mut f32 as *mut c_void,
            &mut rms_f as *mut f32 as *mut c_void,
            &mut inv_dv_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gdp_step_generic_ragged ABI and bounds are checked above.
        unsafe {
            self.gdp_step_generic_ragged
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gdp_conv_step_fused_ragged(
        &self,
        q_raw: CUdeviceptr,
        k_raw: CUdeviceptr,
        v_raw: CUdeviceptr,
        conv_w: CUdeviceptr,
        alpha_raw: CUdeviceptr,
        beta_raw: CUdeviceptr,
        dt_bias: CUdeviceptr,
        ssm_a: CUdeviceptr,
        gate_raw: CUdeviceptr,
        ssm_norm: CUdeviceptr,
        conv_state_ptrs: CUdeviceptr,
        s_state_ptrs: CUdeviceptr,
        out: CUdeviceptr,
        tok_offsets: CUdeviceptr,
        tok_counts: CUdeviceptr,
        snap_conv_ptrs: CUdeviceptr,
        snap_s_ptrs: CUdeviceptr,
        n_seqs: usize,
        n_snaps: usize,
        n_heads: usize,
        decay_min: f32,
        l2_eps: f32,
        rms_eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_seqs == 0 || n_heads == 0 {
            return Ok(());
        }
        let grid_x = to_u32_nonzero(n_heads, "n_heads")?;
        let grid_y = to_u32_nonzero(n_seqs, "n_seqs")?;
        let mut q_p = q_raw;
        let mut k_p = k_raw;
        let mut v_p = v_raw;
        let mut cw_p = conv_w;
        let mut a_p = alpha_raw;
        let mut b_p = beta_raw;
        let mut dt_p = dt_bias;
        let mut sa_p = ssm_a;
        let mut g_p = gate_raw;
        let mut sn_p = ssm_norm;
        let mut cs_p = conv_state_ptrs;
        let mut ss_p = s_state_ptrs;
        let mut o_p = out;
        let mut to_p = tok_offsets;
        let mut tc_p = tok_counts;
        let mut sc_p = snap_conv_ptrs;
        let mut sp_p = snap_s_ptrs;
        let mut ns_i = to_i32(n_seqs, "n_seqs")?;
        let mut np_i = to_i32(n_snaps, "n_snaps")?;
        let mut h_i = to_i32(n_heads, "n_heads")?;
        let mut dm_f = decay_min;
        let mut l2_f = l2_eps;
        let mut rms_f = rms_eps;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut cw_p as *mut u64 as *mut c_void,
            &mut a_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut dt_p as *mut u64 as *mut c_void,
            &mut sa_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut sn_p as *mut u64 as *mut c_void,
            &mut cs_p as *mut u64 as *mut c_void,
            &mut ss_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut to_p as *mut u64 as *mut c_void,
            &mut tc_p as *mut u64 as *mut c_void,
            &mut sc_p as *mut u64 as *mut c_void,
            &mut sp_p as *mut u64 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut h_i as *mut i32 as *mut c_void,
            &mut dm_f as *mut f32 as *mut c_void,
            &mut l2_f as *mut f32 as *mut c_void,
            &mut rms_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gdp_conv_step_fused_ragged ABI (dk=128, dv=64, r=3).
        unsafe {
            self.gdp_conv_step_fused_ragged
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gdp_rmsnorm_heads_f32(
        &self,
        out: CUdeviceptr,
        ssm_norm: CUdeviceptr,
        total_tokens: usize,
        n_heads: usize,
        rms_eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if total_tokens == 0 || n_heads == 0 {
            return Ok(());
        }
        let total_heads = total_tokens
            .checked_mul(n_heads)
            .ok_or_else(|| "gdp_rmsnorm_heads_f32 total_heads overflow".to_string())?;
        let grid_x = div_ceil_u32(total_heads, 4)?;
        let mut o_p = out;
        let mut sn_p = ssm_norm;
        let mut tt_i = to_i32(total_tokens, "total_tokens")?;
        let mut h_i = to_i32(n_heads, "n_heads")?;
        let mut rms_f = rms_eps;
        let mut params = [
            &mut o_p as *mut u64 as *mut c_void,
            &mut sn_p as *mut u64 as *mut c_void,
            &mut tt_i as *mut i32 as *mut c_void,
            &mut h_i as *mut i32 as *mut c_void,
            &mut rms_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gdp_rmsnorm_heads_f32 ABI (dv=64).
        unsafe {
            self.gdp_rmsnorm_heads_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gdp_conv_step_fused_split2_ragged(
        &self,
        q_raw: CUdeviceptr,
        k_raw: CUdeviceptr,
        v_raw: CUdeviceptr,
        conv_w: CUdeviceptr,
        alpha_raw: CUdeviceptr,
        beta_raw: CUdeviceptr,
        dt_bias: CUdeviceptr,
        ssm_a: CUdeviceptr,
        gate_raw: CUdeviceptr,
        ssm_norm: CUdeviceptr,
        conv_state_ptrs: CUdeviceptr,
        s_state_ptrs: CUdeviceptr,
        out: CUdeviceptr,
        tok_offsets: CUdeviceptr,
        tok_counts: CUdeviceptr,
        snap_conv_ptrs: CUdeviceptr,
        snap_s_ptrs: CUdeviceptr,
        total_tokens: usize,
        n_seqs: usize,
        n_snaps: usize,
        n_heads: usize,
        decay_min: f32,
        l2_eps: f32,
        rms_eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if total_tokens == 0 || n_seqs == 0 || n_heads == 0 {
            return Ok(());
        }
        let grid_x_sz = n_heads
            .checked_mul(2)
            .ok_or_else(|| "gdp_conv_step_fused_split2_ragged grid_x overflow".to_string())?;
        let grid_x = to_u32_nonzero(grid_x_sz, "n_heads*2")?;
        let grid_y = to_u32_nonzero(n_seqs, "n_seqs")?;
        let mut q_p = q_raw;
        let mut k_p = k_raw;
        let mut v_p = v_raw;
        let mut cw_p = conv_w;
        let mut a_p = alpha_raw;
        let mut b_p = beta_raw;
        let mut dt_p = dt_bias;
        let mut sa_p = ssm_a;
        let mut g_p = gate_raw;
        let mut cs_p = conv_state_ptrs;
        let mut ss_p = s_state_ptrs;
        let mut o_p = out;
        let mut to_p = tok_offsets;
        let mut tc_p = tok_counts;
        let mut sc_p = snap_conv_ptrs;
        let mut sp_p = snap_s_ptrs;
        let mut ns_i = to_i32(n_seqs, "n_seqs")?;
        let mut np_i = to_i32(n_snaps, "n_snaps")?;
        let mut h_i = to_i32(n_heads, "n_heads")?;
        let mut dm_f = decay_min;
        let mut l2_f = l2_eps;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut cw_p as *mut u64 as *mut c_void,
            &mut a_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut dt_p as *mut u64 as *mut c_void,
            &mut sa_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut cs_p as *mut u64 as *mut c_void,
            &mut ss_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut to_p as *mut u64 as *mut c_void,
            &mut tc_p as *mut u64 as *mut c_void,
            &mut sc_p as *mut u64 as *mut c_void,
            &mut sp_p as *mut u64 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut h_i as *mut i32 as *mut c_void,
            &mut dm_f as *mut f32 as *mut c_void,
            &mut l2_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gdp_conv_step_fused_split2_ragged ABI (dk=128, dv=64, r=3).
        unsafe {
            self.gdp_conv_step_fused_split2_ragged
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)?;
        }
        self.gdp_rmsnorm_heads_f32(out, ssm_norm, total_tokens, n_heads, rms_eps, stream)
    }

    pub fn kv_append_f16(
        &self,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        k_cache: CUdeviceptr,
        v_cache: CUdeviceptr,
        positions: CUdeviceptr,
        m: usize,
        head_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || head_dim == 0 {
            return Ok(());
        }
        let total = m
            .checked_mul(head_dim)
            .ok_or_else(|| "kv_append_f16 element count overflow".to_string())?;
        let grid_x = div_ceil_u32(total, 256)?;
        let mut ki = k_in;
        let mut vi = v_in;
        let mut kc = k_cache;
        let mut vc = v_cache;
        let mut pos = positions;
        let mut m_i = to_i32(m, "m")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut params = [
            &mut ki as *mut u64 as *mut c_void,
            &mut vi as *mut u64 as *mut c_void,
            &mut kc as *mut u64 as *mut c_void,
            &mut vc as *mut u64 as *mut c_void,
            &mut pos as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_kv_append_f16 ABI.
        unsafe {
            self.kv_append_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn kv_append_q8_0(
        &self,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        k_cache_q8: CUdeviceptr,
        v_cache_q8: CUdeviceptr,
        positions: CUdeviceptr,
        m: usize,
        head_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim % 32 != 0 {
            return Err(format!("kv_append_q8_0 requires head_dim % 32 == 0, got {head_dim}"));
        }
        let total_blks = m
            .checked_mul(head_dim / 32)
            .ok_or_else(|| "kv_append_q8_0 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 4)?;
        let mut ki = k_in;
        let mut vi = v_in;
        let mut kc = k_cache_q8;
        let mut vc = v_cache_q8;
        let mut pos = positions;
        let mut m_i = to_i32(m, "m")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut params = [
            &mut ki as *mut u64 as *mut c_void,
            &mut vi as *mut u64 as *mut c_void,
            &mut kc as *mut u64 as *mut c_void,
            &mut vc as *mut u64 as *mut c_void,
            &mut pos as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_kv_append_q8_0 ABI and head_dim % 32 == 0 is verified.
        unsafe {
            self.kv_append_q8_0
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn kv_append_f16_batched(
        &self,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        k_cache_ptrs: CUdeviceptr,
        v_cache_ptrs: CUdeviceptr,
        positions: CUdeviceptr,
        m: usize,
        head_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || head_dim == 0 {
            return Ok(());
        }
        let total = m
            .checked_mul(head_dim)
            .ok_or_else(|| "kv_append_f16_batched element count overflow".to_string())?;
        let grid_x = div_ceil_u32(total, 256)?;
        let mut ki = k_in;
        let mut vi = v_in;
        let mut kc = k_cache_ptrs;
        let mut vc = v_cache_ptrs;
        let mut pos = positions;
        let mut m_i = to_i32(m, "m")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut params = [
            &mut ki as *mut u64 as *mut c_void,
            &mut vi as *mut u64 as *mut c_void,
            &mut kc as *mut u64 as *mut c_void,
            &mut vc as *mut u64 as *mut c_void,
            &mut pos as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_kv_append_f16_batched ABI.
        unsafe {
            self.kv_append_f16_batched
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn kv_append_q8_0_batched(
        &self,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        k_cache_ptrs: CUdeviceptr,
        v_cache_ptrs: CUdeviceptr,
        positions: CUdeviceptr,
        m: usize,
        head_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim % 32 != 0 {
            return Err(format!(
                "kv_append_q8_0_batched requires head_dim % 32 == 0, got {head_dim}"
            ));
        }
        let total_blks = m
            .checked_mul(head_dim / 32)
            .ok_or_else(|| "kv_append_q8_0_batched block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 4)?;
        let mut ki = k_in;
        let mut vi = v_in;
        let mut kc = k_cache_ptrs;
        let mut vc = v_cache_ptrs;
        let mut pos = positions;
        let mut m_i = to_i32(m, "m")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut params = [
            &mut ki as *mut u64 as *mut c_void,
            &mut vi as *mut u64 as *mut c_void,
            &mut kc as *mut u64 as *mut c_void,
            &mut vc as *mut u64 as *mut c_void,
            &mut pos as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_kv_append_q8_0_batched ABI and head_dim % 32 == 0.
        unsafe {
            self.kv_append_q8_0_batched
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dsa_indexer_score_f16(
        &self,
        q_idx: CUdeviceptr,
        k_idx_cache: CUdeviceptr,
        w_proj: CUdeviceptr,
        max_pos: CUdeviceptr,
        scores: CUdeviceptr,
        m: usize,
        max_n_kv: usize,
        idx_heads: usize,
        idx_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || max_n_kv == 0 {
            return Ok(());
        }
        if idx_heads == 0 || idx_heads > 16 || idx_dim == 0 {
            return Err(format!(
                "dsa_indexer_score_f16 invalid idx_heads={idx_heads} (1..=16) idx_dim={idx_dim}"
            ));
        }
        let q_elems = idx_heads.saturating_mul(idx_dim);
        if m >= 2 && q_elems <= 2048 {
            return self.dsa_indexer_score_f16_tiled(
                q_idx,
                k_idx_cache,
                w_proj,
                max_pos,
                scores,
                m,
                max_n_kv,
                idx_heads,
                idx_dim,
                stream,
            );
        }
        let grid_x = div_ceil_u32(max_n_kv, 4)?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut q_p = q_idx;
        let mut k_p = k_idx_cache;
        let mut w_p = w_proj;
        let mut mp_p = max_pos;
        let mut s_p = scores;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(max_n_kv, "max_n_kv")?;
        let mut ih_i = to_i32(idx_heads, "idx_heads")?;
        let mut id_i = to_i32(idx_dim, "idx_dim")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut ih_i as *mut i32 as *mut c_void,
            &mut id_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dsa_indexer_score_f16 ABI and idx_heads <= 16 is checked.
        unsafe {
            self.dsa_indexer_score_f16
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dsa_indexer_score_q8_0(
        &self,
        q_idx: CUdeviceptr,
        k_idx_cache_q8: CUdeviceptr,
        w_proj: CUdeviceptr,
        max_pos: CUdeviceptr,
        scores: CUdeviceptr,
        m: usize,
        max_n_kv: usize,
        idx_heads: usize,
        idx_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || max_n_kv == 0 {
            return Ok(());
        }
        if idx_heads == 0 || idx_heads > 16 || idx_dim == 0 || idx_dim % 32 != 0 {
            return Err(format!(
                "dsa_indexer_score_q8_0 invalid idx_heads={idx_heads} (1..=16) idx_dim={idx_dim}"
            ));
        }
        let q_elems = idx_heads.saturating_mul(idx_dim);
        if m >= 2 && q_elems <= 2048 {
            return self.dsa_indexer_score_q8_0_tiled(
                q_idx,
                k_idx_cache_q8,
                w_proj,
                max_pos,
                scores,
                m,
                max_n_kv,
                idx_heads,
                idx_dim,
                stream,
            );
        }
        let grid_x = div_ceil_u32(max_n_kv, 4)?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut q_p = q_idx;
        let mut k_p = k_idx_cache_q8;
        let mut w_p = w_proj;
        let mut mp_p = max_pos;
        let mut s_p = scores;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(max_n_kv, "max_n_kv")?;
        let mut ih_i = to_i32(idx_heads, "idx_heads")?;
        let mut id_i = to_i32(idx_dim, "idx_dim")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut ih_i as *mut i32 as *mut c_void,
            &mut id_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dsa_indexer_score_q8_0 ABI.
        unsafe {
            self.dsa_indexer_score_q8_0
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dsa_indexer_score_f16_tiled(
        &self,
        q_idx: CUdeviceptr,
        k_idx_cache: CUdeviceptr,
        w_proj: CUdeviceptr,
        max_pos: CUdeviceptr,
        scores: CUdeviceptr,
        m: usize,
        max_n_kv: usize,
        idx_heads: usize,
        idx_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || max_n_kv == 0 {
            return Ok(());
        }
        let q_elems = idx_heads.saturating_mul(idx_dim);
        if idx_heads == 0 || idx_heads > 16 || idx_dim == 0 || q_elems > 4096 {
            return Err(format!(
                "dsa_indexer_score_f16_tiled invalid idx_heads={idx_heads} idx_dim={idx_dim}"
            ));
        }
        let m_tile = (4096 / q_elems).clamp(1, 8).min(m);
        let grid_x = div_ceil_u32(max_n_kv, 4)?;
        let grid_y = div_ceil_u32(m, m_tile)?;
        let mut q_p = q_idx;
        let mut k_p = k_idx_cache;
        let mut w_p = w_proj;
        let mut mp_p = max_pos;
        let mut s_p = scores;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(max_n_kv, "max_n_kv")?;
        let mut ih_i = to_i32(idx_heads, "idx_heads")?;
        let mut id_i = to_i32(idx_dim, "idx_dim")?;
        let mut mt_i = to_i32(m_tile, "m_tile")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut ih_i as *mut i32 as *mut c_void,
            &mut id_i as *mut i32 as *mut c_void,
            &mut mt_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dsa_indexer_score_f16_tiled ABI and m_tile * q_elems <= 4096.
        unsafe {
            self.dsa_indexer_score_f16_tiled
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dsa_indexer_score_q8_0_tiled(
        &self,
        q_idx: CUdeviceptr,
        k_idx_cache_q8: CUdeviceptr,
        w_proj: CUdeviceptr,
        max_pos: CUdeviceptr,
        scores: CUdeviceptr,
        m: usize,
        max_n_kv: usize,
        idx_heads: usize,
        idx_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || max_n_kv == 0 {
            return Ok(());
        }
        let q_elems = idx_heads.saturating_mul(idx_dim);
        if idx_heads == 0 || idx_heads > 16 || idx_dim == 0 || idx_dim % 32 != 0 || q_elems > 4096 {
            return Err(format!(
                "dsa_indexer_score_q8_0_tiled invalid idx_heads={idx_heads} idx_dim={idx_dim}"
            ));
        }
        let m_tile = (4096 / q_elems).clamp(1, 8).min(m);
        let grid_x = div_ceil_u32(max_n_kv, 4)?;
        let grid_y = div_ceil_u32(m, m_tile)?;
        let mut q_p = q_idx;
        let mut k_p = k_idx_cache_q8;
        let mut w_p = w_proj;
        let mut mp_p = max_pos;
        let mut s_p = scores;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(max_n_kv, "max_n_kv")?;
        let mut ih_i = to_i32(idx_heads, "idx_heads")?;
        let mut id_i = to_i32(idx_dim, "idx_dim")?;
        let mut mt_i = to_i32(m_tile, "m_tile")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut ih_i as *mut i32 as *mut c_void,
            &mut id_i as *mut i32 as *mut c_void,
            &mut mt_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dsa_indexer_score_q8_0_tiled ABI and m_tile * q_elems <= 4096.
        unsafe {
            self.dsa_indexer_score_q8_0_tiled
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dsa_indexer_score_f16_batched(
        &self,
        q_idx: CUdeviceptr,
        k_idx_cache_ptrs: CUdeviceptr,
        w_proj: CUdeviceptr,
        max_pos: CUdeviceptr,
        scores: CUdeviceptr,
        m: usize,
        max_n_kv: usize,
        idx_heads: usize,
        idx_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || max_n_kv == 0 {
            return Ok(());
        }
        if idx_heads == 0 || idx_heads > 16 || idx_dim == 0 {
            return Err(format!(
                "dsa_indexer_score_f16_batched invalid idx_heads={idx_heads} idx_dim={idx_dim}"
            ));
        }
        let grid_x = div_ceil_u32(max_n_kv, 4)?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut q_p = q_idx;
        let mut k_p = k_idx_cache_ptrs;
        let mut w_p = w_proj;
        let mut mp_p = max_pos;
        let mut s_p = scores;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(max_n_kv, "max_n_kv")?;
        let mut ih_i = to_i32(idx_heads, "idx_heads")?;
        let mut id_i = to_i32(idx_dim, "idx_dim")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut ih_i as *mut i32 as *mut c_void,
            &mut id_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dsa_indexer_score_f16_batched ABI.
        unsafe {
            self.dsa_indexer_score_f16_batched
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dsa_indexer_score_q8_0_batched(
        &self,
        q_idx: CUdeviceptr,
        k_idx_cache_ptrs: CUdeviceptr,
        w_proj: CUdeviceptr,
        max_pos: CUdeviceptr,
        scores: CUdeviceptr,
        m: usize,
        max_n_kv: usize,
        idx_heads: usize,
        idx_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || max_n_kv == 0 {
            return Ok(());
        }
        if idx_heads == 0 || idx_heads > 16 || idx_dim == 0 || idx_dim % 32 != 0 {
            return Err(format!(
                "dsa_indexer_score_q8_0_batched invalid idx_heads={idx_heads} idx_dim={idx_dim}"
            ));
        }
        let grid_x = div_ceil_u32(max_n_kv, 4)?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut q_p = q_idx;
        let mut k_p = k_idx_cache_ptrs;
        let mut w_p = w_proj;
        let mut mp_p = max_pos;
        let mut s_p = scores;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(max_n_kv, "max_n_kv")?;
        let mut ih_i = to_i32(idx_heads, "idx_heads")?;
        let mut id_i = to_i32(idx_dim, "idx_dim")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut ih_i as *mut i32 as *mut c_void,
            &mut id_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dsa_indexer_score_q8_0_batched ABI.
        unsafe {
            self.dsa_indexer_score_q8_0_batched
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dsa_topk_select(
        &self,
        scores: CUdeviceptr,
        max_pos: CUdeviceptr,
        topk_out: CUdeviceptr,
        m: usize,
        max_n_kv: usize,
        top_k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || top_k == 0 {
            return Ok(());
        }
        let grid_x = to_u32_nonzero(m, "m")?;
        let mut s_p = scores;
        let mut mp_p = max_pos;
        let mut tk_p = topk_out;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(max_n_kv, "max_n_kv")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut tk_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dsa_topk_select ABI.
        unsafe {
            self.dsa_topk_select
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn mqa_attn_f16(
        &self,
        q: CUdeviceptr,
        k_cache: CUdeviceptr,
        v_cache: CUdeviceptr,
        max_pos: CUdeviceptr,
        topk_ids: CUdeviceptr,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        head_dim: usize,
        top_k: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 256 || n_splits == 0 {
            return Err(format!(
                "mqa_attn_f16 invalid head_dim={head_dim} (1..=256) n_splits={n_splits}"
            ));
        }
        if head_dim == 256 && n_head >= 8 {
            return self.mqa_attn_f16_mh8(
                q, k_cache, v_cache, 0, 0, max_pos, topk_ids, out, part_m, part_l, part_o, m,
                n_head, top_k, n_splits, stream,
            );
        }
        let grid_x = to_u32_nonzero(n_head, "n_head")?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let grid_z = to_u32_nonzero(n_splits, "n_splits")?;
        let mut q_p = q;
        let mut k_p = k_cache;
        let mut v_p = v_cache;
        let mut mp_p = max_pos;
        let mut tk_p = topk_ids;
        let mut o_p = out;
        let mut pm_p = part_m;
        let mut pl_p = part_l;
        let mut po_p = part_o;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut sp_i = to_i32(n_splits, "n_splits")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut tk_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut pl_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_mqa_attn_f16 ABI and head_dim <= 256 is verified.
        unsafe {
            self.mqa_attn_f16
                .launch((grid_x, grid_y, grid_z), (256, 1, 1), 0, stream, &mut params)?;
        }
        if n_splits > 1 {
            self.mqa_splitk_combine(part_m, part_l, part_o, out, m, n_head, head_dim, n_splits, stream)?;
        }
        Ok(())
    }

    pub fn mqa_attn_q8_0(
        &self,
        q: CUdeviceptr,
        k_cache_q8: CUdeviceptr,
        v_cache_q8: CUdeviceptr,
        max_pos: CUdeviceptr,
        topk_ids: CUdeviceptr,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        head_dim: usize,
        top_k: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 256 || head_dim % 32 != 0 || n_splits == 0 {
            return Err(format!(
                "mqa_attn_q8_0 invalid head_dim={head_dim} (1..=256, %32==0) n_splits={n_splits}"
            ));
        }
        if head_dim == 256 && n_head >= 8 {
            return self.mqa_attn_q8_0_mh8(
                q, k_cache_q8, v_cache_q8, 0, 0, max_pos, topk_ids, out, part_m, part_l, part_o, m,
                n_head, top_k, n_splits, stream,
            );
        }
        let grid_x = to_u32_nonzero(n_head, "n_head")?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let grid_z = to_u32_nonzero(n_splits, "n_splits")?;
        let mut q_p = q;
        let mut k_p = k_cache_q8;
        let mut v_p = v_cache_q8;
        let mut mp_p = max_pos;
        let mut tk_p = topk_ids;
        let mut o_p = out;
        let mut pm_p = part_m;
        let mut pl_p = part_l;
        let mut po_p = part_o;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut sp_i = to_i32(n_splits, "n_splits")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut tk_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut pl_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_mqa_attn_q8_0 ABI and head_dim is verified.
        unsafe {
            self.mqa_attn_q8_0
                .launch((grid_x, grid_y, grid_z), (256, 1, 1), 0, stream, &mut params)?;
        }
        if n_splits > 1 {
            self.mqa_splitk_combine(part_m, part_l, part_o, out, m, n_head, head_dim, n_splits, stream)?;
        }
        Ok(())
    }

    pub fn mqa_splitk_combine(
        &self,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        out: CUdeviceptr,
        m: usize,
        n_head: usize,
        head_dim: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 || head_dim == 0 || n_splits == 0 {
            return Ok(());
        }
        let block_x = u32::try_from(head_dim.min(1024))
            .map_err(|_| format!("invalid head_dim {head_dim}"))?;
        let mut pm_p = part_m;
        let mut pl_p = part_l;
        let mut po_p = part_o;
        let mut o_p = out;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut sp_i = to_i32(n_splits, "n_splits")?;
        let mut params = [
            &mut pm_p as *mut u64 as *mut c_void,
            &mut pl_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_mqa_splitk_combine ABI.
        unsafe {
            self.mqa_splitk_combine.launch(
                (to_u32_nonzero(n_head, "n_head")?, to_u32_nonzero(m, "m")?, 1),
                (block_x, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn mqa_attn_f16_mh8(
        &self,
        q: CUdeviceptr,
        k_cache: CUdeviceptr,
        v_cache: CUdeviceptr,
        k_cache_ptrs: CUdeviceptr,
        v_cache_ptrs: CUdeviceptr,
        max_pos: CUdeviceptr,
        topk_ids: CUdeviceptr,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        top_k: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 {
            return Ok(());
        }
        if n_splits == 0 {
            return Err("mqa_attn_f16_mh8 requires n_splits > 0".to_string());
        }
        let grid_x = div_ceil_u32(n_head, 8)?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let grid_z = to_u32_nonzero(n_splits, "n_splits")?;
        let mut q_p = q;
        let mut k_p = k_cache;
        let mut v_p = v_cache;
        let mut kp_p = k_cache_ptrs;
        let mut vp_p = v_cache_ptrs;
        let mut mp_p = max_pos;
        let mut tk_p = topk_ids;
        let mut o_p = out;
        let mut pm_p = part_m;
        let mut pl_p = part_l;
        let mut po_p = part_o;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut sp_i = to_i32(n_splits, "n_splits")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut kp_p as *mut u64 as *mut c_void,
            &mut vp_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut tk_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut pl_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_mqa_attn_f16_mh8 ABI (head_dim=256).
        unsafe {
            self.mqa_attn_f16_mh8
                .launch((grid_x, grid_y, grid_z), (256, 1, 1), 0, stream, &mut params)?;
        }
        if n_splits > 1 {
            self.mqa_splitk_combine(part_m, part_l, part_o, out, m, n_head, 256, n_splits, stream)?;
        }
        Ok(())
    }

    pub fn mqa_attn_q8_0_mh8(
        &self,
        q: CUdeviceptr,
        k_cache_q8: CUdeviceptr,
        v_cache_q8: CUdeviceptr,
        k_cache_ptrs: CUdeviceptr,
        v_cache_ptrs: CUdeviceptr,
        max_pos: CUdeviceptr,
        topk_ids: CUdeviceptr,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        top_k: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 {
            return Ok(());
        }
        if n_splits == 0 {
            return Err("mqa_attn_q8_0_mh8 requires n_splits > 0".to_string());
        }
        let grid_x = div_ceil_u32(n_head, 8)?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let grid_z = to_u32_nonzero(n_splits, "n_splits")?;
        let mut q_p = q;
        let mut k_p = k_cache_q8;
        let mut v_p = v_cache_q8;
        let mut kp_p = k_cache_ptrs;
        let mut vp_p = v_cache_ptrs;
        let mut mp_p = max_pos;
        let mut tk_p = topk_ids;
        let mut o_p = out;
        let mut pm_p = part_m;
        let mut pl_p = part_l;
        let mut po_p = part_o;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut sp_i = to_i32(n_splits, "n_splits")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut kp_p as *mut u64 as *mut c_void,
            &mut vp_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut tk_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut pl_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_mqa_attn_q8_0_mh8 ABI (head_dim=256).
        unsafe {
            self.mqa_attn_q8_0_mh8
                .launch((grid_x, grid_y, grid_z), (256, 1, 1), 0, stream, &mut params)?;
        }
        if n_splits > 1 {
            self.mqa_splitk_combine(part_m, part_l, part_o, out, m, n_head, 256, n_splits, stream)?;
        }
        Ok(())
    }

    pub fn causal_softmax_f32_to_f16(
        &self,
        scores_f32: CUdeviceptr,
        max_pos: CUdeviceptr,
        probs_f16: CUdeviceptr,
        m: usize,
        n_head: usize,
        n_kv: usize,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 || n_kv == 0 {
            return Ok(());
        }
        let grid_x = to_u32_nonzero(n_head, "n_head")?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut s_p = scores_f32;
        let mut mp_p = max_pos;
        let mut pr_p = probs_f16;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut nk_i = to_i32(n_kv, "n_kv")?;
        let mut sc_f = scale;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut mp_p as *mut u64 as *mut c_void,
            &mut pr_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nk_i as *mut i32 as *mut c_void,
            &mut sc_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_causal_softmax_f32_to_f16 ABI.
        unsafe {
            self.causal_softmax_f32_to_f16
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn mqa_dense_prefill_f16_tc(
        &self,
        cublas: &CublasHandle,
        q_f32: CUdeviceptr,
        k_cache_f16: CUdeviceptr,
        v_cache_f16: CUdeviceptr,
        max_pos: CUdeviceptr,
        q_f16_stage: CUdeviceptr,
        scores_f32_stage: CUdeviceptr,
        probs_f16_stage: CUdeviceptr,
        out_f32: CUdeviceptr,
        m: usize,
        n_head: usize,
        head_dim: usize,
        n_kv: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 || head_dim == 0 || n_kv == 0 {
            return Ok(());
        }
        let m_heads = m
            .checked_mul(n_head)
            .ok_or_else(|| "mqa_dense_prefill_f16_tc m*n_head overflow".to_string())?;
        let q_elems = m_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "mqa_dense_prefill_f16_tc q_elems overflow".to_string())?;
        self.f32_to_f16(q_f32, q_f16_stage, q_elems as u64, stream)?;
        cublas.gemm_f16_tn_f32(
            k_cache_f16,
            q_f16_stage,
            scores_f32_stage,
            m_heads,
            n_kv,
            head_dim,
            stream,
        )?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        self.causal_softmax_f32_to_f16(
            scores_f32_stage,
            max_pos,
            probs_f16_stage,
            m,
            n_head,
            n_kv,
            scale,
            stream,
        )?;
        cublas.gemm_strided_batched_f16_in(
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            head_dim,
            m_heads,
            n_kv,
            1.0,
            v_cache_f16,
            head_dim,
            0,
            probs_f16_stage,
            n_kv,
            0,
            0.0,
            out_f32,
            CUDA_R_32F,
            head_dim,
            0,
            1,
            stream,
        )
    }

    pub fn moe_router_topk(
        &self,
        logits: CUdeviceptr,
        bias: CUdeviceptr,
        out_ids: CUdeviceptr,
        out_weights: CUdeviceptr,
        m: usize,
        n_expert: usize,
        top_k: usize,
        bias_space: RouterBiasSpace,
        norm_topk_prob: bool,
        routed_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if n_expert == 0 || n_expert > 512 || top_k == 0 || top_k > NC_MOE_TOPK_MAX || top_k > n_expert {
            return Err(format!(
                "moe_router_topk invalid n_expert={n_expert} (1..=512) top_k={top_k} (1..=16)"
            ));
        }
        self.moe_router_topk_steered(
            logits,
            bias,
            out_ids,
            out_weights,
            m,
            n_expert,
            top_k,
            bias_space,
            norm_topk_prob,
            routed_scale,
            0,
            0,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_topk_steered(
        &self,
        logits: CUdeviceptr,
        bias: CUdeviceptr,
        out_ids: CUdeviceptr,
        out_weights: CUdeviceptr,
        m: usize,
        n_expert: usize,
        top_k: usize,
        bias_space: RouterBiasSpace,
        norm_topk_prob: bool,
        routed_scale: f32,
        steer_bias: CUdeviceptr,
        row_steer_scales: CUdeviceptr,
        steer_in_logit_space: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if n_expert == 0 || n_expert > 512 || top_k == 0 || top_k > NC_MOE_TOPK_MAX || top_k > n_expert {
            return Err(format!(
                "moe_router_topk invalid n_expert={n_expert} (1..=512) top_k={top_k} (1..=16)"
            ));
        }
        let mut l_p = logits;
        let mut b_p = bias;
        let mut oi_p = out_ids;
        let mut ow_p = out_weights;
        let mut m_i = to_i32(m, "m")?;
        let mut ne_i = to_i32(n_expert, "n_expert")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut bs_i = i32::from(matches!(bias_space, RouterBiasSpace::Logit));
        let mut nm_i = i32::from(norm_topk_prob);
        let mut sc_f = routed_scale;
        let mut sb_p = steer_bias;
        let mut rs_p = row_steer_scales;
        let mut sl_i = i32::from(steer_in_logit_space);
        let mut params = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut oi_p as *mut u64 as *mut c_void,
            &mut ow_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut ne_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut bs_i as *mut i32 as *mut c_void,
            &mut nm_i as *mut i32 as *mut c_void,
            &mut sc_f as *mut f32 as *mut c_void,
            &mut sb_p as *mut u64 as *mut c_void,
            &mut rs_p as *mut u64 as *mut c_void,
            &mut sl_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_moe_router_topk ABI and expert/top_k bounds are verified.
        unsafe {
            self.moe_router_topk.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_gemv_topk(
        &self,
        w_gate_inp: CUdeviceptr,
        x_routed: CUdeviceptr,
        bias: CUdeviceptr,
        out_ids: CUdeviceptr,
        out_weights: CUdeviceptr,
        m: usize,
        d: usize,
        n_expert: usize,
        top_k: usize,
        bias_space: RouterBiasSpace,
        norm_topk_prob: bool,
        routed_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.moe_router_gemv_topk_steered(
            w_gate_inp,
            x_routed,
            bias,
            out_ids,
            out_weights,
            m,
            d,
            n_expert,
            top_k,
            bias_space,
            norm_topk_prob,
            routed_scale,
            0,
            0,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_gemv_topk_steered(
        &self,
        w_gate_inp: CUdeviceptr,
        x_routed: CUdeviceptr,
        bias: CUdeviceptr,
        out_ids: CUdeviceptr,
        out_weights: CUdeviceptr,
        m: usize,
        d: usize,
        n_expert: usize,
        top_k: usize,
        bias_space: RouterBiasSpace,
        norm_topk_prob: bool,
        routed_scale: f32,
        steer_bias: CUdeviceptr,
        row_steer_scales: CUdeviceptr,
        steer_in_logit_space: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if d == 0 || n_expert == 0 || n_expert > 512 || top_k == 0 || top_k > NC_MOE_TOPK_MAX || top_k > n_expert {
            return Err(format!(
                "moe_router_gemv_topk invalid d={d} n_expert={n_expert} (1..=512) top_k={top_k} (1..=16)"
            ));
        }
        let mut w_p = w_gate_inp;
        let mut x_p = x_routed;
        let mut b_p = bias;
        let mut oi_p = out_ids;
        let mut ow_p = out_weights;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(d, "d")?;
        let mut ne_i = to_i32(n_expert, "n_expert")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut bs_i = i32::from(matches!(bias_space, RouterBiasSpace::Logit));
        let mut nm_i = i32::from(norm_topk_prob);
        let mut sc_f = routed_scale;
        let mut sb_p = steer_bias;
        let mut rs_p = row_steer_scales;
        let mut sl_i = i32::from(steer_in_logit_space);
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut oi_p as *mut u64 as *mut c_void,
            &mut ow_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut ne_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut bs_i as *mut i32 as *mut c_void,
            &mut nm_i as *mut i32 as *mut c_void,
            &mut sc_f as *mut f32 as *mut c_void,
            &mut sb_p as *mut u64 as *mut c_void,
            &mut rs_p as *mut u64 as *mut c_void,
            &mut sl_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_moe_router_gemv_topk ABI and bounds are verified.
        unsafe {
            self.moe_router_gemv_topk.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_topk_cache_prior(
        &self,
        logits: CUdeviceptr,
        bias: CUdeviceptr,
        resident_bits: CUdeviceptr,
        out_ids: CUdeviceptr,
        out_weights: CUdeviceptr,
        m: usize,
        n_expert: usize,
        top_k: usize,
        protected_k: usize,
        bonus_bps: u16,
        bias_space: RouterBiasSpace,
        norm_topk_prob: bool,
        routed_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.moe_router_topk_cache_prior_steered(
            logits,
            bias,
            resident_bits,
            out_ids,
            out_weights,
            m,
            n_expert,
            top_k,
            protected_k,
            bonus_bps,
            bias_space,
            norm_topk_prob,
            routed_scale,
            0,
            0,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_topk_cache_prior_steered(
        &self,
        logits: CUdeviceptr,
        bias: CUdeviceptr,
        resident_bits: CUdeviceptr,
        out_ids: CUdeviceptr,
        out_weights: CUdeviceptr,
        m: usize,
        n_expert: usize,
        top_k: usize,
        protected_k: usize,
        bonus_bps: u16,
        bias_space: RouterBiasSpace,
        norm_topk_prob: bool,
        routed_scale: f32,
        steer_bias: CUdeviceptr,
        row_steer_scales: CUdeviceptr,
        steer_in_logit_space: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if n_expert == 0 || n_expert > 512 || top_k == 0 || top_k > NC_MOE_TOPK_MAX || top_k > n_expert {
            return Err(format!(
                "moe_router_topk_cache_prior invalid n_expert={n_expert} (1..=512) top_k={top_k} (1..=16)"
            ));
        }
        let mut l_p = logits;
        let mut b_p = bias;
        let mut rb_p = resident_bits;
        let mut oi_p = out_ids;
        let mut ow_p = out_weights;
        let mut m_i = to_i32(m, "m")?;
        let mut ne_i = to_i32(n_expert, "n_expert")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut pk_i = to_i32(protected_k.min(top_k), "protected_k")?;
        let mut bp_i = i32::from(bonus_bps);
        let mut bs_i = i32::from(matches!(bias_space, RouterBiasSpace::Logit));
        let mut nm_i = i32::from(norm_topk_prob);
        let mut sc_f = routed_scale;
        let mut sb_p = steer_bias;
        let mut rs_p = row_steer_scales;
        let mut sl_i = i32::from(steer_in_logit_space);
        let mut params = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut rb_p as *mut u64 as *mut c_void,
            &mut oi_p as *mut u64 as *mut c_void,
            &mut ow_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut ne_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut pk_i as *mut i32 as *mut c_void,
            &mut bp_i as *mut i32 as *mut c_void,
            &mut bs_i as *mut i32 as *mut c_void,
            &mut nm_i as *mut i32 as *mut c_void,
            &mut sc_f as *mut f32 as *mut c_void,
            &mut sb_p as *mut u64 as *mut c_void,
            &mut rs_p as *mut u64 as *mut c_void,
            &mut sl_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_moe_router_topk_cache_prior ABI and bounds are verified.
        unsafe {
            self.moe_router_topk_cache_prior.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_gemv_topk_cache_prior(
        &self,
        w_gate_inp: CUdeviceptr,
        x_routed: CUdeviceptr,
        bias: CUdeviceptr,
        resident_bits: CUdeviceptr,
        out_ids: CUdeviceptr,
        out_weights: CUdeviceptr,
        m: usize,
        d: usize,
        n_expert: usize,
        top_k: usize,
        protected_k: usize,
        bonus_bps: u16,
        bias_space: RouterBiasSpace,
        norm_topk_prob: bool,
        routed_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.moe_router_gemv_topk_cache_prior_steered(
            w_gate_inp,
            x_routed,
            bias,
            resident_bits,
            out_ids,
            out_weights,
            m,
            d,
            n_expert,
            top_k,
            protected_k,
            bonus_bps,
            bias_space,
            norm_topk_prob,
            routed_scale,
            0,
            0,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_gemv_topk_cache_prior_steered(
        &self,
        w_gate_inp: CUdeviceptr,
        x_routed: CUdeviceptr,
        bias: CUdeviceptr,
        resident_bits: CUdeviceptr,
        out_ids: CUdeviceptr,
        out_weights: CUdeviceptr,
        m: usize,
        d: usize,
        n_expert: usize,
        top_k: usize,
        protected_k: usize,
        bonus_bps: u16,
        bias_space: RouterBiasSpace,
        norm_topk_prob: bool,
        routed_scale: f32,
        steer_bias: CUdeviceptr,
        row_steer_scales: CUdeviceptr,
        steer_in_logit_space: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if d == 0 || n_expert == 0 || n_expert > 512 || top_k == 0 || top_k > NC_MOE_TOPK_MAX || top_k > n_expert {
            return Err(format!(
                "moe_router_gemv_topk_cache_prior invalid d={d} n_expert={n_expert} (1..=512) top_k={top_k} (1..=16)"
            ));
        }
        let mut w_p = w_gate_inp;
        let mut x_p = x_routed;
        let mut b_p = bias;
        let mut rb_p = resident_bits;
        let mut oi_p = out_ids;
        let mut ow_p = out_weights;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(d, "d")?;
        let mut ne_i = to_i32(n_expert, "n_expert")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut pk_i = to_i32(protected_k.min(top_k), "protected_k")?;
        let mut bp_i = i32::from(bonus_bps);
        let mut bs_i = i32::from(matches!(bias_space, RouterBiasSpace::Logit));
        let mut nm_i = i32::from(norm_topk_prob);
        let mut sc_f = routed_scale;
        let mut sb_p = steer_bias;
        let mut rs_p = row_steer_scales;
        let mut sl_i = i32::from(steer_in_logit_space);
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut rb_p as *mut u64 as *mut c_void,
            &mut oi_p as *mut u64 as *mut c_void,
            &mut ow_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut ne_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut pk_i as *mut i32 as *mut c_void,
            &mut bp_i as *mut i32 as *mut c_void,
            &mut bs_i as *mut i32 as *mut c_void,
            &mut nm_i as *mut i32 as *mut c_void,
            &mut sc_f as *mut f32 as *mut c_void,
            &mut sb_p as *mut u64 as *mut c_void,
            &mut rs_p as *mut u64 as *mut c_void,
            &mut sl_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_moe_router_gemv_topk_cache_prior ABI and bounds are verified.
        unsafe {
            self.moe_router_gemv_topk_cache_prior.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gemv_mxfp4_q8_1(
        &self,
        w_mxfp4: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("gemv_mxfp4_q8_1 requires k % 32 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w_mxfp4;
        let mut x_p = x_q8_1;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_gemv_mxfp4_q8_1 ABI and k % 32 == 0 is verified.
        unsafe {
            self.gemv_mxfp4_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dequant_mxfp4_f16(
        &self,
        w_mxfp4: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("dequant_mxfp4_f16 requires k % 32 == 0, got {k}"));
        }
        let total_blks = n
            .checked_mul(k / 32)
            .ok_or_else(|| "dequant_mxfp4_f16 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 64)?;
        let mut w_p = w_mxfp4;
        let mut d_p = dst_f16;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dequant_mxfp4_f16 ABI and k % 32 == 0 is verified.
        unsafe {
            self.dequant_mxfp4_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn repack_mxfp4_soa16(
        &self,
        src_raw: CUdeviceptr,
        dst_soa16: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if n % 16 != 0 || k % 256 != 0 {
            return Err(format!(
                "repack_mxfp4_soa16 requires n % 16 == 0 and k % 256 == 0, got n={n} k={k}"
            ));
        }
        let grid_x = to_u32_nonzero(n / 16, "n_tiles")?;
        let mut s_p = src_raw;
        let mut d_p = dst_soa16;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_repack_mxfp4_soa16 ABI and tile alignment is verified.
        unsafe {
            self.repack_mxfp4_soa16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dequant_mxfp4_soa16_f16(
        &self,
        w_soa16: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if n % 16 != 0 || k % 256 != 0 {
            return Err(format!(
                "dequant_mxfp4_soa16_f16 requires n % 16 == 0 and k % 256 == 0, got n={n} k={k}"
            ));
        }
        let total = (n / 16)
            .checked_mul(k / 256)
            .ok_or_else(|| "dequant_mxfp4_soa16_f16 tile count overflow".to_string())?;
        let grid_x = div_ceil_u32(total, 8)?;
        let mut w_p = w_soa16;
        let mut d_p = dst_f16;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_dequant_mxfp4_soa16_f16 ABI.
        unsafe {
            self.dequant_mxfp4_soa16_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_topk_mxfp4_up_relu2_q8(
        &self,
        desc: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        n_hits: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_hits == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        if n_hits > NC_MOE_TOPK_MAX {
            return Err(format!(
                "moe_topk_mxfp4_up_relu2_q8 n_hits={n_hits} exceeds {NC_MOE_TOPK_MAX}"
            ));
        }
        let mut d_p = desc;
        let mut x_p = x_q8_1;
        let mut mid_p = mid_q8_1;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_topk up requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = n_hits
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_topk_mxfp4_soa16_up tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter types match k_nc_moe_topk_mxfp4_soa16_up_relu2_q8 ABI.
            return unsafe {
                self.moe_topk_mxfp4_soa16_up_relu2_q8
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_topk up requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let grid_x = to_u32_nonzero(fe / 32, "n_q8")?;
        let grid_y = to_u32_nonzero(n_hits, "n_hits")?;
        // SAFETY: Parameter types match k_nc_moe_topk_mxfp4_up_relu2_q8 ABI.
        unsafe {
            self.moe_topk_mxfp4_up_relu2_q8
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_topk_mxfp4_down_p4(
        &self,
        desc: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        tmp_down: CUdeviceptr,
        n_hits: usize,
        dl: usize,
        fe: usize,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_hits == 0 || dl == 0 || fe == 0 {
            return Ok(());
        }
        if n_hits > NC_MOE_TOPK_MAX {
            return Err(format!(
                "moe_topk_mxfp4_down_p4 n_hits={n_hits} exceeds {NC_MOE_TOPK_MAX}"
            ));
        }
        let mut d_p = desc;
        let mut mid_p = mid_q8_1;
        let mut td_p = tmp_down;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut td_p as *mut u64 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        if soa16 {
            if dl % 16 != 0 || fe % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_topk down requires dl % 16 == 0 and fe % 256 == 0, got dl={dl} fe={fe}"
                ));
            }
            let n_tiles_n = dl.saturating_add(127) / 128;
            let total_tiles = n_hits
                .checked_mul(n_tiles_n)
                .ok_or_else(|| "moe_topk_mxfp4_soa16_down tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter types match k_nc_moe_topk_mxfp4_soa16_down_p4 ABI.
            return unsafe {
                self.moe_topk_mxfp4_soa16_down_p4
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 {
            return Err(format!("raw moe_topk down requires fe % 32 == 0, got fe={fe}"));
        }
        let grid_x = div_ceil_u32(dl, 16)?;
        let grid_y = to_u32_nonzero(n_hits, "n_hits")?;
        // SAFETY: Parameter types match k_nc_moe_topk_mxfp4_down_p4 ABI.
        unsafe {
            self.moe_topk_mxfp4_down_p4
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_grouped_mxfp4_up_relu2_q8(
        &self,
        descs: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        n_descs: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut x_p = x_q8_1;
        let mut mid_p = mid_q8_1;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped up requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = n_descs
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_grouped_mxfp4_soa16_up tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter types match k_nc_moe_grouped_mxfp4_soa16_up_relu2_q8 ABI.
            return unsafe {
                self.moe_grouped_mxfp4_soa16_up_relu2_q8
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_grouped up requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let total_tiles = n_descs
            .checked_mul(fe / 32)
            .ok_or_else(|| "moe_grouped_mxfp4_up tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter types match k_nc_moe_grouped_mxfp4_up_relu2_q8 ABI.
        unsafe {
            self.moe_grouped_mxfp4_up_relu2_q8
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_grouped_mxfp4_down_scatter_add(
        &self,
        descs: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        dst_lat: CUdeviceptr,
        n_descs: usize,
        dl: usize,
        fe: usize,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || dl == 0 || fe == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut mid_p = mid_q8_1;
        let mut dst_p = dst_lat;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut dst_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        if soa16 {
            if dl % 16 != 0 || fe % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped down requires dl % 16 == 0 and fe % 256 == 0, got dl={dl} fe={fe}"
                ));
            }
            let n_tiles_n = dl.saturating_add(127) / 128;
            let total_tiles = n_descs
                .checked_mul(n_tiles_n)
                .ok_or_else(|| "moe_grouped_mxfp4_soa16_down tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter types match k_nc_moe_grouped_mxfp4_soa16_down_scatter_add ABI.
            return unsafe {
                self.moe_grouped_mxfp4_soa16_down_scatter_add
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 {
            return Err(format!("raw moe_grouped down requires fe % 32 == 0, got fe={fe}"));
        }
        let n_tiles_n = dl.saturating_add(7) / 8;
        let total_tiles = n_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped_mxfp4_down tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter types match k_nc_moe_grouped_mxfp4_down_scatter_add ABI.
        unsafe {
            self.moe_grouped_mxfp4_down_scatter_add
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_grouped8_mxfp4_up_relu2_q8(
        &self,
        descs: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        n_descs: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut x_p = x_q8_1;
        let mut mid_p = mid_q8_1;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped8 up requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = n_descs
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_grouped8_mxfp4_soa16_up tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter types match k_nc_moe_grouped8_mxfp4_soa16_up_relu2_q8 ABI.
            return unsafe {
                self.moe_grouped8_mxfp4_soa16_up_relu2_q8
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_grouped8 up requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let total_tiles = n_descs
            .checked_mul(fe / 32)
            .ok_or_else(|| "moe_grouped8_mxfp4_up tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter types match k_nc_moe_grouped8_mxfp4_up_relu2_q8 ABI.
        unsafe {
            self.moe_grouped8_mxfp4_up_relu2_q8
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_grouped8_mxfp4_down_det(
        &self,
        descs: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        tmp_down: CUdeviceptr,
        n_descs: usize,
        top_k: usize,
        dl: usize,
        fe: usize,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || dl == 0 || fe == 0 || top_k == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut mid_p = mid_q8_1;
        let mut dst_p = tmp_down;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut dst_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        if soa16 {
            if dl % 16 != 0 || fe % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped8 down requires dl % 16 == 0 and fe % 256 == 0, got dl={dl} fe={fe}"
                ));
            }
            let n_tiles_n = dl.saturating_add(127) / 128;
            let total_tiles = n_descs
                .checked_mul(n_tiles_n)
                .ok_or_else(|| "moe_grouped8_mxfp4_soa16_down tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter types match k_nc_moe_grouped8_mxfp4_soa16_down_det ABI.
            return unsafe {
                self.moe_grouped8_mxfp4_soa16_down_det
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 {
            return Err(format!(
                "raw moe_grouped8 down requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(7) / 8;
        let total_tiles = n_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped8_mxfp4_down tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter types match k_nc_moe_grouped8_mxfp4_down_det ABI.
        unsafe {
            self.moe_grouped8_mxfp4_down_det
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_reduce_routed_norm_batched_f32(
        &self,
        tmp_down: CUdeviceptr,
        hit_masks: CUdeviceptr,
        cpu_miss_lat: CUdeviceptr,
        ffn_routed_norm: CUdeviceptr,
        y_lat_out: CUdeviceptr,
        m: usize,
        top_k: usize,
        dl: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || dl == 0 {
            return Ok(());
        }
        if top_k > 32 {
            return Err(format!("moe_reduce_routed_norm_batched_f32 top_k={top_k} > 32"));
        }
        let mut td_p = tmp_down;
        let mut hm_p = hit_masks;
        let mut cm_p = cpu_miss_lat;
        let mut rn_p = ffn_routed_norm;
        let mut o_p = y_lat_out;
        let mut m_i = to_i32(m, "m")?;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut e_f = eps;
        let mut params = [
            &mut td_p as *mut u64 as *mut c_void,
            &mut hm_p as *mut u64 as *mut c_void,
            &mut cm_p as *mut u64 as *mut c_void,
            &mut rn_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_moe_reduce_routed_norm_batched_f32 ABI.
        unsafe {
            self.moe_reduce_routed_norm_batched_f32.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_reduce_routed_norm_from_mapped_f32(
        &self,
        tmp_down: CUdeviceptr,
        hit_masks: CUdeviceptr,
        mapped_cpu_miss_lat: CUdeviceptr,
        ffn_routed_norm: CUdeviceptr,
        y_lat_out: CUdeviceptr,
        m: usize,
        top_k: usize,
        dl: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || dl == 0 {
            return Ok(());
        }
        if top_k > 32 {
            return Err(format!(
                "moe_reduce_routed_norm_from_mapped_f32 top_k={top_k} > 32"
            ));
        }
        let mut td_p = tmp_down;
        let mut hm_p = hit_masks;
        let mut cm_p = mapped_cpu_miss_lat;
        let mut rn_p = ffn_routed_norm;
        let mut o_p = y_lat_out;
        let mut m_i = to_i32(m, "m")?;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut e_f = eps;
        let mut params = [
            &mut td_p as *mut u64 as *mut c_void,
            &mut hm_p as *mut u64 as *mut c_void,
            &mut cm_p as *mut u64 as *mut c_void,
            &mut rn_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_moe_reduce_routed_norm_from_mapped_f32 ABI (volatile global loads).
        unsafe {
            self.moe_reduce_routed_norm_from_mapped_f32.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_reduce_routed_norm_f32(
        &self,
        tmp_down: CUdeviceptr,
        cpu_miss_lat: CUdeviceptr,
        ffn_routed_norm: CUdeviceptr,
        y_lat_out: CUdeviceptr,
        n_hits: usize,
        dl: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if dl == 0 {
            return Ok(());
        }
        let mut td_p = tmp_down;
        let mut cm_p = cpu_miss_lat;
        let mut rn_p = ffn_routed_norm;
        let mut o_p = y_lat_out;
        let mut nh_i = to_i32(n_hits, "n_hits")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut e_f = eps;
        let mut params = [
            &mut td_p as *mut u64 as *mut c_void,
            &mut cm_p as *mut u64 as *mut c_void,
            &mut rn_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_moe_reduce_routed_norm_f32 ABI.
        unsafe {
            self.moe_reduce_routed_norm_f32
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_reduce_routed_norm_from_desc_f32(
        &self,
        tmp_down: CUdeviceptr,
        desc: CUdeviceptr,
        cpu_miss_lat: CUdeviceptr,
        ffn_routed_norm: CUdeviceptr,
        y_lat_out: CUdeviceptr,
        y_lat_q8_1: CUdeviceptr,
        dl: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if dl == 0 {
            return Ok(());
        }
        if y_lat_q8_1 != 0 && dl % 32 != 0 {
            return Err(format!(
                "moe_reduce_routed_norm_from_desc_f32 Q8_1 requires dl % 32 == 0, got {dl}"
            ));
        }
        let mut td_p = tmp_down;
        let mut ds_p = desc;
        let mut cm_p = cpu_miss_lat;
        let mut rn_p = ffn_routed_norm;
        let mut o_p = y_lat_out;
        let mut oq_p = y_lat_q8_1;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut e_f = eps;
        let mut params = [
            &mut td_p as *mut u64 as *mut c_void,
            &mut ds_p as *mut u64 as *mut c_void,
            &mut cm_p as *mut u64 as *mut c_void,
            &mut rn_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_moe_reduce_routed_norm_from_desc_f32 ABI.
        unsafe {
            self.moe_reduce_routed_norm_from_desc_f32
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn add_from_mapped_f32(
        &self,
        dst: CUdeviceptr,
        mapped_src: CUdeviceptr,
        n: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(n, 1024)?;
        let mut d_p = dst;
        let mut s_p = mapped_src;
        let mut n_i = to_i32(n, "n")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_add_from_mapped_f32 ABI (volatile global loads).
        unsafe {
            self.add_from_mapped_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn mtp_concat_rmsnorm_eh(
        &self,
        e_raw: CUdeviceptr,
        h_prev: CUdeviceptr,
        enorm_w: CUdeviceptr,
        hnorm_w: CUdeviceptr,
        eh_out: CUdeviceptr,
        eh_out_q8_1: CUdeviceptr,
        m: usize,
        d: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || d == 0 {
            return Ok(());
        }
        if eh_out_q8_1 != 0 && d % 32 != 0 {
            return Err(format!("mtp_concat_rmsnorm_eh Q8_1 requires d % 32 == 0, got {d}"));
        }
        let mut e_p = e_raw;
        let mut h_p = h_prev;
        let mut ew_p = enorm_w;
        let mut hw_p = hnorm_w;
        let mut o_p = eh_out;
        let mut oq_p = eh_out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(d, "d")?;
        let mut eps_f = eps;
        let mut params = [
            &mut e_p as *mut u64 as *mut c_void,
            &mut h_p as *mut u64 as *mut c_void,
            &mut ew_p as *mut u64 as *mut c_void,
            &mut hw_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_mtp_concat_rmsnorm_eh ABI (e first, h second).
        unsafe {
            self.mtp_concat_rmsnorm_eh.launch(
                (to_u32_nonzero(m, "m")?, 2, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn argmax_logits(
        &self,
        logits: CUdeviceptr,
        part_val: CUdeviceptr,
        part_idx: CUdeviceptr,
        out_token_id: CUdeviceptr,
        out_max_val: CUdeviceptr,
        m: usize,
        vocab_size: usize,
        n_blocks: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || vocab_size == 0 {
            return Ok(());
        }
        let nb = n_blocks.clamp(1, 256);
        let grid_x = to_u32_nonzero(nb, "n_blocks")?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut l_p = logits;
        let mut pv_p = part_val;
        let mut pi_p = part_idx;
        let mut m_i = to_i32(m, "m")?;
        let mut v_i = to_i32(vocab_size, "vocab_size")?;
        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_argmax_s1 ABI.
        unsafe {
            self.argmax_s1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }
        let mut ot_p = out_token_id;
        let mut om_p = out_max_val;
        let mut nb_i = to_i32(nb, "n_blocks")?;
        let mut p2 = [
            &mut pv_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut ot_p as *mut u64 as *mut c_void,
            &mut om_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nb_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_argmax_s2 ABI.
        unsafe {
            self.argmax_s2
                .launch((grid_y, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    pub fn logits_topk(
        &self,
        logits: CUdeviceptr,
        part_val: CUdeviceptr,
        part_idx: CUdeviceptr,
        out_val: CUdeviceptr,
        out_idx: CUdeviceptr,
        m: usize,
        vocab_size: usize,
        top_k: usize,
        n_blocks: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || vocab_size == 0 || top_k == 0 {
            return Ok(());
        }
        if top_k > NC_LOGITS_TOPK_MAX {
            return Err(format!(
                "logits_topk top_k={top_k} exceeds max {NC_LOGITS_TOPK_MAX}"
            ));
        }
        let nb = n_blocks.clamp(1, 128);
        let grid_x = to_u32_nonzero(nb, "n_blocks")?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut l_p = logits;
        let mut pv_p = part_val;
        let mut pi_p = part_idx;
        let mut m_i = to_i32(m, "m")?;
        let mut v_i = to_i32(vocab_size, "vocab_size")?;
        let mut k_i = to_i32(top_k, "top_k")?;
        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_logits_topk_s1 ABI and top_k <= 64 is checked.
        unsafe {
            self.logits_topk_s1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }
        let n_cands = nb
            .checked_mul(top_k)
            .ok_or_else(|| "logits_topk n_cands overflow".to_string())?;
        let mut ov_p = out_val;
        let mut oi_p = out_idx;
        let mut nc_i = to_i32(n_cands, "n_cands")?;
        let mut p2 = [
            &mut pv_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut ov_p as *mut u64 as *mut c_void,
            &mut oi_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nc_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter types match k_nc_logits_topk_s2 ABI.
        unsafe {
            self.logits_topk_s2
                .launch((grid_y, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn engram_gate_inject_f32(
        &self,
        streams: CUdeviceptr,
        kv_out: CUdeviceptr,
        w_gate: CUdeviceptr,
        smask: CUdeviceptr,
        keep: CUdeviceptr,
        row_alphas: CUdeviceptr,
        m: usize,
        d: usize,
        n_streams: usize,
        shared_key: bool,
        rms_eps: f32,
        tau: f32,
        smooth_temp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || d == 0 || n_streams == 0 {
            return Ok(());
        }
        let mut st_p = streams;
        let mut kv_p = kv_out;
        let mut wg_p = w_gate;
        let mut sm_p = smask;
        let mut kp_p = keep;
        let mut ra_p = row_alphas;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(d, "d")?;
        let mut ns_i = to_i32(n_streams, "n_streams")?;
        let mut sk_i = i32::from(shared_key);
        let mut eps_f = rms_eps;
        let mut tau_f = tau;
        let mut tmp_f = smooth_temp;
        let mut params = [
            &mut st_p as *mut u64 as *mut c_void,
            &mut kv_p as *mut u64 as *mut c_void,
            &mut wg_p as *mut u64 as *mut c_void,
            &mut sm_p as *mut u64 as *mut c_void,
            &mut kp_p as *mut u64 as *mut c_void,
            &mut ra_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut sk_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
            &mut tau_f as *mut f32 as *mut c_void,
            &mut tmp_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_engram_gate_inject_f32 ABI and m > 0 is checked.
        unsafe {
            self.engram_gate_inject_f32.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn logits_topk64_z(
        &self,
        logits: CUdeviceptr,
        inv_temps: CUdeviceptr,
        scalar_inv_temp: f32,
        top_k: usize,
        part_max: CUdeviceptr,
        part_sum: CUdeviceptr,
        part_ids: CUdeviceptr,
        part_vals: CUdeviceptr,
        out_wire: CUdeviceptr,
        m: usize,
        vocab_size: usize,
        n_parts: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || vocab_size == 0 {
            return Ok(());
        }
        let tk = top_k.clamp(1, NC_LOGITS_TOPK_MAX);
        let np = n_parts.clamp(1, NC_COMPACT_LOGITS_PARTS);
        let grid_x = to_u32_nonzero(np, "n_parts")?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut l_p = logits;
        let mut it_p = inv_temps;
        let mut sit_f = scalar_inv_temp;
        let mut tk_i = to_i32(tk, "top_k")?;
        let mut pm_p = part_max;
        let mut ps_p = part_sum;
        let mut pi_p = part_ids;
        let mut pv_p = part_vals;
        let mut m_i = to_i32(m, "m")?;
        let mut v_i = to_i32(vocab_size, "vocab_size")?;
        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut sit_f as *mut f32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_logits_topk64_z_s1 ABI.
        unsafe {
            self.logits_topk64_z_s1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }
        let mut ow_p = out_wire;
        let mut np_i = to_i32(np, "n_parts")?;
        let mut p2 = [
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut sit_f as *mut f32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut ow_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_logits_topk64_z_s2 ABI and NcCompactLogitsWireDevice.
        unsafe {
            self.logits_topk64_z_s2
                .launch((grid_y, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn logits_hist1024(
        &self,
        logits: CUdeviceptr,
        inv_temps: CUdeviceptr,
        top_ps: CUdeviceptr,
        top_ks: CUdeviceptr,
        scalar_inv_temp: f32,
        scalar_top_p: f32,
        scalar_top_k: u32,
        part_max: CUdeviceptr,
        part_sum: CUdeviceptr,
        part_best_id: CUdeviceptr,
        out_wire: CUdeviceptr,
        m: usize,
        vocab_size: usize,
        n_parts: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || vocab_size == 0 {
            return Ok(());
        }
        let np = n_parts.clamp(1, NC_HIST1024_PARTS);
        let grid_x = to_u32_nonzero(np, "n_parts")?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut l_p = logits;
        let mut it_p = inv_temps;
        let mut tp_p = top_ps;
        let mut tk_p = top_ks;
        let mut sit_f = scalar_inv_temp;
        let mut stp_f = scalar_top_p;
        let mut stk_u = scalar_top_k;
        let mut pm_p = part_max;
        let mut ps_p = part_sum;
        let mut pbi_p = part_best_id;
        let mut ow_p = out_wire;
        let mut m_i = to_i32(m, "m")?;
        let mut np_i = to_i32(np, "n_parts")?;
        let mut v_i = to_i32(vocab_size, "vocab_size")?;
        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut sit_f as *mut f32 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pbi_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_logits_hist1024_s1 ABI.
        unsafe {
            self.logits_hist1024_s1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }
        let mut p2 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut pbi_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut tp_p as *mut u64 as *mut c_void,
            &mut tk_p as *mut u64 as *mut c_void,
            &mut sit_f as *mut f32 as *mut c_void,
            &mut stp_f as *mut f32 as *mut c_void,
            &mut stk_u as *mut u32 as *mut c_void,
            &mut ow_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_logits_hist1024_s2 ABI and NcHist1024WireDevice.
        unsafe {
            self.logits_hist1024_s2
                .launch((grid_y, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    pub fn lora_add_r8_f32(
        &self,
        a: CUdeviceptr,
        b_t: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || in_dim == 0 || out_dim == 0 {
            return Ok(());
        }
        if rank == 0 || rank > NC_LORA_MAX_RANK {
            return Err(format!(
                "lora_add_r8_f32 requires rank in 1..={NC_LORA_MAX_RANK}, got {rank}"
            ));
        }
        let grid_x: u32 = if m >= 16 {
            1
        } else if out_dim <= 6144 {
            2
        } else {
            8
        };
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut a_p = a;
        let mut bt_p = b_t;
        let mut x_p = x;
        let mut y_p = y;
        let mut sc_p = d_row_scales;
        let mut m_i = to_i32(m, "m")?;
        let mut in_i = to_i32(in_dim, "in_dim")?;
        let mut out_i = to_i32(out_dim, "out_dim")?;
        let mut r_i = to_i32(rank, "rank")?;
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut bt_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut sc_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut in_i as *mut i32 as *mut c_void,
            &mut out_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_lora_add_r8_f32 ABI and rank in 1..=8 is validated.
        unsafe {
            self.lora_add_r8_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn lora_add_r8_f16(
        &self,
        a: CUdeviceptr,
        b_t: CUdeviceptr,
        x_f16: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || in_dim == 0 || out_dim == 0 {
            return Ok(());
        }
        if rank == 0 || rank > NC_LORA_MAX_RANK {
            return Err(format!(
                "lora_add_r8_f16 requires rank in 1..={NC_LORA_MAX_RANK}, got {rank}"
            ));
        }
        let grid_x: u32 = if m >= 16 {
            1
        } else if out_dim <= 6144 {
            2
        } else {
            8
        };
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut a_p = a;
        let mut bt_p = b_t;
        let mut x_p = x_f16;
        let mut y_p = y;
        let mut sc_p = d_row_scales;
        let mut m_i = to_i32(m, "m")?;
        let mut in_i = to_i32(in_dim, "in_dim")?;
        let mut out_i = to_i32(out_dim, "out_dim")?;
        let mut r_i = to_i32(rank, "rank")?;
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut bt_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut sc_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut in_i as *mut i32 as *mut c_void,
            &mut out_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_lora_add_r8_f16 ABI and rank in 1..=8 is validated.
        unsafe {
            self.lora_add_r8_f16
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn lora_add_r8_q8_1(
        &self,
        a: CUdeviceptr,
        b_t: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        y: CUdeviceptr,
        d_row_scales: CUdeviceptr,
        m: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || in_dim == 0 || out_dim == 0 {
            return Ok(());
        }
        if rank == 0 || rank > NC_LORA_MAX_RANK {
            return Err(format!(
                "lora_add_r8_q8_1 requires rank in 1..={NC_LORA_MAX_RANK}, got {rank}"
            ));
        }
        if in_dim % 32 != 0 {
            return Err(format!(
                "lora_add_r8_q8_1 requires in_dim % 32 == 0, got {in_dim}"
            ));
        }
        let grid_x: u32 = if m >= 16 {
            1
        } else if out_dim <= 6144 {
            2
        } else {
            8
        };
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut a_p = a;
        let mut bt_p = b_t;
        let mut x_p = x_q8_1;
        let mut y_p = y;
        let mut sc_p = d_row_scales;
        let mut m_i = to_i32(m, "m")?;
        let mut in_i = to_i32(in_dim, "in_dim")?;
        let mut out_i = to_i32(out_dim, "out_dim")?;
        let mut r_i = to_i32(rank, "rank")?;
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut bt_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut sc_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut in_i as *mut i32 as *mut c_void,
            &mut out_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_lora_add_r8_q8_1 ABI, in_dim % 32 == 0, and rank in 1..=8.
        unsafe {
            self.lora_add_r8_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gather_rows_f32_to_f16(
        &self,
        src: CUdeviceptr,
        row_ids: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n_rows: usize,
        dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(dim, 1024)?;
        let grid_y = to_u32_nonzero(n_rows, "n_rows")?;
        let mut s_p = src;
        let mut r_p = row_ids;
        let mut d_p = dst_f16;
        let mut nr_i = to_i32(n_rows, "n_rows")?;
        let mut dm_i = to_i32(dim, "dim")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut r_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut nr_i as *mut i32 as *mut c_void,
            &mut dm_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_gather_rows_f32_to_f16 ABI.
        unsafe {
            self.gather_rows_f32_to_f16
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gather_rows_f16(
        &self,
        src_f16: CUdeviceptr,
        row_ids: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n_rows: usize,
        dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(dim, 2048)?;
        let grid_y = to_u32_nonzero(n_rows, "n_rows")?;
        let mut s_p = src_f16;
        let mut r_p = row_ids;
        let mut d_p = dst_f16;
        let mut nr_i = to_i32(n_rows, "n_rows")?;
        let mut dm_i = to_i32(dim, "dim")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut r_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut nr_i as *mut i32 as *mut c_void,
            &mut dm_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_gather_rows_f16 ABI.
        unsafe {
            self.gather_rows_f16
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn scatter_add_weighted_f32(
        &self,
        src: CUdeviceptr,
        row_ids: CUdeviceptr,
        weights: CUdeviceptr,
        dst: CUdeviceptr,
        n_rows: usize,
        dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(dim, 1024)?;
        let grid_y = to_u32_nonzero(n_rows, "n_rows")?;
        let mut s_p = src;
        let mut r_p = row_ids;
        let mut w_p = weights;
        let mut d_p = dst;
        let mut nr_i = to_i32(n_rows, "n_rows")?;
        let mut dm_i = to_i32(dim, "dim")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut r_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut nr_i as *mut i32 as *mut c_void,
            &mut dm_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_scatter_add_weighted_f32 ABI with distinct row_ids.
        unsafe {
            self.scatter_add_weighted_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dequant_mxfp4_r4_f16(
        &self,
        w_r4: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("dequant_mxfp4_r4_f16 requires k % 32 == 0, got {k}"));
        }
        let n_groups = n.div_ceil(4);
        let total_blks = n_groups
            .checked_mul(k / 32)
            .ok_or_else(|| "dequant_mxfp4_r4_f16 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 16)?;
        let mut w_p = w_r4;
        let mut d_p = dst_f16;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_dequant_mxfp4_r4_f16 ABI and k % 32 == 0 is verified.
        unsafe {
            self.dequant_mxfp4_r4_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dequant_mxfp4_col_f16(
        &self,
        w_col: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("dequant_mxfp4_col_f16 requires k % 32 == 0, got {k}"));
        }
        let n_r_tiles = (n / 32).saturating_add(usize::from(n % 32 != 0));
        let nb_cols = k / 32;
        let grid_x = to_u32_nonzero(n_r_tiles, "n_r_tiles")?;
        let grid_y = to_u32_nonzero(nb_cols, "nb_cols")?;
        let mut w_p = w_col;
        let mut d_p = dst_f16;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_dequant_mxfp4_col_f16 ABI and k % 32 == 0 is verified.
        unsafe {
            self.dequant_mxfp4_col_f16
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dequant_mxfp4_layout_to_f16(
        &self,
        layout: Mxfp4WeightLayout,
        w_src: CUdeviceptr,
        dst_f16: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        match layout {
            Mxfp4WeightLayout::Raw => self.dequant_mxfp4_f16(w_src, dst_f16, n, k, stream),
            Mxfp4WeightLayout::Soa16 => self.dequant_mxfp4_soa16_f16(w_src, dst_f16, n, k, stream),
            Mxfp4WeightLayout::R4 => self.dequant_mxfp4_r4_f16(w_src, dst_f16, n, k, stream),
            Mxfp4WeightLayout::ColMajor => self.dequant_mxfp4_col_f16(w_src, dst_f16, n, k, stream),
        }
    }

    pub fn moe_span_expert_tc_up_f16(
        &self,
        cublas: &CublasHandle,
        spec: &SpanExpertTcSpec,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if spec.n_tok == 0 || spec.dl == 0 || spec.fe == 0 {
            return Ok(());
        }
        if spec.span_z_is_f16 {
            self.gather_rows_f16(
                spec.d_span_z,
                spec.d_row_ids,
                spec.d_z_e_f16,
                spec.n_tok,
                spec.dl,
                stream,
            )?;
        } else {
            self.gather_rows_f32_to_f16(
                spec.d_span_z,
                spec.d_row_ids,
                spec.d_z_e_f16,
                spec.n_tok,
                spec.dl,
                stream,
            )?;
        }
        self.dequant_mxfp4_layout_to_f16(
            spec.up_layout,
            spec.d_w_up,
            spec.d_w_f16,
            spec.fe,
            spec.dl,
            stream,
        )?;
        cublas.gemm_f16_tn_f32(
            spec.d_w_f16,
            spec.d_z_e_f16,
            spec.d_mid_f32,
            spec.n_tok,
            spec.fe,
            spec.dl,
            stream,
        )?;
        let mid_elems = spec
            .n_tok
            .checked_mul(spec.fe)
            .ok_or_else(|| "moe_span_expert_tc_up_f16 mid_elems overflow".to_string())?;
        self.relu2_tanh16_to_f16(
            spec.d_mid_f32,
            spec.d_mid_f16,
            mid_elems,
            spec.relu2_clamp,
            stream,
        )
    }

    pub fn moe_span_expert_tc_down_f16(
        &self,
        cublas: &CublasHandle,
        spec: &SpanExpertTcSpec,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if spec.n_tok == 0 || spec.dl == 0 || spec.fe == 0 {
            return Ok(());
        }
        self.dequant_mxfp4_layout_to_f16(
            spec.down_layout,
            spec.d_w_down,
            spec.d_w_f16,
            spec.dl,
            spec.fe,
            stream,
        )?;
        cublas.gemm_f16_tn_f32(
            spec.d_w_f16,
            spec.d_mid_f16,
            spec.d_out_e_f32,
            spec.n_tok,
            spec.dl,
            spec.fe,
            stream,
        )?;
        self.scatter_add_weighted_f32(
            spec.d_out_e_f32,
            spec.d_row_ids,
            spec.d_weights,
            spec.d_span_y_lat,
            spec.n_tok,
            spec.dl,
            stream,
        )
    }

    pub fn moe_span_expert_tc_f16(
        &self,
        cublas: &CublasHandle,
        spec: &SpanExpertTcSpec,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.moe_span_expert_tc_up_f16(cublas, spec, stream)?;
        self.moe_span_expert_tc_down_f16(cublas, spec, stream)
    }

    pub fn moe_grouped4_mxfp4_up_relu2_q8(
        &self,
        descs: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        n_descs: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut x_p = x_q8_1;
        let mut mid_p = mid_q8_1;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped4 up requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = n_descs
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_grouped4_mxfp4_soa16_up tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter types match k_nc_moe_grouped4_mxfp4_soa16_up_relu2_q8 ABI.
            return unsafe {
                self.moe_grouped4_mxfp4_soa16_up_relu2_q8
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_grouped4 up requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let total_tiles = n_descs
            .checked_mul(fe / 32)
            .ok_or_else(|| "moe_grouped4_mxfp4_up tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter types match k_nc_moe_grouped4_mxfp4_up_relu2_q8 ABI.
        unsafe {
            self.moe_grouped4_mxfp4_up_relu2_q8
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_grouped4_mxfp4_down_det(
        &self,
        descs: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        tmp_down: CUdeviceptr,
        n_descs: usize,
        top_k: usize,
        dl: usize,
        fe: usize,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || dl == 0 || fe == 0 || top_k == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut mid_p = mid_q8_1;
        let mut dst_p = tmp_down;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut dst_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        if soa16 {
            if dl % 16 != 0 || fe % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped4 down requires dl % 16 == 0 and fe % 256 == 0, got dl={dl} fe={fe}"
                ));
            }
            let n_tiles_n = dl.saturating_add(127) / 128;
            let total_tiles = n_descs
                .checked_mul(n_tiles_n)
                .ok_or_else(|| "moe_grouped4_mxfp4_soa16_down tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter types match k_nc_moe_grouped4_mxfp4_soa16_down_det ABI.
            return unsafe {
                self.moe_grouped4_mxfp4_soa16_down_det
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 {
            return Err(format!(
                "raw moe_grouped4 down requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(7) / 8;
        let total_tiles = n_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped4_mxfp4_down tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter types match k_nc_moe_grouped4_mxfp4_down_det ABI.
        unsafe {
            self.moe_grouped4_mxfp4_down_det
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_grouped4_mxfp4_up_relu2_q8_devcount(
        &self,
        descs: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        d_n_descs: CUdeviceptr,
        max_descs: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if max_descs == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut x_p = x_q8_1;
        let mut mid_p = mid_q8_1;
        let mut nd_p = d_n_descs;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped4_devcount up requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = max_descs
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_grouped4_soa16_up_devcount tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_soa16_up_relu2_q8_devcount ABI.
            return unsafe {
                self.moe_grouped4_mxfp4_soa16_up_relu2_q8_devcount
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_grouped4_devcount up requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let total_tiles = max_descs
            .checked_mul(fe / 32)
            .ok_or_else(|| "moe_grouped4_up_devcount tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_up_relu2_q8_devcount ABI.
        unsafe {
            self.moe_grouped4_mxfp4_up_relu2_q8_devcount
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_grouped4_mxfp4_down_det_devcount(
        &self,
        descs: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        tmp_down: CUdeviceptr,
        d_n_descs: CUdeviceptr,
        max_descs: usize,
        top_k: usize,
        dl: usize,
        fe: usize,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if max_descs == 0 || dl == 0 || fe == 0 || top_k == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut mid_p = mid_q8_1;
        let mut dst_p = tmp_down;
        let mut nd_p = d_n_descs;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut dst_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        if soa16 {
            if dl % 16 != 0 || fe % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped4_devcount down requires dl % 16 == 0 and fe % 256 == 0, got dl={dl} fe={fe}"
                ));
            }
            let n_tiles_n = dl.saturating_add(127) / 128;
            let total_tiles = max_descs
                .checked_mul(n_tiles_n)
                .ok_or_else(|| "moe_grouped4_soa16_down_devcount tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_soa16_down_det_devcount ABI.
            return unsafe {
                self.moe_grouped4_mxfp4_soa16_down_det_devcount
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 {
            return Err(format!(
                "raw moe_grouped4_devcount down requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(7) / 8;
        let total_tiles = max_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped4_down_devcount tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_down_det_devcount ABI.
        unsafe {
            self.moe_grouped4_mxfp4_down_det_devcount
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_plan_and_publish_grouped4(
        &self,
        args: &MoePlanPublishGrouped4Args,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if args.m == 0 || args.m > NC_MOE_GROUP4_MAX {
            return Err(format!(
                "moe_plan_and_publish_grouped4 requires m in 1..={NC_MOE_GROUP4_MAX}, got {}",
                args.m
            ));
        }
        if args.top_k == 0 || args.top_k > NC_MOE_TOPK_MAX {
            return Err(format!(
                "moe_plan_and_publish_grouped4 requires top_k in 1..={NC_MOE_TOPK_MAX}, got {}",
                args.top_k
            ));
        }
        if args.n_expert == 0 || args.dl == 0 {
            return Err(format!(
                "moe_plan_and_publish_grouped4 requires n_expert > 0 and dl > 0, got n_expert={} dl={}",
                args.n_expert, args.dl
            ));
        }
        let mut ids_p = args.d_moe_ids;
        let mut wts_p = args.d_moe_weights;
        let mut z_p = args.d_z_lat;
        let mut tbl_p = args.d_vram_layer_table;
        let mut descs_p = args.d_group4_descs;
        let mut nd_p = args.d_n_descs;
        let mut hm_p = args.d_hit_masks;
        let mut has_p = args.d_has_cpu;
        let mut io_z_p = args.io_z_lat;
        let mut io_e_p = args.io_miss_eids;
        let mut io_t_p = args.io_miss_toks;
        let mut io_w_p = args.io_miss_weights;
        let mut io_nm_p = args.io_n_misses;
        let mut io_r_p = args.io_ready;
        let mut io_d_p = args.io_done;
        let mut up_b = args.up_bytes;
        let mut tag = args.task_tag;
        let mut m_i = to_i32(args.m, "m")?;
        let mut tk_i = to_i32(args.top_k, "top_k")?;
        let mut ne_i = to_i32(args.n_expert, "n_expert")?;
        let mut dl_i = to_i32(args.dl, "dl")?;
        let mut params = [
            &mut ids_p as *mut u64 as *mut c_void,
            &mut wts_p as *mut u64 as *mut c_void,
            &mut z_p as *mut u64 as *mut c_void,
            &mut tbl_p as *mut u64 as *mut c_void,
            &mut descs_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut hm_p as *mut u64 as *mut c_void,
            &mut has_p as *mut u64 as *mut c_void,
            &mut io_z_p as *mut u64 as *mut c_void,
            &mut io_e_p as *mut u64 as *mut c_void,
            &mut io_t_p as *mut u64 as *mut c_void,
            &mut io_w_p as *mut u64 as *mut c_void,
            &mut io_nm_p as *mut u64 as *mut c_void,
            &mut io_r_p as *mut u64 as *mut c_void,
            &mut io_d_p as *mut u64 as *mut c_void,
            &mut up_b as *mut u64 as *mut c_void,
            &mut tag as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut ne_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_plan_and_publish_grouped4 ABI and bounds are verified.
        unsafe {
            self.moe_plan_and_publish_grouped4
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_coexec_r4_up_relu2_q8(
        &self,
        w_r4: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        tok_ids: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        m_cnt: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m_cnt == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "moe_coexec_r4_up_relu2_q8 requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let grid_x = to_u32_nonzero(fe / 32, "fe_tiles")?;
        let mut w_p = w_r4;
        let mut x_p = x_q8_1;
        let mut t_p = tok_ids;
        let mut mid_p = mid_q8_1;
        let mut mc_i = to_i32(m_cnt, "m_cnt")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut t_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut mc_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_coexec_r4_up_relu2_q8 ABI and 32-alignment is verified.
        unsafe {
            self.moe_coexec_r4_up_relu2_q8
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_coexec_col_down_det(
        &self,
        w_col: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        weights: CUdeviceptr,
        out_tok_ids: CUdeviceptr,
        y_lat: CUdeviceptr,
        m_cnt: usize,
        dl: usize,
        fe: usize,
        add_to_dst: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m_cnt == 0 || dl == 0 || fe == 0 {
            return Ok(());
        }
        if fe % 32 != 0 {
            return Err(format!(
                "moe_coexec_col_down_det requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let grid_x = div_ceil_u32(dl, 32)?;
        let grid_y = div_ceil_u32(m_cnt, 4)?;
        let mut w_p = w_col;
        let mut mid_p = mid_q8_1;
        let mut wt_p = weights;
        let mut ot_p = out_tok_ids;
        let mut y_p = y_lat;
        let mut mc_i = to_i32(m_cnt, "m_cnt")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut add_i = i32::from(add_to_dst);
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut wt_p as *mut u64 as *mut c_void,
            &mut ot_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut mc_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut add_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_coexec_col_down_det ABI and fe % 32 == 0 is verified.
        unsafe {
            self.moe_coexec_col_down_det
                .launch((grid_x, grid_y, 1), (32, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_grouped8_mxfp4_up_relu2_q8_devcount(
        &self,
        descs: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        d_n_descs: CUdeviceptr,
        max_descs: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if max_descs == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut x_p = x_q8_1;
        let mut mid_p = mid_q8_1;
        let mut nd_p = d_n_descs;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped8_devcount up requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = max_descs
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_grouped8_soa16_up_devcount tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_soa16_up_relu2_q8_devcount ABI.
            return unsafe {
                self.moe_grouped8_mxfp4_soa16_up_relu2_q8_devcount
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_grouped8_devcount up requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let total_tiles = max_descs
            .checked_mul(fe / 32)
            .ok_or_else(|| "moe_grouped8_up_devcount tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_up_relu2_q8_devcount ABI.
        unsafe {
            self.moe_grouped8_mxfp4_up_relu2_q8_devcount
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_grouped8_mxfp4_down_det_devcount(
        &self,
        descs: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        tmp_down: CUdeviceptr,
        d_n_descs: CUdeviceptr,
        max_descs: usize,
        top_k: usize,
        dl: usize,
        fe: usize,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if max_descs == 0 || dl == 0 || fe == 0 || top_k == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut mid_p = mid_q8_1;
        let mut dst_p = tmp_down;
        let mut nd_p = d_n_descs;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut dst_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        if soa16 {
            if dl % 16 != 0 || fe % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped8_devcount down requires dl % 16 == 0 and fe % 256 == 0, got dl={dl} fe={fe}"
                ));
            }
            let n_tiles_n = dl.saturating_add(127) / 128;
            let total_tiles = max_descs
                .checked_mul(n_tiles_n)
                .ok_or_else(|| "moe_grouped8_soa16_down_devcount tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_soa16_down_det_devcount ABI.
            return unsafe {
                self.moe_grouped8_mxfp4_soa16_down_det_devcount
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 {
            return Err(format!(
                "raw moe_grouped8_devcount down requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(7) / 8;
        let total_tiles = max_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped8_down_devcount tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_down_det_devcount ABI.
        unsafe {
            self.moe_grouped8_mxfp4_down_det_devcount
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_plan_and_publish(
        &self,
        args: &MoePlanPublishM1Args,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if args.top_k == 0 || args.top_k > NC_MOE_TOPK_MAX {
            return Err(format!(
                "moe_plan_and_publish requires top_k in 1..={NC_MOE_TOPK_MAX}, got {}",
                args.top_k
            ));
        }
        if args.n_expert == 0 || args.dl == 0 {
            return Err(format!(
                "moe_plan_and_publish requires n_expert > 0 and dl > 0, got n_expert={} dl={}",
                args.n_expert, args.dl
            ));
        }
        let mut ids_p = args.d_moe_ids;
        let mut wts_p = args.d_moe_weights;
        let mut z_p = args.d_z_lat;
        let mut tbl_p = args.d_vram_layer_table;
        let mut desc_p = args.d_moe_desc;
        let mut has_p = args.d_has_cpu;
        let mut io_z_p = args.io_z_lat;
        let mut io_e_p = args.io_miss_eids;
        let mut io_t_p = args.io_miss_toks;
        let mut io_w_p = args.io_miss_weights;
        let mut io_nm_p = args.io_n_misses;
        let mut io_r_p = args.io_ready;
        let mut io_d_p = args.io_done;
        let mut up_b = args.up_bytes;
        let mut tag = args.task_tag;
        let mut tk_i = to_i32(args.top_k, "top_k")?;
        let mut ne_i = to_i32(args.n_expert, "n_expert")?;
        let mut dl_i = to_i32(args.dl, "dl")?;
        let mut params = [
            &mut ids_p as *mut u64 as *mut c_void,
            &mut wts_p as *mut u64 as *mut c_void,
            &mut z_p as *mut u64 as *mut c_void,
            &mut tbl_p as *mut u64 as *mut c_void,
            &mut desc_p as *mut u64 as *mut c_void,
            &mut has_p as *mut u64 as *mut c_void,
            &mut io_z_p as *mut u64 as *mut c_void,
            &mut io_e_p as *mut u64 as *mut c_void,
            &mut io_t_p as *mut u64 as *mut c_void,
            &mut io_w_p as *mut u64 as *mut c_void,
            &mut io_nm_p as *mut u64 as *mut c_void,
            &mut io_r_p as *mut u64 as *mut c_void,
            &mut io_d_p as *mut u64 as *mut c_void,
            &mut up_b as *mut u64 as *mut c_void,
            &mut tag as *mut u64 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut ne_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_plan_and_publish ABI and top_k in 1..=16 is verified.
        unsafe {
            self.moe_plan_and_publish
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_plan_and_publish_grouped8(
        &self,
        args: &MoePlanPublishGrouped8Args,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if args.m == 0 || args.m > NC_MOE_GROUP8_MAX {
            return Err(format!(
                "moe_plan_and_publish_grouped8 requires m in 1..={NC_MOE_GROUP8_MAX}, got {}",
                args.m
            ));
        }
        if args.top_k == 0 || args.top_k > NC_MOE_TOPK_MAX {
            return Err(format!(
                "moe_plan_and_publish_grouped8 requires top_k in 1..={NC_MOE_TOPK_MAX}, got {}",
                args.top_k
            ));
        }
        if args.n_expert == 0 || args.dl == 0 {
            return Err(format!(
                "moe_plan_and_publish_grouped8 requires n_expert > 0 and dl > 0, got n_expert={} dl={}",
                args.n_expert, args.dl
            ));
        }
        let mut ids_p = args.d_moe_ids;
        let mut wts_p = args.d_moe_weights;
        let mut z_p = args.d_z_lat;
        let mut tbl_p = args.d_vram_layer_table;
        let mut descs_p = args.d_group8_descs;
        let mut nd_p = args.d_n_descs;
        let mut hm_p = args.d_hit_masks;
        let mut has_p = args.d_has_cpu;
        let mut io_z_p = args.io_z_lat;
        let mut io_e_p = args.io_miss_eids;
        let mut io_t_p = args.io_miss_toks;
        let mut io_w_p = args.io_miss_weights;
        let mut io_nm_p = args.io_n_misses;
        let mut io_r_p = args.io_ready;
        let mut io_d_p = args.io_done;
        let mut up_b = args.up_bytes;
        let mut tag = args.task_tag;
        let mut m_i = to_i32(args.m, "m")?;
        let mut tk_i = to_i32(args.top_k, "top_k")?;
        let mut ne_i = to_i32(args.n_expert, "n_expert")?;
        let mut dl_i = to_i32(args.dl, "dl")?;
        let mut params = [
            &mut ids_p as *mut u64 as *mut c_void,
            &mut wts_p as *mut u64 as *mut c_void,
            &mut z_p as *mut u64 as *mut c_void,
            &mut tbl_p as *mut u64 as *mut c_void,
            &mut descs_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut hm_p as *mut u64 as *mut c_void,
            &mut has_p as *mut u64 as *mut c_void,
            &mut io_z_p as *mut u64 as *mut c_void,
            &mut io_e_p as *mut u64 as *mut c_void,
            &mut io_t_p as *mut u64 as *mut c_void,
            &mut io_w_p as *mut u64 as *mut c_void,
            &mut io_nm_p as *mut u64 as *mut c_void,
            &mut io_r_p as *mut u64 as *mut c_void,
            &mut io_d_p as *mut u64 as *mut c_void,
            &mut up_b as *mut u64 as *mut c_void,
            &mut tag as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut ne_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_plan_and_publish_grouped8 ABI and bounds are verified.
        unsafe {
            self.moe_plan_and_publish_grouped8
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_reduce_routed_norm_from_mapped_desc_guarded_f32(
        &self,
        tmp_down: CUdeviceptr,
        desc: CUdeviceptr,
        mapped_cpu_miss_lat: CUdeviceptr,
        d_has_cpu: CUdeviceptr,
        ffn_routed_norm: CUdeviceptr,
        y_lat_out: CUdeviceptr,
        y_lat_q8_1: CUdeviceptr,
        dl: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if dl == 0 {
            return Ok(());
        }
        if y_lat_q8_1 != 0 && dl % 32 != 0 {
            return Err(format!(
                "moe_reduce_routed_norm_from_mapped_desc_guarded_f32 Q8_1 requires dl % 32 == 0, got {dl}"
            ));
        }
        let mut td_p = tmp_down;
        let mut ds_p = desc;
        let mut cm_p = mapped_cpu_miss_lat;
        let mut hc_p = d_has_cpu;
        let mut rn_p = ffn_routed_norm;
        let mut o_p = y_lat_out;
        let mut oq_p = y_lat_q8_1;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut e_f = eps;
        let mut params = [
            &mut td_p as *mut u64 as *mut c_void,
            &mut ds_p as *mut u64 as *mut c_void,
            &mut cm_p as *mut u64 as *mut c_void,
            &mut hc_p as *mut u64 as *mut c_void,
            &mut rn_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_reduce_routed_norm_from_mapped_desc_guarded_f32 ABI.
        unsafe {
            self.moe_reduce_routed_norm_from_mapped_desc_guarded_f32
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn moe_reduce_routed_norm_from_mapped_guarded_f32(
        &self,
        tmp_down: CUdeviceptr,
        hit_masks: CUdeviceptr,
        mapped_cpu_miss_lat: CUdeviceptr,
        d_has_cpu: CUdeviceptr,
        ffn_routed_norm: CUdeviceptr,
        y_lat_out: CUdeviceptr,
        m: usize,
        top_k: usize,
        dl: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || dl == 0 {
            return Ok(());
        }
        if top_k > 32 {
            return Err(format!(
                "moe_reduce_routed_norm_from_mapped_guarded_f32 top_k={top_k} > 32"
            ));
        }
        let mut td_p = tmp_down;
        let mut hm_p = hit_masks;
        let mut cm_p = mapped_cpu_miss_lat;
        let mut hc_p = d_has_cpu;
        let mut rn_p = ffn_routed_norm;
        let mut o_p = y_lat_out;
        let mut m_i = to_i32(m, "m")?;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut e_f = eps;
        let mut params = [
            &mut td_p as *mut u64 as *mut c_void,
            &mut hm_p as *mut u64 as *mut c_void,
            &mut cm_p as *mut u64 as *mut c_void,
            &mut hc_p as *mut u64 as *mut c_void,
            &mut rn_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_reduce_routed_norm_from_mapped_guarded_f32 ABI.
        unsafe {
            self.moe_reduce_routed_norm_from_mapped_guarded_f32.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn repack_mxfp4_col_major(
        &self,
        src_raw: CUdeviceptr,
        dst_col: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!(
                "repack_mxfp4_col_major requires k % 32 == 0, got n={n} k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 32)?;
        let grid_y = to_u32_nonzero(k / 32, "nb_cols")?;
        let mut s_p = src_raw;
        let mut d_p = dst_col;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_repack_mxfp4_col_major ABI and k % 32 == 0 is verified.
        unsafe {
            self.repack_mxfp4_col_major
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn relu2_build_mask_f32(
        &self,
        x_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        union_mask: CUdeviceptr,
        sum_y_sub: CUdeviceptr,
        m: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("relu2_build_mask_f32 requires k % 32 == 0, got k={k}"));
        }
        let grid_x = div_ceil_u32(k / 32, 8)?;
        let mut x_p = x_f32;
        let mut mm_p = mid_mask;
        let mut um_p = union_mask;
        let mut sy_p = sum_y_sub;
        let mut m_i = to_i32(m, "m")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut um_p as *mut u64 as *mut c_void,
            &mut sy_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_relu2_build_mask_f32 ABI and k % 32 == 0 is verified.
        unsafe {
            self.relu2_build_mask_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_col_q8_0_sparse_f32(
        &self,
        w_col: CUdeviceptr,
        x_f32: CUdeviceptr,
        union_mask: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 8 || k % 32 != 0 {
            return Err(format!(
                "gemv_col_q8_0_sparse_f32 requires m in 1..=8 and k % 32 == 0, got m={m} k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 32)?;
        let mut w_p = w_col;
        let mut x_p = x_f32;
        let mut u_p = union_mask;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut u_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        if m <= 4 {
            // SAFETY: Parameter layout matches k_nc_gemv_col_q8_0_sparse_f32 ABI with m <= 4 and k % 32 == 0.
            unsafe {
                self.gemv_col_q8_0_sparse_f32
                    .launch((grid_x, 1, 1), (32, 1, 1), 0, stream, &mut params)
            }
        } else {
            // SAFETY: Parameter layout matches k_nc_gemv_col_q8_0_sparse_m8_f32 ABI with m <= 8 and k % 32 == 0.
            unsafe {
                self.gemv_col_q8_0_sparse_m8_f32
                    .launch((grid_x, 1, 1), (32, 1, 1), 0, stream, &mut params)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_col_q4_k_sparse_f32(
        &self,
        w_col: CUdeviceptr,
        x_f32: CUdeviceptr,
        union_mask: CUdeviceptr,
        sum_y_sub: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 8 || k % 256 != 0 {
            return Err(format!(
                "gemv_col_q4_k_sparse_f32 requires m in 1..=8 and k % 256 == 0, got m={m} k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 64)?;
        let mut w_p = w_col;
        let mut x_p = x_f32;
        let mut u_p = union_mask;
        let mut s_p = sum_y_sub;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut u_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        if m <= 4 {
            // SAFETY: Parameter layout matches k_nc_gemv_col_q4_k_sparse_f32 ABI with m <= 4 and k % 256 == 0.
            unsafe {
                self.gemv_col_q4_k_sparse_f32
                    .launch((grid_x, 1, 1), (32, 1, 1), 0, stream, &mut params)
            }
        } else {
            // SAFETY: Parameter layout matches k_nc_gemv_col_q4_k_sparse_m8_f32 ABI with m <= 8 and k % 256 == 0.
            unsafe {
                self.gemv_col_q4_k_sparse_m8_f32
                    .launch((grid_x, 1, 1), (32, 1, 1), 0, stream, &mut params)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_col_bf16_sparse_f32(
        &self,
        w_col: CUdeviceptr,
        x_f32: CUdeviceptr,
        union_mask: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 8 || k % 32 != 0 {
            return Err(format!(
                "gemv_col_bf16_sparse_f32 requires m in 1..=8 and k % 32 == 0, got m={m} k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 64)?;
        let mut w_p = w_col;
        let mut x_p = x_f32;
        let mut u_p = union_mask;
        let mut y_p = y_f32;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut u_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        if m <= 4 {
            // SAFETY: Parameter layout matches k_nc_gemv_col_bf16_sparse_f32 ABI with m <= 4 and k % 32 == 0.
            unsafe {
                self.gemv_col_bf16_sparse_f32
                    .launch((grid_x, 1, 1), (64, 1, 1), 0, stream, &mut params)
            }
        } else {
            // SAFETY: Parameter layout matches k_nc_gemv_col_bf16_sparse_m8_f32 ABI with m <= 8 and k % 32 == 0.
            unsafe {
                self.gemv_col_bf16_sparse_m8_f32
                    .launch((grid_x, 1, 1), (64, 1, 1), 0, stream, &mut params)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_q8_0_col_f16(
        &self,
        w_col: CUdeviceptr,
        dst_f16: CUdeviceptr,
        row_start: usize,
        tn: usize,
        total_n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if tn == 0 || total_n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 || row_start.saturating_add(tn) > total_n {
            return Err(format!(
                "dequant_q8_0_col_f16 invalid args row_start={row_start} tn={tn} total_n={total_n} k={k}"
            ));
        }
        let grid_x = div_ceil_u32(tn, 32)?;
        let grid_y = to_u32_nonzero(k / 32, "nb_cols")?;
        let mut w_p = w_col;
        let mut d_p = dst_f16;
        let mut rs_i = to_i32(row_start, "row_start")?;
        let mut tn_i = to_i32(tn, "tn")?;
        let mut n_i = to_i32(total_n, "total_n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut tn_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_dequant_q8_0_col_f16 ABI and bounds are checked above.
        unsafe {
            self.dequant_q8_0_col_f16
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_q4_k_col_f16(
        &self,
        w_col: CUdeviceptr,
        dst_f16: CUdeviceptr,
        row_start: usize,
        tn: usize,
        total_n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if tn == 0 || total_n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 || row_start.saturating_add(tn) > total_n {
            return Err(format!(
                "dequant_q4_k_col_f16 invalid args row_start={row_start} tn={tn} total_n={total_n} k={k}"
            ));
        }
        let grid_x = div_ceil_u32(tn, 32)?;
        let grid_y = to_u32_nonzero(k / 32, "nb32")?;
        let mut w_p = w_col;
        let mut d_p = dst_f16;
        let mut rs_i = to_i32(row_start, "row_start")?;
        let mut tn_i = to_i32(tn, "tn")?;
        let mut n_i = to_i32(total_n, "total_n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut tn_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_dequant_q4_k_col_f16 ABI and bounds are checked above.
        unsafe {
            self.dequant_q4_k_col_f16
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_bf16_col_f16(
        &self,
        w_col: CUdeviceptr,
        dst_f16_kn: CUdeviceptr,
        row_start: usize,
        tn: usize,
        total_n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if tn == 0 || total_n == 0 || k == 0 {
            return Ok(());
        }
        if row_start.saturating_add(tn) > total_n {
            return Err(format!(
                "dequant_bf16_col_f16 invalid args row_start={row_start} tn={tn} total_n={total_n} k={k}"
            ));
        }
        let grid_x = div_ceil_u32(tn, 256)?;
        let grid_y = to_u32_nonzero(k.min(256), "k_grid")?;
        let mut w_p = w_col;
        let mut d_p = dst_f16_kn;
        let mut rs_i = to_i32(row_start, "row_start")?;
        let mut tn_i = to_i32(tn, "tn")?;
        let mut n_i = to_i32(total_n, "total_n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut tn_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_dequant_bf16_col_f16 ABI and bounds are checked above.
        unsafe {
            self.dequant_bf16_col_f16
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_col_q8_0_tc_1pass(
        &self,
        cublas: &CublasHandle,
        w_col: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("gemm_col_q8_0_tc_1pass requires k % 32 == 0, got {k}"));
        }
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| "gemm_col_q8_0_tc_1pass x_elems overflow".to_string())?;
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 32 && raw_tile < n {
            raw_tile & !31usize
        } else if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_col_q8_0_tc_1pass w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            self.dequant_q8_0_col_f16(w_col, w_f16_stage, row0, tn, n, k, stream)?;
            if tn == n {
                cublas.gemm_f16_tn_f32(w_f16_stage, x_f16_stage, y_f32, m, n, k, stream)?;
            } else {
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    tn,
                    m,
                    k,
                    1.0,
                    w_f16_stage,
                    k,
                    0,
                    x_f16_stage,
                    k,
                    0,
                    0.0,
                    y_f32 + (row0 * 4) as u64,
                    CUDA_R_32F,
                    n,
                    0,
                    1,
                    stream,
                )?;
            }
            row0 += tn;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_col_q4_k_tc_1pass(
        &self,
        cublas: &CublasHandle,
        w_col: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemm_col_q4_k_tc_1pass requires k % 256 == 0, got {k}"));
        }
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| "gemm_col_q4_k_tc_1pass x_elems overflow".to_string())?;
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 32 && raw_tile < n {
            raw_tile & !31usize
        } else if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_col_q4_k_tc_1pass w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            self.dequant_q4_k_col_f16(w_col, w_f16_stage, row0, tn, n, k, stream)?;
            if tn == n {
                cublas.gemm_f16_tn_f32(w_f16_stage, x_f16_stage, y_f32, m, n, k, stream)?;
            } else {
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    tn,
                    m,
                    k,
                    1.0,
                    w_f16_stage,
                    k,
                    0,
                    x_f16_stage,
                    k,
                    0,
                    0.0,
                    y_f32 + (row0 * 4) as u64,
                    CUDA_R_32F,
                    n,
                    0,
                    1,
                    stream,
                )?;
            }
            row0 += tn;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_col_bf16_tc_split2_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_col: CUdeviceptr,
        x_f16_hi: CUdeviceptr,
        x_f16_lo: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_col_bf16_tc_split2 w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            if row0 == 0 && tn == n {
                let n_elems = n
                    .checked_mul(k)
                    .ok_or_else(|| "gemm_col_bf16_tc n_elems overflow".to_string())?;
                self.bf16_to_f16(w_col, w_f16_stage, n_elems as u64, stream)?;
            } else {
                self.dequant_bf16_col_f16(w_col, w_f16_stage, row0, tn, n, k, stream)?;
            }
            let y_tile = y_f32 + (row0 * 4) as u64;
            cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                tn,
                m,
                k,
                8.0,
                w_f16_stage,
                tn,
                0,
                x_f16_hi,
                k,
                0,
                0.0,
                y_tile,
                CUDA_R_32F,
                n,
                0,
                1,
                stream,
            )?;
            cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                tn,
                m,
                k,
                8.0 / 2048.0,
                w_f16_stage,
                tn,
                0,
                x_f16_lo,
                k,
                0,
                1.0,
                y_tile,
                CUDA_R_32F,
                n,
                0,
                1,
                stream,
            )?;
            row0 += tn;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_col_bf16_tc(
        &self,
        cublas: &CublasHandle,
        w_col: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_f16_stage: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| "gemm_col_bf16_tc x_elems overflow".to_string())?;
        let x_lo_reserve = x_elems.saturating_add(7) & !7usize;
        let max_x_lo = w_stage_elems / 2;
        let raw_m_step =
            if x_lo_reserve <= max_x_lo && w_stage_elems >= x_lo_reserve.saturating_add(k) {
                m
            } else {
                (max_x_lo / k).min(m)
            };
        let m_step = if raw_m_step >= 16 && raw_m_step < m {
            raw_m_step & !15usize
        } else {
            raw_m_step
        };
        if m_step > 0 {
            let mut m0 = 0usize;
            let mut can_split2 = true;
            while m0 < m {
                let mc = m_step.min(m - m0);
                let sub_x_elems = mc
                    .checked_mul(k)
                    .ok_or_else(|| "gemm_col_bf16_tc sub_x_elems overflow".to_string())?;
                let sub_reserve = sub_x_elems.saturating_add(7) & !7usize;
                if w_stage_elems < sub_reserve.saturating_add(k) {
                    can_split2 = false;
                    break;
                }
                let w_sub_elems = (w_stage_elems - sub_reserve) & !7usize;
                if w_sub_elems < k {
                    can_split2 = false;
                    break;
                }
                let x_lo_ptr = w_f16_stage + (w_sub_elems * 2) as u64;
                let x_off = m0
                    .checked_mul(k)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| "gemm_col_bf16_tc x offset overflow".to_string())?;
                let y_off = m0
                    .checked_mul(n)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| "gemm_col_bf16_tc y offset overflow".to_string())?;
                self.f32_to_f16_split2(
                    x_f32 + x_off as u64,
                    x_f16_stage,
                    x_lo_ptr,
                    sub_x_elems as u64,
                    stream,
                )?;
                self.gemm_col_bf16_tc_split2_from_f16_x(
                    cublas,
                    w_col,
                    x_f16_stage,
                    x_lo_ptr,
                    w_f16_stage,
                    y_f32 + y_off as u64,
                    mc,
                    n,
                    k,
                    w_sub_elems,
                    stream,
                )?;
                m0 += mc;
            }
            if can_split2 {
                return Ok(());
            }
        }
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        let eff_stage = w_stage_elems.min(NEMOCHONK_L2_W_TILE_MAX_ELEMS.max(k));
        let raw_tile = (eff_stage / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "gemm_col_bf16_tc w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            if row0 == 0 && tn == n {
                let n_elems = n
                    .checked_mul(k)
                    .ok_or_else(|| "gemm_col_bf16_tc n_elems overflow".to_string())?;
                self.bf16_to_f16(w_col, w_f16_stage, n_elems as u64, stream)?;
            } else {
                self.dequant_bf16_col_f16(w_col, w_f16_stage, row0, tn, n, k, stream)?;
            }
            cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                tn,
                m,
                k,
                1.0,
                w_f16_stage,
                tn,
                0,
                x_f16_stage,
                k,
                0,
                0.0,
                y_f32 + (row0 * 4) as u64,
                CUDA_R_32F,
                n,
                0,
                1,
                stream,
            )?;
            row0 += tn;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_mxfp4_up_relu2_sparse(
        &self,
        desc: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        n_hits: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_hits == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        if n_hits > NC_MOE_TOPK_MAX {
            return Err(format!(
                "moe_topk_mxfp4_up_relu2_sparse n_hits={n_hits} exceeds {NC_MOE_TOPK_MAX}"
            ));
        }
        let mut d_p = desc;
        let mut x_p = x_q8_1;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_topk up sparse requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = n_hits
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_topk_mxfp4_soa16_up_sparse tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter layout matches k_nc_moe_topk_mxfp4_soa16_up_relu2_sparse ABI.
            return unsafe {
                self.moe_topk_mxfp4_soa16_up_relu2_sparse
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_topk up sparse requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let grid_x = to_u32_nonzero(fe / 32, "n_q8")?;
        let grid_y = to_u32_nonzero(n_hits, "n_hits")?;
        // SAFETY: Parameter layout matches k_nc_moe_topk_mxfp4_up_relu2_sparse ABI.
        unsafe {
            self.moe_topk_mxfp4_up_relu2_sparse
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_mxfp4_col_sparse_down(
        &self,
        desc: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        tmp_down: CUdeviceptr,
        n_hits: usize,
        dl: usize,
        fe: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_hits == 0 || dl == 0 || fe == 0 {
            return Ok(());
        }
        if n_hits > NC_MOE_TOPK_MAX || fe % 32 != 0 {
            return Err(format!(
                "moe_topk_mxfp4_col_sparse_down invalid n_hits={n_hits} fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(127) / 128;
        let total_tiles = n_hits
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_topk_mxfp4_col_sparse_down tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(544), "grid_x")?;
        let mut d_p = desc;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut td_p = tmp_down;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut td_p as *mut u64 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_topk_mxfp4_col_sparse_down ABI and fe % 32 == 0.
        unsafe {
            self.moe_topk_mxfp4_col_sparse_down
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped4_mxfp4_up_relu2_sparse(
        &self,
        descs: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        n_descs: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut x_p = x_q8_1;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped4 up sparse requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = n_descs
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_grouped4_soa16_up_sparse tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_soa16_up_relu2_sparse ABI.
            return unsafe {
                self.moe_grouped4_mxfp4_soa16_up_relu2_sparse
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_grouped4 up sparse requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let total_tiles = n_descs
            .checked_mul(fe / 32)
            .ok_or_else(|| "moe_grouped4_up_sparse tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_up_relu2_sparse ABI.
        unsafe {
            self.moe_grouped4_mxfp4_up_relu2_sparse
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped4_mxfp4_up_relu2_sparse_devcount(
        &self,
        descs: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        d_n_descs: CUdeviceptr,
        max_descs: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if max_descs == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut x_p = x_q8_1;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut nd_p = d_n_descs;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped4_devcount up sparse requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = max_descs
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_grouped4_soa16_up_sparse_devcount tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_soa16_up_relu2_sparse_devcount ABI.
            return unsafe {
                self.moe_grouped4_mxfp4_soa16_up_relu2_sparse_devcount
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_grouped4_devcount up sparse requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let total_tiles = max_descs
            .checked_mul(fe / 32)
            .ok_or_else(|| "moe_grouped4_up_sparse_devcount tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_up_relu2_sparse_devcount ABI.
        unsafe {
            self.moe_grouped4_mxfp4_up_relu2_sparse_devcount
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped4_mxfp4_col_sparse_down(
        &self,
        descs: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        tmp_down: CUdeviceptr,
        n_descs: usize,
        top_k: usize,
        dl: usize,
        fe: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || dl == 0 || fe == 0 || top_k == 0 {
            return Ok(());
        }
        if fe % 32 != 0 {
            return Err(format!(
                "moe_grouped4_mxfp4_col_sparse_down requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(127) / 128;
        let total_tiles = n_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped4_mxfp4_col_sparse_down tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(544), "grid_x")?;
        let mut d_p = descs;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut td_p = tmp_down;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut td_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_col_sparse_down ABI and fe % 32 == 0.
        unsafe {
            self.moe_grouped4_mxfp4_col_sparse_down
                .launch((grid_x, 1, 1), (64, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped4_mxfp4_col_sparse_down_devcount(
        &self,
        descs: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        tmp_down: CUdeviceptr,
        d_n_descs: CUdeviceptr,
        max_descs: usize,
        top_k: usize,
        dl: usize,
        fe: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if max_descs == 0 || dl == 0 || fe == 0 || top_k == 0 {
            return Ok(());
        }
        if fe % 32 != 0 {
            return Err(format!(
                "moe_grouped4_mxfp4_col_sparse_down_devcount requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(127) / 128;
        let total_tiles = max_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped4_col_sparse_down_devcount tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(544), "grid_x")?;
        let mut d_p = descs;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut td_p = tmp_down;
        let mut nd_p = d_n_descs;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut td_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_grouped4_mxfp4_col_sparse_down_devcount ABI and fe % 32 == 0.
        unsafe {
            self.moe_grouped4_mxfp4_col_sparse_down_devcount
                .launch((grid_x, 1, 1), (64, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped8_mxfp4_up_relu2_sparse(
        &self,
        descs: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        n_descs: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut x_p = x_q8_1;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped8 up sparse requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = n_descs
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_grouped8_soa16_up_sparse tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_soa16_up_relu2_sparse ABI.
            return unsafe {
                self.moe_grouped8_mxfp4_soa16_up_relu2_sparse
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_grouped8 up sparse requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let total_tiles = n_descs
            .checked_mul(fe / 32)
            .ok_or_else(|| "moe_grouped8_up_sparse tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_up_relu2_sparse ABI.
        unsafe {
            self.moe_grouped8_mxfp4_up_relu2_sparse
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped8_mxfp4_up_relu2_sparse_devcount(
        &self,
        descs: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        d_n_descs: CUdeviceptr,
        max_descs: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        soa16: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if max_descs == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        let mut d_p = descs;
        let mut x_p = x_q8_1;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut nd_p = d_n_descs;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        if soa16 {
            if fe % 128 != 0 || dl % 256 != 0 {
                return Err(format!(
                    "SoA16 moe_grouped8_devcount up sparse requires fe % 128 == 0 and dl % 256 == 0, got fe={fe} dl={dl}"
                ));
            }
            let total_tiles = max_descs
                .checked_mul(fe / 128)
                .ok_or_else(|| "moe_grouped8_soa16_up_sparse_devcount tile overflow".to_string())?;
            let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
            // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_soa16_up_relu2_sparse_devcount ABI.
            return unsafe {
                self.moe_grouped8_mxfp4_soa16_up_relu2_sparse_devcount
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "raw moe_grouped8_devcount up sparse requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let total_tiles = max_descs
            .checked_mul(fe / 32)
            .ok_or_else(|| "moe_grouped8_up_sparse_devcount tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(272), "grid_x")?;
        // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_up_relu2_sparse_devcount ABI.
        unsafe {
            self.moe_grouped8_mxfp4_up_relu2_sparse_devcount
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped8_mxfp4_col_sparse_down(
        &self,
        descs: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        tmp_down: CUdeviceptr,
        n_descs: usize,
        top_k: usize,
        dl: usize,
        fe: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || dl == 0 || fe == 0 || top_k == 0 {
            return Ok(());
        }
        if fe % 32 != 0 {
            return Err(format!(
                "moe_grouped8_mxfp4_col_sparse_down requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(127) / 128;
        let total_tiles = n_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped8_mxfp4_col_sparse_down tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(544), "grid_x")?;
        let mut d_p = descs;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut td_p = tmp_down;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut td_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_col_sparse_down ABI and fe % 32 == 0.
        unsafe {
            self.moe_grouped8_mxfp4_col_sparse_down
                .launch((grid_x, 1, 1), (64, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped8_mxfp4_col_sparse_down_devcount(
        &self,
        descs: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        tmp_down: CUdeviceptr,
        d_n_descs: CUdeviceptr,
        max_descs: usize,
        top_k: usize,
        dl: usize,
        fe: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if max_descs == 0 || dl == 0 || fe == 0 || top_k == 0 {
            return Ok(());
        }
        if fe % 32 != 0 {
            return Err(format!(
                "moe_grouped8_mxfp4_col_sparse_down_devcount requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(127) / 128;
        let total_tiles = max_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped8_col_sparse_down_devcount tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(544), "grid_x")?;
        let mut d_p = descs;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut td_p = tmp_down;
        let mut nd_p = d_n_descs;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut td_p as *mut u64 as *mut c_void,
            &mut nd_p as *mut u64 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_col_sparse_down_devcount ABI and fe % 32 == 0.
        unsafe {
            self.moe_grouped8_mxfp4_col_sparse_down_devcount
                .launch((grid_x, 1, 1), (64, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped8_mxfp4_col_down_q8_det(
        &self,
        descs: CUdeviceptr,
        mid_q8_1: CUdeviceptr,
        tmp_down: CUdeviceptr,
        n_descs: usize,
        top_k: usize,
        dl: usize,
        fe: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_descs == 0 || dl == 0 || fe == 0 || top_k == 0 {
            return Ok(());
        }
        if fe % 32 != 0 {
            return Err(format!(
                "moe_grouped8_mxfp4_col_down_q8_det requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let n_tiles_n = dl.saturating_add(127) / 128;
        let total_tiles = n_descs
            .checked_mul(n_tiles_n)
            .ok_or_else(|| "moe_grouped8_mxfp4_col_down_q8_det tile overflow".to_string())?;
        let grid_x = to_u32_nonzero(total_tiles.min(544), "grid_x")?;
        let mut d_p = descs;
        let mut mid_p = mid_q8_1;
        let mut td_p = tmp_down;
        let mut nd_i = to_i32(n_descs, "n_descs")?;
        let mut tk_i = to_i32(top_k, "top_k")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut mid_p as *mut u64 as *mut c_void,
            &mut td_p as *mut u64 as *mut c_void,
            &mut nd_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_grouped8_mxfp4_col_down_q8_det ABI and fe % 32 == 0.
        unsafe {
            self.moe_grouped8_mxfp4_col_down_q8_det
                .launch((grid_x, 1, 1), (64, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_coexec_r4_up_relu2_sparse(
        &self,
        w_r4: CUdeviceptr,
        x_q8_1: CUdeviceptr,
        tok_ids: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        m_cnt: usize,
        fe: usize,
        dl: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m_cnt == 0 || fe == 0 || dl == 0 {
            return Ok(());
        }
        if fe % 32 != 0 || dl % 32 != 0 {
            return Err(format!(
                "moe_coexec_r4_up_relu2_sparse requires fe % 32 == 0 and dl % 32 == 0, got fe={fe} dl={dl}"
            ));
        }
        let grid_x = to_u32_nonzero(fe / 32, "fe_tiles")?;
        let mut w_p = w_r4;
        let mut x_p = x_q8_1;
        let mut t_p = tok_ids;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut mc_i = to_i32(m_cnt, "m_cnt")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut c_f = clamp;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut t_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut mc_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut c_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_coexec_r4_up_relu2_sparse ABI and 32-alignment is verified.
        unsafe {
            self.moe_coexec_r4_up_relu2_sparse
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_coexec_col_sparse_down_det(
        &self,
        w_col: CUdeviceptr,
        mid_f32: CUdeviceptr,
        mid_mask: CUdeviceptr,
        weights: CUdeviceptr,
        out_tok_ids: CUdeviceptr,
        y_lat: CUdeviceptr,
        m_cnt: usize,
        dl: usize,
        fe: usize,
        add_to_dst: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m_cnt == 0 || dl == 0 || fe == 0 {
            return Ok(());
        }
        if fe % 32 != 0 {
            return Err(format!(
                "moe_coexec_col_sparse_down_det requires fe % 32 == 0, got fe={fe}"
            ));
        }
        let grid_x = div_ceil_u32(dl, 128)?;
        let grid_y = div_ceil_u32(m_cnt, 4)?;
        let mut w_p = w_col;
        let mut mf_p = mid_f32;
        let mut mm_p = mid_mask;
        let mut wt_p = weights;
        let mut ot_p = out_tok_ids;
        let mut y_p = y_lat;
        let mut mc_i = to_i32(m_cnt, "m_cnt")?;
        let mut dl_i = to_i32(dl, "dl")?;
        let mut fe_i = to_i32(fe, "fe")?;
        let mut add_i = i32::from(add_to_dst);
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut mf_p as *mut u64 as *mut c_void,
            &mut mm_p as *mut u64 as *mut c_void,
            &mut wt_p as *mut u64 as *mut c_void,
            &mut ot_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut mc_i as *mut i32 as *mut c_void,
            &mut dl_i as *mut i32 as *mut c_void,
            &mut fe_i as *mut i32 as *mut c_void,
            &mut add_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_nc_moe_coexec_col_sparse_down_det ABI and fe % 32 == 0 is verified.
        unsafe {
            self.moe_coexec_col_sparse_down_det
                .launch((grid_x, grid_y, 1), (64, 1, 1), 0, stream, &mut params)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mxfp4WeightLayout {
    Raw,
    Soa16,
    R4,
    ColMajor,
}

#[derive(Clone, Copy, Debug)]
pub struct SpanExpertTcSpec {
    pub up_layout: Mxfp4WeightLayout,
    pub down_layout: Mxfp4WeightLayout,
    pub d_w_up: CUdeviceptr,
    pub d_w_down: CUdeviceptr,
    pub d_span_z: CUdeviceptr,
    pub span_z_is_f16: bool,
    pub d_row_ids: CUdeviceptr,
    pub d_weights: CUdeviceptr,
    pub d_span_y_lat: CUdeviceptr,
    pub d_z_e_f16: CUdeviceptr,
    pub d_w_f16: CUdeviceptr,
    pub d_mid_f32: CUdeviceptr,
    pub d_mid_f16: CUdeviceptr,
    pub d_out_e_f32: CUdeviceptr,
    pub n_tok: usize,
    pub dl: usize,
    pub fe: usize,
    pub relu2_clamp: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct MoePlanPublishM1Args {
    pub d_moe_ids: CUdeviceptr,
    pub d_moe_weights: CUdeviceptr,
    pub d_z_lat: CUdeviceptr,
    pub d_vram_layer_table: CUdeviceptr,
    pub d_moe_desc: CUdeviceptr,
    pub d_has_cpu: CUdeviceptr,
    pub io_z_lat: CUdeviceptr,
    pub io_miss_eids: CUdeviceptr,
    pub io_miss_toks: CUdeviceptr,
    pub io_miss_weights: CUdeviceptr,
    pub io_n_misses: CUdeviceptr,
    pub io_ready: CUdeviceptr,
    pub io_done: CUdeviceptr,
    pub up_bytes: u64,
    pub task_tag: u64,
    pub top_k: usize,
    pub n_expert: usize,
    pub dl: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct MoePlanPublishGrouped4Args {
    pub d_moe_ids: CUdeviceptr,
    pub d_moe_weights: CUdeviceptr,
    pub d_z_lat: CUdeviceptr,
    pub d_vram_layer_table: CUdeviceptr,
    pub d_group4_descs: CUdeviceptr,
    pub d_n_descs: CUdeviceptr,
    pub d_hit_masks: CUdeviceptr,
    pub d_has_cpu: CUdeviceptr,
    pub io_z_lat: CUdeviceptr,
    pub io_miss_eids: CUdeviceptr,
    pub io_miss_toks: CUdeviceptr,
    pub io_miss_weights: CUdeviceptr,
    pub io_n_misses: CUdeviceptr,
    pub io_ready: CUdeviceptr,
    pub io_done: CUdeviceptr,
    pub up_bytes: u64,
    pub task_tag: u64,
    pub m: usize,
    pub top_k: usize,
    pub n_expert: usize,
    pub dl: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct MoePlanPublishGrouped8Args {
    pub d_moe_ids: CUdeviceptr,
    pub d_moe_weights: CUdeviceptr,
    pub d_z_lat: CUdeviceptr,
    pub d_vram_layer_table: CUdeviceptr,
    pub d_group8_descs: CUdeviceptr,
    pub d_n_descs: CUdeviceptr,
    pub d_hit_masks: CUdeviceptr,
    pub d_has_cpu: CUdeviceptr,
    pub io_z_lat: CUdeviceptr,
    pub io_miss_eids: CUdeviceptr,
    pub io_miss_toks: CUdeviceptr,
    pub io_miss_weights: CUdeviceptr,
    pub io_n_misses: CUdeviceptr,
    pub io_ready: CUdeviceptr,
    pub io_done: CUdeviceptr,
    pub up_bytes: u64,
    pub task_tag: u64,
    pub m: usize,
    pub top_k: usize,
    pub n_expert: usize,
    pub dl: usize,
}
