use std::ffi::c_void;
use std::path::Path;

use ti_cuda::ffi::CUdeviceptr;
pub use ti_cuda::ptx::audit_ptx_sm75;
use ti_cuda::{
    emit_and_load_ptxgen_module, ptxgen_enabled_from_env, CublasHandle, CudaBuffer, CudaContext,
    CudaFunction, CudaModule, CudaStream, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F,
    MAX_CTA_SMEM_BYTES,
};
use ti_moe::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};
use ti_ptxgen::{emit_muse_builtin_module, SM75_MAX_LORA_RANK, SM75_SM_COUNT};

pub const MUSE_CUDA_SRC: &str = concat!(
    include_str!("../kernels/muse_sm75/common.cuh"),
    "\n",
    include_str!("../kernels/muse_sm75/norms_rope.cuh"),
    "\n",
    include_str!("../kernels/muse_sm75/gemv_gemm_sm75.cuh"),
    "\n",
    include_str!("../kernels/muse_sm75/gemv_gsq_rco_sm75.cuh"),
    "\n",
    include_str!("../kernels/muse_sm75/attn_gqa_q8.cuh"),
    "\n",
    include_str!("../kernels/muse_sm75/dflash2_sm75.cuh"),
    "\n",
    include_str!("../kernels/muse_sm75/head_sample.cuh"),
);

pub const MUSE_MAX_CTA_SMEM_BYTES: u32 = 14_336;
pub const MUSE_SM75_SMEM_CAP_BYTES: u32 = MAX_CTA_SMEM_BYTES;
pub const MUSE_L2_W_TILE_MAX_ELEMS: usize = 33_554_432;

pub const MUSE_BLOCK_Q8_1_BYTES: usize = 40;
pub const MUSE_Q4_K_BLOCK_BYTES: usize = 144;
pub const MUSE_Q5_K_BLOCK_BYTES: usize = 176;
pub const MUSE_Q6_K_BLOCK_BYTES: usize = 210;
pub const MUSE_Q4_0_BLOCK_BYTES: usize = 18;
pub const MUSE_Q8_0_BLOCK_BYTES: usize = 34;
pub const MUSE_Q2_0_BLOCK_BYTES: usize = 18;
pub const MUSE_Q2_K_BLOCK_BYTES: usize = 84;
pub const MUSE_Q3_K_BLOCK_BYTES: usize = 110;
pub const MUSE_IQ1_S_BLOCK_BYTES: usize = 50;
pub const MUSE_IQ1_M_BLOCK_BYTES: usize = 56;
pub const MUSE_IQ2_XXS_BLOCK_BYTES: usize = 66;
pub const MUSE_IQ2_XS_BLOCK_BYTES: usize = 74;
pub const MUSE_IQ2_S_BLOCK_BYTES: usize = 82;
pub const MUSE_IQ3_XXS_BLOCK_BYTES: usize = 98;
pub const MUSE_IQ3_S_BLOCK_BYTES: usize = 110;
pub const MUSE_IQ4_XS_BLOCK_BYTES: usize = 136;

pub const MUSE_LOGITS_TOPK_MAX: usize = 64;
pub const MUSE_HIST1024_BINS: usize = 1024;
pub const MUSE_HIST1024_PARTS: usize = 64;
pub const MUSE_HIST1024_MAX_CANDS: usize = 2048;
pub const MUSE_HIST1024_RANGE_LOGITS: f32 = 16.0;
pub const MUSE_DFLASH2_TOPK_MAX: usize = 32;
pub const MUSE_DFLASH2_BLOCK_MAX: usize = 16;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct MuseHist1024Wire {
    pub sum_exp_all: f64,
    pub global_max: f32,
    pub cutoff_bin: i32,
    pub count: u32,
    pub overflow: u32,
    pub log_z: f64,
    pub ids: [i32; MUSE_HIST1024_MAX_CANDS],
    pub vals: [f32; MUSE_HIST1024_MAX_CANDS],
}

const _: () = assert!(core::mem::size_of::<MuseHist1024Wire>() == 16416);
const _: () = assert!(core::mem::align_of::<MuseHist1024Wire>() == 16);

impl Default for MuseHist1024Wire {
    fn default() -> Self {
        Self {
            sum_exp_all: 0.0,
            global_max: f32::NEG_INFINITY,
            cutoff_bin: 0,
            count: 0,
            overflow: 1,
            log_z: 0.0,
            ids: [-1; MUSE_HIST1024_MAX_CANDS],
            vals: [f32::NEG_INFINITY; MUSE_HIST1024_MAX_CANDS],
        }
    }
}

impl MuseHist1024Wire {
    #[inline]
    pub const fn is_overflow(&self) -> bool {
        self.overflow != 0 || (self.count as usize) > MUSE_HIST1024_MAX_CANDS
    }

    pub fn to_pairs_and_z(&self, vocab_size: usize) -> Option<(Vec<(usize, f32)>, f64)> {
        if self.is_overflow() || !self.sum_exp_all.is_finite() || self.sum_exp_all <= 0.0 {
            return None;
        }
        let n = (self.count as usize).min(MUSE_HIST1024_MAX_CANDS);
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

pub const MUSE_DFLASH2_CB_F32: i32 = 0;
pub const MUSE_DFLASH2_CB_BF16: i32 = 1;
pub const MUSE_DFLASH2_CB_Q8_0: i32 = 2;
pub const MUSE_DFLASH2_CB_Q4_0: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MuseStepParams {
    pub tok_ids: [i32; 16],
    pub pos0: i32,
    pub n_tokens: i32,
    pub kv_len: i32,
    pub pad0: i32,
}

impl Default for MuseStepParams {
    fn default() -> Self {
        Self {
            tok_ids: [0; 16],
            pos0: 0,
            n_tokens: 0,
            kv_len: 0,
            pad0: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MuseDflash2StepParams {
    pub tok_ids: [i32; 16],
    pub start_pos: i32,
    pub c_lo: i32,
    pub c_len: i32,
    pub anchor_tok: i32,
    pub rslot: i32,
    pub causal: i32,
    pub pad0: i32,
    pub pad1: i32,
}

impl Default for MuseDflash2StepParams {
    fn default() -> Self {
        Self {
            tok_ids: [0; 16],
            start_pos: 0,
            c_lo: 0,
            c_len: 0,
            anchor_tok: 0,
            rslot: 0,
            causal: 0,
            pad0: 0,
            pad1: 0,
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

pub const MUSE_K_EMBED_GATHER_F32: &str = "k_muse_embed_gather_f32";
pub const MUSE_K_RMSNORM_F32: &str = "k_muse_rmsnorm_f32";
pub const MUSE_K_RMSNORM_Q8_1: &str = "k_muse_rmsnorm_q8_1";
pub const MUSE_K_RMSNORM_RES_ADD_F32: &str = "k_muse_rmsnorm_res_add_f32";
pub const MUSE_K_ADD_INPLACE_F32: &str = "k_muse_add_inplace_f32";
pub const MUSE_K_COPY_F32_BULK: &str = "k_muse_copy_f32_bulk";
pub const MUSE_K_QK_NORM_ROPE_NORM_F32: &str = "k_muse_qk_norm_rope_norm_f32";
pub const MUSE_K_QK_NORM_ROPE_NEOX_F32: &str = "k_muse_qk_norm_rope_neox_f32";
pub const MUSE_K_ATTN_GATE_SIGMOID_MUL_Q8_1: &str = "k_muse_attn_gate_sigmoid_mul_q8_1";
pub const MUSE_K_SWIGLU_Q8_1: &str = "k_muse_swiglu_q8_1";
pub const MUSE_K_QUANTIZE_Q8_1: &str = "k_muse_quantize_q8_1";
pub const MUSE_K_F32_TO_F16: &str = "k_muse_f32_to_f16";
pub const MUSE_K_F32_TO_F16_SPLIT2: &str = "k_muse_f32_to_f16_split2";
pub const MUSE_K_FILL_POSITIONS_FROM_STEP: &str = "k_muse_fill_positions_from_step";
pub const MUSE_K_LORA_LOW_RANK_ADD_F16_R32: &str = "k_muse_lora_low_rank_add_f16_r32";
pub const MUSE_K_LORA_A_PROJ_F16_R32: &str = "k_muse_lora_a_proj_f16_r32";
pub const MUSE_K_LORA_B_ADD_F16_R32: &str = "k_muse_lora_b_add_f16_r32";

pub const PTXGEN_K_GEMV_Q4_K_M1: &str = "k_ptxgen_gemv_q4_k_q8_1_m1";
pub const PTXGEN_K_GEMV_Q5_K_M1: &str = "k_ptxgen_gemv_q5_k_q8_1_m1";
pub const PTXGEN_K_GEMV_Q6_K_M1: &str = "k_ptxgen_gemv_q6_k_q8_1_m1";
pub const PTXGEN_K_GEMV_Q8_0_M1: &str = "k_ptxgen_gemv_q8_0_q8_1_m1";
pub const PTXGEN_K_GEMV_Q4_K_MT: &str = "k_ptxgen_gemv_q4_k_q8_1_mt";
pub const PTXGEN_K_MUSE_HFUSED_QKVG_Q4_K: &str = "k_ptxgen_muse_hfused_qkvg_q4_k";
pub const PTXGEN_K_MUSE_GATE_UP_SWIGLU_Q8_Q4_K: &str = "k_ptxgen_muse_gate_up_swiglu_q8_q4_k";
pub const PTXGEN_K_MUSE_DOWN_RES_NORM_Q8_Q4_K: &str = "k_ptxgen_muse_down_res_norm_q8_q4_k";
pub const PTXGEN_K_LORA_LOW_RANK_ADD_F16_R32: &str = "k_ptxgen_lora_low_rank_add_f16_r32";
pub const PTXGEN_K_LORA_A_PROJ_F16_R32: &str = "k_ptxgen_lora_a_proj_f16_r32";
pub const PTXGEN_K_LORA_B_ADD_F16_R32: &str = "k_ptxgen_lora_b_add_f16_r32";
pub const PTXGEN_K_DFLASH2_PERSISTENT: &str = "k_ptxgen_dflash2_persistent";

pub const MUSE_K_GEMV_Q4_K_Q8_1_M1: &str = "k_muse_gemv_q4_k_q8_1_m1";
pub const MUSE_K_GEMV_Q4_K_Q8_1_MT2: &str = "k_muse_gemv_q4_k_q8_1_mt2";
pub const MUSE_K_GEMV_Q4_K_Q8_1_MT4: &str = "k_muse_gemv_q4_k_q8_1_mt4";
pub const MUSE_K_GEMV_Q4_K_Q8_1_MT8: &str = "k_muse_gemv_q4_k_q8_1_mt8";
pub const MUSE_K_GEMV_Q4_K_Q8_1_MT16: &str = "k_muse_gemv_q4_k_q8_1_mt16";
pub const MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_M1: &str = "k_muse_gemv_q4_k_swiglu_q8_1_m1";
pub const MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_MT4: &str = "k_muse_gemv_q4_k_swiglu_q8_1_mt4";
pub const MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_MT8: &str = "k_muse_gemv_q4_k_swiglu_q8_1_mt8";
pub const MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_MT16: &str = "k_muse_gemv_q4_k_swiglu_q8_1_mt16";
pub const MUSE_K_GEMV_Q4_K_Q8_1: &str = "k_muse_gemv_q4_k_q8_1";
pub const MUSE_K_GEMV_Q4_K_SMALL_N_Q8_1: &str = "k_muse_gemv_q4_k_small_n_q8_1";
pub const MUSE_K_GEMV_Q4_0_Q8_1: &str = "k_muse_gemv_q4_0_q8_1";
pub const MUSE_K_GEMV_Q4_0_Q8_1_MT16: &str = "k_muse_gemv_q4_0_q8_1_mt16";
pub const MUSE_K_GEMV_Q4_0_SMALL_N_Q8_1: &str = "k_muse_gemv_q4_0_small_n_q8_1";
pub const MUSE_K_REPACK_Q4_0_TO_SOA: &str = "k_muse_repack_q4_0_to_soa";
pub const MUSE_K_GEMV_Q4_0_SOA_Q8_1: &str = "k_muse_gemv_q4_0_soa_q8_1";
pub const MUSE_K_GEMV_Q4_0_SOA_Q8_1_MT16: &str = "k_muse_gemv_q4_0_soa_q8_1_mt16";
pub const MUSE_K_GEMV_Q8_0_Q8_1: &str = "k_muse_gemv_q8_0_q8_1";
pub const MUSE_K_GEMV_Q8_0_Q8_1_MT16: &str = "k_muse_gemv_q8_0_q8_1_mt16";
pub const MUSE_K_GEMV_Q8_0_SMALL_N_Q8_1: &str = "k_muse_gemv_q8_0_small_n_q8_1";
pub const MUSE_K_GEMV_Q5_K_Q8_1: &str = "k_muse_gemv_q5_k_q8_1";
pub const MUSE_K_GEMV_Q5_K_Q8_1_MT16: &str = "k_muse_gemv_q5_k_q8_1_mt16";
pub const MUSE_K_GEMV_Q6_K_Q8_1: &str = "k_muse_gemv_q6_k_q8_1";
pub const MUSE_K_GEMV_Q6_K_Q8_1_MT16: &str = "k_muse_gemv_q6_k_q8_1_mt16";
pub const MUSE_K_GEMV_F32_F32: &str = "k_muse_gemv_f32_f32";

pub const MUSE_K_GEMV_IQ3_S_Q8_1_M1: &str = "k_muse_gemv_iq3_s_q8_1_m1";
pub const MUSE_K_GEMV_IQ3_XXS_Q8_1_M1: &str = "k_muse_gemv_iq3_xxs_q8_1_m1";
pub const MUSE_K_GEMV_Q3_K_Q8_1_M1: &str = "k_muse_gemv_q3_k_q8_1_m1";
pub const MUSE_K_GEMV_IQ4_XS_Q8_1_M1: &str = "k_muse_gemv_iq4_xs_q8_1_m1";
pub const MUSE_K_GEMV_Q2_K_Q8_1_M1: &str = "k_muse_gemv_q2_k_q8_1_m1";
pub const MUSE_K_GEMV_IQ2_S_Q8_1_M1: &str = "k_muse_gemv_iq2_s_q8_1_m1";
pub const MUSE_K_GEMV_IQ3_S_Q8_1: &str = "k_muse_gemv_iq3_s_q8_1";
pub const MUSE_K_GEMV_IQ3_S_Q8_1_MT16: &str = "k_muse_gemv_iq3_s_q8_1_mt16";
pub const MUSE_K_GEMV_IQ3_XXS_Q8_1: &str = "k_muse_gemv_iq3_xxs_q8_1";
pub const MUSE_K_GEMV_IQ3_XXS_Q8_1_MT16: &str = "k_muse_gemv_iq3_xxs_q8_1_mt16";
pub const MUSE_K_GEMV_Q3_K_Q8_1: &str = "k_muse_gemv_q3_k_q8_1";
pub const MUSE_K_GEMV_Q3_K_Q8_1_MT16: &str = "k_muse_gemv_q3_k_q8_1_mt16";
pub const MUSE_K_GEMV_IQ4_XS_Q8_1: &str = "k_muse_gemv_iq4_xs_q8_1";
pub const MUSE_K_GEMV_IQ4_XS_Q8_1_MT16: &str = "k_muse_gemv_iq4_xs_q8_1_mt16";
pub const MUSE_K_GEMV_Q2_K_Q8_1: &str = "k_muse_gemv_q2_k_q8_1";
pub const MUSE_K_GEMV_Q2_K_Q8_1_MT16: &str = "k_muse_gemv_q2_k_q8_1_mt16";
pub const MUSE_K_GEMV_IQ2_S_Q8_1: &str = "k_muse_gemv_iq2_s_q8_1";
pub const MUSE_K_GEMV_IQ2_S_Q8_1_MT16: &str = "k_muse_gemv_iq2_s_q8_1_mt16";
pub const MUSE_K_GEMV_IQ2_XS_Q8_1: &str = "k_muse_gemv_iq2_xs_q8_1";
pub const MUSE_K_GEMV_IQ2_XS_Q8_1_MT16: &str = "k_muse_gemv_iq2_xs_q8_1_mt16";
pub const MUSE_K_GEMV_IQ2_XXS_Q8_1: &str = "k_muse_gemv_iq2_xxs_q8_1";
pub const MUSE_K_GEMV_IQ2_XXS_Q8_1_MT16: &str = "k_muse_gemv_iq2_xxs_q8_1_mt16";
pub const MUSE_K_GEMV_IQ1_M_Q8_1: &str = "k_muse_gemv_iq1_m_q8_1";
pub const MUSE_K_GEMV_IQ1_M_Q8_1_MT16: &str = "k_muse_gemv_iq1_m_q8_1_mt16";
pub const MUSE_K_GEMV_IQ1_S_Q8_1: &str = "k_muse_gemv_iq1_s_q8_1";
pub const MUSE_K_GEMV_IQ1_S_Q8_1_MT16: &str = "k_muse_gemv_iq1_s_q8_1_mt16";
pub const MUSE_K_GEMV_Q2_0_Q8_1: &str = "k_muse_gemv_q2_0_q8_1";
pub const MUSE_K_GEMV_Q2_0_Q8_1_MT16: &str = "k_muse_gemv_q2_0_q8_1_mt16";

pub const MUSE_K_GEMM_Q4_K_Q8_1_I8TC: &str = "k_muse_gemm_q4_k_q8_1_i8tc";
pub const MUSE_K_GEMM_Q4_K_Q8_1_I8TC_M16: &str = "k_muse_gemm_q4_k_q8_1_i8tc_m16";
pub const MUSE_K_GEMM_Q4_K_Q8_1_REG_M16: &str = "k_muse_gemm_q4_k_q8_1_reg_m16";
pub const MUSE_K_GEMM_Q4_K_SWIGLU_Q8_1_I8TC: &str = "k_muse_gemm_q4_k_swiglu_q8_1_i8tc";
pub const MUSE_K_GEMM_Q4_0_Q8_1_I8TC: &str = "k_muse_gemm_q4_0_q8_1_i8tc";
pub const MUSE_K_GEMM_Q4_0_Q8_1_I8TC_M16: &str = "k_muse_gemm_q4_0_q8_1_i8tc_m16";
pub const MUSE_K_GEMM_Q4_0_SOA_Q8_1_I8TC: &str = "k_muse_gemm_q4_0_soa_q8_1_i8tc";
pub const MUSE_K_GEMM_Q4_0_SOA_Q8_1_I8TC_M16: &str = "k_muse_gemm_q4_0_soa_q8_1_i8tc_m16";

pub const MUSE_K_Q4_K_TO_F16: &str = "k_muse_q4_k_to_f16";
pub const MUSE_K_Q4_0_TO_F16: &str = "k_muse_q4_0_to_f16";
pub const MUSE_K_Q8_0_TO_F16: &str = "k_muse_q8_0_to_f16";
pub const MUSE_K_Q5_K_TO_F16: &str = "k_muse_q5_k_to_f16";
pub const MUSE_K_Q6_K_TO_F16: &str = "k_muse_q6_k_to_f16";
pub const MUSE_K_IQ3_S_TO_F16: &str = "k_muse_iq3_s_to_f16";
pub const MUSE_K_IQ3_XXS_TO_F16: &str = "k_muse_iq3_xxs_to_f16";
pub const MUSE_K_Q3_K_TO_F16: &str = "k_muse_q3_k_to_f16";
pub const MUSE_K_IQ4_XS_TO_F16: &str = "k_muse_iq4_xs_to_f16";
pub const MUSE_K_Q2_K_TO_F16: &str = "k_muse_q2_k_to_f16";
pub const MUSE_K_IQ2_S_TO_F16: &str = "k_muse_iq2_s_to_f16";
pub const MUSE_K_IQ2_XS_TO_F16: &str = "k_muse_iq2_xs_to_f16";
pub const MUSE_K_IQ2_XXS_TO_F16: &str = "k_muse_iq2_xxs_to_f16";
pub const MUSE_K_IQ1_M_TO_F16: &str = "k_muse_iq1_m_to_f16";
pub const MUSE_K_IQ1_S_TO_F16: &str = "k_muse_iq1_s_to_f16";
pub const MUSE_K_Q2_0_TO_F16: &str = "k_muse_q2_0_to_f16";

pub const MUSE_K_KV_APPEND_Q8_0: &str = "k_muse_kv_append_q8_0";
pub const MUSE_K_KV_APPEND_F16: &str = "k_muse_kv_append_f16";
pub const MUSE_K_KV_APPEND_Q8_0_BATCHED: &str = "k_muse_kv_append_q8_0_batched";
pub const MUSE_K_KV_APPEND_F16_BATCHED: &str = "k_muse_kv_append_f16_batched";
pub const MUSE_K_GQA_ATTN_Q8_0_MH8: &str = "k_muse_gqa_attn_q8_0_mh8";
pub const MUSE_K_GQA_ATTN_F16_MH8: &str = "k_muse_gqa_attn_f16_mh8";
pub const MUSE_K_GQA_VERIFY_Q8_0_MH8: &str = "k_muse_gqa_verify_q8_0_mh8";
pub const MUSE_K_GQA_VERIFY_F16_MH8: &str = "k_muse_gqa_verify_f16_mh8";
pub const MUSE_K_GQA_SPLITK_COMBINE: &str = "k_muse_gqa_splitk_combine";
pub const MUSE_K_GQA_PREFILL_Q8_0: &str = "k_muse_gqa_prefill_q8_0";
pub const MUSE_K_GQA_PREFILL_F16: &str = "k_muse_gqa_prefill_f16";

pub const MUSE_K_DFLASH2_PREPARE_STEP_FROM_ARGMAX: &str = "k_muse_dflash2_prepare_step_from_argmax";
pub const MUSE_K_DFLASH2_TAP_COPY_F32: &str = "k_muse_dflash2_tap_copy_f32";
pub const MUSE_K_DFLASH2_CONV_PREP_Q8_1: &str = "k_muse_dflash2_conv_prep_q8_1";
pub const MUSE_K_DFLASH2_CONV_FINISH_ADD: &str = "k_muse_dflash2_conv_finish_add";
pub const MUSE_K_DFLASH2_CTX_KV_WRITE_F16: &str = "k_muse_dflash2_ctx_kv_write_f16";
pub const MUSE_K_DFLASH2_SW_GQA_ATTN_F16: &str = "k_muse_dflash2_sw_gqa_attn_f16";
pub const MUSE_K_DFLASH2_HEAD_SUBSET_Q4_K_Q8_1: &str = "k_muse_dflash2_head_subset_q4_k_q8_1";
pub const MUSE_K_DFLASH2_HEAD_SUBSET_Q8_0_Q8_1: &str = "k_muse_dflash2_head_subset_q8_0_q8_1";
pub const MUSE_K_DFLASH2_HEAD_SUBSET_F32: &str = "k_muse_dflash2_head_subset_f32";
pub const MUSE_K_DFLASH2_TOPK_S1: &str = "k_muse_dflash2_topk_s1";
pub const MUSE_K_DFLASH2_TOPK_S2: &str = "k_muse_dflash2_topk_s2";
pub const MUSE_K_DFLASH2_SELECT_PATH: &str = "k_muse_dflash2_select_path";

pub const MUSE_K_LOGIT_SCALE_SOFTCAP_F32: &str = "k_muse_logit_scale_softcap_f32";
pub const MUSE_K_ARGMAX_PROB_S1: &str = "k_muse_argmax_prob_s1";
pub const MUSE_K_ARGMAX_PROB_S2: &str = "k_muse_argmax_prob_s2";
pub const MUSE_K_LOGITS_TOPK_S1: &str = "k_muse_logits_topk_s1";
pub const MUSE_K_LOGITS_TOPK_S2: &str = "k_muse_logits_topk_s2";
pub const MUSE_K_LOGITS_HIST1024_S1: &str = "k_muse_logits_hist1024_s1";
pub const MUSE_K_LOGITS_HIST1024_S2: &str = "k_muse_logits_hist1024_s2";

pub const MUSE_KERNEL_SMEM_TABLE: &[KernelSmemSpec] = &[
    KernelSmemSpec { name: MUSE_K_EMBED_GATHER_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_RMSNORM_F32, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_RMSNORM_Q8_1, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_RMSNORM_RES_ADD_F32, static_smem_bytes: 36, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_ADD_INPLACE_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_COPY_F32_BULK, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_QK_NORM_ROPE_NORM_F32, static_smem_bytes: 1_040, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_QK_NORM_ROPE_NEOX_F32, static_smem_bytes: 1_040, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_ATTN_GATE_SIGMOID_MUL_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_SWIGLU_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_QUANTIZE_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_F32_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_F32_TO_F16_SPLIT2, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_FILL_POSITIONS_FROM_STEP, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_LORA_LOW_RANK_ADD_F16_R32, static_smem_bytes: 128, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_LORA_A_PROJ_F16_R32, static_smem_bytes: 128, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_LORA_B_ADD_F16_R32, static_smem_bytes: 1_056, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_Q8_1_M1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_Q8_1_MT2, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_Q8_1_MT4, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_Q8_1_MT8, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_M1, static_smem_bytes: 128, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_MT4, static_smem_bytes: 512, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_MT8, static_smem_bytes: 1_024, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_MT16, static_smem_bytes: 2_048, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_K_SMALL_N_Q8_1, static_smem_bytes: 256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_0_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_0_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_0_SMALL_N_Q8_1, static_smem_bytes: 256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_REPACK_Q4_0_TO_SOA, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_0_SOA_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q4_0_SOA_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q8_0_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q8_0_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q8_0_SMALL_N_Q8_1, static_smem_bytes: 256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q5_K_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q5_K_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q6_K_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q6_K_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_F32_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ3_S_Q8_1_M1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ3_XXS_Q8_1_M1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q3_K_Q8_1_M1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ4_XS_Q8_1_M1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q2_K_Q8_1_M1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ2_S_Q8_1_M1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ3_S_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ3_S_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ3_XXS_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ3_XXS_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q3_K_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q3_K_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ4_XS_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ4_XS_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q2_K_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q2_K_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ2_S_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ2_S_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ2_XS_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ2_XS_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ2_XXS_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ2_XXS_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ1_M_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ1_M_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ1_S_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_IQ1_S_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q2_0_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMV_Q2_0_Q8_1_MT16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMM_Q4_K_Q8_1_I8TC, static_smem_bytes: 14_336, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMM_Q4_K_Q8_1_I8TC_M16, static_smem_bytes: 10_112, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMM_Q4_K_Q8_1_REG_M16, static_smem_bytes: 2_816, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMM_Q4_K_SWIGLU_Q8_1_I8TC, static_smem_bytes: 7_168, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMM_Q4_0_Q8_1_I8TC, static_smem_bytes: 5_120, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMM_Q4_0_Q8_1_I8TC_M16, static_smem_bytes: 3_200, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMM_Q4_0_SOA_Q8_1_I8TC, static_smem_bytes: 5_120, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GEMM_Q4_0_SOA_Q8_1_I8TC_M16, static_smem_bytes: 3_200, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_Q4_K_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_Q4_0_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_Q8_0_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_Q5_K_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_Q6_K_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_IQ3_S_TO_F16, static_smem_bytes: 2_048, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_IQ3_XXS_TO_F16, static_smem_bytes: 1_024, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_Q3_K_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_IQ4_XS_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_Q2_K_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_IQ2_S_TO_F16, static_smem_bytes: 8_192, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_IQ2_XS_TO_F16, static_smem_bytes: 4_096, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_IQ2_XXS_TO_F16, static_smem_bytes: 2_048, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_IQ1_M_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_IQ1_S_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_Q2_0_TO_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_KV_APPEND_Q8_0, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_KV_APPEND_F16, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_KV_APPEND_Q8_0_BATCHED, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_KV_APPEND_F16_BATCHED, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GQA_ATTN_Q8_0_MH8, static_smem_bytes: 4_672, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GQA_ATTN_F16_MH8, static_smem_bytes: 8_256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GQA_VERIFY_Q8_0_MH8, static_smem_bytes: 4_672, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GQA_VERIFY_F16_MH8, static_smem_bytes: 8_256, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GQA_SPLITK_COMBINE, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GQA_PREFILL_Q8_0, static_smem_bytes: 5_120, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_GQA_PREFILL_F16, static_smem_bytes: 4_864, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_PREPARE_STEP_FROM_ARGMAX, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_TAP_COPY_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_CONV_PREP_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_CONV_FINISH_ADD, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_CTX_KV_WRITE_F16, static_smem_bytes: 528, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_SW_GQA_ATTN_F16, static_smem_bytes: 2_080, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_HEAD_SUBSET_Q4_K_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_HEAD_SUBSET_Q8_0_Q8_1, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_HEAD_SUBSET_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_TOPK_S1, static_smem_bytes: 356, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_TOPK_S2, static_smem_bytes: 356, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_DFLASH2_SELECT_PATH, static_smem_bytes: 2_180, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_LOGIT_SCALE_SOFTCAP_F32, static_smem_bytes: 0, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_ARGMAX_PROB_S1, static_smem_bytes: 96, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_ARGMAX_PROB_S2, static_smem_bytes: 96, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_LOGITS_TOPK_S1, static_smem_bytes: 3_088, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_LOGITS_TOPK_S2, static_smem_bytes: 584, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_LOGITS_HIST1024_S1, static_smem_bytes: 128, dynamic_smem_bytes: 0 },
    KernelSmemSpec { name: MUSE_K_LOGITS_HIST1024_S2, static_smem_bytes: 8_192, dynamic_smem_bytes: 0 },
];

pub fn validate_smem_caps() -> Result<(), String> {
    if MUSE_MAX_CTA_SMEM_BYTES > MUSE_SM75_SMEM_CAP_BYTES {
        return Err(format!(
            "MUSE_MAX_CTA_SMEM_BYTES {} exceeds sm_75 cap {}",
            MUSE_MAX_CTA_SMEM_BYTES, MUSE_SM75_SMEM_CAP_BYTES
        ));
    }
    let mut max_seen = 0u32;
    for spec in MUSE_KERNEL_SMEM_TABLE {
        let total = spec.total_smem_bytes();
        if total > MUSE_SM75_SMEM_CAP_BYTES {
            return Err(format!(
                "kernel {} SMEM {} B (static {} + dynamic {}) exceeds Turing sm_75 cap {} B",
                spec.name,
                total,
                spec.static_smem_bytes,
                spec.dynamic_smem_bytes,
                MUSE_SM75_SMEM_CAP_BYTES
            ));
        }
        if total > max_seen {
            max_seen = total;
        }
    }
    if max_seen > MUSE_MAX_CTA_SMEM_BYTES {
        return Err(format!(
            "MUSE_KERNEL_SMEM_TABLE peak {} B exceeds MUSE_MAX_CTA_SMEM_BYTES {} B",
            max_seen, MUSE_MAX_CTA_SMEM_BYTES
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

pub fn load_or_compile_muse_ptx() -> Result<Vec<u8>, String> {
    validate_smem_caps()?;
    if let Ok(path) = std::env::var("TI_MUSE_PTX_PATH") {
        if !path.is_empty() && Path::new(&path).is_file() {
            return read_audited_ptx_file(Path::new(&path));
        }
    }
    if let Some(dir) = std::env::var_os("TI_PTX_DIR") {
        if !dir.is_empty() {
            let cand = Path::new(&dir).join("muse_sm75.ptx");
            if cand.is_file() {
                return read_audited_ptx_file(&cand);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let cand = parent.join("../share/tiberius-infer/ptx/muse_sm75.ptx");
            if cand.is_file() {
                return read_audited_ptx_file(&cand);
            }
        }
    }
    if let Some(build_ptx) = option_env!("TI_MUSE_BUILD_PTX") {
        if !build_ptx.is_empty() && Path::new(build_ptx).is_file() {
            return read_audited_ptx_file(Path::new(build_ptx));
        }
    }
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_MUSE_PTX_PATH",
        stem: "muse_sm75",
        cache_prefix: "ti-muse-ptx",
        src: MUSE_CUDA_SRC,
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
fn div_ceil_u64_to_u32(n: u64, d: u64) -> Result<u32, String> {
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

fn upload_grid_buf<T>(
    ctx: &CudaContext,
    stream: &CudaStream,
    src: &[T],
) -> Result<CudaBuffer, String> {
    let nbytes = core::mem::size_of_val(src);
    let buf = ctx.alloc_bytes(nbytes.max(4))?;
    if !src.is_empty() {
        buf.upload_async(src, stream)?;
    }
    Ok(buf)
}

pub struct MusePtxGenKernels {
    _module: CudaModule,
    pub gemv_q4_k_m1: CudaFunction,
    pub gemv_q5_k_m1: CudaFunction,
    pub gemv_q6_k_m1: CudaFunction,
    pub gemv_q8_0_m1: CudaFunction,
    pub gemv_q4_k_mt: CudaFunction,
    pub hfused_qkvg_q4_k: CudaFunction,
    pub gate_up_swiglu_q8_q4_k: CudaFunction,
    pub down_res_norm_q8_q4_k: CudaFunction,
    pub lora_low_rank_add_f16_r32: CudaFunction,
    pub lora_a_proj_f16_r32: CudaFunction,
    pub lora_b_add_f16_r32: CudaFunction,
    pub dflash2_persistent: CudaFunction,
}

impl MusePtxGenKernels {
    pub fn load(ctx: &CudaContext) -> Result<Self, String> {
        let pm = emit_muse_builtin_module()
            .map_err(|e| format!("ti_ptxgen emit_muse_builtin_module failed: {e:?}"))?;
        let module = emit_and_load_ptxgen_module(ctx, &pm)?;
        let gemv_q4_k_m1 = module.function(PTXGEN_K_GEMV_Q4_K_M1)?;
        let gemv_q5_k_m1 = module.function(PTXGEN_K_GEMV_Q5_K_M1)?;
        let gemv_q6_k_m1 = module.function(PTXGEN_K_GEMV_Q6_K_M1)?;
        let gemv_q8_0_m1 = module.function(PTXGEN_K_GEMV_Q8_0_M1)?;
        let gemv_q4_k_mt = module.function(PTXGEN_K_GEMV_Q4_K_MT)?;
        let hfused_qkvg_q4_k = module.function(PTXGEN_K_MUSE_HFUSED_QKVG_Q4_K)?;
        let gate_up_swiglu_q8_q4_k = module.function(PTXGEN_K_MUSE_GATE_UP_SWIGLU_Q8_Q4_K)?;
        let down_res_norm_q8_q4_k = module.function(PTXGEN_K_MUSE_DOWN_RES_NORM_Q8_Q4_K)?;
        let lora_low_rank_add_f16_r32 = module.function(PTXGEN_K_LORA_LOW_RANK_ADD_F16_R32)?;
        let lora_a_proj_f16_r32 = module.function(PTXGEN_K_LORA_A_PROJ_F16_R32)?;
        let lora_b_add_f16_r32 = module.function(PTXGEN_K_LORA_B_ADD_F16_R32)?;
        let dflash2_persistent = module.function(PTXGEN_K_DFLASH2_PERSISTENT)?;
        Ok(Self {
            _module: module,
            gemv_q4_k_m1,
            gemv_q5_k_m1,
            gemv_q6_k_m1,
            gemv_q8_0_m1,
            gemv_q4_k_mt,
            hfused_qkvg_q4_k,
            gate_up_swiglu_q8_q4_k,
            down_res_norm_q8_q4_k,
            lora_low_rank_add_f16_r32,
            lora_a_proj_f16_r32,
            lora_b_add_f16_r32,
            dflash2_persistent,
        })
    }
}

pub struct MusePtx {
    d_iq3s_grid: CudaBuffer,
    d_iq3xxs_grid: CudaBuffer,
    d_iq2s_grid: CudaBuffer,
    d_iq2xs_grid: CudaBuffer,
    d_iq2xxs_grid: CudaBuffer,
    d_iq1s_grid: CudaBuffer,
    module: CudaModule,
    ptxgen: Option<MusePtxGenKernels>,
    pub embed_gather_f32: CudaFunction,
    pub rmsnorm_f32: CudaFunction,
    pub rmsnorm_q8_1: CudaFunction,
    pub rmsnorm_res_add_f32: CudaFunction,
    pub add_inplace_f32: CudaFunction,
    pub copy_f32_bulk: CudaFunction,
    pub qk_norm_rope_norm_f32: CudaFunction,
    pub qk_norm_rope_neox_f32: CudaFunction,
    pub attn_gate_sigmoid_mul_q8_1: CudaFunction,
    pub swiglu_q8_1: CudaFunction,
    pub quantize_q8_1: CudaFunction,
    pub f32_to_f16: CudaFunction,
    pub f32_to_f16_split2: CudaFunction,
    pub fill_positions_from_step: CudaFunction,
    pub lora_low_rank_add_f16_r32: CudaFunction,
    pub lora_a_proj_f16_r32: CudaFunction,
    pub lora_b_add_f16_r32: CudaFunction,
    pub gemv_q4_k_q8_1_m1: CudaFunction,
    pub gemv_q4_k_q8_1_mt2: CudaFunction,
    pub gemv_q4_k_q8_1_mt4: CudaFunction,
    pub gemv_q4_k_q8_1_mt8: CudaFunction,
    pub gemv_q4_k_q8_1_mt16: CudaFunction,
    pub gemv_q4_k_swiglu_q8_1_m1: CudaFunction,
    pub gemv_q4_k_swiglu_q8_1_mt4: CudaFunction,
    pub gemv_q4_k_swiglu_q8_1_mt8: CudaFunction,
    pub gemv_q4_k_swiglu_q8_1_mt16: CudaFunction,
    pub gemv_q4_k_q8_1: CudaFunction,
    pub gemv_q4_k_small_n_q8_1: CudaFunction,
    pub gemv_q4_0_q8_1: CudaFunction,
    pub gemv_q4_0_q8_1_mt16: CudaFunction,
    pub gemv_q4_0_small_n_q8_1: CudaFunction,
    pub repack_q4_0_to_soa: CudaFunction,
    pub gemv_q4_0_soa_q8_1: CudaFunction,
    pub gemv_q4_0_soa_q8_1_mt16: CudaFunction,
    pub gemv_q8_0_q8_1: CudaFunction,
    pub gemv_q8_0_q8_1_mt16: CudaFunction,
    pub gemv_q8_0_small_n_q8_1: CudaFunction,
    pub gemv_q5_k_q8_1: CudaFunction,
    pub gemv_q5_k_q8_1_mt16: CudaFunction,
    pub gemv_q6_k_q8_1: CudaFunction,
    pub gemv_q6_k_q8_1_mt16: CudaFunction,
    pub gemv_f32_f32: CudaFunction,
    pub gemv_iq3_s_q8_1_m1: CudaFunction,
    pub gemv_iq3_xxs_q8_1_m1: CudaFunction,
    pub gemv_q3_k_q8_1_m1: CudaFunction,
    pub gemv_iq4_xs_q8_1_m1: CudaFunction,
    pub gemv_q2_k_q8_1_m1: CudaFunction,
    pub gemv_iq2_s_q8_1_m1: CudaFunction,
    pub gemv_iq3_s_q8_1: CudaFunction,
    pub gemv_iq3_s_q8_1_mt16: CudaFunction,
    pub gemv_iq3_xxs_q8_1: CudaFunction,
    pub gemv_iq3_xxs_q8_1_mt16: CudaFunction,
    pub gemv_q3_k_q8_1: CudaFunction,
    pub gemv_q3_k_q8_1_mt16: CudaFunction,
    pub gemv_iq4_xs_q8_1: CudaFunction,
    pub gemv_iq4_xs_q8_1_mt16: CudaFunction,
    pub gemv_q2_k_q8_1: CudaFunction,
    pub gemv_q2_k_q8_1_mt16: CudaFunction,
    pub gemv_iq2_s_q8_1: CudaFunction,
    pub gemv_iq2_s_q8_1_mt16: CudaFunction,
    pub gemv_iq2_xs_q8_1: CudaFunction,
    pub gemv_iq2_xs_q8_1_mt16: CudaFunction,
    pub gemv_iq2_xxs_q8_1: CudaFunction,
    pub gemv_iq2_xxs_q8_1_mt16: CudaFunction,
    pub gemv_iq1_m_q8_1: CudaFunction,
    pub gemv_iq1_m_q8_1_mt16: CudaFunction,
    pub gemv_iq1_s_q8_1: CudaFunction,
    pub gemv_iq1_s_q8_1_mt16: CudaFunction,
    pub gemv_q2_0_q8_1: CudaFunction,
    pub gemv_q2_0_q8_1_mt16: CudaFunction,
    pub gemm_q4_k_q8_1_i8tc: CudaFunction,
    pub gemm_q4_k_q8_1_i8tc_m16: CudaFunction,
    pub gemm_q4_k_q8_1_reg_m16: CudaFunction,
    pub gemm_q4_k_swiglu_q8_1_i8tc: CudaFunction,
    pub gemm_q4_0_q8_1_i8tc: CudaFunction,
    pub gemm_q4_0_q8_1_i8tc_m16: CudaFunction,
    pub gemm_q4_0_soa_q8_1_i8tc: CudaFunction,
    pub gemm_q4_0_soa_q8_1_i8tc_m16: CudaFunction,
    pub q4_k_to_f16: CudaFunction,
    pub q4_0_to_f16: CudaFunction,
    pub q8_0_to_f16: CudaFunction,
    pub q5_k_to_f16: CudaFunction,
    pub q6_k_to_f16: CudaFunction,
    pub iq3_s_to_f16: CudaFunction,
    pub iq3_xxs_to_f16: CudaFunction,
    pub q3_k_to_f16: CudaFunction,
    pub iq4_xs_to_f16: CudaFunction,
    pub q2_k_to_f16: CudaFunction,
    pub iq2_s_to_f16: CudaFunction,
    pub iq2_xs_to_f16: CudaFunction,
    pub iq2_xxs_to_f16: CudaFunction,
    pub iq1_m_to_f16: CudaFunction,
    pub iq1_s_to_f16: CudaFunction,
    pub q2_0_to_f16: CudaFunction,
    pub kv_append_q8_0: CudaFunction,
    pub kv_append_f16: CudaFunction,
    pub kv_append_q8_0_batched: CudaFunction,
    pub kv_append_f16_batched: CudaFunction,
    pub gqa_attn_q8_0_mh8: CudaFunction,
    pub gqa_attn_f16_mh8: CudaFunction,
    pub gqa_verify_q8_0_mh8: CudaFunction,
    pub gqa_verify_f16_mh8: CudaFunction,
    pub gqa_splitk_combine: CudaFunction,
    pub gqa_prefill_q8_0: CudaFunction,
    pub gqa_prefill_f16: CudaFunction,
    pub dflash2_prepare_step_from_argmax: CudaFunction,
    pub dflash2_tap_copy_f32: CudaFunction,
    pub dflash2_conv_prep_q8_1: CudaFunction,
    pub dflash2_conv_finish_add: CudaFunction,
    pub dflash2_ctx_kv_write_f16: CudaFunction,
    pub dflash2_sw_gqa_attn_f16: CudaFunction,
    pub dflash2_head_subset_q4_k_q8_1: CudaFunction,
    pub dflash2_head_subset_q8_0_q8_1: CudaFunction,
    pub dflash2_head_subset_f32: CudaFunction,
    pub dflash2_topk_s1: CudaFunction,
    pub dflash2_topk_s2: CudaFunction,
    pub dflash2_select_path: CudaFunction,
    pub logit_scale_softcap_f32: CudaFunction,
    pub argmax_prob_s1: CudaFunction,
    pub argmax_prob_s2: CudaFunction,
    pub logits_topk_s1: CudaFunction,
    pub logits_topk_s2: CudaFunction,
    pub logits_hist1024_s1: CudaFunction,
    pub logits_hist1024_s2: CudaFunction,
}

impl MusePtx {
    pub fn load(ctx: &CudaContext) -> Result<Self, String> {
        Self::load_with_ptxgen(ctx, ptxgen_enabled_from_env())
    }

    pub fn load_with_ptxgen(ctx: &CudaContext, enable_ptxgen: bool) -> Result<Self, String> {
        let ptx = load_or_compile_muse_ptx()?;
        let module = ctx.load_ptx(&ptx)?;
        Self::from_module_with_ptxgen(ctx, module, enable_ptxgen)
    }

    pub fn from_module(ctx: &CudaContext, module: CudaModule) -> Result<Self, String> {
        Self::from_module_with_ptxgen(ctx, module, ptxgen_enabled_from_env())
    }

    pub fn from_module_with_ptxgen(
        ctx: &CudaContext,
        module: CudaModule,
        enable_ptxgen: bool,
    ) -> Result<Self, String> {
        validate_smem_caps()?;
        let ptxgen = if enable_ptxgen {
            Some(MusePtxGenKernels::load(ctx)?)
        } else {
            None
        };
        let init_stream = ctx.new_stream()?;
        let d_iq3s_grid = upload_grid_buf(ctx, &init_stream, &IQ3S_GRID)?;
        let d_iq3xxs_grid = upload_grid_buf(ctx, &init_stream, &IQ3XXS_GRID)?;
        let d_iq2s_grid = upload_grid_buf(ctx, &init_stream, &IQ2S_GRID)?;
        let d_iq2xs_grid = upload_grid_buf(ctx, &init_stream, &IQ2XS_GRID)?;
        let d_iq2xxs_grid = upload_grid_buf(ctx, &init_stream, &IQ2XXS_GRID)?;
        let d_iq1s_grid = upload_grid_buf(ctx, &init_stream, &IQ1S_GRID)?;
        init_stream.synchronize()?;
        let embed_gather_f32 = module.function(MUSE_K_EMBED_GATHER_F32)?;
        let rmsnorm_f32 = module.function(MUSE_K_RMSNORM_F32)?;
        let rmsnorm_q8_1 = module.function(MUSE_K_RMSNORM_Q8_1)?;
        let rmsnorm_res_add_f32 = module.function(MUSE_K_RMSNORM_RES_ADD_F32)?;
        let add_inplace_f32 = module.function(MUSE_K_ADD_INPLACE_F32)?;
        let copy_f32_bulk = module.function(MUSE_K_COPY_F32_BULK)?;
        let qk_norm_rope_norm_f32 = module.function(MUSE_K_QK_NORM_ROPE_NORM_F32)?;
        let qk_norm_rope_neox_f32 = module.function(MUSE_K_QK_NORM_ROPE_NEOX_F32)?;
        let attn_gate_sigmoid_mul_q8_1 = module.function(MUSE_K_ATTN_GATE_SIGMOID_MUL_Q8_1)?;
        let swiglu_q8_1 = module.function(MUSE_K_SWIGLU_Q8_1)?;
        let quantize_q8_1 = module.function(MUSE_K_QUANTIZE_Q8_1)?;
        let f32_to_f16 = module.function(MUSE_K_F32_TO_F16)?;
        let f32_to_f16_split2 = module.function(MUSE_K_F32_TO_F16_SPLIT2)?;
        let fill_positions_from_step = module.function(MUSE_K_FILL_POSITIONS_FROM_STEP)?;
        let lora_low_rank_add_f16_r32 = module.function(MUSE_K_LORA_LOW_RANK_ADD_F16_R32)?;
        let lora_a_proj_f16_r32 = module.function(MUSE_K_LORA_A_PROJ_F16_R32)?;
        let lora_b_add_f16_r32 = module.function(MUSE_K_LORA_B_ADD_F16_R32)?;
        let gemv_q4_k_q8_1_m1 = module.function(MUSE_K_GEMV_Q4_K_Q8_1_M1)?;
        let gemv_q4_k_q8_1_mt2 = module.function(MUSE_K_GEMV_Q4_K_Q8_1_MT2)?;
        let gemv_q4_k_q8_1_mt4 = module.function(MUSE_K_GEMV_Q4_K_Q8_1_MT4)?;
        let gemv_q4_k_q8_1_mt8 = module.function(MUSE_K_GEMV_Q4_K_Q8_1_MT8)?;
        let gemv_q4_k_q8_1_mt16 = module.function(MUSE_K_GEMV_Q4_K_Q8_1_MT16)?;
        let gemv_q4_k_swiglu_q8_1_m1 = module.function(MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_M1)?;
        let gemv_q4_k_swiglu_q8_1_mt4 = module.function(MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_MT4)?;
        let gemv_q4_k_swiglu_q8_1_mt8 = module.function(MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_MT8)?;
        let gemv_q4_k_swiglu_q8_1_mt16 = module.function(MUSE_K_GEMV_Q4_K_SWIGLU_Q8_1_MT16)?;
        let gemv_q4_k_q8_1 = module.function(MUSE_K_GEMV_Q4_K_Q8_1)?;
        let gemv_q4_k_small_n_q8_1 = module.function(MUSE_K_GEMV_Q4_K_SMALL_N_Q8_1)?;
        let gemv_q4_0_q8_1 = module.function(MUSE_K_GEMV_Q4_0_Q8_1)?;
        let gemv_q4_0_q8_1_mt16 = module.function(MUSE_K_GEMV_Q4_0_Q8_1_MT16)?;
        let gemv_q4_0_small_n_q8_1 = module.function(MUSE_K_GEMV_Q4_0_SMALL_N_Q8_1)?;
        let repack_q4_0_to_soa = module.function(MUSE_K_REPACK_Q4_0_TO_SOA)?;
        let gemv_q4_0_soa_q8_1 = module.function(MUSE_K_GEMV_Q4_0_SOA_Q8_1)?;
        let gemv_q4_0_soa_q8_1_mt16 = module.function(MUSE_K_GEMV_Q4_0_SOA_Q8_1_MT16)?;
        let gemv_q8_0_q8_1 = module.function(MUSE_K_GEMV_Q8_0_Q8_1)?;
        let gemv_q8_0_q8_1_mt16 = module.function(MUSE_K_GEMV_Q8_0_Q8_1_MT16)?;
        let gemv_q8_0_small_n_q8_1 = module.function(MUSE_K_GEMV_Q8_0_SMALL_N_Q8_1)?;
        let gemv_q5_k_q8_1 = module.function(MUSE_K_GEMV_Q5_K_Q8_1)?;
        let gemv_q5_k_q8_1_mt16 = module.function(MUSE_K_GEMV_Q5_K_Q8_1_MT16)?;
        let gemv_q6_k_q8_1 = module.function(MUSE_K_GEMV_Q6_K_Q8_1)?;
        let gemv_q6_k_q8_1_mt16 = module.function(MUSE_K_GEMV_Q6_K_Q8_1_MT16)?;
        let gemv_f32_f32 = module.function(MUSE_K_GEMV_F32_F32)?;
        let gemv_iq3_s_q8_1_m1 = module.function(MUSE_K_GEMV_IQ3_S_Q8_1_M1)?;
        let gemv_iq3_xxs_q8_1_m1 = module.function(MUSE_K_GEMV_IQ3_XXS_Q8_1_M1)?;
        let gemv_q3_k_q8_1_m1 = module.function(MUSE_K_GEMV_Q3_K_Q8_1_M1)?;
        let gemv_iq4_xs_q8_1_m1 = module.function(MUSE_K_GEMV_IQ4_XS_Q8_1_M1)?;
        let gemv_q2_k_q8_1_m1 = module.function(MUSE_K_GEMV_Q2_K_Q8_1_M1)?;
        let gemv_iq2_s_q8_1_m1 = module.function(MUSE_K_GEMV_IQ2_S_Q8_1_M1)?;
        let gemv_iq3_s_q8_1 = module.function(MUSE_K_GEMV_IQ3_S_Q8_1)?;
        let gemv_iq3_s_q8_1_mt16 = module.function(MUSE_K_GEMV_IQ3_S_Q8_1_MT16)?;
        let gemv_iq3_xxs_q8_1 = module.function(MUSE_K_GEMV_IQ3_XXS_Q8_1)?;
        let gemv_iq3_xxs_q8_1_mt16 = module.function(MUSE_K_GEMV_IQ3_XXS_Q8_1_MT16)?;
        let gemv_q3_k_q8_1 = module.function(MUSE_K_GEMV_Q3_K_Q8_1)?;
        let gemv_q3_k_q8_1_mt16 = module.function(MUSE_K_GEMV_Q3_K_Q8_1_MT16)?;
        let gemv_iq4_xs_q8_1 = module.function(MUSE_K_GEMV_IQ4_XS_Q8_1)?;
        let gemv_iq4_xs_q8_1_mt16 = module.function(MUSE_K_GEMV_IQ4_XS_Q8_1_MT16)?;
        let gemv_q2_k_q8_1 = module.function(MUSE_K_GEMV_Q2_K_Q8_1)?;
        let gemv_q2_k_q8_1_mt16 = module.function(MUSE_K_GEMV_Q2_K_Q8_1_MT16)?;
        let gemv_iq2_s_q8_1 = module.function(MUSE_K_GEMV_IQ2_S_Q8_1)?;
        let gemv_iq2_s_q8_1_mt16 = module.function(MUSE_K_GEMV_IQ2_S_Q8_1_MT16)?;
        let gemv_iq2_xs_q8_1 = module.function(MUSE_K_GEMV_IQ2_XS_Q8_1)?;
        let gemv_iq2_xs_q8_1_mt16 = module.function(MUSE_K_GEMV_IQ2_XS_Q8_1_MT16)?;
        let gemv_iq2_xxs_q8_1 = module.function(MUSE_K_GEMV_IQ2_XXS_Q8_1)?;
        let gemv_iq2_xxs_q8_1_mt16 = module.function(MUSE_K_GEMV_IQ2_XXS_Q8_1_MT16)?;
        let gemv_iq1_m_q8_1 = module.function(MUSE_K_GEMV_IQ1_M_Q8_1)?;
        let gemv_iq1_m_q8_1_mt16 = module.function(MUSE_K_GEMV_IQ1_M_Q8_1_MT16)?;
        let gemv_iq1_s_q8_1 = module.function(MUSE_K_GEMV_IQ1_S_Q8_1)?;
        let gemv_iq1_s_q8_1_mt16 = module.function(MUSE_K_GEMV_IQ1_S_Q8_1_MT16)?;
        let gemv_q2_0_q8_1 = module.function(MUSE_K_GEMV_Q2_0_Q8_1)?;
        let gemv_q2_0_q8_1_mt16 = module.function(MUSE_K_GEMV_Q2_0_Q8_1_MT16)?;
        let gemm_q4_k_q8_1_i8tc = module.function(MUSE_K_GEMM_Q4_K_Q8_1_I8TC)?;
        let gemm_q4_k_q8_1_i8tc_m16 = module.function(MUSE_K_GEMM_Q4_K_Q8_1_I8TC_M16)?;
        let gemm_q4_k_q8_1_reg_m16 = module.function(MUSE_K_GEMM_Q4_K_Q8_1_REG_M16)?;
        let gemm_q4_k_swiglu_q8_1_i8tc = module.function(MUSE_K_GEMM_Q4_K_SWIGLU_Q8_1_I8TC)?;
        let gemm_q4_0_q8_1_i8tc = module.function(MUSE_K_GEMM_Q4_0_Q8_1_I8TC)?;
        let gemm_q4_0_q8_1_i8tc_m16 = module.function(MUSE_K_GEMM_Q4_0_Q8_1_I8TC_M16)?;
        let gemm_q4_0_soa_q8_1_i8tc = module.function(MUSE_K_GEMM_Q4_0_SOA_Q8_1_I8TC)?;
        let gemm_q4_0_soa_q8_1_i8tc_m16 = module.function(MUSE_K_GEMM_Q4_0_SOA_Q8_1_I8TC_M16)?;
        let q4_k_to_f16 = module.function(MUSE_K_Q4_K_TO_F16)?;
        let q4_0_to_f16 = module.function(MUSE_K_Q4_0_TO_F16)?;
        let q8_0_to_f16 = module.function(MUSE_K_Q8_0_TO_F16)?;
        let q5_k_to_f16 = module.function(MUSE_K_Q5_K_TO_F16)?;
        let q6_k_to_f16 = module.function(MUSE_K_Q6_K_TO_F16)?;
        let iq3_s_to_f16 = module.function(MUSE_K_IQ3_S_TO_F16)?;
        let iq3_xxs_to_f16 = module.function(MUSE_K_IQ3_XXS_TO_F16)?;
        let q3_k_to_f16 = module.function(MUSE_K_Q3_K_TO_F16)?;
        let iq4_xs_to_f16 = module.function(MUSE_K_IQ4_XS_TO_F16)?;
        let q2_k_to_f16 = module.function(MUSE_K_Q2_K_TO_F16)?;
        let iq2_s_to_f16 = module.function(MUSE_K_IQ2_S_TO_F16)?;
        let iq2_xs_to_f16 = module.function(MUSE_K_IQ2_XS_TO_F16)?;
        let iq2_xxs_to_f16 = module.function(MUSE_K_IQ2_XXS_TO_F16)?;
        let iq1_m_to_f16 = module.function(MUSE_K_IQ1_M_TO_F16)?;
        let iq1_s_to_f16 = module.function(MUSE_K_IQ1_S_TO_F16)?;
        let q2_0_to_f16 = module.function(MUSE_K_Q2_0_TO_F16)?;
        let kv_append_q8_0 = module.function(MUSE_K_KV_APPEND_Q8_0)?;
        let kv_append_f16 = module.function(MUSE_K_KV_APPEND_F16)?;
        let kv_append_q8_0_batched = module.function(MUSE_K_KV_APPEND_Q8_0_BATCHED)?;
        let kv_append_f16_batched = module.function(MUSE_K_KV_APPEND_F16_BATCHED)?;
        let gqa_attn_q8_0_mh8 = module.function(MUSE_K_GQA_ATTN_Q8_0_MH8)?;
        let gqa_attn_f16_mh8 = module.function(MUSE_K_GQA_ATTN_F16_MH8)?;
        let gqa_verify_q8_0_mh8 = module.function(MUSE_K_GQA_VERIFY_Q8_0_MH8)?;
        let gqa_verify_f16_mh8 = module.function(MUSE_K_GQA_VERIFY_F16_MH8)?;
        let gqa_splitk_combine = module.function(MUSE_K_GQA_SPLITK_COMBINE)?;
        let gqa_prefill_q8_0 = module.function(MUSE_K_GQA_PREFILL_Q8_0)?;
        let gqa_prefill_f16 = module.function(MUSE_K_GQA_PREFILL_F16)?;
        let dflash2_prepare_step_from_argmax =
            module.function(MUSE_K_DFLASH2_PREPARE_STEP_FROM_ARGMAX)?;
        let dflash2_tap_copy_f32 = module.function(MUSE_K_DFLASH2_TAP_COPY_F32)?;
        let dflash2_conv_prep_q8_1 = module.function(MUSE_K_DFLASH2_CONV_PREP_Q8_1)?;
        let dflash2_conv_finish_add = module.function(MUSE_K_DFLASH2_CONV_FINISH_ADD)?;
        let dflash2_ctx_kv_write_f16 = module.function(MUSE_K_DFLASH2_CTX_KV_WRITE_F16)?;
        let dflash2_sw_gqa_attn_f16 = module.function(MUSE_K_DFLASH2_SW_GQA_ATTN_F16)?;
        let dflash2_head_subset_q4_k_q8_1 =
            module.function(MUSE_K_DFLASH2_HEAD_SUBSET_Q4_K_Q8_1)?;
        let dflash2_head_subset_q8_0_q8_1 =
            module.function(MUSE_K_DFLASH2_HEAD_SUBSET_Q8_0_Q8_1)?;
        let dflash2_head_subset_f32 = module.function(MUSE_K_DFLASH2_HEAD_SUBSET_F32)?;
        let dflash2_topk_s1 = module.function(MUSE_K_DFLASH2_TOPK_S1)?;
        let dflash2_topk_s2 = module.function(MUSE_K_DFLASH2_TOPK_S2)?;
        let dflash2_select_path = module.function(MUSE_K_DFLASH2_SELECT_PATH)?;
        let logit_scale_softcap_f32 = module.function(MUSE_K_LOGIT_SCALE_SOFTCAP_F32)?;
        let argmax_prob_s1 = module.function(MUSE_K_ARGMAX_PROB_S1)?;
        let argmax_prob_s2 = module.function(MUSE_K_ARGMAX_PROB_S2)?;
        let logits_topk_s1 = module.function(MUSE_K_LOGITS_TOPK_S1)?;
        let logits_topk_s2 = module.function(MUSE_K_LOGITS_TOPK_S2)?;
        let logits_hist1024_s1 = module.function(MUSE_K_LOGITS_HIST1024_S1)?;
        let logits_hist1024_s2 = module.function(MUSE_K_LOGITS_HIST1024_S2)?;

        Ok(Self {
            d_iq3s_grid,
            d_iq3xxs_grid,
            d_iq2s_grid,
            d_iq2xs_grid,
            d_iq2xxs_grid,
            d_iq1s_grid,
            module,
            ptxgen,
            embed_gather_f32,
            rmsnorm_f32,
            rmsnorm_q8_1,
            rmsnorm_res_add_f32,
            add_inplace_f32,
            copy_f32_bulk,
            qk_norm_rope_norm_f32,
            qk_norm_rope_neox_f32,
            attn_gate_sigmoid_mul_q8_1,
            swiglu_q8_1,
            quantize_q8_1,
            f32_to_f16,
            f32_to_f16_split2,
            fill_positions_from_step,
            lora_low_rank_add_f16_r32,
            lora_a_proj_f16_r32,
            lora_b_add_f16_r32,
            gemv_q4_k_q8_1_m1,
            gemv_q4_k_q8_1_mt2,
            gemv_q4_k_q8_1_mt4,
            gemv_q4_k_q8_1_mt8,
            gemv_q4_k_q8_1_mt16,
            gemv_q4_k_swiglu_q8_1_m1,
            gemv_q4_k_swiglu_q8_1_mt4,
            gemv_q4_k_swiglu_q8_1_mt8,
            gemv_q4_k_swiglu_q8_1_mt16,
            gemv_q4_k_q8_1,
            gemv_q4_k_small_n_q8_1,
            gemv_q4_0_q8_1,
            gemv_q4_0_q8_1_mt16,
            gemv_q4_0_small_n_q8_1,
            repack_q4_0_to_soa,
            gemv_q4_0_soa_q8_1,
            gemv_q4_0_soa_q8_1_mt16,
            gemv_q8_0_q8_1,
            gemv_q8_0_q8_1_mt16,
            gemv_q8_0_small_n_q8_1,
            gemv_q5_k_q8_1,
            gemv_q5_k_q8_1_mt16,
            gemv_q6_k_q8_1,
            gemv_q6_k_q8_1_mt16,
            gemv_f32_f32,
            gemv_iq3_s_q8_1_m1,
            gemv_iq3_xxs_q8_1_m1,
            gemv_q3_k_q8_1_m1,
            gemv_iq4_xs_q8_1_m1,
            gemv_q2_k_q8_1_m1,
            gemv_iq2_s_q8_1_m1,
            gemv_iq3_s_q8_1,
            gemv_iq3_s_q8_1_mt16,
            gemv_iq3_xxs_q8_1,
            gemv_iq3_xxs_q8_1_mt16,
            gemv_q3_k_q8_1,
            gemv_q3_k_q8_1_mt16,
            gemv_iq4_xs_q8_1,
            gemv_iq4_xs_q8_1_mt16,
            gemv_q2_k_q8_1,
            gemv_q2_k_q8_1_mt16,
            gemv_iq2_s_q8_1,
            gemv_iq2_s_q8_1_mt16,
            gemv_iq2_xs_q8_1,
            gemv_iq2_xs_q8_1_mt16,
            gemv_iq2_xxs_q8_1,
            gemv_iq2_xxs_q8_1_mt16,
            gemv_iq1_m_q8_1,
            gemv_iq1_m_q8_1_mt16,
            gemv_iq1_s_q8_1,
            gemv_iq1_s_q8_1_mt16,
            gemv_q2_0_q8_1,
            gemv_q2_0_q8_1_mt16,
            gemm_q4_k_q8_1_i8tc,
            gemm_q4_k_q8_1_i8tc_m16,
            gemm_q4_k_q8_1_reg_m16,
            gemm_q4_k_swiglu_q8_1_i8tc,
            gemm_q4_0_q8_1_i8tc,
            gemm_q4_0_q8_1_i8tc_m16,
            gemm_q4_0_soa_q8_1_i8tc,
            gemm_q4_0_soa_q8_1_i8tc_m16,
            q4_k_to_f16,
            q4_0_to_f16,
            q8_0_to_f16,
            q5_k_to_f16,
            q6_k_to_f16,
            iq3_s_to_f16,
            iq3_xxs_to_f16,
            q3_k_to_f16,
            iq4_xs_to_f16,
            q2_k_to_f16,
            iq2_s_to_f16,
            iq2_xs_to_f16,
            iq2_xxs_to_f16,
            iq1_m_to_f16,
            iq1_s_to_f16,
            q2_0_to_f16,
            kv_append_q8_0,
            kv_append_f16,
            kv_append_q8_0_batched,
            kv_append_f16_batched,
            gqa_attn_q8_0_mh8,
            gqa_attn_f16_mh8,
            gqa_verify_q8_0_mh8,
            gqa_verify_f16_mh8,
            gqa_splitk_combine,
            gqa_prefill_q8_0,
            gqa_prefill_f16,
            dflash2_prepare_step_from_argmax,
            dflash2_tap_copy_f32,
            dflash2_conv_prep_q8_1,
            dflash2_conv_finish_add,
            dflash2_ctx_kv_write_f16,
            dflash2_sw_gqa_attn_f16,
            dflash2_head_subset_q4_k_q8_1,
            dflash2_head_subset_q8_0_q8_1,
            dflash2_head_subset_f32,
            dflash2_topk_s1,
            dflash2_topk_s2,
            dflash2_select_path,
            logit_scale_softcap_f32,
            argmax_prob_s1,
            argmax_prob_s2,
            logits_topk_s1,
            logits_topk_s2,
            logits_hist1024_s1,
            logits_hist1024_s2,
        })
    }

    pub fn module(&self) -> &CudaModule {
        &self.module
    }

    #[inline]
    pub fn ptxgen_active(&self) -> bool {
        self.ptxgen.is_some()
    }

    #[inline]
    pub fn ptxgen_kernels(&self) -> Option<&MusePtxGenKernels> {
        self.ptxgen.as_ref()
    }

    pub fn embed_gather_f32(
        &self,
        w: CUdeviceptr,
        tok_ids: CUdeviceptr,
        out: CUdeviceptr,
        m: usize,
        d: usize,
        vocab_size: usize,
        ggml_ty: i32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || d == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(d, 256)?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut w_p = w;
        let mut t_p = tok_ids;
        let mut o_p = out;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(d, "d")?;
        let mut v_i = to_i32(vocab_size, "vocab_size")?;
        let mut ty_i = ggml_ty;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut t_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
            &mut ty_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_embed_gather_f32 ABI.
        unsafe {
            self.embed_gather_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn rmsnorm_f32(
        &self,
        x: CUdeviceptr,
        w: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x;
        let mut w_p = w;
        let mut y_p = y;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(dim, "dim")?;
        let mut e_f = eps;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_rmsnorm_f32 ABI (w == 0 allowed for weightless embd_norm).
        unsafe {
            self.rmsnorm_f32.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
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
        y_f32: CUdeviceptr,
        y_q8: CUdeviceptr,
        m: usize,
        dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || dim == 0 {
            return Ok(());
        }
        if dim % 32 != 0 {
            return Err(format!("rmsnorm_q8_1 requires dim % 32 == 0, got {dim}"));
        }
        let mut x_p = x;
        let mut w_p = w;
        let mut yf_p = y_f32;
        let mut yq_p = y_q8;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(dim, "dim")?;
        let mut e_f = eps;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut yf_p as *mut u64 as *mut c_void,
            &mut yq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_rmsnorm_q8_1 ABI.
        unsafe {
            self.rmsnorm_q8_1.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn rmsnorm_res_add_f32(
        &self,
        x: CUdeviceptr,
        w: CUdeviceptr,
        h_inout: CUdeviceptr,
        out_normed: CUdeviceptr,
        m: usize,
        dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x;
        let mut w_p = w;
        let mut h_p = h_inout;
        let mut n_p = out_normed;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(dim, "dim")?;
        let mut e_f = eps;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut h_p as *mut u64 as *mut c_void,
            &mut n_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_rmsnorm_res_add_f32 ABI.
        unsafe {
            self.rmsnorm_res_add_f32.launch(
                (to_u32_nonzero(m, "m")?, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn add_inplace_f32(
        &self,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        n: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u64_to_u32(n, 1024)?;
        let mut d_p = dst;
        let mut s_p = src;
        let mut n_u = n;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_add_inplace_f32 ABI.
        unsafe {
            self.add_inplace_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn copy_f32_bulk(
        &self,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        n: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u64_to_u32(n, 1024)?;
        let mut s_p = src;
        let mut d_p = dst;
        let mut n_u = n;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_copy_f32_bulk ABI.
        unsafe {
            self.copy_f32_bulk
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn qk_norm_rope_norm_f32(
        &self,
        q: CUdeviceptr,
        k: CUdeviceptr,
        q_norm: CUdeviceptr,
        k_norm: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        apply_rope: bool,
        eps: f32,
        rope_theta: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || (n_head == 0 && n_kv_head == 0) {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 256 || head_dim % 2 != 0 {
            return Err(format!(
                "qk_norm_rope_norm_f32 requires even head_dim in 2..=256, got {head_dim}"
            ));
        }
        let total_heads = n_head
            .checked_add(n_kv_head)
            .ok_or_else(|| "qk_norm_rope_norm_f32 head count overflow".to_string())?;
        let mut q_p = q;
        let mut k_p = k;
        let mut qn_p = q_norm;
        let mut kn_p = k_norm;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut ar_i: i32 = i32::from(apply_rope);
        let mut eps_f = eps;
        let mut th_f = rope_theta;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut qn_p as *mut u64 as *mut c_void,
            &mut kn_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut ar_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
            &mut th_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_qk_norm_rope_norm_f32 ABI.
        unsafe {
            self.qk_norm_rope_norm_f32.launch(
                (to_u32_nonzero(total_heads, "total_heads")?, to_u32_nonzero(m, "m")?, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn qk_norm_rope_neox_f32(
        &self,
        q: CUdeviceptr,
        k: CUdeviceptr,
        q_norm: CUdeviceptr,
        k_norm: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        eps: f32,
        rope_theta: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || (n_head == 0 && n_kv_head == 0) {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 256 || head_dim % 2 != 0 {
            return Err(format!(
                "qk_norm_rope_neox_f32 requires even head_dim in 2..=256, got {head_dim}"
            ));
        }
        let total_heads = n_head
            .checked_add(n_kv_head)
            .ok_or_else(|| "qk_norm_rope_neox_f32 head count overflow".to_string())?;
        let mut q_p = q;
        let mut k_p = k;
        let mut qn_p = q_norm;
        let mut kn_p = k_norm;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut eps_f = eps;
        let mut th_f = rope_theta;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut qn_p as *mut u64 as *mut c_void,
            &mut kn_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
            &mut th_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_qk_norm_rope_neox_f32 ABI.
        unsafe {
            self.qk_norm_rope_neox_f32.launch(
                (to_u32_nonzero(total_heads, "total_heads")?, to_u32_nonzero(m, "m")?, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn attn_gate_sigmoid_mul_q8_1(
        &self,
        sdpa_out: CUdeviceptr,
        gate_raw: CUdeviceptr,
        out_f32: CUdeviceptr,
        gate_sig_out: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || dim == 0 {
            return Ok(());
        }
        if dim % 32 != 0 {
            return Err(format!(
                "attn_gate_sigmoid_mul_q8_1 requires dim % 32 == 0, got {dim}"
            ));
        }
        let n_blks = m
            .checked_mul(dim >> 5)
            .ok_or_else(|| "attn_gate_sigmoid_mul_q8_1 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(n_blks, 4)?;
        let mut s_p = sdpa_out;
        let mut g_p = gate_raw;
        let mut of_p = out_f32;
        let mut gs_p = gate_sig_out;
        let mut oq_p = out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(dim, "dim")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut gs_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_attn_gate_sigmoid_mul_q8_1 ABI.
        unsafe {
            self.attn_gate_sigmoid_mul_q8_1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn swiglu_q8_1(
        &self,
        gate: CUdeviceptr,
        up: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || dim == 0 {
            return Ok(());
        }
        if dim % 32 != 0 {
            return Err(format!("swiglu_q8_1 requires dim % 32 == 0, got {dim}"));
        }
        let n_blks = m
            .checked_mul(dim >> 5)
            .ok_or_else(|| "swiglu_q8_1 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(n_blks, 4)?;
        let mut g_p = gate;
        let mut u_p = up;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut d_i = to_i32(dim, "dim")?;
        let mut params = [
            &mut g_p as *mut u64 as *mut c_void,
            &mut u_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_swiglu_q8_1 ABI.
        unsafe {
            self.swiglu_q8_1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn quantize_q8_1(
        &self,
        src: CUdeviceptr,
        dst_q8: CUdeviceptr,
        m: usize,
        dim: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || dim == 0 {
            return Ok(());
        }
        if dim % 32 != 0 {
            return Err(format!("quantize_q8_1 requires dim % 32 == 0, got {dim}"));
        }
        let n_blks = m
            .checked_mul(dim >> 5)
            .ok_or_else(|| "quantize_q8_1 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(n_blks, 4)?;
        let mut s_p = src;
        let mut d_p = dst_q8;
        let mut m_i = to_i32(m, "m")?;
        let mut dim_i = to_i32(dim, "dim")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut dim_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_quantize_q8_1 ABI.
        unsafe {
            self.quantize_q8_1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn f32_to_f16(
        &self,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        n: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u64_to_u32(n, 1024)?;
        let mut s_p = src;
        let mut d_p = dst;
        let mut n_u = n;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_f32_to_f16 ABI.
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
        n: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u64_to_u32(n, 256)?;
        let mut s_p = src;
        let mut hi_p = dst_hi;
        let mut lo_p = dst_lo;
        let mut n_u = n;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut hi_p as *mut u64 as *mut c_void,
            &mut lo_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_f32_to_f16_split2 ABI.
        unsafe {
            self.f32_to_f16_split2
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn fill_positions_from_step(
        &self,
        step_params: CUdeviceptr,
        positions: CUdeviceptr,
        max_tokens: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if max_tokens == 0 {
            return Ok(());
        }
        let mut st_p = step_params;
        let mut pos_p = positions;
        let mut mt_i = to_i32(max_tokens, "max_tokens")?;
        let mut params = [
            &mut st_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut mt_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_fill_positions_from_step ABI.
        unsafe {
            self.fill_positions_from_step
                .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_q8_1_m1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_q4_k_q8_1_m1 requires k % 256 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_q8_1_m1 / k_ptxgen_gemv_q4_k_q8_1_m1 ABI.
        unsafe {
            let func = self
                .ptxgen
                .as_ref()
                .map_or(&self.gemv_q4_k_q8_1_m1, |g| &g.gemv_q4_k_m1);
            func.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_q8_1_mt2(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_q4_k_q8_1_mt2 requires k % 256 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_q8_1_mt2 ABI.
        unsafe {
            self.gemv_q4_k_q8_1_mt2
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_q8_1_mt4(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 4 || k % 256 != 0 {
            return Err(format!(
                "gemv_q4_k_q8_1_mt4 requires m in 1..=4 and k % 256 == 0, got m={m}, k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_q8_1_mt4 ABI.
        unsafe {
            self.gemv_q4_k_q8_1_mt4
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_q8_1_mt8(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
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
                "gemv_q4_k_q8_1_mt8 requires m in 1..=8 and k % 256 == 0, got m={m}, k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_q8_1_mt8 ABI.
        unsafe {
            self.gemv_q4_k_q8_1_mt8
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_q8_1_mt16(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 16 || k % 256 != 0 {
            return Err(format!(
                "gemv_q4_k_q8_1_mt16 requires m in 1..=16 and k % 256 == 0, got m={m}, k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_q8_1_mt16 ABI.
        unsafe {
            self.gemv_q4_k_q8_1_mt16
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_swiglu_q8_1_m1(
        &self,
        w_gate: CUdeviceptr,
        w_up: CUdeviceptr,
        x_q8: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 || n % 32 != 0 {
            return Err(format!(
                "gemv_q4_k_swiglu_q8_1_m1 requires k % 256 == 0 and n % 32 == 0, got n={n}, k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 32)?;
        let mut wg_p = w_gate;
        let mut wu_p = w_up;
        let mut x_p = x_q8;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut wg_p as *mut u64 as *mut c_void,
            &mut wu_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_swiglu_q8_1_m1 ABI.
        unsafe {
            self.gemv_q4_k_swiglu_q8_1_m1
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_swiglu_q8_1_mt4(
        &self,
        w_gate: CUdeviceptr,
        w_up: CUdeviceptr,
        x_q8: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 4 || k % 256 != 0 || n % 32 != 0 {
            return Err(format!(
                "gemv_q4_k_swiglu_q8_1_mt4 requires m in 1..=4, k % 256 == 0, n % 32 == 0, got m={m}, n={n}, k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 32)?;
        let mut wg_p = w_gate;
        let mut wu_p = w_up;
        let mut x_p = x_q8;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut wg_p as *mut u64 as *mut c_void,
            &mut wu_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_swiglu_q8_1_mt4 ABI.
        unsafe {
            self.gemv_q4_k_swiglu_q8_1_mt4
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_swiglu_q8_1_mt8(
        &self,
        w_gate: CUdeviceptr,
        w_up: CUdeviceptr,
        x_q8: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 8 || k % 256 != 0 || n % 32 != 0 {
            return Err(format!(
                "gemv_q4_k_swiglu_q8_1_mt8 requires m in 1..=8, k % 256 == 0, n % 32 == 0, got m={m}, n={n}, k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 32)?;
        let mut wg_p = w_gate;
        let mut wu_p = w_up;
        let mut x_p = x_q8;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut wg_p as *mut u64 as *mut c_void,
            &mut wu_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_swiglu_q8_1_mt8 ABI.
        unsafe {
            self.gemv_q4_k_swiglu_q8_1_mt8
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_swiglu_q8_1_mt16(
        &self,
        w_gate: CUdeviceptr,
        w_up: CUdeviceptr,
        x_q8: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 16 || k % 256 != 0 || n % 32 != 0 {
            return Err(format!(
                "gemv_q4_k_swiglu_q8_1_mt16 requires m in 1..=16, k % 256 == 0, n % 32 == 0, got m={m}, n={n}, k={k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 32)?;
        let mut wg_p = w_gate;
        let mut wu_p = w_up;
        let mut x_p = x_q8;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut wg_p as *mut u64 as *mut c_void,
            &mut wu_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_swiglu_q8_1_mt16 ABI.
        unsafe {
            self.gemv_q4_k_swiglu_q8_1_mt16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_swiglu_q8_1_mt(
        &self,
        w_gate: CUdeviceptr,
        w_up: CUdeviceptr,
        x_q8: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m == 1 {
            self.gemv_q4_k_swiglu_q8_1_m1(w_gate, w_up, x_q8, out_f32, out_q8_1, n, k, stream)
        } else if m <= 4 {
            self.gemv_q4_k_swiglu_q8_1_mt4(w_gate, w_up, x_q8, out_f32, out_q8_1, m, n, k, stream)
        } else if m <= 8 {
            self.gemv_q4_k_swiglu_q8_1_mt8(w_gate, w_up, x_q8, out_f32, out_q8_1, m, n, k, stream)
        } else if m <= 16 {
            self.gemv_q4_k_swiglu_q8_1_mt16(w_gate, w_up, x_q8, out_f32, out_q8_1, m, n, k, stream)
        } else {
            Err(format!("gemv_q4_k_swiglu_q8_1_mt requires m <= 16, got {m}"))
        }
    }

    pub fn gemv_q4_k_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_q4_k_q8_1 requires k % 256 == 0, got {k}"));
        }
        if n <= 256 && k >= 2048 {
            return self.gemv_q4_k_small_n_q8_1(w, x_q8, y, m, n, k, stream);
        }
        if m == 1 {
            return self.gemv_q4_k_q8_1_m1(w, x_q8, y, n, k, stream);
        }
        if m <= 16 && self.ptxgen.is_some() {
            return self.ptxgen_gemv_q4_k_q8_1_mt(w, x_q8, y, m, n, k, stream);
        }
        if m == 2 {
            return self.gemv_q4_k_q8_1_mt2(w, x_q8, y, n, k, stream);
        }
        if m <= 4 {
            return self.gemv_q4_k_q8_1_mt4(w, x_q8, y, m, n, k, stream);
        }
        if m <= 8 {
            return self.gemv_q4_k_q8_1_mt8(w, x_q8, y, m, n, k, stream);
        }
        if m <= 16 {
            return self.gemv_q4_k_q8_1_mt16(w, x_q8, y, m, n, k, stream);
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_q8_1 ABI.
        unsafe {
            self.gemv_q4_k_q8_1
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_k_small_n_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!(
                "gemv_q4_k_small_n_q8_1 requires k % 256 == 0, got {k}"
            ));
        }
        let grid_x = to_u32_nonzero(n, "n")?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemv_q4_k_small_n_q8_1 ABI.
        unsafe {
            self.gemv_q4_k_small_n_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_0_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("gemv_q4_0_q8_1 requires k % 32 == 0, got {k}"));
        }
        if n <= 256 && k >= 2048 {
            return self.gemv_q4_0_small_n_q8_1(w, x_q8, y, m, n, k, stream);
        }
        if m > 8 {
            return self.launch_gemv_6(
                &self.gemv_q4_0_q8_1_mt16,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                32,
                16,
                4,
                "gemv_q4_0_q8_1_mt16",
                stream,
            );
        }
        self.launch_gemv_6(
            &self.gemv_q4_0_q8_1,
            w,
            x_q8,
            y,
            m,
            n,
            k,
            32,
            8,
            4,
            "gemv_q4_0_q8_1",
            stream,
        )
    }

    pub fn gemv_q4_0_small_n_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!(
                "gemv_q4_0_small_n_q8_1 requires k % 32 == 0, got {k}"
            ));
        }
        let grid_x = to_u32_nonzero(n, "n")?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemv_q4_0_small_n_q8_1 ABI.
        unsafe {
            self.gemv_q4_0_small_n_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn repack_q4_0_to_soa(
        &self,
        w_raw: CUdeviceptr,
        w_soa: CUdeviceptr,
        total_blks: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if total_blks == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u64_to_u32(total_blks, 256)?;
        let mut r_p = w_raw;
        let mut s_p = w_soa;
        let mut tb_u = total_blks;
        let mut params = [
            &mut r_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut tb_u as *mut u64 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_repack_q4_0_to_soa ABI.
        unsafe {
            self.repack_q4_0_to_soa
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q4_0_soa_q8_1(
        &self,
        w_soa: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m > 8 {
            self.launch_gemv_6(
                &self.gemv_q4_0_soa_q8_1_mt16,
                w_soa,
                x_q8,
                y,
                m,
                n,
                k,
                32,
                16,
                4,
                "gemv_q4_0_soa_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_6(
                &self.gemv_q4_0_soa_q8_1,
                w_soa,
                x_q8,
                y,
                m,
                n,
                k,
                32,
                8,
                8,
                "gemv_q4_0_soa_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_q8_0_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("gemv_q8_0_q8_1 requires k % 32 == 0, got {k}"));
        }
        if n <= 256 && k >= 2048 {
            return self.gemv_q8_0_small_n_q8_1(w, x_q8, y, m, n, k, stream);
        }
        if m == 1 {
            if let Some(ref g) = self.ptxgen {
                return self.launch_ptxgen_gemv_m1(
                    &g.gemv_q8_0_m1,
                    w,
                    x_q8,
                    y,
                    n,
                    k,
                    32,
                    PTXGEN_K_GEMV_Q8_0_M1,
                    stream,
                );
            }
        }
        if m > 8 {
            self.launch_gemv_6(
                &self.gemv_q8_0_q8_1_mt16,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                32,
                16,
                8,
                "gemv_q8_0_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_6(
                &self.gemv_q8_0_q8_1,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                32,
                8,
                8,
                "gemv_q8_0_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_q8_0_small_n_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!(
                "gemv_q8_0_small_n_q8_1 requires k % 32 == 0, got {k}"
            ));
        }
        let grid_x = to_u32_nonzero(n, "n")?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemv_q8_0_small_n_q8_1 ABI.
        unsafe {
            self.gemv_q8_0_small_n_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemv_6(
        &self,
        func: &CudaFunction,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        k_align: usize,
        m_tile: usize,
        rows_per_cta: usize,
        label: &str,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % k_align != 0 {
            return Err(format!("{label} requires k % {k_align} == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, rows_per_cta)?;
        let grid_y = div_ceil_u32(m, m_tile)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches 6-arg k_muse_gemv_*_q8_1[_mt16] ABI.
        unsafe { func.launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemv_grid_7(
        &self,
        func: &CudaFunction,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        grid_ptr: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        k_align: usize,
        m_tile: usize,
        rows_per_cta: usize,
        label: &str,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % k_align != 0 {
            return Err(format!("{label} requires k % {k_align} == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, rows_per_cta)?;
        let grid_y = div_ceil_u32(m, m_tile)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut g_p = grid_ptr;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches 7-arg k_muse_gemv_iq*_q8_1[_mt16] ABI.
        unsafe { func.launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_to_f16_4(
        &self,
        func: &CudaFunction,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        k_shift: usize,
        label: &str,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        let k_align = 1usize << k_shift;
        if k % k_align != 0 {
            return Err(format!("{label} requires k % {k_align} == 0, got {k}"));
        }
        let total_blks = n
            .checked_mul(k >> k_shift)
            .ok_or_else(|| format!("{label} block count overflow"))?;
        let grid_x = div_ceil_u32(total_blks, 8)?.min(65_535);
        let mut w_p = w;
        let mut d_p = dst;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches 4-arg k_muse_*_to_f16 ABI.
        unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_to_f16_grid_5(
        &self,
        func: &CudaFunction,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        grid_ptr: CUdeviceptr,
        n: usize,
        k: usize,
        k_shift: usize,
        label: &str,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        let k_align = 1usize << k_shift;
        if k % k_align != 0 {
            return Err(format!("{label} requires k % {k_align} == 0, got {k}"));
        }
        let total_blks = n
            .checked_mul(k >> k_shift)
            .ok_or_else(|| format!("{label} block count overflow"))?;
        let grid_x = div_ceil_u32(total_blks, 8)?.min(65_535);
        let mut w_p = w;
        let mut d_p = dst;
        let mut g_p = grid_ptr;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches 5-arg k_muse_iq*_to_f16 ABI.
        unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub fn gemv_q5_k_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 1 {
            if let Some(ref g) = self.ptxgen {
                return self.launch_ptxgen_gemv_m1(
                    &g.gemv_q5_k_m1,
                    w,
                    x_q8,
                    y,
                    n,
                    k,
                    256,
                    PTXGEN_K_GEMV_Q5_K_M1,
                    stream,
                );
            }
        }
        if m > 8 {
            self.launch_gemv_6(
                &self.gemv_q5_k_q8_1_mt16,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                16,
                8,
                "gemv_q5_k_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_6(
                &self.gemv_q5_k_q8_1,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                8,
                8,
                "gemv_q5_k_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_q6_k_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 1 {
            if let Some(ref g) = self.ptxgen {
                return self.launch_ptxgen_gemv_m1(
                    &g.gemv_q6_k_m1,
                    w,
                    x_q8,
                    y,
                    n,
                    k,
                    256,
                    PTXGEN_K_GEMV_Q6_K_M1,
                    stream,
                );
            }
        }
        if m > 8 {
            self.launch_gemv_6(
                &self.gemv_q6_k_q8_1_mt16,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                16,
                8,
                "gemv_q6_k_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_6(
                &self.gemv_q6_k_q8_1,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                8,
                8,
                "gemv_q6_k_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_iq3_s_q8_1_m1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_iq3_s_q8_1_m1 requires k % 256 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 4)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut g_p = self.d_iq3s_grid.as_device_ptr();
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_iq3_s_q8_1_m1 ABI.
        unsafe {
            self.gemv_iq3_s_q8_1_m1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_iq3_xxs_q8_1_m1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!(
                "gemv_iq3_xxs_q8_1_m1 requires k % 256 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(n, 4)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut g_p = self.d_iq3xxs_grid.as_device_ptr();
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_iq3_xxs_q8_1_m1 ABI.
        unsafe {
            self.gemv_iq3_xxs_q8_1_m1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q3_k_q8_1_m1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_q3_k_q8_1_m1 requires k % 256 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 4)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_q3_k_q8_1_m1 ABI.
        unsafe {
            self.gemv_q3_k_q8_1_m1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_iq4_xs_q8_1_m1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_iq4_xs_q8_1_m1 requires k % 256 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 4)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_iq4_xs_q8_1_m1 ABI.
        unsafe {
            self.gemv_iq4_xs_q8_1_m1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_q2_k_q8_1_m1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_q2_k_q8_1_m1 requires k % 256 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 4)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_q2_k_q8_1_m1 ABI.
        unsafe {
            self.gemv_q2_k_q8_1_m1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_iq2_s_q8_1_m1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("gemv_iq2_s_q8_1_m1 requires k % 256 == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 4)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut g_p = self.d_iq2s_grid.as_device_ptr();
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemv_iq2_s_q8_1_m1 ABI.
        unsafe {
            self.gemv_iq2_s_q8_1_m1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemv_iq3_s_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 1 {
            return self.gemv_iq3_s_q8_1_m1(w, x_q8, y, n, k, stream);
        }
        let g = self.d_iq3s_grid.as_device_ptr();
        if m > 8 {
            self.launch_gemv_grid_7(
                &self.gemv_iq3_s_q8_1_mt16,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                16,
                4,
                "gemv_iq3_s_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_grid_7(
                &self.gemv_iq3_s_q8_1,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                8,
                8,
                "gemv_iq3_s_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_iq3_xxs_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 1 {
            return self.gemv_iq3_xxs_q8_1_m1(w, x_q8, y, n, k, stream);
        }
        let g = self.d_iq3xxs_grid.as_device_ptr();
        if m > 8 {
            self.launch_gemv_grid_7(
                &self.gemv_iq3_xxs_q8_1_mt16,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                16,
                8,
                "gemv_iq3_xxs_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_grid_7(
                &self.gemv_iq3_xxs_q8_1,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                8,
                8,
                "gemv_iq3_xxs_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_q3_k_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 1 {
            return self.gemv_q3_k_q8_1_m1(w, x_q8, y, n, k, stream);
        }
        if m > 8 {
            self.launch_gemv_6(
                &self.gemv_q3_k_q8_1_mt16,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                16,
                4,
                "gemv_q3_k_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_6(
                &self.gemv_q3_k_q8_1,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                8,
                8,
                "gemv_q3_k_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_iq4_xs_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 1 {
            return self.gemv_iq4_xs_q8_1_m1(w, x_q8, y, n, k, stream);
        }
        if m > 8 {
            self.launch_gemv_6(
                &self.gemv_iq4_xs_q8_1_mt16,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                16,
                8,
                "gemv_iq4_xs_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_6(
                &self.gemv_iq4_xs_q8_1,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                8,
                8,
                "gemv_iq4_xs_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_q2_k_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 1 {
            return self.gemv_q2_k_q8_1_m1(w, x_q8, y, n, k, stream);
        }
        if m > 8 {
            self.launch_gemv_6(
                &self.gemv_q2_k_q8_1_mt16,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                16,
                4,
                "gemv_q2_k_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_6(
                &self.gemv_q2_k_q8_1,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                256,
                8,
                8,
                "gemv_q2_k_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_iq2_s_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 1 {
            return self.gemv_iq2_s_q8_1_m1(w, x_q8, y, n, k, stream);
        }
        let g = self.d_iq2s_grid.as_device_ptr();
        if m > 8 {
            self.launch_gemv_grid_7(
                &self.gemv_iq2_s_q8_1_mt16,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                16,
                4,
                "gemv_iq2_s_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_grid_7(
                &self.gemv_iq2_s_q8_1,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                8,
                8,
                "gemv_iq2_s_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_iq2_xs_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let g = self.d_iq2xs_grid.as_device_ptr();
        if m > 8 {
            self.launch_gemv_grid_7(
                &self.gemv_iq2_xs_q8_1_mt16,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                16,
                4,
                "gemv_iq2_xs_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_grid_7(
                &self.gemv_iq2_xs_q8_1,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                8,
                4,
                "gemv_iq2_xs_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_iq2_xxs_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let g = self.d_iq2xxs_grid.as_device_ptr();
        if m > 8 {
            self.launch_gemv_grid_7(
                &self.gemv_iq2_xxs_q8_1_mt16,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                16,
                4,
                "gemv_iq2_xxs_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_grid_7(
                &self.gemv_iq2_xxs_q8_1,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                8,
                4,
                "gemv_iq2_xxs_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_iq1_m_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let g = self.d_iq1s_grid.as_device_ptr();
        if m > 8 {
            self.launch_gemv_grid_7(
                &self.gemv_iq1_m_q8_1_mt16,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                16,
                4,
                "gemv_iq1_m_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_grid_7(
                &self.gemv_iq1_m_q8_1,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                8,
                4,
                "gemv_iq1_m_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_iq1_s_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let g = self.d_iq1s_grid.as_device_ptr();
        if m > 8 {
            self.launch_gemv_grid_7(
                &self.gemv_iq1_s_q8_1_mt16,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                16,
                4,
                "gemv_iq1_s_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_grid_7(
                &self.gemv_iq1_s_q8_1,
                w,
                x_q8,
                y,
                g,
                m,
                n,
                k,
                256,
                8,
                4,
                "gemv_iq1_s_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_q2_0_q8_1(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m > 8 {
            self.launch_gemv_6(
                &self.gemv_q2_0_q8_1_mt16,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                64,
                16,
                4,
                "gemv_q2_0_q8_1_mt16",
                stream,
            )
        } else {
            self.launch_gemv_6(
                &self.gemv_q2_0_q8_1,
                w,
                x_q8,
                y,
                m,
                n,
                k,
                64,
                8,
                4,
                "gemv_q2_0_q8_1",
                stream,
            )
        }
    }

    pub fn gemv_f32(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(n, 4)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w;
        let mut x_p = x;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemv_f32_f32 ABI.
        unsafe {
            self.gemv_f32_f32
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_q4_k_q8_1_i8tc_64(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!(
                "gemm_q4_k_q8_1_i8tc_64 requires k % 256 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(m, 64)?;
        let grid_y = div_ceil_u32(n, 64)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemm_q4_k_q8_1_i8tc ABI.
        unsafe {
            self.gemm_q4_k_q8_1_i8tc
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_q4_k_q8_1_i8tc_m16(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!(
                "gemm_q4_k_q8_1_i8tc_m16 requires k % 256 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(m, 16)?;
        let grid_y = div_ceil_u32(n, 64)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemm_q4_k_q8_1_i8tc_m16 ABI.
        unsafe {
            self.gemm_q4_k_q8_1_i8tc_m16
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_q4_k_q8_1_reg_m16(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!(
                "gemm_q4_k_q8_1_reg_m16 requires k % 256 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(m, 16)?;
        let grid_y = div_ceil_u32(n, 32)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemm_q4_k_q8_1_reg_m16 ABI.
        unsafe {
            self.gemm_q4_k_q8_1_reg_m16
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_q4_k_q8_1_i8tc(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m <= 16 {
            self.gemv_q4_k_q8_1(w, x_q8, y, m, n, k, stream)
        } else {
            self.gemm_q4_k_q8_1_i8tc_64(w, x_q8, y, m, n, k, stream)
        }
    }

    pub fn gemm_q4_k_swiglu_q8_1_i8tc(
        &self,
        w_gate: CUdeviceptr,
        w_up: CUdeviceptr,
        x_q8: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 || n % 32 != 0 {
            return Err(format!(
                "gemm_q4_k_swiglu_q8_1_i8tc requires k % 256 == 0 and n % 32 == 0, got n={n}, k={k}"
            ));
        }
        let grid_x = div_ceil_u32(m, 32)?;
        let grid_y = div_ceil_u32(n, 32)?;
        let mut wg_p = w_gate;
        let mut wu_p = w_up;
        let mut x_p = x_q8;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut wg_p as *mut u64 as *mut c_void,
            &mut wu_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gemm_q4_k_swiglu_q8_1_i8tc ABI.
        unsafe {
            self.gemm_q4_k_swiglu_q8_1_i8tc
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_q4_0_q8_1_i8tc_64(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!(
                "gemm_q4_0_q8_1_i8tc_64 requires k % 32 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(m, 64)?;
        let grid_y = div_ceil_u32(n, 64)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemm_q4_0_q8_1_i8tc ABI.
        unsafe {
            self.gemm_q4_0_q8_1_i8tc
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_q4_0_q8_1_i8tc_m16(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!(
                "gemm_q4_0_q8_1_i8tc_m16 requires k % 32 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(m, 16)?;
        let grid_y = div_ceil_u32(n, 64)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemm_q4_0_q8_1_i8tc_m16 ABI.
        unsafe {
            self.gemm_q4_0_q8_1_i8tc_m16
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_q4_0_q8_1_i8tc(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m <= 16 {
            self.gemm_q4_0_q8_1_i8tc_m16(w, x_q8, y, m, n, k, stream)
        } else {
            self.gemm_q4_0_q8_1_i8tc_64(w, x_q8, y, m, n, k, stream)
        }
    }

    pub fn gemm_q4_0_soa_q8_1_i8tc_64(
        &self,
        w_soa: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!(
                "gemm_q4_0_soa_q8_1_i8tc_64 requires k % 32 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(m, 64)?;
        let grid_y = div_ceil_u32(n, 64)?;
        let mut w_p = w_soa;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemm_q4_0_soa_q8_1_i8tc ABI.
        unsafe {
            self.gemm_q4_0_soa_q8_1_i8tc
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_q4_0_soa_q8_1_i8tc_m16(
        &self,
        w_soa: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!(
                "gemm_q4_0_soa_q8_1_i8tc_m16 requires k % 32 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(m, 16)?;
        let grid_y = div_ceil_u32(n, 64)?;
        let mut w_p = w_soa;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_muse_gemm_q4_0_soa_q8_1_i8tc_m16 ABI.
        unsafe {
            self.gemm_q4_0_soa_q8_1_i8tc_m16
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gemm_q4_0_soa_q8_1_i8tc(
        &self,
        w_soa: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m <= 16 {
            self.gemm_q4_0_soa_q8_1_i8tc_m16(w_soa, x_q8, y, m, n, k, stream)
        } else {
            self.gemm_q4_0_soa_q8_1_i8tc_64(w_soa, x_q8, y, m, n, k, stream)
        }
    }

    pub fn q4_k_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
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
            .checked_mul(k >> 8)
            .ok_or_else(|| "q4_k_to_f16 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 16)?.min(65_535);
        let mut w_p = w;
        let mut d_p = dst;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_q4_k_to_f16 ABI.
        unsafe {
            self.q4_k_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn q4_0_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!("q4_0_to_f16 requires k % 32 == 0, got {k}"));
        }
        let total_blks = n
            .checked_mul(k >> 5)
            .ok_or_else(|| "q4_0_to_f16 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 8)?.min(65_535);
        let mut w_p = w;
        let mut d_p = dst;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_q4_0_to_f16 ABI.
        unsafe {
            self.q4_0_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn q8_0_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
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
            .checked_mul(k >> 5)
            .ok_or_else(|| "q8_0_to_f16 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 32)?.min(65_535);
        let mut w_p = w;
        let mut d_p = dst;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_q8_0_to_f16 ABI.
        unsafe {
            self.q8_0_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn q5_k_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("q5_k_to_f16 requires k % 256 == 0, got {k}"));
        }
        let total_blks = n
            .checked_mul(k >> 8)
            .ok_or_else(|| "q5_k_to_f16 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 8)?.min(65_535);
        let mut w_p = w;
        let mut d_p = dst;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_q5_k_to_f16 ABI.
        unsafe {
            self.q5_k_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn q6_k_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_4(&self.q6_k_to_f16, w, dst, n, k, 8, "q6_k_to_f16", stream)
    }

    pub fn iq3_s_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_grid_5(
            &self.iq3_s_to_f16,
            w,
            dst,
            self.d_iq3s_grid.as_device_ptr(),
            n,
            k,
            8,
            "iq3_s_to_f16",
            stream,
        )
    }

    pub fn iq3_xxs_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_grid_5(
            &self.iq3_xxs_to_f16,
            w,
            dst,
            self.d_iq3xxs_grid.as_device_ptr(),
            n,
            k,
            8,
            "iq3_xxs_to_f16",
            stream,
        )
    }

    pub fn q3_k_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_4(&self.q3_k_to_f16, w, dst, n, k, 8, "q3_k_to_f16", stream)
    }

    pub fn iq4_xs_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_4(&self.iq4_xs_to_f16, w, dst, n, k, 8, "iq4_xs_to_f16", stream)
    }

    pub fn q2_k_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_4(&self.q2_k_to_f16, w, dst, n, k, 8, "q2_k_to_f16", stream)
    }

    pub fn iq2_s_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_grid_5(
            &self.iq2_s_to_f16,
            w,
            dst,
            self.d_iq2s_grid.as_device_ptr(),
            n,
            k,
            8,
            "iq2_s_to_f16",
            stream,
        )
    }

    pub fn iq2_xs_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_grid_5(
            &self.iq2_xs_to_f16,
            w,
            dst,
            self.d_iq2xs_grid.as_device_ptr(),
            n,
            k,
            8,
            "iq2_xs_to_f16",
            stream,
        )
    }

    pub fn iq2_xxs_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_grid_5(
            &self.iq2_xxs_to_f16,
            w,
            dst,
            self.d_iq2xxs_grid.as_device_ptr(),
            n,
            k,
            8,
            "iq2_xxs_to_f16",
            stream,
        )
    }

    pub fn iq1_m_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_grid_5(
            &self.iq1_m_to_f16,
            w,
            dst,
            self.d_iq1s_grid.as_device_ptr(),
            n,
            k,
            8,
            "iq1_m_to_f16",
            stream,
        )
    }

    pub fn iq1_s_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_grid_5(
            &self.iq1_s_to_f16,
            w,
            dst,
            self.d_iq1s_grid.as_device_ptr(),
            n,
            k,
            8,
            "iq1_s_to_f16",
            stream,
        )
    }

    pub fn q2_0_to_f16(
        &self,
        w: CUdeviceptr,
        dst: CUdeviceptr,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_to_f16_4(&self.q2_0_to_f16, w, dst, n, k, 6, "q2_0_to_f16", stream)
    }

    fn cublas_gemm_tiled_from_f16_x<F>(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        row_bytes: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
        dequant: F,
    ) -> Result<(), String>
    where
        F: Fn(CUdeviceptr, CUdeviceptr, usize, usize, &CudaStream) -> Result<(), String>,
    {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let capped_stage = w_stage_elems.min(MUSE_L2_W_TILE_MAX_ELEMS);
        let raw_tile = (capped_stage / k).min(n);
        let tile_n = if raw_tile >= 16 && raw_tile < n {
            raw_tile & !15usize
        } else {
            raw_tile
        };
        if tile_n == 0 {
            return Err(format!(
                "cublas_gemm_tiled_from_f16_x w_stage_elems={w_stage_elems} cannot hold 1 row of k={k}"
            ));
        }
        let mut row0 = 0usize;
        while row0 < n {
            let tn = tile_n.min(n - row0);
            let w_off = row0
                .checked_mul(row_bytes)
                .ok_or_else(|| "cublas_gemm_tiled weight offset overflow".to_string())?;
            dequant(w + w_off as u64, w_f16_stage, tn, k, stream)?;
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

    pub fn gemm_q4_k_f16_tc_from_f16_x(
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
        if k % 256 != 0 {
            return Err(format!(
                "gemm_q4_k_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_Q4_K_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w_q4_k,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.q4_k_to_f16(wp, dst, tn, kk, st),
        )
    }

    pub fn gemm_q4_k_f16_tc(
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
            .ok_or_else(|| "gemm_q4_k_f16_tc x_elems overflow".to_string())?;
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        self.gemm_q4_k_f16_tc_from_f16_x(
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

    pub fn gemm_q4_0_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_q4_0: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 32 != 0 {
            return Err(format!(
                "gemm_q4_0_f16_tc_from_f16_x requires k % 32 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 5) * MUSE_Q4_0_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w_q4_0,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.q4_0_to_f16(wp, dst, tn, kk, st),
        )
    }

    pub fn gemm_q4_0_f16_tc(
        &self,
        cublas: &CublasHandle,
        w_q4_0: CUdeviceptr,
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
            .ok_or_else(|| "gemm_q4_0_f16_tc x_elems overflow".to_string())?;
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        self.gemm_q4_0_f16_tc_from_f16_x(
            cublas,
            w_q4_0,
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

    pub fn gemm_q8_0_f16_tc_from_f16_x(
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
        if k % 32 != 0 {
            return Err(format!(
                "gemm_q8_0_f16_tc_from_f16_x requires k % 32 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 5) * MUSE_Q8_0_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w_q8_0,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.q8_0_to_f16(wp, dst, tn, kk, st),
        )
    }

    pub fn gemm_q8_0_f16_tc(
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
            .ok_or_else(|| "gemm_q8_0_f16_tc x_elems overflow".to_string())?;
        self.f32_to_f16(x_f32, x_f16_stage, x_elems as u64, stream)?;
        self.gemm_q8_0_f16_tc_from_f16_x(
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

    pub fn gemm_q5_k_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_q5_k: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_q5_k_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_Q5_K_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w_q5_k,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.q5_k_to_f16(wp, dst, tn, kk, st),
        )
    }

    pub fn gemm_q6_k_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w_q6_k: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_q6_k_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_Q6_K_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w_q6_k,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.q6_k_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_iq3_s_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_iq3_s_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_IQ3_S_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.iq3_s_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_iq3_xxs_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_iq3_xxs_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_IQ3_XXS_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.iq3_xxs_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q3_k_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_q3_k_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_Q3_K_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.q3_k_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_iq4_xs_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_iq4_xs_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_IQ4_XS_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.iq4_xs_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q2_k_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_q2_k_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_Q2_K_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.q2_k_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_iq2_s_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_iq2_s_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_IQ2_S_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.iq2_s_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_iq2_xs_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_iq2_xs_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_IQ2_XS_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.iq2_xs_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_iq2_xxs_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_iq2_xxs_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_IQ2_XXS_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.iq2_xxs_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_iq1_m_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_iq1_m_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_IQ1_M_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.iq1_m_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_iq1_s_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 256 != 0 {
            return Err(format!(
                "gemm_iq1_s_f16_tc_from_f16_x requires k % 256 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 8) * MUSE_IQ1_S_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.iq1_s_to_f16(wp, dst, tn, kk, st),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q2_0_f16_tc_from_f16_x(
        &self,
        cublas: &CublasHandle,
        w: CUdeviceptr,
        x_f16: CUdeviceptr,
        w_f16_stage: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        w_stage_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if k % 64 != 0 {
            return Err(format!(
                "gemm_q2_0_f16_tc_from_f16_x requires k % 64 == 0, got {k}"
            ));
        }
        let row_bytes = (k >> 6) * MUSE_Q2_0_BLOCK_BYTES;
        self.cublas_gemm_tiled_from_f16_x(
            cublas,
            w,
            x_f16,
            w_f16_stage,
            y_f32,
            m,
            n,
            k,
            row_bytes,
            w_stage_elems,
            stream,
            |wp, dst, tn, kk, st| self.q2_0_to_f16(wp, dst, tn, kk, st),
        )
    }

    pub fn kv_append_q8_0(
        &self,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        k_cache_q8: CUdeviceptr,
        v_cache_q8: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        m: usize,
        n_kv_head: usize,
        head_dim: usize,
        ring_slots: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_kv_head == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim % 32 != 0 {
            return Err(format!(
                "kv_append_q8_0 requires head_dim % 32 == 0, got {head_dim}"
            ));
        }
        let total_blks = m
            .checked_mul(n_kv_head)
            .and_then(|v| v.checked_mul(head_dim >> 5))
            .ok_or_else(|| "kv_append_q8_0 block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 4)?;
        let mut ki_p = k_in;
        let mut vi_p = v_in;
        let mut kc_p = k_cache_q8;
        let mut vc_p = v_cache_q8;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut params = [
            &mut ki_p as *mut u64 as *mut c_void,
            &mut vi_p as *mut u64 as *mut c_void,
            &mut kc_p as *mut u64 as *mut c_void,
            &mut vc_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_kv_append_q8_0 ABI.
        unsafe {
            self.kv_append_q8_0
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn kv_append_f16(
        &self,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        k_cache_f16: CUdeviceptr,
        v_cache_f16: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        m: usize,
        n_kv_head: usize,
        head_dim: usize,
        ring_slots: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_kv_head == 0 || head_dim == 0 {
            return Ok(());
        }
        let total = m
            .checked_mul(n_kv_head)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| "kv_append_f16 element count overflow".to_string())?;
        let grid_x = div_ceil_u32(total, 256)?;
        let mut ki_p = k_in;
        let mut vi_p = v_in;
        let mut kc_p = k_cache_f16;
        let mut vc_p = v_cache_f16;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut params = [
            &mut ki_p as *mut u64 as *mut c_void,
            &mut vi_p as *mut u64 as *mut c_void,
            &mut kc_p as *mut u64 as *mut c_void,
            &mut vc_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_kv_append_f16 ABI.
        unsafe {
            self.kv_append_f16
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
        n_kv_head: usize,
        head_dim: usize,
        ring_slots: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_kv_head == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim % 32 != 0 {
            return Err(format!(
                "kv_append_q8_0_batched requires head_dim % 32 == 0, got {head_dim}"
            ));
        }
        let total_blks = m
            .checked_mul(n_kv_head)
            .and_then(|v| v.checked_mul(head_dim >> 5))
            .ok_or_else(|| "kv_append_q8_0_batched block count overflow".to_string())?;
        let grid_x = div_ceil_u32(total_blks, 4)?;
        let mut ki_p = k_in;
        let mut vi_p = v_in;
        let mut kp_p = k_cache_ptrs;
        let mut vp_p = v_cache_ptrs;
        let mut pos_p = positions;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut params = [
            &mut ki_p as *mut u64 as *mut c_void,
            &mut vi_p as *mut u64 as *mut c_void,
            &mut kp_p as *mut u64 as *mut c_void,
            &mut vp_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_kv_append_q8_0_batched ABI.
        unsafe {
            self.kv_append_q8_0_batched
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
        n_kv_head: usize,
        head_dim: usize,
        ring_slots: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_kv_head == 0 || head_dim == 0 {
            return Ok(());
        }
        let total = m
            .checked_mul(n_kv_head)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| "kv_append_f16_batched element count overflow".to_string())?;
        let grid_x = div_ceil_u32(total, 256)?;
        let mut ki_p = k_in;
        let mut vi_p = v_in;
        let mut kp_p = k_cache_ptrs;
        let mut vp_p = v_cache_ptrs;
        let mut pos_p = positions;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut params = [
            &mut ki_p as *mut u64 as *mut c_void,
            &mut vi_p as *mut u64 as *mut c_void,
            &mut kp_p as *mut u64 as *mut c_void,
            &mut vp_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_kv_append_f16_batched ABI.
        unsafe {
            self.kv_append_f16_batched
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gqa_attn_q8_0_mh8_scalar(
        &self,
        q: CUdeviceptr,
        k_cache_q8: CUdeviceptr,
        v_cache_q8: CUdeviceptr,
        k_cache_ptrs: CUdeviceptr,
        v_cache_ptrs: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        window: usize,
        ring_slots: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 || n_kv_head == 0 {
            return Ok(());
        }
        if n_head % n_kv_head != 0 {
            return Err(format!(
                "gqa_attn_q8_0_mh8 requires n_head % n_kv_head == 0, got {n_head}/{n_kv_head}"
            ));
        }
        if head_dim == 0 || head_dim > 128 || head_dim % 32 != 0 {
            return Err(format!(
                "gqa_attn_q8_0_mh8 requires head_dim in {{32,64,96,128}}, got {head_dim}"
            ));
        }
        let sp = n_splits.max(1);
        let rep = n_head / n_kv_head;
        let groups_per_kv = rep.div_ceil(8);
        let grid_x = to_u32_nonzero(n_kv_head * groups_per_kv, "gqa_grid_x")?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let grid_z = to_u32_nonzero(sp, "n_splits")?;
        let mut q_p = q;
        let mut kc_p = k_cache_q8;
        let mut vc_p = v_cache_q8;
        let mut kp_p = k_cache_ptrs;
        let mut vp_p = v_cache_ptrs;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut o_p = out;
        let mut pm_p = part_m;
        let mut pl_p = part_l;
        let mut po_p = part_o;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut win_i = to_i32(window, "window")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut sp_i = to_i32(sp, "n_splits")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut kc_p as *mut u64 as *mut c_void,
            &mut vc_p as *mut u64 as *mut c_void,
            &mut kp_p as *mut u64 as *mut c_void,
            &mut vp_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut pl_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut win_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gqa_attn_q8_0_mh8 ABI.
        unsafe {
            self.gqa_attn_q8_0_mh8
                .launch((grid_x, grid_y, grid_z), (256, 1, 1), 0, stream, &mut params)?;
        }
        if sp > 1 {
            self.gqa_splitk_combine(part_m, part_l, part_o, out, m, n_head, head_dim, sp, stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_verify_q8_0_mh8(
        &self,
        q: CUdeviceptr,
        k_cache_q8: CUdeviceptr,
        v_cache_q8: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        window: usize,
        ring_slots: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 || n_kv_head == 0 {
            return Ok(());
        }
        if n_head % n_kv_head != 0 {
            return Err(format!(
                "gqa_verify_q8_0_mh8 requires n_head % n_kv_head == 0, got {n_head}/{n_kv_head}"
            ));
        }
        if head_dim == 0 || head_dim > 128 || head_dim % 32 != 0 {
            return Err(format!(
                "gqa_verify_q8_0_mh8 requires head_dim in {{32,64,96,128}}, got {head_dim}"
            ));
        }
        let sp = n_splits.max(1);
        let rep = n_head / n_kv_head;
        let groups_per_kv = rep.div_ceil(8);
        let grid_x = to_u32_nonzero(n_kv_head * groups_per_kv, "gqa_grid_x")?;
        let grid_y = div_ceil_u32(m, 4)?;
        let grid_z = to_u32_nonzero(sp, "n_splits")?;
        let mut q_p = q;
        let mut kc_p = k_cache_q8;
        let mut vc_p = v_cache_q8;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut o_p = out;
        let mut pm_p = part_m;
        let mut pl_p = part_l;
        let mut po_p = part_o;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut win_i = to_i32(window, "window")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut sp_i = to_i32(sp, "n_splits")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut kc_p as *mut u64 as *mut c_void,
            &mut vc_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut pl_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut win_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gqa_verify_q8_0_mh8 ABI.
        unsafe {
            self.gqa_verify_q8_0_mh8
                .launch((grid_x, grid_y, grid_z), (256, 1, 1), 0, stream, &mut params)?;
        }
        if sp > 1 {
            self.gqa_splitk_combine(part_m, part_l, part_o, out, m, n_head, head_dim, sp, stream)?;
        }
        Ok(())
    }

    pub fn gqa_attn_q8_0_mh8(
        &self,
        q: CUdeviceptr,
        k_cache_q8: CUdeviceptr,
        v_cache_q8: CUdeviceptr,
        k_cache_ptrs: CUdeviceptr,
        v_cache_ptrs: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        window: usize,
        ring_slots: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let sp = n_splits.max(1);
        if m >= 64 && sp == 1 && k_cache_ptrs == 0 && v_cache_ptrs == 0 {
            return self.gqa_prefill_q8_0(
                q,
                k_cache_q8,
                v_cache_q8,
                positions,
                pos0,
                out,
                m,
                n_head,
                n_kv_head,
                head_dim,
                window,
                ring_slots,
                stream,
            );
        }
        if m >= 2 && k_cache_ptrs == 0 && v_cache_ptrs == 0 {
            return self.gqa_verify_q8_0_mh8(
                q,
                k_cache_q8,
                v_cache_q8,
                positions,
                pos0,
                out,
                part_m,
                part_l,
                part_o,
                m,
                n_head,
                n_kv_head,
                head_dim,
                window,
                ring_slots,
                sp,
                stream,
            );
        }
        self.gqa_attn_q8_0_mh8_scalar(
            q,
            k_cache_q8,
            v_cache_q8,
            k_cache_ptrs,
            v_cache_ptrs,
            positions,
            pos0,
            out,
            part_m,
            part_l,
            part_o,
            m,
            n_head,
            n_kv_head,
            head_dim,
            window,
            ring_slots,
            n_splits,
            stream,
        )
    }

    pub fn gqa_attn_f16_mh8_scalar(
        &self,
        q: CUdeviceptr,
        k_cache_f16: CUdeviceptr,
        v_cache_f16: CUdeviceptr,
        k_cache_ptrs: CUdeviceptr,
        v_cache_ptrs: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        window: usize,
        ring_slots: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 || n_kv_head == 0 {
            return Ok(());
        }
        if n_head % n_kv_head != 0 {
            return Err(format!(
                "gqa_attn_f16_mh8 requires n_head % n_kv_head == 0, got {n_head}/{n_kv_head}"
            ));
        }
        if head_dim == 0 || head_dim > 128 || head_dim % 4 != 0 {
            return Err(format!(
                "gqa_attn_f16_mh8 requires head_dim % 4 == 0 in 4..=128, got {head_dim}"
            ));
        }
        let sp = n_splits.max(1);
        let rep = n_head / n_kv_head;
        let groups_per_kv = rep.div_ceil(8);
        let grid_x = to_u32_nonzero(n_kv_head * groups_per_kv, "gqa_grid_x")?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let grid_z = to_u32_nonzero(sp, "n_splits")?;
        let mut q_p = q;
        let mut kc_p = k_cache_f16;
        let mut vc_p = v_cache_f16;
        let mut kp_p = k_cache_ptrs;
        let mut vp_p = v_cache_ptrs;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut o_p = out;
        let mut pm_p = part_m;
        let mut pl_p = part_l;
        let mut po_p = part_o;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut win_i = to_i32(window, "window")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut sp_i = to_i32(sp, "n_splits")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut kc_p as *mut u64 as *mut c_void,
            &mut vc_p as *mut u64 as *mut c_void,
            &mut kp_p as *mut u64 as *mut c_void,
            &mut vp_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut pl_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut win_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gqa_attn_f16_mh8 ABI.
        unsafe {
            self.gqa_attn_f16_mh8
                .launch((grid_x, grid_y, grid_z), (256, 1, 1), 0, stream, &mut params)?;
        }
        if sp > 1 {
            self.gqa_splitk_combine(part_m, part_l, part_o, out, m, n_head, head_dim, sp, stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_verify_f16_mh8(
        &self,
        q: CUdeviceptr,
        k_cache_f16: CUdeviceptr,
        v_cache_f16: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        window: usize,
        ring_slots: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 || n_kv_head == 0 {
            return Ok(());
        }
        if n_head % n_kv_head != 0 {
            return Err(format!(
                "gqa_verify_f16_mh8 requires n_head % n_kv_head == 0, got {n_head}/{n_kv_head}"
            ));
        }
        if head_dim == 0 || head_dim > 128 || head_dim % 4 != 0 {
            return Err(format!(
                "gqa_verify_f16_mh8 requires head_dim % 4 == 0 in 4..=128, got {head_dim}"
            ));
        }
        let sp = n_splits.max(1);
        let rep = n_head / n_kv_head;
        let groups_per_kv = rep.div_ceil(8);
        let grid_x = to_u32_nonzero(n_kv_head * groups_per_kv, "gqa_grid_x")?;
        let grid_y = div_ceil_u32(m, 4)?;
        let grid_z = to_u32_nonzero(sp, "n_splits")?;
        let mut q_p = q;
        let mut kc_p = k_cache_f16;
        let mut vc_p = v_cache_f16;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut o_p = out;
        let mut pm_p = part_m;
        let mut pl_p = part_l;
        let mut po_p = part_o;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut win_i = to_i32(window, "window")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut sp_i = to_i32(sp, "n_splits")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut kc_p as *mut u64 as *mut c_void,
            &mut vc_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut pm_p as *mut u64 as *mut c_void,
            &mut pl_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut win_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gqa_verify_f16_mh8 ABI.
        unsafe {
            self.gqa_verify_f16_mh8
                .launch((grid_x, grid_y, grid_z), (256, 1, 1), 0, stream, &mut params)?;
        }
        if sp > 1 {
            self.gqa_splitk_combine(part_m, part_l, part_o, out, m, n_head, head_dim, sp, stream)?;
        }
        Ok(())
    }

    pub fn gqa_attn_f16_mh8(
        &self,
        q: CUdeviceptr,
        k_cache_f16: CUdeviceptr,
        v_cache_f16: CUdeviceptr,
        k_cache_ptrs: CUdeviceptr,
        v_cache_ptrs: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        out: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        part_o: CUdeviceptr,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        window: usize,
        ring_slots: usize,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let sp = n_splits.max(1);
        if m >= 64 && sp == 1 && k_cache_ptrs == 0 && v_cache_ptrs == 0 {
            return self.gqa_prefill_f16(
                q,
                k_cache_f16,
                v_cache_f16,
                positions,
                pos0,
                out,
                m,
                n_head,
                n_kv_head,
                head_dim,
                window,
                ring_slots,
                stream,
            );
        }
        if m >= 2 && k_cache_ptrs == 0 && v_cache_ptrs == 0 {
            return self.gqa_verify_f16_mh8(
                q,
                k_cache_f16,
                v_cache_f16,
                positions,
                pos0,
                out,
                part_m,
                part_l,
                part_o,
                m,
                n_head,
                n_kv_head,
                head_dim,
                window,
                ring_slots,
                sp,
                stream,
            );
        }
        self.gqa_attn_f16_mh8_scalar(
            q,
            k_cache_f16,
            v_cache_f16,
            k_cache_ptrs,
            v_cache_ptrs,
            positions,
            pos0,
            out,
            part_m,
            part_l,
            part_o,
            m,
            n_head,
            n_kv_head,
            head_dim,
            window,
            ring_slots,
            n_splits,
            stream,
        )
    }

    pub fn gqa_splitk_combine(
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
        if head_dim > 128 {
            return Err(format!(
                "gqa_splitk_combine requires head_dim <= 128, got {head_dim}"
            ));
        }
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
        // SAFETY: Parameter layout matches k_muse_gqa_splitk_combine ABI.
        unsafe {
            self.gqa_splitk_combine.launch(
                (to_u32_nonzero(n_head, "n_head")?, to_u32_nonzero(m, "m")?, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gqa_prefill_q8_0(
        &self,
        q: CUdeviceptr,
        k_cache_q8: CUdeviceptr,
        v_cache_q8: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        out: CUdeviceptr,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        window: usize,
        ring_slots: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 || n_kv_head == 0 {
            return Ok(());
        }
        if n_head % n_kv_head != 0 {
            return Err(format!(
                "gqa_prefill_q8_0 requires n_head % n_kv_head == 0, got {n_head}/{n_kv_head}"
            ));
        }
        if head_dim == 0 || head_dim > 128 || head_dim % 32 != 0 {
            return Err(format!(
                "gqa_prefill_q8_0 requires head_dim in {{32,64,96,128}}, got {head_dim}"
            ));
        }
        let rep = n_head / n_kv_head;
        let total_q = m
            .checked_mul(rep)
            .ok_or_else(|| "gqa_prefill_q8_0 total_q overflow".to_string())?;
        let grid_x = div_ceil_u32(total_q, 64)?;
        let grid_y = to_u32_nonzero(n_kv_head, "n_kv_head")?;
        let mut q_p = q;
        let mut kc_p = k_cache_q8;
        let mut vc_p = v_cache_q8;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut o_p = out;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut win_i = to_i32(window, "window")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut kc_p as *mut u64 as *mut c_void,
            &mut vc_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut win_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gqa_prefill_q8_0 ABI.
        unsafe {
            self.gqa_prefill_q8_0
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gqa_prefill_f16(
        &self,
        q: CUdeviceptr,
        k_cache_f16: CUdeviceptr,
        v_cache_f16: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        out: CUdeviceptr,
        m: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        window: usize,
        ring_slots: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_head == 0 || n_kv_head == 0 {
            return Ok(());
        }
        if n_head % n_kv_head != 0 {
            return Err(format!(
                "gqa_prefill_f16 requires n_head % n_kv_head == 0, got {n_head}/{n_kv_head}"
            ));
        }
        if head_dim == 0 || head_dim > 128 || head_dim % 4 != 0 {
            return Err(format!(
                "gqa_prefill_f16 requires head_dim % 4 == 0 in 4..=128, got {head_dim}"
            ));
        }
        let rep = n_head / n_kv_head;
        let total_q = m
            .checked_mul(rep)
            .ok_or_else(|| "gqa_prefill_f16 total_q overflow".to_string())?;
        let grid_x = div_ceil_u32(total_q, 64)?;
        let grid_y = to_u32_nonzero(n_kv_head, "n_kv_head")?;
        let mut q_p = q;
        let mut kc_p = k_cache_f16;
        let mut vc_p = v_cache_f16;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut o_p = out;
        let mut m_i = to_i32(m, "m")?;
        let mut nh_i = to_i32(n_head, "n_head")?;
        let mut nkv_i = to_i32(n_kv_head, "n_kv_head")?;
        let mut hd_i = to_i32(head_dim, "head_dim")?;
        let mut win_i = to_i32(window, "window")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut kc_p as *mut u64 as *mut c_void,
            &mut vc_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut win_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_gqa_prefill_f16 ABI.
        unsafe {
            self.gqa_prefill_f16
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dflash2_prepare_step_from_argmax(
        &self,
        d_anchor_tok: CUdeviceptr,
        params_out: CUdeviceptr,
        anchor_fallback: i32,
        mask_tok_id: i32,
        block_size: usize,
        start_pos: i32,
        window: usize,
        rslot: i32,
        causal: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if block_size == 0 || block_size > MUSE_DFLASH2_BLOCK_MAX {
            return Err(format!(
                "dflash2_prepare_step_from_argmax block_size={block_size} out of 1..={MUSE_DFLASH2_BLOCK_MAX}"
            ));
        }
        let mut a_p = d_anchor_tok;
        let mut po_p = params_out;
        let mut af_i = anchor_fallback;
        let mut mk_i = mask_tok_id;
        let mut bs_i = to_i32(block_size, "block_size")?;
        let mut sp_i = start_pos;
        let mut win_i = to_i32(window, "window")?;
        let mut rs_i = rslot;
        let mut cs_i: i32 = i32::from(causal);
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut po_p as *mut u64 as *mut c_void,
            &mut af_i as *mut i32 as *mut c_void,
            &mut mk_i as *mut i32 as *mut c_void,
            &mut bs_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
            &mut win_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut cs_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_prepare_step_from_argmax ABI.
        unsafe {
            self.dflash2_prepare_step_from_argmax
                .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dflash2_tap_copy_f32(
        &self,
        src_h: CUdeviceptr,
        dst_taps: CUdeviceptr,
        m: usize,
        hidden: usize,
        n_taps: usize,
        tap_idx: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || hidden == 0 {
            return Ok(());
        }
        if tap_idx >= n_taps {
            return Err(format!(
                "dflash2_tap_copy_f32 tap_idx={tap_idx} >= n_taps={n_taps}"
            ));
        }
        let grid_x = div_ceil_u32(hidden, 256)?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut s_p = src_h;
        let mut d_p = dst_taps;
        let mut m_i = to_i32(m, "m")?;
        let mut h_i = to_i32(hidden, "hidden")?;
        let mut nt_i = to_i32(n_taps, "n_taps")?;
        let mut ti_i = to_i32(tap_idx, "tap_idx")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut h_i as *mut i32 as *mut c_void,
            &mut nt_i as *mut i32 as *mut c_void,
            &mut ti_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_tap_copy_f32 ABI.
        unsafe {
            self.dflash2_tap_copy_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dflash2_conv_prep_q8_1(
        &self,
        x: CUdeviceptr,
        dyn_all: CUdeviceptr,
        base_k: CUdeviceptr,
        y_f32: CUdeviceptr,
        y_q8: CUdeviceptr,
        b: usize,
        hidden: usize,
        ks: usize,
        gs: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if b == 0 || hidden == 0 {
            return Ok(());
        }
        if hidden % 32 != 0 || gs == 0 || hidden % gs != 0 {
            return Err(format!(
                "dflash2_conv_prep_q8_1 invalid hidden={hidden}, gs={gs}"
            ));
        }
        let grid_x = to_u32_nonzero(hidden >> 5, "hidden_blks")?;
        let grid_y = to_u32_nonzero(b, "b")?;
        let mut x_p = x;
        let mut d_p = dyn_all;
        let mut bk_p = base_k;
        let mut yf_p = y_f32;
        let mut yq_p = y_q8;
        let mut b_i = to_i32(b, "b")?;
        let mut h_i = to_i32(hidden, "hidden")?;
        let mut ks_i = to_i32(ks, "ks")?;
        let mut gs_i = to_i32(gs, "gs")?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut bk_p as *mut u64 as *mut c_void,
            &mut yf_p as *mut u64 as *mut c_void,
            &mut yq_p as *mut u64 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut h_i as *mut i32 as *mut c_void,
            &mut ks_i as *mut i32 as *mut c_void,
            &mut gs_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_conv_prep_q8_1 ABI.
        unsafe {
            self.dflash2_conv_prep_q8_1
                .launch((grid_x, grid_y, 1), (32, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dflash2_conv_finish_add(
        &self,
        x: CUdeviceptr,
        dyn_all: CUdeviceptr,
        base_k: CUdeviceptr,
        h_inout: CUdeviceptr,
        b: usize,
        hidden: usize,
        ks: usize,
        gs: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if b == 0 || hidden == 0 {
            return Ok(());
        }
        if gs == 0 || hidden % gs != 0 {
            return Err(format!(
                "dflash2_conv_finish_add invalid hidden={hidden}, gs={gs}"
            ));
        }
        let grid_x = div_ceil_u32(hidden, 256)?;
        let grid_y = to_u32_nonzero(b, "b")?;
        let mut x_p = x;
        let mut d_p = dyn_all;
        let mut bk_p = base_k;
        let mut h_p = h_inout;
        let mut b_i = to_i32(b, "b")?;
        let mut hid_i = to_i32(hidden, "hidden")?;
        let mut ks_i = to_i32(ks, "ks")?;
        let mut gs_i = to_i32(gs, "gs")?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut bk_p as *mut u64 as *mut c_void,
            &mut h_p as *mut u64 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut hid_i as *mut i32 as *mut c_void,
            &mut ks_i as *mut i32 as *mut c_void,
            &mut gs_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_conv_finish_add ABI.
        unsafe {
            self.dflash2_conv_finish_add
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dflash2_ctx_kv_write_f16(
        &self,
        k_raw: CUdeviceptr,
        v_raw: CUdeviceptr,
        k_norm: CUdeviceptr,
        positions: CUdeviceptr,
        pos0: i32,
        ring_k_l: CUdeviceptr,
        ring_v_l: CUdeviceptr,
        m: usize,
        nkv: usize,
        hd: usize,
        ring_slots: usize,
        eps: f32,
        rope_theta: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || nkv == 0 {
            return Ok(());
        }
        if hd == 0 || hd > 128 || hd % 2 != 0 || ring_slots == 0 {
            return Err(format!(
                "dflash2_ctx_kv_write_f16 invalid hd={hd}, ring_slots={ring_slots}"
            ));
        }
        let mut kr_p = k_raw;
        let mut vr_p = v_raw;
        let mut kn_p = k_norm;
        let mut pos_p = positions;
        let mut p0_i = pos0;
        let mut rk_p = ring_k_l;
        let mut rv_p = ring_v_l;
        let mut m_i = to_i32(m, "m")?;
        let mut nkv_i = to_i32(nkv, "nkv")?;
        let mut hd_i = to_i32(hd, "hd")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut eps_f = eps;
        let mut th_f = rope_theta;
        let mut params = [
            &mut kr_p as *mut u64 as *mut c_void,
            &mut vr_p as *mut u64 as *mut c_void,
            &mut kn_p as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0_i as *mut i32 as *mut c_void,
            &mut rk_p as *mut u64 as *mut c_void,
            &mut rv_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
            &mut th_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_ctx_kv_write_f16 ABI.
        unsafe {
            self.dflash2_ctx_kv_write_f16.launch(
                (to_u32_nonzero(nkv, "nkv")?, to_u32_nonzero(m, "m")?, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn dflash2_sw_gqa_attn_f16(
        &self,
        q: CUdeviceptr,
        k_blk: CUdeviceptr,
        v_blk: CUdeviceptr,
        ring_k_l: CUdeviceptr,
        ring_v_l: CUdeviceptr,
        step_params: CUdeviceptr,
        out: CUdeviceptr,
        b: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        ring_slots: usize,
        window: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if b == 0 || nh == 0 || nkv == 0 {
            return Ok(());
        }
        if nh % nkv != 0 || hd == 0 || hd > 128 || ring_slots == 0 {
            return Err(format!(
                "dflash2_sw_gqa_attn_f16 invalid nh={nh}, nkv={nkv}, hd={hd}, ring_slots={ring_slots}"
            ));
        }
        let mut q_p = q;
        let mut kb_p = k_blk;
        let mut vb_p = v_blk;
        let mut rk_p = ring_k_l;
        let mut rv_p = ring_v_l;
        let mut st_p = step_params;
        let mut o_p = out;
        let mut b_i = to_i32(b, "b")?;
        let mut nh_i = to_i32(nh, "nh")?;
        let mut nkv_i = to_i32(nkv, "nkv")?;
        let mut hd_i = to_i32(hd, "hd")?;
        let mut rs_i = to_i32(ring_slots, "ring_slots")?;
        let mut win_i = to_i32(window, "window")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut kb_p as *mut u64 as *mut c_void,
            &mut vb_p as *mut u64 as *mut c_void,
            &mut rk_p as *mut u64 as *mut c_void,
            &mut rv_p as *mut u64 as *mut c_void,
            &mut st_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut win_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_sw_gqa_attn_f16 ABI.
        unsafe {
            self.dflash2_sw_gqa_attn_f16.launch(
                (to_u32_nonzero(nh, "nh")?, to_u32_nonzero(b, "b")?, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn dflash2_head_subset_q4_k_q8_1(
        &self,
        w: CUdeviceptr,
        vocab_ids: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_sub == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!(
                "dflash2_head_subset_q4_k_q8_1 requires k % 256 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(n_sub, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w;
        let mut v_p = vocab_ids;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut m_i = to_i32(m, "m")?;
        let mut ns_i = to_i32(n_sub, "n_sub")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_head_subset_q4_k_q8_1 ABI.
        unsafe {
            self.dflash2_head_subset_q4_k_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dflash2_head_subset_q8_0_q8_1(
        &self,
        w: CUdeviceptr,
        vocab_ids: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_sub == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(format!(
                "dflash2_head_subset_q8_0_q8_1 requires k % 32 == 0, got {k}"
            ));
        }
        let grid_x = div_ceil_u32(n_sub, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w;
        let mut v_p = vocab_ids;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut m_i = to_i32(m, "m")?;
        let mut ns_i = to_i32(n_sub, "n_sub")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_head_subset_q8_0_q8_1 ABI.
        unsafe {
            self.dflash2_head_subset_q8_0_q8_1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dflash2_head_subset_f32(
        &self,
        w: CUdeviceptr,
        vocab_ids: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n_sub: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n_sub == 0 || k == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(n_sub, 8)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut w_p = w;
        let mut v_p = vocab_ids;
        let mut x_p = x;
        let mut y_p = y;
        let mut m_i = to_i32(m, "m")?;
        let mut ns_i = to_i32(n_sub, "n_sub")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_head_subset_f32 ABI.
        unsafe {
            self.dflash2_head_subset_f32
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn dflash2_topk(
        &self,
        logits: CUdeviceptr,
        vocab_ids: CUdeviceptr,
        part_ids: CUdeviceptr,
        part_vals: CUdeviceptr,
        out_ids: CUdeviceptr,
        out_vals: CUdeviceptr,
        n_rows: usize,
        n_vocab: usize,
        k_sel: usize,
        n_parts: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_rows == 0 || n_vocab == 0 || k_sel == 0 {
            return Ok(());
        }
        if k_sel > MUSE_DFLASH2_TOPK_MAX {
            return Err(format!(
                "dflash2_topk k_sel={k_sel} exceeds max {MUSE_DFLASH2_TOPK_MAX}"
            ));
        }
        let np = n_parts.clamp(1, 256);
        let grid_x = to_u32_nonzero(np, "n_parts")?;
        let grid_y = to_u32_nonzero(n_rows, "n_rows")?;
        let mut l_p = logits;
        let mut v_p = vocab_ids;
        let mut pi_p = part_ids;
        let mut pv_p = part_vals;
        let mut nr_i = to_i32(n_rows, "n_rows")?;
        let mut nv_i = to_i32(n_vocab, "n_vocab")?;
        let mut ks_i = to_i32(k_sel, "k_sel")?;
        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut nr_i as *mut i32 as *mut c_void,
            &mut nv_i as *mut i32 as *mut c_void,
            &mut ks_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_topk_s1 ABI.
        unsafe {
            self.dflash2_topk_s1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }
        let mut oi_p = out_ids;
        let mut ov_p = out_vals;
        let mut np_i = to_i32(np, "n_parts")?;
        let mut p2 = [
            &mut pi_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut oi_p as *mut u64 as *mut c_void,
            &mut ov_p as *mut u64 as *mut c_void,
            &mut nr_i as *mut i32 as *mut c_void,
            &mut np_i as *mut i32 as *mut c_void,
            &mut ks_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_topk_s2 ABI.
        unsafe {
            self.dflash2_topk_s2
                .launch((grid_y, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    pub fn dflash2_select_path(
        &self,
        step_params: CUdeviceptr,
        pred_cb: CUdeviceptr,
        succ_cb: CUdeviceptr,
        sel_hp: CUdeviceptr,
        top_ids: CUdeviceptr,
        top_vals: CUdeviceptr,
        out_path: CUdeviceptr,
        out_top1: CUdeviceptr,
        out_probs: CUdeviceptr,
        draft_rows: usize,
        rank: usize,
        k_sel: usize,
        cb_dtype: i32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if draft_rows == 0 {
            return Ok(());
        }
        if rank == 0 || rank > 512 || k_sel == 0 || k_sel > MUSE_DFLASH2_TOPK_MAX {
            return Err(format!(
                "dflash2_select_path invalid rank={rank}, k_sel={k_sel}"
            ));
        }
        let mut st_p = step_params;
        let mut pr_p = pred_cb;
        let mut su_p = succ_cb;
        let mut hp_p = sel_hp;
        let mut ti_p = top_ids;
        let mut tv_p = top_vals;
        let mut op_p = out_path;
        let mut ot_p = out_top1;
        let mut pb_p = out_probs;
        let mut dr_i = to_i32(draft_rows, "draft_rows")?;
        let mut rk_i = to_i32(rank, "rank")?;
        let mut ks_i = to_i32(k_sel, "k_sel")?;
        let mut dt_i = cb_dtype;
        let mut params = [
            &mut st_p as *mut u64 as *mut c_void,
            &mut pr_p as *mut u64 as *mut c_void,
            &mut su_p as *mut u64 as *mut c_void,
            &mut hp_p as *mut u64 as *mut c_void,
            &mut ti_p as *mut u64 as *mut c_void,
            &mut tv_p as *mut u64 as *mut c_void,
            &mut op_p as *mut u64 as *mut c_void,
            &mut ot_p as *mut u64 as *mut c_void,
            &mut pb_p as *mut u64 as *mut c_void,
            &mut dr_i as *mut i32 as *mut c_void,
            &mut rk_i as *mut i32 as *mut c_void,
            &mut ks_i as *mut i32 as *mut c_void,
            &mut dt_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_dflash2_select_path ABI.
        unsafe {
            self.dflash2_select_path
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn logit_scale_softcap_f32(
        &self,
        logits: CUdeviceptr,
        n: u64,
        logit_scale: f32,
        softcap: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u64_to_u32(n, 1024)?;
        let mut l_p = logits;
        let mut n_u = n;
        let mut ls_f = logit_scale;
        let mut sc_f = softcap;
        let mut params = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u64 as *mut c_void,
            &mut ls_f as *mut f32 as *mut c_void,
            &mut sc_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_logit_scale_softcap_f32 ABI.
        unsafe {
            self.logit_scale_softcap_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn argmax_prob_logits_inv_t(
        &self,
        logits: CUdeviceptr,
        d_inv_temps: CUdeviceptr,
        part_val: CUdeviceptr,
        part_idx: CUdeviceptr,
        part_sum: CUdeviceptr,
        out_token_id: CUdeviceptr,
        out_max_val: CUdeviceptr,
        out_max_prob: CUdeviceptr,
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
        let mut it_p = d_inv_temps;
        let mut pv_p = part_val;
        let mut pi_p = part_idx;
        let mut ps_p = part_sum;
        let mut m_i = to_i32(m, "m")?;
        let mut v_i = to_i32(vocab_size, "vocab_size")?;
        let mut p1 = [
            &mut l_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_argmax_prob_s1 ABI (d_inv_temps == 0 allowed).
        unsafe {
            self.argmax_prob_s1
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }
        let mut ot_p = out_token_id;
        let mut om_p = out_max_val;
        let mut op_p = out_max_prob;
        let mut nb_i = to_i32(nb, "n_blocks")?;
        let mut p2 = [
            &mut pv_p as *mut u64 as *mut c_void,
            &mut pi_p as *mut u64 as *mut c_void,
            &mut ps_p as *mut u64 as *mut c_void,
            &mut it_p as *mut u64 as *mut c_void,
            &mut ot_p as *mut u64 as *mut c_void,
            &mut om_p as *mut u64 as *mut c_void,
            &mut op_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nb_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_argmax_prob_s2 ABI (d_inv_temps == 0 allowed).
        unsafe {
            self.argmax_prob_s2
                .launch((grid_y, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    pub fn argmax_prob_logits(
        &self,
        logits: CUdeviceptr,
        part_val: CUdeviceptr,
        part_idx: CUdeviceptr,
        part_sum: CUdeviceptr,
        out_token_id: CUdeviceptr,
        out_max_val: CUdeviceptr,
        out_max_prob: CUdeviceptr,
        m: usize,
        vocab_size: usize,
        n_blocks: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.argmax_prob_logits_inv_t(
            logits,
            0,
            part_val,
            part_idx,
            part_sum,
            out_token_id,
            out_max_val,
            out_max_prob,
            m,
            vocab_size,
            n_blocks,
            stream,
        )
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
        if top_k > MUSE_LOGITS_TOPK_MAX {
            return Err(format!(
                "logits_topk top_k={top_k} exceeds max {MUSE_LOGITS_TOPK_MAX}"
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
        // SAFETY: Parameter layout matches k_muse_logits_topk_s1 ABI and top_k <= 64 is validated.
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
        // SAFETY: Parameter layout matches k_muse_logits_topk_s2 ABI.
        unsafe {
            self.logits_topk_s2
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
        let np = n_parts.clamp(1, MUSE_HIST1024_PARTS);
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
        // SAFETY: Parameter layout matches k_muse_logits_hist1024_s1 ABI.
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
        // SAFETY: Parameter layout matches k_muse_logits_hist1024_s2 ABI and MuseHist1024WireDevice.
        unsafe {
            self.logits_hist1024_s2
                .launch((grid_y, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_ptxgen_gemv_m1(
        &self,
        func: &CudaFunction,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        n: usize,
        k: usize,
        k_align: usize,
        label: &str,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if k % k_align != 0 {
            return Err(format!("{label} requires k % {k_align} == 0, got {k}"));
        }
        let grid_x = div_ceil_u32(n, 8)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut w_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches 5-arg k_ptxgen_gemv_*_q8_1_m1 ABI.
        unsafe { func.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ptxgen_gemv_q4_k_q8_1_mt(
        &self,
        w: CUdeviceptr,
        x_q8: CUdeviceptr,
        y: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("ptxgen_gemv_q4_k_q8_1_mt requires k % 256 == 0, got {k}"));
        }
        let g = self
            .ptxgen
            .as_ref()
            .ok_or_else(|| "ti-ptxgen disabled (TI_PTXGEN=0)".to_string())?;
        let grid_x = div_ceil_u32(n, 8)?;
        let grid_y = div_ceil_u32(m, 4)?;
        let mut w_p = w;
        let mut x_p = x_q8;
        let mut y_p = y;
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
        // SAFETY: Parameter layout matches k_ptxgen_gemv_q4_k_q8_1_mt ABI.
        unsafe {
            g.gemv_q4_k_mt
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ptxgen_hfused_qkvg_q4_k(
        &self,
        w_q: CUdeviceptr,
        w_k: CUdeviceptr,
        w_v: CUdeviceptr,
        w_g: CUdeviceptr,
        x_q8: CUdeviceptr,
        y_q: CUdeviceptr,
        y_k: CUdeviceptr,
        y_v: CUdeviceptr,
        y_g: CUdeviceptr,
        n_q: usize,
        n_k: usize,
        n_v: usize,
        n_g: usize,
        m: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!("ptxgen_hfused_qkvg_q4_k requires k % 256 == 0, got {k}"));
        }
        let g = self
            .ptxgen
            .as_ref()
            .ok_or_else(|| "ti-ptxgen disabled (TI_PTXGEN=0)".to_string())?;
        let n_total = n_q
            .saturating_add(n_k)
            .saturating_add(n_v)
            .saturating_add(n_g);
        if n_total == 0 {
            return Ok(());
        }
        let grid_x = div_ceil_u32(n_total, 8)?;
        let grid_y = div_ceil_u32(m, 4)?;
        let mut wq_p = w_q;
        let mut wk_p = w_k;
        let mut wv_p = w_v;
        let mut wg_p = w_g;
        let mut x_p = x_q8;
        let mut yq_p = y_q;
        let mut yk_p = y_k;
        let mut yv_p = y_v;
        let mut yg_p = y_g;
        let mut nq_i = to_i32(n_q, "n_q")?;
        let mut nk_i = to_i32(n_k, "n_k")?;
        let mut nv_i = to_i32(n_v, "n_v")?;
        let mut ng_i = to_i32(n_g, "n_g")?;
        let mut m_i = to_i32(m, "m")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut wq_p as *mut u64 as *mut c_void,
            &mut wk_p as *mut u64 as *mut c_void,
            &mut wv_p as *mut u64 as *mut c_void,
            &mut wg_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut yq_p as *mut u64 as *mut c_void,
            &mut yk_p as *mut u64 as *mut c_void,
            &mut yv_p as *mut u64 as *mut c_void,
            &mut yg_p as *mut u64 as *mut c_void,
            &mut nq_i as *mut i32 as *mut c_void,
            &mut nk_i as *mut i32 as *mut c_void,
            &mut nv_i as *mut i32 as *mut c_void,
            &mut ng_i as *mut i32 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_ptxgen_muse_hfused_qkvg_q4_k ABI.
        unsafe {
            g.hfused_qkvg_q4_k
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ptxgen_gate_up_swiglu_q8_q4_k(
        &self,
        w_gate: CUdeviceptr,
        w_up: CUdeviceptr,
        x_q8: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 || n % 32 != 0 {
            return Err(format!(
                "ptxgen_gate_up_swiglu_q8_q4_k requires k % 256 == 0 and n % 32 == 0, got n={n}, k={k}"
            ));
        }
        let g = self
            .ptxgen
            .as_ref()
            .ok_or_else(|| "ti-ptxgen disabled (TI_PTXGEN=0)".to_string())?;
        let grid_x = div_ceil_u32(n, 32)?;
        let grid_y = div_ceil_u32(m, 4)?;
        let mut wg_p = w_gate;
        let mut wu_p = w_up;
        let mut x_p = x_q8;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut params = [
            &mut wg_p as *mut u64 as *mut c_void,
            &mut wu_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_ptxgen_muse_gate_up_swiglu_q8_q4_k ABI.
        unsafe {
            g.gate_up_swiglu_q8_q4_k
                .launch((grid_x, grid_y, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ptxgen_down_res_norm_q8_q4_k(
        &self,
        w_down: CUdeviceptr,
        x_q8: CUdeviceptr,
        h_io: CUdeviceptr,
        norm_w: CUdeviceptr,
        out_f32: CUdeviceptr,
        out_q8_1: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(format!(
                "ptxgen_down_res_norm_q8_q4_k requires k % 256 == 0, got k={k}"
            ));
        }
        if (out_q8_1 != 0 || norm_w != 0) && n % 32 != 0 {
            return Err(format!(
                "ptxgen_down_res_norm_q8_q4_k requires n % 32 == 0 when norm_w/out_q8_1 != 0, got n={n}"
            ));
        }
        let g = self
            .ptxgen
            .as_ref()
            .ok_or_else(|| "ti-ptxgen disabled (TI_PTXGEN=0)".to_string())?;
        let grid_x = to_u32_nonzero(m, "m")?;
        let mut wd_p = w_down;
        let mut x_p = x_q8;
        let mut h_p = h_io;
        let mut nw_p = norm_w;
        let mut of_p = out_f32;
        let mut oq_p = out_q8_1;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut eps_f = eps;
        let mut params = [
            &mut wd_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut h_p as *mut u64 as *mut c_void,
            &mut nw_p as *mut u64 as *mut c_void,
            &mut of_p as *mut u64 as *mut c_void,
            &mut oq_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_ptxgen_muse_down_res_norm_q8_q4_k ABI.
        unsafe {
            g.down_res_norm_q8_q4_k
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ptxgen_dflash2_persistent(
        &self,
        state_ptr: CUdeviceptr,
        tile_ready: CUdeviceptr,
        barrier_ctr: CUdeviceptr,
        ring_credits: CUdeviceptr,
        n_layers: usize,
        n_tiles: usize,
        d_model: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_layers == 0 || n_tiles == 0 || d_model == 0 {
            return Ok(());
        }
        let g = self
            .ptxgen
            .as_ref()
            .ok_or_else(|| "ti-ptxgen disabled (TI_PTXGEN=0)".to_string())?;
        let mut st_p = state_ptr;
        let mut tr_p = tile_ready;
        let mut bc_p = barrier_ctr;
        let mut rc_p = ring_credits;
        let mut nl_i = to_i32(n_layers, "n_layers")?;
        let mut nt_i = to_i32(n_tiles, "n_tiles")?;
        let mut dm_i = to_i32(d_model, "d_model")?;
        let mut params = [
            &mut st_p as *mut u64 as *mut c_void,
            &mut tr_p as *mut u64 as *mut c_void,
            &mut bc_p as *mut u64 as *mut c_void,
            &mut rc_p as *mut u64 as *mut c_void,
            &mut nl_i as *mut i32 as *mut c_void,
            &mut nt_i as *mut i32 as *mut c_void,
            &mut dm_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_ptxgen_dflash2_persistent ABI.
        unsafe {
            g.dflash2_persistent
                .launch((SM75_SM_COUNT, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_low_rank_add_f16_r32_legacy(
        &self,
        x_f32: CUdeviceptr,
        a_f16: CUdeviceptr,
        b_f16: CUdeviceptr,
        y_io: CUdeviceptr,
        row_scales: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        rank: usize,
        default_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if rank == 0 || rank > SM75_MAX_LORA_RANK as usize {
            return Err(format!(
                "lora_low_rank_add_f16_r32 rank {rank} outside 1..={SM75_MAX_LORA_RANK}"
            ));
        }
        let grid_x = div_ceil_u32(n, 128)?;
        let grid_y = to_u32_nonzero(m, "m")?;
        let mut x_p = x_f32;
        let mut a_p = a_f16;
        let mut b_p = b_f16;
        let mut y_p = y_io;
        let mut s_p = row_scales;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut k_i = to_i32(k, "k")?;
        let mut r_i = to_i32(rank, "rank")?;
        let mut ds_f = default_scale;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut a_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut ds_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_lora_low_rank_add_f16_r32 ABI and rank in 1..=32 is validated.
        unsafe {
            self.lora_low_rank_add_f16_r32
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_low_rank_add_f16_r32(
        &self,
        x_f32: CUdeviceptr,
        a_f16: CUdeviceptr,
        b_f16: CUdeviceptr,
        y_io: CUdeviceptr,
        row_scales: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        rank: usize,
        default_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if rank == 0 || rank > SM75_MAX_LORA_RANK as usize {
            return Err(format!(
                "lora_low_rank_add_f16_r32 rank {rank} outside 1..={SM75_MAX_LORA_RANK}"
            ));
        }
        if let Some(ref g) = self.ptxgen {
            let grid_x = div_ceil_u32(n, 4)?;
            let grid_y = to_u32_nonzero(m, "m")?;
            let mut x_p = x_f32;
            let mut a_p = a_f16;
            let mut b_p = b_f16;
            let mut y_p = y_io;
            let mut s_p = row_scales;
            let mut m_i = to_i32(m, "m")?;
            let mut n_i = to_i32(n, "n")?;
            let mut k_i = to_i32(k, "k")?;
            let mut r_i = to_i32(rank, "rank")?;
            let mut ds_f = default_scale;
            let mut params = [
                &mut x_p as *mut u64 as *mut c_void,
                &mut a_p as *mut u64 as *mut c_void,
                &mut b_p as *mut u64 as *mut c_void,
                &mut y_p as *mut u64 as *mut c_void,
                &mut s_p as *mut u64 as *mut c_void,
                &mut m_i as *mut i32 as *mut c_void,
                &mut n_i as *mut i32 as *mut c_void,
                &mut k_i as *mut i32 as *mut c_void,
                &mut r_i as *mut i32 as *mut c_void,
                &mut ds_f as *mut f32 as *mut c_void,
            ];
            // SAFETY: Parameter layout matches k_ptxgen_lora_low_rank_add_f16_r32 ABI and rank in 1..=32 is validated.
            return unsafe {
                g.lora_low_rank_add_f16_r32
                    .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
            };
        }
        self.lora_low_rank_add_f16_r32_legacy(
            x_f32,
            a_f16,
            b_f16,
            y_io,
            row_scales,
            m,
            n,
            k,
            rank,
            default_scale,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_a_proj_f16_r32_legacy(
        &self,
        x_f32: CUdeviceptr,
        a_f16: CUdeviceptr,
        h_f32: CUdeviceptr,
        row_scales: CUdeviceptr,
        m: usize,
        k: usize,
        rank: usize,
        default_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        if rank == 0 || rank > SM75_MAX_LORA_RANK as usize {
            return Err(format!(
                "lora_a_proj_f16_r32 rank {rank} outside 1..={SM75_MAX_LORA_RANK}"
            ));
        }
        let grid_x = to_u32_nonzero(rank, "rank")?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut x_p = x_f32;
        let mut a_p = a_f16;
        let mut h_p = h_f32;
        let mut s_p = row_scales;
        let mut m_i = to_i32(m, "m")?;
        let mut k_i = to_i32(k, "k")?;
        let mut r_i = to_i32(rank, "rank")?;
        let mut ds_f = default_scale;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut a_p as *mut u64 as *mut c_void,
            &mut h_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut ds_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_lora_a_proj_f16_r32 ABI and rank in 1..=32 is validated.
        unsafe {
            self.lora_a_proj_f16_r32
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_b_add_f16_r32_legacy(
        &self,
        h_f32: CUdeviceptr,
        b_f16: CUdeviceptr,
        y_io: CUdeviceptr,
        row_scales: CUdeviceptr,
        m: usize,
        n: usize,
        rank: usize,
        default_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if rank == 0 || rank > SM75_MAX_LORA_RANK as usize {
            return Err(format!(
                "lora_b_add_f16_r32 rank {rank} outside 1..={SM75_MAX_LORA_RANK}"
            ));
        }
        let grid_x = div_ceil_u32(n, 4)?;
        let grid_y = div_ceil_u32(m, 8)?;
        let mut h_p = h_f32;
        let mut b_p = b_f16;
        let mut y_p = y_io;
        let mut s_p = row_scales;
        let mut m_i = to_i32(m, "m")?;
        let mut n_i = to_i32(n, "n")?;
        let mut r_i = to_i32(rank, "rank")?;
        let mut ds_f = default_scale;
        let mut params = [
            &mut h_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut ds_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Parameter layout matches k_muse_lora_b_add_f16_r32 ABI and rank in 1..=32 is validated.
        unsafe {
            self.lora_b_add_f16_r32
                .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_a_proj_f16_r32(
        &self,
        x_f32: CUdeviceptr,
        a_f16: CUdeviceptr,
        h_f32: CUdeviceptr,
        row_scales: CUdeviceptr,
        m: usize,
        k: usize,
        rank: usize,
        default_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        if rank == 0 || rank > SM75_MAX_LORA_RANK as usize {
            return Err(format!(
                "lora_a_proj_f16_r32 rank {rank} outside 1..={SM75_MAX_LORA_RANK}"
            ));
        }
        if let Some(ref g) = self.ptxgen {
            let grid_x = to_u32_nonzero(rank, "rank")?;
            let grid_y = div_ceil_u32(m, 8)?;
            let mut x_p = x_f32;
            let mut a_p = a_f16;
            let mut h_p = h_f32;
            let mut s_p = row_scales;
            let mut m_i = to_i32(m, "m")?;
            let mut k_i = to_i32(k, "k")?;
            let mut r_i = to_i32(rank, "rank")?;
            let mut ds_f = default_scale;
            let mut params = [
                &mut x_p as *mut u64 as *mut c_void,
                &mut a_p as *mut u64 as *mut c_void,
                &mut h_p as *mut u64 as *mut c_void,
                &mut s_p as *mut u64 as *mut c_void,
                &mut m_i as *mut i32 as *mut c_void,
                &mut k_i as *mut i32 as *mut c_void,
                &mut r_i as *mut i32 as *mut c_void,
                &mut ds_f as *mut f32 as *mut c_void,
            ];
            // SAFETY: Parameter layout matches k_ptxgen_lora_a_proj_f16_r32 ABI and rank in 1..=32 is validated.
            return unsafe {
                g.lora_a_proj_f16_r32
                    .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
            };
        }
        self.lora_a_proj_f16_r32_legacy(
            x_f32,
            a_f16,
            h_f32,
            row_scales,
            m,
            k,
            rank,
            default_scale,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_b_add_f16_r32(
        &self,
        h_f32: CUdeviceptr,
        b_f16: CUdeviceptr,
        y_io: CUdeviceptr,
        row_scales: CUdeviceptr,
        m: usize,
        n: usize,
        rank: usize,
        default_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if rank == 0 || rank > SM75_MAX_LORA_RANK as usize {
            return Err(format!(
                "lora_b_add_f16_r32 rank {rank} outside 1..={SM75_MAX_LORA_RANK}"
            ));
        }
        if let Some(ref g) = self.ptxgen {
            let grid_x = div_ceil_u32(n, 4)?;
            let grid_y = div_ceil_u32(m, 8)?;
            let mut h_p = h_f32;
            let mut b_p = b_f16;
            let mut y_p = y_io;
            let mut s_p = row_scales;
            let mut m_i = to_i32(m, "m")?;
            let mut n_i = to_i32(n, "n")?;
            let mut r_i = to_i32(rank, "rank")?;
            let mut ds_f = default_scale;
            let mut params = [
                &mut h_p as *mut u64 as *mut c_void,
                &mut b_p as *mut u64 as *mut c_void,
                &mut y_p as *mut u64 as *mut c_void,
                &mut s_p as *mut u64 as *mut c_void,
                &mut m_i as *mut i32 as *mut c_void,
                &mut n_i as *mut i32 as *mut c_void,
                &mut r_i as *mut i32 as *mut c_void,
                &mut ds_f as *mut f32 as *mut c_void,
            ];
            // SAFETY: Parameter layout matches k_ptxgen_lora_b_add_f16_r32 ABI and rank in 1..=32 is validated.
            return unsafe {
                g.lora_b_add_f16_r32
                    .launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut params)
            };
        }
        self.lora_b_add_f16_r32_legacy(
            h_f32,
            b_f16,
            y_io,
            row_scales,
            m,
            n,
            rank,
            default_scale,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_2stage_add_f16_r32_legacy(
        &self,
        x_f32: CUdeviceptr,
        a_f16: CUdeviceptr,
        b_f16: CUdeviceptr,
        h_scratch: CUdeviceptr,
        y_io: CUdeviceptr,
        row_scales: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        rank: usize,
        default_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.lora_a_proj_f16_r32_legacy(
            x_f32,
            a_f16,
            h_scratch,
            row_scales,
            m,
            k,
            rank,
            default_scale,
            stream,
        )?;
        self.lora_b_add_f16_r32_legacy(
            h_scratch,
            b_f16,
            y_io,
            row_scales,
            m,
            n,
            rank,
            default_scale,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_2stage_add_f16_r32(
        &self,
        x_f32: CUdeviceptr,
        a_f16: CUdeviceptr,
        b_f16: CUdeviceptr,
        h_scratch: CUdeviceptr,
        y_io: CUdeviceptr,
        row_scales: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        rank: usize,
        default_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.lora_a_proj_f16_r32(
            x_f32,
            a_f16,
            h_scratch,
            row_scales,
            m,
            k,
            rank,
            default_scale,
            stream,
        )?;
        self.lora_b_add_f16_r32(
            h_scratch,
            b_f16,
            y_io,
            row_scales,
            m,
            n,
            rank,
            default_scale,
            stream,
        )
    }
}
