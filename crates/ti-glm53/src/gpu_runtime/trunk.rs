use std::ffi::c_void;

use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{
    validate_launch_config, CopyEventSlot, CublasLtHandle, CudaBuffer, CudaContext, CudaEvent,
    CudaFunction, CudaModule, CudaPinnedBuffer, CudaScratchArena, CudaStream, LruGraphCache,
};
use ti_kv::{KvDtype, KvPageBudget, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};

use crate::config::{Glm53Config, Glm53KvQuant};
use crate::exl3_loader::TrellisCodebook;
use crate::exl3_math::{
    codebook_kernel_id, is_valid_trellis_bits, E4M3_TO_F32, MUL1_E4M3_F16_BITS, MUL1_E4M3_F32,
    MUL1_F16_BITS, MUL1_F32,
};
use crate::ptx::{
    load_or_compile_glm53_exl3_ptx, load_or_compile_glm53_ptx, GLM53_EXL3_K_BF16_GEMV_BATCH,
    GLM53_EXL3_K_BF16_GEMV_M1, GLM53_EXL3_K_BF16_GEMV_M1_SMALL_N,
    GLM53_EXL3_K_BF16_TO_F16_RECONSTRUCT, GLM53_EXL3_K_F16_GEMV_M1, GLM53_EXL3_K_F32_GEMV_M1,
    GLM53_EXL3_K_F32_TO_F16_CONVERT, GLM53_EXL3_K_FP8_E4M3_B128_GEMV,
    GLM53_EXL3_K_FP8_E4M3_B128_RECONSTRUCT_F16, GLM53_EXL3_K_FWHT128_ADD_F32,
    GLM53_EXL3_K_FWHT128_F32, GLM53_EXL3_K_FWHT128_MULTI_SUH_F32,
    GLM53_EXL3_K_FWHT128_SCATTER_UNITS_F32, GLM53_EXL3_K_INT8_G64_GEMV,
    GLM53_EXL3_K_INT8_G64_GEMV_SMALL_N, GLM53_EXL3_K_INT8_G64_RECONSTRUCT_F16,
    GLM53_EXL3_K_MUL1F16_K6_GEMV_BATCH, GLM53_EXL3_K_MUL1F16_K6_GEMV_M1,
    GLM53_EXL3_K_MUL1F16_K6_GEMV_M1_SPLITK, GLM53_EXL3_K_MUL1F16_K6_RECONSTRUCT_F16_NK, GLM53_EXL3_K_MUL1_GEMV_BATCH, GLM53_EXL3_K_MUL1_GEMV_M1, GLM53_EXL3_K_MXFP8_G32_GEMV,
    GLM53_EXL3_K_MXFP8_G32_GEMV_SMALL_N, GLM53_EXL3_K_MXFP8_G32_RECONSTRUCT_F16,
    GLM53_EXL3_K_RECONSTRUCT_F16, GLM53_EXL3_K_RECONSTRUCT_F16_NK,
    GLM53_EXL3_K_UNIT128_MIXED_GEMV_BATCH, GLM53_EXL3_K_UNIT128_MIXED_GEMV_M1,
    GLM53_EXL3_K_UNIT128_MIXED_RECONSTRUCT_F16_NK_GROUPED, GLM53_K_EXTRACT_Q_PE_F32,
    GLM53_K_GATHER_ROWS_F32, GLM53_K_IDX_K_Q8_STORE, GLM53_K_IDX_ROPE_STORE_Q8_BATCH,
    GLM53_K_INDEXER_SCORE_F32, GLM53_K_INDEXER_SCORE_F32_PAGED_BATCH, GLM53_K_INDEXER_SCORE_Q8,
    GLM53_K_INDEXER_SCORE_Q8_PAGED_BATCH, GLM53_K_INTERLEAVE_KV_SPLIT_F32,
    GLM53_K_LAYERNORM_BATCH_F32, GLM53_K_LAYERNORM_F32, GLM53_K_MLA_ABSORBED_DECODE_F32,
    GLM53_K_MLA_ABSORB_Q_BF16_BATCH, GLM53_K_MLA_ABSORB_Q_F16, GLM53_K_MLA_ABSORB_Q_F16_BATCH,
    GLM53_K_MLA_ABSORB_Q_FP8_B128_BATCH, GLM53_K_MLA_ABSORB_Q_INT8_G64_BATCH,
    GLM53_K_MLA_EXPANDED_ATTN_DECODE, GLM53_K_MLA_EXTRACT_ROPE_Q_PE_BATCH,
    GLM53_K_MLA_KV_Q8_DEQUANT_BATCH, GLM53_K_MLA_KV_Q8_F16KPE_STORE, GLM53_K_MLA_KV_Q8_STORE,
    GLM53_K_MLA_PREFILL_BATCH_F32, GLM53_K_MLA_PREP_KV_STORE_Q8_BATCH,
    GLM53_K_MLA_PROJECT_V_BF16_BATCH, GLM53_K_MLA_PROJECT_V_F16, GLM53_K_MLA_PROJECT_V_F16_BATCH,
    GLM53_K_MLA_PROJECT_V_FP8_B128_BATCH, GLM53_K_MLA_PROJECT_V_INT8_G64_BATCH,
    GLM53_K_MLA_Q8_ATTN_DECODE, GLM53_K_MLA_Q8_F16KPE_ATTN_DECODE,
    GLM53_K_MLA_Q8_SPLITK_COMBINE_F32, GLM53_K_MLA_Q8_SPLITK_F32, GLM53_K_MLA_ROPE_INTERLEAVED_F32,
    GLM53_K_RMSNORM_BATCH_F32, GLM53_K_RMSNORM_F32, GLM53_K_ROUTER_SIGMOID_BIAS_TOPK,
    GLM53_K_ROUTER_SIGMOID_BIAS_TOPK_BATCH, GLM53_K_SCATTER_WEIGHTED_ADD_F32,
    GLM53_K_SWIGLU_CLAMP_F32, GLM53_K_VCACHE_SWIGLU_SCATTER, GLM53_K_VEC_ADD2_F32,
    GLM53_K_VEC_ADD_F32, GLM53_K_VEC_SCALE_ADD_F32,
};

use super::arena::build_glm53_gpu_scratch_layout;

const CUBLASLT_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;
const CUBLASLT_CACHE_CAPACITY: usize = 2048;
const DEFAULT_H2D_STAGE_BYTES: usize = 8 * 1024 * 1024;
const K_FP8_E4M3_B128_GEMV_BATCH: &str = "k_fp8_e4m3_b128_gemv_batch";
const K_INT8_G64_GEMV_BATCH: &str = "k_int8_g64_gemv_batch";
const K_MXFP8_G32_GEMV_BATCH: &str = "k_mxfp8_g32_gemv_batch";
const K_F16_GEMV_BATCH: &str = "k_f16_gemv_batch";
const K_IDX_K_Q8_PAGED_DEQUANT_F16: &str = "k_glm53_idx_k_q8_paged_dequant_f16";
const K_IDX_RELU_REDUCE_F32: &str = "k_glm53_idx_relu_reduce_f32";
const K_IDX_TOPK_RADIX_I32: &str = "k_glm53_idx_topk_radix_i32";
const K_MLA_PACK_Q_F16: &str = "k_glm53_mla_pack_q_f16";
const K_MLA_DEQUANT_KV_PACK_VT_F16: &str = "k_glm53_mla_dequant_kv_pack_vt_f16";
const K_MLA_SOFTMAX_F32_TO_F16: &str = "k_glm53_mla_softmax_f32_to_f16";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Glm53GraphKey {
    pub m_batch: u16,
    pub layer_group: u8,
    pub kv_bucket: u16,
}

pub struct Glm53CudaKernels {
    ctx: CudaContext,
    compute_stream: CudaStream,
    h2d_stream: CudaStream,
    d2h_stream: CudaStream,
    ev_router_ready: CudaEvent,
    ev_d2h_done: CudaEvent,
    _base_mod: CudaModule,
    _exl3_mod: CudaModule,
    fn_rmsnorm_f32: CudaFunction,
    fn_layernorm_f32: CudaFunction,
    fn_swiglu_clamp_f32: CudaFunction,
    fn_indexer_score_f32: CudaFunction,
    fn_mla_rope_interleaved_f32: CudaFunction,
    fn_mla_absorbed_decode_f32: CudaFunction,
    fn_vec_add_f32: CudaFunction,
    fn_vec_scale_add_f32: CudaFunction,
    fn_vcache_swiglu_scatter: CudaFunction,
    fn_router_sigmoid_bias_topk: CudaFunction,
    fn_extract_q_pe_f32: CudaFunction,
    fn_mla_kv_q8_store: CudaFunction,
    fn_mla_kv_q8_dequant_batch: CudaFunction,
    fn_mla_q8_attn_decode: CudaFunction,
    fn_mla_expanded_attn_decode: CudaFunction,
    fn_interleave_kv_split_f32: CudaFunction,
    fn_mla_kv_q8_f16kpe_store: CudaFunction,
    fn_idx_k_q8_store: CudaFunction,
    fn_indexer_score_q8: CudaFunction,
    fn_mla_q8_f16kpe_attn_decode: CudaFunction,
    fn_mla_absorb_q_f16: CudaFunction,
    fn_mla_project_v_f16: CudaFunction,
    fn_rmsnorm_batch_f32: CudaFunction,
    fn_layernorm_batch_f32: CudaFunction,
    fn_router_sigmoid_bias_topk_batch: CudaFunction,
    fn_indexer_score_q8_paged_batch: CudaFunction,
    fn_indexer_score_f32_paged_batch: CudaFunction,
    fn_gather_rows_f32: CudaFunction,
    fn_scatter_weighted_add_f32: CudaFunction,
    fn_mla_prep_kv_store_q8_batch: CudaFunction,
    fn_mla_extract_rope_q_pe_batch: CudaFunction,
    fn_idx_rope_store_q8_batch: CudaFunction,
    fn_mla_absorb_q_f16_batch: CudaFunction,
    fn_mla_prefill_batch_f32: CudaFunction,
    fn_mla_project_v_f16_batch: CudaFunction,
    fn_mla_absorb_q_int8_g64_batch: CudaFunction,
    fn_mla_absorb_q_fp8_b128_batch: CudaFunction,
    fn_mla_absorb_q_bf16_batch: CudaFunction,
    fn_mla_project_v_int8_g64_batch: CudaFunction,
    fn_mla_project_v_fp8_b128_batch: CudaFunction,
    fn_mla_project_v_bf16_batch: CudaFunction,
    fn_mla_q8_splitk_f32: CudaFunction,
    fn_mla_q8_splitk_combine_f32: CudaFunction,
    fn_vec_add2_f32: CudaFunction,
    fn_idx_k_q8_paged_dequant_f16: CudaFunction,
    fn_idx_relu_reduce_f32: CudaFunction,
    fn_idx_topk_radix_i32: CudaFunction,
    fn_mla_pack_q_f16: CudaFunction,
    fn_mla_dequant_kv_pack_vt_f16: CudaFunction,
    fn_mla_softmax_f32_to_f16: CudaFunction,
    fn_exl3_gemv_m1: CudaFunction,
    fn_exl3_gemv_batch: CudaFunction,
    fn_exl3_mul1f16_k6_gemv_m1: CudaFunction,
    fn_exl3_mul1f16_k6_gemv_m1_splitk: CudaFunction,
    fn_exl3_mul1f16_k6_gemv_batch: CudaFunction,
    fn_exl3_unit128_mixed_gemv_m1: CudaFunction,
    fn_exl3_unit128_mixed_gemv_batch: CudaFunction,
    fn_exl3_unit128_mixed_reconstruct_f16_nk_grouped: CudaFunction,
    fn_exl3_reconstruct_f16: CudaFunction,
    fn_exl3_reconstruct_f16_nk: CudaFunction,
    fn_exl3_mul1f16_k6_reconstruct_f16_nk: CudaFunction,
    fn_fwht128_f32: CudaFunction,
    fn_fwht128_add_f32: CudaFunction,
    fn_fwht128_multi_suh_f32: CudaFunction,
    fn_fwht128_scatter_units_f32: CudaFunction,
    fn_fp8_b128_gemv: CudaFunction,
    fn_fp8_b128_gemv_batch: CudaFunction,
    fn_int8_g64_gemv: CudaFunction,
    fn_int8_g64_gemv_small_n: CudaFunction,
    fn_int8_g64_gemv_batch: CudaFunction,
    fn_mxfp8_g32_gemv: CudaFunction,
    fn_mxfp8_g32_gemv_small_n: CudaFunction,
    fn_mxfp8_g32_gemv_batch: CudaFunction,
    fn_bf16_gemv_m1: CudaFunction,
    fn_bf16_gemv_m1_small_n: CudaFunction,
    fn_bf16_gemv_batch: CudaFunction,
    fn_f32_gemv_m1: CudaFunction,
    fn_f16_gemv_m1: CudaFunction,
    fn_f16_gemv_batch: CudaFunction,
    fn_fp8_b128_reconstruct_f16: CudaFunction,
    fn_int8_g64_reconstruct_f16: CudaFunction,
    fn_mxfp8_g32_reconstruct_f16: CudaFunction,
    fn_bf16_to_f16_reconstruct: CudaFunction,
    fn_f32_to_f16_convert: CudaFunction,
    d_lut_f32: CudaBuffer,
    d_lut_u16: CudaBuffer,
    scratch: CudaScratchArena,
    cublaslt: Option<CublasLtHandle>,
    graph_cache: LruGraphCache<Glm53GraphKey>,
    h2d_slots: [CopyEventSlot<CudaPinnedBuffer>; 2],
    h2d_cursor: usize,
    device_name: String,
    cc_major: i32,
    cc_minor: i32,
    vram_allocated_bytes: usize,
}

impl Glm53CudaKernels {
    pub fn new(
        device_id: i32,
        cfg: &Glm53Config,
        max_batch: usize,
        prefill_chunk: usize,
        graph_cache_capacity: usize,
        h2d_stage_bytes: usize,
    ) -> Result<Self, String> {
        let ctx = CudaContext::new(device_id)?;
        let info = ctx.device_info(device_id)?;
        let compute_stream = ctx.new_stream()?;
        let h2d_stream = ctx.new_stream_low_priority()?;
        let d2h_stream = ctx.new_stream()?;
        let ev_router_ready = ctx.new_event()?;
        let ev_d2h_done = ctx.new_event()?;

        let base_ptx = load_or_compile_glm53_ptx()?;
        let exl3_ptx = load_or_compile_glm53_exl3_ptx()?;
        let base_mod = ctx.load_ptx(&base_ptx)?;
        let exl3_mod = ctx.load_ptx(&exl3_ptx)?;

        let fn_rmsnorm_f32 = base_mod.function(GLM53_K_RMSNORM_F32)?;
        let fn_layernorm_f32 = base_mod.function(GLM53_K_LAYERNORM_F32)?;
        let fn_swiglu_clamp_f32 = base_mod.function(GLM53_K_SWIGLU_CLAMP_F32)?;
        let fn_indexer_score_f32 = base_mod.function(GLM53_K_INDEXER_SCORE_F32)?;
        let fn_mla_rope_interleaved_f32 = base_mod.function(GLM53_K_MLA_ROPE_INTERLEAVED_F32)?;
        let fn_mla_absorbed_decode_f32 = base_mod.function(GLM53_K_MLA_ABSORBED_DECODE_F32)?;
        let fn_vec_add_f32 = base_mod.function(GLM53_K_VEC_ADD_F32)?;
        let fn_vec_scale_add_f32 = base_mod.function(GLM53_K_VEC_SCALE_ADD_F32)?;
        let fn_vcache_swiglu_scatter = base_mod.function(GLM53_K_VCACHE_SWIGLU_SCATTER)?;
        let fn_router_sigmoid_bias_topk = base_mod.function(GLM53_K_ROUTER_SIGMOID_BIAS_TOPK)?;
        let fn_extract_q_pe_f32 = base_mod.function(GLM53_K_EXTRACT_Q_PE_F32)?;
        let fn_mla_kv_q8_store = base_mod.function(GLM53_K_MLA_KV_Q8_STORE)?;
        let fn_mla_kv_q8_dequant_batch = base_mod.function(GLM53_K_MLA_KV_Q8_DEQUANT_BATCH)?;
        let fn_mla_q8_attn_decode = base_mod.function(GLM53_K_MLA_Q8_ATTN_DECODE)?;
        let fn_mla_expanded_attn_decode = base_mod.function(GLM53_K_MLA_EXPANDED_ATTN_DECODE)?;
        let fn_interleave_kv_split_f32 = base_mod.function(GLM53_K_INTERLEAVE_KV_SPLIT_F32)?;
        let fn_mla_kv_q8_f16kpe_store = base_mod.function(GLM53_K_MLA_KV_Q8_F16KPE_STORE)?;
        let fn_idx_k_q8_store = base_mod.function(GLM53_K_IDX_K_Q8_STORE)?;
        let fn_indexer_score_q8 = base_mod.function(GLM53_K_INDEXER_SCORE_Q8)?;
        let fn_mla_q8_f16kpe_attn_decode = base_mod.function(GLM53_K_MLA_Q8_F16KPE_ATTN_DECODE)?;
        let fn_mla_absorb_q_f16 = base_mod.function(GLM53_K_MLA_ABSORB_Q_F16)?;
        let fn_mla_project_v_f16 = base_mod.function(GLM53_K_MLA_PROJECT_V_F16)?;
        let fn_rmsnorm_batch_f32 = base_mod.function(GLM53_K_RMSNORM_BATCH_F32)?;
        let fn_layernorm_batch_f32 = base_mod.function(GLM53_K_LAYERNORM_BATCH_F32)?;
        let fn_router_sigmoid_bias_topk_batch =
            base_mod.function(GLM53_K_ROUTER_SIGMOID_BIAS_TOPK_BATCH)?;
        let fn_indexer_score_q8_paged_batch =
            base_mod.function(GLM53_K_INDEXER_SCORE_Q8_PAGED_BATCH)?;
        let fn_indexer_score_f32_paged_batch =
            base_mod.function(GLM53_K_INDEXER_SCORE_F32_PAGED_BATCH)?;
        let fn_gather_rows_f32 = base_mod.function(GLM53_K_GATHER_ROWS_F32)?;
        let fn_scatter_weighted_add_f32 = base_mod.function(GLM53_K_SCATTER_WEIGHTED_ADD_F32)?;
        let fn_mla_prep_kv_store_q8_batch =
            base_mod.function(GLM53_K_MLA_PREP_KV_STORE_Q8_BATCH)?;
        let fn_mla_extract_rope_q_pe_batch =
            base_mod.function(GLM53_K_MLA_EXTRACT_ROPE_Q_PE_BATCH)?;
        let fn_idx_rope_store_q8_batch = base_mod.function(GLM53_K_IDX_ROPE_STORE_Q8_BATCH)?;
        let fn_mla_absorb_q_f16_batch = base_mod.function(GLM53_K_MLA_ABSORB_Q_F16_BATCH)?;
        let fn_mla_prefill_batch_f32 = base_mod.function(GLM53_K_MLA_PREFILL_BATCH_F32)?;
        let fn_mla_project_v_f16_batch = base_mod.function(GLM53_K_MLA_PROJECT_V_F16_BATCH)?;
        let fn_mla_absorb_q_int8_g64_batch =
            base_mod.function(GLM53_K_MLA_ABSORB_Q_INT8_G64_BATCH)?;
        let fn_mla_absorb_q_fp8_b128_batch =
            base_mod.function(GLM53_K_MLA_ABSORB_Q_FP8_B128_BATCH)?;
        let fn_mla_absorb_q_bf16_batch = base_mod.function(GLM53_K_MLA_ABSORB_Q_BF16_BATCH)?;
        let fn_mla_project_v_int8_g64_batch =
            base_mod.function(GLM53_K_MLA_PROJECT_V_INT8_G64_BATCH)?;
        let fn_mla_project_v_fp8_b128_batch =
            base_mod.function(GLM53_K_MLA_PROJECT_V_FP8_B128_BATCH)?;
        let fn_mla_project_v_bf16_batch = base_mod.function(GLM53_K_MLA_PROJECT_V_BF16_BATCH)?;
        let fn_mla_q8_splitk_f32 = base_mod.function(GLM53_K_MLA_Q8_SPLITK_F32)?;
        let fn_mla_q8_splitk_combine_f32 = base_mod.function(GLM53_K_MLA_Q8_SPLITK_COMBINE_F32)?;
        let fn_vec_add2_f32 = base_mod.function(GLM53_K_VEC_ADD2_F32)?;
        let fn_idx_k_q8_paged_dequant_f16 = base_mod.function(K_IDX_K_Q8_PAGED_DEQUANT_F16)?;
        let fn_idx_relu_reduce_f32 = base_mod.function(K_IDX_RELU_REDUCE_F32)?;
        let fn_idx_topk_radix_i32 = base_mod.function(K_IDX_TOPK_RADIX_I32)?;
        let fn_mla_pack_q_f16 = base_mod.function(K_MLA_PACK_Q_F16)?;
        let fn_mla_dequant_kv_pack_vt_f16 = base_mod.function(K_MLA_DEQUANT_KV_PACK_VT_F16)?;
        let fn_mla_softmax_f32_to_f16 = base_mod.function(K_MLA_SOFTMAX_F32_TO_F16)?;

        let fn_exl3_gemv_m1 = exl3_mod.function(GLM53_EXL3_K_MUL1_GEMV_M1)?;
        let fn_exl3_gemv_batch = exl3_mod.function(GLM53_EXL3_K_MUL1_GEMV_BATCH)?;
        let fn_exl3_mul1f16_k6_gemv_m1 = exl3_mod.function(GLM53_EXL3_K_MUL1F16_K6_GEMV_M1)?;
        let fn_exl3_mul1f16_k6_gemv_m1_splitk =
            exl3_mod.function(GLM53_EXL3_K_MUL1F16_K6_GEMV_M1_SPLITK)?;
        let fn_exl3_mul1f16_k6_gemv_batch =
            exl3_mod.function(GLM53_EXL3_K_MUL1F16_K6_GEMV_BATCH)?;
        let fn_exl3_unit128_mixed_gemv_m1 =
            exl3_mod.function(GLM53_EXL3_K_UNIT128_MIXED_GEMV_M1)?;
        let fn_exl3_unit128_mixed_gemv_batch =
            exl3_mod.function(GLM53_EXL3_K_UNIT128_MIXED_GEMV_BATCH)?;
        let fn_exl3_unit128_mixed_reconstruct_f16_nk_grouped =
            exl3_mod.function(GLM53_EXL3_K_UNIT128_MIXED_RECONSTRUCT_F16_NK_GROUPED)?;
        let fn_exl3_reconstruct_f16 = exl3_mod.function(GLM53_EXL3_K_RECONSTRUCT_F16)?;
        let fn_exl3_reconstruct_f16_nk = exl3_mod.function(GLM53_EXL3_K_RECONSTRUCT_F16_NK)?;
        let fn_exl3_mul1f16_k6_reconstruct_f16_nk =
            exl3_mod.function(GLM53_EXL3_K_MUL1F16_K6_RECONSTRUCT_F16_NK)?;
        let fn_fwht128_f32 = exl3_mod.function(GLM53_EXL3_K_FWHT128_F32)?;
        let fn_fwht128_add_f32 = exl3_mod.function(GLM53_EXL3_K_FWHT128_ADD_F32)?;
        let fn_fwht128_multi_suh_f32 = exl3_mod.function(GLM53_EXL3_K_FWHT128_MULTI_SUH_F32)?;
        let fn_fwht128_scatter_units_f32 =
            exl3_mod.function(GLM53_EXL3_K_FWHT128_SCATTER_UNITS_F32)?;
        let fn_fp8_b128_gemv = exl3_mod.function(GLM53_EXL3_K_FP8_E4M3_B128_GEMV)?;
        let fn_fp8_b128_gemv_batch = exl3_mod.function(K_FP8_E4M3_B128_GEMV_BATCH)?;
        let fn_int8_g64_gemv = exl3_mod.function(GLM53_EXL3_K_INT8_G64_GEMV)?;
        let fn_int8_g64_gemv_small_n = exl3_mod.function(GLM53_EXL3_K_INT8_G64_GEMV_SMALL_N)?;
        let fn_int8_g64_gemv_batch = exl3_mod.function(K_INT8_G64_GEMV_BATCH)?;
        let fn_mxfp8_g32_gemv = exl3_mod.function(GLM53_EXL3_K_MXFP8_G32_GEMV)?;
        let fn_mxfp8_g32_gemv_small_n = exl3_mod.function(GLM53_EXL3_K_MXFP8_G32_GEMV_SMALL_N)?;
        let fn_mxfp8_g32_gemv_batch = exl3_mod.function(K_MXFP8_G32_GEMV_BATCH)?;
        let fn_bf16_gemv_m1 = exl3_mod.function(GLM53_EXL3_K_BF16_GEMV_M1)?;
        let fn_bf16_gemv_m1_small_n = exl3_mod.function(GLM53_EXL3_K_BF16_GEMV_M1_SMALL_N)?;
        let fn_bf16_gemv_batch = exl3_mod.function(GLM53_EXL3_K_BF16_GEMV_BATCH)?;
        let fn_f32_gemv_m1 = exl3_mod.function(GLM53_EXL3_K_F32_GEMV_M1)?;
        let fn_f16_gemv_m1 = exl3_mod.function(GLM53_EXL3_K_F16_GEMV_M1)?;
        let fn_f16_gemv_batch = exl3_mod.function(K_F16_GEMV_BATCH)?;
        let fn_fp8_b128_reconstruct_f16 =
            exl3_mod.function(GLM53_EXL3_K_FP8_E4M3_B128_RECONSTRUCT_F16)?;
        let fn_int8_g64_reconstruct_f16 = exl3_mod.function(GLM53_EXL3_K_INT8_G64_RECONSTRUCT_F16)?;
        let fn_mxfp8_g32_reconstruct_f16 =
            exl3_mod.function(GLM53_EXL3_K_MXFP8_G32_RECONSTRUCT_F16)?;
        let fn_bf16_to_f16_reconstruct = exl3_mod.function(GLM53_EXL3_K_BF16_TO_F16_RECONSTRUCT)?;
        let fn_f32_to_f16_convert = exl3_mod.function(GLM53_EXL3_K_F32_TO_F16_CONVERT)?;

        let mut lut_f32_host = Vec::with_capacity(2304);
        lut_f32_host.extend_from_slice(&MUL1_E4M3_F32);
        lut_f32_host.extend_from_slice(&MUL1_F32);
        lut_f32_host.extend_from_slice(&E4M3_TO_F32);
        let d_lut_f32 = ctx.alloc_bytes(lut_f32_host.len() * 4)?;
        d_lut_f32.upload_async(&lut_f32_host, &compute_stream)?;

        let mut lut_u16_host = Vec::with_capacity(2048);
        lut_u16_host.extend_from_slice(&MUL1_E4M3_F16_BITS);
        lut_u16_host.extend_from_slice(&MUL1_F16_BITS);
        let d_lut_u16 = ctx.alloc_bytes(lut_u16_host.len() * 2)?;
        d_lut_u16.upload_async(&lut_u16_host, &compute_stream)?;
        compute_stream.synchronize()?;

        let layout = build_glm53_gpu_scratch_layout(cfg, max_batch, prefill_chunk)?;
        let scratch = CudaScratchArena::new(&ctx, layout)?;
        let mut vram_allocated_bytes = scratch
            .total_bytes()
            .saturating_add(d_lut_f32.bytes())
            .saturating_add(d_lut_u16.bytes());

        let cublaslt = match ctx.alloc_bytes(CUBLASLT_WORKSPACE_BYTES) {
            Ok(ws) => {
                vram_allocated_bytes = vram_allocated_bytes.saturating_add(ws.bytes());
                CublasLtHandle::with_config(CUBLASLT_CACHE_CAPACITY, Some(ws), true).ok()
            }
            Err(_) => None,
        };

        let stage_cap = h2d_stage_bytes.max(DEFAULT_H2D_STAGE_BYTES.min(64 * 1024));
        let slot0 = CopyEventSlot::new_pinned(&ctx, stage_cap)?;
        let slot1 = CopyEventSlot::new_pinned(&ctx, stage_cap)?;

        Ok(Self {
            ctx,
            compute_stream,
            h2d_stream,
            d2h_stream,
            ev_router_ready,
            ev_d2h_done,
            _base_mod: base_mod,
            _exl3_mod: exl3_mod,
            fn_rmsnorm_f32,
            fn_layernorm_f32,
            fn_swiglu_clamp_f32,
            fn_indexer_score_f32,
            fn_mla_rope_interleaved_f32,
            fn_mla_absorbed_decode_f32,
            fn_vec_add_f32,
            fn_vec_scale_add_f32,
            fn_vcache_swiglu_scatter,
            fn_router_sigmoid_bias_topk,
            fn_extract_q_pe_f32,
            fn_mla_kv_q8_store,
            fn_mla_kv_q8_dequant_batch,
            fn_mla_q8_attn_decode,
            fn_mla_expanded_attn_decode,
            fn_interleave_kv_split_f32,
            fn_mla_kv_q8_f16kpe_store,
            fn_idx_k_q8_store,
            fn_indexer_score_q8,
            fn_mla_q8_f16kpe_attn_decode,
            fn_mla_absorb_q_f16,
            fn_mla_project_v_f16,
            fn_rmsnorm_batch_f32,
            fn_layernorm_batch_f32,
            fn_router_sigmoid_bias_topk_batch,
            fn_indexer_score_q8_paged_batch,
            fn_indexer_score_f32_paged_batch,
            fn_gather_rows_f32,
            fn_scatter_weighted_add_f32,
            fn_mla_prep_kv_store_q8_batch,
            fn_mla_extract_rope_q_pe_batch,
            fn_idx_rope_store_q8_batch,
            fn_mla_absorb_q_f16_batch,
            fn_mla_prefill_batch_f32,
            fn_mla_project_v_f16_batch,
            fn_mla_absorb_q_int8_g64_batch,
            fn_mla_absorb_q_fp8_b128_batch,
            fn_mla_absorb_q_bf16_batch,
            fn_mla_project_v_int8_g64_batch,
            fn_mla_project_v_fp8_b128_batch,
            fn_mla_project_v_bf16_batch,
            fn_mla_q8_splitk_f32,
            fn_mla_q8_splitk_combine_f32,
            fn_vec_add2_f32,
            fn_idx_k_q8_paged_dequant_f16,
            fn_idx_relu_reduce_f32,
            fn_idx_topk_radix_i32,
            fn_mla_pack_q_f16,
            fn_mla_dequant_kv_pack_vt_f16,
            fn_mla_softmax_f32_to_f16,
            fn_exl3_gemv_m1,
            fn_exl3_gemv_batch,
            fn_exl3_mul1f16_k6_gemv_m1,
            fn_exl3_mul1f16_k6_gemv_m1_splitk,
            fn_exl3_mul1f16_k6_gemv_batch,
            fn_exl3_unit128_mixed_gemv_m1,
            fn_exl3_unit128_mixed_gemv_batch,
            fn_exl3_unit128_mixed_reconstruct_f16_nk_grouped,
            fn_exl3_reconstruct_f16,
            fn_exl3_reconstruct_f16_nk,
            fn_exl3_mul1f16_k6_reconstruct_f16_nk,
            fn_fwht128_f32,
            fn_fwht128_add_f32,
            fn_fwht128_multi_suh_f32,
            fn_fwht128_scatter_units_f32,
            fn_fp8_b128_gemv,
            fn_fp8_b128_gemv_batch,
            fn_int8_g64_gemv,
            fn_int8_g64_gemv_small_n,
            fn_int8_g64_gemv_batch,
            fn_mxfp8_g32_gemv,
            fn_mxfp8_g32_gemv_small_n,
            fn_mxfp8_g32_gemv_batch,
            fn_bf16_gemv_m1,
            fn_bf16_gemv_m1_small_n,
            fn_bf16_gemv_batch,
            fn_f32_gemv_m1,
            fn_f16_gemv_m1,
            fn_f16_gemv_batch,
            fn_fp8_b128_reconstruct_f16,
            fn_int8_g64_reconstruct_f16,
            fn_mxfp8_g32_reconstruct_f16,
            fn_bf16_to_f16_reconstruct,
            fn_f32_to_f16_convert,
            d_lut_f32,
            d_lut_u16,
            scratch,
            cublaslt,
            graph_cache: LruGraphCache::new(graph_cache_capacity),
            h2d_slots: [slot0, slot1],
            h2d_cursor: 0,
            device_name: info.name,
            cc_major: info.cc_major,
            cc_minor: info.cc_minor,
            vram_allocated_bytes,
        })
    }

    #[inline]
    pub fn context(&self) -> &CudaContext {
        &self.ctx
    }

    #[inline]
    pub fn compute_stream(&self) -> &CudaStream {
        &self.compute_stream
    }

    #[inline]
    pub fn h2d_stream(&self) -> &CudaStream {
        &self.h2d_stream
    }

    #[inline]
    pub fn d2h_stream(&self) -> &CudaStream {
        &self.d2h_stream
    }

    #[inline]
    pub fn ev_router_ready(&self) -> &CudaEvent {
        &self.ev_router_ready
    }

    #[inline]
    pub fn ev_d2h_done(&self) -> &CudaEvent {
        &self.ev_d2h_done
    }

    #[inline]
    pub fn scratch(&self) -> &CudaScratchArena {
        &self.scratch
    }

    #[inline]
    pub fn cublaslt(&self) -> Option<&CublasLtHandle> {
        self.cublaslt.as_ref()
    }

    #[inline]
    pub fn graph_cache(&self) -> &LruGraphCache<Glm53GraphKey> {
        &self.graph_cache
    }

    #[inline]
    pub fn graph_cache_mut(&mut self) -> &mut LruGraphCache<Glm53GraphKey> {
        &mut self.graph_cache
    }

    #[inline]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[inline]
    pub fn compute_cap(&self) -> (i32, i32) {
        (self.cc_major, self.cc_minor)
    }

    #[inline]
    pub fn vram_allocated_bytes(&self) -> usize {
        self.vram_allocated_bytes
    }

    pub fn stage_h2d_async(
        &mut self,
        src: &[u8],
        dst: &CudaBuffer,
        dst_byte_offset: usize,
    ) -> Result<usize, String> {
        let slot_idx = self.h2d_cursor & 1;
        self.h2d_cursor = self.h2d_cursor.wrapping_add(1);
        self.h2d_slots[slot_idx].stage_and_upload_async(
            src,
            dst,
            dst_byte_offset,
            &self.h2d_stream,
        )?;
        self.compute_stream
            .wait_event(self.h2d_slots[slot_idx].event())?;
        Ok(slot_idx)
    }

    pub fn sync_all(&mut self) -> Result<(), String> {
        self.h2d_slots[0].wait_copy_done()?;
        self.h2d_slots[1].wait_copy_done()?;
        self.h2d_stream.synchronize()?;
        self.d2h_stream.synchronize()?;
        self.compute_stream.synchronize()
    }

    pub fn launch_rmsnorm_f32(
        &self,
        x_dptr: CUdeviceptr,
        w_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        if n == 0 {
            return Err("launch_rmsnorm_f32 n must be > 0".to_string());
        }
        let grid = (1, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_x = x_dptr;
        let mut p_w = w_dptr;
        let mut p_o = out_dptr;
        let mut n_i = n as i32;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 5] = [
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_rmsnorm_f32 and grid/block/n are validated above.
        unsafe {
            self.fn_rmsnorm_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_layernorm_f32(
        &self,
        x_dptr: CUdeviceptr,
        w_dptr: CUdeviceptr,
        b_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        if n == 0 {
            return Err("launch_layernorm_f32 n must be > 0".to_string());
        }
        let grid = (1, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_x = x_dptr;
        let mut p_w = w_dptr;
        let mut p_b = b_dptr;
        let mut p_o = out_dptr;
        let mut n_i = n as i32;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 6] = [
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_b as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_layernorm_f32 and grid/block/n are validated above.
        unsafe {
            self.fn_layernorm_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_swiglu_clamp_f32(
        &self,
        gate_dptr: CUdeviceptr,
        up_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        n: usize,
        limit: f32,
    ) -> Result<(), String> {
        if n == 0 {
            return Err("launch_swiglu_clamp_f32 n must be > 0".to_string());
        }
        let grid = (n.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_g = gate_dptr;
        let mut p_u = up_dptr;
        let mut p_o = out_dptr;
        let mut n_i = n as i32;
        let mut lim_f = limit;
        let mut params: [*mut c_void; 5] = [
            &mut p_g as *mut CUdeviceptr as *mut c_void,
            &mut p_u as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut lim_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_swiglu_clamp_f32 and grid/block/n are validated above.
        unsafe {
            self.fn_swiglu_clamp_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_indexer_score_f32(
        &self,
        q_idx_dptr: CUdeviceptr,
        k_items_dptr: CUdeviceptr,
        weights_proj_dptr: CUdeviceptr,
        scores_dptr: CUdeviceptr,
        n_items: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        if n_items == 0 || n_heads == 0 || head_dim == 0 {
            return Err("launch_indexer_score_f32 requires non-zero dims".to_string());
        }
        let grid = (n_items as u32, 1, 1);
        let block = (64, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_q = q_idx_dptr;
        let mut p_k = k_items_dptr;
        let mut p_w = weights_proj_dptr;
        let mut p_s = scores_dptr;
        let mut ni = n_items as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut params: [*mut c_void; 7] = [
            &mut p_q as *mut CUdeviceptr as *mut c_void,
            &mut p_k as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_indexer_score_f32 and dims are validated above.
        unsafe {
            self.fn_indexer_score_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_mla_rope_interleaved_f32(
        &self,
        x_dptr: CUdeviceptr,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        rope_theta: f32,
    ) -> Result<(), String> {
        if n_heads == 0 || rope_dim < 2 || rope_dim % 2 != 0 || rope_dim > head_dim {
            return Err(format!(
                "launch_mla_rope_interleaved_f32 invalid dims heads={n_heads} head_dim={head_dim} rope_dim={rope_dim}"
            ));
        }
        let grid = (n_heads as u32, 1, 1);
        let block = ((rope_dim / 2) as u32, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_x = x_dptr;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut rd = rope_dim as i32;
        let mut p_i = pos as i32;
        let mut th = rope_theta;
        let mut params: [*mut c_void; 6] = [
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut p_i as *mut i32 as *mut c_void,
            &mut th as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_rope_interleaved_f32 and dims are validated above.
        unsafe {
            self.fn_mla_rope_interleaved_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_absorbed_decode_f32(
        &self,
        q_abs_dptr: CUdeviceptr,
        q_pe_dptr: CUdeviceptr,
        kv_cache_dptr: CUdeviceptr,
        selected_pos_dptr: CUdeviceptr,
        n_selected: usize,
        out_latent_dptr: CUdeviceptr,
        n_head: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        if n_head == 0 || n_selected == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_absorbed_decode_f32 requires non-zero dims".to_string());
        }
        let grid = (n_head as u32, 1, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_abs_dptr;
        let mut p_qp = q_pe_dptr;
        let mut p_kv = kv_cache_dptr;
        let mut p_sp = selected_pos_dptr;
        let mut ns = n_selected as i32;
        let mut p_ol = out_latent_dptr;
        let mut nh = n_head as i32;
        let mut kr = kv_lora_rank as i32;
        let mut rd = rope_dim as i32;
        let mut sc = kq_scale;
        let mut params: [*mut c_void; 10] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_qp as *mut CUdeviceptr as *mut c_void,
            &mut p_kv as *mut CUdeviceptr as *mut c_void,
            &mut p_sp as *mut CUdeviceptr as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
            &mut p_ol as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut kr as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_absorbed_decode_f32 and dims are validated above.
        unsafe {
            self.fn_mla_absorbed_decode_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_vec_add_f32(
        &self,
        dst_dptr: CUdeviceptr,
        src_dptr: CUdeviceptr,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid = (n.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_d = dst_dptr;
        let mut p_s = src_dptr;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_vec_add_f32 and grid/block/n are validated above.
        unsafe {
            self.fn_vec_add_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_vec_add2_f32(
        &self,
        dst_dptr: CUdeviceptr,
        src_a_dptr: CUdeviceptr,
        src_b_dptr: CUdeviceptr,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid = (n.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_d = dst_dptr;
        let mut p_a = src_a_dptr;
        let mut p_b = src_b_dptr;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 4] = [
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut p_a as *mut CUdeviceptr as *mut c_void,
            &mut p_b as *mut CUdeviceptr as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_vec_add2_f32 and grid/block/n are validated above.
        unsafe {
            self.fn_vec_add2_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_vec_scale_add_f32(
        &self,
        dst_dptr: CUdeviceptr,
        src_dptr: CUdeviceptr,
        scale: f32,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid = (n.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_d = dst_dptr;
        let mut p_s = src_dptr;
        let mut sc = scale;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 4] = [
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_vec_scale_add_f32 and dims are validated above.
        unsafe {
            self.fn_vec_scale_add_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_vcache_swiglu_scatter(
        &self,
        expert_outs_dptr: CUdeviceptr,
        weights_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        k_hits: usize,
        n: usize,
    ) -> Result<(), String> {
        if k_hits == 0 || n == 0 {
            return Ok(());
        }
        let grid = (n.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_e = expert_outs_dptr;
        let mut p_w = weights_dptr;
        let mut p_o = out_dptr;
        let mut kh = k_hits as i32;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_e as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut kh as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_vcache_swiglu_scatter and dims are validated above.
        unsafe {
            self.fn_vcache_swiglu_scatter
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_router_sigmoid_bias_topk(
        &self,
        logits_dptr: CUdeviceptr,
        bias_dptr: CUdeviceptr,
        n_expert: usize,
        top_k: usize,
        norm_topk_prob: bool,
        routed_scale: f32,
        out_ids_dptr: CUdeviceptr,
        out_weights_dptr: CUdeviceptr,
    ) -> Result<(), String> {
        if n_expert == 0 || n_expert > 256 || top_k == 0 || top_k > 16 || top_k > n_expert {
            return Err(format!(
                "launch_router_sigmoid_bias_topk invalid n_expert={n_expert} top_k={top_k}"
            ));
        }
        let grid = (1, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_l = logits_dptr;
        let mut p_b = bias_dptr;
        let mut ne = n_expert as i32;
        let mut tk = top_k as i32;
        let mut norm = if norm_topk_prob { 1i32 } else { 0i32 };
        let mut rs = routed_scale;
        let mut p_ids = out_ids_dptr;
        let mut p_wt = out_weights_dptr;
        let mut params: [*mut c_void; 8] = [
            &mut p_l as *mut CUdeviceptr as *mut c_void,
            &mut p_b as *mut CUdeviceptr as *mut c_void,
            &mut ne as *mut i32 as *mut c_void,
            &mut tk as *mut i32 as *mut c_void,
            &mut norm as *mut i32 as *mut c_void,
            &mut rs as *mut f32 as *mut c_void,
            &mut p_ids as *mut CUdeviceptr as *mut c_void,
            &mut p_wt as *mut CUdeviceptr as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_router_sigmoid_bias_topk and args are validated above.
        unsafe {
            self.fn_router_sigmoid_bias_topk
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_extract_q_pe_f32(
        &self,
        q_all_dptr: CUdeviceptr,
        q_pe_dptr: CUdeviceptr,
        n_head: usize,
        qk_nope_dim: usize,
        rope_dim: usize,
    ) -> Result<(), String> {
        let total = n_head.saturating_mul(rope_dim);
        if total == 0 {
            return Ok(());
        }
        let grid = (total.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_all_dptr;
        let mut p_qp = q_pe_dptr;
        let mut nh = n_head as i32;
        let mut qnd = qk_nope_dim as i32;
        let mut rd = rope_dim as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_qp as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut qnd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_extract_q_pe_f32 and dims are validated above.
        unsafe {
            self.fn_extract_q_pe_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_kv_q8_store(
        &self,
        kv_cmpr_dptr: CUdeviceptr,
        k_pe_dptr: CUdeviceptr,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_dptr: CUdeviceptr,
        k_pe_cache_dptr: CUdeviceptr,
        pos: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
    ) -> Result<(), String> {
        if kv_lora_rank == 0 || kv_lora_rank % 32 != 0 {
            return Err(format!(
                "launch_mla_kv_q8_store kv_lora_rank {kv_lora_rank} must be positive multiple of 32"
            ));
        }
        let grid = ((kv_lora_rank / 32) as u32, 1, 1);
        let block = (32, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_kc = kv_cmpr_dptr;
        let mut p_kp = k_pe_dptr;
        let mut p_q8 = kv_q8_cache_dptr;
        let mut p_sc = kv_scales_dptr;
        let mut p_pc = k_pe_cache_dptr;
        let mut p_i = pos as i32;
        let mut kr = kv_lora_rank as i32;
        let mut rd = rope_dim as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_kc as *mut CUdeviceptr as *mut c_void,
            &mut p_kp as *mut CUdeviceptr as *mut c_void,
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_pc as *mut CUdeviceptr as *mut c_void,
            &mut p_i as *mut i32 as *mut c_void,
            &mut kr as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_kv_q8_store and dims are validated above.
        unsafe {
            self.fn_mla_kv_q8_store
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_mla_kv_q8_dequant_batch(
        &self,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_dptr: CUdeviceptr,
        selected_pos_dptr: CUdeviceptr,
        n_selected: usize,
        out_f32_dptr: CUdeviceptr,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if n_selected == 0 || kv_lora_rank == 0 || kv_lora_rank % 32 != 0 {
            return Err("launch_mla_kv_q8_dequant_batch invalid dims".to_string());
        }
        let grid = (n_selected as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_q8 = kv_q8_cache_dptr;
        let mut p_sc = kv_scales_dptr;
        let mut p_sp = selected_pos_dptr;
        let mut ns = n_selected as i32;
        let mut p_o = out_f32_dptr;
        let mut kr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_sp as *mut CUdeviceptr as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut kr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_kv_q8_dequant_batch and dims are validated above.
        unsafe {
            self.fn_mla_kv_q8_dequant_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_q8_attn_decode(
        &self,
        q_abs_dptr: CUdeviceptr,
        q_pe_dptr: CUdeviceptr,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_dptr: CUdeviceptr,
        k_pe_cache_dptr: CUdeviceptr,
        selected_pos_dptr: CUdeviceptr,
        n_selected: usize,
        out_latent_dptr: CUdeviceptr,
        n_head: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        if n_head == 0 || n_selected == 0 || kv_lora_rank == 0 || kv_lora_rank % 32 != 0 {
            return Err("launch_mla_q8_attn_decode invalid dims".to_string());
        }
        let grid = (n_head as u32, 1, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_abs_dptr;
        let mut p_qp = q_pe_dptr;
        let mut p_q8 = kv_q8_cache_dptr;
        let mut p_sc = kv_scales_dptr;
        let mut p_kp = k_pe_cache_dptr;
        let mut p_sp = selected_pos_dptr;
        let mut ns = n_selected as i32;
        let mut p_ol = out_latent_dptr;
        let mut nh = n_head as i32;
        let mut kr = kv_lora_rank as i32;
        let mut rd = rope_dim as i32;
        let mut kqs = kq_scale;
        let mut params: [*mut c_void; 12] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_qp as *mut CUdeviceptr as *mut c_void,
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_kp as *mut CUdeviceptr as *mut c_void,
            &mut p_sp as *mut CUdeviceptr as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
            &mut p_ol as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut kr as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut kqs as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_q8_attn_decode and dims are validated above.
        unsafe {
            self.fn_mla_q8_attn_decode
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_expanded_attn_decode(
        &self,
        q_all_dptr: CUdeviceptr,
        q_pe_dptr: CUdeviceptr,
        sel_kv_expanded_dptr: CUdeviceptr,
        k_pe_cache_dptr: CUdeviceptr,
        selected_pos_dptr: CUdeviceptr,
        n_selected: usize,
        out_concat_dptr: CUdeviceptr,
        n_head: usize,
        qk_nope_dim: usize,
        rope_dim: usize,
        v_head_dim: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        if n_head == 0 || n_selected == 0 || qk_nope_dim == 0 || v_head_dim == 0 {
            return Err("launch_mla_expanded_attn_decode invalid dims".to_string());
        }
        let grid = (n_head as u32, 1, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_all_dptr;
        let mut p_qp = q_pe_dptr;
        let mut p_skv = sel_kv_expanded_dptr;
        let mut p_kp = k_pe_cache_dptr;
        let mut p_sp = selected_pos_dptr;
        let mut ns = n_selected as i32;
        let mut p_oc = out_concat_dptr;
        let mut nh = n_head as i32;
        let mut qnd = qk_nope_dim as i32;
        let mut rd = rope_dim as i32;
        let mut vhd = v_head_dim as i32;
        let mut kqs = kq_scale;
        let mut params: [*mut c_void; 12] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_qp as *mut CUdeviceptr as *mut c_void,
            &mut p_skv as *mut CUdeviceptr as *mut c_void,
            &mut p_kp as *mut CUdeviceptr as *mut c_void,
            &mut p_sp as *mut CUdeviceptr as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
            &mut p_oc as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut qnd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut vhd as *mut i32 as *mut c_void,
            &mut kqs as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_expanded_attn_decode and dims are validated above.
        unsafe {
            self.fn_mla_expanded_attn_decode
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_interleave_kv_split_f32(
        &self,
        k_nope_dptr: CUdeviceptr,
        v_val_dptr: CUdeviceptr,
        dst_expanded_dptr: CUdeviceptr,
        n_head: usize,
        qk_nope_dim: usize,
        v_head_dim: usize,
    ) -> Result<(), String> {
        let total = n_head.saturating_mul(qk_nope_dim.saturating_add(v_head_dim));
        if total == 0 {
            return Ok(());
        }
        let grid = (total.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_k = k_nope_dptr;
        let mut p_v = v_val_dptr;
        let mut p_d = dst_expanded_dptr;
        let mut nh = n_head as i32;
        let mut qnd = qk_nope_dim as i32;
        let mut vhd = v_head_dim as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_k as *mut CUdeviceptr as *mut c_void,
            &mut p_v as *mut CUdeviceptr as *mut c_void,
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut qnd as *mut i32 as *mut c_void,
            &mut vhd as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_interleave_kv_split_f32 and dims are validated above.
        unsafe {
            self.fn_interleave_kv_split_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_kv_q8_f16kpe_store(
        &self,
        kv_cmpr_dptr: CUdeviceptr,
        k_pe_dptr: CUdeviceptr,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_f16_dptr: CUdeviceptr,
        k_pe_f16_cache_dptr: CUdeviceptr,
        pos: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
    ) -> Result<(), String> {
        if kv_lora_rank == 0 || kv_lora_rank % 32 != 0 {
            return Err(format!(
                "launch_mla_kv_q8_f16kpe_store kv_lora_rank {kv_lora_rank} must be positive multiple of 32"
            ));
        }
        let grid = ((kv_lora_rank / 32) as u32, 1, 1);
        let block = (32, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_kv = kv_cmpr_dptr;
        let mut p_kp = k_pe_dptr;
        let mut p_q8 = kv_q8_cache_dptr;
        let mut p_sc = kv_scales_f16_dptr;
        let mut p_kpc = k_pe_f16_cache_dptr;
        let mut pos_i = pos as i32;
        let mut kv_i = kv_lora_rank as i32;
        let mut rd_i = rope_dim as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_kv as *mut CUdeviceptr as *mut c_void,
            &mut p_kp as *mut CUdeviceptr as *mut c_void,
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_kpc as *mut CUdeviceptr as *mut c_void,
            &mut pos_i as *mut i32 as *mut c_void,
            &mut kv_i as *mut i32 as *mut c_void,
            &mut rd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_kv_q8_f16kpe_store and dims are validated above.
        unsafe {
            self.fn_mla_kv_q8_f16kpe_store
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_idx_k_q8_store(
        &self,
        idx_k_in_dptr: CUdeviceptr,
        idx_k_q8_cache_dptr: CUdeviceptr,
        idx_k_scales_f16_dptr: CUdeviceptr,
        pos: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        if head_dim == 0 || head_dim % 32 != 0 {
            return Err(format!(
                "launch_idx_k_q8_store head_dim {head_dim} must be positive multiple of 32"
            ));
        }
        let grid = ((head_dim / 32) as u32, 1, 1);
        let block = (32, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_in = idx_k_in_dptr;
        let mut p_q8 = idx_k_q8_cache_dptr;
        let mut p_sc = idx_k_scales_f16_dptr;
        let mut pos_i = pos as i32;
        let mut hd_i = head_dim as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_in as *mut CUdeviceptr as *mut c_void,
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut pos_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_idx_k_q8_store and dims are validated above.
        unsafe {
            self.fn_idx_k_q8_store
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_indexer_score_q8(
        &self,
        q_idx_dptr: CUdeviceptr,
        k_q8_items_dptr: CUdeviceptr,
        k_scales_f16_dptr: CUdeviceptr,
        weights_proj_dptr: CUdeviceptr,
        scores_dptr: CUdeviceptr,
        n_items: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        if n_items == 0 || n_heads == 0 || head_dim == 0 || head_dim % 32 != 0 {
            return Err("launch_indexer_score_q8 invalid dims".to_string());
        }
        let threads = n_heads.clamp(32, 256).div_ceil(32) * 32;
        let grid = (n_items as u32, 1, 1);
        let block = (threads as u32, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_q = q_idx_dptr;
        let mut p_kq = k_q8_items_dptr;
        let mut p_ks = k_scales_f16_dptr;
        let mut p_w = weights_proj_dptr;
        let mut p_s = scores_dptr;
        let mut ni = n_items as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_q as *mut CUdeviceptr as *mut c_void,
            &mut p_kq as *mut CUdeviceptr as *mut c_void,
            &mut p_ks as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_indexer_score_q8 and dims are validated above.
        unsafe {
            self.fn_indexer_score_q8
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_q8_f16kpe_attn_decode(
        &self,
        q_abs_dptr: CUdeviceptr,
        q_pe_dptr: CUdeviceptr,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_f16_dptr: CUdeviceptr,
        k_pe_f16_cache_dptr: CUdeviceptr,
        selected_pos_dptr: CUdeviceptr,
        n_selected: usize,
        out_latent_dptr: CUdeviceptr,
        n_head: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        if n_head == 0 || kv_lora_rank == 0 || kv_lora_rank % 32 != 0 {
            return Err("launch_mla_q8_f16kpe_attn_decode invalid dims".to_string());
        }
        let grid = (n_head as u32, 1, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_abs_dptr;
        let mut p_qp = q_pe_dptr;
        let mut p_kv = kv_q8_cache_dptr;
        let mut p_sc = kv_scales_f16_dptr;
        let mut p_kp = k_pe_f16_cache_dptr;
        let mut p_sp = selected_pos_dptr;
        let mut ns = n_selected as i32;
        let mut p_ol = out_latent_dptr;
        let mut nh = n_head as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut rd = rope_dim as i32;
        let mut kqs = kq_scale;
        let mut params: [*mut c_void; 12] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_qp as *mut CUdeviceptr as *mut c_void,
            &mut p_kv as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_kp as *mut CUdeviceptr as *mut c_void,
            &mut p_sp as *mut CUdeviceptr as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
            &mut p_ol as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut kqs as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_q8_f16kpe_attn_decode and dims are validated above.
        unsafe {
            self.fn_mla_q8_f16kpe_attn_decode
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_absorb_q_f16(
        &self,
        q_all_dptr: CUdeviceptr,
        w_f16_nk_dptr: CUdeviceptr,
        q_abs_out_dptr: CUdeviceptr,
        n_head: usize,
        qk_nope_dim: usize,
        rope_dim: usize,
        w_head_stride: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if n_head == 0 || qk_nope_dim == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_absorb_q_f16 invalid dims".to_string());
        }
        let grid = (n_head as u32, kv_lora_rank.div_ceil(128) as u32, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_all_dptr;
        let mut p_w = w_f16_nk_dptr;
        let mut p_o = q_abs_out_dptr;
        let mut nh = n_head as i32;
        let mut qnd = qk_nope_dim as i32;
        let mut rd = rope_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut qnd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_absorb_q_f16 and dims are validated above.
        unsafe {
            self.fn_mla_absorb_q_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_project_v_f16(
        &self,
        w_f16_nk_dptr: CUdeviceptr,
        out_latent_dptr: CUdeviceptr,
        out_concat_dptr: CUdeviceptr,
        n_head: usize,
        v_head_dim: usize,
        w_head_stride: usize,
        v_row_offset: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if n_head == 0 || v_head_dim == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_project_v_f16 invalid dims".to_string());
        }
        let grid = (n_head as u32, v_head_dim.div_ceil(4) as u32, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = w_f16_nk_dptr;
        let mut p_l = out_latent_dptr;
        let mut p_o = out_concat_dptr;
        let mut nh = n_head as i32;
        let mut vhd = v_head_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut vro = v_row_offset as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_l as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut vhd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut vro as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_project_v_f16 and dims are validated above.
        unsafe {
            self.fn_mla_project_v_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_prep_kv_store_q8_batch(
        &self,
        kv_raw_batch_dptr: CUdeviceptr,
        kv_norm_w_dptr: CUdeviceptr,
        batch_pos_dptr: CUdeviceptr,
        batch_phys_dptr: CUdeviceptr,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_f16_dptr: CUdeviceptr,
        k_pe_f16_cache_dptr: CUdeviceptr,
        m_batch: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<(), String> {
        if m_batch == 0 || kv_lora_rank == 0 || kv_lora_rank % 32 != 0 {
            return Err(format!(
                "launch_mla_prep_kv_store_q8_batch invalid dims m={m_batch} kv_lora={kv_lora_rank}"
            ));
        }
        let grid = (m_batch as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_kvr = kv_raw_batch_dptr;
        let mut p_nw = kv_norm_w_dptr;
        let mut p_pos = batch_pos_dptr;
        let mut p_phys = batch_phys_dptr;
        let mut p_q8 = kv_q8_cache_dptr;
        let mut p_sc = kv_scales_f16_dptr;
        let mut p_kpe = k_pe_f16_cache_dptr;
        let mut mb = m_batch as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut rd = rope_dim as i32;
        let mut eps = rms_eps;
        let mut theta = rope_theta;
        let mut params: [*mut c_void; 12] = [
            &mut p_kvr as *mut CUdeviceptr as *mut c_void,
            &mut p_nw as *mut CUdeviceptr as *mut c_void,
            &mut p_pos as *mut CUdeviceptr as *mut c_void,
            &mut p_phys as *mut CUdeviceptr as *mut c_void,
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_kpe as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_prep_kv_store_q8_batch and dims are validated above.
        unsafe {
            self.fn_mla_prep_kv_store_q8_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_extract_rope_q_pe_batch(
        &self,
        q_all_batch_dptr: CUdeviceptr,
        batch_pos_dptr: CUdeviceptr,
        q_pe_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        qk_nope_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
    ) -> Result<(), String> {
        if m_batch == 0 || n_head == 0 || rope_dim == 0 || rope_dim % 2 != 0 {
            return Err(format!(
                "launch_mla_extract_rope_q_pe_batch invalid dims m={m_batch} nh={n_head} rope={rope_dim}"
            ));
        }
        let grid = (m_batch as u32, 1, 1);
        let block = (256u32, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_all_batch_dptr;
        let mut p_pos = batch_pos_dptr;
        let mut p_qp = q_pe_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut qnd = qk_nope_dim as i32;
        let mut rd = rope_dim as i32;
        let mut theta = rope_theta;
        let mut params: [*mut c_void; 8] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_pos as *mut CUdeviceptr as *mut c_void,
            &mut p_qp as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut qnd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_extract_rope_q_pe_batch and dims are validated above.
        unsafe {
            self.fn_mla_extract_rope_q_pe_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_idx_rope_store_q8_batch(
        &self,
        iq_batch_dptr: CUdeviceptr,
        ik_batch_dptr: CUdeviceptr,
        batch_pos_dptr: CUdeviceptr,
        batch_phys_dptr: CUdeviceptr,
        idx_k_q8_dptr: CUdeviceptr,
        idx_k_scales_f16_dptr: CUdeviceptr,
        m_batch: usize,
        idx_n_head: usize,
        idx_head_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
    ) -> Result<(), String> {
        if m_batch == 0 || idx_n_head == 0 || idx_head_dim == 0 || idx_head_dim % 32 != 0 {
            return Err(format!(
                "launch_idx_rope_store_q8_batch invalid dims m={m_batch} nh={idx_n_head} hd={idx_head_dim}"
            ));
        }
        let grid = (m_batch as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_iq = iq_batch_dptr;
        let mut p_ik = ik_batch_dptr;
        let mut p_pos = batch_pos_dptr;
        let mut p_phys = batch_phys_dptr;
        let mut p_q8 = idx_k_q8_dptr;
        let mut p_sc = idx_k_scales_f16_dptr;
        let mut mb = m_batch as i32;
        let mut inh = idx_n_head as i32;
        let mut ihd = idx_head_dim as i32;
        let mut rd = rope_dim as i32;
        let mut theta = rope_theta;
        let mut params: [*mut c_void; 11] = [
            &mut p_iq as *mut CUdeviceptr as *mut c_void,
            &mut p_ik as *mut CUdeviceptr as *mut c_void,
            &mut p_pos as *mut CUdeviceptr as *mut c_void,
            &mut p_phys as *mut CUdeviceptr as *mut c_void,
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut inh as *mut i32 as *mut c_void,
            &mut ihd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_idx_rope_store_q8_batch and dims are validated above.
        unsafe {
            self.fn_idx_rope_store_q8_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_absorb_q_f16_batch(
        &self,
        q_all_batch_dptr: CUdeviceptr,
        w_f16_nk_dptr: CUdeviceptr,
        q_abs_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        qk_nope_dim: usize,
        rope_dim: usize,
        w_head_stride: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || n_head == 0 || qk_nope_dim == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_absorb_q_f16_batch invalid dims".to_string());
        }
        let grid = (
            n_head as u32,
            kv_lora_rank.div_ceil(128) as u32,
            m_batch.div_ceil(16) as u32,
        );
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_all_batch_dptr;
        let mut p_w = w_f16_nk_dptr;
        let mut p_o = q_abs_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut qnd = qk_nope_dim as i32;
        let mut rd = rope_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 9] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut qnd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_absorb_q_f16_batch and dims are validated above.
        unsafe {
            self.fn_mla_absorb_q_f16_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_prefill_batch_f32(
        &self,
        q_abs_batch_dptr: CUdeviceptr,
        q_pe_batch_dptr: CUdeviceptr,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_f16_dptr: CUdeviceptr,
        k_pe_f16_cache_dptr: CUdeviceptr,
        block_table_dptr: CUdeviceptr,
        batch_pos_dptr: CUdeviceptr,
        batch_sel_pos_dptr: CUdeviceptr,
        batch_sel_len_dptr: CUdeviceptr,
        sel_stride: usize,
        out_latent_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        if m_batch == 0 || n_head == 0 || kv_lora_rank == 0 || kv_lora_rank % 32 != 0 {
            return Err("launch_mla_prefill_batch_f32 invalid dims".to_string());
        }
        let grid = (n_head as u32, m_batch.div_ceil(4) as u32, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_abs_batch_dptr;
        let mut p_qp = q_pe_batch_dptr;
        let mut p_q8 = kv_q8_cache_dptr;
        let mut p_sc = kv_scales_f16_dptr;
        let mut p_kpe = k_pe_f16_cache_dptr;
        let mut p_bt = block_table_dptr;
        let mut p_pos = batch_pos_dptr;
        let mut p_sp = batch_sel_pos_dptr;
        let mut p_sl = batch_sel_len_dptr;
        let mut ss = sel_stride as i32;
        let mut p_o = out_latent_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut rd = rope_dim as i32;
        let mut kqs = kq_scale;
        let mut params: [*mut c_void; 16] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_qp as *mut CUdeviceptr as *mut c_void,
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_kpe as *mut CUdeviceptr as *mut c_void,
            &mut p_bt as *mut CUdeviceptr as *mut c_void,
            &mut p_pos as *mut CUdeviceptr as *mut c_void,
            &mut p_sp as *mut CUdeviceptr as *mut c_void,
            &mut p_sl as *mut CUdeviceptr as *mut c_void,
            &mut ss as *mut i32 as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut kqs as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_prefill_batch_f32 and dims are validated above.
        unsafe {
            self.fn_mla_prefill_batch_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_project_v_f16_batch(
        &self,
        w_f16_nk_dptr: CUdeviceptr,
        out_latent_batch_dptr: CUdeviceptr,
        out_concat_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        v_head_dim: usize,
        w_head_stride: usize,
        v_row_offset: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || n_head == 0 || v_head_dim == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_project_v_f16_batch invalid dims".to_string());
        }
        let grid = (
            n_head as u32,
            v_head_dim.div_ceil(8) as u32,
            m_batch.div_ceil(16) as u32,
        );
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = w_f16_nk_dptr;
        let mut p_l = out_latent_batch_dptr;
        let mut p_o = out_concat_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut vhd = v_head_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut vro = v_row_offset as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 9] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_l as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut vhd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut vro as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_project_v_f16_batch and dims are validated above.
        unsafe {
            self.fn_mla_project_v_f16_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_absorb_q_int8_g64_batch(
        &self,
        q_all_batch_dptr: CUdeviceptr,
        qweight_dptr: CUdeviceptr,
        scales_f16_dptr: CUdeviceptr,
        q_abs_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        qk_nope_dim: usize,
        rope_dim: usize,
        w_head_stride: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if m_batch == 0
            || n_head == 0
            || qk_nope_dim == 0
            || kv_lora_rank == 0
            || kv_lora_rank % 64 != 0
        {
            return Err("launch_mla_absorb_q_int8_g64_batch invalid dims".to_string());
        }
        let grid = (
            n_head as u32,
            kv_lora_rank.div_ceil(128) as u32,
            m_batch.div_ceil(16) as u32,
        );
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_all_batch_dptr;
        let mut p_w = qweight_dptr;
        let mut p_s = scales_f16_dptr;
        let mut p_o = q_abs_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut qnd = qk_nope_dim as i32;
        let mut rd = rope_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 10] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut qnd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_absorb_q_int8_g64_batch and dims are validated above.
        unsafe {
            self.fn_mla_absorb_q_int8_g64_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_absorb_q_fp8_b128_batch(
        &self,
        q_all_batch_dptr: CUdeviceptr,
        qweight_dptr: CUdeviceptr,
        scale_inv_dptr: CUdeviceptr,
        q_abs_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        qk_nope_dim: usize,
        rope_dim: usize,
        w_head_stride: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || n_head == 0 || qk_nope_dim == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_absorb_q_fp8_b128_batch invalid dims".to_string());
        }
        let grid = (
            n_head as u32,
            kv_lora_rank.div_ceil(128) as u32,
            m_batch.div_ceil(16) as u32,
        );
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_all_batch_dptr;
        let mut p_w = qweight_dptr;
        let mut p_s = scale_inv_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut p_o = q_abs_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut qnd = qk_nope_dim as i32;
        let mut rd = rope_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 11] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut qnd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_absorb_q_fp8_b128_batch and dims are validated above.
        unsafe {
            self.fn_mla_absorb_q_fp8_b128_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_absorb_q_bf16_batch(
        &self,
        q_all_batch_dptr: CUdeviceptr,
        w_bf16_dptr: CUdeviceptr,
        q_abs_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        qk_nope_dim: usize,
        rope_dim: usize,
        w_head_stride: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || n_head == 0 || qk_nope_dim == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_absorb_q_bf16_batch invalid dims".to_string());
        }
        let grid = (
            n_head as u32,
            kv_lora_rank.div_ceil(128) as u32,
            m_batch.div_ceil(16) as u32,
        );
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_all_batch_dptr;
        let mut p_w = w_bf16_dptr;
        let mut p_o = q_abs_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut qnd = qk_nope_dim as i32;
        let mut rd = rope_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 9] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut qnd as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_absorb_q_bf16_batch and dims are validated above.
        unsafe {
            self.fn_mla_absorb_q_bf16_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_project_v_int8_g64_batch(
        &self,
        qweight_dptr: CUdeviceptr,
        scales_f16_dptr: CUdeviceptr,
        out_latent_batch_dptr: CUdeviceptr,
        out_concat_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        v_head_dim: usize,
        w_head_stride: usize,
        v_row_offset: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if m_batch == 0
            || n_head == 0
            || v_head_dim == 0
            || kv_lora_rank == 0
            || kv_lora_rank % 64 != 0
        {
            return Err("launch_mla_project_v_int8_g64_batch invalid dims".to_string());
        }
        let grid = (
            n_head as u32,
            v_head_dim.div_ceil(8) as u32,
            m_batch.div_ceil(16) as u32,
        );
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scales_f16_dptr;
        let mut p_l = out_latent_batch_dptr;
        let mut p_o = out_concat_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut vhd = v_head_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut vro = v_row_offset as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 10] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_l as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut vhd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut vro as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_project_v_int8_g64_batch and dims are validated above.
        unsafe {
            self.fn_mla_project_v_int8_g64_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_project_v_fp8_b128_batch(
        &self,
        qweight_dptr: CUdeviceptr,
        scale_inv_dptr: CUdeviceptr,
        out_latent_batch_dptr: CUdeviceptr,
        out_concat_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        v_head_dim: usize,
        w_head_stride: usize,
        v_row_offset: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || n_head == 0 || v_head_dim == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_project_v_fp8_b128_batch invalid dims".to_string());
        }
        let grid = (
            n_head as u32,
            v_head_dim.div_ceil(8) as u32,
            m_batch.div_ceil(16) as u32,
        );
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scale_inv_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut p_l = out_latent_batch_dptr;
        let mut p_o = out_concat_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut vhd = v_head_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut vro = v_row_offset as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 11] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut p_l as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut vhd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut vro as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_project_v_fp8_b128_batch and dims are validated above.
        unsafe {
            self.fn_mla_project_v_fp8_b128_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_project_v_bf16_batch(
        &self,
        w_bf16_dptr: CUdeviceptr,
        out_latent_batch_dptr: CUdeviceptr,
        out_concat_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        v_head_dim: usize,
        w_head_stride: usize,
        v_row_offset: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || n_head == 0 || v_head_dim == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_project_v_bf16_batch invalid dims".to_string());
        }
        let grid = (
            n_head as u32,
            v_head_dim.div_ceil(8) as u32,
            m_batch.div_ceil(16) as u32,
        );
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = w_bf16_dptr;
        let mut p_l = out_latent_batch_dptr;
        let mut p_o = out_concat_batch_dptr;
        let mut mb = m_batch as i32;
        let mut nh = n_head as i32;
        let mut vhd = v_head_dim as i32;
        let mut whs = w_head_stride as i32;
        let mut vro = v_row_offset as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 9] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_l as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut vhd as *mut i32 as *mut c_void,
            &mut whs as *mut i32 as *mut c_void,
            &mut vro as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_project_v_bf16_batch and dims are validated above.
        unsafe {
            self.fn_mla_project_v_bf16_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_q8_splitk_f32(
        &self,
        q_abs_dptr: CUdeviceptr,
        q_pe_dptr: CUdeviceptr,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_f16_dptr: CUdeviceptr,
        k_pe_f16_cache_dptr: CUdeviceptr,
        block_table_dptr: CUdeviceptr,
        d_pos_dptr: CUdeviceptr,
        sel_pos_dptr: CUdeviceptr,
        d_sel_len_dptr: CUdeviceptr,
        partial_out_dptr: CUdeviceptr,
        partial_lse_dptr: CUdeviceptr,
        out_latent_dptr: CUdeviceptr,
        n_head: usize,
        n_splits: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        if n_head == 0
            || n_splits == 0
            || n_splits > 16
            || kv_lora_rank == 0
            || kv_lora_rank % 32 != 0
        {
            return Err(format!(
                "launch_mla_q8_splitk_f32 invalid dims n_head={n_head} n_splits={n_splits} kv_lora={kv_lora_rank}"
            ));
        }
        let grid = (n_head as u32, n_splits.div_ceil(4) as u32, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_abs_dptr;
        let mut p_qp = q_pe_dptr;
        let mut p_q8 = kv_q8_cache_dptr;
        let mut p_sc = kv_scales_f16_dptr;
        let mut p_kpe = k_pe_f16_cache_dptr;
        let mut p_bt = block_table_dptr;
        let mut p_pos = d_pos_dptr;
        let mut p_sp = sel_pos_dptr;
        let mut p_sl = d_sel_len_dptr;
        let mut p_po = partial_out_dptr;
        let mut p_pl = partial_lse_dptr;
        let mut p_ol = out_latent_dptr;
        let mut nh = n_head as i32;
        let mut ns = n_splits as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut rd = rope_dim as i32;
        let mut kqs = kq_scale;
        let mut params: [*mut c_void; 17] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_qp as *mut CUdeviceptr as *mut c_void,
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_kpe as *mut CUdeviceptr as *mut c_void,
            &mut p_bt as *mut CUdeviceptr as *mut c_void,
            &mut p_pos as *mut CUdeviceptr as *mut c_void,
            &mut p_sp as *mut CUdeviceptr as *mut c_void,
            &mut p_sl as *mut CUdeviceptr as *mut c_void,
            &mut p_po as *mut CUdeviceptr as *mut c_void,
            &mut p_pl as *mut CUdeviceptr as *mut c_void,
            &mut p_ol as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
            &mut rd as *mut i32 as *mut c_void,
            &mut kqs as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_q8_splitk_f32 and dims are validated above.
        unsafe {
            self.fn_mla_q8_splitk_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_mla_q8_splitk_combine_f32(
        &self,
        partial_out_dptr: CUdeviceptr,
        partial_lse_dptr: CUdeviceptr,
        out_latent_dptr: CUdeviceptr,
        n_head: usize,
        n_splits: usize,
        kv_lora_rank: usize,
    ) -> Result<(), String> {
        if n_head == 0 || n_splits == 0 || n_splits > 16 || kv_lora_rank == 0 {
            return Err("launch_mla_q8_splitk_combine_f32 invalid dims".to_string());
        }
        let grid = (n_head as u32, 1, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_po = partial_out_dptr;
        let mut p_pl = partial_lse_dptr;
        let mut p_o = out_latent_dptr;
        let mut nh = n_head as i32;
        let mut ns = n_splits as i32;
        let mut kvr = kv_lora_rank as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_po as *mut CUdeviceptr as *mut c_void,
            &mut p_pl as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
            &mut kvr as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_q8_splitk_combine_f32 and dims are validated above.
        unsafe {
            self.fn_mla_q8_splitk_combine_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_mul1_gemv_m1(
        &self,
        trellis_dptr: CUdeviceptr,
        x_rot_dptr: CUdeviceptr,
        out_z_dptr: CUdeviceptr,
        k: usize,
        n: usize,
        bits: u8,
        codebook: TrellisCodebook,
    ) -> Result<(), String> {
        if !is_valid_trellis_bits(bits) || k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0 {
            return Err(format!(
                "launch_exl3_mul1_gemv_m1 invalid shape k={k} n={n} bits={bits}"
            ));
        }
        if bits == 6 && codebook == TrellisCodebook::Mul1F16Exact {
            return self.launch_exl3_mul1f16_k6_gemv_m1(trellis_dptr, x_rot_dptr, out_z_dptr, k, n);
        }
        let grid = ((n / 16) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_x = x_rot_dptr;
        let mut p_y = out_z_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut b_i = bits as i32;
        let mut cb_i = codebook_kernel_id(codebook);
        let mut params: [*mut c_void; 8] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_y as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut cb_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_mul1_gemv_m1 and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_gemv_m1
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_mul1_gemv_batch(
        &self,
        trellis_dptr: CUdeviceptr,
        x_rot_batch_dptr: CUdeviceptr,
        out_z_batch_dptr: CUdeviceptr,
        m_batch: usize,
        k: usize,
        n: usize,
        bits: u8,
        codebook: TrellisCodebook,
    ) -> Result<(), String> {
        if !is_valid_trellis_bits(bits)
            || m_batch == 0
            || m_batch > 8
            || k == 0
            || n == 0
            || k % 16 != 0
            || n % 16 != 0
        {
            return Err(format!(
                "launch_exl3_mul1_gemv_batch invalid args m={m_batch} k={k} n={n} bits={bits}"
            ));
        }
        if bits == 6 && codebook == TrellisCodebook::Mul1F16Exact {
            return self.launch_exl3_mul1f16_k6_gemv_batch(
                trellis_dptr,
                x_rot_batch_dptr,
                out_z_batch_dptr,
                m_batch,
                k,
                n,
            );
        }
        let grid = ((n / 16) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_x = x_rot_batch_dptr;
        let mut p_y = out_z_batch_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut m_i = m_batch as i32;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut b_i = bits as i32;
        let mut cb_i = codebook_kernel_id(codebook);
        let mut params: [*mut c_void; 9] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_y as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut cb_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_mul1_gemv_batch and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_gemv_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_exl3_mul1f16_k6_gemv_m1(
        &self,
        trellis_dptr: CUdeviceptr,
        x_rot_dptr: CUdeviceptr,
        out_z_dptr: CUdeviceptr,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        if k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0 {
            return Err(format!(
                "launch_exl3_mul1f16_k6_gemv_m1 invalid shape k={k} n={n}"
            ));
        }
        if n <= 4096 && k >= 2048 {
            return self.launch_exl3_mul1f16_k6_gemv_m1_splitk(
                trellis_dptr,
                x_rot_dptr,
                out_z_dptr,
                k,
                n,
            );
        }
        let grid = ((n / 16) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_x = x_rot_dptr;
        let mut p_y = out_z_dptr;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_y as *mut CUdeviceptr as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_mul1f16_k6_gemv_m1 and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_mul1f16_k6_gemv_m1
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_exl3_mul1f16_k6_gemv_m1_splitk(
        &self,
        trellis_dptr: CUdeviceptr,
        x_rot_dptr: CUdeviceptr,
        out_z_dptr: CUdeviceptr,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        if k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0 {
            return Err(format!(
                "launch_exl3_mul1f16_k6_gemv_m1_splitk invalid shape k={k} n={n}"
            ));
        }
        let grid = ((n / 16) as u32, 1, 1);
        let block = (512, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_x = x_rot_dptr;
        let mut p_y = out_z_dptr;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_y as *mut CUdeviceptr as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_mul1f16_k6_gemv_m1_splitk and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_mul1f16_k6_gemv_m1_splitk
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_exl3_mul1f16_k6_gemv_batch(
        &self,
        trellis_dptr: CUdeviceptr,
        x_rot_batch_dptr: CUdeviceptr,
        out_z_batch_dptr: CUdeviceptr,
        m_batch: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || m_batch > 8 || k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0 {
            return Err(format!(
                "launch_exl3_mul1f16_k6_gemv_batch invalid args m={m_batch} k={k} n={n}"
            ));
        }
        let grid = ((n / 16) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_x = x_rot_batch_dptr;
        let mut p_y = out_z_batch_dptr;
        let mut m_i = m_batch as i32;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_y as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_mul1f16_k6_gemv_batch and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_mul1f16_k6_gemv_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_unit128_mixed_gemv_m1(
        &self,
        trellis_dptr: CUdeviceptr,
        unit_desc_dptr: CUdeviceptr,
        x_rot_multi_dptr: CUdeviceptr,
        out_z_dptr: CUdeviceptr,
        k: usize,
        n_units: usize,
    ) -> Result<(), String> {
        if k == 0 || k % 16 != 0 || n_units == 0 {
            return Err(format!(
                "launch_exl3_unit128_mixed_gemv_m1 invalid shape k={k} n_units={n_units}"
            ));
        }
        let grid = ((n_units.saturating_mul(8)) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_d = unit_desc_dptr;
        let mut p_x = x_rot_multi_dptr;
        let mut p_y = out_z_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut k_i = k as i32;
        let mut nu_i = n_units as i32;
        let mut params: [*mut c_void; 7] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_y as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut nu_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_unit128_mixed_gemv_m1 and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_unit128_mixed_gemv_m1
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_unit128_mixed_gemv_batch(
        &self,
        trellis_dptr: CUdeviceptr,
        unit_desc_dptr: CUdeviceptr,
        x_rot_multi_dptr: CUdeviceptr,
        out_z_batch_dptr: CUdeviceptr,
        m_batch: usize,
        k: usize,
        n_units: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || m_batch > 8 || k == 0 || k % 16 != 0 || n_units == 0 {
            return Err(format!(
                "launch_exl3_unit128_mixed_gemv_batch invalid args m={m_batch} k={k} n_units={n_units}"
            ));
        }
        let grid = ((n_units.saturating_mul(8)) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_d = unit_desc_dptr;
        let mut p_x = x_rot_multi_dptr;
        let mut p_y = out_z_batch_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut m_i = m_batch as i32;
        let mut k_i = k as i32;
        let mut nu_i = n_units as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_y as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut nu_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_unit128_mixed_gemv_batch and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_unit128_mixed_gemv_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_exl3_unit128_mixed_reconstruct_f16_nk_grouped(
        &self,
        trellis_dptr: CUdeviceptr,
        unit_desc_dptr: CUdeviceptr,
        out_f16_nk_dptr: CUdeviceptr,
        k: usize,
        n_units: usize,
    ) -> Result<(), String> {
        if k == 0 || k % 16 != 0 || n_units == 0 {
            return Err(format!(
                "launch_exl3_unit128_mixed_reconstruct_f16_nk_grouped invalid shape k={k} n_units={n_units}"
            ));
        }
        let grid = ((k / 16) as u32, n_units as u32, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_d = unit_desc_dptr;
        let mut p_o = out_f16_nk_dptr;
        let mut p_lut = self.d_lut_u16.as_device_ptr();
        let mut k_i = k as i32;
        let mut nu_i = n_units as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut nu_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_unit128_mixed_reconstruct_f16_nk_grouped and dims are validated above.
        unsafe {
            self.fn_exl3_unit128_mixed_reconstruct_f16_nk_grouped
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_reconstruct_f16(
        &self,
        trellis_dptr: CUdeviceptr,
        out_f16_dptr: CUdeviceptr,
        k: usize,
        n: usize,
        bits: u8,
        codebook: TrellisCodebook,
    ) -> Result<(), String> {
        if !is_valid_trellis_bits(bits) || k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0 {
            return Err(format!(
                "launch_exl3_reconstruct_f16 invalid shape k={k} n={n} bits={bits}"
            ));
        }
        let total_tiles = (k / 16).saturating_mul(n / 16);
        let grid = (total_tiles.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_o = out_f16_dptr;
        let mut p_lut = self.d_lut_u16.as_device_ptr();
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut b_i = bits as i32;
        let mut cb_i = codebook_kernel_id(codebook);
        let mut params: [*mut c_void; 7] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut cb_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_reconstruct_f16 and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_reconstruct_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_reconstruct_f16_nk(
        &self,
        trellis_dptr: CUdeviceptr,
        out_f16_nk_dptr: CUdeviceptr,
        k: usize,
        n: usize,
        bits: u8,
        codebook: TrellisCodebook,
    ) -> Result<(), String> {
        if !is_valid_trellis_bits(bits) || k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0 {
            return Err(format!(
                "launch_exl3_reconstruct_f16_nk invalid shape k={k} n={n} bits={bits}"
            ));
        }
        if bits == 6 && codebook == TrellisCodebook::Mul1F16Exact {
            let total_tiles = (k / 16).saturating_mul(n / 16);
            let grid = (total_tiles.div_ceil(8) as u32, 1, 1);
            let block = (256, 1, 1);
            validate_launch_config(grid, block, 0)?;
            let mut p_t = trellis_dptr;
            let mut p_o = out_f16_nk_dptr;
            let mut k_i = k as i32;
            let mut n_i = n as i32;
            let mut params: [*mut c_void; 4] = [
                &mut p_t as *mut CUdeviceptr as *mut c_void,
                &mut p_o as *mut CUdeviceptr as *mut c_void,
                &mut k_i as *mut i32 as *mut c_void,
                &mut n_i as *mut i32 as *mut c_void,
            ];
            // SAFETY: Kernel ABI matches k_exl3_mul1f16_k6_reconstruct_f16_nk and grid/block/shape are validated above.
            return unsafe {
                self.fn_exl3_mul1f16_k6_reconstruct_f16_nk
                    .launch(grid, block, 0, &self.compute_stream, &mut params)
            };
        }
        let total_tiles = (k / 16).saturating_mul(n / 16);
        let grid = (total_tiles.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_t = trellis_dptr;
        let mut p_o = out_f16_nk_dptr;
        let mut p_lut = self.d_lut_u16.as_device_ptr();
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut b_i = bits as i32;
        let mut cb_i = codebook_kernel_id(codebook);
        let mut params: [*mut c_void; 7] = [
            &mut p_t as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut cb_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_exl3_reconstruct_f16_nk and grid/block/shape are validated above.
        unsafe {
            self.fn_exl3_reconstruct_f16_nk
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_fwht128_f32(
        &self,
        x_dptr: CUdeviceptr,
        scale_pre_dptr: CUdeviceptr,
        scale_post_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        total_elems: usize,
        vec_dim: usize,
    ) -> Result<(), String> {
        if total_elems == 0 || total_elems % 128 != 0 {
            return Err(format!(
                "launch_fwht128_f32 total_elems {total_elems} must be positive multiple of 128"
            ));
        }
        let n_blocks = total_elems / 128;
        let grid = (n_blocks.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_x = x_dptr;
        let mut p_pre = scale_pre_dptr;
        let mut p_post = scale_post_dptr;
        let mut p_out = out_dptr;
        let mut tot_i = total_elems as i32;
        let mut vd_i = vec_dim as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_pre as *mut CUdeviceptr as *mut c_void,
            &mut p_post as *mut CUdeviceptr as *mut c_void,
            &mut p_out as *mut CUdeviceptr as *mut c_void,
            &mut tot_i as *mut i32 as *mut c_void,
            &mut vd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_fwht128_f32 and grid/block/dims are validated above.
        unsafe {
            self.fn_fwht128_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_fwht128_add_f32(
        &self,
        x_dptr: CUdeviceptr,
        scale_post_dptr: CUdeviceptr,
        out_accum_dptr: CUdeviceptr,
        total_elems: usize,
        vec_dim: usize,
    ) -> Result<(), String> {
        if total_elems == 0 || total_elems % 128 != 0 {
            return Err(format!(
                "launch_fwht128_add_f32 total_elems {total_elems} must be positive multiple of 128"
            ));
        }
        let n_blocks = total_elems / 128;
        let grid = (n_blocks.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_x = x_dptr;
        let mut p_post = scale_post_dptr;
        let mut p_out = out_accum_dptr;
        let mut tot_i = total_elems as i32;
        let mut vd_i = vec_dim as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_post as *mut CUdeviceptr as *mut c_void,
            &mut p_out as *mut CUdeviceptr as *mut c_void,
            &mut tot_i as *mut i32 as *mut c_void,
            &mut vd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_fwht128_add_f32 and grid/block/dims are validated above.
        unsafe {
            self.fn_fwht128_add_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_fwht128_multi_suh_f32(
        &self,
        x_dptr: CUdeviceptr,
        suh_table_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        m_batch: usize,
        n_suh: usize,
        k: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || n_suh == 0 || k == 0 || k % 128 != 0 {
            return Err(format!(
                "launch_fwht128_multi_suh_f32 invalid dims m={m_batch} n_suh={n_suh} k={k}"
            ));
        }
        let k_blocks = k / 128;
        let grid = (k_blocks.div_ceil(8) as u32, n_suh as u32, m_batch as u32);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_x = x_dptr;
        let mut p_s = suh_table_dptr;
        let mut p_o = out_dptr;
        let mut m_i = m_batch as i32;
        let mut ns_i = n_suh as i32;
        let mut k_i = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut ns_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_fwht128_multi_suh_f32 and grid/block/dims are validated above.
        unsafe {
            self.fn_fwht128_multi_suh_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_fwht128_scatter_units_f32(
        &self,
        z_grp_dptr: CUdeviceptr,
        svh_dptr: CUdeviceptr,
        unit_order_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        m_batch: usize,
        grp_unit_start: usize,
        grp_unit_count: usize,
        n_total: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || grp_unit_count == 0 || n_total == 0 {
            return Err(format!(
                "launch_fwht128_scatter_units_f32 invalid dims m={m_batch} cnt={grp_unit_count} n={n_total}"
            ));
        }
        let grid = (grp_unit_count.div_ceil(8) as u32, m_batch as u32, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_z = z_grp_dptr;
        let mut p_sv = svh_dptr;
        let mut p_ord = unit_order_dptr;
        let mut p_o = out_dptr;
        let mut m_i = m_batch as i32;
        let mut gs_i = grp_unit_start as i32;
        let mut gc_i = grp_unit_count as i32;
        let mut nt_i = n_total as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_z as *mut CUdeviceptr as *mut c_void,
            &mut p_sv as *mut CUdeviceptr as *mut c_void,
            &mut p_ord as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut gs_i as *mut i32 as *mut c_void,
            &mut gc_i as *mut i32 as *mut c_void,
            &mut nt_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_fwht128_scatter_units_f32 and grid/block/dims are validated above.
        unsafe {
            self.fn_fwht128_scatter_units_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_fp8_e4m3_b128_gemv(
        &self,
        qweight_dptr: CUdeviceptr,
        scale_inv_dptr: CUdeviceptr,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 {
            return Err(format!(
                "launch_fp8_e4m3_b128_gemv invalid dims rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scale_inv_dptr;
        let mut p_x = x_dptr;
        let mut p_o = out_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 7] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_fp8_e4m3_b128_gemv and grid/block/dims are validated above.
        unsafe {
            self.fn_fp8_b128_gemv
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_int8_g64_gemv(
        &self,
        qweight_dptr: CUdeviceptr,
        scales_f16_dptr: CUdeviceptr,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 || cols % 64 != 0 {
            return Err(format!(
                "launch_int8_g64_gemv invalid dims rows={rows} cols={cols}"
            ));
        }
        let use_small_n = rows <= 1024 && cols >= 256;
        let grid = if use_small_n {
            (rows as u32, 1, 1)
        } else {
            (rows.div_ceil(8) as u32, 1, 1)
        };
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scales_f16_dptr;
        let mut p_x = x_dptr;
        let mut p_o = out_dptr;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        let func = if use_small_n {
            &self.fn_int8_g64_gemv_small_n
        } else {
            &self.fn_int8_g64_gemv
        };
        // SAFETY: Kernel ABI matches k_int8_g64_gemv(_small_n) and grid/block/dims are validated above.
        unsafe { func.launch(grid, block, 0, &self.compute_stream, &mut params) }
    }

    pub fn launch_mxfp8_g32_gemv(
        &self,
        qweight_dptr: CUdeviceptr,
        e8m0_dptr: CUdeviceptr,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 || cols % 32 != 0 {
            return Err(format!(
                "launch_mxfp8_g32_gemv invalid dims rows={rows} cols={cols}"
            ));
        }
        let use_small_n = rows <= 1024 && cols >= 256;
        let grid = if use_small_n {
            (rows as u32, 1, 1)
        } else {
            (rows.div_ceil(8) as u32, 1, 1)
        };
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = e8m0_dptr;
        let mut p_x = x_dptr;
        let mut p_o = out_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 7] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        let func = if use_small_n {
            &self.fn_mxfp8_g32_gemv_small_n
        } else {
            &self.fn_mxfp8_g32_gemv
        };
        // SAFETY: Kernel ABI matches k_mxfp8_g32_gemv(_small_n) and grid/block/dims are validated above.
        unsafe { func.launch(grid, block, 0, &self.compute_stream, &mut params) }
    }

    pub fn launch_bf16_gemv_m1(
        &self,
        w_bf16_dptr: CUdeviceptr,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 {
            return Err(format!(
                "launch_bf16_gemv_m1 invalid dims rows={rows} cols={cols}"
            ));
        }
        let use_small_n = rows <= 1024 && cols >= 256;
        let grid = if use_small_n {
            (rows as u32, 1, 1)
        } else {
            (rows.div_ceil(8) as u32, 1, 1)
        };
        let block = if use_small_n {
            (128, 1, 1)
        } else {
            (256, 1, 1)
        };
        validate_launch_config(grid, block, 0)?;
        let mut p_w = w_bf16_dptr;
        let mut p_x = x_dptr;
        let mut p_o = out_dptr;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        let func = if use_small_n {
            &self.fn_bf16_gemv_m1_small_n
        } else {
            &self.fn_bf16_gemv_m1
        };
        // SAFETY: Kernel ABI matches k_bf16_gemv_m1(_small_n) and grid/block/dims are validated above.
        unsafe { func.launch(grid, block, 0, &self.compute_stream, &mut params) }
    }

    pub fn launch_bf16_gemv_batch(
        &self,
        w_bf16_dptr: CUdeviceptr,
        x_batch_dptr: CUdeviceptr,
        out_batch_dptr: CUdeviceptr,
        m_batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || m_batch > 8 || rows == 0 || cols == 0 {
            return Err(format!(
                "launch_bf16_gemv_batch invalid args m={m_batch} rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = w_bf16_dptr;
        let mut p_x = x_batch_dptr;
        let mut p_o = out_batch_dptr;
        let mut m_i = m_batch as i32;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_bf16_gemv_batch and grid/block/dims are validated above.
        unsafe {
            self.fn_bf16_gemv_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_f32_gemv_m1(
        &self,
        w_f32_dptr: CUdeviceptr,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 {
            return Err(format!(
                "launch_f32_gemv_m1 invalid dims rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = w_f32_dptr;
        let mut p_x = x_dptr;
        let mut p_o = out_dptr;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_f32_gemv_m1 and grid/block/dims are validated above.
        unsafe {
            self.fn_f32_gemv_m1
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_f16_gemv_m1(
        &self,
        w_f16_dptr: CUdeviceptr,
        x_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 {
            return Err(format!(
                "launch_f16_gemv_m1 invalid dims rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = w_f16_dptr;
        let mut p_x = x_dptr;
        let mut p_o = out_dptr;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_f16_gemv_m1 and grid/block/dims are validated above.
        unsafe {
            self.fn_f16_gemv_m1
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_fp8_e4m3_b128_gemv_batch(
        &self,
        qweight_dptr: CUdeviceptr,
        scale_inv_dptr: CUdeviceptr,
        x_batch_dptr: CUdeviceptr,
        out_batch_dptr: CUdeviceptr,
        m_batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || m_batch > 8 || rows == 0 || cols == 0 {
            return Err(format!(
                "launch_fp8_e4m3_b128_gemv_batch invalid args m={m_batch} rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scale_inv_dptr;
        let mut p_x = x_batch_dptr;
        let mut p_o = out_batch_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut m_i = m_batch as i32;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_fp8_e4m3_b128_gemv_batch and grid/block/dims are validated above.
        unsafe {
            self.fn_fp8_b128_gemv_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_int8_g64_gemv_batch(
        &self,
        qweight_dptr: CUdeviceptr,
        scales_f16_dptr: CUdeviceptr,
        x_batch_dptr: CUdeviceptr,
        out_batch_dptr: CUdeviceptr,
        m_batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || m_batch > 8 || rows == 0 || cols == 0 || cols % 64 != 0 {
            return Err(format!(
                "launch_int8_g64_gemv_batch invalid args m={m_batch} rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scales_f16_dptr;
        let mut p_x = x_batch_dptr;
        let mut p_o = out_batch_dptr;
        let mut m_i = m_batch as i32;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 7] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_int8_g64_gemv_batch and grid/block/dims are validated above.
        unsafe {
            self.fn_int8_g64_gemv_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mxfp8_g32_gemv_batch(
        &self,
        qweight_dptr: CUdeviceptr,
        e8m0_dptr: CUdeviceptr,
        x_batch_dptr: CUdeviceptr,
        out_batch_dptr: CUdeviceptr,
        m_batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || m_batch > 8 || rows == 0 || cols == 0 || cols % 32 != 0 {
            return Err(format!(
                "launch_mxfp8_g32_gemv_batch invalid args m={m_batch} rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = e8m0_dptr;
        let mut p_x = x_batch_dptr;
        let mut p_o = out_batch_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut m_i = m_batch as i32;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_mxfp8_g32_gemv_batch and grid/block/dims are validated above.
        unsafe {
            self.fn_mxfp8_g32_gemv_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_f16_gemv_batch(
        &self,
        w_f16_dptr: CUdeviceptr,
        x_batch_dptr: CUdeviceptr,
        out_batch_dptr: CUdeviceptr,
        m_batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || m_batch > 8 || rows == 0 || cols == 0 {
            return Err(format!(
                "launch_f16_gemv_batch invalid args m={m_batch} rows={rows} cols={cols}"
            ));
        }
        let grid = (rows.div_ceil(8) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = w_f16_dptr;
        let mut p_x = x_batch_dptr;
        let mut p_o = out_batch_dptr;
        let mut m_i = m_batch as i32;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_f16_gemv_batch and grid/block/dims are validated above.
        unsafe {
            self.fn_f16_gemv_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_fp8_e4m3_b128_reconstruct_f16(
        &self,
        qweight_dptr: CUdeviceptr,
        scale_inv_dptr: CUdeviceptr,
        out_f16_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let total = rows.saturating_mul(cols);
        if total == 0 {
            return Err("launch_fp8_e4m3_b128_reconstruct_f16 requires non-zero dims".to_string());
        }
        let grid = (total.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scale_inv_dptr;
        let mut p_o = out_f16_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_fp8_e4m3_b128_reconstruct_f16 and dims are validated above.
        unsafe {
            self.fn_fp8_b128_reconstruct_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_int8_g64_reconstruct_f16(
        &self,
        qweight_dptr: CUdeviceptr,
        scales_f16_dptr: CUdeviceptr,
        out_f16_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let total = rows.saturating_mul(cols);
        if total == 0 || cols % 64 != 0 {
            return Err("launch_int8_g64_reconstruct_f16 invalid dims".to_string());
        }
        let grid = (total.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = scales_f16_dptr;
        let mut p_o = out_f16_dptr;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_int8_g64_reconstruct_f16 and dims are validated above.
        unsafe {
            self.fn_int8_g64_reconstruct_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_mxfp8_g32_reconstruct_f16(
        &self,
        qweight_dptr: CUdeviceptr,
        e8m0_dptr: CUdeviceptr,
        out_f16_dptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let total = rows.saturating_mul(cols);
        if total == 0 || cols % 32 != 0 {
            return Err("launch_mxfp8_g32_reconstruct_f16 invalid dims".to_string());
        }
        let grid = (total.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_w = qweight_dptr;
        let mut p_s = e8m0_dptr;
        let mut p_o = out_f16_dptr;
        let mut p_lut = self.d_lut_f32.as_device_ptr();
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut p_lut as *mut CUdeviceptr as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_mxfp8_g32_reconstruct_f16 and dims are validated above.
        unsafe {
            self.fn_mxfp8_g32_reconstruct_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_bf16_to_f16_reconstruct(
        &self,
        src_bf16_dptr: CUdeviceptr,
        dst_f16_dptr: CUdeviceptr,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid = (n.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_s = src_bf16_dptr;
        let mut p_d = dst_f16_dptr;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_bf16_to_f16_reconstruct and dims are validated above.
        unsafe {
            self.fn_bf16_to_f16_reconstruct
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_f32_to_f16_convert(
        &self,
        src_f32_dptr: CUdeviceptr,
        dst_f16_dptr: CUdeviceptr,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let grid = (n.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_s = src_f32_dptr;
        let mut p_d = dst_f16_dptr;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_f32_to_f16_convert and dims are validated above.
        unsafe {
            self.fn_f32_to_f16_convert
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_rmsnorm_batch_f32(
        &self,
        x_dptr: CUdeviceptr,
        w_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        m_batch: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        if m_batch == 0 || n == 0 {
            return Ok(());
        }
        let grid = (m_batch as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_x = x_dptr;
        let mut p_w = w_dptr;
        let mut p_o = out_dptr;
        let mut m_i = m_batch as i32;
        let mut n_i = n as i32;
        let mut e_f = eps;
        let mut params: [*mut c_void; 6] = [
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_rmsnorm_batch_f32 and dims are validated above.
        unsafe {
            self.fn_rmsnorm_batch_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_layernorm_batch_f32(
        &self,
        x_dptr: CUdeviceptr,
        w_dptr: CUdeviceptr,
        b_dptr: CUdeviceptr,
        out_dptr: CUdeviceptr,
        m_batch: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        if m_batch == 0 || n == 0 {
            return Ok(());
        }
        let grid = (m_batch as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_x = x_dptr;
        let mut p_w = w_dptr;
        let mut p_b = b_dptr;
        let mut p_o = out_dptr;
        let mut m_i = m_batch as i32;
        let mut n_i = n as i32;
        let mut e_f = eps;
        let mut params: [*mut c_void; 7] = [
            &mut p_x as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_b as *mut CUdeviceptr as *mut c_void,
            &mut p_o as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut e_f as *mut f32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_layernorm_batch_f32 and dims are validated above.
        unsafe {
            self.fn_layernorm_batch_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_router_sigmoid_bias_topk_batch(
        &self,
        logits_dptr: CUdeviceptr,
        bias_dptr: CUdeviceptr,
        m_batch: usize,
        n_expert: usize,
        top_k: usize,
        norm_topk_prob: bool,
        routed_scale: f32,
        out_ids_dptr: CUdeviceptr,
        out_weights_dptr: CUdeviceptr,
    ) -> Result<(), String> {
        if m_batch == 0 || n_expert == 0 || n_expert > 256 || top_k == 0 || top_k > 16 {
            return Err(format!(
                "launch_router_sigmoid_bias_topk_batch invalid args m={m_batch} n_expert={n_expert} top_k={top_k}"
            ));
        }
        let grid = (m_batch as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_l = logits_dptr;
        let mut p_b = bias_dptr;
        let mut m_i = m_batch as i32;
        let mut ne_i = n_expert as i32;
        let mut tk_i = top_k as i32;
        let mut norm_i = if norm_topk_prob { 1i32 } else { 0i32 };
        let mut rs_f = routed_scale;
        let mut p_ids = out_ids_dptr;
        let mut p_wts = out_weights_dptr;
        let mut params: [*mut c_void; 9] = [
            &mut p_l as *mut CUdeviceptr as *mut c_void,
            &mut p_b as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut ne_i as *mut i32 as *mut c_void,
            &mut tk_i as *mut i32 as *mut c_void,
            &mut norm_i as *mut i32 as *mut c_void,
            &mut rs_f as *mut f32 as *mut c_void,
            &mut p_ids as *mut CUdeviceptr as *mut c_void,
            &mut p_wts as *mut CUdeviceptr as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_router_sigmoid_bias_topk_batch and args are validated above.
        unsafe {
            self.fn_router_sigmoid_bias_topk_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_indexer_score_q8_paged_batch(
        &self,
        q_idx_batch_dptr: CUdeviceptr,
        k_q8_items_dptr: CUdeviceptr,
        k_scales_f16_dptr: CUdeviceptr,
        weights_proj_batch_dptr: CUdeviceptr,
        block_table_dptr: CUdeviceptr,
        q_seq_lens_dptr: CUdeviceptr,
        scores_batch_dptr: CUdeviceptr,
        m_q: usize,
        max_seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        if m_q == 0 || max_seq_len == 0 || n_heads == 0 || head_dim == 0 || head_dim % 32 != 0 {
            return Err(format!(
                "launch_indexer_score_q8_paged_batch invalid args m_q={m_q} max_seq={max_seq_len} h={n_heads} d={head_dim}"
            ));
        }
        let grid = (max_seq_len as u32, m_q as u32, 1);
        let block = (n_heads.min(256).div_ceil(32).max(1) as u32 * 32, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_q = q_idx_batch_dptr;
        let mut p_k = k_q8_items_dptr;
        let mut p_ks = k_scales_f16_dptr;
        let mut p_w = weights_proj_batch_dptr;
        let mut p_bt = block_table_dptr;
        let mut p_sl = q_seq_lens_dptr;
        let mut p_s = scores_batch_dptr;
        let mut mq_i = m_q as i32;
        let mut ms_i = max_seq_len as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut params: [*mut c_void; 11] = [
            &mut p_q as *mut CUdeviceptr as *mut c_void,
            &mut p_k as *mut CUdeviceptr as *mut c_void,
            &mut p_ks as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_bt as *mut CUdeviceptr as *mut c_void,
            &mut p_sl as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut mq_i as *mut i32 as *mut c_void,
            &mut ms_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_indexer_score_q8_paged_batch and args are validated above.
        unsafe {
            self.fn_indexer_score_q8_paged_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_indexer_score_f32_paged_batch(
        &self,
        q_idx_batch_dptr: CUdeviceptr,
        k_items_dptr: CUdeviceptr,
        weights_proj_batch_dptr: CUdeviceptr,
        block_table_dptr: CUdeviceptr,
        q_seq_lens_dptr: CUdeviceptr,
        scores_batch_dptr: CUdeviceptr,
        m_q: usize,
        max_seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        if m_q == 0 || max_seq_len == 0 || n_heads == 0 || head_dim == 0 {
            return Err(format!(
                "launch_indexer_score_f32_paged_batch invalid args m_q={m_q} max_seq={max_seq_len} h={n_heads} d={head_dim}"
            ));
        }
        let grid = (max_seq_len as u32, m_q as u32, 1);
        let block = (n_heads.min(256).div_ceil(32).max(1) as u32 * 32, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_q = q_idx_batch_dptr;
        let mut p_k = k_items_dptr;
        let mut p_w = weights_proj_batch_dptr;
        let mut p_bt = block_table_dptr;
        let mut p_sl = q_seq_lens_dptr;
        let mut p_s = scores_batch_dptr;
        let mut mq_i = m_q as i32;
        let mut ms_i = max_seq_len as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut params: [*mut c_void; 10] = [
            &mut p_q as *mut CUdeviceptr as *mut c_void,
            &mut p_k as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_bt as *mut CUdeviceptr as *mut c_void,
            &mut p_sl as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut mq_i as *mut i32 as *mut c_void,
            &mut ms_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_indexer_score_f32_paged_batch and args are validated above.
        unsafe {
            self.fn_indexer_score_f32_paged_batch
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_gather_rows_f32(
        &self,
        src_dptr: CUdeviceptr,
        row_ids_dptr: CUdeviceptr,
        dst_dptr: CUdeviceptr,
        m_sel: usize,
        dim: usize,
    ) -> Result<(), String> {
        if m_sel == 0 || dim == 0 {
            return Ok(());
        }
        let grid = (dim.div_ceil(256) as u32, m_sel as u32, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_s = src_dptr;
        let mut p_r = row_ids_dptr;
        let mut p_d = dst_dptr;
        let mut m_i = m_sel as i32;
        let mut d_i = dim as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_r as *mut CUdeviceptr as *mut c_void,
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_gather_rows_f32 and dims are validated above.
        unsafe {
            self.fn_gather_rows_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    pub fn launch_scatter_weighted_add_f32(
        &self,
        src_dptr: CUdeviceptr,
        row_ids_dptr: CUdeviceptr,
        weights_dptr: CUdeviceptr,
        dst_dptr: CUdeviceptr,
        m_sel: usize,
        dim: usize,
    ) -> Result<(), String> {
        if m_sel == 0 || dim == 0 {
            return Ok(());
        }
        let grid = (dim.div_ceil(256) as u32, m_sel as u32, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_s = src_dptr;
        let mut p_r = row_ids_dptr;
        let mut p_w = weights_dptr;
        let mut p_d = dst_dptr;
        let mut m_i = m_sel as i32;
        let mut d_i = dim as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_r as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_scatter_weighted_add_f32 and dims are validated above.
        unsafe {
            self.fn_scatter_weighted_add_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_idx_k_q8_paged_dequant_f16(
        &self,
        k_q8_items_dptr: CUdeviceptr,
        k_scales_f16_dptr: CUdeviceptr,
        block_table_dptr: CUdeviceptr,
        out_k_f16_dptr: CUdeviceptr,
        item_start: usize,
        cur_bk: usize,
        cur_bk_pad: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        if cur_bk_pad == 0 || head_dim == 0 || head_dim % 32 != 0 {
            return Err(format!(
                "launch_idx_k_q8_paged_dequant_f16 invalid args bk_pad={cur_bk_pad} d={head_dim}"
            ));
        }
        let grid = (cur_bk_pad as u32, 1, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_k = k_q8_items_dptr;
        let mut p_ks = k_scales_f16_dptr;
        let mut p_bt = block_table_dptr;
        let mut p_out = out_k_f16_dptr;
        let mut is_i = item_start as i32;
        let mut bk_i = cur_bk as i32;
        let mut bkp_i = cur_bk_pad as i32;
        let mut hd_i = head_dim as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_k as *mut CUdeviceptr as *mut c_void,
            &mut p_ks as *mut CUdeviceptr as *mut c_void,
            &mut p_bt as *mut CUdeviceptr as *mut c_void,
            &mut p_out as *mut CUdeviceptr as *mut c_void,
            &mut is_i as *mut i32 as *mut c_void,
            &mut bk_i as *mut i32 as *mut c_void,
            &mut bkp_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_idx_k_q8_paged_dequant_f16 and args are validated above.
        unsafe {
            self.fn_idx_k_q8_paged_dequant_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_idx_relu_reduce_f32(
        &self,
        dots_f32_dptr: CUdeviceptr,
        weights_proj_batch_dptr: CUdeviceptr,
        q_seq_lens_dptr: CUdeviceptr,
        scores_batch_dptr: CUdeviceptr,
        m_q: usize,
        n_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        item_start: usize,
        cur_bk: usize,
        dot_stride: usize,
    ) -> Result<(), String> {
        if m_q == 0 || cur_bk == 0 || n_heads == 0 || head_dim == 0 || dot_stride < cur_bk {
            return Err(format!(
                "launch_idx_relu_reduce_f32 invalid args m_q={m_q} cur_bk={cur_bk} h={n_heads} d={head_dim} stride={dot_stride}"
            ));
        }
        let grid = (cur_bk.div_ceil(128) as u32, m_q as u32, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_d = dots_f32_dptr;
        let mut p_w = weights_proj_batch_dptr;
        let mut p_sl = q_seq_lens_dptr;
        let mut p_s = scores_batch_dptr;
        let mut mq_i = m_q as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut ms_i = max_seq_len as i32;
        let mut is_i = item_start as i32;
        let mut bk_i = cur_bk as i32;
        let mut ds_i = dot_stride as i32;
        let mut params: [*mut c_void; 11] = [
            &mut p_d as *mut CUdeviceptr as *mut c_void,
            &mut p_w as *mut CUdeviceptr as *mut c_void,
            &mut p_sl as *mut CUdeviceptr as *mut c_void,
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut mq_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut ms_i as *mut i32 as *mut c_void,
            &mut is_i as *mut i32 as *mut c_void,
            &mut bk_i as *mut i32 as *mut c_void,
            &mut ds_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_idx_relu_reduce_f32 and args are validated above.
        unsafe {
            self.fn_idx_relu_reduce_f32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_indexer_score_q8_paged_batch_tc(
        &self,
        q_idx_batch_dptr: CUdeviceptr,
        k_q8_items_dptr: CUdeviceptr,
        k_scales_f16_dptr: CUdeviceptr,
        weights_proj_batch_dptr: CUdeviceptr,
        block_table_dptr: CUdeviceptr,
        q_seq_lens_dptr: CUdeviceptr,
        scores_batch_dptr: CUdeviceptr,
        m_q: usize,
        max_seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        qk_scratch_dptr: CUdeviceptr,
        qk_scratch_bytes: usize,
        dots_scratch_dptr: CUdeviceptr,
        dots_scratch_bytes: usize,
    ) -> Result<bool, String> {
        let Some(lt) = self.cublaslt.as_ref() else {
            return Ok(false);
        };
        if m_q == 0 || max_seq_len == 0 || n_heads == 0 || head_dim == 0 || head_dim % 32 != 0 {
            return Ok(false);
        }
        let m_rows = m_q.saturating_mul(n_heads);
        let q_elems = m_rows.saturating_mul(head_dim);
        let q_bytes = (q_elems.saturating_mul(2).saturating_add(255)) & !255;
        if q_bytes >= qk_scratch_bytes {
            return Ok(false);
        }
        let k_cap_bytes = qk_scratch_bytes - q_bytes;
        let bk_by_k = k_cap_bytes / head_dim.saturating_mul(2).max(1);
        let bk_by_d = dots_scratch_bytes / m_rows.saturating_mul(4).max(1);
        let bk_l2_target = (4 * 1024 * 1024) / m_rows.saturating_mul(4).max(1);
        let bk_cap = bk_l2_target.clamp(256, 2048);
        let bk_raw = bk_by_k.min(bk_by_d).min(bk_cap);
        let bk = if bk_raw >= 128 {
            (bk_raw / 128) * 128
        } else {
            (bk_raw / 8) * 8
        };
        if bk < 8 {
            return Ok(false);
        }

        let q_f16_ptr = qk_scratch_dptr;
        let k_f16_ptr = qk_scratch_dptr + q_bytes as u64;
        self.launch_f32_to_f16_convert(q_idx_batch_dptr, q_f16_ptr, q_elems)?;

        let mut item0 = 0usize;
        while item0 < max_seq_len {
            let cur_bk = (max_seq_len - item0).min(bk);
            let cur_bk_pad = if bk >= 128 {
                if cur_bk <= 128 {
                    128
                } else if cur_bk <= 256 {
                    256.min(bk)
                } else if cur_bk <= 512 {
                    512.min(bk)
                } else if cur_bk <= 1024 {
                    1024.min(bk)
                } else {
                    bk
                }
            } else {
                cur_bk.div_ceil(8) * 8
            };
            self.launch_idx_k_q8_paged_dequant_f16(
                k_q8_items_dptr,
                k_scales_f16_dptr,
                block_table_dptr,
                k_f16_ptr,
                item0,
                cur_bk,
                cur_bk_pad,
                head_dim,
            )?;
            lt.gemm_f16_tn_f32(
                k_f16_ptr,
                q_f16_ptr,
                dots_scratch_dptr,
                m_rows,
                cur_bk_pad,
                head_dim,
                &self.compute_stream,
            )?;
            self.launch_idx_relu_reduce_f32(
                dots_scratch_dptr,
                weights_proj_batch_dptr,
                q_seq_lens_dptr,
                scores_batch_dptr,
                m_q,
                n_heads,
                head_dim,
                max_seq_len,
                item0,
                cur_bk,
                cur_bk_pad,
            )?;
            item0 += cur_bk;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_idx_topk_radix_i32(
        &self,
        scores_batch_dptr: CUdeviceptr,
        q_seq_lens_dptr: CUdeviceptr,
        block_table_dptr: CUdeviceptr,
        out_sel_pos_dptr: CUdeviceptr,
        m_q: usize,
        max_seq_len: usize,
        sel_lim: usize,
        sel_stride: usize,
    ) -> Result<(), String> {
        if m_q == 0 || max_seq_len == 0 || sel_lim == 0 || sel_stride == 0 {
            return Err(format!(
                "launch_idx_topk_radix_i32 invalid args m_q={m_q} max_sl={max_seq_len} lim={sel_lim} stride={sel_stride}"
            ));
        }
        let grid = (m_q as u32, 1, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_sc = scores_batch_dptr;
        let mut p_sl = q_seq_lens_dptr;
        let mut p_bt = block_table_dptr;
        let mut p_out = out_sel_pos_dptr;
        let mut mq_i = m_q as i32;
        let mut ms_i = max_seq_len as i32;
        let mut lim_i = sel_lim as i32;
        let mut str_i = sel_stride as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_sl as *mut CUdeviceptr as *mut c_void,
            &mut p_bt as *mut CUdeviceptr as *mut c_void,
            &mut p_out as *mut CUdeviceptr as *mut c_void,
            &mut mq_i as *mut i32 as *mut c_void,
            &mut ms_i as *mut i32 as *mut c_void,
            &mut lim_i as *mut i32 as *mut c_void,
            &mut str_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_idx_topk_radix_i32 and args are validated above.
        unsafe {
            self.fn_idx_topk_radix_i32
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_pack_q_f16(
        &self,
        q_abs_batch_dptr: CUdeviceptr,
        q_pe_batch_dptr: CUdeviceptr,
        out_q_pack_f16_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
    ) -> Result<(), String> {
        if m_batch == 0 || n_head == 0 || kv_lora_rank == 0 {
            return Err("launch_mla_pack_q_f16 invalid dims".to_string());
        }
        let grid = (n_head as u32, m_batch as u32, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_qa = q_abs_batch_dptr;
        let mut p_qp = q_pe_batch_dptr;
        let mut p_out = out_q_pack_f16_dptr;
        let mut mb_i = m_batch as i32;
        let mut nh_i = n_head as i32;
        let mut kvr_i = kv_lora_rank as i32;
        let mut rd_i = rope_dim as i32;
        let mut params: [*mut c_void; 7] = [
            &mut p_qa as *mut CUdeviceptr as *mut c_void,
            &mut p_qp as *mut CUdeviceptr as *mut c_void,
            &mut p_out as *mut CUdeviceptr as *mut c_void,
            &mut mb_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut kvr_i as *mut i32 as *mut c_void,
            &mut rd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_pack_q_f16 and dims are validated above.
        unsafe {
            self.fn_mla_pack_q_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_dequant_kv_pack_vt_f16(
        &self,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_f16_dptr: CUdeviceptr,
        k_pe_f16_cache_dptr: CUdeviceptr,
        block_table_dptr: CUdeviceptr,
        batch_sel_pos_dptr: CUdeviceptr,
        batch_sel_len_dptr: CUdeviceptr,
        sel_stride: usize,
        use_indexed: bool,
        n_kv_causal: usize,
        out_k_pack_f16_dptr: CUdeviceptr,
        out_v_t_f16_dptr: CUdeviceptr,
        batch_b: usize,
        s_pad: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
    ) -> Result<(), String> {
        if batch_b == 0 || s_pad == 0 || kv_lora_rank == 0 || kv_lora_rank % 32 != 0 {
            return Err("launch_mla_dequant_kv_pack_vt_f16 invalid dims".to_string());
        }
        let grid = (s_pad.div_ceil(16) as u32, batch_b as u32, 1);
        let block = (256, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_q8 = kv_q8_cache_dptr;
        let mut p_sc = kv_scales_f16_dptr;
        let mut p_kpe = k_pe_f16_cache_dptr;
        let mut p_bt = block_table_dptr;
        let mut p_sp = batch_sel_pos_dptr;
        let mut p_sl = batch_sel_len_dptr;
        let mut ss_i = sel_stride as i32;
        let mut idx_i = if use_indexed { 1i32 } else { 0i32 };
        let mut nk_i = n_kv_causal as i32;
        let mut p_ok = out_k_pack_f16_dptr;
        let mut p_ov = out_v_t_f16_dptr;
        let mut bb_i = batch_b as i32;
        let mut sp_i = s_pad as i32;
        let mut kvr_i = kv_lora_rank as i32;
        let mut rd_i = rope_dim as i32;
        let mut params: [*mut c_void; 15] = [
            &mut p_q8 as *mut CUdeviceptr as *mut c_void,
            &mut p_sc as *mut CUdeviceptr as *mut c_void,
            &mut p_kpe as *mut CUdeviceptr as *mut c_void,
            &mut p_bt as *mut CUdeviceptr as *mut c_void,
            &mut p_sp as *mut CUdeviceptr as *mut c_void,
            &mut p_sl as *mut CUdeviceptr as *mut c_void,
            &mut ss_i as *mut i32 as *mut c_void,
            &mut idx_i as *mut i32 as *mut c_void,
            &mut nk_i as *mut i32 as *mut c_void,
            &mut p_ok as *mut CUdeviceptr as *mut c_void,
            &mut p_ov as *mut CUdeviceptr as *mut c_void,
            &mut bb_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
            &mut kvr_i as *mut i32 as *mut c_void,
            &mut rd_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_dequant_kv_pack_vt_f16 and dims are validated above.
        unsafe {
            self.fn_mla_dequant_kv_pack_vt_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_softmax_f32_to_f16(
        &self,
        scores_f32_dptr: CUdeviceptr,
        probs_f16_dptr: CUdeviceptr,
        batch_pos_dptr: CUdeviceptr,
        batch_sel_len_dptr: CUdeviceptr,
        m_tokens: usize,
        n_head: usize,
        s_pad: usize,
        kq_scale: f32,
        use_indexed: bool,
    ) -> Result<(), String> {
        let total_rows = m_tokens.saturating_mul(n_head);
        if total_rows == 0 || s_pad == 0 {
            return Err("launch_mla_softmax_f32_to_f16 invalid dims".to_string());
        }
        let grid = (total_rows as u32, 1, 1);
        let block = (128, 1, 1);
        validate_launch_config(grid, block, 0)?;
        let mut p_s = scores_f32_dptr;
        let mut p_p = probs_f16_dptr;
        let mut p_pos = batch_pos_dptr;
        let mut p_sl = batch_sel_len_dptr;
        let mut mt_i = m_tokens as i32;
        let mut nh_i = n_head as i32;
        let mut sp_i = s_pad as i32;
        let mut kqs = kq_scale;
        let mut idx_i = if use_indexed { 1i32 } else { 0i32 };
        let mut params: [*mut c_void; 9] = [
            &mut p_s as *mut CUdeviceptr as *mut c_void,
            &mut p_p as *mut CUdeviceptr as *mut c_void,
            &mut p_pos as *mut CUdeviceptr as *mut c_void,
            &mut p_sl as *mut CUdeviceptr as *mut c_void,
            &mut mt_i as *mut i32 as *mut c_void,
            &mut nh_i as *mut i32 as *mut c_void,
            &mut sp_i as *mut i32 as *mut c_void,
            &mut kqs as *mut f32 as *mut c_void,
            &mut idx_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Kernel ABI matches k_glm53_mla_softmax_f32_to_f16 and dims are validated above.
        unsafe {
            self.fn_mla_softmax_f32_to_f16
                .launch(grid, block, 0, &self.compute_stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_mla_prefill_batch_tc(
        &self,
        q_abs_batch_dptr: CUdeviceptr,
        q_pe_batch_dptr: CUdeviceptr,
        kv_q8_cache_dptr: CUdeviceptr,
        kv_scales_f16_dptr: CUdeviceptr,
        k_pe_f16_cache_dptr: CUdeviceptr,
        block_table_dptr: CUdeviceptr,
        batch_pos_dptr: CUdeviceptr,
        batch_sel_pos_dptr: CUdeviceptr,
        batch_sel_len_dptr: CUdeviceptr,
        sel_stride: usize,
        out_latent_batch_dptr: CUdeviceptr,
        m_batch: usize,
        n_head: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        kq_scale: f32,
        use_indexed: bool,
        max_kv_len: usize,
        q_scratch_f16_dptr: CUdeviceptr,
        q_scratch_f16_bytes: usize,
        kv_scratch_dptr: CUdeviceptr,
        kv_scratch_bytes: usize,
    ) -> Result<bool, String> {
        let Some(lt) = self.cublaslt.as_ref() else {
            return Ok(false);
        };
        let qk_lat = kv_lora_rank.saturating_add(rope_dim);
        if m_batch == 0
            || n_head == 0
            || kv_lora_rank == 0
            || kv_lora_rank % 32 != 0
            || qk_lat % 8 != 0
            || max_kv_len == 0
        {
            return Ok(false);
        }
        let raw_s_pad = max_kv_len.div_ceil(8) * 8;
        let q_need = m_batch
            .saturating_mul(n_head)
            .saturating_mul(qk_lat)
            .saturating_mul(2);
        if q_need > q_scratch_f16_bytes {
            return Ok(false);
        }
        let align256 = |v: usize| (v.saturating_add(255)) & !255;

        if !use_indexed {
            let bucket_s_pad = if raw_s_pad <= 128 {
                128
            } else if raw_s_pad <= 256 {
                256
            } else if raw_s_pad <= 512 {
                512
            } else if raw_s_pad <= 1024 {
                1024
            } else if raw_s_pad <= 2048 {
                2048
            } else {
                raw_s_pad
            };
            let need_for = |sp: usize| {
                let k_b = align256(sp.saturating_mul(qk_lat).saturating_mul(2));
                let v_b = align256(kv_lora_rank.saturating_mul(sp).saturating_mul(2));
                let s_b = align256(
                    m_batch
                        .saturating_mul(n_head)
                        .saturating_mul(sp)
                        .saturating_mul(4),
                );
                let p_b = align256(
                    m_batch
                        .saturating_mul(n_head)
                        .saturating_mul(sp)
                        .saturating_mul(2),
                );
                (k_b, v_b, s_b, p_b)
            };
            let (s_pad, (k_b, v_b, s_b, p_b)) = {
                let b_sizes = need_for(bucket_s_pad);
                let b_tot = b_sizes
                    .0
                    .saturating_add(b_sizes.1)
                    .saturating_add(b_sizes.2)
                    .saturating_add(b_sizes.3);
                if b_tot <= kv_scratch_bytes {
                    (bucket_s_pad, b_sizes)
                } else {
                    (raw_s_pad, need_for(raw_s_pad))
                }
            };
            let total = k_b
                .saturating_add(v_b)
                .saturating_add(s_b)
                .saturating_add(p_b);
            if total > kv_scratch_bytes {
                return Ok(false);
            }
            let k_ptr = kv_scratch_dptr;
            let v_ptr = k_ptr + k_b as u64;
            let s_ptr = v_ptr + v_b as u64;
            let p_ptr = s_ptr + s_b as u64;
            self.launch_mla_pack_q_f16(
                q_abs_batch_dptr,
                q_pe_batch_dptr,
                q_scratch_f16_dptr,
                m_batch,
                n_head,
                kv_lora_rank,
                rope_dim,
            )?;
            self.launch_mla_dequant_kv_pack_vt_f16(
                kv_q8_cache_dptr,
                kv_scales_f16_dptr,
                k_pe_f16_cache_dptr,
                block_table_dptr,
                0,
                0,
                0,
                false,
                max_kv_len,
                k_ptr,
                v_ptr,
                1,
                s_pad,
                kv_lora_rank,
                rope_dim,
            )?;
            lt.gemm_f16_tn_f32(
                k_ptr,
                q_scratch_f16_dptr,
                s_ptr,
                m_batch.saturating_mul(n_head),
                s_pad,
                qk_lat,
                &self.compute_stream,
            )?;
            self.launch_mla_softmax_f32_to_f16(
                s_ptr,
                p_ptr,
                batch_pos_dptr,
                0,
                m_batch,
                n_head,
                s_pad,
                kq_scale,
                false,
            )?;
            lt.gemm_f16_tn_f32(
                v_ptr,
                p_ptr,
                out_latent_batch_dptr,
                m_batch.saturating_mul(n_head),
                kv_lora_rank,
                s_pad,
                &self.compute_stream,
            )?;
            return Ok(true);
        }

        let s_pad = raw_s_pad;
        let k_one = s_pad.saturating_mul(qk_lat).saturating_mul(2);
        let v_one = kv_lora_rank.saturating_mul(s_pad).saturating_mul(2);
        let s_one = n_head.saturating_mul(s_pad).saturating_mul(4);
        let p_one = n_head.saturating_mul(s_pad).saturating_mul(2);
        let per_tok = k_one
            .saturating_add(v_one)
            .saturating_add(s_one)
            .saturating_add(p_one);
        if per_tok == 0 || kv_scratch_bytes < per_tok.saturating_add(1024) {
            return Ok(false);
        }
        let b_max = ((kv_scratch_bytes - 1024) / per_tok).min(m_batch).min(16);
        if b_max == 0 {
            return Ok(false);
        }
        self.launch_mla_pack_q_f16(
            q_abs_batch_dptr,
            q_pe_batch_dptr,
            q_scratch_f16_dptr,
            m_batch,
            n_head,
            kv_lora_rank,
            rope_dim,
        )?;
        let stride_k = s_pad.saturating_mul(qk_lat) as i64;
        let stride_v = kv_lora_rank.saturating_mul(s_pad) as i64;
        let stride_q = n_head.saturating_mul(qk_lat) as i64;
        let stride_s = n_head.saturating_mul(s_pad) as i64;
        let stride_p = n_head.saturating_mul(s_pad) as i64;
        let stride_o = n_head.saturating_mul(kv_lora_rank) as i64;

        let mut b0 = 0usize;
        while b0 < m_batch {
            let cur_b = (m_batch - b0).min(b_max);
            let k_b = align256(cur_b.saturating_mul(k_one));
            let v_b = align256(cur_b.saturating_mul(v_one));
            let s_b = align256(cur_b.saturating_mul(s_one));
            let p_b = align256(cur_b.saturating_mul(p_one));
            if k_b
                .saturating_add(v_b)
                .saturating_add(s_b)
                .saturating_add(p_b)
                > kv_scratch_bytes
            {
                return Ok(false);
            }
            let k_ptr = kv_scratch_dptr;
            let v_ptr = k_ptr + k_b as u64;
            let s_ptr = v_ptr + v_b as u64;
            let p_ptr = s_ptr + s_b as u64;
            let q_sub = q_scratch_f16_dptr + (b0.saturating_mul(n_head).saturating_mul(qk_lat).saturating_mul(2)) as u64;
            let out_sub = out_latent_batch_dptr
                + (b0.saturating_mul(n_head).saturating_mul(kv_lora_rank).saturating_mul(4)) as u64;
            let sp_sub = batch_sel_pos_dptr + (b0.saturating_mul(sel_stride).saturating_mul(4)) as u64;
            let sl_sub = batch_sel_len_dptr + (b0.saturating_mul(4)) as u64;

            self.launch_mla_dequant_kv_pack_vt_f16(
                kv_q8_cache_dptr,
                kv_scales_f16_dptr,
                k_pe_f16_cache_dptr,
                block_table_dptr,
                sp_sub,
                sl_sub,
                sel_stride,
                true,
                0,
                k_ptr,
                v_ptr,
                cur_b,
                s_pad,
                kv_lora_rank,
                rope_dim,
            )?;
            lt.gemm_f16_tn_f32_batched(
                k_ptr,
                stride_k,
                q_sub,
                stride_q,
                s_ptr,
                stride_s,
                n_head,
                s_pad,
                qk_lat,
                cur_b,
                &self.compute_stream,
            )?;
            self.launch_mla_softmax_f32_to_f16(
                s_ptr,
                p_ptr,
                0,
                sl_sub,
                cur_b,
                n_head,
                s_pad,
                kq_scale,
                true,
            )?;
            lt.gemm_f16_tn_f32_batched(
                v_ptr,
                stride_v,
                p_ptr,
                stride_p,
                out_sub,
                stride_o,
                n_head,
                kv_lora_rank,
                s_pad,
                cur_b,
                &self.compute_stream,
            )?;
            b0 += cur_b;
        }
        Ok(true)
    }
}

pub struct Glm53KvPool {
    paged: PagedKvPool,
    budget: KvPageBudget,
    max_context: usize,
    n_full_indexer_layers: usize,
}

impl Glm53KvPool {
    pub fn new(
        cfg: &Glm53Config,
        kv_quant: Glm53KvQuant,
        max_context: usize,
        max_slots: usize,
    ) -> Result<Self, String> {
        if max_context == 0 || max_slots == 0 {
            return Err("Glm53KvPool requires max_context > 0 and max_slots > 0".to_string());
        }
        let total_tokens = max_context
            .checked_mul(max_slots)
            .ok_or_else(|| "Glm53KvPool total_tokens overflow".to_string())?;
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_SIZE).max(4);
        let n_kv_layers = cfg.n_layer.saturating_add(cfg.n_layer_nextn).max(1);
        let is_swa = vec![false; n_kv_layers];
        let dtype = match kv_quant {
            Glm53KvQuant::Q8_0 => KvDtype::Q8,
            Glm53KvQuant::F16 => KvDtype::Fp16,
        };
        let n_full_indexer_layers = cfg.indexer_is_full.iter().filter(|&&f| f).count();
        let paged = PagedKvPool::new(
            is_swa,
            max_context.max(KV_BLOCK_SIZE),
            dtype,
            total_blocks,
            max_slots,
        );
        let headroom = if total_blocks > 32 { 16 } else { 0 };
        let budget = KvPageBudget::new(total_blocks, headroom);
        Ok(Self {
            paged,
            budget,
            max_context,
            n_full_indexer_layers,
        })
    }

    #[inline]
    pub fn paged(&self) -> &PagedKvPool {
        &self.paged
    }

    #[inline]
    pub fn paged_mut(&mut self) -> &mut PagedKvPool {
        &mut self.paged
    }

    #[inline]
    pub fn budget(&self) -> &KvPageBudget {
        &self.budget
    }

    #[inline]
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    #[inline]
    pub fn n_full_indexer_layers(&self) -> usize {
        self.n_full_indexer_layers
    }

    pub fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        let (seq, _swa) = self.paged.allocate_seq(prompt_tokens)?;
        Ok(seq)
    }

    pub fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.paged.reserve_positions(seq, add_tokens)
    }

    pub fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.paged.rollback_seq(seq, orig_len);
    }

    pub fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.paged.commit_prefix(seq, full_tokens, &[]);
    }

    pub fn free_seq(&mut self, seq: SeqKvState) {
        self.paged.free_seq(seq);
    }
}
