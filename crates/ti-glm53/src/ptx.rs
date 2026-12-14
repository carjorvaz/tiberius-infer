pub use ti_cuda::ptx::audit_ptx_sm75;

pub const GLM53_CUDA_SRC: &str = include_str!("../kernels/glm53_sm75.cu");
pub const GLM53_MAX_CTA_SMEM_BYTES: u32 = 8192;

pub const GLM53_EXL3_CUDA_SRC: &str = include_str!("../kernels/glm53_exl3_sm75.cu");
pub const GLM53_EXL3_MAX_CTA_SMEM_BYTES: u32 = 8192;

pub const GLM53_K_RMSNORM_F32: &str = "k_glm53_rmsnorm_f32";
pub const GLM53_K_LAYERNORM_F32: &str = "k_glm53_layernorm_f32";
pub const GLM53_K_SWIGLU_CLAMP_F32: &str = "k_glm53_swiglu_clamp_f32";
pub const GLM53_K_INDEXER_SCORE_F32: &str = "k_glm53_indexer_score_f32";
pub const GLM53_K_MLA_ROPE_INTERLEAVED_F32: &str = "k_glm53_mla_rope_interleaved_f32";
pub const GLM53_K_MLA_ABSORBED_DECODE_F32: &str = "k_glm53_mla_absorbed_decode_f32";
pub const GLM53_K_VEC_ADD_F32: &str = "k_glm53_vec_add_f32";
pub const GLM53_K_VEC_SCALE_ADD_F32: &str = "k_glm53_vec_scale_add_f32";
pub const GLM53_K_VCACHE_SWIGLU_SCATTER: &str = "k_glm53_vcache_swiglu_scatter";
pub const GLM53_K_ROUTER_SIGMOID_BIAS_TOPK: &str = "k_glm53_router_sigmoid_bias_topk";
pub const GLM53_K_EXTRACT_Q_PE_F32: &str = "k_glm53_extract_q_pe_f32";
pub const GLM53_K_MLA_KV_Q8_STORE: &str = "k_glm53_mla_kv_q8_store";
pub const GLM53_K_MLA_KV_Q8_DEQUANT_BATCH: &str = "k_glm53_mla_kv_q8_dequant_batch";
pub const GLM53_K_MLA_Q8_ATTN_DECODE: &str = "k_glm53_mla_q8_attn_decode";
pub const GLM53_K_MLA_EXPANDED_ATTN_DECODE: &str = "k_glm53_mla_expanded_attn_decode";
pub const GLM53_K_INTERLEAVE_KV_SPLIT_F32: &str = "k_glm53_interleave_kv_split_f32";
pub const GLM53_K_MLA_KV_Q8_F16KPE_STORE: &str = "k_glm53_mla_kv_q8_f16kpe_store";
pub const GLM53_K_IDX_K_Q8_STORE: &str = "k_glm53_idx_k_q8_store";
pub const GLM53_K_INDEXER_SCORE_Q8: &str = "k_glm53_indexer_score_q8";
pub const GLM53_K_MLA_Q8_F16KPE_ATTN_DECODE: &str = "k_glm53_mla_q8_f16kpe_attn_decode";
pub const GLM53_K_MLA_ABSORB_Q_F16: &str = "k_glm53_mla_absorb_q_f16";
pub const GLM53_K_MLA_PROJECT_V_F16: &str = "k_glm53_mla_project_v_f16";
pub const GLM53_K_RMSNORM_BATCH_F32: &str = "k_glm53_rmsnorm_batch_f32";
pub const GLM53_K_LAYERNORM_BATCH_F32: &str = "k_glm53_layernorm_batch_f32";
pub const GLM53_K_ROUTER_SIGMOID_BIAS_TOPK_BATCH: &str = "k_glm53_router_sigmoid_bias_topk_batch";
pub const GLM53_K_INDEXER_SCORE_Q8_PAGED_BATCH: &str = "k_glm53_indexer_score_q8_paged_batch";
pub const GLM53_K_INDEXER_SCORE_F32_PAGED_BATCH: &str = "k_glm53_indexer_score_f32_paged_batch";
pub const GLM53_K_GATHER_ROWS_F32: &str = "k_glm53_gather_rows_f32";
pub const GLM53_K_SCATTER_WEIGHTED_ADD_F32: &str = "k_glm53_scatter_weighted_add_f32";
pub const GLM53_K_MLA_PREP_KV_STORE_Q8_BATCH: &str = "k_glm53_mla_prep_kv_store_q8_batch";
pub const GLM53_K_MLA_EXTRACT_ROPE_Q_PE_BATCH: &str = "k_glm53_mla_extract_rope_q_pe_batch";
pub const GLM53_K_IDX_ROPE_STORE_Q8_BATCH: &str = "k_glm53_idx_rope_store_q8_batch";
pub const GLM53_K_MLA_ABSORB_Q_F16_BATCH: &str = "k_glm53_mla_absorb_q_f16_batch";
pub const GLM53_K_MLA_PREFILL_BATCH_F32: &str = "k_glm53_mla_prefill_batch_f32";
pub const GLM53_K_MLA_PROJECT_V_F16_BATCH: &str = "k_glm53_mla_project_v_f16_batch";
pub const GLM53_K_MLA_ABSORB_Q_INT8_G64_BATCH: &str = "k_glm53_mla_absorb_q_int8_g64_batch";
pub const GLM53_K_MLA_ABSORB_Q_FP8_B128_BATCH: &str = "k_glm53_mla_absorb_q_fp8_b128_batch";
pub const GLM53_K_MLA_ABSORB_Q_BF16_BATCH: &str = "k_glm53_mla_absorb_q_bf16_batch";
pub const GLM53_K_MLA_PROJECT_V_INT8_G64_BATCH: &str = "k_glm53_mla_project_v_int8_g64_batch";
pub const GLM53_K_MLA_PROJECT_V_FP8_B128_BATCH: &str = "k_glm53_mla_project_v_fp8_b128_batch";
pub const GLM53_K_MLA_PROJECT_V_BF16_BATCH: &str = "k_glm53_mla_project_v_bf16_batch";
pub const GLM53_K_MLA_Q8_SPLITK_F32: &str = "k_glm53_mla_q8_splitk_f32";
pub const GLM53_K_MLA_Q8_SPLITK_COMBINE_F32: &str = "k_glm53_mla_q8_splitk_combine_f32";
pub const GLM53_K_VEC_ADD2_F32: &str = "k_glm53_vec_add2_f32";

pub const GLM53_EXL3_K_MUL1_GEMV_M1: &str = "k_exl3_mul1_gemv_m1";
pub const GLM53_EXL3_K_MUL1_GEMV_BATCH: &str = "k_exl3_mul1_gemv_batch";
pub const GLM53_EXL3_K_MUL1F16_K6_GEMV_M1: &str = "k_exl3_mul1f16_k6_gemv_m1";
pub const GLM53_EXL3_K_MUL1F16_K6_GEMV_M1_SPLITK: &str = "k_exl3_mul1f16_k6_gemv_m1_splitk";
pub const GLM53_EXL3_K_MUL1F16_K6_GEMV_BATCH: &str = "k_exl3_mul1f16_k6_gemv_batch";
pub const GLM53_EXL3_K_MUL1F16_K6_RECONSTRUCT_F16_NK: &str = "k_exl3_mul1f16_k6_reconstruct_f16_nk";
pub const GLM53_EXL3_K_FWHT128_ADD_F32: &str = "k_fwht128_add_f32";
pub const GLM53_EXL3_K_INT8_G64_GEMV_SMALL_N: &str = "k_int8_g64_gemv_small_n";
pub const GLM53_EXL3_K_MXFP8_G32_GEMV_SMALL_N: &str = "k_mxfp8_g32_gemv_small_n";
pub const GLM53_EXL3_K_BF16_GEMV_M1_SMALL_N: &str = "k_bf16_gemv_m1_small_n";
pub const GLM53_EXL3_K_UNIT128_MIXED_GEMV_M1: &str = "k_exl3_unit128_mixed_gemv_m1";
pub const GLM53_EXL3_K_UNIT128_MIXED_GEMV_BATCH: &str = "k_exl3_unit128_mixed_gemv_batch";
pub const GLM53_EXL3_K_UNIT128_MIXED_RECONSTRUCT_F16_NK_GROUPED: &str =
    "k_exl3_unit128_mixed_reconstruct_f16_nk_grouped";
pub const GLM53_EXL3_K_RECONSTRUCT_F16: &str = "k_exl3_reconstruct_f16";
pub const GLM53_EXL3_K_RECONSTRUCT_F16_NK: &str = "k_exl3_reconstruct_f16_nk";
pub const GLM53_EXL3_K_FWHT128_F32: &str = "k_fwht128_f32";
pub const GLM53_EXL3_K_FWHT128_MULTI_SUH_F32: &str = "k_fwht128_multi_suh_f32";
pub const GLM53_EXL3_K_FWHT128_SCATTER_UNITS_F32: &str = "k_fwht128_scatter_units_f32";
pub const GLM53_EXL3_K_FP8_E4M3_B128_GEMV: &str = "k_fp8_e4m3_b128_gemv";
pub const GLM53_EXL3_K_INT8_G64_GEMV: &str = "k_int8_g64_gemv";
pub const GLM53_EXL3_K_MXFP8_G32_GEMV: &str = "k_mxfp8_g32_gemv";
pub const GLM53_EXL3_K_BF16_GEMV_M1: &str = "k_bf16_gemv_m1";
pub const GLM53_EXL3_K_BF16_GEMV_BATCH: &str = "k_bf16_gemv_batch";
pub const GLM53_EXL3_K_F32_GEMV_M1: &str = "k_f32_gemv_m1";
pub const GLM53_EXL3_K_F16_GEMV_M1: &str = "k_f16_gemv_m1";
pub const GLM53_EXL3_K_FP8_E4M3_B128_RECONSTRUCT_F16: &str = "k_fp8_e4m3_b128_reconstruct_f16";
pub const GLM53_EXL3_K_INT8_G64_RECONSTRUCT_F16: &str = "k_int8_g64_reconstruct_f16";
pub const GLM53_EXL3_K_MXFP8_G32_RECONSTRUCT_F16: &str = "k_mxfp8_g32_reconstruct_f16";
pub const GLM53_EXL3_K_BF16_TO_F16_RECONSTRUCT: &str = "k_bf16_to_f16_reconstruct";
pub const GLM53_EXL3_K_F32_TO_F16_CONVERT: &str = "k_f32_to_f16_convert";

pub fn load_or_compile_glm53_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_GLM53_PTX_PATH",
        stem: "glm53_sm75",
        cache_prefix: "ti-glm53-ptx",
        src: GLM53_CUDA_SRC,
    })
}

pub fn load_or_compile_glm53_exl3_ptx() -> Result<Vec<u8>, String> {
    ti_cuda::ptx::load_or_compile_embedded_ptx(&ti_cuda::ptx::EmbeddedPtxSpec {
        env_override: "TI_GLM53_EXL3_PTX_PATH",
        stem: "glm53_exl3_sm75",
        cache_prefix: "ti-glm53-exl3-ptx",
        src: GLM53_EXL3_CUDA_SRC,
    })
}
