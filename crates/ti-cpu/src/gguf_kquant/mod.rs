pub mod arena;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512_r4;
pub mod formats;
pub mod r4;

pub use crate::prefetch::{
    active_cpu_prefetch_mode, cpu_prefetch_mode_from_env, parse_cpu_prefetch_mode,
    set_cpu_prefetch_mode_override, CpuPrefetchMode, CPU_PREFETCH_AUTO_T0_MIN_M,
    TI_CPU_PREFETCH_MODE_ENV,
};
pub use arena::{
    plan_kquant_hugetlb_1g_bytes, ZoneAKQuantArena, ZoneASlot, DEFAULT_ZONE_A_CAP_BYTES,
    HUGETLB_1G_MAX_WASTE_BYTES, HUGE_PAGE_1GIB,
};
pub use formats::{
    bf16_to_f32, dequantize_row_any, dequantize_row_bf16, dequantize_row_f16, dequantize_row_f32,
    dequantize_row_f8_e4m3, dequantize_row_iq4_nl, dequantize_row_iq4_xs, dequantize_row_mxfp4,
    dequantize_row_q2_k, dequantize_row_q3_k, dequantize_row_q4_0, dequantize_row_q4_k,
    dequantize_row_q5_k, dequantize_row_q6_k, dequantize_row_q8_0, dot_iq4_xs_q8_k_scalar,
    dot_mxfp4_q8_0_scalar, dot_q2_k_q8_k_scalar, dot_q3_k_q8_k_scalar, dot_q4_k_q8_k_scalar,
    dot_q5_k_q8_k_scalar, dot_q6_k_q8_k_scalar, dot_q8_0_q8_0_scalar, dot_row_any_f32,
    e8m0_to_fp32_half, f16_to_f32, f32_to_bf16, f32_to_f16, fmadd_scaled_f32_inplace,
    get_scale_min_k4, matmul_row_major_f32, quantize_row_q4_0_gguf, quantize_row_q8_0_act,
    quantize_row_q8_0_act_scalar, quantize_row_q8_0_gguf, quantize_row_q8_k,
    quantize_row_q8_k_scalar, swiglu_limit_inplace, swiglu_unclamped_inplace, unpack_q3_k_scales,
    BlockQ8K, BlockQ8_0Act, BLOCK_IQ4_NL_BYTES, BLOCK_IQ4_XS_BYTES, BLOCK_MXFP4_BYTES,
    BLOCK_Q2_K_BYTES, BLOCK_Q3_K_BYTES, BLOCK_Q4_0_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES,
    BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, HY4_ROUTED_SWIGLU_LIMIT, KVALUES_IQ4NL,
    KVALUES_IQ4NL_BIASED_U8, KVALUES_MXFP4_X2, KVALUES_MXFP4_X2_BIASED_U8, QK_IQ4_NL, QK_K,
    QK_MXFP4, QK_Q4_0, QK_Q8_0, R4_GROUP,
};
pub use r4::{
    eval_kquant_moe_batch_r4, eval_kquant_moe_batch_r4_with_scratch,
    eval_kquant_moe_batch_r4_workers, matmul_kquant_r4_f32, matmul_kquant_r4_q8_k,
    matmul_kquant_r4_q8_k_m4, matmul_kquant_r4_q8_k_scalar, matmul_mxfp4_r4_act,
    matmul_mxfp4_r4_act_scalar, matmul_q8_0_r4_act, matmul_q8_0_r4_act_scalar, r4_matrix_bytes,
    r4_n_groups, repack_kquant_batch_into_arena, repack_kquant_to_r4_bytes,
    repack_kquant_to_r4_bytes_parallel, repack_kquant_to_r4_vec, BlockIq4XsR4, BlockMxfp4R4,
    BlockQ2KR4, BlockQ3KR4, BlockQ4KR4, BlockQ5KR4, BlockQ6KR4, BlockQ8_0R4, KQuantExpertR4View,
    KQuantMoeScratch, KQuantR4Type, KQuantRepackJob, BLOCK_IQ4_XS_R4_BYTES, BLOCK_MXFP4_R4_BYTES,
    BLOCK_Q2_K_R4_BYTES, BLOCK_Q3_K_R4_BYTES, BLOCK_Q4_K_R4_BYTES, BLOCK_Q5_K_R4_BYTES,
    BLOCK_Q6_K_R4_BYTES, BLOCK_Q8_0_R4_BYTES, R4_REGISTER_M_TILE,
};
