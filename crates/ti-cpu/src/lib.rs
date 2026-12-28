#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(target_arch = "x86_64")]
pub mod avx512_sk;

pub mod gguf_kquant;
pub mod moe_pool;
pub mod prefetch;
pub mod q8_0_r16;
pub mod q8_act;
pub mod signal;
pub mod sk_formats;
pub mod worker_pool;

pub use gguf_kquant::{
    dequantize_row_mxfp4, dot_mxfp4_q8_0_scalar, e8m0_to_fp32_half, matmul_kquant_r4_q8_k_m4,
    matmul_mxfp4_r4_act, matmul_mxfp4_r4_act_scalar, BlockMxfp4R4, KQuantR4Type, BLOCK_MXFP4_BYTES,
    BLOCK_MXFP4_R4_BYTES, KVALUES_MXFP4_X2, KVALUES_MXFP4_X2_BIASED_U8, QK_MXFP4,
    R4_REGISTER_M_TILE,
};
pub use prefetch::{
    active_cpu_prefetch_mode, cpu_prefetch_mode_from_env, parse_cpu_prefetch_mode,
    set_cpu_prefetch_mode_override, CpuPrefetchMode, CPU_PREFETCH_AUTO_T0_MIN_M,
    TI_CPU_PREFETCH_MODE_ENV,
};
pub use signal::{install_shutdown_handler, shutdown_requested};

pub use worker_pool::{
    online_cpu_count, pin_to_core, IdlePollHooks, PinnedWorkerPool, SpinBarrier, WorkerPoolConfig,
    WorkerPoolRef, DEFAULT_SPIN_US, MAX_SPIN_US,
};

pub use moe_pool::{
    active_cpu_moe_isa, build_pinned_cpu_mask, cpu_mask_contains, current_cpu_in_mask,
    detect_logical_cpus_ordered, detect_physical_cores, effective_cpu_candidates,
    expert_forward_f64_oracle, expert_forward_f64_oracle_layout, has_cascadelake_vnni,
    order_logical_cpus, parse_arena_layout_env, parse_arena_layout_env_var, parse_cpu_list,
    partition_physical_and_smt,
    pin_current_thread_to_free_physical_core, prefer_isolated_first, quantize_act_row,
    quantize_dyn_act_row, repack_expert_body_row_to_r4_inplace,
    restore_pre_pin_affinity_for_helper_thread, rows_gemm_dispatch, rows_gemm_dispatch_layout,
    rows_gemm_dyn_dispatch, select_free_physical_core_for_control, CpuMoeIsa, ExpertMeta,
    Hy4ExpertArena, MoePool, HY4_E, HY4_TOPK,
};
pub use q8_0_r16::{
    q8_0_r16_gemm_strip, q8_0_r16_gemm_strip_scalar, BlockQ8_0R16, R16ActBlock, R16_MAX_Y_BATCH,
    R16_QK, R16_QUADS, R16_ROWS,
};
pub use q8_act::{
    fwht64_f32, quantize_q8_1_g64, quantize_q8_1_g64_scalar, residual_blocks_q8_1, ActPtrs,
    ActRow, ActSb, ActSbLo, BlockQ8_1G64, DynActRow, ACT_SB_HI_STRIDE, ACT_SB_LO_STRIDE,
    ACT_SB_XD_OFF, ACT_SB_XDB_OFF, ACT_SB_XJ_OFF, ACT_SB_XJB_OFF, ACT_SB_XS4_OFF, HY4_D, HY4_NB,
};
pub use sk_formats::{
    dequant_sk_r4_row, dequant_sk_row, dot_sk_f64_oracle, dot_sk_q8_1_row_scalar,
    dot_sk_r4_f64_oracle, dot_sk_r4_q8_1_row_scalar, extract_sk_r4_quad_row, extract_sk_r4_row,
    fp16_to_fp32, fp32_to_fp16_bits, repack_sk_matrix_r4_to_row_inplace,
    repack_sk_matrix_row_to_r4_inplace, repack_sk_quad_r4_to_row, repack_sk_quad_row_to_r4,
    repack_sk_r4_to_row, repack_sk_row_to_r4, round_f16, ExpertArenaLayout, SkCode,
};
