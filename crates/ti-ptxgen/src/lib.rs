#![forbid(unsafe_code)]

pub mod emit;
pub mod gemv;
pub mod isa;
pub mod megakernel;
pub mod quant;
pub mod smem;
pub mod tune;
pub mod tuned_sm75;

pub use emit::{
    emit_module_ptx, emit_module_ptx_bounded, emit_module_ptx_nul, validate_kernel, PtxKernel,
    PtxKernelBuilder, PtxModule,
};
pub use gemv::{
    emit_fused_down_res_norm_q8_kernel, emit_fused_gate_up_swiglu_q8_kernel, emit_gemv_kernel,
    emit_horizontal_fused_gemv_kernel, emit_lora_a_proj_f16_kernel, emit_lora_b_add_f16_kernel,
    emit_lora_low_rank_add_kernel, emit_soa16_expert_select_gate_up_kernel, validate_epilogue,
    AvalonTailMode, EpilogueOp, FusedDownResNormSpec, FusedGateUpSwiGluSpec, GemvSpec,
    HorizontalFusedBranch, HorizontalFusedGemvSpec, Soa16MoeSpec, LORA_2STAGE_M_TILE,
};
pub use isa::{
    is_valid_ptx_ident, AddrSpace, CmpOp, LaunchBounds, LdCachePolicy, MemOrder, MemScope, Pred,
    PredGuard, PtrKind, PtxGenError, PtxOp, PtxParam, PtxType, Reg16, Reg32, Reg64, RegF32,
    ShflMode, SpecialReg, UniformReg32, UniformReg64, BLOCK_Q8_1_BYTES, DEFAULT_MAX_PTX_BYTES,
    PTX_ADDRESS_SIZE, PTX_TARGET_STR, PTX_VERSION_STR, SM75_MAX_LORA_RANK,
    SM75_MAX_THREADS_PER_CTA, SM75_SMEM_CAP_BYTES, SM75_SM_COUNT,
};
pub use megakernel::{
    emit_persistent_megakernel, validate_megakernel_ordering, MegakernelKind, MegakernelSpec,
};
pub use quant::{
    iq2_xxs_apply_signs_lop3, iq2_xxs_apply_signs_scalar, lop3_b32, mxfp4_nibbles4_to_i8x4_lop3,
    mxfp4_nibbles4_to_i8x4_scalar, prmt_b32, q4_k_nibbles_to_u8x4_lop3,
    q4_k_nibbles_to_u8x4_scalar, q4_k_scale_min_lop3, q4_k_scale_min_scalar,
    q5_k_combine_bit4_lop3, q5_k_combine_bit4_scalar, q6_k_combine_6bit_lop3,
    q6_k_combine_6bit_scalar, QuantFormat, LOP3_IMM_A_AND_B_OR_C, LOP3_IMM_A_AND_B_XOR_C,
    LOP3_IMM_A_OR_B_AND_C, LOP3_IMM_A_XOR_C_AND_B, LOP3_IMM_MUX_A_OR_B_BY_C,
};
pub use smem::{SmemAlloc, SmemArena, SmemSym};
pub use tune::{
    emit_recipe_module, enumerate_recipes, select_pareto_shortlist, validate_recipe, KernelOpKind,
    KernelRecipe, Regime, SassMetrics, ShapeBucket, TunedRecipe,
};
pub use tuned_sm75::{
    all_builtin_modules, default_recipe_for, dump_all_builtin_ptx, emit_dsv41_builtin_module,
    emit_hy4_builtin_module, emit_muse_builtin_module, emit_nemochonk_builtin_module,
    lookup_tuned_recipe, TUNED_RECIPES,
};
