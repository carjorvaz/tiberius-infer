use crate::emit::{emit_module_ptx, PtxModule};
use crate::gemv::{
    emit_fused_down_res_norm_q8_kernel, emit_fused_gate_up_swiglu_q8_kernel, emit_gemv_kernel,
    emit_horizontal_fused_gemv_kernel, emit_lora_a_proj_f16_kernel, emit_lora_b_add_f16_kernel,
    emit_lora_low_rank_add_kernel, emit_soa16_expert_select_gate_up_kernel, AvalonTailMode,
    EpilogueOp, FusedDownResNormSpec, FusedGateUpSwiGluSpec, GemvSpec, HorizontalFusedBranch,
    HorizontalFusedGemvSpec, Soa16MoeSpec,
};
use crate::isa::{LdCachePolicy, PtrKind, PtxGenError, SM75_MAX_LORA_RANK, SM75_SM_COUNT};
use crate::megakernel::{emit_persistent_megakernel, MegakernelKind, MegakernelSpec};
use crate::quant::QuantFormat;
use crate::tune::{KernelOpKind, KernelRecipe, Regime, ShapeBucket, TunedRecipe};

const RECIPE_M1_Q4K: KernelRecipe = KernelRecipe {
    warps_per_cta: 4,
    rows_per_warp: 2,
    m_tile: 1,
    unroll_k: 2,
    prefetch_stages: 2,
    vec_width: 16,
    ld_policy: LdCachePolicy::Nc,
    min_ctas_per_sm: 4,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

const RECIPE_MT_Q4K: KernelRecipe = KernelRecipe {
    warps_per_cta: 4,
    rows_per_warp: 2,
    m_tile: 4,
    unroll_k: 1,
    prefetch_stages: 2,
    vec_width: 16,
    ld_policy: LdCachePolicy::Nc,
    min_ctas_per_sm: 4,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

const RECIPE_M1_Q5K: KernelRecipe = KernelRecipe {
    warps_per_cta: 4,
    rows_per_warp: 2,
    m_tile: 1,
    unroll_k: 1,
    prefetch_stages: 1,
    vec_width: 16,
    ld_policy: LdCachePolicy::Nc,
    min_ctas_per_sm: 4,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

const RECIPE_M1_Q6K: KernelRecipe = KernelRecipe {
    warps_per_cta: 4,
    rows_per_warp: 2,
    m_tile: 1,
    unroll_k: 1,
    prefetch_stages: 1,
    vec_width: 8,
    ld_policy: LdCachePolicy::Nc,
    min_ctas_per_sm: 4,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

const RECIPE_M1_Q8_0: KernelRecipe = KernelRecipe {
    warps_per_cta: 4,
    rows_per_warp: 2,
    m_tile: 1,
    unroll_k: 1,
    prefetch_stages: 1,
    vec_width: 8,
    ld_policy: LdCachePolicy::Cs,
    min_ctas_per_sm: 4,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

const RECIPE_HFUSED_QKVG: KernelRecipe = KernelRecipe {
    warps_per_cta: 4,
    rows_per_warp: 2,
    m_tile: 4,
    unroll_k: 2,
    prefetch_stages: 2,
    vec_width: 16,
    ld_policy: LdCachePolicy::Nc,
    min_ctas_per_sm: 4,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

const RECIPE_FUSED_SWIGLU: KernelRecipe = KernelRecipe {
    warps_per_cta: 8,
    rows_per_warp: 1,
    m_tile: 4,
    unroll_k: 2,
    prefetch_stages: 2,
    vec_width: 16,
    ld_policy: LdCachePolicy::Nc,
    min_ctas_per_sm: 2,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

const RECIPE_FUSED_DOWN_NORM: KernelRecipe = KernelRecipe {
    warps_per_cta: 8,
    rows_per_warp: 1,
    m_tile: 1,
    unroll_k: 1,
    prefetch_stages: 2,
    vec_width: 16,
    ld_policy: LdCachePolicy::Nc,
    min_ctas_per_sm: 2,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

const RECIPE_SOA16_MXFP4: KernelRecipe = KernelRecipe {
    warps_per_cta: 8,
    rows_per_warp: 4,
    m_tile: 4,
    unroll_k: 1,
    prefetch_stages: 1,
    vec_width: 16,
    ld_policy: LdCachePolicy::Nc,
    min_ctas_per_sm: 3,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

const RECIPE_REG_RESIDENT_Q4K: KernelRecipe = KernelRecipe {
    warps_per_cta: 8,
    rows_per_warp: 4,
    m_tile: 8,
    unroll_k: 2,
    prefetch_stages: 2,
    vec_width: 16,
    ld_policy: LdCachePolicy::Nc,
    min_ctas_per_sm: 1,
    split_k: 1,
    ur_hoist: true,
    compact_icache: false,
};

const RECIPE_MEGAKERNEL_68: KernelRecipe = KernelRecipe {
    warps_per_cta: 4,
    rows_per_warp: 1,
    m_tile: 1,
    unroll_k: 1,
    prefetch_stages: 1,
    vec_width: 16,
    ld_policy: LdCachePolicy::Ca,
    min_ctas_per_sm: 2,
    split_k: 1,
    ur_hoist: true,
    compact_icache: true,
};

pub const TUNED_RECIPES: &[TunedRecipe] = &[
    TunedRecipe {
        op: KernelOpKind::Gemv,
        quant: QuantFormat::Q4K,
        shape: ShapeBucket::MediumD,
        regime: Regime::HighOccupancy,
        recipe: RECIPE_M1_Q4K,
        expected_r_used: 56,
        expected_ur_used: 12,
        expected_uni_pct_x100: 2800,
    },
    TunedRecipe {
        op: KernelOpKind::Gemv,
        quant: QuantFormat::Q4K,
        shape: ShapeBucket::VerifyBatch,
        regime: Regime::HighOccupancy,
        recipe: RECIPE_MT_Q4K,
        expected_r_used: 62,
        expected_ur_used: 14,
        expected_uni_pct_x100: 3000,
    },
    TunedRecipe {
        op: KernelOpKind::Gemv,
        quant: QuantFormat::Q4K,
        shape: ShapeBucket::LargeFfn,
        regime: Regime::RegisterResident,
        recipe: RECIPE_REG_RESIDENT_Q4K,
        expected_r_used: 128,
        expected_ur_used: 18,
        expected_uni_pct_x100: 3200,
    },
    TunedRecipe {
        op: KernelOpKind::Gemv,
        quant: QuantFormat::Q5K,
        shape: ShapeBucket::MediumD,
        regime: Regime::HighOccupancy,
        recipe: RECIPE_M1_Q5K,
        expected_r_used: 54,
        expected_ur_used: 12,
        expected_uni_pct_x100: 2700,
    },
    TunedRecipe {
        op: KernelOpKind::Gemv,
        quant: QuantFormat::Q6K,
        shape: ShapeBucket::MediumD,
        regime: Regime::HighOccupancy,
        recipe: RECIPE_M1_Q6K,
        expected_r_used: 52,
        expected_ur_used: 12,
        expected_uni_pct_x100: 2600,
    },
    TunedRecipe {
        op: KernelOpKind::Gemv,
        quant: QuantFormat::Q8_0,
        shape: ShapeBucket::SmallN,
        regime: Regime::HighOccupancy,
        recipe: RECIPE_M1_Q8_0,
        expected_r_used: 40,
        expected_ur_used: 10,
        expected_uni_pct_x100: 2500,
    },
    TunedRecipe {
        op: KernelOpKind::HorizontalFusedQkvGate,
        quant: QuantFormat::Q4K,
        shape: ShapeBucket::MediumD,
        regime: Regime::HighOccupancy,
        recipe: RECIPE_HFUSED_QKVG,
        expected_r_used: 60,
        expected_ur_used: 18,
        expected_uni_pct_x100: 3100,
    },
    TunedRecipe {
        op: KernelOpKind::HorizontalFusedQkvGate,
        quant: QuantFormat::Q8_0,
        shape: ShapeBucket::MediumD,
        regime: Regime::HighOccupancy,
        recipe: RECIPE_M1_Q8_0,
        expected_r_used: 44,
        expected_ur_used: 16,
        expected_uni_pct_x100: 3000,
    },
    TunedRecipe {
        op: KernelOpKind::FusedGateUpSwiGlu,
        quant: QuantFormat::Q4K,
        shape: ShapeBucket::LargeFfn,
        regime: Regime::RegisterResident,
        recipe: RECIPE_FUSED_SWIGLU,
        expected_r_used: 64,
        expected_ur_used: 14,
        expected_uni_pct_x100: 2900,
    },
    TunedRecipe {
        op: KernelOpKind::FusedDownResNorm,
        quant: QuantFormat::Q4K,
        shape: ShapeBucket::LargeFfn,
        regime: Regime::RegisterResident,
        recipe: RECIPE_FUSED_DOWN_NORM,
        expected_r_used: 64,
        expected_ur_used: 14,
        expected_uni_pct_x100: 2800,
    },
    TunedRecipe {
        op: KernelOpKind::Soa16MoeUp,
        quant: QuantFormat::Mxfp4,
        shape: ShapeBucket::VerifyBatch,
        regime: Regime::HighOccupancy,
        recipe: RECIPE_SOA16_MXFP4,
        expected_r_used: 60,
        expected_ur_used: 16,
        expected_uni_pct_x100: 3100,
    },
    TunedRecipe {
        op: KernelOpKind::PersistentMegakernel,
        quant: QuantFormat::Q4K,
        shape: ShapeBucket::SmallN,
        regime: Regime::RegisterResident,
        recipe: RECIPE_MEGAKERNEL_68,
        expected_r_used: 44,
        expected_ur_used: 12,
        expected_uni_pct_x100: 3400,
    },
];

pub fn lookup_tuned_recipe(
    op: KernelOpKind,
    quant: QuantFormat,
    shape: ShapeBucket,
) -> Option<&'static TunedRecipe> {
    TUNED_RECIPES
        .iter()
        .find(|t| t.op == op && t.quant == quant && t.shape == shape)
}

pub fn default_recipe_for(
    op: KernelOpKind,
    quant: QuantFormat,
    shape: ShapeBucket,
) -> KernelRecipe {
    if let Some(found) = lookup_tuned_recipe(op, quant, shape) {
        return found.recipe;
    }
    match op {
        KernelOpKind::Gemv => match quant {
            QuantFormat::Q4K => RECIPE_M1_Q4K,
            QuantFormat::Q5K => RECIPE_M1_Q5K,
            QuantFormat::Q6K => RECIPE_M1_Q6K,
            QuantFormat::Q8_0 | QuantFormat::Iq2Xxs | QuantFormat::Iq1M => RECIPE_M1_Q8_0,
            QuantFormat::Mxfp4 | QuantFormat::Bf16 => RECIPE_M1_Q5K,
        },
        KernelOpKind::HorizontalFusedQkvGate => RECIPE_HFUSED_QKVG,
        KernelOpKind::FusedGateUpSwiGlu => RECIPE_FUSED_SWIGLU,
        KernelOpKind::FusedDownResNorm => RECIPE_FUSED_DOWN_NORM,
        KernelOpKind::Soa16MoeUp => RECIPE_SOA16_MXFP4,
        KernelOpKind::PersistentMegakernel => RECIPE_MEGAKERNEL_68,
    }
}

pub fn emit_muse_builtin_module() -> Result<PtxModule, PtxGenError> {
    let mut m = PtxModule::new("ti_ptxgen_muse")?;
    m.add_kernel(emit_gemv_kernel(&GemvSpec {
        name: "k_ptxgen_gemv_q4_k_q8_1_m1".to_string(),
        quant: QuantFormat::Q4K,
        recipe: RECIPE_M1_Q4K,
        epilogue: EpilogueOp::StoreF32,
        ptr_kind: PtrKind::DeviceVram,
        fixed_k_tile_reduce: true,
        avalon_tail: AvalonTailMode::None,
    })?)?;
    m.add_kernel(emit_gemv_kernel(&GemvSpec {
        name: "k_ptxgen_gemv_q4_k_q8_1_mt".to_string(),
        quant: QuantFormat::Q4K,
        recipe: RECIPE_MT_Q4K,
        epilogue: EpilogueOp::StoreF32,
        ptr_kind: PtrKind::DeviceVram,
        fixed_k_tile_reduce: true,
        avalon_tail: AvalonTailMode::None,
    })?)?;
    m.add_kernel(emit_gemv_kernel(&GemvSpec {
        name: "k_ptxgen_gemv_q4_k_resadd_m1".to_string(),
        quant: QuantFormat::Q4K,
        recipe: RECIPE_M1_Q4K,
        epilogue: EpilogueOp::ResAddF32,
        ptr_kind: PtrKind::DeviceVram,
        fixed_k_tile_reduce: true,
        avalon_tail: AvalonTailMode::None,
    })?)?;
    m.add_kernel(emit_gemv_kernel(&GemvSpec {
        name: "k_ptxgen_gemv_q5_k_q8_1_m1".to_string(),
        quant: QuantFormat::Q5K,
        recipe: RECIPE_M1_Q5K,
        epilogue: EpilogueOp::StoreF32,
        ptr_kind: PtrKind::DeviceVram,
        fixed_k_tile_reduce: true,
        avalon_tail: AvalonTailMode::None,
    })?)?;
    m.add_kernel(emit_gemv_kernel(&GemvSpec {
        name: "k_ptxgen_gemv_q6_k_q8_1_m1".to_string(),
        quant: QuantFormat::Q6K,
        recipe: RECIPE_M1_Q6K,
        epilogue: EpilogueOp::StoreF32,
        ptr_kind: PtrKind::DeviceVram,
        fixed_k_tile_reduce: true,
        avalon_tail: AvalonTailMode::None,
    })?)?;
    m.add_kernel(emit_gemv_kernel(&GemvSpec {
        name: "k_ptxgen_gemv_q8_0_q8_1_m1".to_string(),
        quant: QuantFormat::Q8_0,
        recipe: RECIPE_M1_Q8_0,
        epilogue: EpilogueOp::StoreF32,
        ptr_kind: PtrKind::DeviceVram,
        fixed_k_tile_reduce: true,
        avalon_tail: AvalonTailMode::None,
    })?)?;
    m.add_kernel(emit_horizontal_fused_gemv_kernel(
        &HorizontalFusedGemvSpec {
            name: "k_ptxgen_muse_hfused_qkvg_q4_k".to_string(),
            fuse_rmsnorm_q8: false,
            branches: vec![
                HorizontalFusedBranch {
                    name: "q".to_string(),
                    quant: QuantFormat::Q4K,
                },
                HorizontalFusedBranch {
                    name: "k".to_string(),
                    quant: QuantFormat::Q4K,
                },
                HorizontalFusedBranch {
                    name: "v".to_string(),
                    quant: QuantFormat::Q4K,
                },
                HorizontalFusedBranch {
                    name: "g".to_string(),
                    quant: QuantFormat::Q4K,
                },
            ],
            recipe: RECIPE_HFUSED_QKVG,
            lora_rank: Some(SM75_MAX_LORA_RANK),
        },
    )?)?;
    m.add_kernel(emit_fused_gate_up_swiglu_q8_kernel(
        &FusedGateUpSwiGluSpec {
            name: "k_ptxgen_muse_gate_up_swiglu_q8_q4_k".to_string(),
            quant: QuantFormat::Q4K,
            recipe: RECIPE_FUSED_SWIGLU,
            swiglu_limit: None,
        },
    )?)?;
    m.add_kernel(emit_fused_down_res_norm_q8_kernel(&FusedDownResNormSpec {
        name: "k_ptxgen_muse_down_res_norm_q8_q4_k".to_string(),
        quant: QuantFormat::Q4K,
        recipe: RECIPE_FUSED_DOWN_NORM,
        lora_rank: Some(SM75_MAX_LORA_RANK),
    })?)?;
    m.add_kernel(emit_lora_low_rank_add_kernel(
        "k_ptxgen_lora_low_rank_add_f16_r32",
        SM75_MAX_LORA_RANK,
        RECIPE_M1_Q8_0,
    )?)?;
    m.add_kernel(emit_lora_a_proj_f16_kernel(
        "k_ptxgen_lora_a_proj_f16_r32",
        SM75_MAX_LORA_RANK,
        RECIPE_M1_Q8_0,
    )?)?;
    m.add_kernel(emit_lora_b_add_f16_kernel(
        "k_ptxgen_lora_b_add_f16_r32",
        SM75_MAX_LORA_RANK,
        RECIPE_M1_Q8_0,
    )?)?;
    m.add_kernel(emit_persistent_megakernel(&MegakernelSpec {
        name: "k_ptxgen_dflash2_persistent".to_string(),
        kind: MegakernelKind::DFlash2,
        n_layers: 5,
        n_persistent_ctas: SM75_SM_COUNT,
        quant: QuantFormat::Q4K,
        recipe: RECIPE_MEGAKERNEL_68,
        use_tile_handshakes: true,
        has_ring_credits: true,
    })?)?;
    Ok(m)
}

pub fn emit_nemochonk_builtin_module() -> Result<PtxModule, PtxGenError> {
    let mut m = PtxModule::new("ti_ptxgen_nemochonk")?;
    m.add_kernel(emit_soa16_expert_select_gate_up_kernel(&Soa16MoeSpec {
        name: "k_ptxgen_nc_moe_mxfp4_soa16_up_relu2_q8".to_string(),
        quant: QuantFormat::Mxfp4,
        recipe: RECIPE_SOA16_MXFP4,
        epilogue: EpilogueOp::Relu2TanhQ8 { clamp: 16.0 },
        avalon_tail: AvalonTailMode::DualLoopPredicatedContinue,
    })?)?;
    m.add_kernel(emit_gemv_kernel(&GemvSpec {
        name: "k_ptxgen_gemv_mxfp4_q8_1_m1".to_string(),
        quant: QuantFormat::Mxfp4,
        recipe: RECIPE_M1_Q5K,
        epilogue: EpilogueOp::StoreF32,
        ptr_kind: PtrKind::DeviceVram,
        fixed_k_tile_reduce: true,
        avalon_tail: AvalonTailMode::None,
    })?)?;
    m.add_kernel(emit_persistent_megakernel(&MegakernelSpec {
        name: "k_ptxgen_mtp3_persistent".to_string(),
        kind: MegakernelKind::Mtp3,
        n_layers: 3,
        n_persistent_ctas: SM75_SM_COUNT,
        quant: QuantFormat::Mxfp4,
        recipe: RECIPE_MEGAKERNEL_68,
        use_tile_handshakes: true,
        has_ring_credits: true,
    })?)?;
    Ok(m)
}

pub fn emit_hy4_builtin_module() -> Result<PtxModule, PtxGenError> {
    let mut m = PtxModule::new("ti_ptxgen_hy4")?;
    m.add_kernel(emit_fused_gate_up_swiglu_q8_kernel(
        &FusedGateUpSwiGluSpec {
            name: "k_ptxgen_hy4_moe_q5_k_soa16_swiglu10_q8".to_string(),
            quant: QuantFormat::Q5K,
            recipe: RECIPE_FUSED_SWIGLU,
            swiglu_limit: Some(10.0),
        },
    )?)?;
    m.add_kernel(emit_fused_gate_up_swiglu_q8_kernel(
        &FusedGateUpSwiGluSpec {
            name: "k_ptxgen_hy4_moe_q6_k_soa16_swiglu10_q8".to_string(),
            quant: QuantFormat::Q6K,
            recipe: RECIPE_FUSED_SWIGLU,
            swiglu_limit: Some(10.0),
        },
    )?)?;
    m.add_kernel(emit_persistent_megakernel(&MegakernelSpec {
        name: "k_ptxgen_dfly21_persistent".to_string(),
        kind: MegakernelKind::DFly21,
        n_layers: 5,
        n_persistent_ctas: SM75_SM_COUNT,
        quant: QuantFormat::Q5K,
        recipe: RECIPE_MEGAKERNEL_68,
        use_tile_handshakes: true,
        has_ring_credits: true,
    })?)?;
    Ok(m)
}

pub fn emit_dsv41_builtin_module() -> Result<PtxModule, PtxGenError> {
    let mut m = PtxModule::new("ti_ptxgen_dsv41")?;
    m.add_kernel(emit_horizontal_fused_gemv_kernel(
        &HorizontalFusedGemvSpec {
            name: "k_ptxgen_dsv41_hfused_mla_q8_0".to_string(),
            fuse_rmsnorm_q8: false,
            branches: vec![
                HorizontalFusedBranch {
                    name: "qa".to_string(),
                    quant: QuantFormat::Q8_0,
                },
                HorizontalFusedBranch {
                    name: "kva".to_string(),
                    quant: QuantFormat::Q8_0,
                },
                HorizontalFusedBranch {
                    name: "ki".to_string(),
                    quant: QuantFormat::Q8_0,
                },
                HorizontalFusedBranch {
                    name: "is".to_string(),
                    quant: QuantFormat::Q8_0,
                },
            ],
            recipe: RECIPE_M1_Q8_0,
            lora_rank: None,
        },
    )?)?;
    m.add_kernel(emit_gemv_kernel(&GemvSpec {
        name: "k_ptxgen_dsv41_moe_iq2_xxs_soa16".to_string(),
        quant: QuantFormat::Iq2Xxs,
        recipe: RECIPE_M1_Q8_0,
        epilogue: EpilogueOp::StoreF32,
        ptr_kind: PtrKind::DeviceVram,
        fixed_k_tile_reduce: true,
        avalon_tail: AvalonTailMode::DualLoopPredicatedContinue,
    })?)?;
    Ok(m)
}

pub fn all_builtin_modules() -> Result<Vec<PtxModule>, PtxGenError> {
    Ok(vec![
        emit_muse_builtin_module()?,
        emit_nemochonk_builtin_module()?,
        emit_hy4_builtin_module()?,
        emit_dsv41_builtin_module()?,
    ])
}

pub fn dump_all_builtin_ptx() -> Result<Vec<(String, String)>, PtxGenError> {
    let modules = all_builtin_modules()?;
    let mut out = Vec::with_capacity(modules.len());
    for module in &modules {
        let ptx = emit_module_ptx(module)?;
        out.push((module.name.clone(), ptx));
    }
    Ok(out)
}
