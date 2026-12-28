use crate::emit::PtxModule;
use crate::gemv::{
    emit_fused_down_res_norm_q8_kernel, emit_fused_gate_up_swiglu_q8_kernel, emit_gemv_kernel,
    emit_horizontal_fused_gemv_kernel, emit_soa16_expert_select_gate_up_kernel, AvalonTailMode,
    EpilogueOp, FusedDownResNormSpec, FusedGateUpSwiGluSpec, GemvSpec, HorizontalFusedBranch,
    HorizontalFusedGemvSpec, Soa16MoeSpec,
};
use crate::isa::{LdCachePolicy, PtrKind, PtxGenError, SM75_SM_COUNT};
use crate::megakernel::{emit_persistent_megakernel, MegakernelKind, MegakernelSpec};
use crate::quant::QuantFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum KernelOpKind {
    Gemv,
    HorizontalFusedQkvGate,
    FusedGateUpSwiGlu,
    FusedDownResNorm,
    Soa16MoeUp,
    PersistentMegakernel,
}

impl KernelOpKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gemv => "gemv",
            Self::HorizontalFusedQkvGate => "hfused_qkvg",
            Self::FusedGateUpSwiGlu => "fused_gate_up_swiglu",
            Self::FusedDownResNorm => "fused_down_res_norm",
            Self::Soa16MoeUp => "soa16_moe_up",
            Self::PersistentMegakernel => "persistent_megakernel",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ShapeBucket {
    SmallN,
    MediumD,
    LargeFfn,
    VerifyBatch,
}

impl ShapeBucket {
    pub const fn name(self) -> &'static str {
        match self {
            Self::SmallN => "small_n",
            Self::MediumD => "medium_d",
            Self::LargeFfn => "large_ffn",
            Self::VerifyBatch => "verify_batch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Regime {
    HighOccupancy,
    RegisterResident,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct KernelRecipe {
    pub warps_per_cta: u8,
    pub rows_per_warp: u8,
    pub m_tile: u8,
    pub unroll_k: u8,
    pub prefetch_stages: u8,
    pub vec_width: u8,
    pub ld_policy: LdCachePolicy,
    pub min_ctas_per_sm: u8,
    pub split_k: u8,
    pub ur_hoist: bool,
    pub compact_icache: bool,
}

impl KernelRecipe {
    pub const fn threads_per_cta(self) -> u32 {
        (self.warps_per_cta as u32) * 32
    }

    pub const fn operand_reuse_score(self) -> u32 {
        (self.rows_per_warp as u32) * (self.m_tile as u32) * (self.unroll_k as u32)
    }

    pub const fn is_register_resident_regime(self) -> bool {
        self.min_ctas_per_sm <= 2
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SassMetrics {
    pub r_used: u16,
    pub ur_used: u16,
    pub uni_pct_x100: u16,
    pub occupancy_pct_x100: u16,
    pub spill_stores: u32,
    pub spill_loads: u32,
    pub stack_frame_bytes: u32,
    pub smem_bytes: u32,
}

impl SassMetrics {
    pub const fn is_zero_spill(self) -> bool {
        self.spill_stores == 0 && self.spill_loads == 0 && self.stack_frame_bytes == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TunedRecipe {
    pub op: KernelOpKind,
    pub quant: QuantFormat,
    pub shape: ShapeBucket,
    pub regime: Regime,
    pub recipe: KernelRecipe,
    pub expected_r_used: u16,
    pub expected_ur_used: u16,
    pub expected_uni_pct_x100: u16,
}

pub fn validate_recipe(recipe: KernelRecipe) -> Result<(), PtxGenError> {
    if !matches!(recipe.warps_per_cta, 2 | 4 | 8) {
        return Err(PtxGenError::InvalidRecipe {
            reason: format!("warps_per_cta {} not in {{2,4,8}}", recipe.warps_per_cta),
        });
    }
    if !matches!(recipe.rows_per_warp, 1 | 2 | 4) {
        return Err(PtxGenError::InvalidRecipe {
            reason: format!("rows_per_warp {} not in {{1,2,4}}", recipe.rows_per_warp),
        });
    }
    if !matches!(recipe.m_tile, 1 | 2 | 4 | 8 | 16) {
        return Err(PtxGenError::InvalidRecipe {
            reason: format!("m_tile {} not in {{1,2,4,8,16}}", recipe.m_tile),
        });
    }
    if !matches!(recipe.unroll_k, 1 | 2 | 4) {
        return Err(PtxGenError::InvalidRecipe {
            reason: format!("unroll_k {} not in {{1,2,4}}", recipe.unroll_k),
        });
    }
    if !matches!(recipe.prefetch_stages, 1 | 2) {
        return Err(PtxGenError::InvalidRecipe {
            reason: format!("prefetch_stages {} not in {{1,2}}", recipe.prefetch_stages),
        });
    }
    if !matches!(recipe.vec_width, 4 | 8 | 16) {
        return Err(PtxGenError::InvalidRecipe {
            reason: format!("vec_width {} not in {{4,8,16}}", recipe.vec_width),
        });
    }
    if !matches!(recipe.ld_policy, LdCachePolicy::Nc | LdCachePolicy::Ca | LdCachePolicy::Cs) {
        return Err(PtxGenError::InvalidRecipe {
            reason: "ld_policy must be Nc, Ca, or Cs".to_string(),
        });
    }
    if !matches!(recipe.min_ctas_per_sm, 1 | 2 | 3 | 4 | 6 | 8) {
        return Err(PtxGenError::InvalidRecipe {
            reason: format!(
                "min_ctas_per_sm {} not in {{1,2,3,4,6,8}}",
                recipe.min_ctas_per_sm
            ),
        });
    }
    if !matches!(recipe.split_k, 1 | 2 | 4) {
        return Err(PtxGenError::InvalidRecipe {
            reason: format!("split_k {} not in {{1,2,4}}", recipe.split_k),
        });
    }
    let active_threads = recipe.threads_per_cta().saturating_mul(u32::from(recipe.min_ctas_per_sm));
    if active_threads > 1024 {
        return Err(PtxGenError::InvalidRecipe {
            reason: format!(
                "warps_per_cta={} * min_ctas_per_sm={} exceeds 1024 threads/SM",
                recipe.warps_per_cta, recipe.min_ctas_per_sm
            ),
        });
    }
    Ok(())
}

pub fn enumerate_recipes(
    op: KernelOpKind,
    _quant: QuantFormat,
    shape: ShapeBucket,
) -> Vec<KernelRecipe> {
    let warps_set: &[u8] = match op {
        KernelOpKind::FusedGateUpSwiGlu | KernelOpKind::FusedDownResNorm | KernelOpKind::Soa16MoeUp => &[8],
        KernelOpKind::PersistentMegakernel => &[4],
        _ => &[2, 4, 8],
    };
    let rows_set: &[u8] = match op {
        KernelOpKind::Gemv => &[1, 2, 4],
        _ => &[1, 2],
    };
    let m_set: &[u8] = match shape {
        ShapeBucket::VerifyBatch => &[4, 8, 16],
        _ => &[1, 4],
    };
    let unroll_set: &[u8] = &[1, 2];
    let prefetch_set: &[u8] = &[1, 2];
    let vec_set: &[u8] = &[8, 16];
    let pol_set: &[LdCachePolicy] = &[LdCachePolicy::Nc, LdCachePolicy::Cs];
    let min_cta_set: &[u8] = &[1, 2, 3, 4, 6, 8];

    let mut out = Vec::new();
    for &warps_per_cta in warps_set {
        for &rows_per_warp in rows_set {
            for &m_tile in m_set {
                for &unroll_k in unroll_set {
                    for &prefetch_stages in prefetch_set {
                        for &vec_width in vec_set {
                            for &ld_policy in pol_set {
                                for &min_ctas_per_sm in min_cta_set {
                                    let recipe = KernelRecipe {
                                        warps_per_cta,
                                        rows_per_warp,
                                        m_tile,
                                        unroll_k,
                                        prefetch_stages,
                                        vec_width,
                                        ld_policy,
                                        min_ctas_per_sm,
                                        split_k: 1,
                                        ur_hoist: true,
                                        compact_icache: true,
                                    };
                                    if validate_recipe(recipe).is_ok() {
                                        out.push(recipe);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

pub fn select_pareto_shortlist(
    candidates: &[(KernelRecipe, SassMetrics)],
) -> Vec<(KernelRecipe, Regime)> {
    let mut high_occ: Vec<(u64, u16, KernelRecipe)> = Vec::new();
    let mut reg_res: Vec<(u64, u16, KernelRecipe)> = Vec::new();

    for &(recipe, m) in candidates {
        if validate_recipe(recipe).is_err() || !m.is_zero_spill() || m.smem_bytes > 17_920 {
            continue;
        }
        if recipe.is_register_resident_regime() {
            let reuse = u64::from(recipe.operand_reuse_score());
            let uni = u64::from(m.uni_pct_x100.max(1));
            let score = reuse.saturating_mul(uni);
            reg_res.push((score, m.r_used, recipe));
        } else {
            let occ = u64::from(m.occupancy_pct_x100);
            let uni = u64::from(m.uni_pct_x100.max(1));
            let score = occ.saturating_mul(uni);
            high_occ.push((score, m.r_used, recipe));
        }
    }

    high_occ.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
    reg_res.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    let mut out = Vec::with_capacity(16);
    for (_, _, r) in high_occ.into_iter().take(8) {
        out.push((r, Regime::HighOccupancy));
    }
    for (_, _, r) in reg_res.into_iter().take(8) {
        out.push((r, Regime::RegisterResident));
    }
    out
}

pub fn emit_recipe_module(
    op: KernelOpKind,
    quant: QuantFormat,
    recipe: KernelRecipe,
    epilogue: EpilogueOp,
) -> Result<PtxModule, PtxGenError> {
    validate_recipe(recipe)?;
    let mod_name = format!("ti_ptxgen_tune_{}_{}", op.name(), quant.name());
    let mut module = PtxModule::new(&mod_name)?;
    let kernel = match op {
        KernelOpKind::Gemv => emit_gemv_kernel(&GemvSpec {
            name: format!("k_tune_gemv_{}", quant.name()),
            quant,
            recipe,
            epilogue,
            ptr_kind: PtrKind::DeviceVram,
            fixed_k_tile_reduce: true,
            avalon_tail: AvalonTailMode::None,
        })?,
        KernelOpKind::HorizontalFusedQkvGate => {
            emit_horizontal_fused_gemv_kernel(&HorizontalFusedGemvSpec {
                name: format!("k_tune_hfused_{}", quant.name()),
                fuse_rmsnorm_q8: false,
                branches: vec![
                    HorizontalFusedBranch {
                        name: "q".to_string(),
                        quant,
                    },
                    HorizontalFusedBranch {
                        name: "k".to_string(),
                        quant,
                    },
                    HorizontalFusedBranch {
                        name: "v".to_string(),
                        quant,
                    },
                    HorizontalFusedBranch {
                        name: "g".to_string(),
                        quant,
                    },
                ],
                recipe,
                lora_rank: None,
            })?
        }
        KernelOpKind::FusedGateUpSwiGlu => {
            emit_fused_gate_up_swiglu_q8_kernel(&FusedGateUpSwiGluSpec {
                name: format!("k_tune_swiglu_{}", quant.name()),
                quant,
                recipe,
                swiglu_limit: None,
            })?
        }
        KernelOpKind::FusedDownResNorm => {
            emit_fused_down_res_norm_q8_kernel(&FusedDownResNormSpec {
                name: format!("k_tune_down_res_norm_{}", quant.name()),
                quant,
                recipe,
                lora_rank: None,
            })?
        }
        KernelOpKind::Soa16MoeUp => emit_soa16_expert_select_gate_up_kernel(&Soa16MoeSpec {
            name: format!("k_tune_soa16_{}", quant.name()),
            quant,
            recipe,
            epilogue: EpilogueOp::Relu2TanhQ8 { clamp: 16.0 },
            avalon_tail: AvalonTailMode::DualLoopPredicatedContinue,
        })?,
        KernelOpKind::PersistentMegakernel => emit_persistent_megakernel(&MegakernelSpec {
            name: format!("k_tune_megakernel_{}", quant.name()),
            kind: MegakernelKind::DFlash2,
            n_layers: 5,
            n_persistent_ctas: SM75_SM_COUNT,
            quant,
            recipe,
            use_tile_handshakes: true,
            has_ring_credits: true,
        })?,
    };
    module.add_kernel(kernel)?;
    Ok(module)
}
