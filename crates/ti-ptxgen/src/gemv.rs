use crate::emit::PtxKernelBuilder;
use crate::isa::{
    CmpOp, LaunchBounds, LdCachePolicy, Pred, PredGuard, PtrKind, PtxGenError, PtxOp, PtxParam,
    Reg32, Reg64, RegF32, ShflMode, SpecialReg, BLOCK_Q8_1_BYTES, SM75_MAX_LORA_RANK,
};
use crate::quant::{
    emit_e8m0_to_fp32_half, emit_mxfp4_nibbles4_to_i8x4, emit_q4_k_scale_min,
    emit_q8_1_quantize_warp, emit_rcp_nr1_f32, emit_relu2_tanh_f32, emit_silu_f32,
    emit_warp_reduce_sum8_f32, emit_warp_reduce_sum_f32, QuantFormat, LOP3_IMM_A_OR_B_AND_C,
};
use crate::tune::{validate_recipe, KernelRecipe};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EpilogueOp {
    StoreF32,
    ResAddF32,
    ResAddRmsNormQ8 { eps: f32 },
    SwiGluQ8 { limit: Option<f32> },
    Relu2TanhQ8 { clamp: f32 },
    OrthoProjHalfSpace { rank: u32 },
    LoraLowRankAdd { rank: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AvalonTailMode {
    None,
    DualLoopPredicatedContinue,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GemvSpec {
    pub name: String,
    pub quant: QuantFormat,
    pub recipe: KernelRecipe,
    pub epilogue: EpilogueOp,
    pub ptr_kind: PtrKind,
    pub fixed_k_tile_reduce: bool,
    pub avalon_tail: AvalonTailMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HorizontalFusedBranch {
    pub name: String,
    pub quant: QuantFormat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HorizontalFusedGemvSpec {
    pub name: String,
    pub fuse_rmsnorm_q8: bool,
    pub branches: Vec<HorizontalFusedBranch>,
    pub recipe: KernelRecipe,
    pub lora_rank: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FusedGateUpSwiGluSpec {
    pub name: String,
    pub quant: QuantFormat,
    pub recipe: KernelRecipe,
    pub swiglu_limit: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedDownResNormSpec {
    pub name: String,
    pub quant: QuantFormat,
    pub recipe: KernelRecipe,
    pub lora_rank: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Soa16MoeSpec {
    pub name: String,
    pub quant: QuantFormat,
    pub recipe: KernelRecipe,
    pub epilogue: EpilogueOp,
    pub avalon_tail: AvalonTailMode,
}

pub fn validate_epilogue(epilogue: EpilogueOp) -> Result<(), PtxGenError> {
    match epilogue {
        EpilogueOp::StoreF32 | EpilogueOp::ResAddF32 => Ok(()),
        EpilogueOp::ResAddRmsNormQ8 { eps } => {
            if !eps.is_finite() || eps <= 0.0 {
                return Err(PtxGenError::InvalidSpec {
                    reason: format!("invalid rmsnorm eps {}", eps),
                });
            }
            Ok(())
        }
        EpilogueOp::SwiGluQ8 { limit } => {
            if let Some(lim) = limit {
                if !lim.is_finite() || lim <= 0.0 {
                    return Err(PtxGenError::InvalidSpec {
                        reason: format!("invalid swiglu limit {}", lim),
                    });
                }
            }
            Ok(())
        }
        EpilogueOp::Relu2TanhQ8 { clamp } => {
            if !clamp.is_finite() || clamp <= 0.0 {
                return Err(PtxGenError::InvalidSpec {
                    reason: format!("invalid relu2 tanh clamp {}", clamp),
                });
            }
            Ok(())
        }
        EpilogueOp::OrthoProjHalfSpace { rank } => {
            if rank == 0 || rank > 64 {
                return Err(PtxGenError::InvalidSpec {
                    reason: format!("invalid ortho proj rank {}", rank),
                });
            }
            Ok(())
        }
        EpilogueOp::LoraLowRankAdd { rank } => {
            if rank == 0 || rank > SM75_MAX_LORA_RANK {
                return Err(PtxGenError::InvalidLoraRank {
                    rank,
                    max_rank: SM75_MAX_LORA_RANK,
                });
            }
            Ok(())
        }
    }
}

fn load_aligned2_u32(
    b: &mut PtxKernelBuilder,
    addr: Reg64,
    offset: i32,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
) -> Result<Reg32, PtxGenError> {
    let lo = b.alloc_b16();
    let hi = b.alloc_b16();
    let dst = b.alloc_b32();
    b.emit(PtxOp::LdGlobalU16 {
        dst: lo,
        addr,
        offset,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::LdGlobalU16 {
        dst: hi,
        addr,
        offset: offset + 2,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::PackB16ToB32 { dst, lo, hi })?;
    Ok(dst)
}

fn emit_dot_q4_k_row(
    b: &mut PtxKernelBuilder,
    w_row: Reg64,
    x_q8_row: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    prefetch_stages: u8,
    tag: &str,
) -> Result<RegF32, PtxGenError> {
    let half = b.alloc_b32();
    let h_lane = b.alloc_b32();
    let grp64 = b.alloc_b32();
    let sub = b.alloc_b32();
    let ib_lo = b.alloc_b32();
    let ib_hi = b.alloc_b32();
    let nb = b.alloc_b32();
    let nb_even = b.alloc_b32();
    let p_sub0 = b.alloc_pred();
    let qv_lane_off = b.alloc_b64();
    let q8_sub_off = b.alloc_b64();

    b.emit(PtxOp::ShrU32Imm {
        dst: half,
        a: lane,
        shift: 4,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: h_lane,
        a: lane,
        imm: 15,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: grp64,
        a: h_lane,
        shift: 2,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sub,
        a: h_lane,
        imm: 3,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: ib_lo,
        a: grp64,
        shift: 1,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: ib_hi,
        a: ib_lo,
        imm: 1,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb,
        a: k_reg,
        shift: 8,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: nb_even,
        a: nb,
        imm: 0xffff_fffe,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_sub0,
        cmp: CmpOp::Eq,
        a: sub,
        imm: 0,
    })?;

    let qv_byte_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: qv_byte_off32,
        a: h_lane,
        shift: 3,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: qv_byte_off32,
        a: qv_byte_off32,
        imm: 16,
    })?;
    b.emit(PtxOp::CvtU64FromU32 {
        dst: qv_lane_off,
        src: qv_byte_off32,
    })?;

    let q8_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: q8_sub_off32,
        a: sub,
        shift: 3,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: q8_sub_off32,
        a: q8_sub_off32,
        imm: 8,
    })?;
    b.emit(PtxOp::CvtU64FromU32 {
        dst: q8_sub_off,
        src: q8_sub_off32,
    })?;

    let blk = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: blk,
        a: half,
        imm: 144,
        c: w_row,
    })?;

    let half_x8 = b.alloc_b32();
    let yb_idx = b.alloc_b32();
    let yb_lo = b.alloc_b64();
    b.emit(PtxOp::ShlB32Imm {
        dst: half_x8,
        a: half,
        shift: 3,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: yb_idx,
        a: half_x8,
        b: ib_lo,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: yb_lo,
        a: yb_idx,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_q8_row,
    })?;

    let acc = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: acc,
        imm_bits: 0.0f32.to_bits(),
    })?;

    let b0 = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: b0, imm: 0 })?;

    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };

    let lbl_loop = format!("q4k_loop_{}", tag);
    let lbl_tail = format!("q4k_tail_{}", tag);
    let lbl_done = format!("q4k_done_{}", tag);

    let p_has_even = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_has_even,
        cmp: CmpOp::Ge,
        a: b0,
        b: nb_even,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_has_even),
        target: lbl_tail.clone(),
    })?;

    let h0 = b.alloc_b32();
    let h1 = b.alloc_b32();
    let h2 = b.alloc_b32();
    let h3 = b.alloc_b32();
    let qv0 = b.alloc_b32();
    let qv1 = b.alloc_b32();
    let q8_lo0 = b.alloc_b32();
    let q8_lo1 = b.alloc_b32();
    let ds_lo0 = b.alloc_f32();
    let ds_lo1 = b.alloc_f32();
    let q8_hi0 = b.alloc_b32();
    let q8_hi1 = b.alloc_b32();
    let ds_hi0 = b.alloc_f32();
    let ds_hi1 = b.alloc_f32();

    let emit_load_stage = |b: &mut PtxKernelBuilder,
                           blk_p: Reg64,
                           yb_p: Reg64,
                           oh0: Reg32,
                           oh1: Reg32,
                           oh2: Reg32,
                           oh3: Reg32,
                           oqv0: Reg32,
                           oqv1: Reg32,
                           oqlo0: Reg32,
                           oqlo1: Reg32,
                           odlo0: RegF32,
                           odlo1: RegF32,
                           oqhi0: Reg32,
                           oqhi1: Reg32,
                           odhi0: RegF32,
                           odhi1: RegF32|
     -> Result<(), PtxGenError> {
        let qv_ptr = b.alloc_b64();
        let q8_lo_ptr = b.alloc_b64();
        let q8_hi_ptr = b.alloc_b64();
        b.emit(PtxOp::AddU64 {
            dst: qv_ptr,
            a: blk_p,
            b: qv_lane_off,
        })?;
        b.emit(PtxOp::AddU64 {
            dst: q8_lo_ptr,
            a: yb_p,
            b: q8_sub_off,
        })?;
        b.emit(PtxOp::AddU64Imm {
            dst: q8_hi_ptr,
            a: q8_lo_ptr,
            imm: (BLOCK_Q8_1_BYTES as u64),
        })?;
        b.emit(PtxOp::LdGlobalV4U32 {
            d0: oh0,
            d1: oh1,
            d2: oh2,
            d3: oh3,
            addr: blk_p,
            offset: 0,
            ptr_kind,
            policy,
        })?;
        b.emit(PtxOp::LdGlobalV2U32 {
            d0: oqv0,
            d1: oqv1,
            addr: qv_ptr,
            offset: 0,
            ptr_kind,
            policy,
        })?;
        b.emit(PtxOp::LdGlobalV2U32 {
            d0: oqlo0,
            d1: oqlo1,
            addr: q8_lo_ptr,
            offset: 0,
            ptr_kind,
            policy: act_policy,
        })?;
        b.emit(PtxOp::LdGlobalV2F32 {
            d0: odlo0,
            d1: odlo1,
            addr: yb_p,
            offset: 0,
            ptr_kind,
            policy: act_policy,
        })?;
        b.emit(PtxOp::LdGlobalV2U32 {
            d0: oqhi0,
            d1: oqhi1,
            addr: q8_hi_ptr,
            offset: 0,
            ptr_kind,
            policy: act_policy,
        })?;
        b.emit(PtxOp::LdGlobalV2F32 {
            d0: odhi0,
            d1: odhi1,
            addr: yb_p,
            offset: BLOCK_Q8_1_BYTES as i32,
            ptr_kind,
            policy: act_policy,
        })?;
        Ok(())
    };

    let emit_compute_stage = |b: &mut PtxKernelBuilder,
                              ch0: Reg32,
                              ch1: Reg32,
                              ch2: Reg32,
                              ch3: Reg32,
                              cqv0: Reg32,
                              cqv1: Reg32,
                              cqlo0: Reg32,
                              cqlo1: Reg32,
                              cdlo0: RegF32,
                              cdlo1: RegF32,
                              cqhi0: Reg32,
                              cqhi1: Reg32,
                              cdhi0: RegF32,
                              cdhi1: RegF32|
     -> Result<(), PtxGenError> {
        let wlo0 = b.alloc_b32();
        let wlo1 = b.alloc_b32();
        let whi0 = b.alloc_b32();
        let whi1 = b.alloc_b32();
        let zero_i = b.alloc_b32();
        let dp_lo = b.alloc_b32();
        let dp_hi = b.alloc_b32();
        b.emit(PtxOp::MovU32Imm { dst: zero_i, imm: 0 })?;
        b.emit(PtxOp::AndB32Imm {
            dst: wlo0,
            a: cqv0,
            imm: 0x0f0f_0f0f,
        })?;
        b.emit(PtxOp::AndB32Imm {
            dst: wlo1,
            a: cqv1,
            imm: 0x0f0f_0f0f,
        })?;
        b.emit(PtxOp::Dp4aU32S32 {
            dst: dp_lo,
            a: wlo1,
            b: cqlo1,
            c: zero_i,
        })?;
        b.emit(PtxOp::Dp4aU32S32 {
            dst: dp_lo,
            a: wlo0,
            b: cqlo0,
            c: dp_lo,
        })?;

        b.emit(PtxOp::ShrU32Imm {
            dst: whi0,
            a: cqv0,
            shift: 4,
        })?;
        b.emit(PtxOp::ShrU32Imm {
            dst: whi1,
            a: cqv1,
            shift: 4,
        })?;
        b.emit(PtxOp::AndB32Imm {
            dst: whi0,
            a: whi0,
            imm: 0x0f0f_0f0f,
        })?;
        b.emit(PtxOp::AndB32Imm {
            dst: whi1,
            a: whi1,
            imm: 0x0f0f_0f0f,
        })?;
        b.emit(PtxOp::Dp4aU32S32 {
            dst: dp_hi,
            a: whi1,
            b: cqhi1,
            c: zero_i,
        })?;
        b.emit(PtxOp::Dp4aU32S32 {
            dst: dp_hi,
            a: whi0,
            b: cqhi0,
            c: dp_hi,
        })?;

        let hd = b.alloc_b16();
        let hmin = b.alloc_b16();
        let fd = b.alloc_f32();
        let fdmin = b.alloc_f32();
        b.emit(PtxOp::UnpackB32ToB16 {
            lo: hd,
            hi: hmin,
            src: ch0,
        })?;
        b.emit(PtxOp::CvtF32FromF16 { dst: fd, src: hd })?;
        b.emit(PtxOp::CvtF32FromF16 {
            dst: fdmin,
            src: hmin,
        })?;
        let (sc_lo, mn_lo) = emit_q4_k_scale_min(b, ib_lo, ch1, ch2, ch3)?;
        let (sc_hi, mn_hi) = emit_q4_k_scale_min(b, ib_hi, ch1, ch2, ch3)?;

        let f_sclo = b.alloc_f32();
        let f_schi = b.alloc_f32();
        let f_dplo = b.alloc_f32();
        let f_dphi = b.alloc_f32();
        let k_lo = b.alloc_f32();
        let k_hi = b.alloc_f32();
        b.emit(PtxOp::CvtF32FromU32 {
            dst: f_sclo,
            src: sc_lo,
        })?;
        b.emit(PtxOp::CvtF32FromU32 {
            dst: f_schi,
            src: sc_hi,
        })?;
        b.emit(PtxOp::CvtF32FromS32 {
            dst: f_dplo,
            src: dp_lo,
        })?;
        b.emit(PtxOp::CvtF32FromS32 {
            dst: f_dphi,
            src: dp_hi,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: k_lo,
            a: fd,
            b: f_sclo,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: k_lo,
            a: k_lo,
            b: cdlo0,
        })?;
        b.emit(PtxOp::FmaRnF32 {
            dst: acc,
            a: k_lo,
            b: f_dplo,
            c: acc,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: k_hi,
            a: fd,
            b: f_schi,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: k_hi,
            a: k_hi,
            b: cdhi0,
        })?;
        b.emit(PtxOp::FmaRnF32 {
            dst: acc,
            a: k_hi,
            b: f_dphi,
            c: acc,
        })?;

        let f_mnlo = b.alloc_f32();
        let f_mnhi = b.alloc_f32();
        let neg_dmin = b.alloc_f32();
        let m_lo = b.alloc_f32();
        let m_hi = b.alloc_f32();
        b.emit(PtxOp::CvtF32FromU32 {
            dst: f_mnlo,
            src: mn_lo,
        })?;
        b.emit(PtxOp::CvtF32FromU32 {
            dst: f_mnhi,
            src: mn_hi,
        })?;
        b.emit(PtxOp::NegF32 {
            dst: neg_dmin,
            src: fdmin,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: m_lo,
            a: neg_dmin,
            b: f_mnlo,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: m_hi,
            a: neg_dmin,
            b: f_mnhi,
        })?;
        b.emit_pred(
            PredGuard::if_true(p_sub0),
            PtxOp::FmaRnF32 {
                dst: acc,
                a: m_lo,
                b: cdlo1,
                c: acc,
            },
        )?;
        b.emit_pred(
            PredGuard::if_true(p_sub0),
            PtxOp::FmaRnF32 {
                dst: acc,
                a: m_hi,
                b: cdhi1,
                c: acc,
            },
        )?;
        Ok(())
    };

    if prefetch_stages >= 2 {
        emit_load_stage(
            b, blk, yb_lo, h0, h1, h2, h3, qv0, qv1, q8_lo0, q8_lo1, ds_lo0, ds_lo1, q8_hi0,
            q8_hi1, ds_hi0, ds_hi1,
        )?;
        let nh0 = b.alloc_b32();
        let nh1 = b.alloc_b32();
        let nh2 = b.alloc_b32();
        let nh3 = b.alloc_b32();
        let nqv0 = b.alloc_b32();
        let nqv1 = b.alloc_b32();
        let nqlo0 = b.alloc_b32();
        let nqlo1 = b.alloc_b32();
        let ndlo0 = b.alloc_f32();
        let ndlo1 = b.alloc_f32();
        let nqhi0 = b.alloc_b32();
        let nqhi1 = b.alloc_b32();
        let ndhi0 = b.alloc_f32();
        let ndhi1 = b.alloc_f32();

        let b_limit = b.alloc_b32();
        b.emit(PtxOp::AddU32Imm {
            dst: b_limit,
            a: nb_even,
            imm: -2,
        })?;

        let lbl_epi = format!("q4k_epi_{}", tag);
        b.enter_inner_loop();
        b.emit(PtxOp::Label {
            name: lbl_loop.clone(),
        })?;
        let p_more = b.alloc_pred();
        b.emit(PtxOp::SetpS32 {
            dst: p_more,
            cmp: CmpOp::Ge,
            a: b0,
            b: b_limit,
        })?;
        b.emit(PtxOp::BraPred {
            guard: PredGuard::if_true(p_more),
            target: lbl_epi.clone(),
        })?;
        b.emit(PtxOp::AddU64Imm {
            dst: blk,
            a: blk,
            imm: 288,
        })?;
        b.emit(PtxOp::AddU64Imm {
            dst: yb_lo,
            a: yb_lo,
            imm: 16 * (BLOCK_Q8_1_BYTES as u64),
        })?;
        emit_load_stage(
            b, blk, yb_lo, nh0, nh1, nh2, nh3, nqv0, nqv1, nqlo0, nqlo1, ndlo0, ndlo1, nqhi0,
            nqhi1, ndhi0, ndhi1,
        )?;
        emit_compute_stage(
            b, h0, h1, h2, h3, qv0, qv1, q8_lo0, q8_lo1, ds_lo0, ds_lo1, q8_hi0, q8_hi1, ds_hi0,
            ds_hi1,
        )?;
        b.emit(PtxOp::MovU32 { dst: h0, src: nh0 })?;
        b.emit(PtxOp::MovU32 { dst: h1, src: nh1 })?;
        b.emit(PtxOp::MovU32 { dst: h2, src: nh2 })?;
        b.emit(PtxOp::MovU32 { dst: h3, src: nh3 })?;
        b.emit(PtxOp::MovU32 { dst: qv0, src: nqv0 })?;
        b.emit(PtxOp::MovU32 { dst: qv1, src: nqv1 })?;
        b.emit(PtxOp::MovU32 {
            dst: q8_lo0,
            src: nqlo0,
        })?;
        b.emit(PtxOp::MovU32 {
            dst: q8_lo1,
            src: nqlo1,
        })?;
        b.emit(PtxOp::MovF32 {
            dst: ds_lo0,
            src: ndlo0,
        })?;
        b.emit(PtxOp::MovF32 {
            dst: ds_lo1,
            src: ndlo1,
        })?;
        b.emit(PtxOp::MovU32 {
            dst: q8_hi0,
            src: nqhi0,
        })?;
        b.emit(PtxOp::MovU32 {
            dst: q8_hi1,
            src: nqhi1,
        })?;
        b.emit(PtxOp::MovF32 {
            dst: ds_hi0,
            src: ndhi0,
        })?;
        b.emit(PtxOp::MovF32 {
            dst: ds_hi1,
            src: ndhi1,
        })?;
        b.emit(PtxOp::AddU32Imm {
            dst: b0,
            a: b0,
            imm: 2,
        })?;
        b.emit(PtxOp::Bra {
            target: lbl_loop.clone(),
        })?;
        b.exit_inner_loop()?;

        b.emit(PtxOp::Label { name: lbl_epi })?;
        emit_compute_stage(
            b, h0, h1, h2, h3, qv0, qv1, q8_lo0, q8_lo1, ds_lo0, ds_lo1, q8_hi0, q8_hi1, ds_hi0,
            ds_hi1,
        )?;
        b.emit(PtxOp::AddU64Imm {
            dst: blk,
            a: blk,
            imm: 288,
        })?;
        b.emit(PtxOp::AddU64Imm {
            dst: yb_lo,
            a: yb_lo,
            imm: 16 * (BLOCK_Q8_1_BYTES as u64),
        })?;
    } else {
        b.enter_inner_loop();
        b.emit(PtxOp::Label {
            name: lbl_loop.clone(),
        })?;
        emit_load_stage(
            b, blk, yb_lo, h0, h1, h2, h3, qv0, qv1, q8_lo0, q8_lo1, ds_lo0, ds_lo1, q8_hi0,
            q8_hi1, ds_hi0, ds_hi1,
        )?;
        emit_compute_stage(
            b, h0, h1, h2, h3, qv0, qv1, q8_lo0, q8_lo1, ds_lo0, ds_lo1, q8_hi0, q8_hi1, ds_hi0,
            ds_hi1,
        )?;
        b.emit(PtxOp::AddU64Imm {
            dst: blk,
            a: blk,
            imm: 288,
        })?;
        b.emit(PtxOp::AddU64Imm {
            dst: yb_lo,
            a: yb_lo,
            imm: 16 * (BLOCK_Q8_1_BYTES as u64),
        })?;
        b.emit(PtxOp::AddU32Imm {
            dst: b0,
            a: b0,
            imm: 2,
        })?;
        let p_cont = b.alloc_pred();
        b.emit(PtxOp::SetpS32 {
            dst: p_cont,
            cmp: CmpOp::Lt,
            a: b0,
            b: nb_even,
        })?;
        b.emit(PtxOp::BraPred {
            guard: PredGuard::if_true(p_cont),
            target: lbl_loop,
        })?;
        b.exit_inner_loop()?;
    }

    b.emit(PtxOp::Label { name: lbl_tail })?;
    let nb_odd = b.alloc_b32();
    let p_odd = b.alloc_pred();
    let p_half0 = b.alloc_pred();
    let p_do_tail = b.alloc_pred();
    b.emit(PtxOp::AndB32Imm {
        dst: nb_odd,
        a: nb,
        imm: 1,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_odd,
        cmp: CmpOp::Ne,
        a: nb_odd,
        imm: 0,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_half0,
        cmp: CmpOp::Eq,
        a: half,
        imm: 0,
    })?;
    b.emit(PtxOp::AndPred {
        dst: p_do_tail,
        a: p_odd,
        b: p_half0,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_false(p_do_tail),
        target: lbl_done.clone(),
    })?;
    emit_load_stage(
        b, blk, yb_lo, h0, h1, h2, h3, qv0, qv1, q8_lo0, q8_lo1, ds_lo0, ds_lo1, q8_hi0, q8_hi1,
        ds_hi0, ds_hi1,
    )?;
    emit_compute_stage(
        b, h0, h1, h2, h3, qv0, qv1, q8_lo0, q8_lo1, ds_lo0, ds_lo1, q8_hi0, q8_hi1, ds_hi0, ds_hi1,
    )?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    emit_warp_reduce_sum_f32(b, acc)
}

fn emit_dot_q5_k_row(
    b: &mut PtxKernelBuilder,
    w_row: Reg64,
    x_q8_row: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<RegF32, PtxGenError> {
    let ib = b.alloc_b32();
    let sub = b.alloc_b32();
    let grp64 = b.alloc_b32();
    let is_hi = b.alloc_b32();
    let nb = b.alloc_b32();
    let p_sub0 = b.alloc_pred();
    let p_hi = b.alloc_pred();

    b.emit(PtxOp::ShrU32Imm {
        dst: ib,
        a: lane,
        shift: 2,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sub,
        a: lane,
        imm: 3,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: grp64,
        a: ib,
        shift: 1,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: is_hi,
        a: ib,
        imm: 1,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb,
        a: k_reg,
        shift: 8,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_sub0,
        cmp: CmpOp::Eq,
        a: sub,
        imm: 0,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_hi,
        cmp: CmpOp::Ne,
        a: is_hi,
        imm: 0,
    })?;

    let qs_off32 = b.alloc_b32();
    let sub8 = b.alloc_b32();
    let grp32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: grp32,
        a: grp64,
        shift: 5,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: sub8,
        a: sub,
        shift: 3,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: qs_off32,
        a: grp32,
        b: sub8,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: qs_off32,
        a: qs_off32,
        imm: 48,
    })?;
    let qs_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: qs_off64,
        src: qs_off32,
    })?;

    let qh_off32 = b.alloc_b32();
    b.emit(PtxOp::AddU32Imm {
        dst: qh_off32,
        a: sub8,
        imm: 16,
    })?;
    let qh_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: qh_off64,
        src: qh_off32,
    })?;

    let q8_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::AddU32Imm {
        dst: q8_sub_off32,
        a: sub8,
        imm: 8,
    })?;
    let q8_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: q8_sub_off64,
        src: q8_sub_off32,
    })?;

    let blk = b.alloc_b64();
    let yb = b.alloc_b64();
    b.emit(PtxOp::MovU64 {
        dst: blk,
        src: w_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: yb,
        a: ib,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_q8_row,
    })?;

    let acc = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: acc,
        imm_bits: 0.0f32.to_bits(),
    })?;
    let bi = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: bi, imm: 0 })?;

    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };
    let mask_bit4 = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm {
        dst: mask_bit4,
        imm: 0x1010_1010,
    })?;

    let lbl_loop = format!("q5k_loop_{}", tag);
    let lbl_done = format!("q5k_done_{}", tag);
    let p_empty = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_empty,
        cmp: CmpOp::Ge,
        a: bi,
        b: nb,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_empty),
        target: lbl_done.clone(),
    })?;

    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: lbl_loop.clone(),
    })?;
    let h0 = b.alloc_b32();
    let h1 = b.alloc_b32();
    let h2 = b.alloc_b32();
    let h3 = b.alloc_b32();
    b.emit(PtxOp::LdGlobalV4U32 {
        d0: h0,
        d1: h1,
        d2: h2,
        d3: h3,
        addr: blk,
        offset: 0,
        ptr_kind,
        policy,
    })?;
    let qs_ptr = b.alloc_b64();
    let qh_ptr = b.alloc_b64();
    let q8_ptr = b.alloc_b64();
    b.emit(PtxOp::AddU64 {
        dst: qs_ptr,
        a: blk,
        b: qs_off64,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: qh_ptr,
        a: blk,
        b: qh_off64,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: q8_ptr,
        a: yb,
        b: q8_sub_off64,
    })?;
    let qv0 = b.alloc_b32();
    let qv1 = b.alloc_b32();
    let qh0 = b.alloc_b32();
    let qh1 = b.alloc_b32();
    let q8_0 = b.alloc_b32();
    let q8_1 = b.alloc_b32();
    let ds0 = b.alloc_f32();
    let ds1 = b.alloc_f32();
    b.emit(PtxOp::LdGlobalV2U32 {
        d0: qv0,
        d1: qv1,
        addr: qs_ptr,
        offset: 0,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::LdGlobalV2U32 {
        d0: qh0,
        d1: qh1,
        addr: qh_ptr,
        offset: 0,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::LdGlobalV2U32 {
        d0: q8_0,
        d1: q8_1,
        addr: q8_ptr,
        offset: 0,
        ptr_kind,
        policy: act_policy,
    })?;
    b.emit(PtxOp::LdGlobalV2F32 {
        d0: ds0,
        d1: ds1,
        addr: yb,
        offset: 0,
        ptr_kind,
        policy: act_policy,
    })?;

    let qv0_hi = b.alloc_b32();
    let qv1_hi = b.alloc_b32();
    let n0 = b.alloc_b32();
    let n1 = b.alloc_b32();
    b.emit(PtxOp::ShrU32Imm {
        dst: qv0_hi,
        a: qv0,
        shift: 4,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: qv1_hi,
        a: qv1,
        shift: 4,
    })?;
    b.emit(PtxOp::SelpB32 {
        dst: n0,
        a: qv0_hi,
        b: qv0,
        pred: p_hi,
    })?;
    b.emit(PtxOp::SelpB32 {
        dst: n1,
        a: qv1_hi,
        b: qv1,
        pred: p_hi,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: n0,
        a: n0,
        imm: 0x0f0f_0f0f,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: n1,
        a: n1,
        imm: 0x0f0f_0f0f,
    })?;

    let hb0 = b.alloc_b32();
    let hb1 = b.alloc_b32();
    b.emit(PtxOp::ShrU32 {
        dst: hb0,
        a: qh0,
        shift: ib,
    })?;
    b.emit(PtxOp::ShrU32 {
        dst: hb1,
        a: qh1,
        shift: ib,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: hb0,
        a: hb0,
        shift: 4,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: hb1,
        a: hb1,
        shift: 4,
    })?;
    let w0 = b.alloc_b32();
    let w1 = b.alloc_b32();
    b.emit(PtxOp::Lop3B32 {
        dst: w0,
        a: n0,
        b: hb0,
        c: mask_bit4,
        imm8: LOP3_IMM_A_OR_B_AND_C,
    })?;
    b.emit(PtxOp::Lop3B32 {
        dst: w1,
        a: n1,
        b: hb1,
        c: mask_bit4,
        imm8: LOP3_IMM_A_OR_B_AND_C,
    })?;

    let zero_i = b.alloc_b32();
    let dp = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: zero_i, imm: 0 })?;
    b.emit(PtxOp::Dp4aU32S32 {
        dst: dp,
        a: w1,
        b: q8_1,
        c: zero_i,
    })?;
    b.emit(PtxOp::Dp4aU32S32 {
        dst: dp,
        a: w0,
        b: q8_0,
        c: dp,
    })?;

    let hd = b.alloc_b16();
    let hmin = b.alloc_b16();
    let fd = b.alloc_f32();
    let fdmin = b.alloc_f32();
    b.emit(PtxOp::UnpackB32ToB16 {
        lo: hd,
        hi: hmin,
        src: h0,
    })?;
    b.emit(PtxOp::CvtF32FromF16 { dst: fd, src: hd })?;
    b.emit(PtxOp::CvtF32FromF16 {
        dst: fdmin,
        src: hmin,
    })?;
    let (sc, mn) = emit_q4_k_scale_min(b, ib, h1, h2, h3)?;
    let fsc = b.alloc_f32();
    let fmn = b.alloc_f32();
    let fdp = b.alloc_f32();
    let ksc = b.alloc_f32();
    b.emit(PtxOp::CvtF32FromU32 { dst: fsc, src: sc })?;
    b.emit(PtxOp::CvtF32FromU32 { dst: fmn, src: mn })?;
    b.emit(PtxOp::CvtF32FromS32 { dst: fdp, src: dp })?;
    b.emit(PtxOp::MulF32 {
        dst: ksc,
        a: fd,
        b: fsc,
    })?;
    b.emit(PtxOp::MulF32 {
        dst: ksc,
        a: ksc,
        b: ds0,
    })?;
    b.emit(PtxOp::FmaRnF32 {
        dst: acc,
        a: ksc,
        b: fdp,
        c: acc,
    })?;
    let neg_dmin = b.alloc_f32();
    let mterm = b.alloc_f32();
    b.emit(PtxOp::NegF32 {
        dst: neg_dmin,
        src: fdmin,
    })?;
    b.emit(PtxOp::MulF32 {
        dst: mterm,
        a: neg_dmin,
        b: fmn,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_sub0),
        PtxOp::FmaRnF32 {
            dst: acc,
            a: mterm,
            b: ds1,
            c: acc,
        },
    )?;

    b.emit(PtxOp::AddU64Imm {
        dst: blk,
        a: blk,
        imm: 176,
    })?;
    b.emit(PtxOp::AddU64Imm {
        dst: yb,
        a: yb,
        imm: 8 * (BLOCK_Q8_1_BYTES as u64),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: bi,
        a: bi,
        imm: 1,
    })?;
    let p_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_cont,
        cmp: CmpOp::Lt,
        a: bi,
        b: nb,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_cont),
        target: lbl_loop,
    })?;
    b.exit_inner_loop()?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    emit_warp_reduce_sum_f32(b, acc)
}

fn emit_dot_q6_k_row(
    b: &mut PtxKernelBuilder,
    w_row: Reg64,
    x_q8_row: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<RegF32, PtxGenError> {
    let ib = b.alloc_b32();
    let sub = b.alloc_b32();
    let n128 = b.alloc_b32();
    let q4 = b.alloc_b32();
    let q_hi_nib = b.alloc_b32();
    let q_low_half = b.alloc_b32();
    let l_off = b.alloc_b32();
    let nb = b.alloc_b32();
    let p_hi_nib = b.alloc_pred();

    b.emit(PtxOp::ShrU32Imm {
        dst: ib,
        a: lane,
        shift: 2,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sub,
        a: lane,
        imm: 3,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: n128,
        a: ib,
        shift: 2,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: q4,
        a: ib,
        imm: 3,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: q_hi_nib,
        a: q4,
        shift: 1,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: q_low_half,
        a: q4,
        imm: 1,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: l_off,
        a: sub,
        shift: 3,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb,
        a: k_reg,
        shift: 8,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_hi_nib,
        cmp: CmpOp::Ne,
        a: q_hi_nib,
        imm: 0,
    })?;

    let ql_off32 = b.alloc_b32();
    let n128_64 = b.alloc_b32();
    let qlow_32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: n128_64,
        a: n128,
        shift: 6,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: qlow_32,
        a: q_low_half,
        shift: 5,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: ql_off32,
        a: n128_64,
        b: qlow_32,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: ql_off32,
        a: ql_off32,
        b: l_off,
    })?;
    let ql_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: ql_off64,
        src: ql_off32,
    })?;

    let qh_off32 = b.alloc_b32();
    let n128_32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: n128_32,
        a: n128,
        shift: 5,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: qh_off32,
        a: n128_32,
        b: l_off,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: qh_off32,
        a: qh_off32,
        imm: 128,
    })?;
    let qh_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: qh_off64,
        src: qh_off32,
    })?;

    let sc_idx = b.alloc_b32();
    let ib_x2 = b.alloc_b32();
    let sub_hi = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: ib_x2,
        a: ib,
        shift: 1,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: sub_hi,
        a: sub,
        shift: 1,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: sc_idx,
        a: ib_x2,
        b: sub_hi,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: sc_idx,
        a: sc_idx,
        imm: 192,
    })?;
    let sc_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: sc_off64,
        src: sc_idx,
    })?;

    let qh_shift = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: qh_shift,
        a: q4,
        shift: 1,
    })?;

    let q8_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::AddU32Imm {
        dst: q8_sub_off32,
        a: l_off,
        imm: 8,
    })?;
    let q8_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: q8_sub_off64,
        src: q8_sub_off32,
    })?;

    let blk = b.alloc_b64();
    let yb = b.alloc_b64();
    b.emit(PtxOp::MovU64 {
        dst: blk,
        src: w_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: yb,
        a: ib,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_q8_row,
    })?;

    let acc = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: acc,
        imm_bits: 0.0f32.to_bits(),
    })?;
    let bi = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: bi, imm: 0 })?;

    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };
    let mask_hi2 = b.alloc_b32();
    let bias60 = b.alloc_b32();
    let xor80 = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm {
        dst: mask_hi2,
        imm: 0x3030_3030,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: bias60,
        imm: 0x6060_6060,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: xor80,
        imm: 0x8080_8080,
    })?;

    let lbl_loop = format!("q6k_loop_{}", tag);
    let lbl_done = format!("q6k_done_{}", tag);
    let p_empty = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_empty,
        cmp: CmpOp::Ge,
        a: bi,
        b: nb,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_empty),
        target: lbl_done.clone(),
    })?;

    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: lbl_loop.clone(),
    })?;
    let ql_ptr = b.alloc_b64();
    let qh_ptr = b.alloc_b64();
    let sc_ptr = b.alloc_b64();
    let q8_ptr = b.alloc_b64();
    b.emit(PtxOp::AddU64 {
        dst: ql_ptr,
        a: blk,
        b: ql_off64,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: qh_ptr,
        a: blk,
        b: qh_off64,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: sc_ptr,
        a: blk,
        b: sc_off64,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: q8_ptr,
        a: yb,
        b: q8_sub_off64,
    })?;

    let ql0 = load_aligned2_u32(b, ql_ptr, 0, ptr_kind, policy)?;
    let ql1 = load_aligned2_u32(b, ql_ptr, 4, ptr_kind, policy)?;
    let qh0 = load_aligned2_u32(b, qh_ptr, 0, ptr_kind, policy)?;
    let qh1 = load_aligned2_u32(b, qh_ptr, 4, ptr_kind, policy)?;
    let sc_u8 = b.alloc_b32();
    let d_h = b.alloc_b16();
    b.emit(PtxOp::LdGlobalU8 {
        dst: sc_u8,
        addr: sc_ptr,
        offset: 0,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::LdGlobalU16 {
        dst: d_h,
        addr: blk,
        offset: 208,
        ptr_kind,
        policy,
    })?;

    let q8_0 = b.alloc_b32();
    let q8_1 = b.alloc_b32();
    let dx = b.alloc_f32();
    b.emit(PtxOp::LdGlobalV2U32 {
        d0: q8_0,
        d1: q8_1,
        addr: q8_ptr,
        offset: 0,
        ptr_kind,
        policy: act_policy,
    })?;
    b.emit(PtxOp::LdGlobalF32 {
        dst: dx,
        addr: yb,
        offset: 0,
        ptr_kind,
        policy: act_policy,
    })?;

    let ql0_hi = b.alloc_b32();
    let ql1_hi = b.alloc_b32();
    let n0 = b.alloc_b32();
    let n1 = b.alloc_b32();
    b.emit(PtxOp::ShrU32Imm {
        dst: ql0_hi,
        a: ql0,
        shift: 4,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: ql1_hi,
        a: ql1,
        shift: 4,
    })?;
    b.emit(PtxOp::SelpB32 {
        dst: n0,
        a: ql0_hi,
        b: ql0,
        pred: p_hi_nib,
    })?;
    b.emit(PtxOp::SelpB32 {
        dst: n1,
        a: ql1_hi,
        b: ql1,
        pred: p_hi_nib,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: n0,
        a: n0,
        imm: 0x0f0f_0f0f,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: n1,
        a: n1,
        imm: 0x0f0f_0f0f,
    })?;

    let hb0 = b.alloc_b32();
    let hb1 = b.alloc_b32();
    b.emit(PtxOp::ShrU32 {
        dst: hb0,
        a: qh0,
        shift: qh_shift,
    })?;
    b.emit(PtxOp::ShrU32 {
        dst: hb1,
        a: qh1,
        shift: qh_shift,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: hb0,
        a: hb0,
        shift: 4,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: hb1,
        a: hb1,
        shift: 4,
    })?;
    let w0 = b.alloc_b32();
    let w1 = b.alloc_b32();
    b.emit(PtxOp::Lop3B32 {
        dst: w0,
        a: n0,
        b: hb0,
        c: mask_hi2,
        imm8: LOP3_IMM_A_OR_B_AND_C,
    })?;
    b.emit(PtxOp::Lop3B32 {
        dst: w1,
        a: n1,
        b: hb1,
        c: mask_hi2,
        imm8: LOP3_IMM_A_OR_B_AND_C,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: w0,
        a: w0,
        b: bias60,
    })?;
    b.emit(PtxOp::XorB32 {
        dst: w0,
        a: w0,
        b: xor80,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: w1,
        a: w1,
        b: bias60,
    })?;
    b.emit(PtxOp::XorB32 {
        dst: w1,
        a: w1,
        b: xor80,
    })?;

    let zero_i = b.alloc_b32();
    let dp = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: zero_i, imm: 0 })?;
    b.emit(PtxOp::Dp4aS32S32 {
        dst: dp,
        a: w1,
        b: q8_1,
        c: zero_i,
    })?;
    b.emit(PtxOp::Dp4aS32S32 {
        dst: dp,
        a: w0,
        b: q8_0,
        c: dp,
    })?;

    let sc_s32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: sc_s32,
        a: sc_u8,
        shift: 24,
    })?;
    b.emit(PtxOp::ShrS32Imm {
        dst: sc_s32,
        a: sc_s32,
        shift: 24,
    })?;
    let fd = b.alloc_f32();
    let fsc = b.alloc_f32();
    let fdp = b.alloc_f32();
    let ksc = b.alloc_f32();
    b.emit(PtxOp::CvtF32FromF16 { dst: fd, src: d_h })?;
    b.emit(PtxOp::CvtF32FromS32 {
        dst: fsc,
        src: sc_s32,
    })?;
    b.emit(PtxOp::CvtF32FromS32 { dst: fdp, src: dp })?;
    b.emit(PtxOp::MulF32 {
        dst: ksc,
        a: fd,
        b: fsc,
    })?;
    b.emit(PtxOp::MulF32 {
        dst: ksc,
        a: ksc,
        b: dx,
    })?;
    b.emit(PtxOp::FmaRnF32 {
        dst: acc,
        a: ksc,
        b: fdp,
        c: acc,
    })?;

    b.emit(PtxOp::AddU64Imm {
        dst: blk,
        a: blk,
        imm: 210,
    })?;
    b.emit(PtxOp::AddU64Imm {
        dst: yb,
        a: yb,
        imm: 8 * (BLOCK_Q8_1_BYTES as u64),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: bi,
        a: bi,
        imm: 1,
    })?;
    let p_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_cont,
        cmp: CmpOp::Lt,
        a: bi,
        b: nb,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_cont),
        target: lbl_loop,
    })?;
    b.exit_inner_loop()?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    emit_warp_reduce_sum_f32(b, acc)
}

fn emit_dot_q8_0_row(
    b: &mut PtxKernelBuilder,
    w_row: Reg64,
    x_q8_row: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<RegF32, PtxGenError> {
    let grp = b.alloc_b32();
    let sub = b.alloc_b32();
    let nb32 = b.alloc_b32();
    b.emit(PtxOp::ShrU32Imm {
        dst: grp,
        a: lane,
        shift: 3,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sub,
        a: lane,
        imm: 7,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb32,
        a: k_reg,
        shift: 5,
    })?;

    let w_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: w_sub_off32,
        a: sub,
        shift: 2,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: w_sub_off32,
        a: w_sub_off32,
        imm: 2,
    })?;
    let w_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: w_sub_off64,
        src: w_sub_off32,
    })?;

    let x_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: x_sub_off32,
        a: sub,
        shift: 2,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: x_sub_off32,
        a: x_sub_off32,
        imm: 8,
    })?;
    let x_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: x_sub_off64,
        src: x_sub_off32,
    })?;

    let blk = b.alloc_b64();
    let yb = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: blk,
        a: grp,
        imm: 34,
        c: w_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: yb,
        a: grp,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_q8_row,
    })?;

    let acc = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: acc,
        imm_bits: 0.0f32.to_bits(),
    })?;
    let bi = b.alloc_b32();
    b.emit(PtxOp::MovU32 { dst: bi, src: grp })?;

    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };

    let lbl_loop = format!("q80_loop_{}", tag);
    let lbl_done = format!("q80_done_{}", tag);
    let p_empty = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_empty,
        cmp: CmpOp::Ge,
        a: bi,
        b: nb32,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_empty),
        target: lbl_done.clone(),
    })?;

    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: lbl_loop.clone(),
    })?;
    let d_h = b.alloc_b16();
    b.emit(PtxOp::LdGlobalU16 {
        dst: d_h,
        addr: blk,
        offset: 0,
        ptr_kind,
        policy,
    })?;
    let w_ptr = b.alloc_b64();
    let x_ptr = b.alloc_b64();
    b.emit(PtxOp::AddU64 {
        dst: w_ptr,
        a: blk,
        b: w_sub_off64,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: x_ptr,
        a: yb,
        b: x_sub_off64,
    })?;
    let w4 = load_aligned2_u32(b, w_ptr, 0, ptr_kind, policy)?;
    let q4 = b.alloc_b32();
    let dx = b.alloc_f32();
    b.emit(PtxOp::LdGlobalU32 {
        dst: q4,
        addr: x_ptr,
        offset: 0,
        ptr_kind,
        policy: act_policy,
    })?;
    b.emit(PtxOp::LdGlobalF32 {
        dst: dx,
        addr: yb,
        offset: 0,
        ptr_kind,
        policy: act_policy,
    })?;

    let zero_i = b.alloc_b32();
    let dp = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: zero_i, imm: 0 })?;
    b.emit(PtxOp::Dp4aS32S32 {
        dst: dp,
        a: w4,
        b: q4,
        c: zero_i,
    })?;
    let dw = b.alloc_f32();
    let fdp = b.alloc_f32();
    let ksc = b.alloc_f32();
    b.emit(PtxOp::CvtF32FromF16 { dst: dw, src: d_h })?;
    b.emit(PtxOp::CvtF32FromS32 { dst: fdp, src: dp })?;
    b.emit(PtxOp::MulF32 {
        dst: ksc,
        a: dw,
        b: dx,
    })?;
    b.emit(PtxOp::FmaRnF32 {
        dst: acc,
        a: ksc,
        b: fdp,
        c: acc,
    })?;

    b.emit(PtxOp::AddU64Imm {
        dst: blk,
        a: blk,
        imm: 4 * 34,
    })?;
    b.emit(PtxOp::AddU64Imm {
        dst: yb,
        a: yb,
        imm: 4 * (BLOCK_Q8_1_BYTES as u64),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: bi,
        a: bi,
        imm: 4,
    })?;
    let p_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_cont,
        cmp: CmpOp::Lt,
        a: bi,
        b: nb32,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_cont),
        target: lbl_loop,
    })?;
    b.exit_inner_loop()?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    emit_warp_reduce_sum_f32(b, acc)
}

fn emit_dot_mxfp4_row(
    b: &mut PtxKernelBuilder,
    w_row: Reg64,
    x_q8_row: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<RegF32, PtxGenError> {
    let grp = b.alloc_b32();
    let sub = b.alloc_b32();
    let nb32 = b.alloc_b32();
    b.emit(PtxOp::ShrU32Imm {
        dst: grp,
        a: lane,
        shift: 2,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sub,
        a: lane,
        imm: 3,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb32,
        a: k_reg,
        shift: 5,
    })?;

    let w_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: w_sub_off32,
        a: sub,
        shift: 2,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: w_sub_off32,
        a: w_sub_off32,
        imm: 1,
    })?;
    let w_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: w_sub_off64,
        src: w_sub_off32,
    })?;

    let x_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: x_sub_off32,
        a: sub,
        shift: 2,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: x_sub_off32,
        a: x_sub_off32,
        imm: 8,
    })?;
    let x_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: x_sub_off64,
        src: x_sub_off32,
    })?;

    let blk = b.alloc_b64();
    let yb = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: blk,
        a: grp,
        imm: 17,
        c: w_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: yb,
        a: grp,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_q8_row,
    })?;

    let acc = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: acc,
        imm_bits: 0.0f32.to_bits(),
    })?;
    let bi = b.alloc_b32();
    b.emit(PtxOp::MovU32 { dst: bi, src: grp })?;

    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };

    let lbl_loop = format!("mxfp4_loop_{}", tag);
    let lbl_done = format!("mxfp4_done_{}", tag);
    let p_empty = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_empty,
        cmp: CmpOp::Ge,
        a: bi,
        b: nb32,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_empty),
        target: lbl_done.clone(),
    })?;

    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: lbl_loop.clone(),
    })?;
    let e_u8 = b.alloc_b32();
    b.emit(PtxOp::LdGlobalU8 {
        dst: e_u8,
        addr: blk,
        offset: 0,
        ptr_kind,
        policy,
    })?;
    let w_ptr = b.alloc_b64();
    let x_ptr = b.alloc_b64();
    b.emit(PtxOp::AddU64 {
        dst: w_ptr,
        a: blk,
        b: w_sub_off64,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: x_ptr,
        a: yb,
        b: x_sub_off64,
    })?;
    let b0 = b.alloc_b32();
    let b1 = b.alloc_b32();
    let b2 = b.alloc_b32();
    let b3 = b.alloc_b32();
    b.emit(PtxOp::LdGlobalU8 {
        dst: b0,
        addr: w_ptr,
        offset: 0,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::LdGlobalU8 {
        dst: b1,
        addr: w_ptr,
        offset: 1,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::LdGlobalU8 {
        dst: b2,
        addr: w_ptr,
        offset: 2,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::LdGlobalU8 {
        dst: b3,
        addr: w_ptr,
        offset: 3,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: b1,
        a: b1,
        shift: 8,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: b2,
        a: b2,
        shift: 16,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: b3,
        a: b3,
        shift: 24,
    })?;
    let packed = b.alloc_b32();
    b.emit(PtxOp::OrB32 {
        dst: packed,
        a: b0,
        b: b1,
    })?;
    b.emit(PtxOp::OrB32 {
        dst: packed,
        a: packed,
        b: b2,
    })?;
    b.emit(PtxOp::OrB32 {
        dst: packed,
        a: packed,
        b: b3,
    })?;

    let w_lo = emit_mxfp4_nibbles4_to_i8x4(b, packed)?;
    let packed_hi = b.alloc_b32();
    b.emit(PtxOp::ShrU32Imm {
        dst: packed_hi,
        a: packed,
        shift: 4,
    })?;
    let w_hi = emit_mxfp4_nibbles4_to_i8x4(b, packed_hi)?;

    let q_lo = b.alloc_b32();
    let q_hi = b.alloc_b32();
    let dx = b.alloc_f32();
    b.emit(PtxOp::LdGlobalU32 {
        dst: q_lo,
        addr: x_ptr,
        offset: 0,
        ptr_kind,
        policy: act_policy,
    })?;
    b.emit(PtxOp::LdGlobalU32 {
        dst: q_hi,
        addr: x_ptr,
        offset: 16,
        ptr_kind,
        policy: act_policy,
    })?;
    b.emit(PtxOp::LdGlobalF32 {
        dst: dx,
        addr: yb,
        offset: 0,
        ptr_kind,
        policy: act_policy,
    })?;

    let zero_i = b.alloc_b32();
    let dp = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: zero_i, imm: 0 })?;
    b.emit(PtxOp::Dp4aS32S32 {
        dst: dp,
        a: w_lo,
        b: q_lo,
        c: zero_i,
    })?;
    b.emit(PtxOp::Dp4aS32S32 {
        dst: dp,
        a: w_hi,
        b: q_hi,
        c: dp,
    })?;

    let dw = emit_e8m0_to_fp32_half(b, e_u8)?;
    let fdp = b.alloc_f32();
    let ksc = b.alloc_f32();
    b.emit(PtxOp::CvtF32FromS32 { dst: fdp, src: dp })?;
    b.emit(PtxOp::MulF32 {
        dst: ksc,
        a: dw,
        b: dx,
    })?;
    b.emit(PtxOp::FmaRnF32 {
        dst: acc,
        a: ksc,
        b: fdp,
        c: acc,
    })?;

    b.emit(PtxOp::AddU64Imm {
        dst: blk,
        a: blk,
        imm: 8 * 17,
    })?;
    b.emit(PtxOp::AddU64Imm {
        dst: yb,
        a: yb,
        imm: 8 * (BLOCK_Q8_1_BYTES as u64),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: bi,
        a: bi,
        imm: 8,
    })?;
    let p_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_cont,
        cmp: CmpOp::Lt,
        a: bi,
        b: nb32,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_cont),
        target: lbl_loop,
    })?;
    b.exit_inner_loop()?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    emit_warp_reduce_sum_f32(b, acc)
}

fn emit_dot_bf16_row(
    b: &mut PtxKernelBuilder,
    w_row: Reg64,
    x_f32_row: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<RegF32, PtxGenError> {
    let acc = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: acc,
        imm_bits: 0.0f32.to_bits(),
    })?;
    let ki = b.alloc_b32();
    b.emit(PtxOp::MovU32 {
        dst: ki,
        src: lane,
    })?;
    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };
    let lbl_loop = format!("bf16_loop_{}", tag);
    let lbl_done = format!("bf16_done_{}", tag);
    let p_empty = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_empty,
        cmp: CmpOp::Ge,
        a: ki,
        b: k_reg,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_empty),
        target: lbl_done.clone(),
    })?;

    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: lbl_loop.clone(),
    })?;
    let w_ptr = b.alloc_b64();
    let x_ptr = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: w_ptr,
        a: ki,
        imm: 2,
        c: w_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: x_ptr,
        a: ki,
        imm: 4,
        c: x_f32_row,
    })?;
    let w_h = b.alloc_b16();
    let z_h = b.alloc_b16();
    let z32 = b.alloc_b32();
    let w32 = b.alloc_b32();
    let wf = b.alloc_f32();
    let xf = b.alloc_f32();
    b.emit(PtxOp::MovU32Imm { dst: z32, imm: 0 })?;
    let dummy_h = b.alloc_b16();
    b.emit(PtxOp::UnpackB32ToB16 {
        lo: z_h,
        hi: dummy_h,
        src: z32,
    })?;
    b.emit(PtxOp::LdGlobalU16 {
        dst: w_h,
        addr: w_ptr,
        offset: 0,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::PackB16ToB32 {
        dst: w32,
        lo: z_h,
        hi: w_h,
    })?;
    b.emit(PtxOp::MovF32FromB32 { dst: wf, src: w32 })?;
    b.emit(PtxOp::LdGlobalF32 {
        dst: xf,
        addr: x_ptr,
        offset: 0,
        ptr_kind,
        policy: act_policy,
    })?;
    b.emit(PtxOp::FmaRnF32 {
        dst: acc,
        a: wf,
        b: xf,
        c: acc,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: ki,
        a: ki,
        imm: 32,
    })?;
    let p_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_cont,
        cmp: CmpOp::Lt,
        a: ki,
        b: k_reg,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_cont),
        target: lbl_loop,
    })?;
    b.exit_inner_loop()?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    emit_warp_reduce_sum_f32(b, acc)
}

fn emit_dot_quant_row(
    b: &mut PtxKernelBuilder,
    quant: QuantFormat,
    w_row: Reg64,
    x_row: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    prefetch_stages: u8,
    tag: &str,
) -> Result<RegF32, PtxGenError> {
    match quant {
        QuantFormat::Q4K => {
            emit_dot_q4_k_row(b, w_row, x_row, k_reg, lane, ptr_kind, policy, prefetch_stages, tag)
        }
        QuantFormat::Q5K => emit_dot_q5_k_row(b, w_row, x_row, k_reg, lane, ptr_kind, policy, tag),
        QuantFormat::Q6K => emit_dot_q6_k_row(b, w_row, x_row, k_reg, lane, ptr_kind, policy, tag),
        QuantFormat::Q8_0 | QuantFormat::Iq2Xxs | QuantFormat::Iq1M => {
            emit_dot_q8_0_row(b, w_row, x_row, k_reg, lane, ptr_kind, policy, tag)
        }
        QuantFormat::Mxfp4 => {
            emit_dot_mxfp4_row(b, w_row, x_row, k_reg, lane, ptr_kind, policy, tag)
        }
        QuantFormat::Bf16 => emit_dot_bf16_row(b, w_row, x_row, k_reg, lane, ptr_kind, policy, tag),
    }
}

fn emit_dot_q4_k_pair_mt(
    b: &mut PtxKernelBuilder,
    w_row0: Reg64,
    w_row1: Option<(Reg64, Option<Pred>)>,
    x_base_m0: Reg64,
    x_row_stride: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    mc: Reg32,
    reg_m: usize,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<(Vec<RegF32>, Option<Vec<RegF32>>), PtxGenError> {
    let half = b.alloc_b32();
    let h_lane = b.alloc_b32();
    let grp64 = b.alloc_b32();
    let sub = b.alloc_b32();
    let ib_lo = b.alloc_b32();
    let ib_hi = b.alloc_b32();
    let nb = b.alloc_b32();
    let nb_even = b.alloc_b32();
    let p_sub0 = b.alloc_pred();
    let qv_lane_off = b.alloc_b64();
    let q8_sub_off = b.alloc_b64();

    b.emit(PtxOp::ShrU32Imm {
        dst: half,
        a: lane,
        shift: 4,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: h_lane,
        a: lane,
        imm: 15,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: grp64,
        a: h_lane,
        shift: 2,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sub,
        a: h_lane,
        imm: 3,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: ib_lo,
        a: grp64,
        shift: 1,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: ib_hi,
        a: ib_lo,
        imm: 1,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb,
        a: k_reg,
        shift: 8,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: nb_even,
        a: nb,
        imm: 0xffff_fffe,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_sub0,
        cmp: CmpOp::Eq,
        a: sub,
        imm: 0,
    })?;

    let qv_byte_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: qv_byte_off32,
        a: h_lane,
        shift: 3,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: qv_byte_off32,
        a: qv_byte_off32,
        imm: 16,
    })?;
    b.emit(PtxOp::CvtU64FromU32 {
        dst: qv_lane_off,
        src: qv_byte_off32,
    })?;

    let q8_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: q8_sub_off32,
        a: sub,
        shift: 3,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: q8_sub_off32,
        a: q8_sub_off32,
        imm: 8,
    })?;
    b.emit(PtxOp::CvtU64FromU32 {
        dst: q8_sub_off,
        src: q8_sub_off32,
    })?;

    let blk0 = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: blk0,
        a: half,
        imm: 144,
        c: w_row0,
    })?;

    let blk1_opt = if let Some((w1, p_r1)) = w_row1 {
        let w1_safe = if let Some(p) = p_r1 {
            let s = b.alloc_b64();
            b.emit(PtxOp::SelpB64 {
                dst: s,
                a: w1,
                b: w_row0,
                pred: p,
            })?;
            s
        } else {
            w1
        };
        let b1 = b.alloc_b64();
        b.emit(PtxOp::MadWideU32Imm {
            dst: b1,
            a: half,
            imm: 144,
            c: w1_safe,
        })?;
        Some(b1)
    } else {
        None
    };

    let half_x8 = b.alloc_b32();
    let yb_idx = b.alloc_b32();
    let yb0 = b.alloc_b64();
    b.emit(PtxOp::ShlB32Imm {
        dst: half_x8,
        a: half,
        shift: 3,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: yb_idx,
        a: half_x8,
        b: ib_lo,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: yb0,
        a: yb_idx,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_base_m0,
    })?;

    let mut acc0 = Vec::with_capacity(reg_m);
    for _ in 0..reg_m {
        let a = b.alloc_f32();
        b.emit(PtxOp::MovF32Imm {
            dst: a,
            imm_bits: 0.0f32.to_bits(),
        })?;
        acc0.push(a);
    }
    let acc1 = if blk1_opt.is_some() {
        let mut v = Vec::with_capacity(reg_m);
        for _ in 0..reg_m {
            let a = b.alloc_f32();
            b.emit(PtxOp::MovF32Imm {
                dst: a,
                imm_bits: 0.0f32.to_bits(),
            })?;
            v.push(a);
        }
        Some(v)
    } else {
        None
    };

    let mut p_m_valid = Vec::with_capacity(reg_m.saturating_sub(1));
    for mi in 1..reg_m {
        let pm = b.alloc_pred();
        b.emit(PtxOp::SetpS32Imm {
            dst: pm,
            cmp: CmpOp::Gt,
            a: mc,
            imm: mi as i32,
        })?;
        p_m_valid.push(pm);
    }

    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };

    let zero_i = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: zero_i, imm: 0 })?;

    let emit_step = |b: &mut PtxKernelBuilder,
                     c_blk0: Reg64,
                     c_blk1: Option<Reg64>,
                     c_yb0: Reg64,
                     step_tag: &str|
     -> Result<(), PtxGenError> {
        let h0_0 = b.alloc_b32();
        let h0_1 = b.alloc_b32();
        let h0_2 = b.alloc_b32();
        let h0_3 = b.alloc_b32();
        let qv0_0 = b.alloc_b32();
        let qv0_1 = b.alloc_b32();
        let qv0_ptr = b.alloc_b64();
        b.emit(PtxOp::AddU64 {
            dst: qv0_ptr,
            a: c_blk0,
            b: qv_lane_off,
        })?;
        b.emit(PtxOp::LdGlobalV4U32 {
            d0: h0_0,
            d1: h0_1,
            d2: h0_2,
            d3: h0_3,
            addr: c_blk0,
            offset: 0,
            ptr_kind,
            policy,
        })?;
        b.emit(PtxOp::LdGlobalV2U32 {
            d0: qv0_0,
            d1: qv0_1,
            addr: qv0_ptr,
            offset: 0,
            ptr_kind,
            policy,
        })?;

        let r1_raw = if let Some(b1) = c_blk1 {
            let h1_0 = b.alloc_b32();
            let h1_1 = b.alloc_b32();
            let h1_2 = b.alloc_b32();
            let h1_3 = b.alloc_b32();
            let qv1_0 = b.alloc_b32();
            let qv1_1 = b.alloc_b32();
            let qv1_ptr = b.alloc_b64();
            b.emit(PtxOp::AddU64 {
                dst: qv1_ptr,
                a: b1,
                b: qv_lane_off,
            })?;
            b.emit(PtxOp::LdGlobalV4U32 {
                d0: h1_0,
                d1: h1_1,
                d2: h1_2,
                d3: h1_3,
                addr: b1,
                offset: 0,
                ptr_kind,
                policy,
            })?;
            b.emit(PtxOp::LdGlobalV2U32 {
                d0: qv1_0,
                d1: qv1_1,
                addr: qv1_ptr,
                offset: 0,
                ptr_kind,
                policy,
            })?;
            Some((h1_0, h1_1, h1_2, h1_3, qv1_0, qv1_1))
        } else {
            None
        };

        let decode_q4_row = |b: &mut PtxKernelBuilder,
                             ch0: Reg32,
                             ch1: Reg32,
                             ch2: Reg32,
                             ch3: Reg32,
                             cqv0: Reg32,
                             cqv1: Reg32|
         -> Result<(Reg32, Reg32, Reg32, Reg32, RegF32, RegF32, RegF32, RegF32), PtxGenError> {
            let wlo0 = b.alloc_b32();
            let wlo1 = b.alloc_b32();
            let whi0 = b.alloc_b32();
            let whi1 = b.alloc_b32();
            b.emit(PtxOp::AndB32Imm {
                dst: wlo0,
                a: cqv0,
                imm: 0x0f0f_0f0f,
            })?;
            b.emit(PtxOp::AndB32Imm {
                dst: wlo1,
                a: cqv1,
                imm: 0x0f0f_0f0f,
            })?;
            b.emit(PtxOp::ShrU32Imm {
                dst: whi0,
                a: cqv0,
                shift: 4,
            })?;
            b.emit(PtxOp::ShrU32Imm {
                dst: whi1,
                a: cqv1,
                shift: 4,
            })?;
            b.emit(PtxOp::AndB32Imm {
                dst: whi0,
                a: whi0,
                imm: 0x0f0f_0f0f,
            })?;
            b.emit(PtxOp::AndB32Imm {
                dst: whi1,
                a: whi1,
                imm: 0x0f0f_0f0f,
            })?;
            let hd = b.alloc_b16();
            let hmin = b.alloc_b16();
            let fd = b.alloc_f32();
            let fdmin = b.alloc_f32();
            b.emit(PtxOp::UnpackB32ToB16 {
                lo: hd,
                hi: hmin,
                src: ch0,
            })?;
            b.emit(PtxOp::CvtF32FromF16 { dst: fd, src: hd })?;
            b.emit(PtxOp::CvtF32FromF16 {
                dst: fdmin,
                src: hmin,
            })?;
            let (sc_lo, mn_lo) = emit_q4_k_scale_min(b, ib_lo, ch1, ch2, ch3)?;
            let (sc_hi, mn_hi) = emit_q4_k_scale_min(b, ib_hi, ch1, ch2, ch3)?;
            let f_sclo = b.alloc_f32();
            let f_schi = b.alloc_f32();
            let f_mnlo = b.alloc_f32();
            let f_mnhi = b.alloc_f32();
            let dsc_lo = b.alloc_f32();
            let dsc_hi = b.alloc_f32();
            let neg_dmin = b.alloc_f32();
            let dmn_lo = b.alloc_f32();
            let dmn_hi = b.alloc_f32();
            b.emit(PtxOp::CvtF32FromU32 {
                dst: f_sclo,
                src: sc_lo,
            })?;
            b.emit(PtxOp::CvtF32FromU32 {
                dst: f_schi,
                src: sc_hi,
            })?;
            b.emit(PtxOp::CvtF32FromU32 {
                dst: f_mnlo,
                src: mn_lo,
            })?;
            b.emit(PtxOp::CvtF32FromU32 {
                dst: f_mnhi,
                src: mn_hi,
            })?;
            b.emit(PtxOp::MulF32 {
                dst: dsc_lo,
                a: fd,
                b: f_sclo,
            })?;
            b.emit(PtxOp::MulF32 {
                dst: dsc_hi,
                a: fd,
                b: f_schi,
            })?;
            b.emit(PtxOp::NegF32 {
                dst: neg_dmin,
                src: fdmin,
            })?;
            b.emit(PtxOp::MulF32 {
                dst: dmn_lo,
                a: neg_dmin,
                b: f_mnlo,
            })?;
            b.emit(PtxOp::MulF32 {
                dst: dmn_hi,
                a: neg_dmin,
                b: f_mnhi,
            })?;
            Ok((wlo0, wlo1, whi0, whi1, dsc_lo, dsc_hi, dmn_lo, dmn_hi))
        };

        let (w0_lo0, w0_lo1, w0_hi0, w0_hi1, dsc0_lo, dsc0_hi, dmn0_lo, dmn0_hi) =
            decode_q4_row(b, h0_0, h0_1, h0_2, h0_3, qv0_0, qv0_1)?;
        let r1_dec = if let Some((h1_0, h1_1, h1_2, h1_3, qv1_0, qv1_1)) = r1_raw {
            Some(decode_q4_row(b, h1_0, h1_1, h1_2, h1_3, qv1_0, qv1_1)?)
        } else {
            None
        };

        let lbl_m_done = format!("q4k_pm_mdone_{}_{}", tag, step_tag);
        let yb_cur = b.alloc_b64();
        b.emit(PtxOp::MovU64 {
            dst: yb_cur,
            src: c_yb0,
        })?;
        for mi in 0..reg_m {
            if mi > 0 {
                b.emit(PtxOp::BraPred {
                    guard: PredGuard::if_false(p_m_valid[mi - 1]),
                    target: lbl_m_done.clone(),
                })?;
                b.emit(PtxOp::AddU64 {
                    dst: yb_cur,
                    a: yb_cur,
                    b: x_row_stride,
                })?;
            }
            let q8_lo_ptr = b.alloc_b64();
            let q8_hi_ptr = b.alloc_b64();
            b.emit(PtxOp::AddU64 {
                dst: q8_lo_ptr,
                a: yb_cur,
                b: q8_sub_off,
            })?;
            b.emit(PtxOp::AddU64Imm {
                dst: q8_hi_ptr,
                a: q8_lo_ptr,
                imm: BLOCK_Q8_1_BYTES as u64,
            })?;
            let q8_lo0 = b.alloc_b32();
            let q8_lo1 = b.alloc_b32();
            let ds_lo0 = b.alloc_f32();
            let ds_lo1 = b.alloc_f32();
            let q8_hi0 = b.alloc_b32();
            let q8_hi1 = b.alloc_b32();
            let ds_hi0 = b.alloc_f32();
            let ds_hi1 = b.alloc_f32();
            b.emit(PtxOp::LdGlobalV2U32 {
                d0: q8_lo0,
                d1: q8_lo1,
                addr: q8_lo_ptr,
                offset: 0,
                ptr_kind,
                policy: act_policy,
            })?;
            b.emit(PtxOp::LdGlobalV2F32 {
                d0: ds_lo0,
                d1: ds_lo1,
                addr: yb_cur,
                offset: 0,
                ptr_kind,
                policy: act_policy,
            })?;
            b.emit(PtxOp::LdGlobalV2U32 {
                d0: q8_hi0,
                d1: q8_hi1,
                addr: q8_hi_ptr,
                offset: 0,
                ptr_kind,
                policy: act_policy,
            })?;
            b.emit(PtxOp::LdGlobalV2F32 {
                d0: ds_hi0,
                d1: ds_hi1,
                addr: yb_cur,
                offset: BLOCK_Q8_1_BYTES as i32,
                ptr_kind,
                policy: act_policy,
            })?;

            let accum_row = |b: &mut PtxKernelBuilder,
                                 acc_r: RegF32,
                                 wlo0: Reg32,
                                 wlo1: Reg32,
                                 whi0: Reg32,
                                 whi1: Reg32,
                                 dsc_lo: RegF32,
                                 dsc_hi: RegF32,
                                 dmn_lo: RegF32,
                                 dmn_hi: RegF32|
             -> Result<(), PtxGenError> {
                let dp_lo = b.alloc_b32();
                let dp_hi = b.alloc_b32();
                b.emit(PtxOp::Dp4aU32S32 {
                    dst: dp_lo,
                    a: wlo1,
                    b: q8_lo1,
                    c: zero_i,
                })?;
                b.emit(PtxOp::Dp4aU32S32 {
                    dst: dp_lo,
                    a: wlo0,
                    b: q8_lo0,
                    c: dp_lo,
                })?;
                b.emit(PtxOp::Dp4aU32S32 {
                    dst: dp_hi,
                    a: whi1,
                    b: q8_hi1,
                    c: zero_i,
                })?;
                b.emit(PtxOp::Dp4aU32S32 {
                    dst: dp_hi,
                    a: whi0,
                    b: q8_hi0,
                    c: dp_hi,
                })?;
                let f_dplo = b.alloc_f32();
                let f_dphi = b.alloc_f32();
                let k_lo = b.alloc_f32();
                let k_hi = b.alloc_f32();
                b.emit(PtxOp::CvtF32FromS32 {
                    dst: f_dplo,
                    src: dp_lo,
                })?;
                b.emit(PtxOp::CvtF32FromS32 {
                    dst: f_dphi,
                    src: dp_hi,
                })?;
                b.emit(PtxOp::MulF32 {
                    dst: k_lo,
                    a: dsc_lo,
                    b: ds_lo0,
                })?;
                b.emit(PtxOp::FmaRnF32 {
                    dst: acc_r,
                    a: k_lo,
                    b: f_dplo,
                    c: acc_r,
                })?;
                b.emit(PtxOp::MulF32 {
                    dst: k_hi,
                    a: dsc_hi,
                    b: ds_hi0,
                })?;
                b.emit(PtxOp::FmaRnF32 {
                    dst: acc_r,
                    a: k_hi,
                    b: f_dphi,
                    c: acc_r,
                })?;
                b.emit_pred(
                    PredGuard::if_true(p_sub0),
                    PtxOp::FmaRnF32 {
                        dst: acc_r,
                        a: dmn_lo,
                        b: ds_lo1,
                        c: acc_r,
                    },
                )?;
                b.emit_pred(
                    PredGuard::if_true(p_sub0),
                    PtxOp::FmaRnF32 {
                        dst: acc_r,
                        a: dmn_hi,
                        b: ds_hi1,
                        c: acc_r,
                    },
                )?;
                Ok(())
            };

            accum_row(
                b, acc0[mi], w0_lo0, w0_lo1, w0_hi0, w0_hi1, dsc0_lo, dsc0_hi, dmn0_lo, dmn0_hi,
            )?;
            if let (Some(ref a1), Some((w1_lo0, w1_lo1, w1_hi0, w1_hi1, dsc1_lo, dsc1_hi, dmn1_lo, dmn1_hi))) =
                (&acc1, r1_dec)
            {
                accum_row(
                    b, a1[mi], w1_lo0, w1_lo1, w1_hi0, w1_hi1, dsc1_lo, dsc1_hi, dmn1_lo, dmn1_hi,
                )?;
            }
        }
        if reg_m > 1 {
            b.emit(PtxOp::Label { name: lbl_m_done })?;
        }
        Ok(())
    };

    let b0 = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: b0, imm: 0 })?;
    let lbl_loop = format!("q4k_pm_loop_{}", tag);
    let lbl_tail = format!("q4k_pm_tail_{}", tag);
    let lbl_done = format!("q4k_pm_done_{}", tag);

    let p_no_even = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_no_even,
        cmp: CmpOp::Ge,
        a: b0,
        b: nb_even,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_no_even),
        target: lbl_tail.clone(),
    })?;

    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: lbl_loop.clone(),
    })?;
    emit_step(b, blk0, blk1_opt, yb0, "m")?;
    b.emit(PtxOp::AddU64Imm {
        dst: blk0,
        a: blk0,
        imm: 288,
    })?;
    if let Some(b1) = blk1_opt {
        b.emit(PtxOp::AddU64Imm {
            dst: b1,
            a: b1,
            imm: 288,
        })?;
    }
    b.emit(PtxOp::AddU64Imm {
        dst: yb0,
        a: yb0,
        imm: 16 * (BLOCK_Q8_1_BYTES as u64),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: b0,
        a: b0,
        imm: 2,
    })?;
    let p_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_cont,
        cmp: CmpOp::Lt,
        a: b0,
        b: nb_even,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_cont),
        target: lbl_loop,
    })?;
    b.exit_inner_loop()?;

    b.emit(PtxOp::Label { name: lbl_tail })?;
    let nb_odd = b.alloc_b32();
    let p_odd = b.alloc_pred();
    let p_half0 = b.alloc_pred();
    let p_do_tail = b.alloc_pred();
    b.emit(PtxOp::AndB32Imm {
        dst: nb_odd,
        a: nb,
        imm: 1,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_odd,
        cmp: CmpOp::Ne,
        a: nb_odd,
        imm: 0,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_half0,
        cmp: CmpOp::Eq,
        a: half,
        imm: 0,
    })?;
    b.emit(PtxOp::AndPred {
        dst: p_do_tail,
        a: p_odd,
        b: p_half0,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_false(p_do_tail),
        target: lbl_done.clone(),
    })?;
    emit_step(b, blk0, blk1_opt, yb0, "t")?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    let mut out0 = Vec::with_capacity(reg_m);
    for a in acc0 {
        out0.push(emit_warp_reduce_sum_f32(b, a)?);
    }
    let out1 = if let Some(v1) = acc1 {
        let mut r1 = Vec::with_capacity(reg_m);
        for a in v1 {
            r1.push(emit_warp_reduce_sum_f32(b, a)?);
        }
        Some(r1)
    } else {
        None
    };
    Ok((out0, out1))
}

fn emit_dot_q5_k_pair_mt(
    b: &mut PtxKernelBuilder,
    w_row0: Reg64,
    w_row1: Option<(Reg64, Option<Pred>)>,
    x_base_m0: Reg64,
    x_row_stride: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    mc: Reg32,
    reg_m: usize,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<(Vec<RegF32>, Option<Vec<RegF32>>), PtxGenError> {
    let ib = b.alloc_b32();
    let sub = b.alloc_b32();
    let grp64 = b.alloc_b32();
    let is_hi = b.alloc_b32();
    let nb = b.alloc_b32();
    let p_sub0 = b.alloc_pred();
    let p_hi = b.alloc_pred();

    b.emit(PtxOp::ShrU32Imm {
        dst: ib,
        a: lane,
        shift: 2,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sub,
        a: lane,
        imm: 3,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: grp64,
        a: ib,
        shift: 1,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: is_hi,
        a: ib,
        imm: 1,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb,
        a: k_reg,
        shift: 8,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_sub0,
        cmp: CmpOp::Eq,
        a: sub,
        imm: 0,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_hi,
        cmp: CmpOp::Ne,
        a: is_hi,
        imm: 0,
    })?;

    let qs_off32 = b.alloc_b32();
    let sub8 = b.alloc_b32();
    let grp32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: grp32,
        a: grp64,
        shift: 5,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: sub8,
        a: sub,
        shift: 3,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: qs_off32,
        a: grp32,
        b: sub8,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: qs_off32,
        a: qs_off32,
        imm: 48,
    })?;
    let qs_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: qs_off64,
        src: qs_off32,
    })?;

    let qh_off32 = b.alloc_b32();
    b.emit(PtxOp::AddU32Imm {
        dst: qh_off32,
        a: sub8,
        imm: 16,
    })?;
    let qh_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: qh_off64,
        src: qh_off32,
    })?;

    let q8_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::AddU32Imm {
        dst: q8_sub_off32,
        a: sub8,
        imm: 8,
    })?;
    let q8_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: q8_sub_off64,
        src: q8_sub_off32,
    })?;

    let blk0 = b.alloc_b64();
    b.emit(PtxOp::MovU64 {
        dst: blk0,
        src: w_row0,
    })?;
    let blk1_opt = if let Some((w1, p_r1)) = w_row1 {
        let b1 = b.alloc_b64();
        if let Some(p) = p_r1 {
            b.emit(PtxOp::SelpB64 {
                dst: b1,
                a: w1,
                b: w_row0,
                pred: p,
            })?;
        } else {
            b.emit(PtxOp::MovU64 { dst: b1, src: w1 })?;
        }
        Some(b1)
    } else {
        None
    };

    let yb0 = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: yb0,
        a: ib,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_base_m0,
    })?;

    let mut acc0 = Vec::with_capacity(reg_m);
    for _ in 0..reg_m {
        let a = b.alloc_f32();
        b.emit(PtxOp::MovF32Imm {
            dst: a,
            imm_bits: 0.0f32.to_bits(),
        })?;
        acc0.push(a);
    }
    let acc1 = if blk1_opt.is_some() {
        let mut v = Vec::with_capacity(reg_m);
        for _ in 0..reg_m {
            let a = b.alloc_f32();
            b.emit(PtxOp::MovF32Imm {
                dst: a,
                imm_bits: 0.0f32.to_bits(),
            })?;
            v.push(a);
        }
        Some(v)
    } else {
        None
    };

    let mut p_m_valid = Vec::with_capacity(reg_m.saturating_sub(1));
    for mi in 1..reg_m {
        let pm = b.alloc_pred();
        b.emit(PtxOp::SetpS32Imm {
            dst: pm,
            cmp: CmpOp::Gt,
            a: mc,
            imm: mi as i32,
        })?;
        p_m_valid.push(pm);
    }

    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };
    let mask_bit4 = b.alloc_b32();
    let zero_i = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm {
        dst: mask_bit4,
        imm: 0x1010_1010,
    })?;
    b.emit(PtxOp::MovU32Imm { dst: zero_i, imm: 0 })?;

    let bi = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: bi, imm: 0 })?;
    let lbl_loop = format!("q5k_pm_loop_{}", tag);
    let lbl_done = format!("q5k_pm_done_{}", tag);
    let lbl_m_done = format!("q5k_pm_mdone_{}", tag);

    let p_empty = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_empty,
        cmp: CmpOp::Ge,
        a: bi,
        b: nb,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_empty),
        target: lbl_done.clone(),
    })?;

    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: lbl_loop.clone(),
    })?;

    let load_decode_q5 = |b: &mut PtxKernelBuilder,
                          c_blk: Reg64|
     -> Result<(Reg32, Reg32, RegF32, RegF32), PtxGenError> {
        let h0 = b.alloc_b32();
        let h1 = b.alloc_b32();
        let h2 = b.alloc_b32();
        let h3 = b.alloc_b32();
        let qs_ptr = b.alloc_b64();
        let qh_ptr = b.alloc_b64();
        let qv0 = b.alloc_b32();
        let qv1 = b.alloc_b32();
        let qh0 = b.alloc_b32();
        let qh1 = b.alloc_b32();
        b.emit(PtxOp::AddU64 {
            dst: qs_ptr,
            a: c_blk,
            b: qs_off64,
        })?;
        b.emit(PtxOp::AddU64 {
            dst: qh_ptr,
            a: c_blk,
            b: qh_off64,
        })?;
        b.emit(PtxOp::LdGlobalV4U32 {
            d0: h0,
            d1: h1,
            d2: h2,
            d3: h3,
            addr: c_blk,
            offset: 0,
            ptr_kind,
            policy,
        })?;
        b.emit(PtxOp::LdGlobalV2U32 {
            d0: qv0,
            d1: qv1,
            addr: qs_ptr,
            offset: 0,
            ptr_kind,
            policy,
        })?;
        b.emit(PtxOp::LdGlobalV2U32 {
            d0: qh0,
            d1: qh1,
            addr: qh_ptr,
            offset: 0,
            ptr_kind,
            policy,
        })?;
        let qv0_hi = b.alloc_b32();
        let qv1_hi = b.alloc_b32();
        let n0 = b.alloc_b32();
        let n1 = b.alloc_b32();
        b.emit(PtxOp::ShrU32Imm {
            dst: qv0_hi,
            a: qv0,
            shift: 4,
        })?;
        b.emit(PtxOp::ShrU32Imm {
            dst: qv1_hi,
            a: qv1,
            shift: 4,
        })?;
        b.emit(PtxOp::SelpB32 {
            dst: n0,
            a: qv0_hi,
            b: qv0,
            pred: p_hi,
        })?;
        b.emit(PtxOp::SelpB32 {
            dst: n1,
            a: qv1_hi,
            b: qv1,
            pred: p_hi,
        })?;
        b.emit(PtxOp::AndB32Imm {
            dst: n0,
            a: n0,
            imm: 0x0f0f_0f0f,
        })?;
        b.emit(PtxOp::AndB32Imm {
            dst: n1,
            a: n1,
            imm: 0x0f0f_0f0f,
        })?;
        let hb0 = b.alloc_b32();
        let hb1 = b.alloc_b32();
        b.emit(PtxOp::ShrU32 {
            dst: hb0,
            a: qh0,
            shift: ib,
        })?;
        b.emit(PtxOp::ShrU32 {
            dst: hb1,
            a: qh1,
            shift: ib,
        })?;
        b.emit(PtxOp::ShlB32Imm {
            dst: hb0,
            a: hb0,
            shift: 4,
        })?;
        b.emit(PtxOp::ShlB32Imm {
            dst: hb1,
            a: hb1,
            shift: 4,
        })?;
        let w0 = b.alloc_b32();
        let w1 = b.alloc_b32();
        b.emit(PtxOp::Lop3B32 {
            dst: w0,
            a: n0,
            b: hb0,
            c: mask_bit4,
            imm8: LOP3_IMM_A_OR_B_AND_C,
        })?;
        b.emit(PtxOp::Lop3B32 {
            dst: w1,
            a: n1,
            b: hb1,
            c: mask_bit4,
            imm8: LOP3_IMM_A_OR_B_AND_C,
        })?;
        let hd = b.alloc_b16();
        let hmin = b.alloc_b16();
        let fd = b.alloc_f32();
        let fdmin = b.alloc_f32();
        b.emit(PtxOp::UnpackB32ToB16 {
            lo: hd,
            hi: hmin,
            src: h0,
        })?;
        b.emit(PtxOp::CvtF32FromF16 { dst: fd, src: hd })?;
        b.emit(PtxOp::CvtF32FromF16 {
            dst: fdmin,
            src: hmin,
        })?;
        let (sc, mn) = emit_q4_k_scale_min(b, ib, h1, h2, h3)?;
        let fsc = b.alloc_f32();
        let fmn = b.alloc_f32();
        let dsc = b.alloc_f32();
        let neg_dmin = b.alloc_f32();
        let dmn = b.alloc_f32();
        b.emit(PtxOp::CvtF32FromU32 { dst: fsc, src: sc })?;
        b.emit(PtxOp::CvtF32FromU32 { dst: fmn, src: mn })?;
        b.emit(PtxOp::MulF32 {
            dst: dsc,
            a: fd,
            b: fsc,
        })?;
        b.emit(PtxOp::NegF32 {
            dst: neg_dmin,
            src: fdmin,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: dmn,
            a: neg_dmin,
            b: fmn,
        })?;
        Ok((w0, w1, dsc, dmn))
    };

    let (w0_0, w0_1, dsc0, dmn0) = load_decode_q5(b, blk0)?;
    let r1_dec = if let Some(b1) = blk1_opt {
        Some(load_decode_q5(b, b1)?)
    } else {
        None
    };

    let yb_cur = b.alloc_b64();
    b.emit(PtxOp::MovU64 {
        dst: yb_cur,
        src: yb0,
    })?;
    for mi in 0..reg_m {
        if mi > 0 {
            b.emit(PtxOp::BraPred {
                guard: PredGuard::if_false(p_m_valid[mi - 1]),
                target: lbl_m_done.clone(),
            })?;
            b.emit(PtxOp::AddU64 {
                dst: yb_cur,
                a: yb_cur,
                b: x_row_stride,
            })?;
        }
        let q8_ptr = b.alloc_b64();
        b.emit(PtxOp::AddU64 {
            dst: q8_ptr,
            a: yb_cur,
            b: q8_sub_off64,
        })?;
        let q8_0 = b.alloc_b32();
        let q8_1 = b.alloc_b32();
        let ds0 = b.alloc_f32();
        let ds1 = b.alloc_f32();
        b.emit(PtxOp::LdGlobalV2U32 {
            d0: q8_0,
            d1: q8_1,
            addr: q8_ptr,
            offset: 0,
            ptr_kind,
            policy: act_policy,
        })?;
        b.emit(PtxOp::LdGlobalV2F32 {
            d0: ds0,
            d1: ds1,
            addr: yb_cur,
            offset: 0,
            ptr_kind,
            policy: act_policy,
        })?;
        let accum_q5 = |b: &mut PtxKernelBuilder,
                            acc_r: RegF32,
                            w0: Reg32,
                            w1: Reg32,
                            dsc: RegF32,
                            dmn: RegF32|
         -> Result<(), PtxGenError> {
            let dp = b.alloc_b32();
            let fdp = b.alloc_f32();
            let ksc = b.alloc_f32();
            b.emit(PtxOp::Dp4aU32S32 {
                dst: dp,
                a: w1,
                b: q8_1,
                c: zero_i,
            })?;
            b.emit(PtxOp::Dp4aU32S32 {
                dst: dp,
                a: w0,
                b: q8_0,
                c: dp,
            })?;
            b.emit(PtxOp::CvtF32FromS32 { dst: fdp, src: dp })?;
            b.emit(PtxOp::MulF32 {
                dst: ksc,
                a: dsc,
                b: ds0,
            })?;
            b.emit(PtxOp::FmaRnF32 {
                dst: acc_r,
                a: ksc,
                b: fdp,
                c: acc_r,
            })?;
            b.emit_pred(
                PredGuard::if_true(p_sub0),
                PtxOp::FmaRnF32 {
                    dst: acc_r,
                    a: dmn,
                    b: ds1,
                    c: acc_r,
                },
            )?;
            Ok(())
        };
        accum_q5(b, acc0[mi], w0_0, w0_1, dsc0, dmn0)?;
        if let (Some(ref a1), Some((w1_0, w1_1, dsc1, dmn1))) = (&acc1, r1_dec) {
            accum_q5(b, a1[mi], w1_0, w1_1, dsc1, dmn1)?;
        }
    }
    if reg_m > 1 {
        b.emit(PtxOp::Label { name: lbl_m_done })?;
    }

    b.emit(PtxOp::AddU64Imm {
        dst: blk0,
        a: blk0,
        imm: 176,
    })?;
    if let Some(b1) = blk1_opt {
        b.emit(PtxOp::AddU64Imm {
            dst: b1,
            a: b1,
            imm: 176,
        })?;
    }
    b.emit(PtxOp::AddU64Imm {
        dst: yb0,
        a: yb0,
        imm: 8 * (BLOCK_Q8_1_BYTES as u64),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: bi,
        a: bi,
        imm: 1,
    })?;
    let p_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_cont,
        cmp: CmpOp::Lt,
        a: bi,
        b: nb,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_cont),
        target: lbl_loop,
    })?;
    b.exit_inner_loop()?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    let mut out0 = Vec::with_capacity(reg_m);
    for a in acc0 {
        out0.push(emit_warp_reduce_sum_f32(b, a)?);
    }
    let out1 = if let Some(v1) = acc1 {
        let mut r1 = Vec::with_capacity(reg_m);
        for a in v1 {
            r1.push(emit_warp_reduce_sum_f32(b, a)?);
        }
        Some(r1)
    } else {
        None
    };
    Ok((out0, out1))
}

fn emit_dot_q6_k_pair_mt(
    b: &mut PtxKernelBuilder,
    w_row0: Reg64,
    w_row1: Option<(Reg64, Option<Pred>)>,
    x_base_m0: Reg64,
    x_row_stride: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    mc: Reg32,
    reg_m: usize,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<(Vec<RegF32>, Option<Vec<RegF32>>), PtxGenError> {
    let ib = b.alloc_b32();
    let sub = b.alloc_b32();
    let n128 = b.alloc_b32();
    let q4 = b.alloc_b32();
    let q_hi_nib = b.alloc_b32();
    let q_low_half = b.alloc_b32();
    let l_off = b.alloc_b32();
    let nb = b.alloc_b32();
    let p_hi_nib = b.alloc_pred();

    b.emit(PtxOp::ShrU32Imm {
        dst: ib,
        a: lane,
        shift: 2,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sub,
        a: lane,
        imm: 3,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: n128,
        a: ib,
        shift: 2,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: q4,
        a: ib,
        imm: 3,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: q_hi_nib,
        a: q4,
        shift: 1,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: q_low_half,
        a: q4,
        imm: 1,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: l_off,
        a: sub,
        shift: 3,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb,
        a: k_reg,
        shift: 8,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_hi_nib,
        cmp: CmpOp::Ne,
        a: q_hi_nib,
        imm: 0,
    })?;

    let ql_off32 = b.alloc_b32();
    let n128_64 = b.alloc_b32();
    let qlow_32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: n128_64,
        a: n128,
        shift: 6,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: qlow_32,
        a: q_low_half,
        shift: 5,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: ql_off32,
        a: n128_64,
        b: qlow_32,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: ql_off32,
        a: ql_off32,
        b: l_off,
    })?;
    let ql_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: ql_off64,
        src: ql_off32,
    })?;

    let qh_off32 = b.alloc_b32();
    let n128_32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: n128_32,
        a: n128,
        shift: 5,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: qh_off32,
        a: n128_32,
        b: l_off,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: qh_off32,
        a: qh_off32,
        imm: 128,
    })?;
    let qh_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: qh_off64,
        src: qh_off32,
    })?;

    let sc_idx = b.alloc_b32();
    let ib_x2 = b.alloc_b32();
    let sub_hi = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: ib_x2,
        a: ib,
        shift: 1,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: sub_hi,
        a: sub,
        shift: 1,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: sc_idx,
        a: ib_x2,
        b: sub_hi,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: sc_idx,
        a: sc_idx,
        imm: 192,
    })?;
    let sc_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: sc_off64,
        src: sc_idx,
    })?;

    let qh_shift = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: qh_shift,
        a: q4,
        shift: 1,
    })?;

    let q8_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::AddU32Imm {
        dst: q8_sub_off32,
        a: l_off,
        imm: 8,
    })?;
    let q8_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: q8_sub_off64,
        src: q8_sub_off32,
    })?;

    let blk0 = b.alloc_b64();
    b.emit(PtxOp::MovU64 {
        dst: blk0,
        src: w_row0,
    })?;
    let blk1_opt = if let Some((w1, p_r1)) = w_row1 {
        let b1 = b.alloc_b64();
        if let Some(p) = p_r1 {
            b.emit(PtxOp::SelpB64 {
                dst: b1,
                a: w1,
                b: w_row0,
                pred: p,
            })?;
        } else {
            b.emit(PtxOp::MovU64 { dst: b1, src: w1 })?;
        }
        Some(b1)
    } else {
        None
    };

    let yb0 = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: yb0,
        a: ib,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_base_m0,
    })?;

    let mut acc0 = Vec::with_capacity(reg_m);
    for _ in 0..reg_m {
        let a = b.alloc_f32();
        b.emit(PtxOp::MovF32Imm {
            dst: a,
            imm_bits: 0.0f32.to_bits(),
        })?;
        acc0.push(a);
    }
    let acc1 = if blk1_opt.is_some() {
        let mut v = Vec::with_capacity(reg_m);
        for _ in 0..reg_m {
            let a = b.alloc_f32();
            b.emit(PtxOp::MovF32Imm {
                dst: a,
                imm_bits: 0.0f32.to_bits(),
            })?;
            v.push(a);
        }
        Some(v)
    } else {
        None
    };

    let mut p_m_valid = Vec::with_capacity(reg_m.saturating_sub(1));
    for mi in 1..reg_m {
        let pm = b.alloc_pred();
        b.emit(PtxOp::SetpS32Imm {
            dst: pm,
            cmp: CmpOp::Gt,
            a: mc,
            imm: mi as i32,
        })?;
        p_m_valid.push(pm);
    }

    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };
    let mask_hi2 = b.alloc_b32();
    let bias60 = b.alloc_b32();
    let xor80 = b.alloc_b32();
    let zero_i = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm {
        dst: mask_hi2,
        imm: 0x3030_3030,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: bias60,
        imm: 0x6060_6060,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: xor80,
        imm: 0x8080_8080,
    })?;
    b.emit(PtxOp::MovU32Imm { dst: zero_i, imm: 0 })?;

    let bi = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: bi, imm: 0 })?;
    let lbl_loop = format!("q6k_pm_loop_{}", tag);
    let lbl_done = format!("q6k_pm_done_{}", tag);
    let lbl_m_done = format!("q6k_pm_mdone_{}", tag);

    let p_empty = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_empty,
        cmp: CmpOp::Ge,
        a: bi,
        b: nb,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_empty),
        target: lbl_done.clone(),
    })?;

    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: lbl_loop.clone(),
    })?;

    let load_decode_q6 = |b: &mut PtxKernelBuilder,
                          c_blk: Reg64|
     -> Result<(Reg32, Reg32, RegF32), PtxGenError> {
        let ql_ptr = b.alloc_b64();
        let qh_ptr = b.alloc_b64();
        let sc_ptr = b.alloc_b64();
        b.emit(PtxOp::AddU64 {
            dst: ql_ptr,
            a: c_blk,
            b: ql_off64,
        })?;
        b.emit(PtxOp::AddU64 {
            dst: qh_ptr,
            a: c_blk,
            b: qh_off64,
        })?;
        b.emit(PtxOp::AddU64 {
            dst: sc_ptr,
            a: c_blk,
            b: sc_off64,
        })?;
        let ql0 = load_aligned2_u32(b, ql_ptr, 0, ptr_kind, policy)?;
        let ql1 = load_aligned2_u32(b, ql_ptr, 4, ptr_kind, policy)?;
        let qh0 = load_aligned2_u32(b, qh_ptr, 0, ptr_kind, policy)?;
        let qh1 = load_aligned2_u32(b, qh_ptr, 4, ptr_kind, policy)?;
        let sc_u8 = b.alloc_b32();
        let d_h = b.alloc_b16();
        b.emit(PtxOp::LdGlobalU8 {
            dst: sc_u8,
            addr: sc_ptr,
            offset: 0,
            ptr_kind,
            policy,
        })?;
        b.emit(PtxOp::LdGlobalU16 {
            dst: d_h,
            addr: c_blk,
            offset: 208,
            ptr_kind,
            policy,
        })?;
        let ql0_hi = b.alloc_b32();
        let ql1_hi = b.alloc_b32();
        let n0 = b.alloc_b32();
        let n1 = b.alloc_b32();
        b.emit(PtxOp::ShrU32Imm {
            dst: ql0_hi,
            a: ql0,
            shift: 4,
        })?;
        b.emit(PtxOp::ShrU32Imm {
            dst: ql1_hi,
            a: ql1,
            shift: 4,
        })?;
        b.emit(PtxOp::SelpB32 {
            dst: n0,
            a: ql0_hi,
            b: ql0,
            pred: p_hi_nib,
        })?;
        b.emit(PtxOp::SelpB32 {
            dst: n1,
            a: ql1_hi,
            b: ql1,
            pred: p_hi_nib,
        })?;
        b.emit(PtxOp::AndB32Imm {
            dst: n0,
            a: n0,
            imm: 0x0f0f_0f0f,
        })?;
        b.emit(PtxOp::AndB32Imm {
            dst: n1,
            a: n1,
            imm: 0x0f0f_0f0f,
        })?;
        let hb0 = b.alloc_b32();
        let hb1 = b.alloc_b32();
        b.emit(PtxOp::ShrU32 {
            dst: hb0,
            a: qh0,
            shift: qh_shift,
        })?;
        b.emit(PtxOp::ShrU32 {
            dst: hb1,
            a: qh1,
            shift: qh_shift,
        })?;
        b.emit(PtxOp::ShlB32Imm {
            dst: hb0,
            a: hb0,
            shift: 4,
        })?;
        b.emit(PtxOp::ShlB32Imm {
            dst: hb1,
            a: hb1,
            shift: 4,
        })?;
        let w0 = b.alloc_b32();
        let w1 = b.alloc_b32();
        b.emit(PtxOp::Lop3B32 {
            dst: w0,
            a: n0,
            b: hb0,
            c: mask_hi2,
            imm8: LOP3_IMM_A_OR_B_AND_C,
        })?;
        b.emit(PtxOp::Lop3B32 {
            dst: w1,
            a: n1,
            b: hb1,
            c: mask_hi2,
            imm8: LOP3_IMM_A_OR_B_AND_C,
        })?;
        b.emit(PtxOp::AddS32 {
            dst: w0,
            a: w0,
            b: bias60,
        })?;
        b.emit(PtxOp::XorB32 {
            dst: w0,
            a: w0,
            b: xor80,
        })?;
        b.emit(PtxOp::AddS32 {
            dst: w1,
            a: w1,
            b: bias60,
        })?;
        b.emit(PtxOp::XorB32 {
            dst: w1,
            a: w1,
            b: xor80,
        })?;
        let sc_s32 = b.alloc_b32();
        b.emit(PtxOp::ShlB32Imm {
            dst: sc_s32,
            a: sc_u8,
            shift: 24,
        })?;
        b.emit(PtxOp::ShrS32Imm {
            dst: sc_s32,
            a: sc_s32,
            shift: 24,
        })?;
        let fd = b.alloc_f32();
        let fsc = b.alloc_f32();
        let dsc = b.alloc_f32();
        b.emit(PtxOp::CvtF32FromF16 { dst: fd, src: d_h })?;
        b.emit(PtxOp::CvtF32FromS32 {
            dst: fsc,
            src: sc_s32,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: dsc,
            a: fd,
            b: fsc,
        })?;
        Ok((w0, w1, dsc))
    };

    let (w0_0, w0_1, dsc0) = load_decode_q6(b, blk0)?;
    let r1_dec = if let Some(b1) = blk1_opt {
        Some(load_decode_q6(b, b1)?)
    } else {
        None
    };

    let yb_cur = b.alloc_b64();
    b.emit(PtxOp::MovU64 {
        dst: yb_cur,
        src: yb0,
    })?;
    for mi in 0..reg_m {
        if mi > 0 {
            b.emit(PtxOp::BraPred {
                guard: PredGuard::if_false(p_m_valid[mi - 1]),
                target: lbl_m_done.clone(),
            })?;
            b.emit(PtxOp::AddU64 {
                dst: yb_cur,
                a: yb_cur,
                b: x_row_stride,
            })?;
        }
        let q8_ptr = b.alloc_b64();
        b.emit(PtxOp::AddU64 {
            dst: q8_ptr,
            a: yb_cur,
            b: q8_sub_off64,
        })?;
        let q8_0 = b.alloc_b32();
        let q8_1 = b.alloc_b32();
        let dx = b.alloc_f32();
        b.emit(PtxOp::LdGlobalV2U32 {
            d0: q8_0,
            d1: q8_1,
            addr: q8_ptr,
            offset: 0,
            ptr_kind,
            policy: act_policy,
        })?;
        b.emit(PtxOp::LdGlobalF32 {
            dst: dx,
            addr: yb_cur,
            offset: 0,
            ptr_kind,
            policy: act_policy,
        })?;
        let accum_q6 = |b: &mut PtxKernelBuilder,
                            acc_r: RegF32,
                            w0: Reg32,
                            w1: Reg32,
                            dsc: RegF32|
         -> Result<(), PtxGenError> {
            let dp = b.alloc_b32();
            let fdp = b.alloc_f32();
            let ksc = b.alloc_f32();
            b.emit(PtxOp::Dp4aS32S32 {
                dst: dp,
                a: w1,
                b: q8_1,
                c: zero_i,
            })?;
            b.emit(PtxOp::Dp4aS32S32 {
                dst: dp,
                a: w0,
                b: q8_0,
                c: dp,
            })?;
            b.emit(PtxOp::CvtF32FromS32 { dst: fdp, src: dp })?;
            b.emit(PtxOp::MulF32 {
                dst: ksc,
                a: dsc,
                b: dx,
            })?;
            b.emit(PtxOp::FmaRnF32 {
                dst: acc_r,
                a: ksc,
                b: fdp,
                c: acc_r,
            })?;
            Ok(())
        };
        accum_q6(b, acc0[mi], w0_0, w0_1, dsc0)?;
        if let (Some(ref a1), Some((w1_0, w1_1, dsc1))) = (&acc1, r1_dec) {
            accum_q6(b, a1[mi], w1_0, w1_1, dsc1)?;
        }
    }
    if reg_m > 1 {
        b.emit(PtxOp::Label { name: lbl_m_done })?;
    }

    b.emit(PtxOp::AddU64Imm {
        dst: blk0,
        a: blk0,
        imm: 210,
    })?;
    if let Some(b1) = blk1_opt {
        b.emit(PtxOp::AddU64Imm {
            dst: b1,
            a: b1,
            imm: 210,
        })?;
    }
    b.emit(PtxOp::AddU64Imm {
        dst: yb0,
        a: yb0,
        imm: 8 * (BLOCK_Q8_1_BYTES as u64),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: bi,
        a: bi,
        imm: 1,
    })?;
    let p_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_cont,
        cmp: CmpOp::Lt,
        a: bi,
        b: nb,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_cont),
        target: lbl_loop,
    })?;
    b.exit_inner_loop()?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    let mut out0 = Vec::with_capacity(reg_m);
    for a in acc0 {
        out0.push(emit_warp_reduce_sum_f32(b, a)?);
    }
    let out1 = if let Some(v1) = acc1 {
        let mut r1 = Vec::with_capacity(reg_m);
        for a in v1 {
            r1.push(emit_warp_reduce_sum_f32(b, a)?);
        }
        Some(r1)
    } else {
        None
    };
    Ok((out0, out1))
}

fn emit_dot_q8_0_pair_mt(
    b: &mut PtxKernelBuilder,
    w_row0: Reg64,
    w_row1: Option<(Reg64, Option<Pred>)>,
    x_base_m0: Reg64,
    x_row_stride: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    mc: Reg32,
    reg_m: usize,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<(Vec<RegF32>, Option<Vec<RegF32>>), PtxGenError> {
    let grp = b.alloc_b32();
    let sub = b.alloc_b32();
    let nb32 = b.alloc_b32();
    b.emit(PtxOp::ShrU32Imm {
        dst: grp,
        a: lane,
        shift: 3,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sub,
        a: lane,
        imm: 7,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb32,
        a: k_reg,
        shift: 5,
    })?;

    let w_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: w_sub_off32,
        a: sub,
        shift: 2,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: w_sub_off32,
        a: w_sub_off32,
        imm: 2,
    })?;
    let w_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: w_sub_off64,
        src: w_sub_off32,
    })?;

    let x_sub_off32 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: x_sub_off32,
        a: sub,
        shift: 2,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: x_sub_off32,
        a: x_sub_off32,
        imm: 8,
    })?;
    let x_sub_off64 = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: x_sub_off64,
        src: x_sub_off32,
    })?;

    let blk0 = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: blk0,
        a: grp,
        imm: 34,
        c: w_row0,
    })?;
    let blk1_opt = if let Some((w1, p_r1)) = w_row1 {
        let w1_safe = if let Some(p) = p_r1 {
            let s = b.alloc_b64();
            b.emit(PtxOp::SelpB64 {
                dst: s,
                a: w1,
                b: w_row0,
                pred: p,
            })?;
            s
        } else {
            w1
        };
        let b1 = b.alloc_b64();
        b.emit(PtxOp::MadWideU32Imm {
            dst: b1,
            a: grp,
            imm: 34,
            c: w1_safe,
        })?;
        Some(b1)
    } else {
        None
    };

    let yb0 = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: yb0,
        a: grp,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_base_m0,
    })?;

    let mut acc0 = Vec::with_capacity(reg_m);
    for _ in 0..reg_m {
        let a = b.alloc_f32();
        b.emit(PtxOp::MovF32Imm {
            dst: a,
            imm_bits: 0.0f32.to_bits(),
        })?;
        acc0.push(a);
    }
    let acc1 = if blk1_opt.is_some() {
        let mut v = Vec::with_capacity(reg_m);
        for _ in 0..reg_m {
            let a = b.alloc_f32();
            b.emit(PtxOp::MovF32Imm {
                dst: a,
                imm_bits: 0.0f32.to_bits(),
            })?;
            v.push(a);
        }
        Some(v)
    } else {
        None
    };

    let mut p_m_valid = Vec::with_capacity(reg_m.saturating_sub(1));
    for mi in 1..reg_m {
        let pm = b.alloc_pred();
        b.emit(PtxOp::SetpS32Imm {
            dst: pm,
            cmp: CmpOp::Gt,
            a: mc,
            imm: mi as i32,
        })?;
        p_m_valid.push(pm);
    }

    let act_policy = if matches!(ptr_kind, PtrKind::MappedHost) {
        LdCachePolicy::Ca
    } else {
        LdCachePolicy::Nc
    };
    let zero_i = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: zero_i, imm: 0 })?;

    let bi = b.alloc_b32();
    b.emit(PtxOp::MovU32 { dst: bi, src: grp })?;
    let lbl_loop = format!("q80_pm_loop_{}", tag);
    let lbl_done = format!("q80_pm_done_{}", tag);
    let lbl_m_done = format!("q80_pm_mdone_{}", tag);

    let p_empty = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_empty,
        cmp: CmpOp::Ge,
        a: bi,
        b: nb32,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_empty),
        target: lbl_done.clone(),
    })?;

    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: lbl_loop.clone(),
    })?;

    let d_h0 = b.alloc_b16();
    let w0_ptr = b.alloc_b64();
    b.emit(PtxOp::LdGlobalU16 {
        dst: d_h0,
        addr: blk0,
        offset: 0,
        ptr_kind,
        policy,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: w0_ptr,
        a: blk0,
        b: w_sub_off64,
    })?;
    let w4_0 = load_aligned2_u32(b, w0_ptr, 0, ptr_kind, policy)?;
    let dw0 = b.alloc_f32();
    b.emit(PtxOp::CvtF32FromF16 {
        dst: dw0,
        src: d_h0,
    })?;

    let r1_dec = if let Some(b1) = blk1_opt {
        let d_h1 = b.alloc_b16();
        let w1_ptr = b.alloc_b64();
        b.emit(PtxOp::LdGlobalU16 {
            dst: d_h1,
            addr: b1,
            offset: 0,
            ptr_kind,
            policy,
        })?;
        b.emit(PtxOp::AddU64 {
            dst: w1_ptr,
            a: b1,
            b: w_sub_off64,
        })?;
        let w4_1 = load_aligned2_u32(b, w1_ptr, 0, ptr_kind, policy)?;
        let dw1 = b.alloc_f32();
        b.emit(PtxOp::CvtF32FromF16 {
            dst: dw1,
            src: d_h1,
        })?;
        Some((w4_1, dw1))
    } else {
        None
    };

    let yb_cur = b.alloc_b64();
    b.emit(PtxOp::MovU64 {
        dst: yb_cur,
        src: yb0,
    })?;
    for mi in 0..reg_m {
        if mi > 0 {
            b.emit(PtxOp::BraPred {
                guard: PredGuard::if_false(p_m_valid[mi - 1]),
                target: lbl_m_done.clone(),
            })?;
            b.emit(PtxOp::AddU64 {
                dst: yb_cur,
                a: yb_cur,
                b: x_row_stride,
            })?;
        }
        let x_ptr = b.alloc_b64();
        b.emit(PtxOp::AddU64 {
            dst: x_ptr,
            a: yb_cur,
            b: x_sub_off64,
        })?;
        let q4 = b.alloc_b32();
        let dx = b.alloc_f32();
        b.emit(PtxOp::LdGlobalU32 {
            dst: q4,
            addr: x_ptr,
            offset: 0,
            ptr_kind,
            policy: act_policy,
        })?;
        b.emit(PtxOp::LdGlobalF32 {
            dst: dx,
            addr: yb_cur,
            offset: 0,
            ptr_kind,
            policy: act_policy,
        })?;
        let dp0 = b.alloc_b32();
        let fdp0 = b.alloc_f32();
        let ksc0 = b.alloc_f32();
        b.emit(PtxOp::Dp4aS32S32 {
            dst: dp0,
            a: w4_0,
            b: q4,
            c: zero_i,
        })?;
        b.emit(PtxOp::CvtF32FromS32 {
            dst: fdp0,
            src: dp0,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: ksc0,
            a: dw0,
            b: dx,
        })?;
        b.emit(PtxOp::FmaRnF32 {
            dst: acc0[mi],
            a: ksc0,
            b: fdp0,
            c: acc0[mi],
        })?;
        if let (Some(ref a1), Some((w4_1, dw1))) = (&acc1, r1_dec) {
            let dp1 = b.alloc_b32();
            let fdp1 = b.alloc_f32();
            let ksc1 = b.alloc_f32();
            b.emit(PtxOp::Dp4aS32S32 {
                dst: dp1,
                a: w4_1,
                b: q4,
                c: zero_i,
            })?;
            b.emit(PtxOp::CvtF32FromS32 {
                dst: fdp1,
                src: dp1,
            })?;
            b.emit(PtxOp::MulF32 {
                dst: ksc1,
                a: dw1,
                b: dx,
            })?;
            b.emit(PtxOp::FmaRnF32 {
                dst: a1[mi],
                a: ksc1,
                b: fdp1,
                c: a1[mi],
            })?;
        }
    }
    if reg_m > 1 {
        b.emit(PtxOp::Label { name: lbl_m_done })?;
    }

    b.emit(PtxOp::AddU64Imm {
        dst: blk0,
        a: blk0,
        imm: 4 * 34,
    })?;
    if let Some(b1) = blk1_opt {
        b.emit(PtxOp::AddU64Imm {
            dst: b1,
            a: b1,
            imm: 4 * 34,
        })?;
    }
    b.emit(PtxOp::AddU64Imm {
        dst: yb0,
        a: yb0,
        imm: 4 * (BLOCK_Q8_1_BYTES as u64),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: bi,
        a: bi,
        imm: 4,
    })?;
    let p_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_cont,
        cmp: CmpOp::Lt,
        a: bi,
        b: nb32,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_cont),
        target: lbl_loop,
    })?;
    b.exit_inner_loop()?;
    b.emit(PtxOp::Label { name: lbl_done })?;

    let mut out0 = Vec::with_capacity(reg_m);
    for a in acc0 {
        out0.push(emit_warp_reduce_sum_f32(b, a)?);
    }
    let out1 = if let Some(v1) = acc1 {
        let mut r1 = Vec::with_capacity(reg_m);
        for a in v1 {
            r1.push(emit_warp_reduce_sum_f32(b, a)?);
        }
        Some(r1)
    } else {
        None
    };
    Ok((out0, out1))
}

fn emit_dot_quant_pair_mt(
    b: &mut PtxKernelBuilder,
    quant: QuantFormat,
    w_row0: Reg64,
    w_row1: Option<(Reg64, Option<Pred>)>,
    x_base_m0: Reg64,
    x_row_stride: Reg64,
    k_reg: Reg32,
    lane: Reg32,
    mc: Reg32,
    reg_m: usize,
    ptr_kind: PtrKind,
    policy: LdCachePolicy,
    tag: &str,
) -> Result<(Vec<RegF32>, Option<Vec<RegF32>>), PtxGenError> {
    match quant {
        QuantFormat::Q4K => emit_dot_q4_k_pair_mt(
            b,
            w_row0,
            w_row1,
            x_base_m0,
            x_row_stride,
            k_reg,
            lane,
            mc,
            reg_m,
            ptr_kind,
            policy,
            tag,
        ),
        QuantFormat::Q5K => emit_dot_q5_k_pair_mt(
            b,
            w_row0,
            w_row1,
            x_base_m0,
            x_row_stride,
            k_reg,
            lane,
            mc,
            reg_m,
            ptr_kind,
            policy,
            tag,
        ),
        QuantFormat::Q6K => emit_dot_q6_k_pair_mt(
            b,
            w_row0,
            w_row1,
            x_base_m0,
            x_row_stride,
            k_reg,
            lane,
            mc,
            reg_m,
            ptr_kind,
            policy,
            tag,
        ),
        QuantFormat::Q8_0 | QuantFormat::Iq2Xxs | QuantFormat::Iq1M => emit_dot_q8_0_pair_mt(
            b,
            w_row0,
            w_row1,
            x_base_m0,
            x_row_stride,
            k_reg,
            lane,
            mc,
            reg_m,
            ptr_kind,
            policy,
            tag,
        ),
        QuantFormat::Mxfp4 | QuantFormat::Bf16 => {
            let mut out0 = Vec::with_capacity(reg_m);
            let mut out1 = if w_row1.is_some() {
                Some(Vec::with_capacity(reg_m))
            } else {
                None
            };
            let w1_safe = if let Some((w1, p_r1)) = w_row1 {
                let s = b.alloc_b64();
                if let Some(p) = p_r1 {
                    b.emit(PtxOp::SelpB64 {
                        dst: s,
                        a: w1,
                        b: w_row0,
                        pred: p,
                    })?;
                } else {
                    b.emit(PtxOp::MovU64 { dst: s, src: w1 })?;
                }
                Some(s)
            } else {
                None
            };
            let x_cur = b.alloc_b64();
            b.emit(PtxOp::MovU64 {
                dst: x_cur,
                src: x_base_m0,
            })?;
            for mi in 0..reg_m {
                let r0 = b.alloc_f32();
                b.emit(PtxOp::MovF32Imm {
                    dst: r0,
                    imm_bits: 0.0f32.to_bits(),
                })?;
                let r1_opt = if w1_safe.is_some() {
                    let v = b.alloc_f32();
                    b.emit(PtxOp::MovF32Imm {
                        dst: v,
                        imm_bits: 0.0f32.to_bits(),
                    })?;
                    Some(v)
                } else {
                    None
                };
                let lbl_skip = format!("fb_pm_skip_{}_{}", tag, mi);
                if mi > 0 {
                    let pm = b.alloc_pred();
                    b.emit(PtxOp::SetpS32Imm {
                        dst: pm,
                        cmp: CmpOp::Gt,
                        a: mc,
                        imm: mi as i32,
                    })?;
                    b.emit(PtxOp::BraPred {
                        guard: PredGuard::if_false(pm),
                        target: lbl_skip.clone(),
                    })?;
                    b.emit(PtxOp::AddU64 {
                        dst: x_cur,
                        a: x_cur,
                        b: x_row_stride,
                    })?;
                }
                let s0 = emit_dot_quant_row(
                    b,
                    quant,
                    w_row0,
                    x_cur,
                    k_reg,
                    lane,
                    ptr_kind,
                    policy,
                    1,
                    &format!("{}_m{}_r0", tag, mi),
                )?;
                b.emit(PtxOp::MovF32 { dst: r0, src: s0 })?;
                if let (Some(w1s), Some(r1)) = (w1_safe, r1_opt) {
                    let s1 = emit_dot_quant_row(
                        b,
                        quant,
                        w1s,
                        x_cur,
                        k_reg,
                        lane,
                        ptr_kind,
                        policy,
                        1,
                        &format!("{}_m{}_r1", tag, mi),
                    )?;
                    b.emit(PtxOp::MovF32 { dst: r1, src: s1 })?;
                }
                if mi > 0 {
                    b.emit(PtxOp::Label { name: lbl_skip })?;
                }
                out0.push(r0);
                if let (Some(ref mut v1), Some(r1)) = (&mut out1, r1_opt) {
                    v1.push(r1);
                }
            }
            Ok((out0, out1))
        }
    }
}

fn emit_row_bytes_for_quant(
    b: &mut PtxKernelBuilder,
    quant: QuantFormat,
    k_reg: Reg32,
) -> Result<Reg64, PtxGenError> {
    let shift = match quant.block_elems() {
        256 => 8,
        32 => 5,
        _ => 0,
    };
    let n_blocks = b.alloc_b32();
    if shift > 0 {
        b.emit(PtxOp::ShrU32Imm {
            dst: n_blocks,
            a: k_reg,
            shift,
        })?;
    } else {
        b.emit(PtxOp::MovU32 {
            dst: n_blocks,
            src: k_reg,
        })?;
    }
    let row_bytes = b.alloc_b64();
    b.emit(PtxOp::MulWideU32Imm {
        dst: row_bytes,
        a: n_blocks,
        imm: quant.block_bytes() as u32,
    })?;
    Ok(row_bytes)
}

pub fn emit_gemv_kernel(spec: &GemvSpec) -> Result<crate::emit::PtxKernel, PtxGenError> {
    validate_recipe(spec.recipe)?;
    validate_epilogue(spec.epilogue)?;
    if !spec.recipe.ld_policy.is_legal_for(spec.ptr_kind) {
        return Err(PtxGenError::MappedHostNcForbidden {
            kernel: spec.name.clone(),
        });
    }
    let threads = spec.recipe.threads_per_cta();
    let bounds = LaunchBounds::new(threads, u32::from(spec.recipe.min_ctas_per_sm))?;
    let mut b = PtxKernelBuilder::new(&spec.name, bounds)?;

    let is_batched = spec.recipe.m_tile > 1;
    b.add_param(PtxParam::u64("p_w"))?;
    b.add_param(PtxParam::u64("p_x"))?;
    b.add_param(PtxParam::u64("p_y"))?;
    if is_batched {
        b.add_param(PtxParam::u32("p_m"))?;
    }
    b.add_param(PtxParam::u32("p_n"))?;
    b.add_param(PtxParam::u32("p_k"))?;

    let w_base = b.alloc_b64();
    let x_base = b.alloc_b64();
    let y_base = b.alloc_b64();
    let n_reg = b.alloc_b32();
    let k_reg = b.alloc_b32();
    b.emit(PtxOp::LdParamU64 {
        dst: w_base,
        param: "p_w".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: x_base,
        param: "p_x".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: y_base,
        param: "p_y".to_string(),
    })?;
    let m_reg = if is_batched {
        let mr = b.alloc_b32();
        b.emit(PtxOp::LdParamU32 {
            dst: mr,
            param: "p_m".to_string(),
        })?;
        Some(mr)
    } else {
        None
    };
    b.emit(PtxOp::LdParamU32 {
        dst: n_reg,
        param: "p_n".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: k_reg,
        param: "p_k".to_string(),
    })?;

    let k_eff = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(k_reg)?.reg()
    } else {
        k_reg
    };
    let n_eff = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(n_reg)?.reg()
    } else {
        n_reg
    };

    let tid = b.alloc_b32();
    let ctaid_x = b.alloc_b32();
    let wid = b.alloc_b32();
    let lane = b.alloc_b32();
    b.emit(PtxOp::MovSpecial {
        dst: tid,
        sreg: SpecialReg::TidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid_x,
        sreg: SpecialReg::CtaidX,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: wid,
        a: tid,
        shift: 5,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: lane,
        a: tid,
        imm: 31,
    })?;

    let rows_per_warp = u32::from(spec.recipe.rows_per_warp);
    let warps_per_cta = u32::from(spec.recipe.warps_per_cta);
    let w_idx = b.alloc_b32();
    let n0 = b.alloc_b32();
    b.emit(PtxOp::MulLoU32Imm {
        dst: w_idx,
        a: ctaid_x,
        imm: warps_per_cta,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: w_idx,
        a: w_idx,
        b: wid,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: n0,
        a: w_idx,
        imm: rows_per_warp,
    })?;

    let p_oob_n = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_oob_n,
        cmp: CmpOp::Ge,
        a: n0,
        b: n_eff,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_oob_n),
        target: "exit".to_string(),
    })?;

    let row_bytes = emit_row_bytes_for_quant(&mut b, spec.quant, k_eff)?;
    let x_row_stride = if spec.quant.uses_q8_1_act() {
        let nb32 = b.alloc_b32();
        b.emit(PtxOp::ShrU32Imm {
            dst: nb32,
            a: k_eff,
            shift: 5,
        })?;
        let s = b.alloc_b64();
        b.emit(PtxOp::MulWideU32Imm {
            dst: s,
            a: nb32,
            imm: BLOCK_Q8_1_BYTES as u32,
        })?;
        s
    } else {
        let s = b.alloc_b64();
        b.emit(PtxOp::MulWideU32Imm {
            dst: s,
            a: k_eff,
            imm: 4,
        })?;
        s
    };

    let m0 = b.alloc_b32();
    let m_end = b.alloc_b32();
    if let Some(mr) = m_reg {
        let ctaid_y = b.alloc_b32();
        b.emit(PtxOp::MovSpecial {
            dst: ctaid_y,
            sreg: SpecialReg::CtaidY,
        })?;
        b.emit(PtxOp::MulLoU32Imm {
            dst: m0,
            a: ctaid_y,
            imm: u32::from(spec.recipe.m_tile),
        })?;
        let p_oob_m = b.alloc_pred();
        b.emit(PtxOp::SetpS32 {
            dst: p_oob_m,
            cmp: CmpOp::Ge,
            a: m0,
            b: mr,
        })?;
        b.emit(PtxOp::BraPred {
            guard: PredGuard::if_true(p_oob_m),
            target: "exit".to_string(),
        })?;
        let m_cap = b.alloc_b32();
        b.emit(PtxOp::AddU32Imm {
            dst: m_cap,
            a: m0,
            imm: i32::from(spec.recipe.m_tile),
        })?;
        b.emit(PtxOp::MinS32 {
            dst: m_end,
            a: m_cap,
            b: mr,
        })?;
    } else {
        b.emit(PtxOp::MovU32Imm { dst: m0, imm: 0 })?;
        b.emit(PtxOp::MovU32Imm { dst: m_end, imm: 1 })?;
    }

    let p_lane0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_lane0,
        cmp: CmpOp::Eq,
        a: lane,
        imm: 0,
    })?;

    let m_cur = b.alloc_b32();
    b.emit(PtxOp::MovU32 {
        dst: m_cur,
        src: m0,
    })?;

    let row_bytes_lo = b.alloc_b32();
    let row_bytes_hi = b.alloc_b32();
    b.emit(PtxOp::UnpackB64ToB32 {
        lo: row_bytes_lo,
        hi: row_bytes_hi,
        src: row_bytes,
    })?;
    let x_stride_lo = b.alloc_b32();
    let x_stride_hi = b.alloc_b32();
    b.emit(PtxOp::UnpackB64ToB32 {
        lo: x_stride_lo,
        hi: x_stride_hi,
        src: x_row_stride,
    })?;

    let use_reg_mt = is_batched
        && matches!(
            spec.quant,
            QuantFormat::Q4K
                | QuantFormat::Q5K
                | QuantFormat::Q6K
                | QuantFormat::Q8_0
                | QuantFormat::Iq2Xxs
                | QuantFormat::Iq1M
        );

    if use_reg_mt {
        let reg_m = (spec.recipe.m_tile as usize).clamp(1, 4);
        let y_stride_bytes = b.alloc_b64();
        b.emit(PtxOp::MulWideU32Imm {
            dst: y_stride_bytes,
            a: n_eff,
            imm: 4,
        })?;
        b.emit(PtxOp::Label {
            name: "m_loop".to_string(),
        })?;
        let rem_m = b.alloc_b32();
        let mc = b.alloc_b32();
        b.emit(PtxOp::SubS32 {
            dst: rem_m,
            a: m_end,
            b: m_cur,
        })?;
        b.emit(PtxOp::MinS32Imm {
            dst: mc,
            a: rem_m,
            imm: reg_m as i32,
        })?;
        let x_row = b.alloc_b64();
        b.emit(PtxOp::MadWideU32 {
            dst: x_row,
            a: m_cur,
            b: x_stride_lo,
            c: x_base,
        })?;
        let m_n = b.alloc_b32();
        let y_m_base = b.alloc_b64();
        b.emit(PtxOp::MulLoS32 {
            dst: m_n,
            a: m_cur,
            b: n_eff,
        })?;
        b.emit(PtxOp::MadWideU32Imm {
            dst: y_m_base,
            a: m_n,
            imm: 4,
            c: y_base,
        })?;

        let mut p_m_ok = Vec::with_capacity(reg_m.saturating_sub(1));
        for mi in 1..reg_m {
            let pm = b.alloc_pred();
            b.emit(PtxOp::SetpS32Imm {
                dst: pm,
                cmp: CmpOp::Gt,
                a: mc,
                imm: mi as i32,
            })?;
            p_m_ok.push(pm);
        }

        let mut r = 0u32;
        while r < rows_per_warp {
            let nr0 = b.alloc_b32();
            if r == 0 {
                b.emit(PtxOp::MovU32 { dst: nr0, src: n0 })?;
            } else {
                b.emit(PtxOp::AddU32Imm {
                    dst: nr0,
                    a: n0,
                    imm: r as i32,
                })?;
            }
            let lbl_skip = format!("skip_rp{}", r);
            if r > 0 {
                let p_oob = b.alloc_pred();
                b.emit(PtxOp::SetpS32 {
                    dst: p_oob,
                    cmp: CmpOp::Ge,
                    a: nr0,
                    b: n_eff,
                })?;
                b.emit(PtxOp::BraPred {
                    guard: PredGuard::if_true(p_oob),
                    target: lbl_skip.clone(),
                })?;
            }
            let w_row0 = b.alloc_b64();
            b.emit(PtxOp::MadWideU32 {
                dst: w_row0,
                a: nr0,
                b: row_bytes_lo,
                c: w_base,
            })?;
            let pair_r1 = if r + 1 < rows_per_warp {
                let nr1 = b.alloc_b32();
                b.emit(PtxOp::AddU32Imm {
                    dst: nr1,
                    a: nr0,
                    imm: 1,
                })?;
                let p_r1 = b.alloc_pred();
                b.emit(PtxOp::SetpS32 {
                    dst: p_r1,
                    cmp: CmpOp::Lt,
                    a: nr1,
                    b: n_eff,
                })?;
                let w_row1 = b.alloc_b64();
                b.emit(PtxOp::MadWideU32 {
                    dst: w_row1,
                    a: nr1,
                    b: row_bytes_lo,
                    c: w_base,
                })?;
                Some((nr1, w_row1, p_r1))
            } else {
                None
            };

            let (sums0, sums1_opt) = emit_dot_quant_pair_mt(
                &mut b,
                spec.quant,
                w_row0,
                pair_r1.map(|(_, w1, p1)| (w1, Some(p1))),
                x_row,
                x_row_stride,
                k_eff,
                lane,
                mc,
                reg_m,
                spec.ptr_kind,
                spec.recipe.ld_policy,
                &format!("g_r{}", r),
            )?;

            let y_ptr0 = b.alloc_b64();
            b.emit(PtxOp::MadWideU32Imm {
                dst: y_ptr0,
                a: nr0,
                imm: 4,
                c: y_m_base,
            })?;
            let y_ptr1_opt = if let Some((nr1, _, _)) = pair_r1 {
                let yp1 = b.alloc_b64();
                b.emit(PtxOp::MadWideU32Imm {
                    dst: yp1,
                    a: nr1,
                    imm: 4,
                    c: y_m_base,
                })?;
                Some(yp1)
            } else {
                None
            };

            for mi in 0..reg_m {
                if mi > 0 {
                    b.emit(PtxOp::AddU64 {
                        dst: y_ptr0,
                        a: y_ptr0,
                        b: y_stride_bytes,
                    })?;
                    if let Some(yp1) = y_ptr1_opt {
                        b.emit(PtxOp::AddU64 {
                            dst: yp1,
                            a: yp1,
                            b: y_stride_bytes,
                        })?;
                    }
                }
                let p_wr0 = if mi == 0 {
                    p_lane0
                } else {
                    let p = b.alloc_pred();
                    b.emit(PtxOp::AndPred {
                        dst: p,
                        a: p_lane0,
                        b: p_m_ok[mi - 1],
                    })?;
                    p
                };
                match spec.epilogue {
                    EpilogueOp::ResAddF32 => {
                        let prev = b.alloc_f32();
                        let out_v = b.alloc_f32();
                        b.emit_pred(
                            PredGuard::if_true(p_wr0),
                            PtxOp::LdGlobalF32 {
                                dst: prev,
                                addr: y_ptr0,
                                offset: 0,
                                ptr_kind: PtrKind::DeviceVram,
                                policy: LdCachePolicy::Ca,
                            },
                        )?;
                        b.emit_pred(
                            PredGuard::if_true(p_wr0),
                            PtxOp::AddF32 {
                                dst: out_v,
                                a: prev,
                                b: sums0[mi],
                            },
                        )?;
                        b.emit_pred(
                            PredGuard::if_true(p_wr0),
                            PtxOp::StGlobalF32 {
                                addr: y_ptr0,
                                offset: 0,
                                val: out_v,
                            },
                        )?;
                    }
                    _ => {
                        b.emit_pred(
                            PredGuard::if_true(p_wr0),
                            PtxOp::StGlobalF32 {
                                addr: y_ptr0,
                                offset: 0,
                                val: sums0[mi],
                            },
                        )?;
                    }
                }
                if let (Some((_, _, p_r1)), Some(yp1), Some(ref sums1)) =
                    (pair_r1, y_ptr1_opt, &sums1_opt)
                {
                    let p_wr1 = b.alloc_pred();
                    b.emit(PtxOp::AndPred {
                        dst: p_wr1,
                        a: p_wr0,
                        b: p_r1,
                    })?;
                    match spec.epilogue {
                        EpilogueOp::ResAddF32 => {
                            let prev = b.alloc_f32();
                            let out_v = b.alloc_f32();
                            b.emit_pred(
                                PredGuard::if_true(p_wr1),
                                PtxOp::LdGlobalF32 {
                                    dst: prev,
                                    addr: yp1,
                                    offset: 0,
                                    ptr_kind: PtrKind::DeviceVram,
                                    policy: LdCachePolicy::Ca,
                                },
                            )?;
                            b.emit_pred(
                                PredGuard::if_true(p_wr1),
                                PtxOp::AddF32 {
                                    dst: out_v,
                                    a: prev,
                                    b: sums1[mi],
                                },
                            )?;
                            b.emit_pred(
                                PredGuard::if_true(p_wr1),
                                PtxOp::StGlobalF32 {
                                    addr: yp1,
                                    offset: 0,
                                    val: out_v,
                                },
                            )?;
                        }
                        _ => {
                            b.emit_pred(
                                PredGuard::if_true(p_wr1),
                                PtxOp::StGlobalF32 {
                                    addr: yp1,
                                    offset: 0,
                                    val: sums1[mi],
                                },
                            )?;
                        }
                    }
                }
            }
            if r > 0 {
                b.emit(PtxOp::Label { name: lbl_skip })?;
            }
            r += if pair_r1.is_some() { 2 } else { 1 };
        }

        b.emit(PtxOp::AddU32Imm {
            dst: m_cur,
            a: m_cur,
            imm: reg_m as i32,
        })?;
        let p_m_cont = b.alloc_pred();
        b.emit(PtxOp::SetpS32 {
            dst: p_m_cont,
            cmp: CmpOp::Lt,
            a: m_cur,
            b: m_end,
        })?;
        b.emit(PtxOp::BraPred {
            guard: PredGuard::if_true(p_m_cont),
            target: "m_loop".to_string(),
        })?;
    } else {
        b.emit(PtxOp::Label {
            name: "m_loop".to_string(),
        })?;
        let x_m_off = b.alloc_b64();
        let x_row = b.alloc_b64();
        b.emit(PtxOp::MulWideU32 {
            dst: x_m_off,
            a: m_cur,
            b: x_stride_lo,
        })?;
        b.emit(PtxOp::AddU64 {
            dst: x_row,
            a: x_base,
            b: x_m_off,
        })?;

        let y_m_off = b.alloc_b64();
        let y_m_base = b.alloc_b64();
        let m_n = b.alloc_b32();
        b.emit(PtxOp::MulLoS32 {
            dst: m_n,
            a: m_cur,
            b: n_eff,
        })?;
        b.emit(PtxOp::MulWideU32Imm {
            dst: y_m_off,
            a: m_n,
            imm: 4,
        })?;
        b.emit(PtxOp::AddU64 {
            dst: y_m_base,
            a: y_base,
            b: y_m_off,
        })?;

        for r in 0..rows_per_warp {
            let nr = b.alloc_b32();
            if r == 0 {
                b.emit(PtxOp::MovU32 { dst: nr, src: n0 })?;
            } else {
                b.emit(PtxOp::AddU32Imm {
                    dst: nr,
                    a: n0,
                    imm: r as i32,
                })?;
            }
            let lbl_skip_r = format!("skip_r{}", r);
            if r > 0 {
                let p_r_oob = b.alloc_pred();
                b.emit(PtxOp::SetpS32 {
                    dst: p_r_oob,
                    cmp: CmpOp::Ge,
                    a: nr,
                    b: n_eff,
                })?;
                b.emit(PtxOp::BraPred {
                    guard: PredGuard::if_true(p_r_oob),
                    target: lbl_skip_r.clone(),
                })?;
            }
            let w_off = b.alloc_b64();
            let w_row = b.alloc_b64();
            b.emit(PtxOp::MulWideU32 {
                dst: w_off,
                a: nr,
                b: row_bytes_lo,
            })?;
            b.emit(PtxOp::AddU64 {
                dst: w_row,
                a: w_base,
                b: w_off,
            })?;
            let sum = emit_dot_quant_row(
                &mut b,
                spec.quant,
                w_row,
                x_row,
                k_eff,
                lane,
                spec.ptr_kind,
                spec.recipe.ld_policy,
                spec.recipe.prefetch_stages,
                &format!("r{}", r),
            )?;
            let y_ptr = b.alloc_b64();
            b.emit(PtxOp::MadWideU32Imm {
                dst: y_ptr,
                a: nr,
                imm: 4,
                c: y_m_base,
            })?;
            match spec.epilogue {
                EpilogueOp::ResAddF32 => {
                    let prev = b.alloc_f32();
                    let out_v = b.alloc_f32();
                    b.emit_pred(
                        PredGuard::if_true(p_lane0),
                        PtxOp::LdGlobalF32 {
                            dst: prev,
                            addr: y_ptr,
                            offset: 0,
                            ptr_kind: PtrKind::DeviceVram,
                            policy: LdCachePolicy::Ca,
                        },
                    )?;
                    b.emit_pred(
                        PredGuard::if_true(p_lane0),
                        PtxOp::AddF32 {
                            dst: out_v,
                            a: prev,
                            b: sum,
                        },
                    )?;
                    b.emit_pred(
                        PredGuard::if_true(p_lane0),
                        PtxOp::StGlobalF32 {
                            addr: y_ptr,
                            offset: 0,
                            val: out_v,
                        },
                    )?;
                }
                _ => {
                    b.emit_pred(
                        PredGuard::if_true(p_lane0),
                        PtxOp::StGlobalF32 {
                            addr: y_ptr,
                            offset: 0,
                            val: sum,
                        },
                    )?;
                }
            }
            if r > 0 {
                b.emit(PtxOp::Label { name: lbl_skip_r })?;
            }
        }

        if is_batched {
            b.emit(PtxOp::AddU32Imm {
                dst: m_cur,
                a: m_cur,
                imm: 1,
            })?;
            let p_m_cont = b.alloc_pred();
            b.emit(PtxOp::SetpS32 {
                dst: p_m_cont,
                cmp: CmpOp::Lt,
                a: m_cur,
                b: m_end,
            })?;
            b.emit(PtxOp::BraPred {
                guard: PredGuard::if_true(p_m_cont),
                target: "m_loop".to_string(),
            })?;
        }
    }

    b.emit(PtxOp::Label {
        name: "exit".to_string(),
    })?;
    b.emit(PtxOp::Ret)?;
    b.build()
}

pub fn emit_horizontal_fused_gemv_kernel(
    spec: &HorizontalFusedGemvSpec,
) -> Result<crate::emit::PtxKernel, PtxGenError> {
    validate_recipe(spec.recipe)?;
    if spec.branches.len() < 2 || spec.branches.len() > 4 {
        return Err(PtxGenError::InvalidSpec {
            reason: format!(
                "horizontal fused gemv requires 2..=4 branches, got {}",
                spec.branches.len()
            ),
        });
    }
    if let Some(r) = spec.lora_rank {
        if r == 0 || r > SM75_MAX_LORA_RANK {
            return Err(PtxGenError::InvalidLoraRank {
                rank: r,
                max_rank: SM75_MAX_LORA_RANK,
            });
        }
    }
    let threads = spec.recipe.threads_per_cta();
    let bounds = LaunchBounds::new(threads, u32::from(spec.recipe.min_ctas_per_sm))?;
    let mut b = PtxKernelBuilder::new(&spec.name, bounds)?;

    let nb_br = spec.branches.len();
    for br in &spec.branches {
        b.add_param(PtxParam::u64(&format!("p_w_{}", br.name)))?;
    }
    b.add_param(PtxParam::u64("p_x_q8"))?;
    for br in &spec.branches {
        b.add_param(PtxParam::u64(&format!("p_y_{}", br.name)))?;
    }
    for br in &spec.branches {
        b.add_param(PtxParam::u32(&format!("p_n_{}", br.name)))?;
    }
    b.add_param(PtxParam::u32("p_m"))?;
    b.add_param(PtxParam::u32("p_k"))?;

    let mut w_regs = Vec::with_capacity(nb_br);
    let mut y_regs = Vec::with_capacity(nb_br);
    let mut n_regs = Vec::with_capacity(nb_br);
    for br in &spec.branches {
        let r = b.alloc_b64();
        b.emit(PtxOp::LdParamU64 {
            dst: r,
            param: format!("p_w_{}", br.name),
        })?;
        w_regs.push(r);
    }
    let x_base = b.alloc_b64();
    b.emit(PtxOp::LdParamU64 {
        dst: x_base,
        param: "p_x_q8".to_string(),
    })?;
    for br in &spec.branches {
        let r = b.alloc_b64();
        b.emit(PtxOp::LdParamU64 {
            dst: r,
            param: format!("p_y_{}", br.name),
        })?;
        y_regs.push(r);
    }
    for br in &spec.branches {
        let r = b.alloc_b32();
        b.emit(PtxOp::LdParamU32 {
            dst: r,
            param: format!("p_n_{}", br.name),
        })?;
        let ur = if spec.recipe.ur_hoist {
            b.emit_uniform_bcast_u32(r)?.reg()
        } else {
            r
        };
        n_regs.push(ur);
    }
    let m_reg = b.alloc_b32();
    let k_reg = b.alloc_b32();
    b.emit(PtxOp::LdParamU32 {
        dst: m_reg,
        param: "p_m".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: k_reg,
        param: "p_k".to_string(),
    })?;
    let m_eff = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(m_reg)?.reg()
    } else {
        m_reg
    };
    let k_eff = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(k_reg)?.reg()
    } else {
        k_reg
    };

    let tid = b.alloc_b32();
    let ctaid_x = b.alloc_b32();
    let nctaid_x = b.alloc_b32();
    let ctaid_y = b.alloc_b32();
    let nctaid_y = b.alloc_b32();
    let wid = b.alloc_b32();
    let lane = b.alloc_b32();
    b.emit(PtxOp::MovSpecial {
        dst: tid,
        sreg: SpecialReg::TidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid_x,
        sreg: SpecialReg::CtaidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: nctaid_x,
        sreg: SpecialReg::NctaidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid_y,
        sreg: SpecialReg::CtaidY,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: nctaid_y,
        sreg: SpecialReg::NctaidY,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: wid,
        a: tid,
        shift: 5,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: lane,
        a: tid,
        imm: 31,
    })?;

    let warps_per_cta = u32::from(spec.recipe.warps_per_cta);
    let rpw = if spec.recipe.rows_per_warp >= 2 { 2u32 } else { 1u32 };
    let reg_m = (spec.recipe.m_tile as usize).clamp(1, 4);

    let global_wid = b.alloc_b32();
    let total_warps = b.alloc_b32();
    let g_row_start = b.alloc_b32();
    let row_step = b.alloc_b32();
    b.emit(PtxOp::MulLoU32Imm {
        dst: global_wid,
        a: ctaid_x,
        imm: warps_per_cta,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: global_wid,
        a: global_wid,
        b: wid,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: total_warps,
        a: nctaid_x,
        imm: warps_per_cta,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: g_row_start,
        a: global_wid,
        imm: rpw,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: row_step,
        a: total_warps,
        imm: rpw,
    })?;

    let mut prefix_regs = Vec::with_capacity(nb_br + 1);
    let p0 = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: p0, imm: 0 })?;
    prefix_regs.push(p0);
    for idx in 0..nb_br {
        let next_p = b.alloc_b32();
        b.emit(PtxOp::AddS32 {
            dst: next_p,
            a: prefix_regs[idx],
            b: n_regs[idx],
        })?;
        prefix_regs.push(next_p);
    }
    let n_total = prefix_regs[nb_br];

    let nb32 = b.alloc_b32();
    let x_row_bytes_lo = b.alloc_b32();
    let x_row_stride_u64 = b.alloc_b64();
    b.emit(PtxOp::ShrU32Imm {
        dst: nb32,
        a: k_eff,
        shift: 5,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: x_row_bytes_lo,
        a: nb32,
        imm: BLOCK_Q8_1_BYTES as u32,
    })?;
    b.emit(PtxOp::CvtU64FromU32 {
        dst: x_row_stride_u64,
        src: x_row_bytes_lo,
    })?;

    let p_lane0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_lane0,
        cmp: CmpOp::Eq,
        a: lane,
        imm: 0,
    })?;

    let m0 = b.alloc_b32();
    let m_step = b.alloc_b32();
    b.emit(PtxOp::MulLoU32Imm {
        dst: m0,
        a: ctaid_y,
        imm: reg_m as u32,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: m_step,
        a: nctaid_y,
        imm: reg_m as u32,
    })?;

    let p_m_zero = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_m_zero,
        cmp: CmpOp::Ge,
        a: m0,
        b: m_eff,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_m_zero),
        target: "hf_exit".to_string(),
    })?;

    let all_same_quant = spec
        .branches
        .iter()
        .all(|br| br.quant == spec.branches[0].quant);

    b.emit(PtxOp::Label {
        name: "hf_m_loop".to_string(),
    })?;
    let rem_m = b.alloc_b32();
    let mc = b.alloc_b32();
    b.emit(PtxOp::SubS32 {
        dst: rem_m,
        a: m_eff,
        b: m0,
    })?;
    b.emit(PtxOp::MinS32Imm {
        dst: mc,
        a: rem_m,
        imm: reg_m as i32,
    })?;
    let mut p_m_ok = Vec::with_capacity(reg_m.saturating_sub(1));
    for mi in 1..reg_m {
        let pm = b.alloc_pred();
        b.emit(PtxOp::SetpS32Imm {
            dst: pm,
            cmp: CmpOp::Gt,
            a: mc,
            imm: mi as i32,
        })?;
        p_m_ok.push(pm);
    }

    let x_row_m0 = b.alloc_b64();
    b.emit(PtxOp::MadWideU32 {
        dst: x_row_m0,
        a: m0,
        b: x_row_bytes_lo,
        c: x_base,
    })?;

    let g_row = b.alloc_b32();
    b.emit(PtxOp::MovU32 {
        dst: g_row,
        src: g_row_start,
    })?;
    b.emit(PtxOp::Label {
        name: "hf_row_loop".to_string(),
    })?;
    let p_row_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_row_done,
        cmp: CmpOp::Ge,
        a: g_row,
        b: n_total,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_row_done),
        target: "hf_m_next".to_string(),
    })?;

    if all_same_quant {
        let q0 = spec.branches[0].quant;
        let rb64 = emit_row_bytes_for_quant(&mut b, q0, k_eff)?;
        let rb_lo = b.alloc_b32();
        let rb_hi = b.alloc_b32();
        b.emit(PtxOp::UnpackB64ToB32 {
            lo: rb_lo,
            hi: rb_hi,
            src: rb64,
        })?;

        let resolve_row = |b: &mut PtxKernelBuilder,
                           row_idx: Reg32|
         -> Result<(Reg64, Reg64, Reg64), PtxGenError> {
            let last = nb_br - 1;
            let mut w_sel = w_regs[last];
            let mut y_sel = y_regs[last];
            let mut n_sel = n_regs[last];
            let mut pref_sel = prefix_regs[last];
            for bi in (0..last).rev() {
                let p_lt = b.alloc_pred();
                b.emit(PtxOp::SetpS32 {
                    dst: p_lt,
                    cmp: CmpOp::Lt,
                    a: row_idx,
                    b: prefix_regs[bi + 1],
                })?;
                let nw = b.alloc_b64();
                let ny = b.alloc_b64();
                let nn = b.alloc_b32();
                let np = b.alloc_b32();
                b.emit(PtxOp::SelpB64 {
                    dst: nw,
                    a: w_regs[bi],
                    b: w_sel,
                    pred: p_lt,
                })?;
                b.emit(PtxOp::SelpB64 {
                    dst: ny,
                    a: y_regs[bi],
                    b: y_sel,
                    pred: p_lt,
                })?;
                b.emit(PtxOp::SelpB32 {
                    dst: nn,
                    a: n_regs[bi],
                    b: n_sel,
                    pred: p_lt,
                })?;
                b.emit(PtxOp::SelpB32 {
                    dst: np,
                    a: prefix_regs[bi],
                    b: pref_sel,
                    pred: p_lt,
                })?;
                w_sel = nw;
                y_sel = ny;
                n_sel = nn;
                pref_sel = np;
            }
            let local_n = b.alloc_b32();
            b.emit(PtxOp::SubS32 {
                dst: local_n,
                a: row_idx,
                b: pref_sel,
            })?;
            let w_row = b.alloc_b64();
            b.emit(PtxOp::MadWideU32 {
                dst: w_row,
                a: local_n,
                b: rb_lo,
                c: w_sel,
            })?;
            let y_idx = b.alloc_b32();
            let y_ptr = b.alloc_b64();
            let y_stride = b.alloc_b64();
            b.emit(PtxOp::MadLoS32 {
                dst: y_idx,
                a: m0,
                b: n_sel,
                c: local_n,
            })?;
            b.emit(PtxOp::MadWideU32Imm {
                dst: y_ptr,
                a: y_idx,
                imm: 4,
                c: y_sel,
            })?;
            b.emit(PtxOp::MulWideU32Imm {
                dst: y_stride,
                a: n_sel,
                imm: 4,
            })?;
            Ok((w_row, y_ptr, y_stride))
        };

        let (w_row0, y_ptr0, y_stride0) = resolve_row(&mut b, g_row)?;
        let r1_info = if rpw == 2 {
            let g_row1 = b.alloc_b32();
            b.emit(PtxOp::AddU32Imm {
                dst: g_row1,
                a: g_row,
                imm: 1,
            })?;
            let p_has_r1 = b.alloc_pred();
            b.emit(PtxOp::SetpS32 {
                dst: p_has_r1,
                cmp: CmpOp::Lt,
                a: g_row1,
                b: n_total,
            })?;
            let g_row1_safe = b.alloc_b32();
            b.emit(PtxOp::SelpB32 {
                dst: g_row1_safe,
                a: g_row1,
                b: g_row,
                pred: p_has_r1,
            })?;
            let (w_row1, y_ptr1, y_stride1) = resolve_row(&mut b, g_row1_safe)?;
            Some((w_row1, y_ptr1, y_stride1, p_has_r1))
        } else {
            None
        };

        let (sums0, sums1_opt) = emit_dot_quant_pair_mt(
            &mut b,
            q0,
            w_row0,
            r1_info.map(|(w1, _, _, p1)| (w1, Some(p1))),
            x_row_m0,
            x_row_stride_u64,
            k_eff,
            lane,
            mc,
            reg_m,
            PtrKind::DeviceVram,
            spec.recipe.ld_policy,
            "hf",
        )?;

        for mi in 0..reg_m {
            if mi > 0 {
                b.emit(PtxOp::AddU64 {
                    dst: y_ptr0,
                    a: y_ptr0,
                    b: y_stride0,
                })?;
                if let Some((_, yp1, ys1, _)) = r1_info {
                    b.emit(PtxOp::AddU64 {
                        dst: yp1,
                        a: yp1,
                        b: ys1,
                    })?;
                }
            }
            let p_wr0 = if mi == 0 {
                p_lane0
            } else {
                let p = b.alloc_pred();
                b.emit(PtxOp::AndPred {
                    dst: p,
                    a: p_lane0,
                    b: p_m_ok[mi - 1],
                })?;
                p
            };
            b.emit_pred(
                PredGuard::if_true(p_wr0),
                PtxOp::StGlobalF32 {
                    addr: y_ptr0,
                    offset: 0,
                    val: sums0[mi],
                },
            )?;
            if let (Some((_, yp1, _, p_r1)), Some(ref sums1)) = (r1_info, &sums1_opt) {
                let p_wr1 = b.alloc_pred();
                b.emit(PtxOp::AndPred {
                    dst: p_wr1,
                    a: p_wr0,
                    b: p_r1,
                })?;
                b.emit_pred(
                    PredGuard::if_true(p_wr1),
                    PtxOp::StGlobalF32 {
                        addr: yp1,
                        offset: 0,
                        val: sums1[mi],
                    },
                )?;
            }
        }
    } else {
        for sub_r in 0..rpw {
            let cur_row = b.alloc_b32();
            if sub_r == 0 {
                b.emit(PtxOp::MovU32 {
                    dst: cur_row,
                    src: g_row,
                })?;
            } else {
                b.emit(PtxOp::AddU32Imm {
                    dst: cur_row,
                    a: g_row,
                    imm: sub_r as i32,
                })?;
                let p_sub_oob = b.alloc_pred();
                b.emit(PtxOp::SetpS32 {
                    dst: p_sub_oob,
                    cmp: CmpOp::Ge,
                    a: cur_row,
                    b: n_total,
                })?;
                b.emit(PtxOp::BraPred {
                    guard: PredGuard::if_true(p_sub_oob),
                    target: "hf_row_adv".to_string(),
                })?;
            }
            let lbl_sub_done = format!("hf_sub_done_{}", sub_r);
            for (bi, br) in spec.branches.iter().enumerate() {
                let lbl_next_br = format!("hf_br_next_{}_{}", sub_r, bi);
                if bi + 1 < nb_br {
                    let p_in_br = b.alloc_pred();
                    b.emit(PtxOp::SetpS32 {
                        dst: p_in_br,
                        cmp: CmpOp::Lt,
                        a: cur_row,
                        b: prefix_regs[bi + 1],
                    })?;
                    b.emit(PtxOp::BraPred {
                        guard: PredGuard::if_false(p_in_br),
                        target: lbl_next_br.clone(),
                    })?;
                }
                let local_n = b.alloc_b32();
                b.emit(PtxOp::SubS32 {
                    dst: local_n,
                    a: cur_row,
                    b: prefix_regs[bi],
                })?;
                let rb64 = emit_row_bytes_for_quant(&mut b, br.quant, k_eff)?;
                let rb_lo = b.alloc_b32();
                let rb_hi = b.alloc_b32();
                b.emit(PtxOp::UnpackB64ToB32 {
                    lo: rb_lo,
                    hi: rb_hi,
                    src: rb64,
                })?;
                let w_row = b.alloc_b64();
                b.emit(PtxOp::MadWideU32 {
                    dst: w_row,
                    a: local_n,
                    b: rb_lo,
                    c: w_regs[bi],
                })?;
                let (sums0, _) = emit_dot_quant_pair_mt(
                    &mut b,
                    br.quant,
                    w_row,
                    None,
                    x_row_m0,
                    x_row_stride_u64,
                    k_eff,
                    lane,
                    mc,
                    reg_m,
                    PtrKind::DeviceVram,
                    spec.recipe.ld_policy,
                    &format!("hf_s{}_b{}", sub_r, bi),
                )?;
                let y_idx = b.alloc_b32();
                let y_ptr = b.alloc_b64();
                let y_stride = b.alloc_b64();
                b.emit(PtxOp::MadLoS32 {
                    dst: y_idx,
                    a: m0,
                    b: n_regs[bi],
                    c: local_n,
                })?;
                b.emit(PtxOp::MadWideU32Imm {
                    dst: y_ptr,
                    a: y_idx,
                    imm: 4,
                    c: y_regs[bi],
                })?;
                b.emit(PtxOp::MulWideU32Imm {
                    dst: y_stride,
                    a: n_regs[bi],
                    imm: 4,
                })?;
                for mi in 0..reg_m {
                    if mi > 0 {
                        b.emit(PtxOp::AddU64 {
                            dst: y_ptr,
                            a: y_ptr,
                            b: y_stride,
                        })?;
                    }
                    let p_wr = if mi == 0 {
                        p_lane0
                    } else {
                        let p = b.alloc_pred();
                        b.emit(PtxOp::AndPred {
                            dst: p,
                            a: p_lane0,
                            b: p_m_ok[mi - 1],
                        })?;
                        p
                    };
                    b.emit_pred(
                        PredGuard::if_true(p_wr),
                        PtxOp::StGlobalF32 {
                            addr: y_ptr,
                            offset: 0,
                            val: sums0[mi],
                        },
                    )?;
                }
                b.emit(PtxOp::Bra {
                    target: lbl_sub_done.clone(),
                })?;
                if bi + 1 < nb_br {
                    b.emit(PtxOp::Label { name: lbl_next_br })?;
                }
            }
            b.emit(PtxOp::Label { name: lbl_sub_done })?;
        }
    }

    b.emit(PtxOp::Label {
        name: "hf_row_adv".to_string(),
    })?;
    b.emit(PtxOp::AddS32 {
        dst: g_row,
        a: g_row,
        b: row_step,
    })?;
    b.emit(PtxOp::Bra {
        target: "hf_row_loop".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "hf_m_next".to_string(),
    })?;
    b.emit(PtxOp::AddS32 {
        dst: m0,
        a: m0,
        b: m_step,
    })?;
    let p_m_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_m_cont,
        cmp: CmpOp::Lt,
        a: m0,
        b: m_eff,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_m_cont),
        target: "hf_m_loop".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "hf_exit".to_string(),
    })?;
    b.emit(PtxOp::Ret)?;
    b.build()
}

pub fn emit_fused_gate_up_swiglu_q8_kernel(
    spec: &FusedGateUpSwiGluSpec,
) -> Result<crate::emit::PtxKernel, PtxGenError> {
    validate_recipe(spec.recipe)?;
    validate_epilogue(EpilogueOp::SwiGluQ8 {
        limit: spec.swiglu_limit,
    })?;
    let reg_m = (spec.recipe.m_tile as usize).clamp(1, 4);
    let bounds = LaunchBounds::new(256, u32::from(spec.recipe.min_ctas_per_sm))?;
    let mut b = PtxKernelBuilder::new(&spec.name, bounds)?;
    let s_mid = b.alloc_smem("s_mid", 16, (reg_m as u32) * 32 * 4)?;

    b.add_param(PtxParam::u64("p_w_gate"))?;
    b.add_param(PtxParam::u64("p_w_up"))?;
    b.add_param(PtxParam::u64("p_x_q8"))?;
    b.add_param(PtxParam::u64("p_out_f32"))?;
    b.add_param(PtxParam::u64("p_out_q8_1"))?;
    b.add_param(PtxParam::u32("p_m"))?;
    b.add_param(PtxParam::u32("p_n"))?;
    b.add_param(PtxParam::u32("p_k"))?;

    let wg_base = b.alloc_b64();
    let wu_base = b.alloc_b64();
    let x_base = b.alloc_b64();
    let out_f32 = b.alloc_b64();
    let out_q8 = b.alloc_b64();
    let m_reg = b.alloc_b32();
    let n_reg = b.alloc_b32();
    let k_reg = b.alloc_b32();
    b.emit(PtxOp::LdParamU64 {
        dst: wg_base,
        param: "p_w_gate".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: wu_base,
        param: "p_w_up".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: x_base,
        param: "p_x_q8".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: out_f32,
        param: "p_out_f32".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: out_q8,
        param: "p_out_q8_1".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: m_reg,
        param: "p_m".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: n_reg,
        param: "p_n".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: k_reg,
        param: "p_k".to_string(),
    })?;

    let m_eff = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(m_reg)?.reg()
    } else {
        m_reg
    };
    let k_eff = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(k_reg)?.reg()
    } else {
        k_reg
    };
    let n_eff = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(n_reg)?.reg()
    } else {
        n_reg
    };

    let tid = b.alloc_b32();
    let ctaid_x = b.alloc_b32();
    let ctaid_y = b.alloc_b32();
    let wid = b.alloc_b32();
    let lane = b.alloc_b32();
    b.emit(PtxOp::MovSpecial {
        dst: tid,
        sreg: SpecialReg::TidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid_x,
        sreg: SpecialReg::CtaidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid_y,
        sreg: SpecialReg::CtaidY,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: wid,
        a: tid,
        shift: 5,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: lane,
        a: tid,
        imm: 31,
    })?;

    let n_tile = b.alloc_b32();
    let m0 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: n_tile,
        a: ctaid_x,
        shift: 5,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: m0,
        a: ctaid_y,
        imm: reg_m as u32,
    })?;
    let p_oob_m = b.alloc_pred();
    let p_oob_n = b.alloc_pred();
    let p_oob = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_oob_m,
        cmp: CmpOp::Ge,
        a: m0,
        b: m_eff,
    })?;
    b.emit(PtxOp::SetpS32 {
        dst: p_oob_n,
        cmp: CmpOp::Ge,
        a: n_tile,
        b: n_eff,
    })?;
    b.emit(PtxOp::OrPred {
        dst: p_oob,
        a: p_oob_m,
        b: p_oob_n,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_oob),
        target: "sw_exit".to_string(),
    })?;

    let rem_m = b.alloc_b32();
    let mc = b.alloc_b32();
    b.emit(PtxOp::SubS32 {
        dst: rem_m,
        a: m_eff,
        b: m0,
    })?;
    b.emit(PtxOp::MinS32Imm {
        dst: mc,
        a: rem_m,
        imm: reg_m as i32,
    })?;
    let mut p_m_ok = Vec::with_capacity(reg_m.saturating_sub(1));
    for mi in 1..reg_m {
        let pm = b.alloc_pred();
        b.emit(PtxOp::SetpS32Imm {
            dst: pm,
            cmp: CmpOp::Gt,
            a: mc,
            imm: mi as i32,
        })?;
        p_m_ok.push(pm);
    }

    let nb32 = b.alloc_b32();
    let x_row_stride = b.alloc_b32();
    let x_row_stride_u64 = b.alloc_b64();
    let x_row_m0 = b.alloc_b64();
    b.emit(PtxOp::ShrU32Imm {
        dst: nb32,
        a: k_eff,
        shift: 5,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: x_row_stride,
        a: nb32,
        imm: BLOCK_Q8_1_BYTES as u32,
    })?;
    b.emit(PtxOp::CvtU64FromU32 {
        dst: x_row_stride_u64,
        src: x_row_stride,
    })?;
    b.emit(PtxOp::MadWideU32 {
        dst: x_row_m0,
        a: m0,
        b: x_row_stride,
        c: x_base,
    })?;

    let rb64 = emit_row_bytes_for_quant(&mut b, spec.quant, k_eff)?;
    let rb_lo = b.alloc_b32();
    let rb_hi = b.alloc_b32();
    b.emit(PtxOp::UnpackB64ToB32 {
        lo: rb_lo,
        hi: rb_hi,
        src: rb64,
    })?;

    let out_stride_bytes = b.alloc_b64();
    b.emit(PtxOp::MulWideU32Imm {
        dst: out_stride_bytes,
        a: n_eff,
        imm: 4,
    })?;

    let s_base = b.alloc_b64();
    b.emit(PtxOp::MovSmemAddr {
        dst: s_base,
        sym: s_mid,
    })?;
    let p_lane0 = b.alloc_pred();
    let p_has_f32 = b.alloc_pred();
    let p_wr_f32 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_lane0,
        cmp: CmpOp::Eq,
        a: lane,
        imm: 0,
    })?;
    b.emit(PtxOp::SetpU64Imm {
        dst: p_has_f32,
        cmp: CmpOp::Ne,
        a: out_f32,
        imm: 0,
    })?;
    b.emit(PtxOp::AndPred {
        dst: p_wr_f32,
        a: p_lane0,
        b: p_has_f32,
    })?;

    let zero_f = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: zero_f,
        imm_bits: 0.0f32.to_bits(),
    })?;

    let r_idx = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: r_idx, imm: 0 })?;
    b.emit(PtxOp::Label {
        name: "sw_r_loop".to_string(),
    })?;
    let local_idx = b.alloc_b32();
    let wid_x4 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: wid_x4,
        a: wid,
        shift: 2,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: local_idx,
        a: wid_x4,
        b: r_idx,
    })?;
    let n_row = b.alloc_b32();
    b.emit(PtxOp::AddS32 {
        dst: n_row,
        a: n_tile,
        b: local_idx,
    })?;
    let p_n_ok = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_n_ok,
        cmp: CmpOp::Lt,
        a: n_row,
        b: n_eff,
    })?;
    let n_row_safe = b.alloc_b32();
    b.emit(PtxOp::SelpB32 {
        dst: n_row_safe,
        a: n_row,
        b: n_tile,
        pred: p_n_ok,
    })?;
    let wg_row = b.alloc_b64();
    let wu_row = b.alloc_b64();
    b.emit(PtxOp::MadWideU32 {
        dst: wg_row,
        a: n_row_safe,
        b: rb_lo,
        c: wg_base,
    })?;
    b.emit(PtxOp::MadWideU32 {
        dst: wu_row,
        a: n_row_safe,
        b: rb_lo,
        c: wu_base,
    })?;

    let (g_vals, u_vals_opt) = emit_dot_quant_pair_mt(
        &mut b,
        spec.quant,
        wg_row,
        Some((wu_row, None)),
        x_row_m0,
        x_row_stride_u64,
        k_eff,
        lane,
        mc,
        reg_m,
        PtrKind::DeviceVram,
        spec.recipe.ld_policy,
        "sw",
    )?;
    let u_vals = u_vals_opt.ok_or_else(|| PtxGenError::InvalidSpec {
        reason: "missing up projection accumulator in fused swiglu".to_string(),
    })?;

    let s_ptr_base = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: s_ptr_base,
        a: local_idx,
        imm: 4,
        c: s_base,
    })?;
    let out_idx0 = b.alloc_b32();
    let out_ptr = b.alloc_b64();
    b.emit(PtxOp::MadLoS32 {
        dst: out_idx0,
        a: m0,
        b: n_eff,
        c: n_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: out_ptr,
        a: out_idx0,
        imm: 4,
        c: out_f32,
    })?;

    for mi in 0..reg_m {
        if mi > 0 {
            b.emit(PtxOp::AddU64 {
                dst: out_ptr,
                a: out_ptr,
                b: out_stride_bytes,
            })?;
        }
        let act = emit_silu_f32(&mut b, g_vals[mi])?;
        let u_val = u_vals[mi];
        if let Some(lim) = spec.swiglu_limit {
            let lim_r = b.alloc_f32();
            let neg_lim = b.alloc_f32();
            b.emit(PtxOp::MovF32Imm {
                dst: lim_r,
                imm_bits: lim.to_bits(),
            })?;
            b.emit(PtxOp::MovF32Imm {
                dst: neg_lim,
                imm_bits: (-lim).to_bits(),
            })?;
            b.emit(PtxOp::MinF32 {
                dst: act,
                a: act,
                b: lim_r,
            })?;
            b.emit(PtxOp::MaxF32 {
                dst: u_val,
                a: u_val,
                b: neg_lim,
            })?;
            b.emit(PtxOp::MinF32 {
                dst: u_val,
                a: u_val,
                b: lim_r,
            })?;
        }
        let prod_raw = b.alloc_f32();
        let prod = b.alloc_f32();
        b.emit(PtxOp::MulF32 {
            dst: prod_raw,
            a: act,
            b: u_val,
        })?;
        b.emit(PtxOp::SelpF32 {
            dst: prod,
            a: prod_raw,
            b: zero_f,
            pred: p_n_ok,
        })?;

        let p_sm = if mi == 0 {
            p_lane0
        } else {
            let p = b.alloc_pred();
            b.emit(PtxOp::AndPred {
                dst: p,
                a: p_lane0,
                b: p_m_ok[mi - 1],
            })?;
            p
        };
        b.emit_pred(
            PredGuard::if_true(p_sm),
            PtxOp::StSharedF32 {
                sym: s_mid,
                addr: s_ptr_base,
                offset: (mi as i32) * 128,
                val: prod,
            },
        )?;

        let p_gf_base = b.alloc_pred();
        b.emit(PtxOp::AndPred {
            dst: p_gf_base,
            a: p_wr_f32,
            b: p_n_ok,
        })?;
        let p_gf = if mi == 0 {
            p_gf_base
        } else {
            let p = b.alloc_pred();
            b.emit(PtxOp::AndPred {
                dst: p,
                a: p_gf_base,
                b: p_m_ok[mi - 1],
            })?;
            p
        };
        b.emit_pred(
            PredGuard::if_true(p_gf),
            PtxOp::StGlobalF32 {
                addr: out_ptr,
                offset: 0,
                val: prod,
            },
        )?;
    }

    b.emit(PtxOp::AddU32Imm {
        dst: r_idx,
        a: r_idx,
        imm: 1,
    })?;
    let p_r_cont = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_r_cont,
        cmp: CmpOp::Lt,
        a: r_idx,
        imm: 4,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_r_cont),
        target: "sw_r_loop".to_string(),
    })?;

    b.emit_bar_sync(0)?;

    let p_wid_q = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_wid_q,
        cmp: CmpOp::Lt,
        a: wid,
        b: mc,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_false(p_wid_q),
        target: "sw_exit".to_string(),
    })?;

    let wid_x32 = b.alloc_b32();
    let s_elem = b.alloc_b32();
    let lane_sptr = b.alloc_b64();
    let sv = b.alloc_f32();
    b.emit(PtxOp::ShlB32Imm {
        dst: wid_x32,
        a: wid,
        shift: 5,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: s_elem,
        a: wid_x32,
        b: lane,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: lane_sptr,
        a: s_elem,
        imm: 4,
        c: s_base,
    })?;
    b.emit(PtxOp::LdSharedF32 {
        dst: sv,
        sym: s_mid,
        addr: lane_sptr,
        offset: 0,
    })?;

    let m_out = b.alloc_b32();
    let n_q8_blocks = b.alloc_b32();
    let blk_idx = b.alloc_b32();
    let dst_blk = b.alloc_b64();
    b.emit(PtxOp::AddS32 {
        dst: m_out,
        a: m0,
        b: wid,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: n_q8_blocks,
        a: n_eff,
        shift: 5,
    })?;
    b.emit(PtxOp::MadLoS32 {
        dst: blk_idx,
        a: m_out,
        b: n_q8_blocks,
        c: ctaid_x,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: dst_blk,
        a: blk_idx,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: out_q8,
    })?;
    emit_q8_1_quantize_warp(&mut b, sv, lane, dst_blk)?;

    b.emit(PtxOp::Label {
        name: "sw_exit".to_string(),
    })?;
    b.emit(PtxOp::Ret)?;
    b.build()
}

pub fn emit_fused_down_res_norm_q8_kernel(
    spec: &FusedDownResNormSpec,
) -> Result<crate::emit::PtxKernel, PtxGenError> {
    validate_recipe(spec.recipe)?;
    if let Some(r) = spec.lora_rank {
        if r == 0 || r > SM75_MAX_LORA_RANK {
            return Err(PtxGenError::InvalidLoraRank {
                rank: r,
                max_rank: SM75_MAX_LORA_RANK,
            });
        }
    }
    let bounds = LaunchBounds::new(256, u32::from(spec.recipe.min_ctas_per_sm))?;
    let mut b = PtxKernelBuilder::new(&spec.name, bounds)?;
    let s_warp_sq = b.alloc_smem("s_warp_sq", 16, 8 * 4)?;
    let s_rrms = b.alloc_smem("s_rrms", 16, 4)?;

    b.add_param(PtxParam::u64("p_w_down"))?;
    b.add_param(PtxParam::u64("p_x_q8"))?;
    b.add_param(PtxParam::u64("p_h_io"))?;
    b.add_param(PtxParam::u64("p_norm_w"))?;
    b.add_param(PtxParam::u64("p_out_f32"))?;
    b.add_param(PtxParam::u64("p_out_q8_1"))?;
    b.add_param(PtxParam::u32("p_m"))?;
    b.add_param(PtxParam::u32("p_n"))?;
    b.add_param(PtxParam::u32("p_k"))?;
    b.add_param(PtxParam::f32("p_eps"))?;

    let w_base = b.alloc_b64();
    let x_base = b.alloc_b64();
    let h_base = b.alloc_b64();
    let nw_base = b.alloc_b64();
    let out_f32 = b.alloc_b64();
    let out_q8 = b.alloc_b64();
    let m_reg = b.alloc_b32();
    let n_reg = b.alloc_b32();
    let k_reg = b.alloc_b32();
    let eps_reg = b.alloc_f32();
    b.emit(PtxOp::LdParamU64 {
        dst: w_base,
        param: "p_w_down".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: x_base,
        param: "p_x_q8".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: h_base,
        param: "p_h_io".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: nw_base,
        param: "p_norm_w".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: out_f32,
        param: "p_out_f32".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: out_q8,
        param: "p_out_q8_1".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: m_reg,
        param: "p_m".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: n_reg,
        param: "p_n".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: k_reg,
        param: "p_k".to_string(),
    })?;
    b.emit(PtxOp::LdParamF32 {
        dst: eps_reg,
        param: "p_eps".to_string(),
    })?;

    let tid = b.alloc_b32();
    let m_idx = b.alloc_b32();
    let wid = b.alloc_b32();
    let lane = b.alloc_b32();
    b.emit(PtxOp::MovSpecial {
        dst: tid,
        sreg: SpecialReg::TidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: m_idx,
        sreg: SpecialReg::CtaidX,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: wid,
        a: tid,
        shift: 5,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: lane,
        a: tid,
        imm: 31,
    })?;

    let p_oob = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_oob,
        cmp: CmpOp::Ge,
        a: m_idx,
        b: m_reg,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_oob),
        target: "drn_exit".to_string(),
    })?;

    let nb32_k = b.alloc_b32();
    let x_stride = b.alloc_b32();
    let x_row = b.alloc_b64();
    b.emit(PtxOp::ShrU32Imm {
        dst: nb32_k,
        a: k_reg,
        shift: 5,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: x_stride,
        a: nb32_k,
        imm: BLOCK_Q8_1_BYTES as u32,
    })?;
    b.emit(PtxOp::MadWideU32 {
        dst: x_row,
        a: m_idx,
        b: x_stride,
        c: x_base,
    })?;

    let m_n = b.alloc_b32();
    let h_row = b.alloc_b64();
    let out_f32_row = b.alloc_b64();
    b.emit(PtxOp::MulLoS32 {
        dst: m_n,
        a: m_idx,
        b: n_reg,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: h_row,
        a: m_n,
        imm: 4,
        c: h_base,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: out_f32_row,
        a: m_n,
        imm: 4,
        c: out_f32,
    })?;

    let rb64 = emit_row_bytes_for_quant(&mut b, spec.quant, k_reg)?;
    let rb_lo = b.alloc_b32();
    let rb_hi = b.alloc_b32();
    b.emit(PtxOp::UnpackB64ToB32 {
        lo: rb_lo,
        hi: rb_hi,
        src: rb64,
    })?;

    let p_lane0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_lane0,
        cmp: CmpOp::Eq,
        a: lane,
        imm: 0,
    })?;

    let sum_sq = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: sum_sq,
        imm_bits: 0.0f32.to_bits(),
    })?;
    let n_cur = b.alloc_b32();
    b.emit(PtxOp::MovU32 {
        dst: n_cur,
        src: wid,
    })?;
    b.emit(PtxOp::Label {
        name: "drn_row_loop".to_string(),
    })?;
    let p_row_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_row_done,
        cmp: CmpOp::Ge,
        a: n_cur,
        b: n_reg,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_row_done),
        target: "drn_norm_phase".to_string(),
    })?;

    let w_row = b.alloc_b64();
    b.emit(PtxOp::MadWideU32 {
        dst: w_row,
        a: n_cur,
        b: rb_lo,
        c: w_base,
    })?;
    let down_v = emit_dot_quant_row(
        &mut b,
        spec.quant,
        w_row,
        x_row,
        k_reg,
        lane,
        PtrKind::DeviceVram,
        spec.recipe.ld_policy,
        spec.recipe.prefetch_stages,
        "drn",
    )?;
    let h_ptr = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: h_ptr,
        a: n_cur,
        imm: 4,
        c: h_row,
    })?;
    let h_old = b.alloc_f32();
    let h_new = b.alloc_f32();
    b.emit_pred(
        PredGuard::if_true(p_lane0),
        PtxOp::LdGlobalF32 {
            dst: h_old,
            addr: h_ptr,
            offset: 0,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Ca,
        },
    )?;
    b.emit_pred(
        PredGuard::if_true(p_lane0),
        PtxOp::AddF32 {
            dst: h_new,
            a: h_old,
            b: down_v,
        },
    )?;
    b.emit_pred(
        PredGuard::if_true(p_lane0),
        PtxOp::StGlobalF32 {
            addr: h_ptr,
            offset: 0,
            val: h_new,
        },
    )?;
    b.emit_pred(
        PredGuard::if_true(p_lane0),
        PtxOp::FmaRnF32 {
            dst: sum_sq,
            a: h_new,
            b: h_new,
            c: sum_sq,
        },
    )?;
    b.emit(PtxOp::AddU32Imm {
        dst: n_cur,
        a: n_cur,
        imm: 8,
    })?;
    b.emit(PtxOp::Bra {
        target: "drn_row_loop".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "drn_norm_phase".to_string(),
    })?;
    let s_w_base = b.alloc_b64();
    let s_w_ptr = b.alloc_b64();
    b.emit(PtxOp::MovSmemAddr {
        dst: s_w_base,
        sym: s_warp_sq,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: s_w_ptr,
        a: wid,
        imm: 4,
        c: s_w_base,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_lane0),
        PtxOp::StSharedF32 {
            sym: s_warp_sq,
            addr: s_w_ptr,
            offset: 0,
            val: sum_sq,
        },
    )?;
    b.emit_bar_sync(0)?;

    let p_tid0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_tid0,
        cmp: CmpOp::Eq,
        a: tid,
        imm: 0,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_false(p_tid0),
        target: "drn_after_rrms".to_string(),
    })?;
    let tot_sq = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: tot_sq,
        imm_bits: 0.0f32.to_bits(),
    })?;
    for w in 0..8i32 {
        let wv = b.alloc_f32();
        b.emit(PtxOp::LdSharedF32 {
            dst: wv,
            sym: s_warp_sq,
            addr: s_w_base,
            offset: w * 4,
        })?;
        b.emit(PtxOp::AddF32 {
            dst: tot_sq,
            a: tot_sq,
            b: wv,
        })?;
    }
    let fn_f = b.alloc_f32();
    b.emit(PtxOp::CvtF32FromU32 {
        dst: fn_f,
        src: n_reg,
    })?;
    let inv_n = emit_rcp_nr1_f32(&mut b, fn_f)?;
    let mean_sq = b.alloc_f32();
    let rrms = b.alloc_f32();
    b.emit(PtxOp::FmaRnF32 {
        dst: mean_sq,
        a: tot_sq,
        b: inv_n,
        c: eps_reg,
    })?;
    b.emit(PtxOp::RsqrtApproxFtzF32 {
        dst: rrms,
        src: mean_sq,
    })?;
    let s_rrms_ptr = b.alloc_b64();
    b.emit(PtxOp::MovSmemAddr {
        dst: s_rrms_ptr,
        sym: s_rrms,
    })?;
    b.emit(PtxOp::StSharedF32 {
        sym: s_rrms,
        addr: s_rrms_ptr,
        offset: 0,
        val: rrms,
    })?;

    b.emit(PtxOp::Label {
        name: "drn_after_rrms".to_string(),
    })?;
    b.emit_bar_sync(0)?;

    let p_has_nw = b.alloc_pred();
    b.emit(PtxOp::SetpU64Imm {
        dst: p_has_nw,
        cmp: CmpOp::Ne,
        a: nw_base,
        imm: 0,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_false(p_has_nw),
        target: "drn_exit".to_string(),
    })?;

    let s_rrms_rd = b.alloc_b64();
    let rrms_bcast = b.alloc_f32();
    b.emit(PtxOp::MovSmemAddr {
        dst: s_rrms_rd,
        sym: s_rrms,
    })?;
    b.emit(PtxOp::LdSharedF32 {
        dst: rrms_bcast,
        sym: s_rrms,
        addr: s_rrms_rd,
        offset: 0,
    })?;

    let n_q8_blocks = b.alloc_b32();
    let out_q8_row = b.alloc_b64();
    b.emit(PtxOp::ShrU32Imm {
        dst: n_q8_blocks,
        a: n_reg,
        shift: 5,
    })?;
    let m_nq8 = b.alloc_b32();
    b.emit(PtxOp::MulLoS32 {
        dst: m_nq8,
        a: m_idx,
        b: n_q8_blocks,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: out_q8_row,
        a: m_nq8,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: out_q8,
    })?;

    let p_has_of32 = b.alloc_pred();
    let p_has_oq8 = b.alloc_pred();
    b.emit(PtxOp::SetpU64Imm {
        dst: p_has_of32,
        cmp: CmpOp::Ne,
        a: out_f32,
        imm: 0,
    })?;
    b.emit(PtxOp::SetpU64Imm {
        dst: p_has_oq8,
        cmp: CmpOp::Ne,
        a: out_q8,
        imm: 0,
    })?;

    let blk_i = b.alloc_b32();
    b.emit(PtxOp::MovU32 {
        dst: blk_i,
        src: wid,
    })?;
    b.emit(PtxOp::Label {
        name: "drn_q8_loop".to_string(),
    })?;
    let p_q8_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_q8_done,
        cmp: CmpOp::Ge,
        a: blk_i,
        b: n_q8_blocks,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_q8_done),
        target: "drn_exit".to_string(),
    })?;
    let elem = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: elem,
        a: blk_i,
        shift: 5,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: elem,
        a: elem,
        b: lane,
    })?;
    let hp = b.alloc_b64();
    let nwp = b.alloc_b64();
    let ofp = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: hp,
        a: elem,
        imm: 4,
        c: h_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: nwp,
        a: elem,
        imm: 4,
        c: nw_base,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: ofp,
        a: elem,
        imm: 4,
        c: out_f32_row,
    })?;
    let hv = b.alloc_f32();
    let nwv = b.alloc_f32();
    let yv = b.alloc_f32();
    b.emit(PtxOp::LdGlobalF32 {
        dst: hv,
        addr: hp,
        offset: 0,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Ca,
    })?;
    b.emit(PtxOp::LdGlobalF32 {
        dst: nwv,
        addr: nwp,
        offset: 0,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;
    b.emit(PtxOp::MulF32 {
        dst: yv,
        a: hv,
        b: rrms_bcast,
    })?;
    b.emit(PtxOp::MulF32 {
        dst: yv,
        a: yv,
        b: nwv,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_has_of32),
        PtxOp::StGlobalF32 {
            addr: ofp,
            offset: 0,
            val: yv,
        },
    )?;

    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_false(p_has_oq8),
        target: "drn_q8_adv".to_string(),
    })?;
    let dst_blk = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: dst_blk,
        a: blk_i,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: out_q8_row,
    })?;
    emit_q8_1_quantize_warp(&mut b, yv, lane, dst_blk)?;

    b.emit(PtxOp::Label {
        name: "drn_q8_adv".to_string(),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: blk_i,
        a: blk_i,
        imm: 8,
    })?;
    b.emit(PtxOp::Bra {
        target: "drn_q8_loop".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "drn_exit".to_string(),
    })?;
    b.emit(PtxOp::Ret)?;
    b.build()
}

pub fn emit_lora_low_rank_add_kernel(
    name: &str,
    rank: u32,
    recipe: KernelRecipe,
) -> Result<crate::emit::PtxKernel, PtxGenError> {
    validate_recipe(recipe)?;
    validate_epilogue(EpilogueOp::LoraLowRankAdd { rank })?;
    let bounds = LaunchBounds::new(128, u32::from(recipe.min_ctas_per_sm))?;
    let mut b = PtxKernelBuilder::new(name, bounds)?;
    let s_h = b.alloc_smem("s_lora_h", 16, SM75_MAX_LORA_RANK * 4)?;

    b.add_param(PtxParam::u64("p_x_f32"))?;
    b.add_param(PtxParam::u64("p_a_f16"))?;
    b.add_param(PtxParam::u64("p_b_f16"))?;
    b.add_param(PtxParam::u64("p_y_io"))?;
    b.add_param(PtxParam::u64("p_row_scales"))?;
    b.add_param(PtxParam::u32("p_m"))?;
    b.add_param(PtxParam::u32("p_n"))?;
    b.add_param(PtxParam::u32("p_k"))?;
    b.add_param(PtxParam::u32("p_rank"))?;
    b.add_param(PtxParam::f32("p_default_scale"))?;

    let x_base = b.alloc_b64();
    let a_base = b.alloc_b64();
    let b_base = b.alloc_b64();
    let y_base = b.alloc_b64();
    let rs_base = b.alloc_b64();
    let m_reg = b.alloc_b32();
    let n_reg = b.alloc_b32();
    let k_reg = b.alloc_b32();
    let rank_reg = b.alloc_b32();
    let def_scale = b.alloc_f32();

    b.emit(PtxOp::LdParamU64 {
        dst: x_base,
        param: "p_x_f32".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: a_base,
        param: "p_a_f16".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: b_base,
        param: "p_b_f16".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: y_base,
        param: "p_y_io".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: rs_base,
        param: "p_row_scales".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: m_reg,
        param: "p_m".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: n_reg,
        param: "p_n".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: k_reg,
        param: "p_k".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: rank_reg,
        param: "p_rank".to_string(),
    })?;
    b.emit(PtxOp::LdParamF32 {
        dst: def_scale,
        param: "p_default_scale".to_string(),
    })?;

    let tid = b.alloc_b32();
    let ctaid_x = b.alloc_b32();
    let m_idx = b.alloc_b32();
    let wid = b.alloc_b32();
    let lane = b.alloc_b32();
    b.emit(PtxOp::MovSpecial {
        dst: tid,
        sreg: SpecialReg::TidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid_x,
        sreg: SpecialReg::CtaidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: m_idx,
        sreg: SpecialReg::CtaidY,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: wid,
        a: tid,
        shift: 5,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: lane,
        a: tid,
        imm: 31,
    })?;

    let p_oob_m = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_oob_m,
        cmp: CmpOp::Ge,
        a: m_idx,
        b: m_reg,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_oob_m),
        target: "lora_exit".to_string(),
    })?;

    let scale = b.alloc_f32();
    b.emit(PtxOp::MovF32 {
        dst: scale,
        src: def_scale,
    })?;
    let p_has_rs = b.alloc_pred();
    b.emit(PtxOp::SetpU64Imm {
        dst: p_has_rs,
        cmp: CmpOp::Ne,
        a: rs_base,
        imm: 0,
    })?;
    let rs_ptr = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: rs_ptr,
        a: m_idx,
        imm: 4,
        c: rs_base,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_has_rs),
        PtxOp::LdGlobalF32 {
            dst: scale,
            addr: rs_ptr,
            offset: 0,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Nc,
        },
    )?;

    let p_zero_scale = b.alloc_pred();
    let p_zero_rank = b.alloc_pred();
    let p_skip_all = b.alloc_pred();
    b.emit(PtxOp::SetpF32Imm {
        dst: p_zero_scale,
        cmp: CmpOp::Eq,
        a: scale,
        imm_bits: 0.0f32.to_bits(),
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_zero_rank,
        cmp: CmpOp::Le,
        a: rank_reg,
        imm: 0,
    })?;
    b.emit(PtxOp::OrPred {
        dst: p_skip_all,
        a: p_zero_scale,
        b: p_zero_rank,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_skip_all),
        target: "lora_exit".to_string(),
    })?;

    let eff_rank = b.alloc_b32();
    b.emit(PtxOp::MinS32Imm {
        dst: eff_rank,
        a: rank_reg,
        imm: SM75_MAX_LORA_RANK as i32,
    })?;

    let m_k = b.alloc_b32();
    let x_row = b.alloc_b64();
    b.emit(PtxOp::MulLoS32 {
        dst: m_k,
        a: m_idx,
        b: k_reg,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: x_row,
        a: m_k,
        imm: 4,
        c: x_base,
    })?;

    let s_base = b.alloc_b64();
    b.emit(PtxOp::MovSmemAddr {
        dst: s_base,
        sym: s_h,
    })?;
    let p_lane0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_lane0,
        cmp: CmpOp::Eq,
        a: lane,
        imm: 0,
    })?;

    let r_cur = b.alloc_b32();
    b.emit(PtxOp::MovU32 {
        dst: r_cur,
        src: wid,
    })?;
    b.emit(PtxOp::Label {
        name: "lora_a_loop".to_string(),
    })?;
    let p_r_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_r_done,
        cmp: CmpOp::Ge,
        a: r_cur,
        b: eff_rank,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_r_done),
        target: "lora_b_phase".to_string(),
    })?;

    let r_k = b.alloc_b32();
    let a_row = b.alloc_b64();
    b.emit(PtxOp::MulLoS32 {
        dst: r_k,
        a: r_cur,
        b: k_reg,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: a_row,
        a: r_k,
        imm: 2,
        c: a_base,
    })?;

    let acc_h = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: acc_h,
        imm_bits: 0.0f32.to_bits(),
    })?;
    let ki = b.alloc_b32();
    b.emit(PtxOp::MovU32 {
        dst: ki,
        src: lane,
    })?;
    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: "lora_k_loop".to_string(),
    })?;
    let p_k_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_k_done,
        cmp: CmpOp::Ge,
        a: ki,
        b: k_reg,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_k_done),
        target: "lora_k_done".to_string(),
    })?;
    let xp = b.alloc_b64();
    let ap = b.alloc_b64();
    let xv = b.alloc_f32();
    let ah = b.alloc_b16();
    let av = b.alloc_f32();
    b.emit(PtxOp::MadWideU32Imm {
        dst: xp,
        a: ki,
        imm: 4,
        c: x_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: ap,
        a: ki,
        imm: 2,
        c: a_row,
    })?;
    b.emit(PtxOp::LdGlobalF32 {
        dst: xv,
        addr: xp,
        offset: 0,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;
    b.emit(PtxOp::LdGlobalU16 {
        dst: ah,
        addr: ap,
        offset: 0,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;
    b.emit(PtxOp::CvtF32FromF16 { dst: av, src: ah })?;
    b.emit(PtxOp::FmaRnF32 {
        dst: acc_h,
        a: xv,
        b: av,
        c: acc_h,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: ki,
        a: ki,
        imm: 32,
    })?;
    b.emit(PtxOp::Bra {
        target: "lora_k_loop".to_string(),
    })?;
    b.exit_inner_loop()?;

    b.emit(PtxOp::Label {
        name: "lora_k_done".to_string(),
    })?;
    let h_sum = emit_warp_reduce_sum_f32(&mut b, acc_h)?;
    let sh_ptr = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: sh_ptr,
        a: r_cur,
        imm: 4,
        c: s_base,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_lane0),
        PtxOp::StSharedF32 {
            sym: s_h,
            addr: sh_ptr,
            offset: 0,
            val: h_sum,
        },
    )?;
    b.emit(PtxOp::AddU32Imm {
        dst: r_cur,
        a: r_cur,
        imm: 4,
    })?;
    b.emit(PtxOp::Bra {
        target: "lora_a_loop".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "lora_b_phase".to_string(),
    })?;
    b.emit_bar_sync(0)?;

    let n_row = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: n_row,
        a: ctaid_x,
        shift: 2,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: n_row,
        a: n_row,
        b: wid,
    })?;
    let p_oob_n = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_oob_n,
        cmp: CmpOp::Ge,
        a: n_row,
        b: n_reg,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_oob_n),
        target: "lora_exit".to_string(),
    })?;

    let lane_sptr = b.alloc_b64();
    let hr = b.alloc_f32();
    b.emit(PtxOp::MadWideU32Imm {
        dst: lane_sptr,
        a: lane,
        imm: 4,
        c: s_base,
    })?;
    b.emit(PtxOp::LdSharedF32 {
        dst: hr,
        sym: s_h,
        addr: lane_sptr,
        offset: 0,
    })?;

    let p_in_rank = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_in_rank,
        cmp: CmpOp::Lt,
        a: lane,
        b: eff_rank,
    })?;
    let b_idx = b.alloc_b32();
    let b_ptr = b.alloc_b64();
    b.emit(PtxOp::MadLoS32 {
        dst: b_idx,
        a: n_row,
        b: rank_reg,
        c: lane,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: b_ptr,
        a: b_idx,
        imm: 2,
        c: b_base,
    })?;
    let bh = b.alloc_b16();
    let bv = b.alloc_f32();
    let prod = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: prod,
        imm_bits: 0.0f32.to_bits(),
    })?;
    b.emit_pred(
        PredGuard::if_true(p_in_rank),
        PtxOp::LdGlobalU16 {
            dst: bh,
            addr: b_ptr,
            offset: 0,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Nc,
        },
    )?;
    b.emit_pred(
        PredGuard::if_true(p_in_rank),
        PtxOp::CvtF32FromF16 { dst: bv, src: bh },
    )?;
    b.emit_pred(
        PredGuard::if_true(p_in_rank),
        PtxOp::MulF32 {
            dst: prod,
            a: hr,
            b: bv,
        },
    )?;
    let delta = emit_warp_reduce_sum_f32(&mut b, prod)?;

    let y_idx = b.alloc_b32();
    let y_ptr = b.alloc_b64();
    let y_cur = b.alloc_f32();
    let y_out = b.alloc_f32();
    b.emit(PtxOp::MadLoS32 {
        dst: y_idx,
        a: m_idx,
        b: n_reg,
        c: n_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: y_ptr,
        a: y_idx,
        imm: 4,
        c: y_base,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_lane0),
        PtxOp::LdGlobalF32 {
            dst: y_cur,
            addr: y_ptr,
            offset: 0,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Ca,
        },
    )?;
    b.emit_pred(
        PredGuard::if_true(p_lane0),
        PtxOp::FmaRnF32 {
            dst: y_out,
            a: scale,
            b: delta,
            c: y_cur,
        },
    )?;
    b.emit_pred(
        PredGuard::if_true(p_lane0),
        PtxOp::StGlobalF32 {
            addr: y_ptr,
            offset: 0,
            val: y_out,
        },
    )?;

    b.emit(PtxOp::Label {
        name: "lora_exit".to_string(),
    })?;
    b.emit(PtxOp::Ret)?;
    b.build()
}

pub const LORA_2STAGE_M_TILE: u32 = 8;

pub fn emit_lora_a_proj_f16_kernel(
    name: &str,
    rank: u32,
    recipe: KernelRecipe,
) -> Result<crate::emit::PtxKernel, PtxGenError> {
    validate_recipe(recipe)?;
    validate_epilogue(EpilogueOp::LoraLowRankAdd { rank })?;
    let bounds = LaunchBounds::new(128, u32::from(recipe.min_ctas_per_sm))?;
    let mut b = PtxKernelBuilder::new(name, bounds)?;
    let s_part = b.alloc_smem("s_lora_part", 16, LORA_2STAGE_M_TILE * 4 * 4)?;

    b.add_param(PtxParam::u64("p_x_f32"))?;
    b.add_param(PtxParam::u64("p_a_f16"))?;
    b.add_param(PtxParam::u64("p_h_f32"))?;
    b.add_param(PtxParam::u64("p_row_scales"))?;
    b.add_param(PtxParam::u32("p_m"))?;
    b.add_param(PtxParam::u32("p_k"))?;
    b.add_param(PtxParam::u32("p_rank"))?;
    b.add_param(PtxParam::f32("p_default_scale"))?;

    let x_base = b.alloc_b64();
    let a_base = b.alloc_b64();
    let h_base = b.alloc_b64();
    let rs_base = b.alloc_b64();
    let m_reg = b.alloc_b32();
    let k_reg = b.alloc_b32();
    let rank_reg = b.alloc_b32();
    let def_scale = b.alloc_f32();
    b.emit(PtxOp::LdParamU64 {
        dst: x_base,
        param: "p_x_f32".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: a_base,
        param: "p_a_f16".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: h_base,
        param: "p_h_f32".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: rs_base,
        param: "p_row_scales".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: m_reg,
        param: "p_m".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: k_reg,
        param: "p_k".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: rank_reg,
        param: "p_rank".to_string(),
    })?;
    b.emit(PtxOp::LdParamF32 {
        dst: def_scale,
        param: "p_default_scale".to_string(),
    })?;

    let tid = b.alloc_b32();
    let r_idx = b.alloc_b32();
    let ctaid_y = b.alloc_b32();
    let wid = b.alloc_b32();
    let lane = b.alloc_b32();
    b.emit(PtxOp::MovSpecial {
        dst: tid,
        sreg: SpecialReg::TidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: r_idx,
        sreg: SpecialReg::CtaidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid_y,
        sreg: SpecialReg::CtaidY,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: wid,
        a: tid,
        shift: 5,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: lane,
        a: tid,
        imm: 31,
    })?;

    let m0 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: m0,
        a: ctaid_y,
        shift: 3,
    })?;
    let eff_rank = b.alloc_b32();
    b.emit(PtxOp::MinS32Imm {
        dst: eff_rank,
        a: rank_reg,
        imm: SM75_MAX_LORA_RANK as i32,
    })?;

    let p_bad_r0 = b.alloc_pred();
    let p_oob_r = b.alloc_pred();
    let p_oob_m = b.alloc_pred();
    let p_exit0 = b.alloc_pred();
    let p_exit = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_bad_r0,
        cmp: CmpOp::Le,
        a: rank_reg,
        imm: 0,
    })?;
    b.emit(PtxOp::SetpS32 {
        dst: p_oob_r,
        cmp: CmpOp::Ge,
        a: r_idx,
        b: eff_rank,
    })?;
    b.emit(PtxOp::SetpS32 {
        dst: p_oob_m,
        cmp: CmpOp::Ge,
        a: m0,
        b: m_reg,
    })?;
    b.emit(PtxOp::OrPred {
        dst: p_exit0,
        a: p_bad_r0,
        b: p_oob_r,
    })?;
    b.emit(PtxOp::OrPred {
        dst: p_exit,
        a: p_exit0,
        b: p_oob_m,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_exit),
        target: "la_exit".to_string(),
    })?;

    let rem_m = b.alloc_b32();
    let mc = b.alloc_b32();
    b.emit(PtxOp::SubS32 {
        dst: rem_m,
        a: m_reg,
        b: m0,
    })?;
    b.emit(PtxOp::MinS32Imm {
        dst: mc,
        a: rem_m,
        imm: LORA_2STAGE_M_TILE as i32,
    })?;

    let p_has_rs = b.alloc_pred();
    b.emit(PtxOp::SetpU64Imm {
        dst: p_has_rs,
        cmp: CmpOp::Ne,
        a: rs_base,
        imm: 0,
    })?;

    let zero_f = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: zero_f,
        imm_bits: 0.0f32.to_bits(),
    })?;

    let mut p_m_ok = Vec::with_capacity(LORA_2STAGE_M_TILE as usize);
    let mut p_act = Vec::with_capacity(LORA_2STAGE_M_TILE as usize);
    let mut any_act: Option<Pred> = None;
    for mi in 0..(LORA_2STAGE_M_TILE as usize) {
        let pm = b.alloc_pred();
        b.emit(PtxOp::SetpS32Imm {
            dst: pm,
            cmp: CmpOp::Gt,
            a: mc,
            imm: mi as i32,
        })?;
        let sc = b.alloc_f32();
        b.emit(PtxOp::SelpF32 {
            dst: sc,
            a: def_scale,
            b: zero_f,
            pred: pm,
        })?;
        let p_ld_rs = b.alloc_pred();
        b.emit(PtxOp::AndPred {
            dst: p_ld_rs,
            a: pm,
            b: p_has_rs,
        })?;
        let m_abs = b.alloc_b32();
        b.emit(PtxOp::AddU32Imm {
            dst: m_abs,
            a: m0,
            imm: mi as i32,
        })?;
        let rs_ptr = b.alloc_b64();
        b.emit(PtxOp::MadWideU32Imm {
            dst: rs_ptr,
            a: m_abs,
            imm: 4,
            c: rs_base,
        })?;
        b.emit_pred(
            PredGuard::if_true(p_ld_rs),
            PtxOp::LdGlobalF32 {
                dst: sc,
                addr: rs_ptr,
                offset: 0,
                ptr_kind: PtrKind::DeviceVram,
                policy: LdCachePolicy::Nc,
            },
        )?;
        let p_sc_z = b.alloc_pred();
        let p_sc_nz = b.alloc_pred();
        let p_a = b.alloc_pred();
        b.emit(PtxOp::SetpF32Imm {
            dst: p_sc_z,
            cmp: CmpOp::Eq,
            a: sc,
            imm_bits: 0.0f32.to_bits(),
        })?;
        b.emit(PtxOp::NotPred {
            dst: p_sc_nz,
            src: p_sc_z,
        })?;
        b.emit(PtxOp::AndPred {
            dst: p_a,
            a: pm,
            b: p_sc_nz,
        })?;
        any_act = Some(if let Some(prev) = any_act {
            let comb = b.alloc_pred();
            b.emit(PtxOp::OrPred {
                dst: comb,
                a: prev,
                b: p_a,
            })?;
            comb
        } else {
            p_a
        });
        p_m_ok.push(pm);
        p_act.push(p_a);
    }

    let p_any = any_act.ok_or_else(|| PtxGenError::InvalidSpec {
        reason: "empty lora_a m_tile".to_string(),
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_any),
        target: "la_run".to_string(),
    })?;

    let p_wr_zero = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_wr_zero,
        cmp: CmpOp::Lt,
        a: tid,
        b: mc,
    })?;
    let mz = b.alloc_b32();
    let hz_idx = b.alloc_b32();
    let hz_ptr = b.alloc_b64();
    b.emit(PtxOp::AddS32 {
        dst: mz,
        a: m0,
        b: tid,
    })?;
    b.emit(PtxOp::MadLoS32 {
        dst: hz_idx,
        a: mz,
        b: rank_reg,
        c: r_idx,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: hz_ptr,
        a: hz_idx,
        imm: 4,
        c: h_base,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_wr_zero),
        PtxOp::StGlobalF32 {
            addr: hz_ptr,
            offset: 0,
            val: zero_f,
        },
    )?;
    b.emit(PtxOp::Bra {
        target: "la_exit".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "la_run".to_string(),
    })?;

    let r_k = b.alloc_b32();
    let a_row = b.alloc_b64();
    b.emit(PtxOp::MulLoS32 {
        dst: r_k,
        a: r_idx,
        b: k_reg,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: a_row,
        a: r_k,
        imm: 2,
        c: a_base,
    })?;

    let m0_k = b.alloc_b32();
    let x_row_m0 = b.alloc_b64();
    let x_stride_bytes = b.alloc_b64();
    b.emit(PtxOp::MulLoS32 {
        dst: m0_k,
        a: m0,
        b: k_reg,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: x_row_m0,
        a: m0_k,
        imm: 4,
        c: x_base,
    })?;
    b.emit(PtxOp::MulWideU32Imm {
        dst: x_stride_bytes,
        a: k_reg,
        imm: 4,
    })?;

    let mut acc = Vec::with_capacity(LORA_2STAGE_M_TILE as usize);
    for _ in 0..(LORA_2STAGE_M_TILE as usize) {
        let a = b.alloc_f32();
        b.emit(PtxOp::MovF32Imm {
            dst: a,
            imm_bits: 0.0f32.to_bits(),
        })?;
        acc.push(a);
    }

    let ki = b.alloc_b32();
    b.emit(PtxOp::MovU32 { dst: ki, src: tid })?;
    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: "la_k_loop".to_string(),
    })?;
    let p_k_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_k_done,
        cmp: CmpOp::Ge,
        a: ki,
        b: k_reg,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_k_done),
        target: "la_k_done".to_string(),
    })?;

    let ap = b.alloc_b64();
    let ah = b.alloc_b16();
    let av = b.alloc_f32();
    b.emit(PtxOp::MadWideU32Imm {
        dst: ap,
        a: ki,
        imm: 2,
        c: a_row,
    })?;
    b.emit(PtxOp::LdGlobalU16 {
        dst: ah,
        addr: ap,
        offset: 0,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;
    b.emit(PtxOp::CvtF32FromF16 { dst: av, src: ah })?;

    let xp = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: xp,
        a: ki,
        imm: 4,
        c: x_row_m0,
    })?;
    for mi in 0..(LORA_2STAGE_M_TILE as usize) {
        if mi > 0 {
            b.emit(PtxOp::BraPred {
                guard: PredGuard::if_false(p_m_ok[mi]),
                target: "la_km_done".to_string(),
            })?;
            b.emit(PtxOp::AddU64 {
                dst: xp,
                a: xp,
                b: x_stride_bytes,
            })?;
        }
        let xv = b.alloc_f32();
        b.emit_pred(
            PredGuard::if_true(p_act[mi]),
            PtxOp::LdGlobalF32 {
                dst: xv,
                addr: xp,
                offset: 0,
                ptr_kind: PtrKind::DeviceVram,
                policy: LdCachePolicy::Nc,
            },
        )?;
        b.emit_pred(
            PredGuard::if_true(p_act[mi]),
            PtxOp::FmaRnF32 {
                dst: acc[mi],
                a: xv,
                b: av,
                c: acc[mi],
            },
        )?;
    }
    b.emit(PtxOp::Label {
        name: "la_km_done".to_string(),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: ki,
        a: ki,
        imm: 128,
    })?;
    b.emit(PtxOp::Bra {
        target: "la_k_loop".to_string(),
    })?;
    b.exit_inner_loop()?;

    b.emit(PtxOp::Label {
        name: "la_k_done".to_string(),
    })?;

    let s_base = b.alloc_b64();
    let s_wid_ptr = b.alloc_b64();
    b.emit(PtxOp::MovSmemAddr {
        dst: s_base,
        sym: s_part,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: s_wid_ptr,
        a: wid,
        imm: 4,
        c: s_base,
    })?;
    let p_lane0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_lane0,
        cmp: CmpOp::Eq,
        a: lane,
        imm: 0,
    })?;

    for (mi, a_reg) in acc.into_iter().enumerate() {
        let wsum = emit_warp_reduce_sum_f32(&mut b, a_reg)?;
        b.emit_pred(
            PredGuard::if_true(p_lane0),
            PtxOp::StSharedF32 {
                sym: s_part,
                addr: s_wid_ptr,
                offset: (mi as i32) * 16,
                val: wsum,
            },
        )?;
    }

    b.emit_bar_sync(0)?;

    let p_wid0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_wid0,
        cmp: CmpOp::Eq,
        a: wid,
        imm: 0,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_false(p_wid0),
        target: "la_exit".to_string(),
    })?;

    let lane_m3 = b.alloc_b32();
    let p_lane_lt4 = b.alloc_pred();
    let s_lane_ptr = b.alloc_b64();
    b.emit(PtxOp::AndB32Imm {
        dst: lane_m3,
        a: lane,
        imm: 3,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_lane_lt4,
        cmp: CmpOp::Lt,
        a: lane,
        imm: 4,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: s_lane_ptr,
        a: lane_m3,
        imm: 4,
        c: s_base,
    })?;

    let h_idx0 = b.alloc_b32();
    let h_ptr = b.alloc_b64();
    let h_stride_bytes = b.alloc_b64();
    b.emit(PtxOp::MadLoS32 {
        dst: h_idx0,
        a: m0,
        b: rank_reg,
        c: r_idx,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: h_ptr,
        a: h_idx0,
        imm: 4,
        c: h_base,
    })?;
    b.emit(PtxOp::MulWideU32Imm {
        dst: h_stride_bytes,
        a: rank_reg,
        imm: 4,
    })?;

    for mi in 0..(LORA_2STAGE_M_TILE as usize) {
        if mi > 0 {
            b.emit(PtxOp::BraPred {
                guard: PredGuard::if_false(p_m_ok[mi]),
                target: "la_exit".to_string(),
            })?;
            b.emit(PtxOp::AddU64 {
                dst: h_ptr,
                a: h_ptr,
                b: h_stride_bytes,
            })?;
        }
        let pv = b.alloc_f32();
        let val = b.alloc_f32();
        b.emit(PtxOp::LdSharedF32 {
            dst: pv,
            sym: s_part,
            addr: s_lane_ptr,
            offset: (mi as i32) * 16,
        })?;
        b.emit(PtxOp::SelpF32 {
            dst: val,
            a: pv,
            b: zero_f,
            pred: p_lane_lt4,
        })?;
        for off in [2u32, 1u32] {
            let tmp_r = b.alloc_b32();
            let shfl_r = b.alloc_b32();
            let shfl_f = b.alloc_f32();
            b.emit(PtxOp::MovB32FromF32 {
                dst: tmp_r,
                src: val,
            })?;
            b.emit(PtxOp::ShflSyncB32 {
                dst: shfl_r,
                src: tmp_r,
                lane_or_offset: off,
                clamp: 0x1f,
                mode: ShflMode::Bfly,
                mask: 0xffff_ffff,
            })?;
            b.emit(PtxOp::MovF32FromB32 {
                dst: shfl_f,
                src: shfl_r,
            })?;
            b.emit(PtxOp::AddF32 {
                dst: val,
                a: val,
                b: shfl_f,
            })?;
        }
        let out_v = b.alloc_f32();
        b.emit(PtxOp::SelpF32 {
            dst: out_v,
            a: val,
            b: zero_f,
            pred: p_act[mi],
        })?;
        b.emit_pred(
            PredGuard::if_true(p_lane0),
            PtxOp::StGlobalF32 {
                addr: h_ptr,
                offset: 0,
                val: out_v,
            },
        )?;
    }

    b.emit(PtxOp::Label {
        name: "la_exit".to_string(),
    })?;
    b.emit(PtxOp::Ret)?;
    b.build()
}

pub fn emit_lora_b_add_f16_kernel(
    name: &str,
    rank: u32,
    recipe: KernelRecipe,
) -> Result<crate::emit::PtxKernel, PtxGenError> {
    validate_recipe(recipe)?;
    validate_epilogue(EpilogueOp::LoraLowRankAdd { rank })?;
    let bounds = LaunchBounds::new(128, u32::from(recipe.min_ctas_per_sm))?;
    let mut b = PtxKernelBuilder::new(name, bounds)?;
    let s_h = b.alloc_smem("s_lora_h_mt8", 16, LORA_2STAGE_M_TILE * SM75_MAX_LORA_RANK * 4)?;
    let s_sc = b.alloc_smem("s_lora_sc_mt8", 16, LORA_2STAGE_M_TILE * 4)?;

    b.add_param(PtxParam::u64("p_h_f32"))?;
    b.add_param(PtxParam::u64("p_b_f16"))?;
    b.add_param(PtxParam::u64("p_y_io"))?;
    b.add_param(PtxParam::u64("p_row_scales"))?;
    b.add_param(PtxParam::u32("p_m"))?;
    b.add_param(PtxParam::u32("p_n"))?;
    b.add_param(PtxParam::u32("p_rank"))?;
    b.add_param(PtxParam::f32("p_default_scale"))?;

    let h_base = b.alloc_b64();
    let b_base = b.alloc_b64();
    let y_base = b.alloc_b64();
    let rs_base = b.alloc_b64();
    let m_reg = b.alloc_b32();
    let n_reg = b.alloc_b32();
    let rank_reg = b.alloc_b32();
    let def_scale = b.alloc_f32();
    b.emit(PtxOp::LdParamU64 {
        dst: h_base,
        param: "p_h_f32".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: b_base,
        param: "p_b_f16".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: y_base,
        param: "p_y_io".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: rs_base,
        param: "p_row_scales".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: m_reg,
        param: "p_m".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: n_reg,
        param: "p_n".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: rank_reg,
        param: "p_rank".to_string(),
    })?;
    b.emit(PtxOp::LdParamF32 {
        dst: def_scale,
        param: "p_default_scale".to_string(),
    })?;

    let tid = b.alloc_b32();
    let ctaid_x = b.alloc_b32();
    let ctaid_y = b.alloc_b32();
    let wid = b.alloc_b32();
    let lane = b.alloc_b32();
    b.emit(PtxOp::MovSpecial {
        dst: tid,
        sreg: SpecialReg::TidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid_x,
        sreg: SpecialReg::CtaidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid_y,
        sreg: SpecialReg::CtaidY,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: wid,
        a: tid,
        shift: 5,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: lane,
        a: tid,
        imm: 31,
    })?;

    let m0 = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: m0,
        a: ctaid_y,
        shift: 3,
    })?;
    let p_bad_r0 = b.alloc_pred();
    let p_oob_m = b.alloc_pred();
    let p_exit = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_bad_r0,
        cmp: CmpOp::Le,
        a: rank_reg,
        imm: 0,
    })?;
    b.emit(PtxOp::SetpS32 {
        dst: p_oob_m,
        cmp: CmpOp::Ge,
        a: m0,
        b: m_reg,
    })?;
    b.emit(PtxOp::OrPred {
        dst: p_exit,
        a: p_bad_r0,
        b: p_oob_m,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_exit),
        target: "lb_exit".to_string(),
    })?;

    let eff_rank = b.alloc_b32();
    let rem_m = b.alloc_b32();
    let mc = b.alloc_b32();
    b.emit(PtxOp::MinS32Imm {
        dst: eff_rank,
        a: rank_reg,
        imm: SM75_MAX_LORA_RANK as i32,
    })?;
    b.emit(PtxOp::SubS32 {
        dst: rem_m,
        a: m_reg,
        b: m0,
    })?;
    b.emit(PtxOp::MinS32Imm {
        dst: mc,
        a: rem_m,
        imm: LORA_2STAGE_M_TILE as i32,
    })?;

    let p_in_rank = b.alloc_pred();
    let p_has_rs = b.alloc_pred();
    let p_lane0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_in_rank,
        cmp: CmpOp::Lt,
        a: lane,
        b: eff_rank,
    })?;
    b.emit(PtxOp::SetpU64Imm {
        dst: p_has_rs,
        cmp: CmpOp::Ne,
        a: rs_base,
        imm: 0,
    })?;
    b.emit(PtxOp::SetpS32Imm {
        dst: p_lane0,
        cmp: CmpOp::Eq,
        a: lane,
        imm: 0,
    })?;

    let zero_f = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: zero_f,
        imm_bits: 0.0f32.to_bits(),
    })?;

    let s_h_base = b.alloc_b64();
    let s_sc_base = b.alloc_b64();
    b.emit(PtxOp::MovSmemAddr {
        dst: s_h_base,
        sym: s_h,
    })?;
    b.emit(PtxOp::MovSmemAddr {
        dst: s_sc_base,
        sym: s_sc,
    })?;

    for slot in [0i32, 4i32] {
        let mi_slot = b.alloc_b32();
        if slot == 0 {
            b.emit(PtxOp::MovU32 {
                dst: mi_slot,
                src: wid,
            })?;
        } else {
            b.emit(PtxOp::AddU32Imm {
                dst: mi_slot,
                a: wid,
                imm: slot,
            })?;
        }
        let p_slot_ok = b.alloc_pred();
        let p_ld_h = b.alloc_pred();
        b.emit(PtxOp::SetpS32 {
            dst: p_slot_ok,
            cmp: CmpOp::Lt,
            a: mi_slot,
            b: mc,
        })?;
        b.emit(PtxOp::AndPred {
            dst: p_ld_h,
            a: p_slot_ok,
            b: p_in_rank,
        })?;
        let m_abs = b.alloc_b32();
        let h_idx = b.alloc_b32();
        let h_ptr = b.alloc_b64();
        b.emit(PtxOp::AddS32 {
            dst: m_abs,
            a: m0,
            b: mi_slot,
        })?;
        b.emit(PtxOp::MadLoS32 {
            dst: h_idx,
            a: m_abs,
            b: rank_reg,
            c: lane,
        })?;
        b.emit(PtxOp::MadWideU32Imm {
            dst: h_ptr,
            a: h_idx,
            imm: 4,
            c: h_base,
        })?;
        let hv = b.alloc_f32();
        b.emit(PtxOp::MovF32Imm {
            dst: hv,
            imm_bits: 0.0f32.to_bits(),
        })?;
        b.emit_pred(
            PredGuard::if_true(p_ld_h),
            PtxOp::LdGlobalF32 {
                dst: hv,
                addr: h_ptr,
                offset: 0,
                ptr_kind: PtrKind::DeviceVram,
                policy: LdCachePolicy::Nc,
            },
        )?;
        let mi_x32 = b.alloc_b32();
        let sh_idx = b.alloc_b32();
        let sh_ptr = b.alloc_b64();
        b.emit(PtxOp::ShlB32Imm {
            dst: mi_x32,
            a: mi_slot,
            shift: 5,
        })?;
        b.emit(PtxOp::AddS32 {
            dst: sh_idx,
            a: mi_x32,
            b: lane,
        })?;
        b.emit(PtxOp::MadWideU32Imm {
            dst: sh_ptr,
            a: sh_idx,
            imm: 4,
            c: s_h_base,
        })?;
        b.emit(PtxOp::StSharedF32 {
            sym: s_h,
            addr: sh_ptr,
            offset: 0,
            val: hv,
        })?;
    }

    let p_tid_lt8 = b.alloc_pred();
    let p_tid_mc = b.alloc_pred();
    let p_ld_rs = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_tid_lt8,
        cmp: CmpOp::Lt,
        a: tid,
        imm: LORA_2STAGE_M_TILE as i32,
    })?;
    b.emit(PtxOp::SetpS32 {
        dst: p_tid_mc,
        cmp: CmpOp::Lt,
        a: tid,
        b: mc,
    })?;
    b.emit(PtxOp::AndPred {
        dst: p_ld_rs,
        a: p_tid_mc,
        b: p_has_rs,
    })?;
    let sc_v = b.alloc_f32();
    b.emit(PtxOp::SelpF32 {
        dst: sc_v,
        a: def_scale,
        b: zero_f,
        pred: p_tid_mc,
    })?;
    let m_rs = b.alloc_b32();
    let rs_ptr = b.alloc_b64();
    b.emit(PtxOp::AddS32 {
        dst: m_rs,
        a: m0,
        b: tid,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: rs_ptr,
        a: m_rs,
        imm: 4,
        c: rs_base,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_ld_rs),
        PtxOp::LdGlobalF32 {
            dst: sc_v,
            addr: rs_ptr,
            offset: 0,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Nc,
        },
    )?;
    let sc_wptr = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: sc_wptr,
        a: tid,
        imm: 4,
        c: s_sc_base,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_tid_lt8),
        PtxOp::StSharedF32 {
            sym: s_sc,
            addr: sc_wptr,
            offset: 0,
            val: sc_v,
        },
    )?;

    b.emit_bar_sync(0)?;

    let n_row = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: n_row,
        a: ctaid_x,
        shift: 2,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: n_row,
        a: n_row,
        b: wid,
    })?;
    let p_oob_n = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_oob_n,
        cmp: CmpOp::Ge,
        a: n_row,
        b: n_reg,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_oob_n),
        target: "lb_exit".to_string(),
    })?;

    let b_idx = b.alloc_b32();
    let b_ptr = b.alloc_b64();
    let bh = b.alloc_b16();
    let bv = b.alloc_f32();
    b.emit(PtxOp::MadLoS32 {
        dst: b_idx,
        a: n_row,
        b: rank_reg,
        c: lane,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: b_ptr,
        a: b_idx,
        imm: 2,
        c: b_base,
    })?;
    b.emit(PtxOp::MovF32Imm {
        dst: bv,
        imm_bits: 0.0f32.to_bits(),
    })?;
    b.emit_pred(
        PredGuard::if_true(p_in_rank),
        PtxOp::LdGlobalU16 {
            dst: bh,
            addr: b_ptr,
            offset: 0,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Nc,
        },
    )?;
    b.emit_pred(
        PredGuard::if_true(p_in_rank),
        PtxOp::CvtF32FromF16 { dst: bv, src: bh },
    )?;

    let s_h_lane_ptr = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: s_h_lane_ptr,
        a: lane,
        imm: 4,
        c: s_h_base,
    })?;

    let y_idx0 = b.alloc_b32();
    let y_ptr = b.alloc_b64();
    let y_stride_bytes = b.alloc_b64();
    b.emit(PtxOp::MadLoS32 {
        dst: y_idx0,
        a: m0,
        b: n_reg,
        c: n_row,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: y_ptr,
        a: y_idx0,
        imm: 4,
        c: y_base,
    })?;
    b.emit(PtxOp::MulWideU32Imm {
        dst: y_stride_bytes,
        a: n_reg,
        imm: 4,
    })?;

    for mi in 0..(LORA_2STAGE_M_TILE as usize) {
        if mi > 0 {
            let pm = b.alloc_pred();
            b.emit(PtxOp::SetpS32Imm {
                dst: pm,
                cmp: CmpOp::Gt,
                a: mc,
                imm: mi as i32,
            })?;
            b.emit(PtxOp::BraPred {
                guard: PredGuard::if_false(pm),
                target: "lb_exit".to_string(),
            })?;
            b.emit(PtxOp::AddU64 {
                dst: y_ptr,
                a: y_ptr,
                b: y_stride_bytes,
            })?;
        }
        let lbl_skip = format!("lb_skip_m{}", mi);
        let sc = b.alloc_f32();
        let p_sc_zero = b.alloc_pred();
        b.emit(PtxOp::LdSharedF32 {
            dst: sc,
            sym: s_sc,
            addr: s_sc_base,
            offset: (mi as i32) * 4,
        })?;
        b.emit(PtxOp::SetpF32Imm {
            dst: p_sc_zero,
            cmp: CmpOp::Eq,
            a: sc,
            imm_bits: 0.0f32.to_bits(),
        })?;
        b.emit(PtxOp::BraPred {
            guard: PredGuard::if_true(p_sc_zero),
            target: lbl_skip.clone(),
        })?;

        let hr = b.alloc_f32();
        let prod = b.alloc_f32();
        b.emit(PtxOp::LdSharedF32 {
            dst: hr,
            sym: s_h,
            addr: s_h_lane_ptr,
            offset: (mi as i32) * 128,
        })?;
        b.emit(PtxOp::MulF32 {
            dst: prod,
            a: hr,
            b: bv,
        })?;
        let delta = emit_warp_reduce_sum_f32(&mut b, prod)?;

        let y_cur = b.alloc_f32();
        let y_out = b.alloc_f32();
        b.emit_pred(
            PredGuard::if_true(p_lane0),
            PtxOp::LdGlobalF32 {
                dst: y_cur,
                addr: y_ptr,
                offset: 0,
                ptr_kind: PtrKind::DeviceVram,
                policy: LdCachePolicy::Ca,
            },
        )?;
        b.emit_pred(
            PredGuard::if_true(p_lane0),
            PtxOp::FmaRnF32 {
                dst: y_out,
                a: sc,
                b: delta,
                c: y_cur,
            },
        )?;
        b.emit_pred(
            PredGuard::if_true(p_lane0),
            PtxOp::StGlobalF32 {
                addr: y_ptr,
                offset: 0,
                val: y_out,
            },
        )?;
        b.emit(PtxOp::Label { name: lbl_skip })?;
    }

    b.emit(PtxOp::Label {
        name: "lb_exit".to_string(),
    })?;
    b.emit(PtxOp::Ret)?;
    b.build()
}

pub fn emit_soa16_expert_select_gate_up_kernel(
    spec: &Soa16MoeSpec,
) -> Result<crate::emit::PtxKernel, PtxGenError> {
    validate_recipe(spec.recipe)?;
    validate_epilogue(spec.epilogue)?;
    let bounds = LaunchBounds::new(256, u32::from(spec.recipe.min_ctas_per_sm))?;
    let mut b = PtxKernelBuilder::new(&spec.name, bounds)?;
    let s_mid = b.alloc_smem("s_mid", 16, 4 * 128 * 4)?;

    b.add_param(PtxParam::u64("p_descs"))?;
    b.add_param(PtxParam::u64("p_x_q8_1"))?;
    b.add_param(PtxParam::u64("p_mid_q8_1"))?;
    b.add_param(PtxParam::u32("p_n_descs"))?;
    b.add_param(PtxParam::u32("p_fe"))?;
    b.add_param(PtxParam::u32("p_k"))?;
    b.add_param(PtxParam::f32("p_clamp"))?;

    let descs_base = b.alloc_b64();
    let x_base = b.alloc_b64();
    let mid_base_ptr = b.alloc_b64();
    let n_descs = b.alloc_b32();
    let fe = b.alloc_b32();
    let k_reg = b.alloc_b32();
    let clamp_in = b.alloc_f32();

    b.emit(PtxOp::LdParamU64 {
        dst: descs_base,
        param: "p_descs".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: x_base,
        param: "p_x_q8_1".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: mid_base_ptr,
        param: "p_mid_q8_1".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: n_descs,
        param: "p_n_descs".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: fe,
        param: "p_fe".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: k_reg,
        param: "p_k".to_string(),
    })?;
    b.emit(PtxOp::LdParamF32 {
        dst: clamp_in,
        param: "p_clamp".to_string(),
    })?;

    let p_clamp_pos = b.alloc_pred();
    let default_clamp = b.alloc_f32();
    let clamp = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: default_clamp,
        imm_bits: 16.0f32.to_bits(),
    })?;
    b.emit(PtxOp::SetpF32Imm {
        dst: p_clamp_pos,
        cmp: CmpOp::Gt,
        a: clamp_in,
        imm_bits: 0.0f32.to_bits(),
    })?;
    b.emit(PtxOp::SelpF32 {
        dst: clamp,
        a: clamp_in,
        b: default_clamp,
        pred: p_clamp_pos,
    })?;
    let inv_clamp = emit_rcp_nr1_f32(&mut b, clamp)?;

    let tid = b.alloc_b32();
    let ctaid = b.alloc_b32();
    let nctaid = b.alloc_b32();
    let wid = b.alloc_b32();
    let lane = b.alloc_b32();
    let g = b.alloc_b32();
    let ib = b.alloc_b32();
    b.emit(PtxOp::MovSpecial {
        dst: tid,
        sreg: SpecialReg::TidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: ctaid,
        sreg: SpecialReg::CtaidX,
    })?;
    b.emit(PtxOp::MovSpecial {
        dst: nctaid,
        sreg: SpecialReg::NctaidX,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: wid,
        a: tid,
        shift: 5,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: lane,
        a: tid,
        imm: 31,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: g,
        a: lane,
        shift: 3,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: ib,
        a: lane,
        imm: 7,
    })?;

    let nb = b.alloc_b32();
    let nb32_x = b.alloc_b32();
    let n_tiles_d = b.alloc_b32();
    let n_q8_d = b.alloc_b32();
    let total_tiles = b.alloc_b32();
    b.emit(PtxOp::ShrU32Imm {
        dst: nb,
        a: k_reg,
        shift: 8,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: nb32_x,
        a: k_reg,
        shift: 5,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: n_tiles_d,
        a: fe,
        shift: 7,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: n_q8_d,
        a: fe,
        shift: 5,
    })?;
    b.emit(PtxOp::MulLoS32 {
        dst: total_tiles,
        a: n_descs,
        b: n_tiles_d,
    })?;

    let p_no_work = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_no_work,
        cmp: CmpOp::Le,
        a: total_tiles,
        imm: 0,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_no_work),
        target: "soa_exit".to_string(),
    })?;

    let tile_bytes_lo = b.alloc_b32();
    b.emit(PtxOp::MulLoU32Imm {
        dst: tile_bytes_lo,
        a: nb,
        imm: 2176,
    })?;
    let s_base = b.alloc_b64();
    b.emit(PtxOp::MovSmemAddr {
        dst: s_base,
        sym: s_mid,
    })?;
    let p_ib0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_ib0,
        cmp: CmpOp::Eq,
        a: ib,
        imm: 0,
    })?;
    let lane_x16 = b.alloc_b64();
    b.emit(PtxOp::MulWideU32Imm {
        dst: lane_x16,
        a: lane,
        imm: 16,
    })?;
    let lane_x4 = b.alloc_b64();
    b.emit(PtxOp::MulWideU32Imm {
        dst: lane_x4,
        a: lane,
        imm: 4,
    })?;

    let tile = b.alloc_b32();
    b.emit(PtxOp::MovU32 {
        dst: tile,
        src: ctaid,
    })?;

    b.emit(PtxOp::Label {
        name: "soa_tile_loop".to_string(),
    })?;
    let p_tile_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_tile_done,
        cmp: CmpOp::Ge,
        a: tile,
        b: total_tiles,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_tile_done),
        target: "soa_exit".to_string(),
    })?;

    let di = b.alloc_b32();
    let blk128 = b.alloc_b32();
    b.emit(PtxOp::DivU32 {
        dst: di,
        a: tile,
        b: n_tiles_d,
    })?;
    b.emit(PtxOp::RemU32 {
        dst: blk128,
        a: tile,
        b: n_tiles_d,
    })?;

    let dp = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: dp,
        a: di,
        imm: 56,
        c: descs_base,
    })?;
    let up_ptr = b.alloc_b64();
    let m_cnt_raw = b.alloc_b32();
    let mid_base_raw = b.alloc_b32();
    let t0_raw = b.alloc_b32();
    b.emit(PtxOp::LdGlobalU64 {
        dst: up_ptr,
        addr: dp,
        offset: 0,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;
    b.emit(PtxOp::LdGlobalU32 {
        dst: m_cnt_raw,
        addr: dp,
        offset: 16,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;
    b.emit(PtxOp::LdGlobalU32 {
        dst: mid_base_raw,
        addr: dp,
        offset: 20,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;
    b.emit(PtxOp::LdGlobalU32 {
        dst: t0_raw,
        addr: dp,
        offset: 24,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;

    let m_cnt_bcast = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(m_cnt_raw)?.reg()
    } else {
        m_cnt_raw
    };
    let m_cnt = b.alloc_b32();
    b.emit(PtxOp::MinS32Imm {
        dst: m_cnt,
        a: m_cnt_bcast,
        imm: 4,
    })?;
    let mid_base = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(mid_base_raw)?.reg()
    } else {
        mid_base_raw
    };
    let t0 = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u32(t0_raw)?.reg()
    } else {
        t0_raw
    };

    let wt_idx = b.alloc_b32();
    let w_tile = b.alloc_b64();
    b.emit(PtxOp::ShlB32Imm {
        dst: wt_idx,
        a: blk128,
        shift: 3,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: wt_idx,
        a: wt_idx,
        b: wid,
    })?;
    b.emit(PtxOp::MadWideU32 {
        dst: w_tile,
        a: wt_idx,
        b: tile_bytes_lo,
        c: up_ptr,
    })?;
    let w_tile_eff = if spec.recipe.ur_hoist {
        b.emit_uniform_bcast_u64(w_tile)?.reg()
    } else {
        w_tile
    };

    let m_cur = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: m_cur, imm: 0 })?;
    b.emit(PtxOp::Label {
        name: "soa_m_loop".to_string(),
    })?;
    let p_m_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_m_done,
        cmp: CmpOp::Ge,
        a: m_cur,
        b: m_cnt,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_m_done),
        target: "soa_quant_phase".to_string(),
    })?;

    let tok_ptr = b.alloc_b64();
    let tok_id = b.alloc_b32();
    b.emit(PtxOp::MadWideU32Imm {
        dst: tok_ptr,
        a: m_cur,
        imm: 4,
        c: dp,
    })?;
    b.emit(PtxOp::LdGlobalU32 {
        dst: tok_id,
        addr: tok_ptr,
        offset: 24,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;
    let tok_eff = if spec.recipe.ur_hoist {
        let p_m0 = b.alloc_pred();
        b.emit(PtxOp::SetpS32Imm {
            dst: p_m0,
            cmp: CmpOp::Eq,
            a: m_cur,
            imm: 0,
        })?;
        let sel_t = b.alloc_b32();
        b.emit(PtxOp::SelpB32 {
            dst: sel_t,
            a: t0,
            b: tok_id,
            pred: p_m0,
        })?;
        sel_t
    } else {
        tok_id
    };

    let acc0 = b.alloc_f32();
    let acc1 = b.alloc_f32();
    let acc2 = b.alloc_f32();
    let acc3 = b.alloc_f32();
    for a_r in [acc0, acc1, acc2, acc3] {
        b.emit(PtxOp::MovF32Imm {
            dst: a_r,
            imm_bits: 0.0f32.to_bits(),
        })?;
    }

    let bp = b.alloc_b64();
    b.emit(PtxOp::MovU64 {
        dst: bp,
        src: w_tile_eff,
    })?;
    let tok_nb32 = b.alloc_b32();
    let xb_idx = b.alloc_b32();
    let xb = b.alloc_b64();
    b.emit(PtxOp::MulLoS32 {
        dst: tok_nb32,
        a: tok_eff,
        b: nb32_x,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: xb_idx,
        a: tok_nb32,
        b: ib,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: xb,
        a: xb_idx,
        imm: BLOCK_Q8_1_BYTES as u32,
        c: x_base,
    })?;

    let bi = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: bi, imm: 0 })?;
    b.enter_inner_loop();
    b.emit(PtxOp::Label {
        name: "soa_k_loop".to_string(),
    })?;
    let p_k_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_k_done,
        cmp: CmpOp::Ge,
        a: bi,
        b: nb,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_k_done),
        target: "soa_k_done".to_string(),
    })?;

    let e4_ptr = b.alloc_b64();
    let e4 = b.alloc_b32();
    b.emit(PtxOp::AddU64Imm {
        dst: e4_ptr,
        a: bp,
        imm: 2048,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: e4_ptr,
        a: e4_ptr,
        b: lane_x4,
    })?;
    b.emit(PtxOp::LdGlobalU32 {
        dst: e4,
        addr: e4_ptr,
        offset: 0,
        ptr_kind: PtrKind::DeviceVram,
        policy: spec.recipe.ld_policy,
    })?;

    let x_d = b.alloc_f32();
    b.emit(PtxOp::LdGlobalF32 {
        dst: x_d,
        addr: xb,
        offset: 0,
        ptr_kind: PtrKind::DeviceVram,
        policy: LdCachePolicy::Nc,
    })?;

    let dp0 = b.alloc_b32();
    let dp1 = b.alloc_b32();
    let dp2 = b.alloc_b32();
    let dp3 = b.alloc_b32();
    let dps = [dp0, dp1, dp2, dp3];
    for &dp_r in &dps {
        b.emit(PtxOp::MovU32Imm { dst: dp_r, imm: 0 })?;
    }

    for wi in 0..4usize {
        let qp = b.alloc_b64();
        b.emit(PtxOp::AddU64Imm {
            dst: qp,
            a: bp,
            imm: (wi as u64) * 512,
        })?;
        b.emit(PtxOp::AddU64 {
            dst: qp,
            a: qp,
            b: lane_x16,
        })?;
        let qw0 = b.alloc_b32();
        let qw1 = b.alloc_b32();
        let qw2 = b.alloc_b32();
        let qw3 = b.alloc_b32();
        b.emit(PtxOp::LdGlobalV4U32 {
            d0: qw0,
            d1: qw1,
            d2: qw2,
            d3: qw3,
            addr: qp,
            offset: 0,
            ptr_kind: PtrKind::DeviceVram,
            policy: spec.recipe.ld_policy,
        })?;
        let x_lo = b.alloc_b32();
        let x_hi = b.alloc_b32();
        b.emit(PtxOp::LdGlobalU32 {
            dst: x_lo,
            addr: xb,
            offset: 8 + (wi as i32) * 4,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Nc,
        })?;
        b.emit(PtxOp::LdGlobalU32 {
            dst: x_hi,
            addr: xb,
            offset: 24 + (wi as i32) * 4,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Nc,
        })?;
        let row_ws = [qw0, qw1, qw2, qw3];
        for ri in 0..4usize {
            let w_lo = emit_mxfp4_nibbles4_to_i8x4(&mut b, row_ws[ri])?;
            let sh = b.alloc_b32();
            b.emit(PtxOp::ShrU32Imm {
                dst: sh,
                a: row_ws[ri],
                shift: 4,
            })?;
            let w_hi = emit_mxfp4_nibbles4_to_i8x4(&mut b, sh)?;
            b.emit(PtxOp::Dp4aS32S32 {
                dst: dps[ri],
                a: w_lo,
                b: x_lo,
                c: dps[ri],
            })?;
            b.emit(PtxOp::Dp4aS32S32 {
                dst: dps[ri],
                a: w_hi,
                b: x_hi,
                c: dps[ri],
            })?;
        }
    }

    let accs = [acc0, acc1, acc2, acc3];
    for (ri, &acc_r) in accs.iter().enumerate() {
        let eb = b.alloc_b32();
        if ri == 0 {
            b.emit(PtxOp::AndB32Imm {
                dst: eb,
                a: e4,
                imm: 0xff,
            })?;
        } else {
            b.emit(PtxOp::ShrU32Imm {
                dst: eb,
                a: e4,
                shift: (ri as u32) * 8,
            })?;
            b.emit(PtxOp::AndB32Imm {
                dst: eb,
                a: eb,
                imm: 0xff,
            })?;
        }
        let dw = emit_e8m0_to_fp32_half(&mut b, eb)?;
        let sc = b.alloc_f32();
        let fdp = b.alloc_f32();
        b.emit(PtxOp::MulF32 {
            dst: sc,
            a: dw,
            b: x_d,
        })?;
        b.emit(PtxOp::CvtF32FromS32 {
            dst: fdp,
            src: dps[ri],
        })?;
        b.emit(PtxOp::FmaRnF32 {
            dst: acc_r,
            a: sc,
            b: fdp,
            c: acc_r,
        })?;
    }

    b.emit(PtxOp::AddU64Imm {
        dst: bp,
        a: bp,
        imm: 2176,
    })?;
    b.emit(PtxOp::AddU64Imm {
        dst: xb,
        a: xb,
        imm: 8 * (BLOCK_Q8_1_BYTES as u64),
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: bi,
        a: bi,
        imm: 1,
    })?;
    b.emit(PtxOp::Bra {
        target: "soa_k_loop".to_string(),
    })?;
    b.exit_inner_loop()?;

    b.emit(PtxOp::Label {
        name: "soa_k_done".to_string(),
    })?;
    let v0 = emit_warp_reduce_sum8_f32(&mut b, acc0)?;
    let v1 = emit_warp_reduce_sum8_f32(&mut b, acc1)?;
    let v2 = emit_warp_reduce_sum8_f32(&mut b, acc2)?;
    let v3 = emit_warp_reduce_sum8_f32(&mut b, acc3)?;

    let m_off = b.alloc_b32();
    let wid16 = b.alloc_b32();
    let g4 = b.alloc_b32();
    let base_idx = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: m_off,
        a: m_cur,
        shift: 7,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: wid16,
        a: wid,
        shift: 4,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: g4,
        a: g,
        shift: 2,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: base_idx,
        a: m_off,
        b: wid16,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: base_idx,
        a: base_idx,
        b: g4,
    })?;
    let s_ptr = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: s_ptr,
        a: base_idx,
        imm: 4,
        c: s_base,
    })?;

    for (ri, vr) in [v0, v1, v2, v3].into_iter().enumerate() {
        let act_v = match spec.epilogue {
            EpilogueOp::Relu2TanhQ8 { .. } => emit_relu2_tanh_f32(&mut b, vr, clamp, inv_clamp)?,
            EpilogueOp::SwiGluQ8 { .. } => emit_silu_f32(&mut b, vr)?,
            _ => vr,
        };
        b.emit_pred(
            PredGuard::if_true(p_ib0),
            PtxOp::StSharedF32 {
                sym: s_mid,
                addr: s_ptr,
                offset: (ri as i32) * 4,
                val: act_v,
            },
        )?;
    }

    b.emit(PtxOp::AddU32Imm {
        dst: m_cur,
        a: m_cur,
        imm: 1,
    })?;
    b.emit(PtxOp::Bra {
        target: "soa_m_loop".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "soa_quant_phase".to_string(),
    })?;
    b.emit_bar_sync(0)?;

    let m_q = b.alloc_b32();
    let half_q = b.alloc_b32();
    b.emit(PtxOp::ShrU32Imm {
        dst: m_q,
        a: wid,
        shift: 1,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: half_q,
        a: wid,
        imm: 1,
    })?;
    let p_mq_ok = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_mq_ok,
        cmp: CmpOp::Lt,
        a: m_q,
        b: m_cnt,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_false(p_mq_ok),
        target: "soa_tile_next".to_string(),
    })?;

    let half_q_x2 = b.alloc_b32();
    let mq_x128 = b.alloc_b32();
    let blk128_x4 = b.alloc_b32();
    let mid_row = b.alloc_b32();
    let mid_row_off = b.alloc_b32();
    b.emit(PtxOp::ShlB32Imm {
        dst: half_q_x2,
        a: half_q,
        shift: 1,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: mq_x128,
        a: m_q,
        shift: 7,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: blk128_x4,
        a: blk128,
        shift: 2,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: mid_row,
        a: mid_base,
        b: m_q,
    })?;
    b.emit(PtxOp::MulLoS32 {
        dst: mid_row_off,
        a: mid_row,
        b: n_q8_d,
    })?;

    for sub_q in 0..2i32 {
        let q_idx = b.alloc_b32();
        let q_idx32 = b.alloc_b32();
        let s_elem = b.alloc_b32();
        let s_rptr = b.alloc_b64();
        let sv = b.alloc_f32();
        b.emit(PtxOp::AddU32Imm {
            dst: q_idx,
            a: half_q_x2,
            imm: sub_q,
        })?;
        b.emit(PtxOp::ShlB32Imm {
            dst: q_idx32,
            a: q_idx,
            shift: 5,
        })?;
        b.emit(PtxOp::AddS32 {
            dst: s_elem,
            a: mq_x128,
            b: q_idx32,
        })?;
        b.emit(PtxOp::AddS32 {
            dst: s_elem,
            a: s_elem,
            b: lane,
        })?;
        b.emit(PtxOp::MadWideU32Imm {
            dst: s_rptr,
            a: s_elem,
            imm: 4,
            c: s_base,
        })?;
        b.emit(PtxOp::LdSharedF32 {
            dst: sv,
            sym: s_mid,
            addr: s_rptr,
            offset: 0,
        })?;

        let dst_idx = b.alloc_b32();
        let dst_blk = b.alloc_b64();
        b.emit(PtxOp::AddS32 {
            dst: dst_idx,
            a: mid_row_off,
            b: blk128_x4,
        })?;
        b.emit(PtxOp::AddS32 {
            dst: dst_idx,
            a: dst_idx,
            b: q_idx,
        })?;
        b.emit(PtxOp::MadWideU32Imm {
            dst: dst_blk,
            a: dst_idx,
            imm: BLOCK_Q8_1_BYTES as u32,
            c: mid_base_ptr,
        })?;
        emit_q8_1_quantize_warp(&mut b, sv, lane, dst_blk)?;
    }

    b.emit(PtxOp::Label {
        name: "soa_tile_next".to_string(),
    })?;
    b.emit_bar_sync(0)?;
    b.emit(PtxOp::AddS32 {
        dst: tile,
        a: tile,
        b: nctaid,
    })?;
    b.emit(PtxOp::Bra {
        target: "soa_tile_loop".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "soa_exit".to_string(),
    })?;
    b.emit(PtxOp::Ret)?;
    b.build()
}

pub fn emit_shfl_bcast_anchor(
    b: &mut PtxKernelBuilder,
    val: Reg32,
) -> Result<Reg32, PtxGenError> {
    let dst = b.alloc_b32();
    b.emit(PtxOp::ShflSyncB32 {
        dst,
        src: val,
        lane_or_offset: 0,
        clamp: 0x1f,
        mode: ShflMode::Idx,
        mask: 0xffff_ffff,
    })?;
    Ok(dst)
}
