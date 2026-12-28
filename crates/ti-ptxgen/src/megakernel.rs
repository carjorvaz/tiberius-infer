use crate::emit::{validate_kernel, PtxKernel, PtxKernelBuilder};
use crate::isa::{
    CmpOp, LaunchBounds, LdCachePolicy, PredGuard, PtrKind, PtxGenError, PtxOp, PtxParam,
    SpecialReg, SM75_SM_COUNT,
};
use crate::quant::QuantFormat;
use crate::tune::{validate_recipe, KernelRecipe};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MegakernelKind {
    DFlash2,
    Mtp3,
    DFly21,
}

impl MegakernelKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::DFlash2 => "dflash2",
            Self::Mtp3 => "mtp3",
            Self::DFly21 => "dfly21",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MegakernelSpec {
    pub name: String,
    pub kind: MegakernelKind,
    pub n_layers: u32,
    pub n_persistent_ctas: u32,
    pub quant: QuantFormat,
    pub recipe: KernelRecipe,
    pub use_tile_handshakes: bool,
    pub has_ring_credits: bool,
}

pub fn emit_persistent_megakernel(spec: &MegakernelSpec) -> Result<PtxKernel, PtxGenError> {
    validate_recipe(spec.recipe)?;
    if spec.n_layers == 0 || spec.n_layers > 64 {
        return Err(PtxGenError::InvalidSpec {
            reason: format!("invalid megakernel n_layers {}", spec.n_layers),
        });
    }
    if spec.n_persistent_ctas == 0 || spec.n_persistent_ctas > SM75_SM_COUNT * 4 {
        return Err(PtxGenError::InvalidSpec {
            reason: format!(
                "invalid megakernel n_persistent_ctas {}",
                spec.n_persistent_ctas
            ),
        });
    }

    let threads = spec.recipe.threads_per_cta();
    let bounds = LaunchBounds::new(threads, u32::from(spec.recipe.min_ctas_per_sm))?;
    let mut b = PtxKernelBuilder::new(&spec.name, bounds)?;
    let s_tile = b.alloc_smem("s_tile", 16, 256 * 4)?;

    b.add_param(PtxParam::u64("p_state"))?;
    b.add_param(PtxParam::u64("p_tile_ready"))?;
    b.add_param(PtxParam::u64("p_barrier_ctr"))?;
    b.add_param(PtxParam::u64("p_ring_credits"))?;
    b.add_param(PtxParam::u32("p_n_layers"))?;
    b.add_param(PtxParam::u32("p_n_tiles"))?;
    b.add_param(PtxParam::u32("p_d_model"))?;

    let state_ptr = b.alloc_b64();
    let ready_ptr = b.alloc_b64();
    let bar_ptr = b.alloc_b64();
    let credit_ptr = b.alloc_b64();
    let n_layers_p = b.alloc_b32();
    let n_tiles_p = b.alloc_b32();
    let d_model_p = b.alloc_b32();
    b.emit(PtxOp::LdParamU64 {
        dst: state_ptr,
        param: "p_state".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: ready_ptr,
        param: "p_tile_ready".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: bar_ptr,
        param: "p_barrier_ctr".to_string(),
    })?;
    b.emit(PtxOp::LdParamU64 {
        dst: credit_ptr,
        param: "p_ring_credits".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: n_layers_p,
        param: "p_n_layers".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: n_tiles_p,
        param: "p_n_tiles".to_string(),
    })?;
    b.emit(PtxOp::LdParamU32 {
        dst: d_model_p,
        param: "p_d_model".to_string(),
    })?;

    let n_layers = b.emit_uniform_bcast_u32(n_layers_p)?.reg();
    let n_tiles = b.emit_uniform_bcast_u32(n_tiles_p)?.reg();
    let d_model = b.emit_uniform_bcast_u32(d_model_p)?.reg();

    let tid = b.alloc_b32();
    let ctaid = b.alloc_b32();
    let nctaid = b.alloc_b32();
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

    let p_tid0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_tid0,
        cmp: CmpOp::Eq,
        a: tid,
        imm: 0,
    })?;

    let s_base = b.alloc_b64();
    let s_tptr = b.alloc_b64();
    b.emit(PtxOp::MovSmemAddr {
        dst: s_base,
        sym: s_tile,
    })?;
    b.emit(PtxOp::MadWideU32Imm {
        dst: s_tptr,
        a: tid,
        imm: 4,
        c: s_base,
    })?;

    let one_u32 = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm {
        dst: one_u32,
        imm: 1,
    })?;

    let layer = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: layer, imm: 0 })?;

    b.emit(PtxOp::Label {
        name: "mk_layer_loop".to_string(),
    })?;
    let p_l_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_l_done,
        cmp: CmpOp::Ge,
        a: layer,
        b: n_layers,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_l_done),
        target: "mk_exit".to_string(),
    })?;

    let layer_p1 = b.alloc_b32();
    b.emit(PtxOp::AddU32Imm {
        dst: layer_p1,
        a: layer,
        imm: 1,
    })?;

    let tile = b.alloc_b32();
    b.emit(PtxOp::MovU32 {
        dst: tile,
        src: ctaid,
    })?;

    b.emit(PtxOp::Label {
        name: "mk_tile_loop".to_string(),
    })?;
    let p_t_done = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_t_done,
        cmp: CmpOp::Ge,
        a: tile,
        b: n_tiles,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_t_done),
        target: "mk_layer_barrier".to_string(),
    })?;

    let ready_slot = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: ready_slot,
        a: tile,
        imm: 4,
        c: ready_ptr,
    })?;

    if spec.use_tile_handshakes {
        let p_need_wait = b.alloc_pred();
        let p_tid0_wait = b.alloc_pred();
        b.emit(PtxOp::SetpS32Imm {
            dst: p_need_wait,
            cmp: CmpOp::Gt,
            a: layer,
            imm: 0,
        })?;
        b.emit(PtxOp::AndPred {
            dst: p_tid0_wait,
            a: p_need_wait,
            b: p_tid0,
        })?;
        b.emit(PtxOp::BraPred {
            guard: PredGuard::if_false(p_tid0_wait),
            target: "mk_after_wait".to_string(),
        })?;
        b.emit(PtxOp::Label {
            name: "mk_spin_ready".to_string(),
        })?;
        let rdy = b.alloc_b32();
        let p_rdy_lt = b.alloc_pred();
        b.emit(PtxOp::LdAcquireGpuU32 {
            dst: rdy,
            addr: ready_slot,
            offset: 0,
        })?;
        b.emit(PtxOp::SetpU32 {
            dst: p_rdy_lt,
            cmp: CmpOp::Lt,
            a: rdy,
            b: layer,
        })?;
        b.emit(PtxOp::BraPred {
            guard: PredGuard::if_true(p_rdy_lt),
            target: "mk_spin_ready".to_string(),
        })?;
        b.emit(PtxOp::Label {
            name: "mk_after_wait".to_string(),
        })?;
        b.emit_bar_sync(0)?;
    }

    let elem = b.alloc_b32();
    b.emit(PtxOp::MulLoU32Imm {
        dst: elem,
        a: tile,
        imm: threads,
    })?;
    b.emit(PtxOp::AddS32 {
        dst: elem,
        a: elem,
        b: tid,
    })?;
    let p_in_d = b.alloc_pred();
    b.emit(PtxOp::SetpS32 {
        dst: p_in_d,
        cmp: CmpOp::Lt,
        a: elem,
        b: d_model,
    })?;
    let st_p = b.alloc_b64();
    b.emit(PtxOp::MadWideU32Imm {
        dst: st_p,
        a: elem,
        imm: 4,
        c: state_ptr,
    })?;
    let sv = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: sv,
        imm_bits: 0.0f32.to_bits(),
    })?;
    b.emit_pred(
        PredGuard::if_true(p_in_d),
        PtxOp::LdGlobalF32 {
            dst: sv,
            addr: st_p,
            offset: 0,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Ca,
        },
    )?;
    b.emit(PtxOp::StSharedF32 {
        sym: s_tile,
        addr: s_tptr,
        offset: 0,
        val: sv,
    })?;
    b.emit_bar_sync(0)?;

    let tv = b.alloc_f32();
    b.emit(PtxOp::LdSharedF32 {
        dst: tv,
        sym: s_tile,
        addr: s_tptr,
        offset: 0,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_in_d),
        PtxOp::StGlobalF32 {
            addr: st_p,
            offset: 0,
            val: tv,
        },
    )?;
    b.emit_bar_sync(0)?;

    if spec.use_tile_handshakes {
        b.emit_pred(
            PredGuard::if_true(p_tid0),
            PtxOp::StReleaseGpuU32 {
                addr: ready_slot,
                offset: 0,
                val: layer_p1,
            },
        )?;
    }

    b.emit(PtxOp::AddS32 {
        dst: tile,
        a: tile,
        b: nctaid,
    })?;
    b.emit(PtxOp::Bra {
        target: "mk_tile_loop".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "mk_layer_barrier".to_string(),
    })?;
    b.emit_bar_sync(0)?;
    let expected = b.alloc_b32();
    b.emit(PtxOp::MulLoS32 {
        dst: expected,
        a: layer_p1,
        b: nctaid,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_false(p_tid0),
        target: "mk_after_barrier".to_string(),
    })?;
    let old_ctr = b.alloc_b32();
    b.emit(PtxOp::AtomAcqRelGpuAddU32 {
        dst: old_ctr,
        addr: bar_ptr,
        val: one_u32,
    })?;
    b.emit(PtxOp::Label {
        name: "mk_spin_bar".to_string(),
    })?;
    let cur_ctr = b.alloc_b32();
    let p_bar_lt = b.alloc_pred();
    b.emit(PtxOp::LdAcquireGpuU32 {
        dst: cur_ctr,
        addr: bar_ptr,
        offset: 0,
    })?;
    b.emit(PtxOp::SetpU32 {
        dst: p_bar_lt,
        cmp: CmpOp::Lt,
        a: cur_ctr,
        b: expected,
    })?;
    b.emit(PtxOp::BraPred {
        guard: PredGuard::if_true(p_bar_lt),
        target: "mk_spin_bar".to_string(),
    })?;
    b.emit(PtxOp::Label {
        name: "mk_after_barrier".to_string(),
    })?;
    b.emit_bar_sync(0)?;

    if spec.has_ring_credits {
        b.emit(PtxOp::RingCreditReturnBegin)?;
        b.emit_bar_warp_sync()?;
        let p_has_cred = b.alloc_pred();
        let p_ret_cred = b.alloc_pred();
        b.emit(PtxOp::SetpU64Imm {
            dst: p_has_cred,
            cmp: CmpOp::Ne,
            a: credit_ptr,
            imm: 0,
        })?;
        b.emit(PtxOp::AndPred {
            dst: p_ret_cred,
            a: p_tid0,
            b: p_has_cred,
        })?;
        b.emit_pred(
            PredGuard::if_true(p_ret_cred),
            PtxOp::StReleaseGpuU32 {
                addr: credit_ptr,
                offset: 0,
                val: layer_p1,
            },
        )?;
        b.emit(PtxOp::RingCreditReturnEnd)?;
    }

    b.emit(PtxOp::MovU32 {
        dst: layer,
        src: layer_p1,
    })?;
    b.emit(PtxOp::Bra {
        target: "mk_layer_loop".to_string(),
    })?;

    b.emit(PtxOp::Label {
        name: "mk_exit".to_string(),
    })?;
    b.emit(PtxOp::Ret)?;

    let kernel = b.build()?;
    validate_megakernel_ordering(&kernel)?;
    Ok(kernel)
}

pub fn validate_megakernel_ordering(kernel: &PtxKernel) -> Result<(), PtxGenError> {
    validate_kernel(kernel)?;
    let mut has_acq_rel_atom = false;
    let mut has_release_store = false;
    let mut has_acquire_load = false;
    let mut saw_credit_region = false;
    let mut in_credit = false;
    let mut credit_warp_synced = false;

    for (_, op) in &kernel.ops {
        match op {
            PtxOp::AtomAcqRelGpuAddU32 { .. } => {
                has_acq_rel_atom = true;
            }
            PtxOp::StReleaseGpuU32 { .. } => {
                has_release_store = true;
                if in_credit && !credit_warp_synced {
                    return Err(PtxGenError::MegakernelOrderingViolation {
                        kernel: kernel.name.clone(),
                        reason: "st.release.gpu before bar.warp.sync 0xffffffff in credit return"
                            .to_string(),
                    });
                }
            }
            PtxOp::LdAcquireGpuU32 { .. } => {
                has_acquire_load = true;
            }
            PtxOp::RingCreditReturnBegin => {
                saw_credit_region = true;
                in_credit = true;
                credit_warp_synced = false;
            }
            PtxOp::BarWarpSync { mask } => {
                if in_credit && *mask == 0xffff_ffff {
                    credit_warp_synced = true;
                }
            }
            PtxOp::RingCreditReturnEnd => {
                if !in_credit || !credit_warp_synced {
                    return Err(PtxGenError::MegakernelOrderingViolation {
                        kernel: kernel.name.clone(),
                        reason: "ring credit return missing bar.warp.sync 0xffffffff".to_string(),
                    });
                }
                in_credit = false;
                credit_warp_synced = false;
            }
            _ => {}
        }
    }

    if !has_acq_rel_atom {
        return Err(PtxGenError::MegakernelOrderingViolation {
            kernel: kernel.name.clone(),
            reason: "missing atom.acq_rel.gpu.global.add.u32 cross-CTA barrier".to_string(),
        });
    }
    if !has_acquire_load {
        return Err(PtxGenError::MegakernelOrderingViolation {
            kernel: kernel.name.clone(),
            reason: "missing ld.acquire.gpu.global.u32 handshake/barrier load".to_string(),
        });
    }
    if kernel.has_ring_credit_return && (!saw_credit_region || !has_release_store) {
        return Err(PtxGenError::MegakernelOrderingViolation {
            kernel: kernel.name.clone(),
            reason: "ring credit return requires bar.warp.sync 0xffffffff + st.release.gpu"
                .to_string(),
        });
    }
    Ok(())
}
