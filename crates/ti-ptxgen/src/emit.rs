use core::fmt::Write as _;

use crate::isa::{
    is_valid_ptx_ident, LaunchBounds, LdCachePolicy, Pred, PredGuard, PtrKind, PtxGenError, PtxOp,
    PtxParam, Reg16, Reg32, Reg64, RegF32, ShflMode, UniformReg32, UniformReg64,
    DEFAULT_MAX_PTX_BYTES, PTX_ADDRESS_SIZE, PTX_TARGET_STR, PTX_VERSION_STR, SM75_SMEM_CAP_BYTES,
};
use crate::smem::{SmemAlloc, SmemArena, SmemSym};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxKernel {
    pub name: String,
    pub params: Vec<PtxParam>,
    pub launch_bounds: LaunchBounds,
    pub smem_allocs: Vec<SmemAlloc>,
    pub smem_bytes: u32,
    pub num_pred: u16,
    pub num_b16: u16,
    pub num_b32: u16,
    pub num_b64: u16,
    pub num_f32: u16,
    pub ops: Vec<(Option<PredGuard>, PtxOp)>,
    pub ur_broadcast_count: u32,
    pub has_cross_cta_barrier: bool,
    pub has_ring_credit_return: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxModule {
    pub name: String,
    pub kernels: Vec<PtxKernel>,
}

impl PtxModule {
    pub fn new(name: &str) -> Result<Self, PtxGenError> {
        if !is_valid_ptx_ident(name) {
            return Err(PtxGenError::InvalidSymbol {
                name: name.to_string(),
            });
        }
        Ok(Self {
            name: name.to_string(),
            kernels: Vec::new(),
        })
    }

    pub fn add_kernel(&mut self, kernel: PtxKernel) -> Result<(), PtxGenError> {
        validate_kernel(&kernel)?;
        if self.kernels.iter().any(|k| k.name == kernel.name) {
            return Err(PtxGenError::DuplicateKernel { name: kernel.name });
        }
        self.kernels.push(kernel);
        Ok(())
    }
}

pub struct PtxKernelBuilder {
    name: String,
    launch_bounds: LaunchBounds,
    params: Vec<PtxParam>,
    smem: SmemArena,
    next_pred: u16,
    next_b16: u16,
    next_b32: u16,
    next_b64: u16,
    next_f32: u16,
    inner_loop_depth: u32,
    in_ring_credit_return: bool,
    ring_credit_had_warp_sync: bool,
    ur_broadcast_count: u32,
    has_cross_cta_barrier: bool,
    has_ring_credit_return: bool,
    ops: Vec<(Option<PredGuard>, PtxOp)>,
}

impl PtxKernelBuilder {
    pub fn new(name: &str, launch_bounds: LaunchBounds) -> Result<Self, PtxGenError> {
        if !is_valid_ptx_ident(name) {
            return Err(PtxGenError::InvalidSymbol {
                name: name.to_string(),
            });
        }
        let _ = LaunchBounds::new(launch_bounds.max_threads, launch_bounds.min_ctas_per_sm)?;
        Ok(Self {
            name: name.to_string(),
            launch_bounds,
            params: Vec::new(),
            smem: SmemArena::default_sm75(),
            next_pred: 0,
            next_b16: 0,
            next_b32: 0,
            next_b64: 0,
            next_f32: 0,
            inner_loop_depth: 0,
            in_ring_credit_return: false,
            ring_credit_had_warp_sync: false,
            ur_broadcast_count: 0,
            has_cross_cta_barrier: false,
            has_ring_credit_return: false,
            ops: Vec::new(),
        })
    }

    pub fn add_param(&mut self, param: PtxParam) -> Result<usize, PtxGenError> {
        if !is_valid_ptx_ident(&param.name) {
            return Err(PtxGenError::InvalidSymbol { name: param.name });
        }
        if self.params.iter().any(|p| p.name == param.name) {
            return Err(PtxGenError::DuplicateSymbol { name: param.name });
        }
        let idx = self.params.len();
        self.params.push(param);
        Ok(idx)
    }

    pub fn alloc_pred(&mut self) -> Pred {
        let id = self.next_pred;
        self.next_pred = self.next_pred.saturating_add(1);
        Pred(id)
    }

    pub fn alloc_b16(&mut self) -> Reg16 {
        let id = self.next_b16;
        self.next_b16 = self.next_b16.saturating_add(1);
        Reg16(id)
    }

    pub fn alloc_b32(&mut self) -> Reg32 {
        let id = self.next_b32;
        self.next_b32 = self.next_b32.saturating_add(1);
        Reg32(id)
    }

    pub fn alloc_b64(&mut self) -> Reg64 {
        let id = self.next_b64;
        self.next_b64 = self.next_b64.saturating_add(1);
        Reg64(id)
    }

    pub fn alloc_f32(&mut self) -> RegF32 {
        let id = self.next_f32;
        self.next_f32 = self.next_f32.saturating_add(1);
        RegF32(id)
    }

    pub fn alloc_smem(
        &mut self,
        name: &str,
        align: u32,
        bytes: u32,
    ) -> Result<SmemSym, PtxGenError> {
        self.smem.alloc(name, align, bytes)
    }

    pub fn smem_bytes(&self) -> u32 {
        self.smem.total_bytes()
    }

    pub fn enter_inner_loop(&mut self) {
        self.inner_loop_depth = self.inner_loop_depth.saturating_add(1);
        self.ops.push((None, PtxOp::InnerLoopBegin));
    }

    pub fn exit_inner_loop(&mut self) -> Result<(), PtxGenError> {
        if self.inner_loop_depth == 0 {
            return Err(PtxGenError::InvalidSpec {
                reason: format!("unbalanced exit_inner_loop in kernel {}", self.name),
            });
        }
        self.inner_loop_depth -= 1;
        self.ops.push((None, PtxOp::InnerLoopEnd));
        Ok(())
    }

    pub fn emit(&mut self, op: PtxOp) -> Result<(), PtxGenError> {
        self.emit_internal(None, op)
    }

    pub fn emit_pred(&mut self, guard: PredGuard, op: PtxOp) -> Result<(), PtxGenError> {
        match op {
            PtxOp::Label { .. }
            | PtxOp::BraPred { .. }
            | PtxOp::InnerLoopBegin
            | PtxOp::InnerLoopEnd
            | PtxOp::RingCreditReturnBegin
            | PtxOp::RingCreditReturnEnd => {
                return Err(PtxGenError::InvalidSpec {
                    reason: format!("cannot attach predicate guard to control marker in {}", self.name),
                });
            }
            _ => {}
        }
        self.emit_internal(Some(guard), op)
    }

    pub fn emit_uniform_bcast_u32(&mut self, src: Reg32) -> Result<UniformReg32, PtxGenError> {
        let dst = self.alloc_b32();
        self.emit(PtxOp::ShflSyncB32 {
            dst,
            src,
            lane_or_offset: 0,
            clamp: 0x1f,
            mode: ShflMode::Idx,
            mask: 0xffff_ffff,
        })?;
        self.ur_broadcast_count = self.ur_broadcast_count.saturating_add(1);
        Ok(UniformReg32(dst))
    }

    pub fn emit_uniform_bcast_u64(&mut self, src: Reg64) -> Result<UniformReg64, PtxGenError> {
        let lo = self.alloc_b32();
        let hi = self.alloc_b32();
        self.emit(PtxOp::UnpackB64ToB32 { lo, hi, src })?;
        let ulo = self.emit_uniform_bcast_u32(lo)?;
        let uhi = self.emit_uniform_bcast_u32(hi)?;
        let dst = self.alloc_b64();
        self.emit(PtxOp::PackB32ToB64 {
            dst,
            lo: ulo.reg(),
            hi: uhi.reg(),
        })?;
        Ok(UniformReg64(dst))
    }

    pub fn emit_bar_sync(&mut self, barrier_id: u32) -> Result<(), PtxGenError> {
        self.emit(PtxOp::BarSync { barrier_id })
    }

    pub fn emit_bar_warp_sync(&mut self) -> Result<(), PtxGenError> {
        self.emit(PtxOp::BarWarpSync { mask: 0xffff_ffff })
    }

    pub fn build(self) -> Result<PtxKernel, PtxGenError> {
        if self.inner_loop_depth != 0 {
            return Err(PtxGenError::InvalidSpec {
                reason: format!("unclosed inner loop in kernel {}", self.name),
            });
        }
        if self.in_ring_credit_return {
            return Err(PtxGenError::MegakernelOrderingViolation {
                kernel: self.name,
                reason: "unclosed ring credit return region".to_string(),
            });
        }
        let mut bounds = self.launch_bounds;
        if self.smem.prefers_max_l1() {
            bounds = bounds.with_prefer_max_l1(true);
        }
        let kernel = PtxKernel {
            name: self.name,
            params: self.params,
            launch_bounds: bounds,
            smem_allocs: self.smem.allocations(),
            smem_bytes: self.smem.total_bytes(),
            num_pred: self.next_pred,
            num_b16: self.next_b16,
            num_b32: self.next_b32,
            num_b64: self.next_b64,
            num_f32: self.next_f32,
            ops: self.ops,
            ur_broadcast_count: self.ur_broadcast_count,
            has_cross_cta_barrier: self.has_cross_cta_barrier,
            has_ring_credit_return: self.has_ring_credit_return,
        };
        validate_kernel(&kernel)?;
        Ok(kernel)
    }

    fn emit_internal(
        &mut self,
        guard: Option<PredGuard>,
        op: PtxOp,
    ) -> Result<(), PtxGenError> {
        let is_pred = guard.is_some();
        check_global_load_policy(&self.name, &op)?;
        match &op {
            PtxOp::LdParamU64 { param, .. }
            | PtxOp::LdParamU32 { param, .. }
            | PtxOp::LdParamF32 { param, .. } => {
                if !self.params.iter().any(|p| &p.name == param) {
                    return Err(PtxGenError::InvalidSymbol {
                        name: param.clone(),
                    });
                }
            }
            PtxOp::DivRnF32 { .. } => {
                if self.inner_loop_depth > 0 {
                    return Err(PtxGenError::HotLoopDivForbidden {
                        kernel: self.name.clone(),
                    });
                }
            }
            PtxOp::LdSharedF32 { sym, .. } | PtxOp::LdSharedU32 { sym, .. } => {
                self.smem.record_read(*sym, is_pred)?;
            }
            PtxOp::StSharedF32 { sym, .. } | PtxOp::StSharedU32 { sym, .. } => {
                self.smem.record_write(*sym, is_pred)?;
            }
            PtxOp::BarSync { .. } => {
                self.smem.barrier_sync();
            }
            PtxOp::InnerLoopBegin => {
                self.inner_loop_depth = self.inner_loop_depth.saturating_add(1);
            }
            PtxOp::InnerLoopEnd => {
                if self.inner_loop_depth == 0 {
                    return Err(PtxGenError::InvalidSpec {
                        reason: format!("unbalanced InnerLoopEnd in {}", self.name),
                    });
                }
                self.inner_loop_depth -= 1;
            }
            PtxOp::RingCreditReturnBegin => {
                self.in_ring_credit_return = true;
                self.ring_credit_had_warp_sync = false;
                self.has_ring_credit_return = true;
            }
            PtxOp::BarWarpSync { mask } => {
                if self.in_ring_credit_return && *mask == 0xffff_ffff {
                    self.ring_credit_had_warp_sync = true;
                }
            }
            PtxOp::StReleaseGpuU32 { .. }
            | PtxOp::StGlobalU32 { .. }
            | PtxOp::AtomAcqRelGpuAddU32 { .. } => {
                if matches!(op, PtxOp::AtomAcqRelGpuAddU32 { .. }) {
                    self.has_cross_cta_barrier = true;
                }
                if self.in_ring_credit_return && !self.ring_credit_had_warp_sync {
                    return Err(PtxGenError::MegakernelOrderingViolation {
                        kernel: self.name.clone(),
                        reason: "ring credit store before bar.warp.sync 0xffffffff".to_string(),
                    });
                }
            }
            PtxOp::RingCreditReturnEnd => {
                if !self.in_ring_credit_return || !self.ring_credit_had_warp_sync {
                    return Err(PtxGenError::MegakernelOrderingViolation {
                        kernel: self.name.clone(),
                        reason: "ring credit return missing bar.warp.sync 0xffffffff".to_string(),
                    });
                }
                self.in_ring_credit_return = false;
                self.ring_credit_had_warp_sync = false;
            }
            PtxOp::Label { name } | PtxOp::Bra { target: name } | PtxOp::BraPred { target: name, .. } => {
                if !is_valid_ptx_ident(name) {
                    return Err(PtxGenError::InvalidSymbol { name: name.clone() });
                }
            }
            _ => {}
        }
        self.ops.push((guard, op));
        Ok(())
    }
}

fn check_global_load_policy(kernel_name: &str, op: &PtxOp) -> Result<(), PtxGenError> {
    let maybe_pair = match op {
        PtxOp::LdGlobalU8 { ptr_kind, policy, .. }
        | PtxOp::LdGlobalU16 { ptr_kind, policy, .. }
        | PtxOp::LdGlobalU32 { ptr_kind, policy, .. }
        | PtxOp::LdGlobalU64 { ptr_kind, policy, .. }
        | PtxOp::LdGlobalF32 { ptr_kind, policy, .. }
        | PtxOp::LdGlobalV2U32 { ptr_kind, policy, .. }
        | PtxOp::LdGlobalV4U32 { ptr_kind, policy, .. }
        | PtxOp::LdGlobalV2F32 { ptr_kind, policy, .. } => Some((*ptr_kind, *policy)),
        _ => None,
    };
    if let Some((ptr_kind, policy)) = maybe_pair {
        if !policy.is_legal_for(ptr_kind) {
            return Err(PtxGenError::MappedHostNcForbidden {
                kernel: kernel_name.to_string(),
            });
        }
        if kernel_name.contains("from_mapped") && policy == LdCachePolicy::Nc {
            return Err(PtxGenError::MappedHostNcForbidden {
                kernel: kernel_name.to_string(),
            });
        }
        if matches!(ptr_kind, PtrKind::MappedHost) && policy == LdCachePolicy::Nc {
            return Err(PtxGenError::MappedHostNcForbidden {
                kernel: kernel_name.to_string(),
            });
        }
    }
    Ok(())
}

pub fn validate_kernel(kernel: &PtxKernel) -> Result<(), PtxGenError> {
    if !is_valid_ptx_ident(&kernel.name) {
        return Err(PtxGenError::InvalidSymbol {
            name: kernel.name.clone(),
        });
    }
    let _ = LaunchBounds::new(
        kernel.launch_bounds.max_threads,
        kernel.launch_bounds.min_ctas_per_sm,
    )?;
    if kernel.smem_bytes > SM75_SMEM_CAP_BYTES {
        return Err(PtxGenError::SmemLimitExceeded {
            requested: kernel.smem_bytes,
            cap: SM75_SMEM_CAP_BYTES,
        });
    }
    let mut arena = SmemArena::default_sm75();
    for alloc in &kernel.smem_allocs {
        let _ = arena.alloc(&alloc.name, alloc.align, alloc.bytes)?;
    }
    let mut loop_depth: u32 = 0;
    let mut in_credit = false;
    let mut credit_warp_synced = false;
    for (guard, op) in &kernel.ops {
        check_global_load_policy(&kernel.name, op)?;
        match op {
            PtxOp::InnerLoopBegin => {
                loop_depth = loop_depth.saturating_add(1);
            }
            PtxOp::InnerLoopEnd => {
                if loop_depth == 0 {
                    return Err(PtxGenError::InvalidSpec {
                        reason: format!("unbalanced InnerLoopEnd in {}", kernel.name),
                    });
                }
                loop_depth -= 1;
            }
            PtxOp::DivRnF32 { .. } => {
                if loop_depth > 0 {
                    return Err(PtxGenError::HotLoopDivForbidden {
                        kernel: kernel.name.clone(),
                    });
                }
            }
            PtxOp::LdSharedF32 { sym, .. } | PtxOp::LdSharedU32 { sym, .. } => {
                arena.record_read(*sym, guard.is_some())?;
            }
            PtxOp::StSharedF32 { sym, .. } | PtxOp::StSharedU32 { sym, .. } => {
                arena.record_write(*sym, guard.is_some())?;
            }
            PtxOp::BarSync { .. } => {
                arena.barrier_sync();
            }
            PtxOp::RingCreditReturnBegin => {
                in_credit = true;
                credit_warp_synced = false;
            }
            PtxOp::BarWarpSync { mask } => {
                if in_credit && *mask == 0xffff_ffff {
                    credit_warp_synced = true;
                }
            }
            PtxOp::StReleaseGpuU32 { .. }
            | PtxOp::StGlobalU32 { .. }
            | PtxOp::AtomAcqRelGpuAddU32 { .. } => {
                if in_credit && !credit_warp_synced {
                    return Err(PtxGenError::MegakernelOrderingViolation {
                        kernel: kernel.name.clone(),
                        reason: "ring credit update emitted before bar.warp.sync 0xffffffff"
                            .to_string(),
                    });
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
    if loop_depth != 0 {
        return Err(PtxGenError::InvalidSpec {
            reason: format!("unclosed InnerLoopBegin in {}", kernel.name),
        });
    }
    if in_credit {
        return Err(PtxGenError::MegakernelOrderingViolation {
            kernel: kernel.name.clone(),
            reason: "unclosed RingCreditReturnBegin".to_string(),
        });
    }
    Ok(())
}

pub fn emit_module_ptx(module: &PtxModule) -> Result<String, PtxGenError> {
    emit_module_ptx_bounded(module, DEFAULT_MAX_PTX_BYTES)
}

pub fn emit_module_ptx_nul(module: &PtxModule) -> Result<Vec<u8>, PtxGenError> {
    let mut bytes = emit_module_ptx(module)?.into_bytes();
    bytes.push(0);
    Ok(bytes)
}

pub fn emit_module_ptx_bounded(
    module: &PtxModule,
    max_bytes: usize,
) -> Result<String, PtxGenError> {
    if module.kernels.is_empty() {
        return Err(PtxGenError::EmptyModule);
    }
    let mut out = String::with_capacity(4096);
    let _ = writeln!(out, ".version {}", PTX_VERSION_STR);
    let _ = writeln!(out, ".target {}", PTX_TARGET_STR);
    let _ = writeln!(out, ".address_size {}", PTX_ADDRESS_SIZE);
    out.push('\n');

    for kernel in &module.kernels {
        validate_kernel(kernel)?;
        emit_kernel_into(&mut out, kernel)?;
        out.push('\n');
        if out.len() > max_bytes {
            return Err(PtxGenError::PtxSizeLimitExceeded {
                bytes: out.len(),
                max_bytes,
            });
        }
    }
    Ok(out)
}

fn fmt_addr64(out: &mut String, reg: Reg64, offset: i32) {
    if offset == 0 {
        let _ = write!(out, "[%rd{}]", reg.0);
    } else if offset > 0 {
        let _ = write!(out, "[%rd{}+{}]", reg.0, offset);
    } else {
        let _ = write!(out, "[%rd{}{}]", reg.0, offset);
    }
}

fn fmt_guard(out: &mut String, guard: Option<PredGuard>) {
    if let Some(g) = guard {
        if g.negate {
            let _ = write!(out, "@!%p{} ", g.pred.0);
        } else {
            let _ = write!(out, "@%p{} ", g.pred.0);
        }
    }
}

fn emit_kernel_into(out: &mut String, kernel: &PtxKernel) -> Result<(), PtxGenError> {
    let _ = writeln!(out, ".visible .entry {}(", kernel.name);
    for (idx, param) in kernel.params.iter().enumerate() {
        let comma = if idx + 1 < kernel.params.len() { "," } else { "" };
        let _ = writeln!(out, "    .param {} {}{}", param.ty.ptx_name(), param.name, comma);
    }
    out.push_str(")\n");
    if kernel.launch_bounds.exact_threads {
        let _ = writeln!(out, ".reqntid {}, 1, 1", kernel.launch_bounds.max_threads);
    } else {
        let _ = writeln!(out, ".maxntid {}, 1, 1", kernel.launch_bounds.max_threads);
    }
    let _ = writeln!(out, ".minnctapersm {}", kernel.launch_bounds.min_ctas_per_sm);
    out.push_str("{\n");

    if kernel.num_pred > 0 {
        let _ = writeln!(out, "    .reg .pred %p<{}>;", kernel.num_pred);
    }
    if kernel.num_b16 > 0 {
        let _ = writeln!(out, "    .reg .b16 %h<{}>;", kernel.num_b16);
    }
    if kernel.num_b32 > 0 {
        let _ = writeln!(out, "    .reg .b32 %r<{}>;", kernel.num_b32);
    }
    if kernel.num_b64 > 0 {
        let _ = writeln!(out, "    .reg .b64 %rd<{}>;", kernel.num_b64);
    }
    if kernel.num_f32 > 0 {
        let _ = writeln!(out, "    .reg .f32 %f<{}>;", kernel.num_f32);
    }

    for alloc in &kernel.smem_allocs {
        let _ = writeln!(
            out,
            "    .shared .align {} .b8 {}[{}];",
            alloc.align, alloc.name, alloc.bytes
        );
    }

    for (guard, op) in &kernel.ops {
        emit_op_into(out, kernel, *guard, op)?;
    }
    out.push_str("}\n");
    Ok(())
}

fn emit_op_into(
    out: &mut String,
    kernel: &PtxKernel,
    guard: Option<PredGuard>,
    op: &PtxOp,
) -> Result<(), PtxGenError> {
    match op {
        PtxOp::InnerLoopBegin
        | PtxOp::InnerLoopEnd
        | PtxOp::RingCreditReturnBegin
        | PtxOp::RingCreditReturnEnd => return Ok(()),
        PtxOp::Label { name } => {
            let _ = writeln!(out, "$L_{}:", name);
            return Ok(());
        }
        PtxOp::BraPred { guard: bg, target } => {
            out.push_str("    ");
            fmt_guard(out, Some(*bg));
            let _ = writeln!(out, "bra $L_{};", target);
            return Ok(());
        }
        _ => {}
    }

    out.push_str("    ");
    fmt_guard(out, guard);
    match op {
        PtxOp::LdParamU64 { dst, param } => {
            let _ = writeln!(out, "ld.param.u64 %rd{}, [{}];", dst.0, param);
        }
        PtxOp::LdParamU32 { dst, param } => {
            let _ = writeln!(out, "ld.param.u32 %r{}, [{}];", dst.0, param);
        }
        PtxOp::LdParamF32 { dst, param } => {
            let _ = writeln!(out, "ld.param.f32 %f{}, [{}];", dst.0, param);
        }
        PtxOp::MovSpecial { dst, sreg } => {
            let _ = writeln!(out, "mov.u32 %r{}, {};", dst.0, sreg.ptx_name());
        }
        PtxOp::MovU32Imm { dst, imm } => {
            let _ = writeln!(out, "mov.u32 %r{}, {};", dst.0, imm);
        }
        PtxOp::MovU64Imm { dst, imm } => {
            let _ = writeln!(out, "mov.u64 %rd{}, {};", dst.0, imm);
        }
        PtxOp::MovF32Imm { dst, imm_bits } => {
            let _ = writeln!(out, "mov.f32 %f{}, 0f{:08X};", dst.0, imm_bits);
        }
        PtxOp::MovU32 { dst, src } => {
            let _ = writeln!(out, "mov.u32 %r{}, %r{};", dst.0, src.0);
        }
        PtxOp::MovU64 { dst, src } => {
            let _ = writeln!(out, "mov.u64 %rd{}, %rd{};", dst.0, src.0);
        }
        PtxOp::MovF32 { dst, src } => {
            let _ = writeln!(out, "mov.f32 %f{}, %f{};", dst.0, src.0);
        }
        PtxOp::UnpackB32ToB16 { lo, hi, src } => {
            let _ = writeln!(out, "mov.b32 {{%h{}, %h{}}}, %r{};", lo.0, hi.0, src.0);
        }
        PtxOp::PackB16ToB32 { dst, lo, hi } => {
            let _ = writeln!(out, "mov.b32 %r{}, {{%h{}, %h{}}};", dst.0, lo.0, hi.0);
        }
        PtxOp::UnpackB64ToB32 { lo, hi, src } => {
            let _ = writeln!(out, "mov.b64 {{%r{}, %r{}}}, %rd{};", lo.0, hi.0, src.0);
        }
        PtxOp::PackB32ToB64 { dst, lo, hi } => {
            let _ = writeln!(out, "mov.b64 %rd{}, {{%r{}, %r{}}};", dst.0, lo.0, hi.0);
        }
        PtxOp::MovB32FromF32 { dst, src } => {
            let _ = writeln!(out, "mov.b32 %r{}, %f{};", dst.0, src.0);
        }
        PtxOp::MovF32FromB32 { dst, src } => {
            let _ = writeln!(out, "mov.b32 %f{}, %r{};", dst.0, src.0);
        }
        PtxOp::MovSmemAddr { dst, sym } => {
            let sym_name = kernel
                .smem_allocs
                .get(usize::from(sym.0))
                .map(|a| a.name.as_str())
                .ok_or_else(|| PtxGenError::InvalidSymbol {
                    name: format!("smem#{}", sym.0),
                })?;
            let _ = writeln!(out, "mov.u64 %rd{}, {};", dst.0, sym_name);
        }
        PtxOp::CvtU64FromU32 { dst, src } => {
            let _ = writeln!(out, "cvt.u64.u32 %rd{}, %r{};", dst.0, src.0);
        }
        PtxOp::CvtS64FromS32 { dst, src } => {
            let _ = writeln!(out, "cvt.s64.s32 %rd{}, %r{};", dst.0, src.0);
        }
        PtxOp::CvtF32FromF16 { dst, src } => {
            let _ = writeln!(out, "cvt.f32.f16 %f{}, %h{};", dst.0, src.0);
        }
        PtxOp::CvtF32FromS32 { dst, src } => {
            let _ = writeln!(out, "cvt.rn.f32.s32 %f{}, %r{};", dst.0, src.0);
        }
        PtxOp::CvtF32FromU32 { dst, src } => {
            let _ = writeln!(out, "cvt.rn.f32.u32 %f{}, %r{};", dst.0, src.0);
        }
        PtxOp::CvtS32RniFromF32 { dst, src } => {
            let _ = writeln!(out, "cvt.rni.s32.f32 %r{}, %f{};", dst.0, src.0);
        }
        PtxOp::AddS32 { dst, a, b } => {
            let _ = writeln!(out, "add.s32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::AddU32Imm { dst, a, imm } => {
            let _ = writeln!(out, "add.s32 %r{}, %r{}, {};", dst.0, a.0, imm);
        }
        PtxOp::SubS32 { dst, a, b } => {
            let _ = writeln!(out, "sub.s32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::MulLoS32 { dst, a, b } => {
            let _ = writeln!(out, "mul.lo.s32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::MulLoU32Imm { dst, a, imm } => {
            let _ = writeln!(out, "mul.lo.u32 %r{}, %r{}, {};", dst.0, a.0, imm);
        }
        PtxOp::MadLoS32 { dst, a, b, c } => {
            let _ = writeln!(out, "mad.lo.s32 %r{}, %r{}, %r{}, %r{};", dst.0, a.0, b.0, c.0);
        }
        PtxOp::DivU32 { dst, a, b } => {
            let _ = writeln!(out, "div.u32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::RemU32 { dst, a, b } => {
            let _ = writeln!(out, "rem.u32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::MulWideU32 { dst, a, b } => {
            let _ = writeln!(out, "mul.wide.u32 %rd{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::MulWideU32Imm { dst, a, imm } => {
            let _ = writeln!(out, "mul.wide.u32 %rd{}, %r{}, {};", dst.0, a.0, imm);
        }
        PtxOp::MadWideU32 { dst, a, b, c } => {
            let _ = writeln!(out, "mad.wide.u32 %rd{}, %r{}, %r{}, %rd{};", dst.0, a.0, b.0, c.0);
        }
        PtxOp::MadWideU32Imm { dst, a, imm, c } => {
            let _ = writeln!(out, "mad.wide.u32 %rd{}, %r{}, {}, %rd{};", dst.0, a.0, imm, c.0);
        }
        PtxOp::AddU64 { dst, a, b } => {
            let _ = writeln!(out, "add.u64 %rd{}, %rd{}, %rd{};", dst.0, a.0, b.0);
        }
        PtxOp::AddU64Imm { dst, a, imm } => {
            let _ = writeln!(out, "add.u64 %rd{}, %rd{}, {};", dst.0, a.0, imm);
        }
        PtxOp::AndB32 { dst, a, b } => {
            let _ = writeln!(out, "and.b32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::AndB32Imm { dst, a, imm } => {
            let _ = writeln!(out, "and.b32 %r{}, %r{}, 0x{:08x};", dst.0, a.0, imm);
        }
        PtxOp::OrB32 { dst, a, b } => {
            let _ = writeln!(out, "or.b32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::XorB32 { dst, a, b } => {
            let _ = writeln!(out, "xor.b32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::ShlB32 { dst, a, shift } => {
            let _ = writeln!(out, "shl.b32 %r{}, %r{}, %r{};", dst.0, a.0, shift.0);
        }
        PtxOp::ShlB32Imm { dst, a, shift } => {
            let _ = writeln!(out, "shl.b32 %r{}, %r{}, {};", dst.0, a.0, shift);
        }
        PtxOp::ShrU32 { dst, a, shift } => {
            let _ = writeln!(out, "shr.u32 %r{}, %r{}, %r{};", dst.0, a.0, shift.0);
        }
        PtxOp::ShrU32Imm { dst, a, shift } => {
            let _ = writeln!(out, "shr.u32 %r{}, %r{}, {};", dst.0, a.0, shift);
        }
        PtxOp::ShrS32Imm { dst, a, shift } => {
            let _ = writeln!(out, "shr.s32 %r{}, %r{}, {};", dst.0, a.0, shift);
        }
        PtxOp::MinS32 { dst, a, b } => {
            let _ = writeln!(out, "min.s32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::MaxS32 { dst, a, b } => {
            let _ = writeln!(out, "max.s32 %r{}, %r{}, %r{};", dst.0, a.0, b.0);
        }
        PtxOp::MinS32Imm { dst, a, imm } => {
            let _ = writeln!(out, "min.s32 %r{}, %r{}, {};", dst.0, a.0, imm);
        }
        PtxOp::MaxS32Imm { dst, a, imm } => {
            let _ = writeln!(out, "max.s32 %r{}, %r{}, {};", dst.0, a.0, imm);
        }
        PtxOp::SelpB32 { dst, a, b, pred } => {
            let _ = writeln!(out, "selp.b32 %r{}, %r{}, %r{}, %p{};", dst.0, a.0, b.0, pred.0);
        }
        PtxOp::SelpB64 { dst, a, b, pred } => {
            let _ = writeln!(out, "selp.b64 %rd{}, %rd{}, %rd{}, %p{};", dst.0, a.0, b.0, pred.0);
        }
        PtxOp::Lop3B32 { dst, a, b, c, imm8 } => {
            let _ = writeln!(
                out,
                "lop3.b32 %r{}, %r{}, %r{}, %r{}, 0x{:02x};",
                dst.0, a.0, b.0, c.0, imm8
            );
        }
        PtxOp::PrmtB32 { dst, a, b, sel } => {
            let _ = writeln!(out, "prmt.b32 %r{}, %r{}, %r{}, %r{};", dst.0, a.0, b.0, sel.0);
        }
        PtxOp::PrmtB32Imm { dst, a, b, sel } => {
            let _ = writeln!(
                out,
                "prmt.b32 %r{}, %r{}, %r{}, 0x{:04x};",
                dst.0, a.0, b.0, sel
            );
        }
        PtxOp::Dp4aU32S32 { dst, a, b, c } => {
            let _ = writeln!(out, "dp4a.u32.s32 %r{}, %r{}, %r{}, %r{};", dst.0, a.0, b.0, c.0);
        }
        PtxOp::Dp4aS32S32 { dst, a, b, c } => {
            let _ = writeln!(out, "dp4a.s32.s32 %r{}, %r{}, %r{}, %r{};", dst.0, a.0, b.0, c.0);
        }
        PtxOp::MmaSyncM8n8k16S32S8 {
            d0,
            d1,
            a0,
            b0,
            c0,
            c1,
        } => {
            let _ = writeln!(
                out,
                "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{%r{}, %r{}}}, {{%r{}}}, {{%r{}}}, {{%r{}, %r{}}};",
                d0.0, d1.0, a0.0, b0.0, c0.0, c1.0
            );
        }
        PtxOp::AddF32 { dst, a, b } => {
            let _ = writeln!(out, "add.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0);
        }
        PtxOp::SubF32 { dst, a, b } => {
            let _ = writeln!(out, "sub.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0);
        }
        PtxOp::MulF32 { dst, a, b } => {
            let _ = writeln!(out, "mul.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0);
        }
        PtxOp::FmaRnF32 { dst, a, b, c } => {
            let _ = writeln!(out, "fma.rn.f32 %f{}, %f{}, %f{}, %f{};", dst.0, a.0, b.0, c.0);
        }
        PtxOp::NegF32 { dst, src } => {
            let _ = writeln!(out, "neg.f32 %f{}, %f{};", dst.0, src.0);
        }
        PtxOp::AbsF32 { dst, src } => {
            let _ = writeln!(out, "abs.f32 %f{}, %f{};", dst.0, src.0);
        }
        PtxOp::MinF32 { dst, a, b } => {
            let _ = writeln!(out, "min.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0);
        }
        PtxOp::MaxF32 { dst, a, b } => {
            let _ = writeln!(out, "max.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0);
        }
        PtxOp::SelpF32 { dst, a, b, pred } => {
            let _ = writeln!(out, "selp.f32 %f{}, %f{}, %f{}, %p{};", dst.0, a.0, b.0, pred.0);
        }
        PtxOp::RcpApproxFtzF32 { dst, src } => {
            let _ = writeln!(out, "rcp.approx.ftz.f32 %f{}, %f{};", dst.0, src.0);
        }
        PtxOp::RsqrtApproxFtzF32 { dst, src } => {
            let _ = writeln!(out, "rsqrt.approx.ftz.f32 %f{}, %f{};", dst.0, src.0);
        }
        PtxOp::Ex2ApproxFtzF32 { dst, src } => {
            let _ = writeln!(out, "ex2.approx.ftz.f32 %f{}, %f{};", dst.0, src.0);
        }
        PtxOp::TanhApproxF32 { dst, src } => {
            let _ = writeln!(out, "tanh.approx.f32 %f{}, %f{};", dst.0, src.0);
        }
        PtxOp::DivRnF32 { dst, a, b } => {
            let _ = writeln!(out, "div.rn.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0);
        }
        PtxOp::SetpS32 { dst, cmp, a, b } => {
            let _ = writeln!(out, "setp.{}.s32 %p{}, %r{}, %r{};", cmp.ptx_name(), dst.0, a.0, b.0);
        }
        PtxOp::SetpU32 { dst, cmp, a, b } => {
            let _ = writeln!(out, "setp.{}.u32 %p{}, %r{}, %r{};", cmp.ptx_name(), dst.0, a.0, b.0);
        }
        PtxOp::SetpU64Imm { dst, cmp, a, imm } => {
            let _ = writeln!(out, "setp.{}.u64 %p{}, %rd{}, {};", cmp.ptx_name(), dst.0, a.0, imm);
        }
        PtxOp::SetpF32 { dst, cmp, a, b } => {
            let _ = writeln!(out, "setp.{}.f32 %p{}, %f{}, %f{};", cmp.ptx_name(), dst.0, a.0, b.0);
        }
        PtxOp::SetpS32Imm { dst, cmp, a, imm } => {
            let _ = writeln!(out, "setp.{}.s32 %p{}, %r{}, {};", cmp.ptx_name(), dst.0, a.0, imm);
        }
        PtxOp::SetpF32Imm { dst, cmp, a, imm_bits } => {
            let _ = writeln!(
                out,
                "setp.{}.f32 %p{}, %f{}, 0f{:08X};",
                cmp.ptx_name(),
                dst.0,
                a.0,
                imm_bits
            );
        }
        PtxOp::AndPred { dst, a, b } => {
            let _ = writeln!(out, "and.pred %p{}, %p{}, %p{};", dst.0, a.0, b.0);
        }
        PtxOp::OrPred { dst, a, b } => {
            let _ = writeln!(out, "or.pred %p{}, %p{}, %p{};", dst.0, a.0, b.0);
        }
        PtxOp::NotPred { dst, src } => {
            let _ = writeln!(out, "not.pred %p{}, %p{};", dst.0, src.0);
        }
        PtxOp::Bra { target } => {
            let _ = writeln!(out, "bra $L_{};", target);
        }
        PtxOp::Ret => {
            out.push_str("ret;\n");
        }
        PtxOp::ShflSyncB32 {
            dst,
            src,
            lane_or_offset,
            clamp,
            mode,
            mask,
        } => {
            let _ = writeln!(
                out,
                "shfl.sync.{}.b32 %r{}, %r{}, {}, 0x{:x}, 0x{:08x};",
                mode.ptx_name(),
                dst.0,
                src.0,
                lane_or_offset,
                clamp,
                mask
            );
        }
        PtxOp::BarSync { barrier_id } => {
            let _ = writeln!(out, "bar.sync {};", barrier_id);
        }
        PtxOp::BarWarpSync { mask } => {
            let _ = writeln!(out, "bar.warp.sync 0x{:08x};", mask);
        }
        PtxOp::LdGlobalU8 {
            dst,
            addr,
            offset,
            policy,
            ..
        } => {
            let _ = write!(out, "ld.global{}.u8 %r{}, ", policy.ptx_suffix(), dst.0);
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::LdGlobalU16 {
            dst,
            addr,
            offset,
            policy,
            ..
        } => {
            let _ = write!(out, "ld.global{}.u16 %h{}, ", policy.ptx_suffix(), dst.0);
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::LdGlobalU32 {
            dst,
            addr,
            offset,
            policy,
            ..
        } => {
            let _ = write!(out, "ld.global{}.u32 %r{}, ", policy.ptx_suffix(), dst.0);
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::LdGlobalU64 {
            dst,
            addr,
            offset,
            policy,
            ..
        } => {
            let _ = write!(out, "ld.global{}.u64 %rd{}, ", policy.ptx_suffix(), dst.0);
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::LdGlobalF32 {
            dst,
            addr,
            offset,
            policy,
            ..
        } => {
            let _ = write!(out, "ld.global{}.f32 %f{}, ", policy.ptx_suffix(), dst.0);
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::LdGlobalV2U32 {
            d0,
            d1,
            addr,
            offset,
            policy,
            ..
        } => {
            let _ = write!(
                out,
                "ld.global{}.v2.u32 {{%r{}, %r{}}}, ",
                policy.ptx_suffix(),
                d0.0,
                d1.0
            );
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::LdGlobalV4U32 {
            d0,
            d1,
            d2,
            d3,
            addr,
            offset,
            policy,
            ..
        } => {
            let _ = write!(
                out,
                "ld.global{}.v4.u32 {{%r{}, %r{}, %r{}, %r{}}}, ",
                policy.ptx_suffix(),
                d0.0,
                d1.0,
                d2.0,
                d3.0
            );
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::LdGlobalV2F32 {
            d0,
            d1,
            addr,
            offset,
            policy,
            ..
        } => {
            let _ = write!(
                out,
                "ld.global{}.v2.f32 {{%f{}, %f{}}}, ",
                policy.ptx_suffix(),
                d0.0,
                d1.0
            );
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::StGlobalS8 { addr, offset, val } => {
            out.push_str("st.global.s8 ");
            fmt_addr64(out, *addr, *offset);
            let _ = writeln!(out, ", %r{};", val.0);
        }
        PtxOp::StGlobalU32 { addr, offset, val } => {
            out.push_str("st.global.u32 ");
            fmt_addr64(out, *addr, *offset);
            let _ = writeln!(out, ", %r{};", val.0);
        }
        PtxOp::StGlobalF32 { addr, offset, val } => {
            out.push_str("st.global.f32 ");
            fmt_addr64(out, *addr, *offset);
            let _ = writeln!(out, ", %f{};", val.0);
        }
        PtxOp::StGlobalV2F32 {
            addr,
            offset,
            v0,
            v1,
        } => {
            out.push_str("st.global.v2.f32 ");
            fmt_addr64(out, *addr, *offset);
            let _ = writeln!(out, ", {{%f{}, %f{}}};", v0.0, v1.0);
        }
        PtxOp::LdSharedF32 {
            dst, addr, offset, ..
        } => {
            let _ = write!(out, "ld.shared.f32 %f{}, ", dst.0);
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::LdSharedU32 {
            dst, addr, offset, ..
        } => {
            let _ = write!(out, "ld.shared.u32 %r{}, ", dst.0);
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::StSharedF32 {
            addr, offset, val, ..
        } => {
            out.push_str("st.shared.f32 ");
            fmt_addr64(out, *addr, *offset);
            let _ = writeln!(out, ", %f{};", val.0);
        }
        PtxOp::StSharedU32 {
            addr, offset, val, ..
        } => {
            out.push_str("st.shared.u32 ");
            fmt_addr64(out, *addr, *offset);
            let _ = writeln!(out, ", %r{};", val.0);
        }
        PtxOp::StReleaseGpuU32 { addr, offset, val } => {
            out.push_str("st.release.gpu.global.u32 ");
            fmt_addr64(out, *addr, *offset);
            let _ = writeln!(out, ", %r{};", val.0);
        }
        PtxOp::LdAcquireGpuU32 { dst, addr, offset } => {
            let _ = write!(out, "ld.acquire.gpu.global.u32 %r{}, ", dst.0);
            fmt_addr64(out, *addr, *offset);
            out.push_str(";\n");
        }
        PtxOp::AtomAcqRelGpuAddU32 { dst, addr, val } => {
            let _ = writeln!(
                out,
                "atom.acq_rel.gpu.global.add.u32 %r{}, [%rd{}], %r{};",
                dst.0, addr.0, val.0
            );
        }
        PtxOp::AtomAddGlobalF32 { dst, addr, val } => {
            let _ = writeln!(
                out,
                "atom.global.add.f32 %f{}, [%rd{}], %f{};",
                dst.0, addr.0, val.0
            );
        }
        PtxOp::MembarGpu => {
            out.push_str("membar.gl;\n");
        }
        PtxOp::Label { .. }
        | PtxOp::BraPred { .. }
        | PtxOp::InnerLoopBegin
        | PtxOp::InnerLoopEnd
        | PtxOp::RingCreditReturnBegin
        | PtxOp::RingCreditReturnEnd => {}
    }
    Ok(())
}
