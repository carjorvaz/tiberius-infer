use core::fmt;

use crate::smem::SmemSym;

pub const PTX_VERSION_STR: &str = "8.8";
pub const PTX_TARGET_STR: &str = "sm_75";
pub const PTX_ADDRESS_SIZE: u32 = 64;
pub const SM75_SM_COUNT: u32 = 68;
pub const SM75_SMEM_CAP_BYTES: u32 = 17_920;
pub const SM75_MAX_THREADS_PER_CTA: u32 = 1024;
pub const SM75_MAX_LORA_RANK: u32 = 32;
pub const DEFAULT_MAX_PTX_BYTES: usize = 512 * 1024;
pub const BLOCK_Q8_1_BYTES: usize = 40;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxGenError {
    SmemLimitExceeded {
        requested: u32,
        cap: u32,
    },
    BroadcastWarHazard {
        symbol: String,
        read_epoch: u32,
        write_epoch: u32,
    },
    MappedHostNcForbidden {
        kernel: String,
    },
    HotLoopDivForbidden {
        kernel: String,
    },
    InvalidLoraRank {
        rank: u32,
        max_rank: u32,
    },
    InvalidLaunchBounds {
        max_threads: u32,
        min_ctas_per_sm: u32,
    },
    InvalidRecipe {
        reason: String,
    },
    InvalidSpec {
        reason: String,
    },
    MegakernelOrderingViolation {
        kernel: String,
        reason: String,
    },
    PtxSizeLimitExceeded {
        bytes: usize,
        max_bytes: usize,
    },
    InvalidSymbol {
        name: String,
    },
    DuplicateSymbol {
        name: String,
    },
    DuplicateKernel {
        name: String,
    },
    EmptyModule,
}

impl fmt::Display for PtxGenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SmemLimitExceeded { requested, cap } => {
                write!(f, "static smem {} bytes exceeds cap {} bytes", requested, cap)
            }
            Self::BroadcastWarHazard {
                symbol,
                read_epoch,
                write_epoch,
            } => {
                write!(
                    f,
                    "broadcast-WAR hazard on shared symbol {} (read_epoch={}, write_epoch={})",
                    symbol, read_epoch, write_epoch
                )
            }
            Self::MappedHostNcForbidden { kernel } => {
                write!(f, "kernel {} attempted ld.global.nc on mapped host pointer", kernel)
            }
            Self::HotLoopDivForbidden { kernel } => {
                write!(f, "kernel {} attempted div.rn.f32 inside inner loop", kernel)
            }
            Self::InvalidLoraRank { rank, max_rank } => {
                write!(f, "invalid lora rank {} (allowed 1..={})", rank, max_rank)
            }
            Self::InvalidLaunchBounds {
                max_threads,
                min_ctas_per_sm,
            } => {
                write!(
                    f,
                    "invalid launch bounds max_threads={} min_ctas_per_sm={}",
                    max_threads, min_ctas_per_sm
                )
            }
            Self::InvalidRecipe { reason } => write!(f, "invalid recipe: {}", reason),
            Self::InvalidSpec { reason } => write!(f, "invalid spec: {}", reason),
            Self::MegakernelOrderingViolation { kernel, reason } => {
                write!(f, "megakernel {} ordering violation: {}", kernel, reason)
            }
            Self::PtxSizeLimitExceeded { bytes, max_bytes } => {
                write!(f, "emitted PTX {} bytes exceeds limit {} bytes", bytes, max_bytes)
            }
            Self::InvalidSymbol { name } => write!(f, "invalid PTX symbol name: {}", name),
            Self::DuplicateSymbol { name } => write!(f, "duplicate PTX symbol name: {}", name),
            Self::DuplicateKernel { name } => write!(f, "duplicate PTX kernel name: {}", name),
            Self::EmptyModule => write!(f, "PTX module has no kernels"),
        }
    }
}

impl std::error::Error for PtxGenError {}

pub fn is_valid_ptx_ident(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    let b0 = bytes[0];
    let first_ok = b0.is_ascii_alphabetic() || b0 == b'_' || b0 == b'$';
    if !first_ok {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Reg16(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Reg32(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Reg64(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RegF32(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pred(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct UniformReg32(pub Reg32);

impl UniformReg32 {
    pub const fn reg(self) -> Reg32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct UniformReg64(pub Reg64);

impl UniformReg64 {
    pub const fn reg(self) -> Reg64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PtrKind {
    DeviceVram,
    MappedHost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LdCachePolicy {
    Nc,
    Ca,
    Cs,
    Cv,
}

impl LdCachePolicy {
    pub const fn ptx_suffix(self) -> &'static str {
        match self {
            Self::Nc => ".nc",
            Self::Ca => ".ca",
            Self::Cs => ".cs",
            Self::Cv => ".cv",
        }
    }

    pub const fn is_legal_for(self, ptr_kind: PtrKind) -> bool {
        !matches!((ptr_kind, self), (PtrKind::MappedHost, Self::Nc))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AddrSpace {
    Global,
    Shared,
    Param,
}

impl AddrSpace {
    pub const fn ptx_suffix(self) -> &'static str {
        match self {
            Self::Global => ".global",
            Self::Shared => ".shared",
            Self::Param => ".param",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemScope {
    Cta,
    Gpu,
    Sys,
}

impl MemScope {
    pub const fn ptx_suffix(self) -> &'static str {
        match self {
            Self::Cta => ".cta",
            Self::Gpu => ".gpu",
            Self::Sys => ".sys",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemOrder {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
}

impl MemOrder {
    pub const fn ptx_suffix(self) -> &'static str {
        match self {
            Self::Relaxed => ".relaxed",
            Self::Acquire => ".acquire",
            Self::Release => ".release",
            Self::AcqRel => ".acq_rel",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PtxType {
    Pred,
    B16,
    U16,
    F16,
    B32,
    U32,
    S32,
    F32,
    B64,
    U64,
    S64,
    S8,
    U8,
}

impl PtxType {
    pub const fn ptx_name(self) -> &'static str {
        match self {
            Self::Pred => ".pred",
            Self::B16 => ".b16",
            Self::U16 => ".u16",
            Self::F16 => ".f16",
            Self::B32 => ".b32",
            Self::U32 => ".u32",
            Self::S32 => ".s32",
            Self::F32 => ".f32",
            Self::B64 => ".b64",
            Self::U64 => ".u64",
            Self::S64 => ".s64",
            Self::S8 => ".s8",
            Self::U8 => ".u8",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub const fn ptx_name(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ShflMode {
    Idx,
    Bfly,
    Down,
    Up,
}

impl ShflMode {
    pub const fn ptx_name(self) -> &'static str {
        match self {
            Self::Idx => "idx",
            Self::Bfly => "bfly",
            Self::Down => "down",
            Self::Up => "up",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SpecialReg {
    TidX,
    TidY,
    NtidX,
    CtaidX,
    CtaidY,
    NctaidX,
    NctaidY,
    LaneId,
}

impl SpecialReg {
    pub const fn ptx_name(self) -> &'static str {
        match self {
            Self::TidX => "%tid.x",
            Self::TidY => "%tid.y",
            Self::NtidX => "%ntid.x",
            Self::CtaidX => "%ctaid.x",
            Self::CtaidY => "%ctaid.y",
            Self::NctaidX => "%nctaid.x",
            Self::NctaidY => "%nctaid.y",
            Self::LaneId => "%laneid",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxParam {
    pub name: String,
    pub ty: PtxType,
}

impl PtxParam {
    pub fn u64(name: &str) -> Self {
        Self {
            name: name.to_string(),
            ty: PtxType::U64,
        }
    }

    pub fn u32(name: &str) -> Self {
        Self {
            name: name.to_string(),
            ty: PtxType::U32,
        }
    }

    pub fn f32(name: &str) -> Self {
        Self {
            name: name.to_string(),
            ty: PtxType::F32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchBounds {
    pub max_threads: u32,
    pub min_ctas_per_sm: u32,
    pub exact_threads: bool,
    pub prefer_max_l1: bool,
}

impl LaunchBounds {
    pub fn new(max_threads: u32, min_ctas_per_sm: u32) -> Result<Self, PtxGenError> {
        if max_threads == 0
            || max_threads > SM75_MAX_THREADS_PER_CTA
            || (max_threads & 31) != 0
            || min_ctas_per_sm == 0
            || min_ctas_per_sm > 16
            || max_threads.saturating_mul(min_ctas_per_sm) > 1024
        {
            return Err(PtxGenError::InvalidLaunchBounds {
                max_threads,
                min_ctas_per_sm,
            });
        }
        Ok(Self {
            max_threads,
            min_ctas_per_sm,
            exact_threads: false,
            prefer_max_l1: false,
        })
    }

    pub const fn with_exact_threads(mut self, exact: bool) -> Self {
        self.exact_threads = exact;
        self
    }

    pub const fn with_prefer_max_l1(mut self, prefer: bool) -> Self {
        self.prefer_max_l1 = prefer;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PredGuard {
    pub pred: Pred,
    pub negate: bool,
}

impl PredGuard {
    pub const fn if_true(pred: Pred) -> Self {
        Self {
            pred,
            negate: false,
        }
    }

    pub const fn if_false(pred: Pred) -> Self {
        Self { pred, negate: true }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxOp {
    LdParamU64 {
        dst: Reg64,
        param: String,
    },
    LdParamU32 {
        dst: Reg32,
        param: String,
    },
    LdParamF32 {
        dst: RegF32,
        param: String,
    },
    MovSpecial {
        dst: Reg32,
        sreg: SpecialReg,
    },
    MovU32Imm {
        dst: Reg32,
        imm: u32,
    },
    MovU64Imm {
        dst: Reg64,
        imm: u64,
    },
    MovF32Imm {
        dst: RegF32,
        imm_bits: u32,
    },
    MovU32 {
        dst: Reg32,
        src: Reg32,
    },
    MovU64 {
        dst: Reg64,
        src: Reg64,
    },
    MovF32 {
        dst: RegF32,
        src: RegF32,
    },
    UnpackB32ToB16 {
        lo: Reg16,
        hi: Reg16,
        src: Reg32,
    },
    PackB16ToB32 {
        dst: Reg32,
        lo: Reg16,
        hi: Reg16,
    },
    UnpackB64ToB32 {
        lo: Reg32,
        hi: Reg32,
        src: Reg64,
    },
    PackB32ToB64 {
        dst: Reg64,
        lo: Reg32,
        hi: Reg32,
    },
    MovB32FromF32 {
        dst: Reg32,
        src: RegF32,
    },
    MovF32FromB32 {
        dst: RegF32,
        src: Reg32,
    },
    MovSmemAddr {
        dst: Reg64,
        sym: SmemSym,
    },
    CvtU64FromU32 {
        dst: Reg64,
        src: Reg32,
    },
    CvtS64FromS32 {
        dst: Reg64,
        src: Reg32,
    },
    CvtF32FromF16 {
        dst: RegF32,
        src: Reg16,
    },
    CvtF32FromS32 {
        dst: RegF32,
        src: Reg32,
    },
    CvtF32FromU32 {
        dst: RegF32,
        src: Reg32,
    },
    CvtS32RniFromF32 {
        dst: Reg32,
        src: RegF32,
    },
    AddS32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    AddU32Imm {
        dst: Reg32,
        a: Reg32,
        imm: i32,
    },
    SubS32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    MulLoS32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    MulLoU32Imm {
        dst: Reg32,
        a: Reg32,
        imm: u32,
    },
    MadLoS32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
        c: Reg32,
    },
    DivU32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    RemU32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    MulWideU32 {
        dst: Reg64,
        a: Reg32,
        b: Reg32,
    },
    MulWideU32Imm {
        dst: Reg64,
        a: Reg32,
        imm: u32,
    },
    MadWideU32 {
        dst: Reg64,
        a: Reg32,
        b: Reg32,
        c: Reg64,
    },
    MadWideU32Imm {
        dst: Reg64,
        a: Reg32,
        imm: u32,
        c: Reg64,
    },
    AddU64 {
        dst: Reg64,
        a: Reg64,
        b: Reg64,
    },
    AddU64Imm {
        dst: Reg64,
        a: Reg64,
        imm: u64,
    },
    AndB32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    AndB32Imm {
        dst: Reg32,
        a: Reg32,
        imm: u32,
    },
    OrB32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    XorB32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    ShlB32 {
        dst: Reg32,
        a: Reg32,
        shift: Reg32,
    },
    ShlB32Imm {
        dst: Reg32,
        a: Reg32,
        shift: u32,
    },
    ShrU32 {
        dst: Reg32,
        a: Reg32,
        shift: Reg32,
    },
    ShrU32Imm {
        dst: Reg32,
        a: Reg32,
        shift: u32,
    },
    ShrS32Imm {
        dst: Reg32,
        a: Reg32,
        shift: u32,
    },
    MinS32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    MaxS32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
    },
    MinS32Imm {
        dst: Reg32,
        a: Reg32,
        imm: i32,
    },
    MaxS32Imm {
        dst: Reg32,
        a: Reg32,
        imm: i32,
    },
    SelpB32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
        pred: Pred,
    },
    SelpB64 {
        dst: Reg64,
        a: Reg64,
        b: Reg64,
        pred: Pred,
    },
    Lop3B32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
        c: Reg32,
        imm8: u8,
    },
    PrmtB32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
        sel: Reg32,
    },
    PrmtB32Imm {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
        sel: u32,
    },
    Dp4aU32S32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
        c: Reg32,
    },
    Dp4aS32S32 {
        dst: Reg32,
        a: Reg32,
        b: Reg32,
        c: Reg32,
    },
    MmaSyncM8n8k16S32S8 {
        d0: Reg32,
        d1: Reg32,
        a0: Reg32,
        b0: Reg32,
        c0: Reg32,
        c1: Reg32,
    },
    AddF32 {
        dst: RegF32,
        a: RegF32,
        b: RegF32,
    },
    SubF32 {
        dst: RegF32,
        a: RegF32,
        b: RegF32,
    },
    MulF32 {
        dst: RegF32,
        a: RegF32,
        b: RegF32,
    },
    FmaRnF32 {
        dst: RegF32,
        a: RegF32,
        b: RegF32,
        c: RegF32,
    },
    NegF32 {
        dst: RegF32,
        src: RegF32,
    },
    AbsF32 {
        dst: RegF32,
        src: RegF32,
    },
    MinF32 {
        dst: RegF32,
        a: RegF32,
        b: RegF32,
    },
    MaxF32 {
        dst: RegF32,
        a: RegF32,
        b: RegF32,
    },
    SelpF32 {
        dst: RegF32,
        a: RegF32,
        b: RegF32,
        pred: Pred,
    },
    RcpApproxFtzF32 {
        dst: RegF32,
        src: RegF32,
    },
    RsqrtApproxFtzF32 {
        dst: RegF32,
        src: RegF32,
    },
    Ex2ApproxFtzF32 {
        dst: RegF32,
        src: RegF32,
    },
    TanhApproxF32 {
        dst: RegF32,
        src: RegF32,
    },
    DivRnF32 {
        dst: RegF32,
        a: RegF32,
        b: RegF32,
    },
    SetpS32 {
        dst: Pred,
        cmp: CmpOp,
        a: Reg32,
        b: Reg32,
    },
    SetpU32 {
        dst: Pred,
        cmp: CmpOp,
        a: Reg32,
        b: Reg32,
    },
    SetpU64Imm {
        dst: Pred,
        cmp: CmpOp,
        a: Reg64,
        imm: u64,
    },
    SetpF32 {
        dst: Pred,
        cmp: CmpOp,
        a: RegF32,
        b: RegF32,
    },
    SetpS32Imm {
        dst: Pred,
        cmp: CmpOp,
        a: Reg32,
        imm: i32,
    },
    SetpF32Imm {
        dst: Pred,
        cmp: CmpOp,
        a: RegF32,
        imm_bits: u32,
    },
    AndPred {
        dst: Pred,
        a: Pred,
        b: Pred,
    },
    OrPred {
        dst: Pred,
        a: Pred,
        b: Pred,
    },
    NotPred {
        dst: Pred,
        src: Pred,
    },
    Label {
        name: String,
    },
    Bra {
        target: String,
    },
    BraPred {
        guard: PredGuard,
        target: String,
    },
    Ret,
    ShflSyncB32 {
        dst: Reg32,
        src: Reg32,
        lane_or_offset: u32,
        clamp: u32,
        mode: ShflMode,
        mask: u32,
    },
    BarSync {
        barrier_id: u32,
    },
    BarWarpSync {
        mask: u32,
    },
    LdGlobalU8 {
        dst: Reg32,
        addr: Reg64,
        offset: i32,
        ptr_kind: PtrKind,
        policy: LdCachePolicy,
    },
    LdGlobalU16 {
        dst: Reg16,
        addr: Reg64,
        offset: i32,
        ptr_kind: PtrKind,
        policy: LdCachePolicy,
    },
    LdGlobalU32 {
        dst: Reg32,
        addr: Reg64,
        offset: i32,
        ptr_kind: PtrKind,
        policy: LdCachePolicy,
    },
    LdGlobalU64 {
        dst: Reg64,
        addr: Reg64,
        offset: i32,
        ptr_kind: PtrKind,
        policy: LdCachePolicy,
    },
    LdGlobalF32 {
        dst: RegF32,
        addr: Reg64,
        offset: i32,
        ptr_kind: PtrKind,
        policy: LdCachePolicy,
    },
    LdGlobalV2U32 {
        d0: Reg32,
        d1: Reg32,
        addr: Reg64,
        offset: i32,
        ptr_kind: PtrKind,
        policy: LdCachePolicy,
    },
    LdGlobalV4U32 {
        d0: Reg32,
        d1: Reg32,
        d2: Reg32,
        d3: Reg32,
        addr: Reg64,
        offset: i32,
        ptr_kind: PtrKind,
        policy: LdCachePolicy,
    },
    LdGlobalV2F32 {
        d0: RegF32,
        d1: RegF32,
        addr: Reg64,
        offset: i32,
        ptr_kind: PtrKind,
        policy: LdCachePolicy,
    },
    StGlobalS8 {
        addr: Reg64,
        offset: i32,
        val: Reg32,
    },
    StGlobalU32 {
        addr: Reg64,
        offset: i32,
        val: Reg32,
    },
    StGlobalF32 {
        addr: Reg64,
        offset: i32,
        val: RegF32,
    },
    StGlobalV2F32 {
        addr: Reg64,
        offset: i32,
        v0: RegF32,
        v1: RegF32,
    },
    LdSharedF32 {
        dst: RegF32,
        sym: SmemSym,
        addr: Reg64,
        offset: i32,
    },
    LdSharedU32 {
        dst: Reg32,
        sym: SmemSym,
        addr: Reg64,
        offset: i32,
    },
    StSharedF32 {
        sym: SmemSym,
        addr: Reg64,
        offset: i32,
        val: RegF32,
    },
    StSharedU32 {
        sym: SmemSym,
        addr: Reg64,
        offset: i32,
        val: Reg32,
    },
    StReleaseGpuU32 {
        addr: Reg64,
        offset: i32,
        val: Reg32,
    },
    LdAcquireGpuU32 {
        dst: Reg32,
        addr: Reg64,
        offset: i32,
    },
    AtomAcqRelGpuAddU32 {
        dst: Reg32,
        addr: Reg64,
        val: Reg32,
    },
    AtomAddGlobalF32 {
        dst: RegF32,
        addr: Reg64,
        val: RegF32,
    },
    MembarGpu,
    InnerLoopBegin,
    InnerLoopEnd,
    RingCreditReturnBegin,
    RingCreditReturnEnd,
}
