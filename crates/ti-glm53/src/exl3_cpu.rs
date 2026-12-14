use ti_format::safetensors::SafetensorsDtype;

use crate::exl3_loader::{Exlr8V4UnitBinding, Glm53MatrixView, TrellisCodebook};
pub use crate::exl3_loader::Exlr8UnitLayout;
use crate::exl3_math::{
    apply_fwht128_svh_scalar, apply_lowrank_residual_bf16_scalar, apply_suh_fwht128_scalar,
    decode_codebook_f32, decode_pair_codebook_f32, decode_safetensors_vec_f32, f16_bits_to_f32,
    fwht128_inplace_scalar, read_trellis_pair_state_u20_unchecked_len,
    read_trellis_state_u16_unchecked_len, swizzle_band_count, swizzled_band_slice,
    trellis_tile_bytes, validate_trellis_matrix_shape, E4M3_TO_F32, E8M0_TO_F32, EXL3_HADAMARD_DIM,
    EXL3_SWIZZLE_TILES_PER_BAND, EXL3_TILE_DIM, FP8_BLOCK128_DIM, INT8_G64_GROUP,
    MXFP8_GROUP_SIZE, TENSOR_CORE_PERM,
};
use crate::quants::silu_f32;

pub const EXL3_CPU_MAX_BATCH: usize = 4;
pub const EXL3_UNIT128_MAX_BATCH: usize = 32;
pub const EXL3_PREFILL_DEFAULT_PANEL: usize = 256;
pub const DAX_PREFETCH_STRIDE_BYTES: usize = 64;
const EXL3_I16_MIN_BATCH: usize = 12;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Exlr8PrefetchHint {
    #[default]
    T0Burst,
    T0Paced,
    TwoLevel,
    Off,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Unit128CpuBenchResult {
    pub m1_gb_s: f64,
    pub m2_gb_s: f64,
    pub m3_gb_s: f64,
    pub m16_gb_s: f64,
    pub m32_gb_s: f64,
}

#[derive(Clone, Debug)]
pub struct Unit128BatchScratch {
    pub x_rot_gate: Vec<f32>,
    pub x_rot_up: Vec<f32>,
    pub act: Vec<f32>,
    pub down_rot: Vec<f32>,
    pub down_z: Vec<f32>,
}

impl Unit128BatchScratch {
    pub fn new(hidden_dim: usize, inter_dim: usize, max_batch: usize) -> Self {
        let b = max_batch.clamp(1, EXL3_UNIT128_MAX_BATCH);
        Self {
            x_rot_gate: vec![0.0f32; b.saturating_mul(hidden_dim)],
            x_rot_up: vec![0.0f32; b.saturating_mul(hidden_dim)],
            act: vec![0.0f32; b.saturating_mul(inter_dim)],
            down_rot: vec![0.0f32; b.saturating_mul(inter_dim)],
            down_z: vec![0.0f32; b.saturating_mul(hidden_dim)],
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.x_rot_gate.capacity()
            + self.x_rot_up.capacity()
            + self.act.capacity()
            + self.down_rot.capacity()
            + self.down_z.capacity())
            * 4
    }
}

#[derive(Clone, Debug)]
pub struct Unit128PrefillScratch {
    max_panel: usize,
    hidden_dim: usize,
    x_gate_i16: Vec<i16>,
    x_up_i16: Vec<i16>,
    x_gate_scales: Vec<f32>,
    x_up_scales: Vec<f32>,
    g_blk: Vec<f32>,
    u_blk: Vec<f32>,
    down_i16: Vec<i16>,
    down_scales: Vec<f32>,
}

impl Unit128PrefillScratch {
    pub fn new(hidden_dim: usize, max_panel: usize) -> Self {
        let p = max_panel.max(EXL3_UNIT128_MAX_BATCH);
        let h = hidden_dim.max(EXL3_HADAMARD_DIM);
        let max_subblks_in = h.div_ceil(32);
        Self {
            max_panel: p,
            hidden_dim: h,
            x_gate_i16: vec![0i16; p.saturating_mul(h)],
            x_up_i16: vec![0i16; p.saturating_mul(h)],
            x_gate_scales: vec![0.0f32; max_subblks_in.saturating_mul(p)],
            x_up_scales: vec![0.0f32; max_subblks_in.saturating_mul(p)],
            g_blk: vec![0.0f32; p.saturating_mul(EXL3_HADAMARD_DIM)],
            u_blk: vec![0.0f32; p.saturating_mul(EXL3_HADAMARD_DIM)],
            down_i16: vec![0i16; p.saturating_mul(EXL3_HADAMARD_DIM)],
            down_scales: vec![0.0f32; 4usize.saturating_mul(p)],
        }
    }

    pub fn max_panel(&self) -> usize {
        self.max_panel
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.x_gate_i16.capacity() + self.x_up_i16.capacity() + self.down_i16.capacity()) * 2
            + (self.x_gate_scales.capacity()
                + self.x_up_scales.capacity()
                + self.g_blk.capacity()
                + self.u_blk.capacity()
                + self.down_scales.capacity())
                * 4
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Exlr8UnitSlice<'a> {
    pub bytes: &'a [u8],
    pub bits: u8,
    pub codebook: TrellisCodebook,
}

impl<'a> From<Exlr8V4UnitBinding<'a>> for Exlr8UnitSlice<'a> {
    #[inline]
    fn from(b: Exlr8V4UnitBinding<'a>) -> Self {
        Self {
            bytes: b.bytes,
            bits: b.bits,
            codebook: b.codebook,
        }
    }
}

#[inline]
pub fn prefetch_dax_bytes(bytes: &[u8]) {
    prefetch_dax_range(bytes, bytes.len());
}

#[inline]
pub fn prefetch_dax_range(bytes: &[u8], max_bytes: usize) {
    let limit = bytes.len().min(max_bytes);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let ptr = bytes.as_ptr();
        let mut off = 0usize;
        while off < limit {
            // SAFETY: off < limit <= bytes.len() keeps ptr.add(off) within the live slice; _mm_prefetch is a non-faulting hint.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(off) as *const i8);
            }
            off += DAX_PREFETCH_STRIDE_BYTES;
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (bytes, limit);
    }
}

#[inline]
pub fn has_exl3_avx512() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        ti_moe::isa::has_cascadelake_vnni()
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

#[inline]
pub fn exl3_cpu_isa_label() -> &'static str {
    if has_exl3_avx512() {
        "avx512f+bw+dq+vl+vnni+f16c (0 VBMI)"
    } else {
        "scalar-portable"
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512 {
    use core::arch::x86_64::*;

    use ti_cpu::avx512_sk::dpbusd_epi32;

    use crate::exl3_loader::TrellisCodebook;
    use crate::exl3_math::{
        f16_bits_to_f32, read_trellis_pair_state_u20_const, read_trellis_state_u16_const,
        E4M3_TO_F32, E8M0_TO_F32, EXL3_FWHT128_INV_SQRT, EXL3_HADAMARD_DIM, EXL3_MCG_MASK,
        EXL3_MCG_MULT, EXL3_MCG_XOR, EXL3_MUL1_A_F16, EXL3_MUL1_B_F16, EXL3_MUL1_MULT,
        EXL3_PMCGX_MULT2, EXL3_PMUL1X_MULT1, EXL3_PMUL1X_MULT2, EXL3_THREE_INST_ADD,
        EXL3_THREE_INST_MULT, FP8_BLOCK128_DIM, INT8_G64_GROUP, MXFP8_GROUP_SIZE,
    };

    use super::{Exlr8PrefetchHint, EXL3_I16_MIN_BATCH, EXL3_UNIT128_MAX_BATCH};

    const EXL3_I16_QMAX_F32: f32 = 32_766.0f32;
    const EXL3_I16_INV_QMAX_SCALE: f32 = 1.0f32 / (EXL3_I16_QMAX_F32 * 512.0f32);

    #[repr(align(64))]
    struct AlignedBuf<const N: usize>([f32; N]);

    #[repr(align(64))]
    struct AlignedBufI16<const N: usize>([i16; N]);

    const MUL1_A_F32: f32 = f16_bits_to_f32(EXL3_MUL1_A_F16);
    const MUL1_B_FOLD_F32: f32 = 1024.0f32 * MUL1_A_F32 + f16_bits_to_f32(EXL3_MUL1_B_F16);
    const MUL1_B_509_F32: f32 = MUL1_B_FOLD_F32 + 509.0f32 * MUL1_A_F32;
    const MUL1_B_EXACT_F32: f32 = -510.0f32 * MUL1_A_F32;
    const GEN_E4M3_SUB_THRESH_F32: f32 = 0.015_625f32;
    const MUL1_E4M3_SUB_LUT: [f32; 16] = [
        -0.007_812_5,
        -0.001_953_125,
        0.005_859_375,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];

    const CB_MUL1_E4M3: u8 = 0;
    const CB_MUL1_F16: u8 = 1;
    const CB_MUL1_F16_EXACT: u8 = 2;
    const CB_MCG: u8 = 3;
    const CB_MCG_E4M3: u8 = 4;
    const CB_THREE_INST: u8 = 5;
    const CB_PMUL1X: u8 = 6;
    const CB_PMUL1X_F16: u8 = 7;
    const CB_PMCGX: u8 = 8;
    const CB_PMCGX_F16: u8 = 9;
    const CB_DYN: u8 = 255;

    #[inline(always)]
    const fn is_pair_cb_const<const CB: u8>(dyn_cb: TrellisCodebook) -> bool {
        match CB {
            CB_MUL1_E4M3
            | CB_MUL1_F16
            | CB_MUL1_F16_EXACT
            | CB_MCG
            | CB_MCG_E4M3
            | CB_THREE_INST => false,
            CB_PMUL1X | CB_PMUL1X_F16 | CB_PMCGX | CB_PMCGX_F16 => true,
            _ => dyn_cb.is_pair(),
        }
    }

    struct SingleUnpackPlan {
        q0_w0: [[i32; 16]; 8],
        q0_w1: [[i32; 16]; 8],
        q0_sll: [[i32; 16]; 8],
        q0_srl: [[i32; 16]; 8],
        q1_w0: [[i32; 16]; 8],
        q1_w1: [[i32; 16]; 8],
        q1_sll: [[i32; 16]; 8],
        q1_srl: [[i32; 16]; 8],
    }

    struct PairUnpackPlan {
        w0: [[i32; 16]; 8],
        w1: [[i32; 16]; 8],
        sll: [[i32; 16]; 8],
        srl: [[i32; 16]; 8],
    }

    const fn build_single_unpack_plan<const BITS: u8>() -> SingleUnpackPlan {
        let b = BITS as usize;
        let total_bits = 256 * b;
        let n_u32 = 8 * b;
        let mut plan = SingleUnpackPlan {
            q0_w0: [[0; 16]; 8],
            q0_w1: [[0; 16]; 8],
            q0_sll: [[0; 16]; 8],
            q0_srl: [[0; 16]; 8],
            q1_w0: [[0; 16]; 8],
            q1_w1: [[0; 16]; 8],
            q1_sll: [[0; 16]; 8],
            q1_srl: [[0; 16]; 8],
        };
        let mut g = 0usize;
        while g < 8 {
            let base = g * 32;
            let mut u = 0usize;
            while u < 4 {
                let mut r = 0usize;
                while r < 4 {
                    let dst = u * 4 + r;
                    let idx0 = base + u * 8 + r;
                    let end0 = b * (idx0 + 1);
                    let start0 = if end0 >= 16 {
                        end0 - 16
                    } else {
                        total_bits + end0 - 16
                    };
                    let w0_0 = start0 >> 5;
                    let w1_0 = if w0_0 + 1 == n_u32 { 0 } else { w0_0 + 1 };
                    let off0 = start0 & 31;
                    if off0 <= 16 {
                        plan.q0_w0[g][dst] = 0;
                        plan.q0_sll[g][dst] = 32;
                        plan.q0_w1[g][dst] = w0_0 as i32;
                        plan.q0_srl[g][dst] = (16 - off0) as i32;
                    } else {
                        plan.q0_w0[g][dst] = w0_0 as i32;
                        plan.q0_sll[g][dst] = (off0 - 16) as i32;
                        plan.q0_w1[g][dst] = w1_0 as i32;
                        plan.q0_srl[g][dst] = (48 - off0) as i32;
                    }

                    let idx1 = base + u * 8 + 4 + r;
                    let end1 = b * (idx1 + 1);
                    let start1 = if end1 >= 16 {
                        end1 - 16
                    } else {
                        total_bits + end1 - 16
                    };
                    let w0_1 = start1 >> 5;
                    let w1_1 = if w0_1 + 1 == n_u32 { 0 } else { w0_1 + 1 };
                    let off1 = start1 & 31;
                    if off1 <= 16 {
                        plan.q1_w0[g][dst] = 0;
                        plan.q1_sll[g][dst] = 32;
                        plan.q1_w1[g][dst] = w0_1 as i32;
                        plan.q1_srl[g][dst] = (16 - off1) as i32;
                    } else {
                        plan.q1_w0[g][dst] = w0_1 as i32;
                        plan.q1_sll[g][dst] = (off1 - 16) as i32;
                        plan.q1_w1[g][dst] = w1_1 as i32;
                        plan.q1_srl[g][dst] = (48 - off1) as i32;
                    }
                    r += 1;
                }
                u += 1;
            }
            g += 1;
        }
        plan
    }

    const fn build_pair_unpack_plan<const BITS: u8>() -> PairUnpackPlan {
        let hb = (BITS as usize) * 2;
        let total_bits = 128 * hb;
        let n_u32 = 4 * hb;
        let mut plan = PairUnpackPlan {
            w0: [[0; 16]; 8],
            w1: [[0; 16]; 8],
            sll: [[0; 16]; 8],
            srl: [[0; 16]; 8],
        };
        let mut g = 0usize;
        while g < 8 {
            let p_base = g * 16;
            let mut u = 0usize;
            while u < 4 {
                let pb = p_base + u * 4;
                let pairs: [(usize, usize); 4] = [
                    (u * 2, pb),
                    (u * 2 + 1, pb + 1),
                    (8 + u * 2, pb + 2),
                    (8 + u * 2 + 1, pb + 3),
                ];
                let mut k = 0usize;
                while k < 4 {
                    let (dst, pidx) = pairs[k];
                    let end = hb * (pidx + 1);
                    let start = if end >= 20 {
                        end - 20
                    } else {
                        total_bits + end - 20
                    };
                    let w0 = start >> 5;
                    let w1 = if w0 + 1 == n_u32 { 0 } else { w0 + 1 };
                    let off = start & 31;
                    if off <= 12 {
                        plan.w0[g][dst] = 0;
                        plan.sll[g][dst] = 32;
                        plan.w1[g][dst] = w0 as i32;
                        plan.srl[g][dst] = (12 - off) as i32;
                    } else {
                        plan.w0[g][dst] = w0 as i32;
                        plan.sll[g][dst] = (off - 12) as i32;
                        plan.w1[g][dst] = w1 as i32;
                        plan.srl[g][dst] = (44 - off) as i32;
                    }
                    k += 1;
                }
                u += 1;
            }
            g += 1;
        }
        plan
    }

    const fn build_k4_single_idx(prev: bool) -> [[i32; 16]; 8] {
        let mut out = [[0i32; 16]; 8];
        let mut g = 0usize;
        while g < 8 {
            let mut u = 0usize;
            while u < 4 {
                let w = if prev {
                    ((4 * g + u + 31) & 31) as i32
                } else {
                    (4 * g + u) as i32
                };
                out[g][u * 4] = w;
                out[g][u * 4 + 1] = w;
                out[g][u * 4 + 2] = w;
                out[g][u * 4 + 3] = w;
                u += 1;
            }
            g += 1;
        }
        out
    }

    const fn build_k4_pair_idx(prev: bool) -> [[i32; 16]; 8] {
        let mut out = [[0i32; 16]; 8];
        let mut g = 0usize;
        while g < 8 {
            let mut u = 0usize;
            while u < 4 {
                if prev {
                    let p = ((4 * g + u + 31) & 31) as i32;
                    out[g][u * 2] = p;
                    out[g][u * 2 + 1] = p;
                } else {
                    let c = (4 * g + u) as i32;
                    out[g][u * 2] = c;
                    out[g][u * 2 + 1] = c;
                    out[g][8 + u * 2] = c;
                    out[g][8 + u * 2 + 1] = c;
                }
                u += 1;
            }
            g += 1;
        }
        out
    }

    static SINGLE_PLAN_K2: SingleUnpackPlan = build_single_unpack_plan::<2>();
    static SINGLE_PLAN_K3: SingleUnpackPlan = build_single_unpack_plan::<3>();
    static PAIR_PLAN_K2: PairUnpackPlan = build_pair_unpack_plan::<2>();
    static PAIR_PLAN_K3: PairUnpackPlan = build_pair_unpack_plan::<3>();
    static K4_SINGLE_PREV_IDX: [[i32; 16]; 8] = build_k4_single_idx(true);
    static K4_SINGLE_CURR_IDX: [[i32; 16]; 8] = build_k4_single_idx(false);
    static K4_PAIR_PREV_IDX: [[i32; 16]; 8] = build_k4_pair_idx(true);
    static K4_PAIR_CURR_IDX: [[i32; 16]; 8] = build_k4_pair_idx(false);

    const K4_SINGLE_Q0_SLL: [i32; 16] = [4, 8, 12, 16, 4, 8, 12, 16, 4, 8, 12, 16, 4, 8, 12, 16];
    const K4_SINGLE_Q0_SRL: [i32; 16] =
        [28, 24, 20, 16, 28, 24, 20, 16, 28, 24, 20, 16, 28, 24, 20, 16];
    const K4_SINGLE_Q1_SRL: [i32; 16] = [12, 8, 4, 0, 12, 8, 4, 0, 12, 8, 4, 0, 12, 8, 4, 0];
    const K4_PAIR_SLL: [i32; 16] = [8, 16, 8, 16, 8, 16, 8, 16, 20, 20, 20, 20, 20, 20, 20, 20];
    const K4_PAIR_SRL: [i32; 16] = [24, 16, 24, 16, 24, 16, 24, 16, 8, 0, 8, 0, 8, 0, 8, 0];

    const X_PERM_IDX: [i32; 16] = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15];
    const X_PERM_K4_IDX: [i32; 16] = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15];
    const X_PERM_K23_IDX: [i32; 16] = [0, 4, 1, 5, 8, 12, 9, 13, 2, 6, 3, 7, 10, 14, 11, 15];
    const PERM_4X4_TRANSPOSE: [i32; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
    const PERM_K4_HALF0: [i32; 16] = [0, 4, 8, 12, 0, 0, 0, 0, 1, 5, 9, 13, 0, 0, 0, 0];
    const PERM_K4_HALF1: [i32; 16] = [0, 0, 0, 0, 0, 4, 8, 12, 0, 0, 0, 0, 1, 5, 9, 13];
    const PERM_2X8_UNSHUFFLE: [i32; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];
    const K3_IDX_A: [i32; 16] = [23, 0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21];
    const K3_IDX_B: [i32; 16] = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22];
    const K3_IDX_C: [i32; 16] = [1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23];
    const PAIR_INTERLEAVE_LO: [i32; 16] =
        [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
    const PAIR_INTERLEAVE_HI: [i32; 16] =
        [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];
    const FWHT_PERM_1: [i32; 16] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];
    const FWHT_PERM_2: [i32; 16] = [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13];
    const FWHT_PERM_4: [i32; 16] = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11];
    const FWHT_PERM_8: [i32; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7];

    const FWHT_SIGN_1: [u32; 16] = [
        0, 0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000, 0,
        0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000,
    ];
    const FWHT_SIGN_2: [u32; 16] = [
        0, 0, 0x8000_0000, 0x8000_0000, 0, 0, 0x8000_0000, 0x8000_0000, 0, 0, 0x8000_0000,
        0x8000_0000, 0, 0, 0x8000_0000, 0x8000_0000,
    ];
    const FWHT_SIGN_4: [u32; 16] = [
        0, 0, 0, 0, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0, 0, 0, 0, 0x8000_0000,
        0x8000_0000, 0x8000_0000, 0x8000_0000,
    ];
    const FWHT_SIGN_8: [u32; 16] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000,
        0x8000_0000, 0x8000_0000, 0x8000_0000,
    ];

    #[target_feature(enable = "avx512f,avx512vnni")]
    #[inline]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F and AVX-512 VNNI support for vpdpwssd.
    unsafe fn dpwssd_epi32(mut acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Caller guarantees AVX-512F and AVX-512 VNNI support on target CPU.
        unsafe {
            core::arch::asm!(
                "vpdpwssd {acc}, {a}, {b}",
                acc = inout(zmm_reg) acc,
                a = in(zmm_reg) a,
                b = in(zmm_reg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        acc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F support and d = t - 509 with t in 0..=1020 and vf = d * A + B_509.
    unsafe fn mul1_e4m3_round_from_d_vf(d: __m512i, vf: __m512) -> __m512 {
        let u = _mm512_castps_si512(vf);
        let m_odd = _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x0010_0000));
        let u_r = _mm512_add_epi32(u, _mm512_set1_epi32(0x0007_efff));
        let u_r = _mm512_mask_add_epi32(u_r, m_odd, u, _mm512_set1_epi32(0x0008_1000));
        let n = _mm512_castsi512_ps(_mm512_and_si512(
            u_r,
            _mm512_set1_epi32(0xfff0_0000u32 as i32),
        ));
        let m_sub = _mm512_cmple_epu32_mask(d, _mm512_set1_epi32(2));
        // SAFETY: MUL1_E4M3_SUB_LUT has 16 f32 lanes (64 bytes).
        let sub_lut = unsafe { _mm512_loadu_ps(MUL1_E4M3_SUB_LUT.as_ptr()) };
        _mm512_mask_permutexvar_ps(n, m_sub, d, sub_lut)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F/DQ support and |vf| < 448.0.
    unsafe fn gen_e4m3_round_from_f32(vf: __m512) -> __m512 {
        let u = _mm512_castps_si512(vf);
        let m_odd = _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x0010_0000));
        let u_r = _mm512_add_epi32(u, _mm512_set1_epi32(0x0007_efff));
        let u_r = _mm512_mask_add_epi32(u_r, m_odd, u, _mm512_set1_epi32(0x0008_1000));
        let n = _mm512_castsi512_ps(_mm512_and_si512(
            u_r,
            _mm512_set1_epi32(0xfff0_0000u32 as i32),
        ));
        let m_sub = _mm512_cmp_ps_mask(
            _mm512_andnot_ps(_mm512_set1_ps(-0.0f32), vf),
            _mm512_set1_ps(GEN_E4M3_SUB_THRESH_F32),
            _CMP_LT_OQ,
        );
        _mm512_mask_blend_ps(m_sub, n, _mm512_roundscale_ps::<0x98>(vf))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F/DQ support and |vf0|, |vf1| < 448.0.
    unsafe fn e4m3_round_pair_from_f32(vf0: __m512, vf1: __m512) -> (__m512, __m512) {
        // SAFETY: Caller guarantees AVX-512F/DQ support and |vf0|, |vf1| < 448.0.
        unsafe { (gen_e4m3_round_from_f32(vf0), gen_e4m3_round_from_f32(vf1)) }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and tile_ptr points to at least 32 * BITS readable bytes.
    unsafe fn load_tile_z0_z1<const BITS: u8>(tile_ptr: *const u8) -> (__m512i, __m512i) {
        if BITS == 4 {
            // SAFETY: tile_ptr has 128 readable bytes for BITS=4.
            unsafe {
                (
                    _mm512_loadu_si512(tile_ptr as *const __m512i),
                    _mm512_loadu_si512(tile_ptr.add(64) as *const __m512i),
                )
            }
        } else if BITS == 3 {
            // SAFETY: tile_ptr has 96 readable bytes for BITS=3 (64 + 32 exact); K3 plans only read words 0..24.
            unsafe {
                let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
                let y1 = _mm256_loadu_si256(tile_ptr.add(64) as *const __m256i);
                (z0, _mm512_castsi256_si512(y1))
            }
        } else if BITS == 2 {
            // SAFETY: tile_ptr has 64 readable bytes for BITS=2.
            let z0 = unsafe { _mm512_loadu_si512(tile_ptr as *const __m512i) };
            (z0, z0)
        } else {
            let z = _mm512_setzero_si512();
            (z, z)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support, tile_ptr has at least 32 * BITS readable bytes, and g < 8.
    unsafe fn unpack_single_col_pair<const BITS: u8>(
        tile_ptr: *const u8,
        z0: __m512i,
        z1: __m512i,
        g: usize,
    ) -> (__m512i, __m512i) {
        if BITS == 4 {
            // SAFETY: g < 8 indexes static 8x16 i32 tables (64 bytes each); shift tables have 16 i32 lanes.
            let (idx_prev, idx_curr, s_q0_sll, s_q0_srl, s_q1_srl) = unsafe {
                (
                    _mm512_loadu_si512(K4_SINGLE_PREV_IDX.as_ptr().add(g) as *const __m512i),
                    _mm512_loadu_si512(K4_SINGLE_CURR_IDX.as_ptr().add(g) as *const __m512i),
                    _mm512_loadu_si512(K4_SINGLE_Q0_SLL.as_ptr() as *const __m512i),
                    _mm512_loadu_si512(K4_SINGLE_Q0_SRL.as_ptr() as *const __m512i),
                    _mm512_loadu_si512(K4_SINGLE_Q1_SRL.as_ptr() as *const __m512i),
                )
            };
            let v_curr = _mm512_permutex2var_epi32(z0, idx_curr, z1);
            let v_prev = _mm512_permutex2var_epi32(z0, idx_prev, z1);
            let v_lo16 = _mm512_set1_epi32(0x0000_ffff);
            let q0 = _mm512_and_si512(
                _mm512_or_si512(
                    _mm512_sllv_epi32(v_prev, s_q0_sll),
                    _mm512_srlv_epi32(v_curr, s_q0_srl),
                ),
                v_lo16,
            );
            let q1 = _mm512_and_si512(_mm512_srlv_epi32(v_curr, s_q1_srl), v_lo16);
            return (q0, q1);
        }
        if BITS == 3 || BITS == 2 {
            let plan = if BITS == 3 {
                &SINGLE_PLAN_K3
            } else {
                &SINGLE_PLAN_K2
            };
            let v_lo16 = _mm512_set1_epi32(0x0000_ffff);
            // SAFETY: g < 8 indexes static 8x16 i32 tables (64 bytes each).
            let q0 = unsafe {
                let q0_w0 = _mm512_loadu_si512(plan.q0_w0.as_ptr().add(g) as *const __m512i);
                let q0_w1 = _mm512_loadu_si512(plan.q0_w1.as_ptr().add(g) as *const __m512i);
                let (v0_a, v0_b) = if BITS == 2 {
                    (
                        _mm512_permutexvar_epi32(q0_w0, z0),
                        _mm512_permutexvar_epi32(q0_w1, z0),
                    )
                } else {
                    (
                        _mm512_permutex2var_epi32(z0, q0_w0, z1),
                        _mm512_permutex2var_epi32(z0, q0_w1, z1),
                    )
                };
                let q0_sll = _mm512_loadu_si512(plan.q0_sll.as_ptr().add(g) as *const __m512i);
                let q0_srl = _mm512_loadu_si512(plan.q0_srl.as_ptr().add(g) as *const __m512i);
                _mm512_and_si512(
                    _mm512_or_si512(
                        _mm512_sllv_epi32(v0_a, q0_sll),
                        _mm512_srlv_epi32(v0_b, q0_srl),
                    ),
                    v_lo16,
                )
            };
            // SAFETY: g < 8 indexes static 8x16 i32 tables (64 bytes each).
            let q1 = unsafe {
                let q1_w0 = _mm512_loadu_si512(plan.q1_w0.as_ptr().add(g) as *const __m512i);
                let q1_w1 = _mm512_loadu_si512(plan.q1_w1.as_ptr().add(g) as *const __m512i);
                let (v1_a, v1_b) = if BITS == 2 {
                    (
                        _mm512_permutexvar_epi32(q1_w0, z0),
                        _mm512_permutexvar_epi32(q1_w1, z0),
                    )
                } else {
                    (
                        _mm512_permutex2var_epi32(z0, q1_w0, z1),
                        _mm512_permutex2var_epi32(z0, q1_w1, z1),
                    )
                };
                let q1_sll = _mm512_loadu_si512(plan.q1_sll.as_ptr().add(g) as *const __m512i);
                let q1_srl = _mm512_loadu_si512(plan.q1_srl.as_ptr().add(g) as *const __m512i);
                _mm512_and_si512(
                    _mm512_or_si512(
                        _mm512_sllv_epi32(v1_a, q1_sll),
                        _mm512_srlv_epi32(v1_b, q1_srl),
                    ),
                    v_lo16,
                )
            };
            return (q0, q1);
        }
        let base = g * 32;
        // SAFETY: tile_ptr has at least 32 * BITS readable bytes and base + 31 < 256.
        unsafe {
            let q0_lo = _mm256_setr_epi32(
                read_trellis_state_u16_const::<BITS>(tile_ptr, base) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 1) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 2) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 3) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 8) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 9) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 10) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 11) as i32,
            );
            let q0_hi = _mm256_setr_epi32(
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 16) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 17) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 18) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 19) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 24) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 25) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 26) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 27) as i32,
            );
            let q1_lo = _mm256_setr_epi32(
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 4) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 5) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 6) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 7) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 12) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 13) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 14) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 15) as i32,
            );
            let q1_hi = _mm256_setr_epi32(
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 20) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 21) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 22) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 23) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 28) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 29) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 30) as i32,
                read_trellis_state_u16_const::<BITS>(tile_ptr, base + 31) as i32,
            );
            (
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q0_lo), q0_hi),
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q1_lo), q1_hi),
            )
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support, tile_ptr has at least 32 * BITS readable bytes, and g < 8.
    unsafe fn unpack_pair_u20<const BITS: u8>(
        tile_ptr: *const u8,
        z0: __m512i,
        z1: __m512i,
        g: usize,
    ) -> __m512i {
        if BITS == 4 {
            // SAFETY: g < 8 indexes static 8x16 i32 tables (64 bytes each); shift tables have 16 i32 lanes.
            let (idx_prev, idx_curr, s_sll, s_srl) = unsafe {
                (
                    _mm512_loadu_si512(K4_PAIR_PREV_IDX.as_ptr().add(g) as *const __m512i),
                    _mm512_loadu_si512(K4_PAIR_CURR_IDX.as_ptr().add(g) as *const __m512i),
                    _mm512_loadu_si512(K4_PAIR_SLL.as_ptr() as *const __m512i),
                    _mm512_loadu_si512(K4_PAIR_SRL.as_ptr() as *const __m512i),
                )
            };
            let v_curr = _mm512_permutex2var_epi32(z0, idx_curr, z1);
            let v_prev = _mm512_permutex2var_epi32(z0, idx_prev, z1);
            return _mm512_and_si512(
                _mm512_or_si512(_mm512_sllv_epi32(v_prev, s_sll), _mm512_srlv_epi32(v_curr, s_srl)),
                _mm512_set1_epi32(0x000f_ffff),
            );
        }
        if BITS == 3 || BITS == 2 {
            let plan = if BITS == 3 {
                &PAIR_PLAN_K3
            } else {
                &PAIR_PLAN_K2
            };
            // SAFETY: g < 8 indexes static 8x16 i32 tables (64 bytes each).
            let (pw0, pw1, psll, psrl) = unsafe {
                (
                    _mm512_loadu_si512(plan.w0.as_ptr().add(g) as *const __m512i),
                    _mm512_loadu_si512(plan.w1.as_ptr().add(g) as *const __m512i),
                    _mm512_loadu_si512(plan.sll.as_ptr().add(g) as *const __m512i),
                    _mm512_loadu_si512(plan.srl.as_ptr().add(g) as *const __m512i),
                )
            };
            let (va, vb) = if BITS == 2 {
                (
                    _mm512_permutexvar_epi32(pw0, z0),
                    _mm512_permutexvar_epi32(pw1, z0),
                )
            } else {
                (
                    _mm512_permutex2var_epi32(z0, pw0, z1),
                    _mm512_permutex2var_epi32(z0, pw1, z1),
                )
            };
            return _mm512_and_si512(
                _mm512_or_si512(_mm512_sllv_epi32(va, psll), _mm512_srlv_epi32(vb, psrl)),
                _mm512_set1_epi32(0x000f_ffff),
            );
        }
        let p_base = g * 16;
        // SAFETY: tile_ptr has at least 32 * BITS readable bytes and p_base + 15 < 128.
        unsafe {
            let w_lo = _mm256_setr_epi32(
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 1) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 4) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 5) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 8) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 9) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 12) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 13) as i32,
            );
            let w_hi = _mm256_setr_epi32(
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 2) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 3) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 6) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 7) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 10) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 11) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 14) as i32,
                read_trellis_pair_state_u20_const::<BITS>(tile_ptr, p_base + 15) as i32,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w_lo), w_hi)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and vq0/vq1 lanes are in 0..=65535.
    unsafe fn decode_single_pair_weights_dyn(
        codebook: TrellisCodebook,
        vq0: __m512i,
        vq1: __m512i,
    ) -> (__m512, __m512) {
        match codebook {
            TrellisCodebook::Mul1E4m3 => {
                let v_mult = _mm512_set1_epi32(EXL3_MUL1_MULT as i32);
                let v_zero = _mm512_setzero_si512();
                let v_ones = _mm512_set1_epi32(0x0101_0101);
                let vh0 = _mm512_mullo_epi32(vq0, v_mult);
                let vh1 = _mm512_mullo_epi32(vq1, v_mult);
                // SAFETY: Caller guarantees avx512vnni; vt0/vt1 byte sums are in 0..=1020.
                let (vt0, vt1) = unsafe {
                    (
                        dpbusd_epi32(v_zero, vh0, v_ones),
                        dpbusd_epi32(v_zero, vh1, v_ones),
                    )
                };
                let v_a = _mm512_set1_ps(MUL1_A_F32);
                let v_b = _mm512_set1_ps(MUL1_B_FOLD_F32);
                let vf0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vt0), v_a, v_b);
                let vf1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vt1), v_a, v_b);
                // SAFETY: Caller guarantees AVX-512F/DQ support and |vf0|, |vf1| < 4.0 < 448.0.
                unsafe { e4m3_round_pair_from_f32(vf0, vf1) }
            }
            TrellisCodebook::Mul1F16 => {
                let v_mult = _mm512_set1_epi32(EXL3_MUL1_MULT as i32);
                let v_zero = _mm512_setzero_si512();
                let v_ones = _mm512_set1_epi32(0x0101_0101);
                let vh0 = _mm512_mullo_epi32(vq0, v_mult);
                let vh1 = _mm512_mullo_epi32(vq1, v_mult);
                // SAFETY: Caller guarantees avx512vnni; vt0/vt1 byte sums are in 0..=1020.
                let (vt0, vt1) = unsafe {
                    (
                        dpbusd_epi32(v_zero, vh0, v_ones),
                        dpbusd_epi32(v_zero, vh1, v_ones),
                    )
                };
                let v_a = _mm512_set1_ps(MUL1_A_F32);
                let v_b = _mm512_set1_ps(MUL1_B_FOLD_F32);
                let vf0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vt0), v_a, v_b);
                let vf1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vt1), v_a, v_b);
                (
                    _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(vf0)),
                    _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(vf1)),
                )
            }
            TrellisCodebook::Mul1F16Exact => {
                let v_mult = _mm512_set1_epi32(EXL3_MUL1_MULT as i32);
                let v_zero = _mm512_setzero_si512();
                let v_ones = _mm512_set1_epi32(0x0101_0101);
                let vh0 = _mm512_mullo_epi32(vq0, v_mult);
                let vh1 = _mm512_mullo_epi32(vq1, v_mult);
                // SAFETY: Caller guarantees avx512vnni; vt0/vt1 byte sums are in 0..=1020.
                let (vt0, vt1) = unsafe {
                    (
                        dpbusd_epi32(v_zero, vh0, v_ones),
                        dpbusd_epi32(v_zero, vh1, v_ones),
                    )
                };
                let v_a = _mm512_set1_ps(MUL1_A_F32);
                let v_b = _mm512_set1_ps(MUL1_B_EXACT_F32);
                (
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(vt0), v_a, v_b),
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(vt1), v_a, v_b),
                )
            }
            TrellisCodebook::Mcg => {
                let v_mult = _mm512_set1_epi32(EXL3_MCG_MULT as i32);
                let v_mask = _mm512_set1_epi32(EXL3_MCG_MASK as i32);
                let v_xor = _mm512_set1_epi32(EXL3_MCG_XOR as i32);
                let vb0 = _mm512_xor_si512(
                    _mm512_and_si512(_mm512_mullo_epi32(vq0, v_mult), v_mask),
                    v_xor,
                );
                let vb1 = _mm512_xor_si512(
                    _mm512_and_si512(_mm512_mullo_epi32(vq1, v_mult), v_mask),
                    v_xor,
                );
                let s0 = _mm512_add_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb0)),
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb0))),
                );
                let s1 = _mm512_add_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb1)),
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb1))),
                );
                (
                    _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s0)),
                    _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s1)),
                )
            }
            TrellisCodebook::McgE4m3 => {
                let v_mult = _mm512_set1_epi32(EXL3_MCG_MULT as i32);
                let v_mask = _mm512_set1_epi32(EXL3_MCG_MASK as i32);
                let v_xor = _mm512_set1_epi32(EXL3_MCG_XOR as i32);
                let vb0 = _mm512_xor_si512(
                    _mm512_and_si512(_mm512_mullo_epi32(vq0, v_mult), v_mask),
                    v_xor,
                );
                let vb1 = _mm512_xor_si512(
                    _mm512_and_si512(_mm512_mullo_epi32(vq1, v_mult), v_mask),
                    v_xor,
                );
                let s0 = _mm512_add_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb0)),
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb0))),
                );
                let s1 = _mm512_add_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb1)),
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb1))),
                );
                // SAFETY: Caller guarantees AVX-512F/DQ support and |s0|, |s1| < 4.0 < 448.0.
                unsafe { e4m3_round_pair_from_f32(s0, s1) }
            }
            TrellisCodebook::ThreeInst => {
                let v_mult = _mm512_set1_epi32(EXL3_THREE_INST_MULT as i32);
                let v_add = _mm512_set1_epi32(EXL3_THREE_INST_ADD as i32);
                let v_mask = _mm512_set1_epi32(EXL3_MCG_MASK as i32);
                let v_xor = _mm512_set1_epi32(EXL3_MCG_XOR as i32);
                let vb0 = _mm512_xor_si512(
                    _mm512_and_si512(
                        _mm512_add_epi32(_mm512_mullo_epi32(vq0, v_mult), v_add),
                        v_mask,
                    ),
                    v_xor,
                );
                let vb1 = _mm512_xor_si512(
                    _mm512_and_si512(
                        _mm512_add_epi32(_mm512_mullo_epi32(vq1, v_mult), v_add),
                        v_mask,
                    ),
                    v_xor,
                );
                let s0 = _mm512_add_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb0)),
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb0))),
                );
                let s1 = _mm512_add_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb1)),
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb1))),
                );
                (
                    _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s0)),
                    _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s1)),
                )
            }
            _ => (_mm512_setzero_ps(), _mm512_setzero_ps()),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and vq0/vq1 lanes are in 0..=65535.
    unsafe fn decode_single_pair_weights_const<const CB: u8>(
        dyn_cb: TrellisCodebook,
        vq0: __m512i,
        vq1: __m512i,
    ) -> (__m512, __m512) {
        match CB {
            CB_MUL1_E4M3 => {
                // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/F16C support.
                unsafe { decode_single_pair_weights_dyn(TrellisCodebook::Mul1E4m3, vq0, vq1) }
            }
            CB_MUL1_F16 => {
                // SAFETY: Caller guarantees AVX-512F/VNNI/F16C support.
                unsafe { decode_single_pair_weights_dyn(TrellisCodebook::Mul1F16, vq0, vq1) }
            }
            CB_MUL1_F16_EXACT => {
                // SAFETY: Caller guarantees AVX-512F/VNNI support.
                unsafe { decode_single_pair_weights_dyn(TrellisCodebook::Mul1F16Exact, vq0, vq1) }
            }
            CB_MCG => {
                // SAFETY: Caller guarantees AVX-512F/F16C support.
                unsafe { decode_single_pair_weights_dyn(TrellisCodebook::Mcg, vq0, vq1) }
            }
            CB_MCG_E4M3 => {
                // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/F16C support.
                unsafe { decode_single_pair_weights_dyn(TrellisCodebook::McgE4m3, vq0, vq1) }
            }
            CB_THREE_INST => {
                // SAFETY: Caller guarantees AVX-512F/F16C support.
                unsafe { decode_single_pair_weights_dyn(TrellisCodebook::ThreeInst, vq0, vq1) }
            }
            _ => {
                // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/F16C support.
                unsafe { decode_single_pair_weights_dyn(dyn_cb, vq0, vq1) }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and vw lanes are 20-bit pair states.
    unsafe fn decode_pair_weights_dyn(
        codebook: TrellisCodebook,
        vw: __m512i,
    ) -> (__m512, __m512) {
        let (v0, v1) = match codebook {
            TrellisCodebook::Pmul1x => {
                let vx1 = _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMUL1X_MULT1 as i32));
                let vx2 = _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMUL1X_MULT2 as i32));
                let v_lo16 = _mm512_set1_epi32(0x0000_ffff);
                let mix0 = _mm512_ternarylogic_epi32::<0xCA>(v_lo16, vx1, vx2);
                let mix1 = _mm512_ternarylogic_epi32::<0xCA>(v_lo16, vx2, vx1);
                let v_zero = _mm512_setzero_si512();
                let v_ones = _mm512_set1_epi32(0x0101_0101);
                // SAFETY: Caller guarantees avx512vnni; s0/s1 byte sums are in 0..=1020.
                let (s0, s1) = unsafe {
                    (
                        dpbusd_epi32(v_zero, mix0, v_ones),
                        dpbusd_epi32(v_zero, mix1, v_ones),
                    )
                };
                let v_a = _mm512_set1_ps(MUL1_A_F32);
                let v_b = _mm512_set1_ps(MUL1_B_FOLD_F32);
                let vf0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s0), v_a, v_b);
                let vf1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s1), v_a, v_b);
                // SAFETY: Caller guarantees AVX-512F/DQ support and |vf0|, |vf1| < 4.0 < 448.0.
                unsafe { e4m3_round_pair_from_f32(vf0, vf1) }
            }
            TrellisCodebook::Pmul1xF16 => {
                let vx1 = _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMUL1X_MULT1 as i32));
                let vx2 = _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMUL1X_MULT2 as i32));
                let v_lo16 = _mm512_set1_epi32(0x0000_ffff);
                let mix0 = _mm512_ternarylogic_epi32::<0xCA>(v_lo16, vx1, vx2);
                let mix1 = _mm512_ternarylogic_epi32::<0xCA>(v_lo16, vx2, vx1);
                let v_zero = _mm512_setzero_si512();
                let v_ones = _mm512_set1_epi32(0x0101_0101);
                // SAFETY: Caller guarantees avx512vnni; s0/s1 byte sums are in 0..=1020.
                let (s0, s1) = unsafe {
                    (
                        dpbusd_epi32(v_zero, mix0, v_ones),
                        dpbusd_epi32(v_zero, mix1, v_ones),
                    )
                };
                let v_a = _mm512_set1_ps(MUL1_A_F32);
                let v_b = _mm512_set1_ps(MUL1_B_EXACT_F32);
                (
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(s0), v_a, v_b),
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(s1), v_a, v_b),
                )
            }
            TrellisCodebook::PmcgX | TrellisCodebook::PmcgXF16 => {
                let v_mask = _mm512_set1_epi32(EXL3_MCG_MASK as i32);
                let v_xor = _mm512_set1_epi32(EXL3_MCG_XOR as i32);
                let x1 = _mm512_xor_si512(
                    _mm512_and_si512(
                        _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_MCG_MULT as i32)),
                        v_mask,
                    ),
                    v_xor,
                );
                let x2 = _mm512_xor_si512(
                    _mm512_and_si512(
                        _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMCGX_MULT2 as i32)),
                        v_mask,
                    ),
                    v_xor,
                );
                let x1_lo = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(x1));
                let x1_hi = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(x1)));
                let x2_lo = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(x2));
                let x2_hi = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(x2)));
                let s0 = _mm512_add_ps(x1_lo, x2_hi);
                let s1 = _mm512_add_ps(x1_hi, x2_lo);
                if codebook == TrellisCodebook::PmcgX {
                    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/F16C and |s0|, |s1| < 4.0 < 448.0.
                    unsafe { e4m3_round_pair_from_f32(s0, s1) }
                } else {
                    (
                        _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s0)),
                        _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s1)),
                    )
                }
            }
            _ => return (_mm512_setzero_ps(), _mm512_setzero_ps()),
        };
        // SAFETY: PAIR_INTERLEAVE_LO and PAIR_INTERLEAVE_HI have 16 i32 lanes (64 bytes each).
        let (v_pair_lo, v_pair_hi) = unsafe {
            (
                _mm512_loadu_si512(PAIR_INTERLEAVE_LO.as_ptr() as *const __m512i),
                _mm512_loadu_si512(PAIR_INTERLEAVE_HI.as_ptr() as *const __m512i),
            )
        };
        (
            _mm512_permutex2var_ps(v0, v_pair_lo, v1),
            _mm512_permutex2var_ps(v0, v_pair_hi, v1),
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has at least 32 * BITS readable bytes, and g < 8.
    unsafe fn decode_col_pair_spec<const BITS: u8, const CB: u8>(
        tile_ptr: *const u8,
        z0: __m512i,
        z1: __m512i,
        g: usize,
        dyn_cb: TrellisCodebook,
    ) -> (__m512, __m512) {
        if !is_pair_cb_const::<CB>(dyn_cb) {
            // SAFETY: tile_ptr has at least 32 * BITS readable bytes and g < 8.
            let (vq0, vq1) = unsafe { unpack_single_col_pair::<BITS>(tile_ptr, z0, z1, g) };
            // SAFETY: vq0/vq1 lanes are 16-bit states in 0..=65535.
            unsafe { decode_single_pair_weights_const::<CB>(dyn_cb, vq0, vq1) }
        } else {
            // SAFETY: tile_ptr has at least 32 * BITS readable bytes and g < 8.
            let vw = unsafe { unpack_pair_u20::<BITS>(tile_ptr, z0, z1, g) };
            match CB {
                CB_PMUL1X => {
                    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/F16C support.
                    unsafe { decode_pair_weights_dyn(TrellisCodebook::Pmul1x, vw) }
                }
                CB_PMUL1X_F16 => {
                    // SAFETY: Caller guarantees AVX-512F/VNNI support.
                    unsafe { decode_pair_weights_dyn(TrellisCodebook::Pmul1xF16, vw) }
                }
                CB_PMCGX => {
                    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/F16C support.
                    unsafe { decode_pair_weights_dyn(TrellisCodebook::PmcgX, vw) }
                }
                CB_PMCGX_F16 => {
                    // SAFETY: Caller guarantees AVX-512F/F16C support.
                    unsafe { decode_pair_weights_dyn(TrellisCodebook::PmcgXF16, vw) }
                }
                _ => {
                    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/F16C support.
                    unsafe { decode_pair_weights_dyn(dyn_cb, vw) }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and vq lanes are in 0..=65535.
    unsafe fn decode_single_vec_const<const CB: u8>(vq: __m512i) -> __m512 {
        match CB {
            CB_MUL1_E4M3 => {
                let vh = _mm512_mullo_epi32(vq, _mm512_set1_epi32(EXL3_MUL1_MULT as i32));
                // SAFETY: Caller guarantees avx512vnni; d = byte_sum - 509 in -509..=511.
                let d = unsafe {
                    dpbusd_epi32(
                        _mm512_set1_epi32(-509),
                        vh,
                        _mm512_set1_epi32(0x0101_0101),
                    )
                };
                let vf = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(d),
                    _mm512_set1_ps(MUL1_A_F32),
                    _mm512_set1_ps(MUL1_B_509_F32),
                );
                // SAFETY: Caller guarantees AVX-512F support and d = t - 509.
                unsafe { mul1_e4m3_round_from_d_vf(d, vf) }
            }
            CB_MUL1_F16_EXACT => {
                let vh = _mm512_mullo_epi32(vq, _mm512_set1_epi32(EXL3_MUL1_MULT as i32));
                // SAFETY: Caller guarantees avx512vnni; d = byte_sum - 510 in -510..=510.
                let d = unsafe {
                    dpbusd_epi32(
                        _mm512_set1_epi32(-510),
                        vh,
                        _mm512_set1_epi32(0x0101_0101),
                    )
                };
                _mm512_mul_ps(_mm512_cvtepi32_ps(d), _mm512_set1_ps(MUL1_A_F32))
            }
            CB_MUL1_F16 => {
                let vh = _mm512_mullo_epi32(vq, _mm512_set1_epi32(EXL3_MUL1_MULT as i32));
                // SAFETY: Caller guarantees avx512vnni; vt in 0..=1020.
                let vt = unsafe {
                    dpbusd_epi32(
                        _mm512_setzero_si512(),
                        vh,
                        _mm512_set1_epi32(0x0101_0101),
                    )
                };
                let vf = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(vt),
                    _mm512_set1_ps(MUL1_A_F32),
                    _mm512_set1_ps(MUL1_B_FOLD_F32),
                );
                _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(vf))
            }
            CB_MCG => {
                let vb = _mm512_xor_si512(
                    _mm512_and_si512(
                        _mm512_mullo_epi32(vq, _mm512_set1_epi32(EXL3_MCG_MULT as i32)),
                        _mm512_set1_epi32(EXL3_MCG_MASK as i32),
                    ),
                    _mm512_set1_epi32(EXL3_MCG_XOR as i32),
                );
                let s = _mm512_add_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb)),
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb))),
                );
                _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s))
            }
            CB_MCG_E4M3 => {
                let vb = _mm512_xor_si512(
                    _mm512_and_si512(
                        _mm512_mullo_epi32(vq, _mm512_set1_epi32(EXL3_MCG_MULT as i32)),
                        _mm512_set1_epi32(EXL3_MCG_MASK as i32),
                    ),
                    _mm512_set1_epi32(EXL3_MCG_XOR as i32),
                );
                let s = _mm512_add_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb)),
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb))),
                );
                // SAFETY: Caller guarantees AVX-512F/DQ support and |s| < 4.0 < 448.0.
                unsafe { gen_e4m3_round_from_f32(s) }
            }
            CB_THREE_INST => {
                let vb = _mm512_xor_si512(
                    _mm512_and_si512(
                        _mm512_add_epi32(
                            _mm512_mullo_epi32(vq, _mm512_set1_epi32(EXL3_THREE_INST_MULT as i32)),
                            _mm512_set1_epi32(EXL3_THREE_INST_ADD as i32),
                        ),
                        _mm512_set1_epi32(EXL3_MCG_MASK as i32),
                    ),
                    _mm512_set1_epi32(EXL3_MCG_XOR as i32),
                );
                let s = _mm512_add_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(vb)),
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(vb))),
                );
                _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s))
            }
            _ => _mm512_setzero_ps(),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and vw lanes are 20-bit pair states.
    unsafe fn decode_pair_vec_const<const CB: u8>(vw: __m512i) -> (__m512, __m512) {
        match CB {
            CB_PMUL1X => {
                let vx1 = _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMUL1X_MULT1 as i32));
                let vx2 = _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMUL1X_MULT2 as i32));
                let v_lo16 = _mm512_set1_epi32(0x0000_ffff);
                let mix0 = _mm512_ternarylogic_epi32::<0xCA>(v_lo16, vx1, vx2);
                let mix1 = _mm512_ternarylogic_epi32::<0xCA>(v_lo16, vx2, vx1);
                let v_neg509 = _mm512_set1_epi32(-509);
                let v_ones = _mm512_set1_epi32(0x0101_0101);
                // SAFETY: Caller guarantees avx512vnni; d0/d1 = byte_sum - 509 in -509..=511.
                let (d0, d1) = unsafe {
                    (
                        dpbusd_epi32(v_neg509, mix0, v_ones),
                        dpbusd_epi32(v_neg509, mix1, v_ones),
                    )
                };
                let v_a = _mm512_set1_ps(MUL1_A_F32);
                let v_b = _mm512_set1_ps(MUL1_B_509_F32);
                let vf0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), v_a, v_b);
                let vf1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), v_a, v_b);
                // SAFETY: Caller guarantees AVX-512F support and d0/d1 = t - 509.
                unsafe {
                    (
                        mul1_e4m3_round_from_d_vf(d0, vf0),
                        mul1_e4m3_round_from_d_vf(d1, vf1),
                    )
                }
            }
            CB_PMUL1X_F16 => {
                let vx1 = _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMUL1X_MULT1 as i32));
                let vx2 = _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMUL1X_MULT2 as i32));
                let v_lo16 = _mm512_set1_epi32(0x0000_ffff);
                let mix0 = _mm512_ternarylogic_epi32::<0xCA>(v_lo16, vx1, vx2);
                let mix1 = _mm512_ternarylogic_epi32::<0xCA>(v_lo16, vx2, vx1);
                let v_neg510 = _mm512_set1_epi32(-510);
                let v_ones = _mm512_set1_epi32(0x0101_0101);
                // SAFETY: Caller guarantees avx512vnni; d0/d1 = byte_sum - 510 in -510..=510.
                let (d0, d1) = unsafe {
                    (
                        dpbusd_epi32(v_neg510, mix0, v_ones),
                        dpbusd_epi32(v_neg510, mix1, v_ones),
                    )
                };
                let v_a = _mm512_set1_ps(MUL1_A_F32);
                (
                    _mm512_mul_ps(_mm512_cvtepi32_ps(d0), v_a),
                    _mm512_mul_ps(_mm512_cvtepi32_ps(d1), v_a),
                )
            }
            CB_PMCGX | CB_PMCGX_F16 => {
                let v_mask = _mm512_set1_epi32(EXL3_MCG_MASK as i32);
                let v_xor = _mm512_set1_epi32(EXL3_MCG_XOR as i32);
                let x1 = _mm512_xor_si512(
                    _mm512_and_si512(
                        _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_MCG_MULT as i32)),
                        v_mask,
                    ),
                    v_xor,
                );
                let x2 = _mm512_xor_si512(
                    _mm512_and_si512(
                        _mm512_mullo_epi32(vw, _mm512_set1_epi32(EXL3_PMCGX_MULT2 as i32)),
                        v_mask,
                    ),
                    v_xor,
                );
                let x1_lo = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(x1));
                let x1_hi = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(x1)));
                let x2_lo = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(x2));
                let x2_hi = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(x2)));
                let s0 = _mm512_add_ps(x1_lo, x2_hi);
                let s1 = _mm512_add_ps(x1_hi, x2_lo);
                if CB == CB_PMCGX {
                    // SAFETY: Caller guarantees AVX-512F/DQ support and |s0|, |s1| < 4.0 < 448.0.
                    unsafe { (gen_e4m3_round_from_f32(s0), gen_e4m3_round_from_f32(s1)) }
                } else {
                    (
                        _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s0)),
                        _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s1)),
                    )
                }
            }
            _ => (_mm512_setzero_ps(), _mm512_setzero_ps()),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support.
    unsafe fn reduce_4zmm_to_16(
        acc03: __m512,
        acc47: __m512,
        acc8b: __m512,
        acc_cf: __m512,
    ) -> __m512 {
        let u0 = _mm512_add_ps(
            _mm512_shuffle_ps::<0x88>(acc03, acc47),
            _mm512_shuffle_ps::<0xDD>(acc03, acc47),
        );
        let u1 = _mm512_add_ps(
            _mm512_shuffle_ps::<0x88>(acc8b, acc_cf),
            _mm512_shuffle_ps::<0xDD>(acc8b, acc_cf),
        );
        let v = _mm512_add_ps(
            _mm512_shuffle_ps::<0x88>(u0, u1),
            _mm512_shuffle_ps::<0xDD>(u0, u1),
        );
        // SAFETY: PERM_4X4_TRANSPOSE has 16 i32 lanes (64 bytes).
        let perm = unsafe { _mm512_loadu_si512(PERM_4X4_TRANSPOSE.as_ptr() as *const __m512i) };
        _mm512_permutexvar_ps(perm, v)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support and out covers 16 writable f32s.
    unsafe fn reduce_k4_half_add<const HALF: u8>(acc_a: __m512, acc_b: __m512, out: *mut f32) {
        let s = _mm512_add_ps(
            _mm512_shuffle_ps::<0x88>(acc_a, acc_b),
            _mm512_shuffle_ps::<0xDD>(acc_a, acc_b),
        );
        let r = _mm512_add_ps(
            _mm512_shuffle_ps::<0x88>(s, s),
            _mm512_shuffle_ps::<0xDD>(s, s),
        );
        // SAFETY: PERM_K4_HALF0/1 cover 16 i32 lanes and caller validated out covers 16 writable f32s.
        unsafe {
            let perm = if HALF == 0 {
                _mm512_loadu_si512(PERM_K4_HALF0.as_ptr() as *const __m512i)
            } else {
                _mm512_loadu_si512(PERM_K4_HALF1.as_ptr() as *const __m512i)
            };
            let mask: __mmask16 = if HALF == 0 { 0x0F0F } else { 0xF0F0 };
            let d = _mm512_permutexvar_ps(perm, r);
            let cur = _mm512_loadu_ps(out);
            _mm512_storeu_ps(out, _mm512_mask_add_ps(cur, mask, cur, d));
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support.
    unsafe fn reduce_2zmm_to_16(acc_lo: __m512, acc_hi: __m512) -> __m512 {
        let v = _mm512_add_ps(
            _mm512_shuffle_ps::<0x88>(acc_lo, acc_hi),
            _mm512_shuffle_ps::<0xDD>(acc_lo, acc_hi),
        );
        // SAFETY: PERM_2X8_UNSHUFFLE has 16 i32 lanes (64 bytes).
        let perm = unsafe { _mm512_loadu_si512(PERM_2X8_UNSHUFFLE.as_ptr() as *const __m512i) };
        _mm512_permutexvar_ps(perm, v)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr covers 32 * BITS bytes, and w_col covers 256 writable f32s.
    unsafe fn decode_tile_to_wcol_rare<const BITS: u8>(
        tile_ptr: *const u8,
        dyn_cb: TrellisCodebook,
        w_col: *mut f32,
    ) {
        // SAFETY: Caller validated tile_ptr and w_col bounds.
        unsafe {
            let (z0, z1) = load_tile_z0_z1::<BITS>(tile_ptr);
            for g in 0..8 {
                let (w0, w8) = decode_col_pair_spec::<BITS, CB_DYN>(tile_ptr, z0, z1, g, dyn_cb);
                _mm512_storeu_ps(w_col.add(g * 16), w0);
                _mm512_storeu_ps(w_col.add((g + 8) * 16), w8);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/VL support.
    unsafe fn hsum_pair_vecs(p0: __m512, p8: __m512) -> (f32, f32) {
        let s = _mm512_add_ps(_mm512_unpacklo_ps(p0, p8), _mm512_unpackhi_ps(p0, p8));
        let s256 = _mm256_add_ps(_mm512_castps512_ps256(s), _mm512_extractf32x8_ps::<1>(s));
        let s128 = _mm_add_ps(
            _mm256_castps256_ps128(s256),
            _mm256_extractf128_ps::<1>(s256),
        );
        let pair = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        (_mm_cvtss_f32(pair), _mm_cvtss_f32(_mm_movehdup_ps(pair)))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/VL support.
    unsafe fn hsum_pair_dots(w0: __m512, w8: __m512, vx: __m512) -> (f32, f32) {
        let p0 = _mm512_mul_ps(w0, vx);
        let p8 = _mm512_mul_ps(w8, vx);
        // SAFETY: Caller guarantees AVX-512F/VL support.
        unsafe { hsum_pair_vecs(p0, p8) }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support and src/dst each cover n_tiles * 16 f32s.
    unsafe fn permute_x_tiles_for_spec<const BITS: u8, const CB: u8>(
        src: *const f32,
        dst: *mut f32,
        n_tiles: usize,
    ) {
        let idx_ptr = if BITS == 4 && CB != CB_DYN {
            X_PERM_K4_IDX.as_ptr()
        } else if (BITS == 2 || BITS == 3) && CB != CB_DYN {
            X_PERM_K23_IDX.as_ptr()
        } else {
            X_PERM_IDX.as_ptr()
        };
        // SAFETY: Selected index table has 16 i32 lanes; src and dst cover n_tiles * 16 f32s.
        unsafe {
            let v_xperm = _mm512_loadu_si512(idx_ptr as *const __m512i);
            for t in 0..n_tiles {
                let off = t * 16;
                let raw_x = _mm512_loadu_ps(src.add(off));
                _mm512_storeu_ps(dst.add(off), _mm512_permutexvar_ps(v_xperm, raw_x));
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support and p points to 4 readable f32s.
    unsafe fn broadcast_f32x4_ptr(p: *const f32) -> __m512 {
        // SAFETY: Caller validated 4 readable f32s at p.
        unsafe { _mm512_broadcast_f32x4(_mm_loadu_ps(p)) }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support and p points to 2 readable f32s.
    unsafe fn broadcast_f32x2_ptr(p: *const f32) -> __m512 {
        // SAFETY: Caller validated 2 readable f32s (8 bytes) at p; read_unaligned handles any alignment without NaN canonicalization.
        let bits = unsafe { core::ptr::read_unaligned(p as *const i64) };
        _mm512_castsi512_ps(_mm512_set1_epi64(bits))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support and tile_ptr points to 96 readable bytes (K3 tile).
    unsafe fn load_k3_wp_wl_wh(tile_ptr: *const u8) -> (__m512i, __m512i, __m512i) {
        // SAFETY: tile_ptr has 96 readable bytes; K3_IDX_{A,B,C} have 16 i32 lanes each in 0..24.
        unsafe {
            let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
            let z1 = _mm512_castsi256_si512(_mm256_loadu_si256(tile_ptr.add(64) as *const __m256i));
            let idx_a = _mm512_loadu_si512(K3_IDX_A.as_ptr() as *const __m512i);
            let idx_b = _mm512_loadu_si512(K3_IDX_B.as_ptr() as *const __m512i);
            let idx_c = _mm512_loadu_si512(K3_IDX_C.as_ptr() as *const __m512i);
            let a = _mm512_permutex2var_epi32(z0, idx_a, z1);
            let b = _mm512_permutex2var_epi32(z0, idx_b, z1);
            let c = _mm512_permutex2var_epi32(z0, idx_c, z1);
            let odd_mask: __mmask16 = 0xAAAA;
            let wp = _mm512_mask_or_epi32(
                a,
                odd_mask,
                _mm512_slli_epi32::<16>(a),
                _mm512_srli_epi32::<16>(b),
            );
            let wl = _mm512_mask_or_epi32(
                b,
                odd_mask,
                _mm512_slli_epi32::<16>(b),
                _mm512_srli_epi32::<16>(c),
            );
            let wh = _mm512_mask_blend_epi32(odd_mask, c, _mm512_slli_epi32::<16>(c));
            (wp, wl, wh)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees ptr covers at least 32 * BITS readable bytes; _mm_prefetch is a non-faulting hint.
    unsafe fn prefetch_tile_t0<const BITS: u8>(ptr: *const u8) {
        // SAFETY: Caller validated ptr has at least 32 * BITS readable bytes.
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(ptr as *const i8);
            if BITS >= 3 {
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(64) as *const i8);
            }
            if BITS >= 5 {
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(128) as *const i8);
            }
            if BITS >= 7 {
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(192) as *const i8);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees base covers at least bytes readable bytes; _mm_prefetch is a non-faulting hint.
    unsafe fn prefetch_stream_t0(base: *const u8, bytes: usize) {
        let mut off = 0usize;
        while off < bytes {
            // SAFETY: off < bytes keeps base.add(off) within caller-validated buffer.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(base.add(off) as *const i8);
            }
            off += 64;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees base covers at least bytes readable bytes; _mm_prefetch is a non-faulting hint.
    unsafe fn prefetch_stream_t1(base: *const u8, bytes: usize) {
        let mut off = 0usize;
        while off < bytes {
            // SAFETY: off < bytes keeps base.add(off) within caller-validated buffer.
            unsafe {
                _mm_prefetch::<_MM_HINT_T1>(base.add(off) as *const i8);
            }
            off += 64;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees col_base covers n_rows strided tiles at 8 * 32 * BITS stride; _mm_prefetch is a non-faulting hint.
    unsafe fn prefetch_col_t0<const BITS: u8>(col_base: *const u8, n_rows: usize) {
        let row_stride = 8usize * 32usize * (BITS as usize);
        // SAFETY: Caller validated col_base for n_rows tiles at row_stride.
        unsafe {
            for dkt in 0..n_rows {
                prefetch_tile_t0::<BITS>(col_base.add(dkt * row_stride));
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees ptr covers at least row_bytes readable bytes; _mm_prefetch is a non-faulting hint.
    unsafe fn prefetch_warmup_mode(ptr: *const u8, row_bytes: usize, hint: Exlr8PrefetchHint) {
        if hint != Exlr8PrefetchHint::Off {
            // SAFETY: Caller validated ptr covers row_bytes readable bytes.
            unsafe {
                prefetch_stream_t0(ptr, row_bytes);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees blk_ptr covers n_rows * 8 * 32 * BITS bytes and pf_base (if non-null) covers 64 * 32 * BITS bytes.
    unsafe fn prefetch_m1_ct<const BITS: u8>(
        blk_ptr: *const u8,
        pf_base: *const u8,
        ct: usize,
        n_rows: usize,
        hint: Exlr8PrefetchHint,
    ) -> *const u8 {
        let tb = 32usize * (BITS as usize);
        let row_bytes = 8usize * tb;
        // SAFETY: Caller validated blk_ptr and pf_base bounds.
        unsafe {
            match hint {
                Exlr8PrefetchHint::Off => core::ptr::null(),
                Exlr8PrefetchHint::T0Burst => {
                    if !pf_base.is_null() {
                        prefetch_stream_t0(pf_base.add(ct * row_bytes), row_bytes);
                    }
                    core::ptr::null()
                }
                Exlr8PrefetchHint::T0Paced => {
                    if pf_base.is_null() {
                        core::ptr::null()
                    } else {
                        pf_base.add(ct * row_bytes)
                    }
                }
                Exlr8PrefetchHint::TwoLevel => {
                    if ct + 1 < 8 {
                        prefetch_col_t0::<BITS>(blk_ptr.add((ct + 1) * tb), n_rows);
                    } else if !pf_base.is_null() {
                        prefetch_col_t0::<BITS>(pf_base, 8);
                    }
                    if !pf_base.is_null() {
                        prefetch_stream_t1(pf_base.add(ct * row_bytes), row_bytes);
                    }
                    core::ptr::null()
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees blk_ptr covers n_rows * 8 * 32 * BITS bytes and pf_base (if non-null) covers 64 * 32 * BITS bytes.
    unsafe fn prefetch_ct_boundary<const BITS: u8>(
        blk_ptr: *const u8,
        pf_base: *const u8,
        ct: usize,
        n_rows: usize,
        hint: Exlr8PrefetchHint,
    ) {
        let tb = 32usize * (BITS as usize);
        let row_bytes = 8usize * tb;
        // SAFETY: Caller validated blk_ptr and pf_base bounds.
        unsafe {
            match hint {
                Exlr8PrefetchHint::Off => {}
                Exlr8PrefetchHint::T0Burst | Exlr8PrefetchHint::T0Paced => {
                    if !pf_base.is_null() {
                        prefetch_stream_t0(pf_base.add(ct * row_bytes), row_bytes);
                    }
                }
                Exlr8PrefetchHint::TwoLevel => {
                    if ct + 1 < 8 {
                        prefetch_col_t0::<BITS>(blk_ptr.add((ct + 1) * tb), n_rows);
                    } else if !pf_base.is_null() {
                        prefetch_col_t0::<BITS>(pf_base, 8);
                    }
                    if !pf_base.is_null() {
                        prefetch_stream_t1(pf_base.add(ct * row_bytes), row_bytes);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F support, x_rot.len() == out.len() is a positive multiple of 128, and block_scales is empty or len == x_rot.len() / 128.
    pub unsafe fn scale_and_permute_blocks128_avx512(
        x_rot: &[f32],
        block_scales: &[f32],
        out: &mut [f32],
        perm_kind: u8,
    ) {
        let idx_ptr = match perm_kind {
            1 => X_PERM_K4_IDX.as_ptr(),
            2 => X_PERM_K23_IDX.as_ptr(),
            _ => X_PERM_IDX.as_ptr(),
        };
        let n_blocks = x_rot.len() / EXL3_HADAMARD_DIM;
        let xp = x_rot.as_ptr();
        let op = out.as_mut_ptr();
        // SAFETY: idx_ptr has 16 i32 lanes and xp/op cover n_blocks * 128 f32s.
        unsafe {
            let v_xperm = _mm512_loadu_si512(idx_ptr as *const __m512i);
            if block_scales.is_empty() {
                for b in 0..n_blocks {
                    let base = b * EXL3_HADAMARD_DIM;
                    for c in 0..8 {
                        let off = base + c * 16;
                        let raw = _mm512_loadu_ps(xp.add(off));
                        _mm512_storeu_ps(op.add(off), _mm512_permutexvar_ps(v_xperm, raw));
                    }
                }
            } else {
                for (b, &sc) in block_scales.iter().enumerate() {
                    let v_sc = _mm512_set1_ps(sc);
                    let base = b * EXL3_HADAMARD_DIM;
                    for c in 0..8 {
                        let off = base + c * 16;
                        let scaled = _mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), v_sc);
                        _mm512_storeu_ps(op.add(off), _mm512_permutexvar_ps(v_xperm, scaled));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL support, src covers n_sub * 16 readable f32s (1 <= n_sub <= 4), and dst covers n_sub * 16 writable i16s.
    unsafe fn quantize_x_subblk_i16<const BITS: u8>(
        src: *const f32,
        n_sub: usize,
        dst: *mut i16,
    ) -> f32 {
        let idx_ptr = if BITS == 4 {
            X_PERM_K4_IDX.as_ptr()
        } else {
            X_PERM_K23_IDX.as_ptr()
        };
        // SAFETY: Caller validated src/dst bounds for n_sub <= 4 tiles.
        unsafe {
            let v_xperm = _mm512_loadu_si512(idx_ptr as *const __m512i);
            let v_sign = _mm512_set1_ps(-0.0f32);
            let mut tv = [_mm512_setzero_ps(); 4];
            let mut vmax = _mm512_setzero_ps();
            for t in 0..n_sub {
                let xp = _mm512_permutexvar_ps(v_xperm, _mm512_loadu_ps(src.add(t * 16)));
                tv[t] = xp;
                vmax = _mm512_max_ps(vmax, _mm512_andnot_ps(v_sign, xp));
            }
            let amax = _mm512_reduce_max_ps(vmax);
            let inv = EXL3_I16_QMAX_F32 / amax;
            if amax > 0.0 && amax.is_finite() && inv.is_finite() {
                let v_inv = _mm512_set1_ps(inv);
                let v_hi = _mm512_set1_ps(EXL3_I16_QMAX_F32);
                let v_lo = _mm512_set1_ps(-EXL3_I16_QMAX_F32);
                for t in 0..n_sub {
                    let s = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(tv[t], v_inv), v_hi), v_lo);
                    let q16 = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(s));
                    _mm256_storeu_si256(dst.add(t * 16) as *mut __m256i, q16);
                }
                amax * EXL3_I16_INV_QMAX_SCALE
            } else {
                let z = _mm256_setzero_si256();
                for t in 0..n_sub {
                    _mm256_storeu_si256(dst.add(t * 16) as *mut __m256i, z);
                }
                0.0f32
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL support, src covers n_sub * 16 readable f32s (1 <= n_sub <= 4), and dst covers n_sub * 16 writable i16s.
    unsafe fn scale_quantize_subblk_i16(
        src: *const f32,
        v_sc: __m512,
        v_xperm: __m512i,
        n_sub: usize,
        dst: *mut i16,
    ) -> f32 {
        // SAFETY: Caller validated src/dst bounds for n_sub <= 4 tiles.
        unsafe {
            let v_sign = _mm512_set1_ps(-0.0f32);
            let mut tv = [_mm512_setzero_ps(); 4];
            let mut vmax = _mm512_setzero_ps();
            for t in 0..n_sub {
                let scaled = _mm512_mul_ps(_mm512_loadu_ps(src.add(t * 16)), v_sc);
                let xp = _mm512_permutexvar_ps(v_xperm, scaled);
                tv[t] = xp;
                vmax = _mm512_max_ps(vmax, _mm512_andnot_ps(v_sign, xp));
            }
            let amax = _mm512_reduce_max_ps(vmax);
            let inv = EXL3_I16_QMAX_F32 / amax;
            if amax > 0.0 && amax.is_finite() && inv.is_finite() {
                let v_inv = _mm512_set1_ps(inv);
                let v_hi = _mm512_set1_ps(EXL3_I16_QMAX_F32);
                let v_lo = _mm512_set1_ps(-EXL3_I16_QMAX_F32);
                for t in 0..n_sub {
                    let s = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(tv[t], v_inv), v_hi), v_lo);
                    let q16 = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(s));
                    _mm256_storeu_si256(dst.add(t * 16) as *mut __m256i, q16);
                }
                amax * EXL3_I16_INV_QMAX_SCALE
            } else {
                let z = _mm256_setzero_si256();
                for t in 0..n_sub {
                    _mm256_storeu_si256(dst.add(t * 16) as *mut __m256i, z);
                }
                0.0f32
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL support, every ti in panel_indices has (ti + 1) * hidden_dim <= host_x.len(), hidden_dim is a positive multiple of 128, su_blocks is empty or len == hidden_dim / 128, x_sub_i16 covers panel_indices.len() * hidden_dim writable i16s, and x_sub_scales covers (hidden_dim / sub_dim) * panel_indices.len() writable f32s.
    unsafe fn scale_and_quantize_x_subblk_major_i16_spec<const IS_K4: bool>(
        host_x: &[f32],
        panel_indices: &[usize],
        su_blocks: &[f32],
        hidden_dim: usize,
        x_sub_i16: *mut i16,
        x_sub_scales: *mut f32,
    ) {
        let m_panel = panel_indices.len();
        let n_blocks = hidden_dim / EXL3_HADAMARD_DIM;
        let sub_tiles = if IS_K4 { 4usize } else { 2usize };
        let sub_dim = sub_tiles * 16;
        let subs_per_blk = if IS_K4 { 2usize } else { 4usize };
        let idx_ptr = if IS_K4 {
            X_PERM_K4_IDX.as_ptr()
        } else {
            X_PERM_K23_IDX.as_ptr()
        };
        let host_x_ptr = host_x.as_ptr();
        let has_scales = !su_blocks.is_empty();
        let su_ptr = su_blocks.as_ptr();
        // SAFETY: Caller validated host_x, panel_indices, su_blocks, x_sub_i16, and x_sub_scales bounds.
        unsafe {
            let v_xperm = _mm512_loadu_si512(idx_ptr as *const __m512i);
            let v_one = _mm512_set1_ps(1.0f32);
            for (m, &ti) in panel_indices.iter().enumerate() {
                let x_row = host_x_ptr.add(ti * hidden_dim);
                for b in 0..n_blocks {
                    let v_sc = if has_scales {
                        _mm512_set1_ps(*su_ptr.add(b))
                    } else {
                        v_one
                    };
                    let blk_off = b * EXL3_HADAMARD_DIM;
                    let s_base = b * subs_per_blk;
                    for ls in 0..subs_per_blk {
                        let s_global = s_base + ls;
                        let src = x_row.add(blk_off + ls * sub_dim);
                        let dst = x_sub_i16.add((s_global * m_panel + m) * sub_dim);
                        let sc = scale_quantize_subblk_i16(src, v_sc, v_xperm, sub_tiles, dst);
                        *x_sub_scales.add(s_global * m_panel + m) = sc;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL support and validated bounds matching scale_and_quantize_x_subblk_major_i16_spec.
    pub unsafe fn scale_and_quantize_x_subblk_major_i16_avx512(
        host_x: &[f32],
        panel_indices: &[usize],
        su_blocks: &[f32],
        hidden_dim: usize,
        is_k4: bool,
        x_sub_i16: *mut i16,
        x_sub_scales: *mut f32,
    ) {
        // SAFETY: Caller validated AVX-512 support and all pointer/slice bounds.
        unsafe {
            if is_k4 {
                scale_and_quantize_x_subblk_major_i16_spec::<true>(
                    host_x,
                    panel_indices,
                    su_blocks,
                    hidden_dim,
                    x_sub_i16,
                    x_sub_scales,
                );
            } else {
                scale_and_quantize_x_subblk_major_i16_spec::<false>(
                    host_x,
                    panel_indices,
                    su_blocks,
                    hidden_dim,
                    x_sub_i16,
                    x_sub_scales,
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL support, down_rot covers m_panel * 128 readable f32s, down_i16 covers m_panel * 128 writable i16s, and down_scales covers 4 * m_panel writable f32s.
    pub unsafe fn quantize_down128_subblk_major_i16_avx512(
        down_rot: *const f32,
        m_panel: usize,
        is_k4: bool,
        down_i16: *mut i16,
        down_scales: *mut f32,
    ) {
        // SAFETY: Caller validated down_rot, down_i16, and down_scales bounds for m_panel tokens.
        unsafe {
            let v_one = _mm512_set1_ps(1.0f32);
            if is_k4 {
                let v_xperm = _mm512_loadu_si512(X_PERM_K4_IDX.as_ptr() as *const __m512i);
                for m in 0..m_panel {
                    let row = down_rot.add(m * EXL3_HADAMARD_DIM);
                    let sc0 = scale_quantize_subblk_i16(row, v_one, v_xperm, 4, down_i16.add(m * 64));
                    *down_scales.add(m) = sc0;
                    let sc1 = scale_quantize_subblk_i16(
                        row.add(64),
                        v_one,
                        v_xperm,
                        4,
                        down_i16.add((m_panel + m) * 64),
                    );
                    *down_scales.add(m_panel + m) = sc1;
                }
            } else {
                let v_xperm = _mm512_loadu_si512(X_PERM_K23_IDX.as_ptr() as *const __m512i);
                for m in 0..m_panel {
                    let row = down_rot.add(m * EXL3_HADAMARD_DIM);
                    for ls in 0..4usize {
                        let sc = scale_quantize_subblk_i16(
                            row.add(ls * 32),
                            v_one,
                            v_xperm,
                            2,
                            down_i16.add((ls * m_panel + m) * 32),
                        );
                        *down_scales.add(ls * m_panel + m) = sc;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and xp points to 16 K4-permuted f32s.
    unsafe fn k4_half_m1_add<const CB: u8>(
        z: __m512i,
        p: __m512i,
        xp: *const f32,
        acc_lo: &mut __m512,
        acc_hi: &mut __m512,
    ) {
        // SAFETY: Caller validated xp (16 f32s) and AVX-512 support.
        unsafe {
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                let vx0 = broadcast_f32x4_ptr(xp);
                let q0 = _mm512_ternarylogic_epi32::<0xA8>(
                    _mm512_slli_epi32::<4>(p),
                    _mm512_srli_epi32::<28>(z),
                    lo16,
                );
                *acc_lo = _mm512_fmadd_ps(decode_single_vec_const::<CB>(q0), vx0, *acc_lo);
                let q4 = _mm512_and_si512(_mm512_srli_epi32::<12>(z), lo16);
                *acc_hi = _mm512_fmadd_ps(decode_single_vec_const::<CB>(q4), vx0, *acc_hi);

                let vx1 = broadcast_f32x4_ptr(xp.add(4));
                let q1 = _mm512_ternarylogic_epi32::<0xA8>(
                    _mm512_slli_epi32::<8>(p),
                    _mm512_srli_epi32::<24>(z),
                    lo16,
                );
                *acc_lo = _mm512_fmadd_ps(decode_single_vec_const::<CB>(q1), vx1, *acc_lo);
                let q5 = _mm512_and_si512(_mm512_srli_epi32::<8>(z), lo16);
                *acc_hi = _mm512_fmadd_ps(decode_single_vec_const::<CB>(q5), vx1, *acc_hi);

                let vx2 = broadcast_f32x4_ptr(xp.add(8));
                let q2 = _mm512_ternarylogic_epi32::<0xA8>(
                    _mm512_slli_epi32::<12>(p),
                    _mm512_srli_epi32::<20>(z),
                    lo16,
                );
                *acc_lo = _mm512_fmadd_ps(decode_single_vec_const::<CB>(q2), vx2, *acc_lo);
                let q6 = _mm512_and_si512(_mm512_srli_epi32::<4>(z), lo16);
                *acc_hi = _mm512_fmadd_ps(decode_single_vec_const::<CB>(q6), vx2, *acc_hi);

                let vx3 = broadcast_f32x4_ptr(xp.add(12));
                let q3 = _mm512_srli_epi32::<16>(z);
                *acc_lo = _mm512_fmadd_ps(decode_single_vec_const::<CB>(q3), vx3, *acc_lo);
                let q7 = _mm512_and_si512(z, lo16);
                *acc_hi = _mm512_fmadd_ps(decode_single_vec_const::<CB>(q7), vx3, *acc_hi);
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                let vx0 = broadcast_f32x4_ptr(xp);
                let vx1 = broadcast_f32x4_ptr(xp.add(4));
                let pr0 = _mm512_ternarylogic_epi32::<0xA8>(
                    _mm512_slli_epi32::<8>(p),
                    _mm512_srli_epi32::<24>(z),
                    mask20,
                );
                let (w0, w1) = decode_pair_vec_const::<CB>(pr0);
                *acc_lo = _mm512_fmadd_ps(w0, vx0, *acc_lo);
                *acc_lo = _mm512_fmadd_ps(w1, vx1, *acc_lo);
                let pr2 = _mm512_and_si512(_mm512_srli_epi32::<8>(z), mask20);
                let (w4, w5) = decode_pair_vec_const::<CB>(pr2);
                *acc_hi = _mm512_fmadd_ps(w4, vx0, *acc_hi);
                *acc_hi = _mm512_fmadd_ps(w5, vx1, *acc_hi);

                let vx2 = broadcast_f32x4_ptr(xp.add(8));
                let vx3 = broadcast_f32x4_ptr(xp.add(12));
                let pr1 = _mm512_ternarylogic_epi32::<0xA8>(
                    _mm512_slli_epi32::<16>(p),
                    _mm512_srli_epi32::<16>(z),
                    mask20,
                );
                let (w2, w3) = decode_pair_vec_const::<CB>(pr1);
                *acc_lo = _mm512_fmadd_ps(w2, vx2, *acc_lo);
                *acc_lo = _mm512_fmadd_ps(w3, vx3, *acc_lo);
                let pr3 = _mm512_and_si512(z, mask20);
                let (w6, w7) = decode_pair_vec_const::<CB>(pr3);
                *acc_hi = _mm512_fmadd_ps(w6, vx2, *acc_hi);
                *acc_hi = _mm512_fmadd_ps(w7, vx3, *acc_hi);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and xp0/xp1 each point to 16 K4-permuted f32s.
    unsafe fn k4_half_m2_add<const CB: u8>(
        z: __m512i,
        p: __m512i,
        xp0: *const f32,
        xp1: *const f32,
        a0_lo: &mut __m512,
        a0_hi: &mut __m512,
        a1_lo: &mut __m512,
        a1_hi: &mut __m512,
    ) {
        // SAFETY: Caller validated xp0/xp1 (16 f32s each) and AVX-512 support.
        unsafe {
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k4_m2_r {
                    ($ql:expr, $qh:expr, $off:literal) => {{
                        let vx0 = broadcast_f32x4_ptr(xp0.add($off));
                        let vx1 = broadcast_f32x4_ptr(xp1.add($off));
                        let wl = decode_single_vec_const::<CB>($ql);
                        *a0_lo = _mm512_fmadd_ps(wl, vx0, *a0_lo);
                        *a1_lo = _mm512_fmadd_ps(wl, vx1, *a1_lo);
                        let wh = decode_single_vec_const::<CB>($qh);
                        *a0_hi = _mm512_fmadd_ps(wh, vx0, *a0_hi);
                        *a1_hi = _mm512_fmadd_ps(wh, vx1, *a1_hi);
                    }};
                }
                k4_m2_r!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p), _mm512_srli_epi32::<28>(z), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<12>(z), lo16),
                    0
                );
                k4_m2_r!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p), _mm512_srli_epi32::<24>(z), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<8>(z), lo16),
                    4
                );
                k4_m2_r!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p), _mm512_srli_epi32::<20>(z), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<4>(z), lo16),
                    8
                );
                k4_m2_r!(_mm512_srli_epi32::<16>(z), _mm512_and_si512(z, lo16), 12);
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k4_m2_p {
                    ($pr:expr, $o0:literal, $o1:literal, $a0:expr, $a1:expr) => {{
                        let (w0, w1) = decode_pair_vec_const::<CB>($pr);
                        *$a0 = _mm512_fmadd_ps(w0, broadcast_f32x4_ptr(xp0.add($o0)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w0, broadcast_f32x4_ptr(xp1.add($o0)), *$a1);
                        *$a0 = _mm512_fmadd_ps(w1, broadcast_f32x4_ptr(xp0.add($o1)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w1, broadcast_f32x4_ptr(xp1.add($o1)), *$a1);
                    }};
                }
                k4_m2_p!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p), _mm512_srli_epi32::<24>(z), mask20),
                    0, 4, a0_lo, a1_lo
                );
                k4_m2_p!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(p), _mm512_srli_epi32::<16>(z), mask20),
                    8, 12, a0_lo, a1_lo
                );
                k4_m2_p!(_mm512_and_si512(_mm512_srli_epi32::<8>(z), mask20), 0, 4, a0_hi, a1_hi);
                k4_m2_p!(_mm512_and_si512(z, mask20), 8, 12, a0_hi, a1_hi);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support and xp0/xp1/xp2 each point to 16 K4-permuted f32s.
    unsafe fn k4_half_m3_add<const CB: u8>(
        z: __m512i,
        p: __m512i,
        xp0: *const f32,
        xp1: *const f32,
        xp2: *const f32,
        a0_lo: &mut __m512,
        a0_hi: &mut __m512,
        a1_lo: &mut __m512,
        a1_hi: &mut __m512,
        a2_lo: &mut __m512,
        a2_hi: &mut __m512,
    ) {
        // SAFETY: Caller validated xp0/xp1/xp2 (16 f32s each) and AVX-512 support.
        unsafe {
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k4_m3_pair {
                    ($ql:expr, $qh:expr, $off:literal) => {{
                        let vx0 = broadcast_f32x4_ptr(xp0.add($off));
                        let vx1 = broadcast_f32x4_ptr(xp1.add($off));
                        let vx2 = broadcast_f32x4_ptr(xp2.add($off));
                        let wl = decode_single_vec_const::<CB>($ql);
                        *a0_lo = _mm512_fmadd_ps(wl, vx0, *a0_lo);
                        *a1_lo = _mm512_fmadd_ps(wl, vx1, *a1_lo);
                        *a2_lo = _mm512_fmadd_ps(wl, vx2, *a2_lo);
                        let wh = decode_single_vec_const::<CB>($qh);
                        *a0_hi = _mm512_fmadd_ps(wh, vx0, *a0_hi);
                        *a1_hi = _mm512_fmadd_ps(wh, vx1, *a1_hi);
                        *a2_hi = _mm512_fmadd_ps(wh, vx2, *a2_hi);
                    }};
                }
                k4_m3_pair!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p), _mm512_srli_epi32::<28>(z), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<12>(z), lo16),
                    0
                );
                k4_m3_pair!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p), _mm512_srli_epi32::<24>(z), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<8>(z), lo16),
                    4
                );
                k4_m3_pair!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p), _mm512_srli_epi32::<20>(z), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<4>(z), lo16),
                    8
                );
                k4_m3_pair!(
                    _mm512_srli_epi32::<16>(z),
                    _mm512_and_si512(z, lo16),
                    12
                );
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k4_m3_p {
                    ($pr:expr, $o0:literal, $o1:literal, $a0:expr, $a1:expr, $a2:expr) => {{
                        let (w0, w1) = decode_pair_vec_const::<CB>($pr);
                        *$a0 = _mm512_fmadd_ps(w0, broadcast_f32x4_ptr(xp0.add($o0)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w0, broadcast_f32x4_ptr(xp1.add($o0)), *$a1);
                        *$a2 = _mm512_fmadd_ps(w0, broadcast_f32x4_ptr(xp2.add($o0)), *$a2);
                        *$a0 = _mm512_fmadd_ps(w1, broadcast_f32x4_ptr(xp0.add($o1)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w1, broadcast_f32x4_ptr(xp1.add($o1)), *$a1);
                        *$a2 = _mm512_fmadd_ps(w1, broadcast_f32x4_ptr(xp2.add($o1)), *$a2);
                    }};
                }
                k4_m3_p!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p), _mm512_srli_epi32::<24>(z), mask20),
                    0, 4, a0_lo, a1_lo, a2_lo
                );
                k4_m3_p!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(p), _mm512_srli_epi32::<16>(z), mask20),
                    8, 12, a0_lo, a1_lo, a2_lo
                );
                k4_m3_p!(_mm512_and_si512(_mm512_srli_epi32::<8>(z), mask20), 0, 4, a0_hi, a1_hi, a2_hi);
                k4_m3_p!(_mm512_and_si512(z, mask20), 8, 12, a0_hi, a1_hi, a2_hi);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 64 readable bytes, and xp has 16 K23-permuted f32s.
    unsafe fn k2_tile_m1_add<const CB: u8>(
        tile_ptr: *const u8,
        xp: *const f32,
        acc_lo: &mut __m512,
        acc_hi: &mut __m512,
    ) {
        // SAFETY: Caller validated tile_ptr (64 bytes) and xp (16 f32s).
        unsafe {
            let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
            let p0 = _mm512_alignr_epi32::<15>(z0, z0);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k2_step_span {
                    ($sll:literal, $srl:literal, $xoff:literal, $acc:expr) => {{
                        let q = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<$sll>(p0),
                            _mm512_srli_epi32::<$srl>(z0),
                            lo16,
                        );
                        *$acc = _mm512_fmadd_ps(
                            decode_single_vec_const::<CB>(q),
                            broadcast_f32x2_ptr(xp.add($xoff)),
                            *$acc,
                        );
                    }};
                }
                macro_rules! k2_step_in {
                    ($srl:literal, $xoff:literal, $acc:expr) => {{
                        let q = _mm512_and_si512(_mm512_srli_epi32::<$srl>(z0), lo16);
                        *$acc = _mm512_fmadd_ps(
                            decode_single_vec_const::<CB>(q),
                            broadcast_f32x2_ptr(xp.add($xoff)),
                            *$acc,
                        );
                    }};
                }
                k2_step_span!(2, 30, 0, acc_lo);
                k2_step_span!(4, 28, 2, acc_lo);
                k2_step_span!(6, 26, 4, acc_lo);
                k2_step_span!(8, 24, 6, acc_lo);
                k2_step_span!(10, 22, 0, acc_hi);
                k2_step_span!(12, 20, 2, acc_hi);
                k2_step_span!(14, 18, 4, acc_hi);
                *acc_hi = _mm512_fmadd_ps(
                    decode_single_vec_const::<CB>(_mm512_srli_epi32::<16>(z0)),
                    broadcast_f32x2_ptr(xp.add(6)),
                    *acc_hi,
                );
                k2_step_in!(14, 8, acc_lo);
                k2_step_in!(12, 10, acc_lo);
                k2_step_in!(10, 12, acc_lo);
                k2_step_in!(8, 14, acc_lo);
                k2_step_in!(6, 8, acc_hi);
                k2_step_in!(4, 10, acc_hi);
                k2_step_in!(2, 12, acc_hi);
                *acc_hi = _mm512_fmadd_ps(
                    decode_single_vec_const::<CB>(_mm512_and_si512(z0, lo16)),
                    broadcast_f32x2_ptr(xp.add(14)),
                    *acc_hi,
                );
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k2_p_span {
                    ($sll:literal, $srl:literal, $x0:literal, $x1:literal, $acc:expr) => {{
                        let vw = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<$sll>(p0),
                            _mm512_srli_epi32::<$srl>(z0),
                            mask20,
                        );
                        let (w0, w1) = decode_pair_vec_const::<CB>(vw);
                        *$acc = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp.add($x0)), *$acc);
                        *$acc = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp.add($x1)), *$acc);
                    }};
                }
                macro_rules! k2_p_in {
                    ($srl:literal, $x0:literal, $x1:literal, $acc:expr) => {{
                        let vw = _mm512_and_si512(_mm512_srli_epi32::<$srl>(z0), mask20);
                        let (w0, w1) = decode_pair_vec_const::<CB>(vw);
                        *$acc = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp.add($x0)), *$acc);
                        *$acc = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp.add($x1)), *$acc);
                    }};
                }
                k2_p_span!(4, 28, 0, 2, acc_lo);
                k2_p_span!(8, 24, 4, 6, acc_lo);
                k2_p_span!(12, 20, 0, 2, acc_hi);
                k2_p_span!(16, 16, 4, 6, acc_hi);
                {
                    let (w0, w1) = decode_pair_vec_const::<CB>(_mm512_srli_epi32::<12>(z0));
                    *acc_lo = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp.add(8)), *acc_lo);
                    *acc_lo = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp.add(10)), *acc_lo);
                }
                k2_p_in!(8, 12, 14, acc_lo);
                k2_p_in!(4, 8, 10, acc_hi);
                {
                    let (w0, w1) = decode_pair_vec_const::<CB>(_mm512_and_si512(z0, mask20));
                    *acc_hi = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp.add(12)), *acc_hi);
                    *acc_hi = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp.add(14)), *acc_hi);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 96 readable bytes, and xp has 16 K23-permuted f32s.
    unsafe fn k3_tile_m1_add<const CB: u8>(
        tile_ptr: *const u8,
        xp: *const f32,
        acc_lo: &mut __m512,
        acc_hi: &mut __m512,
    ) {
        // SAFETY: Caller validated tile_ptr (96 bytes) and xp (16 f32s).
        unsafe {
            let (wp, wl, wh) = load_k3_wp_wl_wh(tile_ptr);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k3_s_span {
                    ($hiw:expr, $low:expr, $sll:literal, $srl:literal, $xoff:literal, $acc:expr) => {{
                        let q = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<$sll>($hiw),
                            _mm512_srli_epi32::<$srl>($low),
                            lo16,
                        );
                        *$acc = _mm512_fmadd_ps(
                            decode_single_vec_const::<CB>(q),
                            broadcast_f32x2_ptr(xp.add($xoff)),
                            *$acc,
                        );
                    }};
                }
                macro_rules! k3_s_in {
                    ($srl:literal, $xoff:literal, $acc:expr) => {{
                        let q = _mm512_and_si512(_mm512_srli_epi32::<$srl>(wl), lo16);
                        *$acc = _mm512_fmadd_ps(
                            decode_single_vec_const::<CB>(q),
                            broadcast_f32x2_ptr(xp.add($xoff)),
                            *$acc,
                        );
                    }};
                }
                k3_s_span!(wp, wl, 3, 29, 0, acc_lo);
                k3_s_span!(wp, wl, 6, 26, 2, acc_lo);
                k3_s_span!(wp, wl, 9, 23, 4, acc_lo);
                k3_s_span!(wp, wl, 12, 20, 6, acc_lo);
                k3_s_span!(wp, wl, 15, 17, 0, acc_hi);
                k3_s_in!(14, 2, acc_hi);
                k3_s_in!(11, 4, acc_hi);
                k3_s_in!(8, 6, acc_hi);
                k3_s_in!(5, 8, acc_lo);
                k3_s_in!(2, 10, acc_lo);
                k3_s_span!(wl, wh, 1, 31, 12, acc_lo);
                k3_s_span!(wl, wh, 4, 28, 14, acc_lo);
                k3_s_span!(wl, wh, 7, 25, 8, acc_hi);
                k3_s_span!(wl, wh, 10, 22, 10, acc_hi);
                k3_s_span!(wl, wh, 13, 19, 12, acc_hi);
                *acc_hi = _mm512_fmadd_ps(
                    decode_single_vec_const::<CB>(_mm512_srli_epi32::<16>(wh)),
                    broadcast_f32x2_ptr(xp.add(14)),
                    *acc_hi,
                );
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k3_p_span {
                    ($hiw:expr, $low:expr, $sll:literal, $srl:literal, $x0:literal, $x1:literal, $acc:expr) => {{
                        let vw = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<$sll>($hiw),
                            _mm512_srli_epi32::<$srl>($low),
                            mask20,
                        );
                        let (w0, w1) = decode_pair_vec_const::<CB>(vw);
                        *$acc = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp.add($x0)), *$acc);
                        *$acc = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp.add($x1)), *$acc);
                    }};
                }
                macro_rules! k3_p_in {
                    ($srl:literal, $x0:literal, $x1:literal, $acc:expr) => {{
                        let vw = _mm512_and_si512(_mm512_srli_epi32::<$srl>(wl), mask20);
                        let (w0, w1) = decode_pair_vec_const::<CB>(vw);
                        *$acc = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp.add($x0)), *$acc);
                        *$acc = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp.add($x1)), *$acc);
                    }};
                }
                k3_p_span!(wp, wl, 6, 26, 0, 2, acc_lo);
                k3_p_span!(wp, wl, 12, 20, 4, 6, acc_lo);
                k3_p_span!(wp, wl, 18, 14, 0, 2, acc_hi);
                k3_p_in!(8, 4, 6, acc_hi);
                k3_p_in!(2, 8, 10, acc_lo);
                k3_p_span!(wl, wh, 4, 28, 12, 14, acc_lo);
                k3_p_span!(wl, wh, 10, 22, 8, 10, acc_hi);
                k3_p_span!(wl, wh, 16, 16, 12, 14, acc_hi);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 64 readable bytes, and xp0/xp1 each have 16 K23-permuted f32s.
    unsafe fn k2_tile_m2_add<const CB: u8>(
        tile_ptr: *const u8,
        xp0: *const f32,
        xp1: *const f32,
        a0_lo: &mut __m512,
        a0_hi: &mut __m512,
        a1_lo: &mut __m512,
        a1_hi: &mut __m512,
    ) {
        // SAFETY: Caller validated tile_ptr (64 bytes) and xp0/xp1 (16 f32s each).
        unsafe {
            let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
            let p0 = _mm512_alignr_epi32::<15>(z0, z0);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k2m2_s {
                    ($q:expr, $xoff:literal, $a0:expr, $a1:expr) => {{
                        let w = decode_single_vec_const::<CB>($q);
                        *$a0 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp0.add($xoff)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp1.add($xoff)), *$a1);
                    }};
                }
                k2m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<2>(p0), _mm512_srli_epi32::<30>(z0), lo16), 0, a0_lo, a1_lo);
                k2m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p0), _mm512_srli_epi32::<28>(z0), lo16), 2, a0_lo, a1_lo);
                k2m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<6>(p0), _mm512_srli_epi32::<26>(z0), lo16), 4, a0_lo, a1_lo);
                k2m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p0), _mm512_srli_epi32::<24>(z0), lo16), 6, a0_lo, a1_lo);
                k2m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<10>(p0), _mm512_srli_epi32::<22>(z0), lo16), 0, a0_hi, a1_hi);
                k2m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p0), _mm512_srli_epi32::<20>(z0), lo16), 2, a0_hi, a1_hi);
                k2m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<14>(p0), _mm512_srli_epi32::<18>(z0), lo16), 4, a0_hi, a1_hi);
                k2m2_s!(_mm512_srli_epi32::<16>(z0), 6, a0_hi, a1_hi);
                k2m2_s!(_mm512_and_si512(_mm512_srli_epi32::<14>(z0), lo16), 8, a0_lo, a1_lo);
                k2m2_s!(_mm512_and_si512(_mm512_srli_epi32::<12>(z0), lo16), 10, a0_lo, a1_lo);
                k2m2_s!(_mm512_and_si512(_mm512_srli_epi32::<10>(z0), lo16), 12, a0_lo, a1_lo);
                k2m2_s!(_mm512_and_si512(_mm512_srli_epi32::<8>(z0), lo16), 14, a0_lo, a1_lo);
                k2m2_s!(_mm512_and_si512(_mm512_srli_epi32::<6>(z0), lo16), 8, a0_hi, a1_hi);
                k2m2_s!(_mm512_and_si512(_mm512_srli_epi32::<4>(z0), lo16), 10, a0_hi, a1_hi);
                k2m2_s!(_mm512_and_si512(_mm512_srli_epi32::<2>(z0), lo16), 12, a0_hi, a1_hi);
                k2m2_s!(_mm512_and_si512(z0, lo16), 14, a0_hi, a1_hi);
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k2m2_p {
                    ($vw:expr, $x0:literal, $x1:literal, $a0:expr, $a1:expr) => {{
                        let (w0, w1) = decode_pair_vec_const::<CB>($vw);
                        *$a0 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp0.add($x0)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp1.add($x0)), *$a1);
                        *$a0 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp0.add($x1)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp1.add($x1)), *$a1);
                    }};
                }
                k2m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p0), _mm512_srli_epi32::<28>(z0), mask20), 0, 2, a0_lo, a1_lo);
                k2m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p0), _mm512_srli_epi32::<24>(z0), mask20), 4, 6, a0_lo, a1_lo);
                k2m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p0), _mm512_srli_epi32::<20>(z0), mask20), 0, 2, a0_hi, a1_hi);
                k2m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(p0), _mm512_srli_epi32::<16>(z0), mask20), 4, 6, a0_hi, a1_hi);
                k2m2_p!(_mm512_srli_epi32::<12>(z0), 8, 10, a0_lo, a1_lo);
                k2m2_p!(_mm512_and_si512(_mm512_srli_epi32::<8>(z0), mask20), 12, 14, a0_lo, a1_lo);
                k2m2_p!(_mm512_and_si512(_mm512_srli_epi32::<4>(z0), mask20), 8, 10, a0_hi, a1_hi);
                k2m2_p!(_mm512_and_si512(z0, mask20), 12, 14, a0_hi, a1_hi);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 64 readable bytes, and xp0/xp1/xp2 each have 16 K23-permuted f32s.
    unsafe fn k2_tile_m3_add<const CB: u8>(
        tile_ptr: *const u8,
        xp0: *const f32,
        xp1: *const f32,
        xp2: *const f32,
        a0_lo: &mut __m512,
        a0_hi: &mut __m512,
        a1_lo: &mut __m512,
        a1_hi: &mut __m512,
        a2_lo: &mut __m512,
        a2_hi: &mut __m512,
    ) {
        // SAFETY: Caller validated tile_ptr (64 bytes) and xp0/xp1/xp2 (16 f32s each).
        unsafe {
            let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
            let p0 = _mm512_alignr_epi32::<15>(z0, z0);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k2m3_s {
                    ($q:expr, $xoff:literal, $a0:expr, $a1:expr, $a2:expr) => {{
                        let w = decode_single_vec_const::<CB>($q);
                        *$a0 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp0.add($xoff)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp1.add($xoff)), *$a1);
                        *$a2 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp2.add($xoff)), *$a2);
                    }};
                }
                k2m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<2>(p0), _mm512_srli_epi32::<30>(z0), lo16), 0, a0_lo, a1_lo, a2_lo);
                k2m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p0), _mm512_srli_epi32::<28>(z0), lo16), 2, a0_lo, a1_lo, a2_lo);
                k2m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<6>(p0), _mm512_srli_epi32::<26>(z0), lo16), 4, a0_lo, a1_lo, a2_lo);
                k2m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p0), _mm512_srli_epi32::<24>(z0), lo16), 6, a0_lo, a1_lo, a2_lo);
                k2m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<10>(p0), _mm512_srli_epi32::<22>(z0), lo16), 0, a0_hi, a1_hi, a2_hi);
                k2m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p0), _mm512_srli_epi32::<20>(z0), lo16), 2, a0_hi, a1_hi, a2_hi);
                k2m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<14>(p0), _mm512_srli_epi32::<18>(z0), lo16), 4, a0_hi, a1_hi, a2_hi);
                k2m3_s!(_mm512_srli_epi32::<16>(z0), 6, a0_hi, a1_hi, a2_hi);
                k2m3_s!(_mm512_and_si512(_mm512_srli_epi32::<14>(z0), lo16), 8, a0_lo, a1_lo, a2_lo);
                k2m3_s!(_mm512_and_si512(_mm512_srli_epi32::<12>(z0), lo16), 10, a0_lo, a1_lo, a2_lo);
                k2m3_s!(_mm512_and_si512(_mm512_srli_epi32::<10>(z0), lo16), 12, a0_lo, a1_lo, a2_lo);
                k2m3_s!(_mm512_and_si512(_mm512_srli_epi32::<8>(z0), lo16), 14, a0_lo, a1_lo, a2_lo);
                k2m3_s!(_mm512_and_si512(_mm512_srli_epi32::<6>(z0), lo16), 8, a0_hi, a1_hi, a2_hi);
                k2m3_s!(_mm512_and_si512(_mm512_srli_epi32::<4>(z0), lo16), 10, a0_hi, a1_hi, a2_hi);
                k2m3_s!(_mm512_and_si512(_mm512_srli_epi32::<2>(z0), lo16), 12, a0_hi, a1_hi, a2_hi);
                k2m3_s!(_mm512_and_si512(z0, lo16), 14, a0_hi, a1_hi, a2_hi);
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k2m3_p {
                    ($vw:expr, $x0:literal, $x1:literal, $a0:expr, $a1:expr, $a2:expr) => {{
                        let (w0, w1) = decode_pair_vec_const::<CB>($vw);
                        *$a0 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp0.add($x0)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp1.add($x0)), *$a1);
                        *$a2 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp2.add($x0)), *$a2);
                        *$a0 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp0.add($x1)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp1.add($x1)), *$a1);
                        *$a2 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp2.add($x1)), *$a2);
                    }};
                }
                k2m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p0), _mm512_srli_epi32::<28>(z0), mask20), 0, 2, a0_lo, a1_lo, a2_lo);
                k2m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p0), _mm512_srli_epi32::<24>(z0), mask20), 4, 6, a0_lo, a1_lo, a2_lo);
                k2m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p0), _mm512_srli_epi32::<20>(z0), mask20), 0, 2, a0_hi, a1_hi, a2_hi);
                k2m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(p0), _mm512_srli_epi32::<16>(z0), mask20), 4, 6, a0_hi, a1_hi, a2_hi);
                k2m3_p!(_mm512_srli_epi32::<12>(z0), 8, 10, a0_lo, a1_lo, a2_lo);
                k2m3_p!(_mm512_and_si512(_mm512_srli_epi32::<8>(z0), mask20), 12, 14, a0_lo, a1_lo, a2_lo);
                k2m3_p!(_mm512_and_si512(_mm512_srli_epi32::<4>(z0), mask20), 8, 10, a0_hi, a1_hi, a2_hi);
                k2m3_p!(_mm512_and_si512(z0, mask20), 12, 14, a0_hi, a1_hi, a2_hi);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 96 readable bytes, and xp0/xp1 each have 16 K23-permuted f32s.
    unsafe fn k3_tile_m2_add<const CB: u8>(
        tile_ptr: *const u8,
        xp0: *const f32,
        xp1: *const f32,
        a0_lo: &mut __m512,
        a0_hi: &mut __m512,
        a1_lo: &mut __m512,
        a1_hi: &mut __m512,
    ) {
        // SAFETY: Caller validated tile_ptr (96 bytes) and xp0/xp1 (16 f32s each).
        unsafe {
            let (wp, wl, wh) = load_k3_wp_wl_wh(tile_ptr);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k3m2_s {
                    ($q:expr, $xoff:literal, $a0:expr, $a1:expr) => {{
                        let w = decode_single_vec_const::<CB>($q);
                        *$a0 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp0.add($xoff)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp1.add($xoff)), *$a1);
                    }};
                }
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<3>(wp), _mm512_srli_epi32::<29>(wl), lo16), 0, a0_lo, a1_lo);
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<6>(wp), _mm512_srli_epi32::<26>(wl), lo16), 2, a0_lo, a1_lo);
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<9>(wp), _mm512_srli_epi32::<23>(wl), lo16), 4, a0_lo, a1_lo);
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(wp), _mm512_srli_epi32::<20>(wl), lo16), 6, a0_lo, a1_lo);
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<15>(wp), _mm512_srli_epi32::<17>(wl), lo16), 0, a0_hi, a1_hi);
                k3m2_s!(_mm512_and_si512(_mm512_srli_epi32::<14>(wl), lo16), 2, a0_hi, a1_hi);
                k3m2_s!(_mm512_and_si512(_mm512_srli_epi32::<11>(wl), lo16), 4, a0_hi, a1_hi);
                k3m2_s!(_mm512_and_si512(_mm512_srli_epi32::<8>(wl), lo16), 6, a0_hi, a1_hi);
                k3m2_s!(_mm512_and_si512(_mm512_srli_epi32::<5>(wl), lo16), 8, a0_lo, a1_lo);
                k3m2_s!(_mm512_and_si512(_mm512_srli_epi32::<2>(wl), lo16), 10, a0_lo, a1_lo);
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<1>(wl), _mm512_srli_epi32::<31>(wh), lo16), 12, a0_lo, a1_lo);
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(wl), _mm512_srli_epi32::<28>(wh), lo16), 14, a0_lo, a1_lo);
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<7>(wl), _mm512_srli_epi32::<25>(wh), lo16), 8, a0_hi, a1_hi);
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<10>(wl), _mm512_srli_epi32::<22>(wh), lo16), 10, a0_hi, a1_hi);
                k3m2_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<13>(wl), _mm512_srli_epi32::<19>(wh), lo16), 12, a0_hi, a1_hi);
                k3m2_s!(_mm512_srli_epi32::<16>(wh), 14, a0_hi, a1_hi);
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k3m2_p {
                    ($vw:expr, $x0:literal, $x1:literal, $a0:expr, $a1:expr) => {{
                        let (w0, w1) = decode_pair_vec_const::<CB>($vw);
                        *$a0 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp0.add($x0)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp1.add($x0)), *$a1);
                        *$a0 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp0.add($x1)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp1.add($x1)), *$a1);
                    }};
                }
                k3m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<6>(wp), _mm512_srli_epi32::<26>(wl), mask20), 0, 2, a0_lo, a1_lo);
                k3m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(wp), _mm512_srli_epi32::<20>(wl), mask20), 4, 6, a0_lo, a1_lo);
                k3m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<18>(wp), _mm512_srli_epi32::<14>(wl), mask20), 0, 2, a0_hi, a1_hi);
                k3m2_p!(_mm512_and_si512(_mm512_srli_epi32::<8>(wl), mask20), 4, 6, a0_hi, a1_hi);
                k3m2_p!(_mm512_and_si512(_mm512_srli_epi32::<2>(wl), mask20), 8, 10, a0_lo, a1_lo);
                k3m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(wl), _mm512_srli_epi32::<28>(wh), mask20), 12, 14, a0_lo, a1_lo);
                k3m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<10>(wl), _mm512_srli_epi32::<22>(wh), mask20), 8, 10, a0_hi, a1_hi);
                k3m2_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(wl), _mm512_srli_epi32::<16>(wh), mask20), 12, 14, a0_hi, a1_hi);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 96 readable bytes, and xp0/xp1/xp2 each have 16 K23-permuted f32s.
    unsafe fn k3_tile_m3_add<const CB: u8>(
        tile_ptr: *const u8,
        xp0: *const f32,
        xp1: *const f32,
        xp2: *const f32,
        a0_lo: &mut __m512,
        a0_hi: &mut __m512,
        a1_lo: &mut __m512,
        a1_hi: &mut __m512,
        a2_lo: &mut __m512,
        a2_hi: &mut __m512,
    ) {
        // SAFETY: Caller validated tile_ptr (96 bytes) and xp0/xp1/xp2 (16 f32s each).
        unsafe {
            let (wp, wl, wh) = load_k3_wp_wl_wh(tile_ptr);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k3m3_s {
                    ($q:expr, $xoff:literal, $a0:expr, $a1:expr, $a2:expr) => {{
                        let w = decode_single_vec_const::<CB>($q);
                        *$a0 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp0.add($xoff)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp1.add($xoff)), *$a1);
                        *$a2 = _mm512_fmadd_ps(w, broadcast_f32x2_ptr(xp2.add($xoff)), *$a2);
                    }};
                }
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<3>(wp), _mm512_srli_epi32::<29>(wl), lo16), 0, a0_lo, a1_lo, a2_lo);
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<6>(wp), _mm512_srli_epi32::<26>(wl), lo16), 2, a0_lo, a1_lo, a2_lo);
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<9>(wp), _mm512_srli_epi32::<23>(wl), lo16), 4, a0_lo, a1_lo, a2_lo);
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(wp), _mm512_srli_epi32::<20>(wl), lo16), 6, a0_lo, a1_lo, a2_lo);
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<15>(wp), _mm512_srli_epi32::<17>(wl), lo16), 0, a0_hi, a1_hi, a2_hi);
                k3m3_s!(_mm512_and_si512(_mm512_srli_epi32::<14>(wl), lo16), 2, a0_hi, a1_hi, a2_hi);
                k3m3_s!(_mm512_and_si512(_mm512_srli_epi32::<11>(wl), lo16), 4, a0_hi, a1_hi, a2_hi);
                k3m3_s!(_mm512_and_si512(_mm512_srli_epi32::<8>(wl), lo16), 6, a0_hi, a1_hi, a2_hi);
                k3m3_s!(_mm512_and_si512(_mm512_srli_epi32::<5>(wl), lo16), 8, a0_lo, a1_lo, a2_lo);
                k3m3_s!(_mm512_and_si512(_mm512_srli_epi32::<2>(wl), lo16), 10, a0_lo, a1_lo, a2_lo);
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<1>(wl), _mm512_srli_epi32::<31>(wh), lo16), 12, a0_lo, a1_lo, a2_lo);
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(wl), _mm512_srli_epi32::<28>(wh), lo16), 14, a0_lo, a1_lo, a2_lo);
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<7>(wl), _mm512_srli_epi32::<25>(wh), lo16), 8, a0_hi, a1_hi, a2_hi);
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<10>(wl), _mm512_srli_epi32::<22>(wh), lo16), 10, a0_hi, a1_hi, a2_hi);
                k3m3_s!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<13>(wl), _mm512_srli_epi32::<19>(wh), lo16), 12, a0_hi, a1_hi, a2_hi);
                k3m3_s!(_mm512_srli_epi32::<16>(wh), 14, a0_hi, a1_hi, a2_hi);
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k3m3_p {
                    ($vw:expr, $x0:literal, $x1:literal, $a0:expr, $a1:expr, $a2:expr) => {{
                        let (w0, w1) = decode_pair_vec_const::<CB>($vw);
                        *$a0 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp0.add($x0)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp1.add($x0)), *$a1);
                        *$a2 = _mm512_fmadd_ps(w0, broadcast_f32x2_ptr(xp2.add($x0)), *$a2);
                        *$a0 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp0.add($x1)), *$a0);
                        *$a1 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp1.add($x1)), *$a1);
                        *$a2 = _mm512_fmadd_ps(w1, broadcast_f32x2_ptr(xp2.add($x1)), *$a2);
                    }};
                }
                k3m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<6>(wp), _mm512_srli_epi32::<26>(wl), mask20), 0, 2, a0_lo, a1_lo, a2_lo);
                k3m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(wp), _mm512_srli_epi32::<20>(wl), mask20), 4, 6, a0_lo, a1_lo, a2_lo);
                k3m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<18>(wp), _mm512_srli_epi32::<14>(wl), mask20), 0, 2, a0_hi, a1_hi, a2_hi);
                k3m3_p!(_mm512_and_si512(_mm512_srli_epi32::<8>(wl), mask20), 4, 6, a0_hi, a1_hi, a2_hi);
                k3m3_p!(_mm512_and_si512(_mm512_srli_epi32::<2>(wl), mask20), 8, 10, a0_lo, a1_lo, a2_lo);
                k3m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(wl), _mm512_srli_epi32::<28>(wh), mask20), 12, 14, a0_lo, a1_lo, a2_lo);
                k3m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<10>(wl), _mm512_srli_epi32::<22>(wh), mask20), 8, 10, a0_hi, a1_hi, a2_hi);
                k3m3_p!(_mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(wl), _mm512_srli_epi32::<16>(wh), mask20), 12, 14, a0_hi, a1_hi, a2_hi);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 128 readable bytes, and w_dec has 256 writable f32s.
    unsafe fn decode_tile_k4_to_wdec<const CB: u8>(tile_ptr: *const u8, w_dec: *mut f32) {
        // SAFETY: Caller validated tile_ptr (128 bytes) and w_dec (256 f32s).
        unsafe {
            let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
            let z1 = _mm512_loadu_si512(tile_ptr.add(64) as *const __m512i);
            let p0 = _mm512_alignr_epi32::<15>(z0, z1);
            let p1 = _mm512_alignr_epi32::<15>(z1, z0);
            macro_rules! emit_k4_half {
                ($z:expr, $p:expr, $lo_base:literal, $hi_base:literal) => {{
                    if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                        let lo16 = _mm512_set1_epi32(0x0000_ffff);
                        let q0 = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<4>($p),
                            _mm512_srli_epi32::<28>($z),
                            lo16,
                        );
                        _mm512_storeu_ps(w_dec.add($lo_base), decode_single_vec_const::<CB>(q0));
                        let q1 = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<8>($p),
                            _mm512_srli_epi32::<24>($z),
                            lo16,
                        );
                        _mm512_storeu_ps(
                            w_dec.add($lo_base + 16),
                            decode_single_vec_const::<CB>(q1),
                        );
                        let q2 = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<12>($p),
                            _mm512_srli_epi32::<20>($z),
                            lo16,
                        );
                        _mm512_storeu_ps(
                            w_dec.add($lo_base + 32),
                            decode_single_vec_const::<CB>(q2),
                        );
                        let q3 = _mm512_srli_epi32::<16>($z);
                        _mm512_storeu_ps(
                            w_dec.add($lo_base + 48),
                            decode_single_vec_const::<CB>(q3),
                        );
                        let q4 = _mm512_and_si512(_mm512_srli_epi32::<12>($z), lo16);
                        _mm512_storeu_ps(w_dec.add($hi_base), decode_single_vec_const::<CB>(q4));
                        let q5 = _mm512_and_si512(_mm512_srli_epi32::<8>($z), lo16);
                        _mm512_storeu_ps(
                            w_dec.add($hi_base + 16),
                            decode_single_vec_const::<CB>(q5),
                        );
                        let q6 = _mm512_and_si512(_mm512_srli_epi32::<4>($z), lo16);
                        _mm512_storeu_ps(
                            w_dec.add($hi_base + 32),
                            decode_single_vec_const::<CB>(q6),
                        );
                        let q7 = _mm512_and_si512($z, lo16);
                        _mm512_storeu_ps(
                            w_dec.add($hi_base + 48),
                            decode_single_vec_const::<CB>(q7),
                        );
                    } else {
                        let mask20 = _mm512_set1_epi32(0x000f_ffff);
                        let pr0 = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<8>($p),
                            _mm512_srli_epi32::<24>($z),
                            mask20,
                        );
                        let (w0, w1) = decode_pair_vec_const::<CB>(pr0);
                        _mm512_storeu_ps(w_dec.add($lo_base), w0);
                        _mm512_storeu_ps(w_dec.add($lo_base + 16), w1);
                        let pr1 = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<16>($p),
                            _mm512_srli_epi32::<16>($z),
                            mask20,
                        );
                        let (w2, w3) = decode_pair_vec_const::<CB>(pr1);
                        _mm512_storeu_ps(w_dec.add($lo_base + 32), w2);
                        _mm512_storeu_ps(w_dec.add($lo_base + 48), w3);
                        let pr2 = _mm512_and_si512(_mm512_srli_epi32::<8>($z), mask20);
                        let (w4, w5) = decode_pair_vec_const::<CB>(pr2);
                        _mm512_storeu_ps(w_dec.add($hi_base), w4);
                        _mm512_storeu_ps(w_dec.add($hi_base + 16), w5);
                        let pr3 = _mm512_and_si512($z, mask20);
                        let (w6, w7) = decode_pair_vec_const::<CB>(pr3);
                        _mm512_storeu_ps(w_dec.add($hi_base + 32), w6);
                        _mm512_storeu_ps(w_dec.add($hi_base + 48), w7);
                    }
                }};
            }
            emit_k4_half!(z0, p0, 0, 128);
            emit_k4_half!(z1, p1, 64, 192);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 64 readable bytes, and w_dec has 256 writable f32s.
    unsafe fn decode_tile_k2_to_wdec<const CB: u8>(tile_ptr: *const u8, w_dec: *mut f32) {
        // SAFETY: Caller validated tile_ptr (64 bytes) and w_dec (256 f32s).
        unsafe {
            let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
            let p0 = _mm512_alignr_epi32::<15>(z0, z0);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k2d_span {
                    ($sll:literal, $srl:literal, $dst:literal) => {{
                        let q = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<$sll>(p0),
                            _mm512_srli_epi32::<$srl>(z0),
                            lo16,
                        );
                        _mm512_storeu_ps(w_dec.add($dst), decode_single_vec_const::<CB>(q));
                    }};
                }
                macro_rules! k2d_in {
                    ($srl:literal, $dst:literal) => {{
                        let q = _mm512_and_si512(_mm512_srli_epi32::<$srl>(z0), lo16);
                        _mm512_storeu_ps(w_dec.add($dst), decode_single_vec_const::<CB>(q));
                    }};
                }
                k2d_span!(2, 30, 0);
                k2d_span!(4, 28, 16);
                k2d_span!(6, 26, 32);
                k2d_span!(8, 24, 48);
                k2d_span!(10, 22, 128);
                k2d_span!(12, 20, 144);
                k2d_span!(14, 18, 160);
                _mm512_storeu_ps(
                    w_dec.add(176),
                    decode_single_vec_const::<CB>(_mm512_srli_epi32::<16>(z0)),
                );
                k2d_in!(14, 64);
                k2d_in!(12, 80);
                k2d_in!(10, 96);
                k2d_in!(8, 112);
                k2d_in!(6, 192);
                k2d_in!(4, 208);
                k2d_in!(2, 224);
                _mm512_storeu_ps(
                    w_dec.add(240),
                    decode_single_vec_const::<CB>(_mm512_and_si512(z0, lo16)),
                );
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k2dp_span {
                    ($sll:literal, $srl:literal, $d0:literal, $d1:literal) => {{
                        let vw = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<$sll>(p0),
                            _mm512_srli_epi32::<$srl>(z0),
                            mask20,
                        );
                        let (w0, w1) = decode_pair_vec_const::<CB>(vw);
                        _mm512_storeu_ps(w_dec.add($d0), w0);
                        _mm512_storeu_ps(w_dec.add($d1), w1);
                    }};
                }
                macro_rules! k2dp_in {
                    ($srl:literal, $d0:literal, $d1:literal) => {{
                        let vw = _mm512_and_si512(_mm512_srli_epi32::<$srl>(z0), mask20);
                        let (w0, w1) = decode_pair_vec_const::<CB>(vw);
                        _mm512_storeu_ps(w_dec.add($d0), w0);
                        _mm512_storeu_ps(w_dec.add($d1), w1);
                    }};
                }
                k2dp_span!(4, 28, 0, 16);
                k2dp_span!(8, 24, 32, 48);
                k2dp_span!(12, 20, 128, 144);
                k2dp_span!(16, 16, 160, 176);
                {
                    let (w0, w1) = decode_pair_vec_const::<CB>(_mm512_srli_epi32::<12>(z0));
                    _mm512_storeu_ps(w_dec.add(64), w0);
                    _mm512_storeu_ps(w_dec.add(80), w1);
                }
                k2dp_in!(8, 96, 112);
                k2dp_in!(4, 192, 208);
                {
                    let (w0, w1) = decode_pair_vec_const::<CB>(_mm512_and_si512(z0, mask20));
                    _mm512_storeu_ps(w_dec.add(224), w0);
                    _mm512_storeu_ps(w_dec.add(240), w1);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 96 readable bytes, and w_dec has 256 writable f32s.
    unsafe fn decode_tile_k3_to_wdec<const CB: u8>(tile_ptr: *const u8, w_dec: *mut f32) {
        // SAFETY: Caller validated tile_ptr (96 bytes) and w_dec (256 f32s).
        unsafe {
            let (wp, wl, wh) = load_k3_wp_wl_wh(tile_ptr);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k3d_span {
                    ($hiw:expr, $low:expr, $sll:literal, $srl:literal, $dst:literal) => {{
                        let q = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<$sll>($hiw),
                            _mm512_srli_epi32::<$srl>($low),
                            lo16,
                        );
                        _mm512_storeu_ps(w_dec.add($dst), decode_single_vec_const::<CB>(q));
                    }};
                }
                macro_rules! k3d_in {
                    ($srl:literal, $dst:literal) => {{
                        let q = _mm512_and_si512(_mm512_srli_epi32::<$srl>(wl), lo16);
                        _mm512_storeu_ps(w_dec.add($dst), decode_single_vec_const::<CB>(q));
                    }};
                }
                k3d_span!(wp, wl, 3, 29, 0);
                k3d_span!(wp, wl, 6, 26, 16);
                k3d_span!(wp, wl, 9, 23, 32);
                k3d_span!(wp, wl, 12, 20, 48);
                k3d_span!(wp, wl, 15, 17, 128);
                k3d_in!(14, 144);
                k3d_in!(11, 160);
                k3d_in!(8, 176);
                k3d_in!(5, 64);
                k3d_in!(2, 80);
                k3d_span!(wl, wh, 1, 31, 96);
                k3d_span!(wl, wh, 4, 28, 112);
                k3d_span!(wl, wh, 7, 25, 192);
                k3d_span!(wl, wh, 10, 22, 208);
                k3d_span!(wl, wh, 13, 19, 224);
                _mm512_storeu_ps(
                    w_dec.add(240),
                    decode_single_vec_const::<CB>(_mm512_srli_epi32::<16>(wh)),
                );
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k3dp_span {
                    ($hiw:expr, $low:expr, $sll:literal, $srl:literal, $d0:literal, $d1:literal) => {{
                        let vw = _mm512_ternarylogic_epi32::<0xA8>(
                            _mm512_slli_epi32::<$sll>($hiw),
                            _mm512_srli_epi32::<$srl>($low),
                            mask20,
                        );
                        let (w0, w1) = decode_pair_vec_const::<CB>(vw);
                        _mm512_storeu_ps(w_dec.add($d0), w0);
                        _mm512_storeu_ps(w_dec.add($d1), w1);
                    }};
                }
                macro_rules! k3dp_in {
                    ($srl:literal, $d0:literal, $d1:literal) => {{
                        let vw = _mm512_and_si512(_mm512_srli_epi32::<$srl>(wl), mask20);
                        let (w0, w1) = decode_pair_vec_const::<CB>(vw);
                        _mm512_storeu_ps(w_dec.add($d0), w0);
                        _mm512_storeu_ps(w_dec.add($d1), w1);
                    }};
                }
                k3dp_span!(wp, wl, 6, 26, 0, 16);
                k3dp_span!(wp, wl, 12, 20, 32, 48);
                k3dp_span!(wp, wl, 18, 14, 128, 144);
                k3dp_in!(8, 160, 176);
                k3dp_in!(2, 64, 80);
                k3dp_span!(wl, wh, 4, 28, 96, 112);
                k3dp_span!(wl, wh, 10, 22, 192, 208);
                k3dp_span!(wl, wh, 16, 16, 224, 240);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 128 readable bytes, and w_i16 has 256 writable i16s.
    unsafe fn decode_tile_k4_to_w_i16<const CB: u8>(tile_ptr: *const u8, w_i16: *mut i16) {
        // SAFETY: Caller validated tile_ptr (128 bytes) and w_i16 (256 i16s = 512 bytes).
        unsafe {
            let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
            let z1 = _mm512_loadu_si512(tile_ptr.add(64) as *const __m512i);
            let p0 = _mm512_alignr_epi32::<15>(z0, z1);
            let p1 = _mm512_alignr_epi32::<15>(z1, z0);
            let v512 = _mm512_set1_ps(512.0f32);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k4i_pack {
                    ($qa:expr, $qb:expr, $dst:literal) => {{
                        let ia = _mm512_cvtps_epi32(_mm512_mul_ps(decode_single_vec_const::<CB>($qa), v512));
                        let ib = _mm512_cvtps_epi32(_mm512_mul_ps(decode_single_vec_const::<CB>($qb), v512));
                        _mm512_storeu_si512(w_i16.add($dst) as *mut __m512i, _mm512_packs_epi32(ia, ib));
                    }};
                }
                k4i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p0), _mm512_srli_epi32::<28>(z0), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p1), _mm512_srli_epi32::<28>(z1), lo16),
                    0
                );
                k4i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p0), _mm512_srli_epi32::<24>(z0), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p1), _mm512_srli_epi32::<24>(z1), lo16),
                    32
                );
                k4i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p0), _mm512_srli_epi32::<20>(z0), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p1), _mm512_srli_epi32::<20>(z1), lo16),
                    64
                );
                k4i_pack!(_mm512_srli_epi32::<16>(z0), _mm512_srli_epi32::<16>(z1), 96);
                k4i_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<12>(z0), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<12>(z1), lo16),
                    128
                );
                k4i_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<8>(z0), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<8>(z1), lo16),
                    160
                );
                k4i_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<4>(z0), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<4>(z1), lo16),
                    192
                );
                k4i_pack!(_mm512_and_si512(z0, lo16), _mm512_and_si512(z1, lo16), 224);
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k4ip_pack {
                    ($pra:expr, $prb:expr, $d0:literal, $d1:literal) => {{
                        let (wa0, wa1) = decode_pair_vec_const::<CB>($pra);
                        let (wb0, wb1) = decode_pair_vec_const::<CB>($prb);
                        let ia0 = _mm512_cvtps_epi32(_mm512_mul_ps(wa0, v512));
                        let ib0 = _mm512_cvtps_epi32(_mm512_mul_ps(wb0, v512));
                        _mm512_storeu_si512(w_i16.add($d0) as *mut __m512i, _mm512_packs_epi32(ia0, ib0));
                        let ia1 = _mm512_cvtps_epi32(_mm512_mul_ps(wa1, v512));
                        let ib1 = _mm512_cvtps_epi32(_mm512_mul_ps(wb1, v512));
                        _mm512_storeu_si512(w_i16.add($d1) as *mut __m512i, _mm512_packs_epi32(ia1, ib1));
                    }};
                }
                k4ip_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p0), _mm512_srli_epi32::<24>(z0), mask20),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p1), _mm512_srli_epi32::<24>(z1), mask20),
                    0, 32
                );
                k4ip_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(p0), _mm512_srli_epi32::<16>(z0), mask20),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(p1), _mm512_srli_epi32::<16>(z1), mask20),
                    64, 96
                );
                k4ip_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<8>(z0), mask20),
                    _mm512_and_si512(_mm512_srli_epi32::<8>(z1), mask20),
                    128, 160
                );
                k4ip_pack!(
                    _mm512_and_si512(z0, mask20),
                    _mm512_and_si512(z1, mask20),
                    192, 224
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 64 readable bytes, and w_i16 has 256 writable i16s.
    unsafe fn decode_tile_k2_to_w_i16<const CB: u8>(tile_ptr: *const u8, w_i16: *mut i16) {
        // SAFETY: Caller validated tile_ptr (64 bytes) and w_i16 (256 i16s).
        unsafe {
            let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
            let p0 = _mm512_alignr_epi32::<15>(z0, z0);
            let v512 = _mm512_set1_ps(512.0f32);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k2i_pack {
                    ($ql:expr, $qh:expr, $dst:literal) => {{
                        let il = _mm512_cvtps_epi32(_mm512_mul_ps(decode_single_vec_const::<CB>($ql), v512));
                        let ih = _mm512_cvtps_epi32(_mm512_mul_ps(decode_single_vec_const::<CB>($qh), v512));
                        _mm512_storeu_si512(w_i16.add($dst) as *mut __m512i, _mm512_packs_epi32(il, ih));
                    }};
                }
                k2i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<2>(p0), _mm512_srli_epi32::<30>(z0), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<10>(p0), _mm512_srli_epi32::<22>(z0), lo16),
                    0
                );
                k2i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p0), _mm512_srli_epi32::<28>(z0), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p0), _mm512_srli_epi32::<20>(z0), lo16),
                    32
                );
                k2i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<6>(p0), _mm512_srli_epi32::<26>(z0), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<14>(p0), _mm512_srli_epi32::<18>(z0), lo16),
                    64
                );
                k2i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p0), _mm512_srli_epi32::<24>(z0), lo16),
                    _mm512_srli_epi32::<16>(z0),
                    96
                );
                k2i_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<14>(z0), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<6>(z0), lo16),
                    128
                );
                k2i_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<12>(z0), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<4>(z0), lo16),
                    160
                );
                k2i_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<10>(z0), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<2>(z0), lo16),
                    192
                );
                k2i_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<8>(z0), lo16),
                    _mm512_and_si512(z0, lo16),
                    224
                );
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k2ip_pack {
                    ($vwl:expr, $vwh:expr, $d0:literal, $d1:literal) => {{
                        let (wl0, wl1) = decode_pair_vec_const::<CB>($vwl);
                        let (wh0, wh1) = decode_pair_vec_const::<CB>($vwh);
                        let il0 = _mm512_cvtps_epi32(_mm512_mul_ps(wl0, v512));
                        let ih0 = _mm512_cvtps_epi32(_mm512_mul_ps(wh0, v512));
                        _mm512_storeu_si512(w_i16.add($d0) as *mut __m512i, _mm512_packs_epi32(il0, ih0));
                        let il1 = _mm512_cvtps_epi32(_mm512_mul_ps(wl1, v512));
                        let ih1 = _mm512_cvtps_epi32(_mm512_mul_ps(wh1, v512));
                        _mm512_storeu_si512(w_i16.add($d1) as *mut __m512i, _mm512_packs_epi32(il1, ih1));
                    }};
                }
                k2ip_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(p0), _mm512_srli_epi32::<28>(z0), mask20),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(p0), _mm512_srli_epi32::<20>(z0), mask20),
                    0, 32
                );
                k2ip_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<8>(p0), _mm512_srli_epi32::<24>(z0), mask20),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(p0), _mm512_srli_epi32::<16>(z0), mask20),
                    64, 96
                );
                k2ip_pack!(
                    _mm512_srli_epi32::<12>(z0),
                    _mm512_and_si512(_mm512_srli_epi32::<4>(z0), mask20),
                    128, 160
                );
                k2ip_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<8>(z0), mask20),
                    _mm512_and_si512(z0, mask20),
                    192, 224
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 96 readable bytes, and w_i16 has 256 writable i16s.
    unsafe fn decode_tile_k3_to_w_i16<const CB: u8>(tile_ptr: *const u8, w_i16: *mut i16) {
        // SAFETY: Caller validated tile_ptr (96 bytes) and w_i16 (256 i16s).
        unsafe {
            let (wp, wl, wh) = load_k3_wp_wl_wh(tile_ptr);
            let v512 = _mm512_set1_ps(512.0f32);
            if !is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) {
                let lo16 = _mm512_set1_epi32(0x0000_ffff);
                macro_rules! k3i_pack {
                    ($ql:expr, $qh:expr, $dst:literal) => {{
                        let il = _mm512_cvtps_epi32(_mm512_mul_ps(decode_single_vec_const::<CB>($ql), v512));
                        let ih = _mm512_cvtps_epi32(_mm512_mul_ps(decode_single_vec_const::<CB>($qh), v512));
                        _mm512_storeu_si512(w_i16.add($dst) as *mut __m512i, _mm512_packs_epi32(il, ih));
                    }};
                }
                k3i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<3>(wp), _mm512_srli_epi32::<29>(wl), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<15>(wp), _mm512_srli_epi32::<17>(wl), lo16),
                    0
                );
                k3i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<6>(wp), _mm512_srli_epi32::<26>(wl), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<14>(wl), lo16),
                    32
                );
                k3i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<9>(wp), _mm512_srli_epi32::<23>(wl), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<11>(wl), lo16),
                    64
                );
                k3i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(wp), _mm512_srli_epi32::<20>(wl), lo16),
                    _mm512_and_si512(_mm512_srli_epi32::<8>(wl), lo16),
                    96
                );
                k3i_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<5>(wl), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<7>(wl), _mm512_srli_epi32::<25>(wh), lo16),
                    128
                );
                k3i_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<2>(wl), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<10>(wl), _mm512_srli_epi32::<22>(wh), lo16),
                    160
                );
                k3i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<1>(wl), _mm512_srli_epi32::<31>(wh), lo16),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<13>(wl), _mm512_srli_epi32::<19>(wh), lo16),
                    192
                );
                k3i_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(wl), _mm512_srli_epi32::<28>(wh), lo16),
                    _mm512_srli_epi32::<16>(wh),
                    224
                );
            } else {
                let mask20 = _mm512_set1_epi32(0x000f_ffff);
                macro_rules! k3ip_pack {
                    ($vwl:expr, $vwh:expr, $d0:literal, $d1:literal) => {{
                        let (wl0, wl1) = decode_pair_vec_const::<CB>($vwl);
                        let (wh0, wh1) = decode_pair_vec_const::<CB>($vwh);
                        let il0 = _mm512_cvtps_epi32(_mm512_mul_ps(wl0, v512));
                        let ih0 = _mm512_cvtps_epi32(_mm512_mul_ps(wh0, v512));
                        _mm512_storeu_si512(w_i16.add($d0) as *mut __m512i, _mm512_packs_epi32(il0, ih0));
                        let il1 = _mm512_cvtps_epi32(_mm512_mul_ps(wl1, v512));
                        let ih1 = _mm512_cvtps_epi32(_mm512_mul_ps(wh1, v512));
                        _mm512_storeu_si512(w_i16.add($d1) as *mut __m512i, _mm512_packs_epi32(il1, ih1));
                    }};
                }
                k3ip_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<6>(wp), _mm512_srli_epi32::<26>(wl), mask20),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<18>(wp), _mm512_srli_epi32::<14>(wl), mask20),
                    0, 32
                );
                k3ip_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<12>(wp), _mm512_srli_epi32::<20>(wl), mask20),
                    _mm512_and_si512(_mm512_srli_epi32::<8>(wl), mask20),
                    64, 96
                );
                k3ip_pack!(
                    _mm512_and_si512(_mm512_srli_epi32::<2>(wl), mask20),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<10>(wl), _mm512_srli_epi32::<22>(wh), mask20),
                    128, 160
                );
                k3ip_pack!(
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<4>(wl), _mm512_srli_epi32::<28>(wh), mask20),
                    _mm512_ternarylogic_epi32::<0xA8>(_mm512_slli_epi32::<16>(wl), _mm512_srli_epi32::<16>(wh), mask20),
                    192, 224
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512F support, w_blk covers n_rows * 256 f32s, x_k4_blk covers out_batch.len() * 128 f32s, and out_batch[m][out_off..+16] is in bounds.
    unsafe fn gemm_k4_blk_reduce_add(
        w_blk: *const f32,
        n_rows: usize,
        x_k4_blk: *const f32,
        out_batch: &mut [&mut [f32]],
        out_off: usize,
    ) {
        let m_batch = out_batch.len();
        if m_batch == 0 || n_rows == 0 {
            return;
        }
        let out_slices = out_batch.as_mut_ptr();
        // SAFETY: Caller validated w_blk, x_k4_blk, and out_batch bounds.
        unsafe {
            macro_rules! k4_f32_strip {
                ($m_base:expr; $($idx:literal => ($a0:ident, $a1:ident, $a2:ident, $a3:ident)),+ $(,)?) => {{
                    $(
                        let mut $a0 = _mm512_setzero_ps();
                        let mut $a1 = _mm512_setzero_ps();
                        let mut $a2 = _mm512_setzero_ps();
                        let mut $a3 = _mm512_setzero_ps();
                    )+
                    let x_base = x_k4_blk.add($m_base * EXL3_HADAMARD_DIM);
                    for dkt in 0..n_rows {
                        let wt = w_blk.add(dkt * 256);
                        let xt = x_base.add(dkt * 16);
                        for r in 0..4 {
                            let ro = r * 16;
                            let w0 = _mm512_loadu_ps(wt.add(ro));
                            let w1 = _mm512_loadu_ps(wt.add(64 + ro));
                            let w2 = _mm512_loadu_ps(wt.add(128 + ro));
                            let w3 = _mm512_loadu_ps(wt.add(192 + ro));
                            $(
                                let vx = broadcast_f32x4_ptr(xt.add($idx * EXL3_HADAMARD_DIM + r * 4));
                                $a0 = _mm512_fmadd_ps(w0, vx, $a0);
                                $a1 = _mm512_fmadd_ps(w1, vx, $a1);
                                $a2 = _mm512_fmadd_ps(w2, vx, $a2);
                                $a3 = _mm512_fmadd_ps(w3, vx, $a3);
                            )+
                        }
                    }
                    $(
                        let d = reduce_4zmm_to_16($a0, $a1, $a2, $a3);
                        let o = (*out_slices.add($m_base + $idx)).as_mut_ptr().add(out_off);
                        _mm512_storeu_ps(o, _mm512_add_ps(_mm512_loadu_ps(o), d));
                    )+
                }};
            }
            let mut m = 0usize;
            while m + 4 <= m_batch {
                k4_f32_strip!(m;
                    0 => (a00, a01, a02, a03),
                    1 => (a10, a11, a12, a13),
                    2 => (a20, a21, a22, a23),
                    3 => (a30, a31, a32, a33),
                );
                m += 4;
            }
            match m_batch - m {
                3 => k4_f32_strip!(m;
                    0 => (a00, a01, a02, a03),
                    1 => (a10, a11, a12, a13),
                    2 => (a20, a21, a22, a23),
                ),
                2 => k4_f32_strip!(m;
                    0 => (a00, a01, a02, a03),
                    1 => (a10, a11, a12, a13),
                ),
                1 => k4_f32_strip!(m;
                    0 => (a00, a01, a02, a03),
                ),
                _ => {}
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, w_i16_blk covers n_sub * 256 i16s (n_sub <= 4), x_i16_blk covers out_batch.len() * 128 i16s, x_scales covers out_batch.len() f32s, and out_batch[m][out_off..+16] is in bounds.
    unsafe fn gemm_k4_i16_blk_reduce_add(
        w_i16_blk: *const i16,
        n_sub: usize,
        x_i16_blk: *const i16,
        sub_off_i16: usize,
        x_scales: *const f32,
        out_batch: &mut [&mut [f32]],
        out_off: usize,
    ) {
        let m_batch = out_batch.len();
        if m_batch == 0 || n_sub == 0 {
            return;
        }
        let out_slices = out_batch.as_mut_ptr();
        // SAFETY: Caller validated w_i16_blk, x_i16_blk, x_scales, and out_batch bounds.
        unsafe {
            let perm4x4 = _mm512_loadu_si512(PERM_4X4_TRANSPOSE.as_ptr() as *const __m512i);
            macro_rules! k4_i16_strip {
                ($m_base:expr; $($idx:literal => ($al:ident, $ah:ident)),+ $(,)?) => {{
                    $(
                        let mut $al = _mm512_setzero_si512();
                        let mut $ah = _mm512_setzero_si512();
                    )+
                    let x_base = x_i16_blk.add($m_base * EXL3_HADAMARD_DIM + sub_off_i16);
                    for dkt in 0..n_sub {
                        let wt = w_i16_blk.add(dkt * 256);
                        let xt = x_base.add(dkt * 16);
                        for r in 0..4 {
                            let wl = _mm512_loadu_si512(wt.add(r * 32) as *const __m512i);
                            let wh = _mm512_loadu_si512(wt.add(128 + r * 32) as *const __m512i);
                            $(
                                let bits = core::ptr::read_unaligned(
                                    xt.add($idx * EXL3_HADAMARD_DIM + r * 4) as *const i64,
                                );
                                let vx = _mm512_set1_epi64(bits);
                                $al = dpwssd_epi32($al, wl, vx);
                                $ah = dpwssd_epi32($ah, wh, vx);
                            )+
                        }
                    }
                    $(
                        let fl = _mm512_cvtepi32_ps($al);
                        let fh = _mm512_cvtepi32_ps($ah);
                        let s = _mm512_add_ps(
                            _mm512_shuffle_ps::<0x88>(fl, fh),
                            _mm512_shuffle_ps::<0xDD>(fl, fh),
                        );
                        let d = _mm512_permutexvar_ps(perm4x4, s);
                        let sc = _mm512_set1_ps(*x_scales.add($m_base + $idx));
                        let o = (*out_slices.add($m_base + $idx)).as_mut_ptr().add(out_off);
                        _mm512_storeu_ps(o, _mm512_fmadd_ps(d, sc, _mm512_loadu_ps(o)));
                    )+
                }};
            }
            let mut m = 0usize;
            while m + 8 <= m_batch {
                k4_i16_strip!(m;
                    0 => (a0l, a0h),
                    1 => (a1l, a1h),
                    2 => (a2l, a2h),
                    3 => (a3l, a3h),
                    4 => (a4l, a4h),
                    5 => (a5l, a5h),
                    6 => (a6l, a6h),
                    7 => (a7l, a7h),
                );
                m += 8;
            }
            if m + 4 <= m_batch {
                k4_i16_strip!(m;
                    0 => (a0l, a0h),
                    1 => (a1l, a1h),
                    2 => (a2l, a2h),
                    3 => (a3l, a3h),
                );
                m += 4;
            }
            match m_batch - m {
                3 => k4_i16_strip!(m; 0 => (a0l, a0h), 1 => (a1l, a1h), 2 => (a2l, a2h)),
                2 => k4_i16_strip!(m; 0 => (a0l, a0h), 1 => (a1l, a1h)),
                1 => k4_i16_strip!(m; 0 => (a0l, a0h)),
                _ => {}
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512F support, w_blk covers n_rows * 256 f32s, x_k23_blk covers out_batch.len() * 128 f32s, and out_batch[m][out_off..+16] is in bounds.
    unsafe fn gemm_k23_blk_reduce_add(
        w_blk: *const f32,
        n_rows: usize,
        x_k23_blk: *const f32,
        out_batch: &mut [&mut [f32]],
        out_off: usize,
    ) {
        let m_batch = out_batch.len();
        if m_batch == 0 || n_rows == 0 {
            return;
        }
        let out_slices = out_batch.as_mut_ptr();
        // SAFETY: Caller validated w_blk, x_k23_blk, and out_batch bounds.
        unsafe {
            macro_rules! k23_f32_strip {
                ($m_base:expr; $($idx:literal => ($al:ident, $ah:ident)),+ $(,)?) => {{
                    $(
                        let mut $al = _mm512_setzero_ps();
                        let mut $ah = _mm512_setzero_ps();
                    )+
                    let x_base = x_k23_blk.add($m_base * EXL3_HADAMARD_DIM);
                    for dkt in 0..n_rows {
                        let wt = w_blk.add(dkt * 256);
                        let xt = x_base.add(dkt * 16);
                        for r in 0..8 {
                            let wl = _mm512_loadu_ps(wt.add(r * 16));
                            let wh = _mm512_loadu_ps(wt.add(128 + r * 16));
                            $(
                                let vx = broadcast_f32x2_ptr(xt.add($idx * EXL3_HADAMARD_DIM + r * 2));
                                $al = _mm512_fmadd_ps(wl, vx, $al);
                                $ah = _mm512_fmadd_ps(wh, vx, $ah);
                            )+
                        }
                    }
                    $(
                        let d = reduce_2zmm_to_16($al, $ah);
                        let o = (*out_slices.add($m_base + $idx)).as_mut_ptr().add(out_off);
                        _mm512_storeu_ps(o, _mm512_add_ps(_mm512_loadu_ps(o), d));
                    )+
                }};
            }
            let mut m = 0usize;
            while m + 8 <= m_batch {
                k23_f32_strip!(m;
                    0 => (a0l, a0h),
                    1 => (a1l, a1h),
                    2 => (a2l, a2h),
                    3 => (a3l, a3h),
                    4 => (a4l, a4h),
                    5 => (a5l, a5h),
                    6 => (a6l, a6h),
                    7 => (a7l, a7h),
                );
                m += 8;
            }
            if m + 4 <= m_batch {
                k23_f32_strip!(m;
                    0 => (a0l, a0h),
                    1 => (a1l, a1h),
                    2 => (a2l, a2h),
                    3 => (a3l, a3h),
                );
                m += 4;
            }
            match m_batch - m {
                3 => k23_f32_strip!(m; 0 => (a0l, a0h), 1 => (a1l, a1h), 2 => (a2l, a2h)),
                2 => k23_f32_strip!(m; 0 => (a0l, a0h), 1 => (a1l, a1h)),
                1 => k23_f32_strip!(m; 0 => (a0l, a0h)),
                _ => {}
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, w_i16_blk covers n_sub * 256 i16s (n_sub <= 2), x_i16_blk covers out_batch.len() * 128 i16s, x_scales covers out_batch.len() f32s, and out_batch[m][out_off..+16] is in bounds.
    unsafe fn gemm_k23_i16_blk_reduce_add(
        w_i16_blk: *const i16,
        n_sub: usize,
        x_i16_blk: *const i16,
        sub_off_i16: usize,
        x_scales: *const f32,
        out_batch: &mut [&mut [f32]],
        out_off: usize,
    ) {
        let m_batch = out_batch.len();
        if m_batch == 0 || n_sub == 0 {
            return;
        }
        let out_slices = out_batch.as_mut_ptr();
        // SAFETY: Caller validated w_i16_blk, x_i16_blk, x_scales, and out_batch bounds.
        unsafe {
            let perm2x8 = _mm512_loadu_si512(PERM_2X8_UNSHUFFLE.as_ptr() as *const __m512i);
            macro_rules! k23_i16_strip {
                ($m_base:expr; $($idx:literal => $a:ident),+ $(,)?) => {{
                    $( let mut $a = _mm512_setzero_si512(); )+
                    let x_base = x_i16_blk.add($m_base * EXL3_HADAMARD_DIM + sub_off_i16);
                    for dkt in 0..n_sub {
                        let wt = w_i16_blk.add(dkt * 256);
                        let xt = x_base.add(dkt * 16);
                        for r in 0..8 {
                            let wp = _mm512_loadu_si512(wt.add(r * 32) as *const __m512i);
                            $(
                                let bits = core::ptr::read_unaligned(
                                    xt.add($idx * EXL3_HADAMARD_DIM + r * 2) as *const i32,
                                );
                                $a = dpwssd_epi32($a, wp, _mm512_set1_epi32(bits));
                            )+
                        }
                    }
                    $(
                        let d = _mm512_permutexvar_ps(perm2x8, _mm512_cvtepi32_ps($a));
                        let sc = _mm512_set1_ps(*x_scales.add($m_base + $idx));
                        let o = (*out_slices.add($m_base + $idx)).as_mut_ptr().add(out_off);
                        _mm512_storeu_ps(o, _mm512_fmadd_ps(d, sc, _mm512_loadu_ps(o)));
                    )+
                }};
            }
            let mut m = 0usize;
            while m + 16 <= m_batch {
                k23_i16_strip!(m;
                    0 => a0, 1 => a1, 2 => a2, 3 => a3,
                    4 => a4, 5 => a5, 6 => a6, 7 => a7,
                    8 => a8, 9 => a9, 10 => a10, 11 => a11,
                    12 => a12, 13 => a13, 14 => a14, 15 => a15,
                );
                m += 16;
            }
            if m + 8 <= m_batch {
                k23_i16_strip!(m;
                    0 => a0, 1 => a1, 2 => a2, 3 => a3,
                    4 => a4, 5 => a5, 6 => a6, 7 => a7,
                );
                m += 8;
            }
            if m + 4 <= m_batch {
                k23_i16_strip!(m; 0 => a0, 1 => a1, 2 => a2, 3 => a3);
                m += 4;
            }
            match m_batch - m {
                3 => k23_i16_strip!(m; 0 => a0, 1 => a1, 2 => a2),
                2 => k23_i16_strip!(m; 0 => a0, 1 => a1),
                1 => k23_i16_strip!(m; 0 => a0),
                _ => {}
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, w_i16_blk covers 4 * 256 i16s, x_sub_i16 covers m_panel * 64 i16s, x_sub_scales covers m_panel f32s, and out_base + m * out_stride covers 16 writable f32s for every m < m_panel.
    unsafe fn gemm_k4_i16_panel_add(
        w_i16_blk: *const i16,
        x_sub_i16: *const i16,
        x_sub_scales: *const f32,
        m_panel: usize,
        out_base: *mut f32,
        out_stride: usize,
    ) {
        if m_panel == 0 {
            return;
        }
        // SAFETY: Caller validated w_i16_blk, x_sub_i16, x_sub_scales, and out_base/out_stride bounds.
        unsafe {
            macro_rules! k4_panel_strip {
                ($m_base:expr; $($idx:literal => ($al:ident, $ah:ident)),+ $(,)?) => {{
                    $(
                        let mut $al = _mm512_setzero_si512();
                        let mut $ah = _mm512_setzero_si512();
                    )+
                    let x_strip = x_sub_i16.add($m_base * 64);
                    for dkt in 0..4usize {
                        let wt = w_i16_blk.add(dkt * 256);
                        let xt = x_strip.add(dkt * 16);
                        for r in 0..4usize {
                            let wl = _mm512_loadu_si512(wt.add(r * 32) as *const __m512i);
                            let wh = _mm512_loadu_si512(wt.add(128 + r * 32) as *const __m512i);
                            $(
                                let bits = core::ptr::read_unaligned(
                                    xt.add($idx * 64 + r * 4) as *const i64,
                                );
                                let vx = _mm512_set1_epi64(bits);
                                $al = dpwssd_epi32($al, wl, vx);
                                $ah = dpwssd_epi32($ah, wh, vx);
                            )+
                        }
                    }
                    let perm4x4 = _mm512_loadu_si512(PERM_4X4_TRANSPOSE.as_ptr() as *const __m512i);
                    let mut o = out_base.add($m_base * out_stride);
                    $(
                        let fl = _mm512_cvtepi32_ps($al);
                        let fh = _mm512_cvtepi32_ps($ah);
                        let s = _mm512_add_ps(
                            _mm512_shuffle_ps::<0x88>(fl, fh),
                            _mm512_shuffle_ps::<0xDD>(fl, fh),
                        );
                        let d = _mm512_permutexvar_ps(perm4x4, s);
                        let sc = _mm512_set1_ps(*x_sub_scales.add($m_base + $idx));
                        _mm512_storeu_ps(o, _mm512_fmadd_ps(d, sc, _mm512_loadu_ps(o)));
                        o = o.wrapping_add(out_stride);
                    )+
                    let _ = o;
                }};
            }
            let mut m = 0usize;
            while m + 12 <= m_panel {
                k4_panel_strip!(m;
                    0 => (a0l, a0h),
                    1 => (a1l, a1h),
                    2 => (a2l, a2h),
                    3 => (a3l, a3h),
                    4 => (a4l, a4h),
                    5 => (a5l, a5h),
                    6 => (a6l, a6h),
                    7 => (a7l, a7h),
                    8 => (a8l, a8h),
                    9 => (a9l, a9h),
                    10 => (a10l, a10h),
                    11 => (a11l, a11h),
                );
                m += 12;
            }
            if m + 8 <= m_panel {
                k4_panel_strip!(m;
                    0 => (a0l, a0h),
                    1 => (a1l, a1h),
                    2 => (a2l, a2h),
                    3 => (a3l, a3h),
                    4 => (a4l, a4h),
                    5 => (a5l, a5h),
                    6 => (a6l, a6h),
                    7 => (a7l, a7h),
                );
                m += 8;
            }
            if m + 4 <= m_panel {
                k4_panel_strip!(m;
                    0 => (a0l, a0h),
                    1 => (a1l, a1h),
                    2 => (a2l, a2h),
                    3 => (a3l, a3h),
                );
                m += 4;
            }
            match m_panel - m {
                3 => k4_panel_strip!(m; 0 => (a0l, a0h), 1 => (a1l, a1h), 2 => (a2l, a2h)),
                2 => k4_panel_strip!(m; 0 => (a0l, a0h), 1 => (a1l, a1h)),
                1 => k4_panel_strip!(m; 0 => (a0l, a0h)),
                _ => {}
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, w_i16_blk covers 2 * 256 i16s, x_sub_i16 covers m_panel * 32 i16s, x_sub_scales covers m_panel f32s, and out_base + m * out_stride covers 16 writable f32s for every m < m_panel.
    unsafe fn gemm_k23_i16_panel_add(
        w_i16_blk: *const i16,
        x_sub_i16: *const i16,
        x_sub_scales: *const f32,
        m_panel: usize,
        out_base: *mut f32,
        out_stride: usize,
    ) {
        if m_panel == 0 {
            return;
        }
        // SAFETY: Caller validated w_i16_blk, x_sub_i16, x_sub_scales, and out_base/out_stride bounds.
        unsafe {
            macro_rules! k23_panel_strip {
                ($m_base:expr; $($idx:literal => $a:ident),+ $(,)?) => {{
                    $( let mut $a = _mm512_setzero_si512(); )+
                    let x_strip = x_sub_i16.add($m_base * 32);
                    for dkt in 0..2usize {
                        let wt = w_i16_blk.add(dkt * 256);
                        let xt = x_strip.add(dkt * 16);
                        for r in 0..8usize {
                            let wp = _mm512_loadu_si512(wt.add(r * 32) as *const __m512i);
                            $(
                                let bits = core::ptr::read_unaligned(
                                    xt.add($idx * 32 + r * 2) as *const i32,
                                );
                                $a = dpwssd_epi32($a, wp, _mm512_set1_epi32(bits));
                            )+
                        }
                    }
                    let perm2x8 = _mm512_loadu_si512(PERM_2X8_UNSHUFFLE.as_ptr() as *const __m512i);
                    let mut o = out_base.add($m_base * out_stride);
                    $(
                        let d = _mm512_permutexvar_ps(perm2x8, _mm512_cvtepi32_ps($a));
                        let sc = _mm512_set1_ps(*x_sub_scales.add($m_base + $idx));
                        _mm512_storeu_ps(o, _mm512_fmadd_ps(d, sc, _mm512_loadu_ps(o)));
                        o = o.wrapping_add(out_stride);
                    )+
                    let _ = o;
                }};
            }
            let mut m = 0usize;
            while m + 24 <= m_panel {
                k23_panel_strip!(m;
                    0 => a0, 1 => a1, 2 => a2, 3 => a3,
                    4 => a4, 5 => a5, 6 => a6, 7 => a7,
                    8 => a8, 9 => a9, 10 => a10, 11 => a11,
                    12 => a12, 13 => a13, 14 => a14, 15 => a15,
                    16 => a16, 17 => a17, 18 => a18, 19 => a19,
                    20 => a20, 21 => a21, 22 => a22, 23 => a23,
                );
                m += 24;
            }
            if m + 12 <= m_panel {
                k23_panel_strip!(m;
                    0 => a0, 1 => a1, 2 => a2, 3 => a3,
                    4 => a4, 5 => a5, 6 => a6, 7 => a7,
                    8 => a8, 9 => a9, 10 => a10, 11 => a11,
                );
                m += 12;
            }
            if m + 8 <= m_panel {
                k23_panel_strip!(m;
                    0 => a0, 1 => a1, 2 => a2, 3 => a3,
                    4 => a4, 5 => a5, 6 => a6, 7 => a7,
                );
                m += 8;
            }
            if m + 4 <= m_panel {
                k23_panel_strip!(m; 0 => a0, 1 => a1, 2 => a2, 3 => a3);
                m += 4;
            }
            match m_panel - m {
                3 => k23_panel_strip!(m; 0 => a0, 1 => a1, 2 => a2),
                2 => k23_panel_strip!(m; 0 => a0, 1 => a1),
                1 => k23_panel_strip!(m; 0 => a0),
                _ => {}
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F support and w_col/w_row each cover 256 non-overlapping writable f32s.
    unsafe fn transpose_16x16_f32_avx512(w_col: *mut f32, w_row: *mut f32) {
        // SAFETY: w_col and w_row cover 16 * 16 = 256 f32s each.
        unsafe {
            for q in 0..4 {
                let base = q * 64;
                let a0 = _mm512_loadu_ps(w_col.add(base));
                let a1 = _mm512_loadu_ps(w_col.add(base + 16));
                let a2 = _mm512_loadu_ps(w_col.add(base + 32));
                let a3 = _mm512_loadu_ps(w_col.add(base + 48));
                let t0 = _mm512_unpacklo_ps(a0, a1);
                let t1 = _mm512_unpackhi_ps(a0, a1);
                let t2 = _mm512_unpacklo_ps(a2, a3);
                let t3 = _mm512_unpackhi_ps(a2, a3);
                let b0 = _mm512_castpd_ps(_mm512_unpacklo_pd(
                    _mm512_castps_pd(t0),
                    _mm512_castps_pd(t2),
                ));
                let b1 = _mm512_castpd_ps(_mm512_unpackhi_pd(
                    _mm512_castps_pd(t0),
                    _mm512_castps_pd(t2),
                ));
                let b2 = _mm512_castpd_ps(_mm512_unpacklo_pd(
                    _mm512_castps_pd(t1),
                    _mm512_castps_pd(t3),
                ));
                let b3 = _mm512_castpd_ps(_mm512_unpackhi_pd(
                    _mm512_castps_pd(t1),
                    _mm512_castps_pd(t3),
                ));
                _mm512_storeu_ps(w_col.add(base), b0);
                _mm512_storeu_ps(w_col.add(base + 16), b1);
                _mm512_storeu_ps(w_col.add(base + 32), b2);
                _mm512_storeu_ps(w_col.add(base + 48), b3);
            }
            for s in 0..4 {
                let c0 = _mm512_castps_si512(_mm512_loadu_ps(w_col.add(s * 16)));
                let c1 = _mm512_castps_si512(_mm512_loadu_ps(w_col.add((s + 4) * 16)));
                let c2 = _mm512_castps_si512(_mm512_loadu_ps(w_col.add((s + 8) * 16)));
                let c3 = _mm512_castps_si512(_mm512_loadu_ps(w_col.add((s + 12) * 16)));
                let u0 = _mm512_shuffle_i32x4::<0x44>(c0, c1);
                let u1 = _mm512_shuffle_i32x4::<0xEE>(c0, c1);
                let u2 = _mm512_shuffle_i32x4::<0x44>(c2, c3);
                let u3 = _mm512_shuffle_i32x4::<0xEE>(c2, c3);
                let r0 = _mm512_castsi512_ps(_mm512_shuffle_i32x4::<0x88>(u0, u2));
                let r4 = _mm512_castsi512_ps(_mm512_shuffle_i32x4::<0xDD>(u0, u2));
                let r8 = _mm512_castsi512_ps(_mm512_shuffle_i32x4::<0x88>(u1, u3));
                let r12 = _mm512_castsi512_ps(_mm512_shuffle_i32x4::<0xDD>(u1, u3));
                _mm512_storeu_ps(w_row.add(s * 16), r0);
                _mm512_storeu_ps(w_row.add((s + 4) * 16), r4);
                _mm512_storeu_ps(w_row.add((s + 8) * 16), r8);
                _mm512_storeu_ps(w_row.add((s + 12) * 16), r12);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, blk_ptr covers n_rows * 8 * (32 * BITS) bytes, pf_col_base (if non-null) covers n_rows * (32 * BITS) bytes, ct < 8, acc_cols has 256 writable f32s, x_perm_blk has n_rows * 16 f32s, and out_16 has 16 writable f32s.
    unsafe fn unit128_block_m1_add<const BITS: u8, const CB: u8>(
        blk_ptr: *const u8,
        pf_col_base: *const u8,
        n_rows: usize,
        ct: usize,
        acc_cols: *mut f32,
        x_perm_blk: *const f32,
        out_16: *mut f32,
        dyn_cb: TrellisCodebook,
    ) {
        let tb = 32 * (BITS as usize);
        let row_stride = 8 * tb;
        // SAFETY: Caller validated blk_ptr, pf_col_base, acc_cols (256 f32s), x_perm_blk, and out_16 bounds.
        unsafe {
            let col_base = blk_ptr.add(ct * tb);
            if BITS == 4 && CB != CB_DYN {
                let mut acc03 = _mm512_setzero_ps();
                let mut acc47 = _mm512_setzero_ps();
                let mut acc8b = _mm512_setzero_ps();
                let mut acc_cf = _mm512_setzero_ps();
                for dkt in 0..n_rows {
                    if !pf_col_base.is_null() {
                        prefetch_tile_t0::<BITS>(pf_col_base.add(dkt * tb));
                    }
                    let tile_ptr = col_base.add(dkt * row_stride);
                    let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
                    let z1 = _mm512_loadu_si512(tile_ptr.add(64) as *const __m512i);
                    let xp = x_perm_blk.add(dkt * 16);
                    let p0 = _mm512_alignr_epi32::<15>(z0, z1);
                    k4_half_m1_add::<CB>(z0, p0, xp, &mut acc03, &mut acc8b);
                    let p1 = _mm512_alignr_epi32::<15>(z1, z0);
                    k4_half_m1_add::<CB>(z1, p1, xp, &mut acc47, &mut acc_cf);
                }
                let d = reduce_4zmm_to_16(acc03, acc47, acc8b, acc_cf);
                _mm512_storeu_ps(out_16, _mm512_add_ps(_mm512_loadu_ps(out_16), d));
            } else if BITS == 2 && CB != CB_DYN {
                let mut acc_lo = _mm512_setzero_ps();
                let mut acc_hi = _mm512_setzero_ps();
                for dkt in 0..n_rows {
                    if !pf_col_base.is_null() {
                        prefetch_tile_t0::<BITS>(pf_col_base.add(dkt * tb));
                    }
                    let tile_ptr = col_base.add(dkt * row_stride);
                    k2_tile_m1_add::<CB>(
                        tile_ptr,
                        x_perm_blk.add(dkt * 16),
                        &mut acc_lo,
                        &mut acc_hi,
                    );
                }
                let d = reduce_2zmm_to_16(acc_lo, acc_hi);
                _mm512_storeu_ps(out_16, _mm512_add_ps(_mm512_loadu_ps(out_16), d));
            } else if BITS == 3 && CB != CB_DYN {
                let mut acc_lo = _mm512_setzero_ps();
                let mut acc_hi = _mm512_setzero_ps();
                for dkt in 0..n_rows {
                    if !pf_col_base.is_null() {
                        prefetch_tile_t0::<BITS>(pf_col_base.add(dkt * tb));
                    }
                    let tile_ptr = col_base.add(dkt * row_stride);
                    k3_tile_m1_add::<CB>(
                        tile_ptr,
                        x_perm_blk.add(dkt * 16),
                        &mut acc_lo,
                        &mut acc_hi,
                    );
                }
                let d = reduce_2zmm_to_16(acc_lo, acc_hi);
                _mm512_storeu_ps(out_16, _mm512_add_ps(_mm512_loadu_ps(out_16), d));
            } else {
                for dkt in 0..n_rows {
                    if !pf_col_base.is_null() {
                        prefetch_tile_t0::<BITS>(pf_col_base.add(dkt * tb));
                    }
                    let tile_ptr = col_base.add(dkt * row_stride);
                    decode_tile_to_wcol_rare::<BITS>(tile_ptr, dyn_cb, acc_cols);
                    let vx = _mm512_loadu_ps(x_perm_blk.add(dkt * 16));
                    for g in 0..8 {
                        let w0 = _mm512_loadu_ps(acc_cols.add(g * 16));
                        let w8 = _mm512_loadu_ps(acc_cols.add((g + 8) * 16));
                        let (d0, d8) = hsum_pair_dots(w0, w8, vx);
                        *out_16.add(g) += d0;
                        *out_16.add(g + 8) += d8;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, blk_ptr covers n_rows * 8 * (32 * BITS) bytes, ct < 8, x_perm_blk covers 2 * 128 f32s, and out0/out1 each have 16 writable f32s.
    unsafe fn unit128_block_m2_add<const BITS: u8, const CB: u8>(
        blk_ptr: *const u8,
        n_rows: usize,
        ct: usize,
        x_perm_blk: *const f32,
        out0: *mut f32,
        out1: *mut f32,
    ) {
        let tb = 32 * (BITS as usize);
        let row_stride = 8 * tb;
        // SAFETY: Caller validated blk_ptr, x_perm_blk, and out0/out1 bounds.
        unsafe {
            let col_base = blk_ptr.add(ct * tb);
            let xp0_base = x_perm_blk;
            let xp1_base = x_perm_blk.add(EXL3_HADAMARD_DIM);
            if BITS == 4 {
                if is_pair_cb_const::<CB>(TrellisCodebook::Mul1E4m3) || CB == CB_MCG_E4M3 {
                    let mut a0_03 = _mm512_setzero_ps();
                    let mut a0_8b = _mm512_setzero_ps();
                    let mut a1_03 = _mm512_setzero_ps();
                    let mut a1_8b = _mm512_setzero_ps();
                    for dkt in 0..n_rows {
                        let tile_ptr = col_base.add(dkt * row_stride);
                        let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
                        let z1 = _mm512_loadu_si512(tile_ptr.add(64) as *const __m512i);
                        let p0 = _mm512_alignr_epi32::<15>(z0, z1);
                        k4_half_m2_add::<CB>(
                            z0,
                            p0,
                            xp0_base.add(dkt * 16),
                            xp1_base.add(dkt * 16),
                            &mut a0_03,
                            &mut a0_8b,
                            &mut a1_03,
                            &mut a1_8b,
                        );
                    }
                    reduce_k4_half_add::<0>(a0_03, a0_8b, out0);
                    reduce_k4_half_add::<0>(a1_03, a1_8b, out1);
                    let mut a0_47 = _mm512_setzero_ps();
                    let mut a0_cf = _mm512_setzero_ps();
                    let mut a1_47 = _mm512_setzero_ps();
                    let mut a1_cf = _mm512_setzero_ps();
                    for dkt in 0..n_rows {
                        let tile_ptr = col_base.add(dkt * row_stride);
                        let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
                        let z1 = _mm512_loadu_si512(tile_ptr.add(64) as *const __m512i);
                        let p1 = _mm512_alignr_epi32::<15>(z1, z0);
                        k4_half_m2_add::<CB>(
                            z1,
                            p1,
                            xp0_base.add(dkt * 16),
                            xp1_base.add(dkt * 16),
                            &mut a0_47,
                            &mut a0_cf,
                            &mut a1_47,
                            &mut a1_cf,
                        );
                    }
                    reduce_k4_half_add::<1>(a0_47, a0_cf, out0);
                    reduce_k4_half_add::<1>(a1_47, a1_cf, out1);
                } else {
                    let mut a0_03 = _mm512_setzero_ps();
                    let mut a0_47 = _mm512_setzero_ps();
                    let mut a0_8b = _mm512_setzero_ps();
                    let mut a0_cf = _mm512_setzero_ps();
                    let mut a1_03 = _mm512_setzero_ps();
                    let mut a1_47 = _mm512_setzero_ps();
                    let mut a1_8b = _mm512_setzero_ps();
                    let mut a1_cf = _mm512_setzero_ps();
                    for dkt in 0..n_rows {
                        let tile_ptr = col_base.add(dkt * row_stride);
                        let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
                        let z1 = _mm512_loadu_si512(tile_ptr.add(64) as *const __m512i);
                        let xp0 = xp0_base.add(dkt * 16);
                        let xp1 = xp1_base.add(dkt * 16);
                        let p0 = _mm512_alignr_epi32::<15>(z0, z1);
                        k4_half_m2_add::<CB>(
                            z0, p0, xp0, xp1, &mut a0_03, &mut a0_8b, &mut a1_03, &mut a1_8b,
                        );
                        let p1 = _mm512_alignr_epi32::<15>(z1, z0);
                        k4_half_m2_add::<CB>(
                            z1, p1, xp0, xp1, &mut a0_47, &mut a0_cf, &mut a1_47, &mut a1_cf,
                        );
                    }
                    let d0 = reduce_4zmm_to_16(a0_03, a0_47, a0_8b, a0_cf);
                    let d1 = reduce_4zmm_to_16(a1_03, a1_47, a1_8b, a1_cf);
                    _mm512_storeu_ps(out0, _mm512_add_ps(_mm512_loadu_ps(out0), d0));
                    _mm512_storeu_ps(out1, _mm512_add_ps(_mm512_loadu_ps(out1), d1));
                }
            } else {
                let mut a0_lo = _mm512_setzero_ps();
                let mut a0_hi = _mm512_setzero_ps();
                let mut a1_lo = _mm512_setzero_ps();
                let mut a1_hi = _mm512_setzero_ps();
                for dkt in 0..n_rows {
                    let tile_ptr = col_base.add(dkt * row_stride);
                    let xp0 = xp0_base.add(dkt * 16);
                    let xp1 = xp1_base.add(dkt * 16);
                    if BITS == 2 {
                        k2_tile_m2_add::<CB>(
                            tile_ptr, xp0, xp1, &mut a0_lo, &mut a0_hi, &mut a1_lo, &mut a1_hi,
                        );
                    } else {
                        k3_tile_m2_add::<CB>(
                            tile_ptr, xp0, xp1, &mut a0_lo, &mut a0_hi, &mut a1_lo, &mut a1_hi,
                        );
                    }
                }
                let d0 = reduce_2zmm_to_16(a0_lo, a0_hi);
                let d1 = reduce_2zmm_to_16(a1_lo, a1_hi);
                _mm512_storeu_ps(out0, _mm512_add_ps(_mm512_loadu_ps(out0), d0));
                _mm512_storeu_ps(out1, _mm512_add_ps(_mm512_loadu_ps(out1), d1));
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, blk_ptr covers n_rows * 8 * (32 * BITS) bytes, ct < 8, x_perm_blk covers 3 * 128 f32s, and out0/out1/out2 each have 16 writable f32s.
    unsafe fn unit128_block_m3_add<const BITS: u8, const CB: u8>(
        blk_ptr: *const u8,
        n_rows: usize,
        ct: usize,
        x_perm_blk: *const f32,
        out0: *mut f32,
        out1: *mut f32,
        out2: *mut f32,
    ) {
        let tb = 32 * (BITS as usize);
        let row_stride = 8 * tb;
        // SAFETY: Caller validated blk_ptr, x_perm_blk, and out0/out1/out2 bounds.
        unsafe {
            let col_base = blk_ptr.add(ct * tb);
            let xp0_base = x_perm_blk;
            let xp1_base = x_perm_blk.add(EXL3_HADAMARD_DIM);
            let xp2_base = x_perm_blk.add(2 * EXL3_HADAMARD_DIM);
            if BITS == 4 {
                let mut a0_03 = _mm512_setzero_ps();
                let mut a0_8b = _mm512_setzero_ps();
                let mut a1_03 = _mm512_setzero_ps();
                let mut a1_8b = _mm512_setzero_ps();
                let mut a2_03 = _mm512_setzero_ps();
                let mut a2_8b = _mm512_setzero_ps();
                for dkt in 0..n_rows {
                    let tile_ptr = col_base.add(dkt * row_stride);
                    let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
                    let z1 = _mm512_loadu_si512(tile_ptr.add(64) as *const __m512i);
                    let p0 = _mm512_alignr_epi32::<15>(z0, z1);
                    k4_half_m3_add::<CB>(
                        z0,
                        p0,
                        xp0_base.add(dkt * 16),
                        xp1_base.add(dkt * 16),
                        xp2_base.add(dkt * 16),
                        &mut a0_03,
                        &mut a0_8b,
                        &mut a1_03,
                        &mut a1_8b,
                        &mut a2_03,
                        &mut a2_8b,
                    );
                }
                reduce_k4_half_add::<0>(a0_03, a0_8b, out0);
                reduce_k4_half_add::<0>(a1_03, a1_8b, out1);
                reduce_k4_half_add::<0>(a2_03, a2_8b, out2);
                let mut a0_47 = _mm512_setzero_ps();
                let mut a0_cf = _mm512_setzero_ps();
                let mut a1_47 = _mm512_setzero_ps();
                let mut a1_cf = _mm512_setzero_ps();
                let mut a2_47 = _mm512_setzero_ps();
                let mut a2_cf = _mm512_setzero_ps();
                for dkt in 0..n_rows {
                    let tile_ptr = col_base.add(dkt * row_stride);
                    let z0 = _mm512_loadu_si512(tile_ptr as *const __m512i);
                    let z1 = _mm512_loadu_si512(tile_ptr.add(64) as *const __m512i);
                    let p1 = _mm512_alignr_epi32::<15>(z1, z0);
                    k4_half_m3_add::<CB>(
                        z1,
                        p1,
                        xp0_base.add(dkt * 16),
                        xp1_base.add(dkt * 16),
                        xp2_base.add(dkt * 16),
                        &mut a0_47,
                        &mut a0_cf,
                        &mut a1_47,
                        &mut a1_cf,
                        &mut a2_47,
                        &mut a2_cf,
                    );
                }
                reduce_k4_half_add::<1>(a0_47, a0_cf, out0);
                reduce_k4_half_add::<1>(a1_47, a1_cf, out1);
                reduce_k4_half_add::<1>(a2_47, a2_cf, out2);
            } else {
                let mut a0_lo = _mm512_setzero_ps();
                let mut a0_hi = _mm512_setzero_ps();
                let mut a1_lo = _mm512_setzero_ps();
                let mut a1_hi = _mm512_setzero_ps();
                let mut a2_lo = _mm512_setzero_ps();
                let mut a2_hi = _mm512_setzero_ps();
                for dkt in 0..n_rows {
                    let tile_ptr = col_base.add(dkt * row_stride);
                    let xp0 = xp0_base.add(dkt * 16);
                    let xp1 = xp1_base.add(dkt * 16);
                    let xp2 = xp2_base.add(dkt * 16);
                    if BITS == 2 {
                        k2_tile_m3_add::<CB>(
                            tile_ptr, xp0, xp1, xp2, &mut a0_lo, &mut a0_hi, &mut a1_lo,
                            &mut a1_hi, &mut a2_lo, &mut a2_hi,
                        );
                    } else {
                        k3_tile_m3_add::<CB>(
                            tile_ptr, xp0, xp1, xp2, &mut a0_lo, &mut a0_hi, &mut a1_lo,
                            &mut a1_hi, &mut a2_lo, &mut a2_hi,
                        );
                    }
                }
                let d0 = reduce_2zmm_to_16(a0_lo, a0_hi);
                let d1 = reduce_2zmm_to_16(a1_lo, a1_hi);
                let d2 = reduce_2zmm_to_16(a2_lo, a2_hi);
                _mm512_storeu_ps(out0, _mm512_add_ps(_mm512_loadu_ps(out0), d0));
                _mm512_storeu_ps(out1, _mm512_add_ps(_mm512_loadu_ps(out1), d1));
                _mm512_storeu_ps(out2, _mm512_add_ps(_mm512_loadu_ps(out2), d2));
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512F support, w_row has 256 f32s, x_perm_flat covers out_batch.len() * x_stride f32s with x_off + 16 <= x_stride, and out_batch[m][out_off..+16] is in bounds.
    unsafe fn gemm_wrow_rare_add(
        w_row: *const f32,
        x_perm_flat: *const f32,
        x_stride: usize,
        x_off: usize,
        out_batch: &mut [&mut [f32]],
        out_off: usize,
    ) {
        let m_batch = out_batch.len();
        if m_batch == 0 {
            return;
        }
        let out_slices = out_batch.as_mut_ptr();
        // SAFETY: Caller validated w_row, x_perm_flat, and out_batch bounds.
        unsafe {
            let mut m = 0usize;
            while m + 8 <= m_batch {
                let o0 = (*out_slices.add(m)).as_mut_ptr().add(out_off);
                let o1 = (*out_slices.add(m + 1)).as_mut_ptr().add(out_off);
                let o2 = (*out_slices.add(m + 2)).as_mut_ptr().add(out_off);
                let o3 = (*out_slices.add(m + 3)).as_mut_ptr().add(out_off);
                let o4 = (*out_slices.add(m + 4)).as_mut_ptr().add(out_off);
                let o5 = (*out_slices.add(m + 5)).as_mut_ptr().add(out_off);
                let o6 = (*out_slices.add(m + 6)).as_mut_ptr().add(out_off);
                let o7 = (*out_slices.add(m + 7)).as_mut_ptr().add(out_off);
                let mut a0 = _mm512_loadu_ps(o0);
                let mut a1 = _mm512_loadu_ps(o1);
                let mut a2 = _mm512_loadu_ps(o2);
                let mut a3 = _mm512_loadu_ps(o3);
                let mut a4 = _mm512_loadu_ps(o4);
                let mut a5 = _mm512_loadu_ps(o5);
                let mut a6 = _mm512_loadu_ps(o6);
                let mut a7 = _mm512_loadu_ps(o7);
                let x0 = x_perm_flat.add(m * x_stride + x_off);
                let x1 = x_perm_flat.add((m + 1) * x_stride + x_off);
                let x2 = x_perm_flat.add((m + 2) * x_stride + x_off);
                let x3 = x_perm_flat.add((m + 3) * x_stride + x_off);
                let x4 = x_perm_flat.add((m + 4) * x_stride + x_off);
                let x5 = x_perm_flat.add((m + 5) * x_stride + x_off);
                let x6 = x_perm_flat.add((m + 6) * x_stride + x_off);
                let x7 = x_perm_flat.add((m + 7) * x_stride + x_off);
                for r in 0..16 {
                    let wr = _mm512_loadu_ps(w_row.add(r * 16));
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(*x0.add(r)), wr, a0);
                    a1 = _mm512_fmadd_ps(_mm512_set1_ps(*x1.add(r)), wr, a1);
                    a2 = _mm512_fmadd_ps(_mm512_set1_ps(*x2.add(r)), wr, a2);
                    a3 = _mm512_fmadd_ps(_mm512_set1_ps(*x3.add(r)), wr, a3);
                    a4 = _mm512_fmadd_ps(_mm512_set1_ps(*x4.add(r)), wr, a4);
                    a5 = _mm512_fmadd_ps(_mm512_set1_ps(*x5.add(r)), wr, a5);
                    a6 = _mm512_fmadd_ps(_mm512_set1_ps(*x6.add(r)), wr, a6);
                    a7 = _mm512_fmadd_ps(_mm512_set1_ps(*x7.add(r)), wr, a7);
                }
                _mm512_storeu_ps(o0, a0);
                _mm512_storeu_ps(o1, a1);
                _mm512_storeu_ps(o2, a2);
                _mm512_storeu_ps(o3, a3);
                _mm512_storeu_ps(o4, a4);
                _mm512_storeu_ps(o5, a5);
                _mm512_storeu_ps(o6, a6);
                _mm512_storeu_ps(o7, a7);
                m += 8;
            }
            if m + 4 <= m_batch {
                let o0 = (*out_slices.add(m)).as_mut_ptr().add(out_off);
                let o1 = (*out_slices.add(m + 1)).as_mut_ptr().add(out_off);
                let o2 = (*out_slices.add(m + 2)).as_mut_ptr().add(out_off);
                let o3 = (*out_slices.add(m + 3)).as_mut_ptr().add(out_off);
                let mut a0 = _mm512_loadu_ps(o0);
                let mut a1 = _mm512_loadu_ps(o1);
                let mut a2 = _mm512_loadu_ps(o2);
                let mut a3 = _mm512_loadu_ps(o3);
                let x0 = x_perm_flat.add(m * x_stride + x_off);
                let x1 = x_perm_flat.add((m + 1) * x_stride + x_off);
                let x2 = x_perm_flat.add((m + 2) * x_stride + x_off);
                let x3 = x_perm_flat.add((m + 3) * x_stride + x_off);
                for r in 0..16 {
                    let wr = _mm512_loadu_ps(w_row.add(r * 16));
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(*x0.add(r)), wr, a0);
                    a1 = _mm512_fmadd_ps(_mm512_set1_ps(*x1.add(r)), wr, a1);
                    a2 = _mm512_fmadd_ps(_mm512_set1_ps(*x2.add(r)), wr, a2);
                    a3 = _mm512_fmadd_ps(_mm512_set1_ps(*x3.add(r)), wr, a3);
                }
                _mm512_storeu_ps(o0, a0);
                _mm512_storeu_ps(o1, a1);
                _mm512_storeu_ps(o2, a2);
                _mm512_storeu_ps(o3, a3);
                m += 4;
            }
            match m_batch - m {
                3 => {
                    let o0 = (*out_slices.add(m)).as_mut_ptr().add(out_off);
                    let o1 = (*out_slices.add(m + 1)).as_mut_ptr().add(out_off);
                    let o2 = (*out_slices.add(m + 2)).as_mut_ptr().add(out_off);
                    let mut a0 = _mm512_loadu_ps(o0);
                    let mut a1 = _mm512_loadu_ps(o1);
                    let mut a2 = _mm512_loadu_ps(o2);
                    let x0 = x_perm_flat.add(m * x_stride + x_off);
                    let x1 = x_perm_flat.add((m + 1) * x_stride + x_off);
                    let x2 = x_perm_flat.add((m + 2) * x_stride + x_off);
                    for r in 0..16 {
                        let wr = _mm512_loadu_ps(w_row.add(r * 16));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(*x0.add(r)), wr, a0);
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(*x1.add(r)), wr, a1);
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(*x2.add(r)), wr, a2);
                    }
                    _mm512_storeu_ps(o0, a0);
                    _mm512_storeu_ps(o1, a1);
                    _mm512_storeu_ps(o2, a2);
                }
                2 => {
                    let o0 = (*out_slices.add(m)).as_mut_ptr().add(out_off);
                    let o1 = (*out_slices.add(m + 1)).as_mut_ptr().add(out_off);
                    let mut a0 = _mm512_loadu_ps(o0);
                    let mut a1 = _mm512_loadu_ps(o1);
                    let x0 = x_perm_flat.add(m * x_stride + x_off);
                    let x1 = x_perm_flat.add((m + 1) * x_stride + x_off);
                    for r in 0..16 {
                        let wr = _mm512_loadu_ps(w_row.add(r * 16));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(*x0.add(r)), wr, a0);
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(*x1.add(r)), wr, a1);
                    }
                    _mm512_storeu_ps(o0, a0);
                    _mm512_storeu_ps(o1, a1);
                }
                1 => {
                    let o0 = (*out_slices.add(m)).as_mut_ptr().add(out_off);
                    let mut a0 = _mm512_loadu_ps(o0);
                    let x0 = x_perm_flat.add(m * x_stride + x_off);
                    for r in 0..16 {
                        let wr = _mm512_loadu_ps(w_row.add(r * 16));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(*x0.add(r)), wr, a0);
                    }
                    _mm512_storeu_ps(o0, a0);
                }
                _ => {}
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, blk_ptr covers n_rows * 8 * (32 * BITS) bytes, ct < 8, w_blk has 8 * 256 writable f32s, x_perm_blk covers out_batch.len() * 128 f32s, and out_batch[m][out_off..+16] is in bounds.
    #[allow(clippy::too_many_arguments)]
    unsafe fn unit128_block_batch_add<const BITS: u8, const CB: u8>(
        blk_ptr: *const u8,
        n_rows: usize,
        ct: usize,
        w_blk: *mut f32,
        x_perm_blk: *const f32,
        out_batch: &mut [&mut [f32]],
        out_off: usize,
        dyn_cb: TrellisCodebook,
    ) {
        let m_batch = out_batch.len();
        if m_batch == 0 || n_rows == 0 {
            return;
        }
        let tb = 32 * (BITS as usize);
        let row_stride = 8 * tb;
        // SAFETY: Caller validated blk_ptr, w_blk, x_perm_blk, and out_batch bounds.
        unsafe {
            let col_base = blk_ptr.add(ct * tb);
            if BITS == 4 && CB != CB_DYN {
                for dkt in 0..n_rows {
                    decode_tile_k4_to_wdec::<CB>(
                        col_base.add(dkt * row_stride),
                        w_blk.add(dkt * 256),
                    );
                }
                gemm_k4_blk_reduce_add(w_blk, n_rows, x_perm_blk, out_batch, out_off);
            } else if (BITS == 2 || BITS == 3) && CB != CB_DYN {
                for dkt in 0..n_rows {
                    let tile_ptr = col_base.add(dkt * row_stride);
                    if BITS == 2 {
                        decode_tile_k2_to_wdec::<CB>(tile_ptr, w_blk.add(dkt * 256));
                    } else {
                        decode_tile_k3_to_wdec::<CB>(tile_ptr, w_blk.add(dkt * 256));
                    }
                }
                gemm_k23_blk_reduce_add(w_blk, n_rows, x_perm_blk, out_batch, out_off);
            } else {
                let w_col = w_blk;
                let w_row = w_blk.add(256);
                for dkt in 0..n_rows {
                    let tile_ptr = col_base.add(dkt * row_stride);
                    decode_tile_to_wcol_rare::<BITS>(tile_ptr, dyn_cb, w_col);
                    transpose_16x16_f32_avx512(w_col, w_row);
                    gemm_wrow_rare_add(
                        w_row,
                        x_perm_blk,
                        EXL3_HADAMARD_DIM,
                        dkt * 16,
                        out_batch,
                        out_off,
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, blk_ptr covers n_rows * 8 * (32 * BITS) bytes, ct < 8, w_i16_blk has 4 * 256 writable i16s, x_i16_blk covers out_batch.len() * 128 i16s, x_scales covers 4 * EXL3_UNIT128_MAX_BATCH f32s, and out_batch[m][out_off..+16] is in bounds.
    unsafe fn unit128_block_batch_i16_add<const BITS: u8, const CB: u8>(
        blk_ptr: *const u8,
        n_rows: usize,
        ct: usize,
        w_i16_blk: *mut i16,
        x_i16_blk: *const i16,
        x_scales: *const f32,
        out_batch: &mut [&mut [f32]],
        out_off: usize,
    ) {
        let tb = 32 * (BITS as usize);
        let row_stride = 8 * tb;
        let sub_tiles = if BITS == 4 { 4usize } else { 2usize };
        // SAFETY: Caller validated blk_ptr, w_i16_blk, x_i16_blk, x_scales, and out_batch bounds.
        unsafe {
            let col_base = blk_ptr.add(ct * tb);
            let mut sub0 = 0usize;
            let mut s_idx = 0usize;
            while sub0 < n_rows {
                let n_sub = (n_rows - sub0).min(sub_tiles);
                for j in 0..n_sub {
                    let dkt = sub0 + j;
                    let tile_ptr = col_base.add(dkt * row_stride);
                    if BITS == 4 {
                        decode_tile_k4_to_w_i16::<CB>(tile_ptr, w_i16_blk.add(j * 256));
                    } else if BITS == 2 {
                        decode_tile_k2_to_w_i16::<CB>(tile_ptr, w_i16_blk.add(j * 256));
                    } else {
                        decode_tile_k3_to_w_i16::<CB>(tile_ptr, w_i16_blk.add(j * 256));
                    }
                }
                let sc_ptr = x_scales.add(s_idx * EXL3_UNIT128_MAX_BATCH);
                if BITS == 4 {
                    gemm_k4_i16_blk_reduce_add(
                        w_i16_blk,
                        n_sub,
                        x_i16_blk,
                        sub0 * 16,
                        sc_ptr,
                        out_batch,
                        out_off,
                    );
                } else {
                    gemm_k23_i16_blk_reduce_add(
                        w_i16_blk,
                        n_sub,
                        x_i16_blk,
                        sub0 * 16,
                        sc_ptr,
                        out_batch,
                        out_off,
                    );
                }
                sub0 += n_sub;
                s_idx += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 32 * BITS readable bytes, and out_16 has 16 writable f32s.
    unsafe fn tile_add_16_m1<const BITS: u8, const CB: u8>(
        tile_ptr: *const u8,
        vx: __m512,
        out_16: *mut f32,
        dyn_cb: TrellisCodebook,
    ) {
        // SAFETY: tile_ptr has at least 32 * BITS readable bytes and out_16 has 16 writable f32s.
        unsafe {
            let (z0, z1) = load_tile_z0_z1::<BITS>(tile_ptr);
            for g in 0..8 {
                let (w0, w8) = decode_col_pair_spec::<BITS, CB>(tile_ptr, z0, z1, g, dyn_cb);
                let (d0, d8) = hsum_pair_dots(w0, w8, vx);
                *out_16.add(g) += d0;
                *out_16.add(g + 8) += d8;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    // SAFETY: Caller guarantees AVX-512F/BW/DQ/VL/VNNI/FMA/F16C support, tile_ptr has 32 * BITS bytes, and x_batch[m][k_off..+16] & out_batch[m][out_off..+16] are in bounds.
    unsafe fn tile_add_16_batch<const BITS: u8, const CB: u8>(
        tile_ptr: *const u8,
        x_batch: &[&[f32]],
        k_off: usize,
        v_xperm: __m512i,
        out_batch: &mut [&mut [f32]],
        out_off: usize,
        dyn_cb: TrellisCodebook,
    ) {
        let m_batch = x_batch.len().min(out_batch.len());
        let x_slices = x_batch.as_ptr();
        let out_slices = out_batch.as_mut_ptr();
        // SAFETY: tile_ptr has at least 32 * BITS readable bytes; x_batch and out_batch offsets validated by caller for m < m_batch.
        unsafe {
            let (z0, z1) = load_tile_z0_z1::<BITS>(tile_ptr);
            for g in 0..8 {
                let (w0, w8) = decode_col_pair_spec::<BITS, CB>(tile_ptr, z0, z1, g, dyn_cb);
                for m in 0..m_batch {
                    let raw_x = _mm512_loadu_ps((*x_slices.add(m)).as_ptr().add(k_off));
                    let vx = _mm512_permutexvar_ps(v_xperm, raw_x);
                    let (d0, d8) = hsum_pair_dots(w0, w8, vx);
                    let dst = (*out_slices.add(m)).as_mut_ptr().add(out_off);
                    *dst.add(g) += d0;
                    *dst.add(g + 8) += d8;
                }
            }
        }
    }

    macro_rules! dispatch_m23_bits_cb {
        ($bits:expr, $cb:expr, $func:ident, ($($args:expr),* $(,)?)) => {{
            match ($bits, $cb) {
                (4, TrellisCodebook::Mul1E4m3) => { $func::<4, CB_MUL1_E4M3>($($args),*); true }
                (4, TrellisCodebook::Pmul1x) => { $func::<4, CB_PMUL1X>($($args),*); true }
                (4, TrellisCodebook::McgE4m3) => { $func::<4, CB_MCG_E4M3>($($args),*); true }
                (4, TrellisCodebook::Mul1F16Exact) => { $func::<4, CB_MUL1_F16_EXACT>($($args),*); true }
                (4, TrellisCodebook::Pmul1xF16) => { $func::<4, CB_PMUL1X_F16>($($args),*); true }
                (3, TrellisCodebook::Mul1E4m3) => { $func::<3, CB_MUL1_E4M3>($($args),*); true }
                (3, TrellisCodebook::Pmul1x) => { $func::<3, CB_PMUL1X>($($args),*); true }
                (3, TrellisCodebook::McgE4m3) => { $func::<3, CB_MCG_E4M3>($($args),*); true }
                (3, TrellisCodebook::Mul1F16Exact) => { $func::<3, CB_MUL1_F16_EXACT>($($args),*); true }
                (2, TrellisCodebook::Mul1E4m3) => { $func::<2, CB_MUL1_E4M3>($($args),*); true }
                (2, TrellisCodebook::Pmul1x) => { $func::<2, CB_PMUL1X>($($args),*); true }
                (2, TrellisCodebook::McgE4m3) => { $func::<2, CB_MCG_E4M3>($($args),*); true }
                (2, TrellisCodebook::Mul1F16Exact) => { $func::<2, CB_MUL1_F16_EXACT>($($args),*); true }
                _ => false,
            }
        }};
    }

    macro_rules! dispatch_i16_bits_cb {
        ($bits:expr, $cb:expr, $func:ident, ($($args:expr),* $(,)?)) => {{
            match ($bits, $cb) {
                (4, TrellisCodebook::Mul1E4m3) => { $func::<4, CB_MUL1_E4M3>($($args),*); true }
                (4, TrellisCodebook::Pmul1x) => { $func::<4, CB_PMUL1X>($($args),*); true }
                (4, TrellisCodebook::McgE4m3) => { $func::<4, CB_MCG_E4M3>($($args),*); true }
                (3, TrellisCodebook::Mul1E4m3) => { $func::<3, CB_MUL1_E4M3>($($args),*); true }
                (3, TrellisCodebook::Pmul1x) => { $func::<3, CB_PMUL1X>($($args),*); true }
                (3, TrellisCodebook::McgE4m3) => { $func::<3, CB_MCG_E4M3>($($args),*); true }
                (2, TrellisCodebook::Mul1E4m3) => { $func::<2, CB_MUL1_E4M3>($($args),*); true }
                (2, TrellisCodebook::Pmul1x) => { $func::<2, CB_PMUL1X>($($args),*); true }
                (2, TrellisCodebook::McgE4m3) => { $func::<2, CB_MCG_E4M3>($($args),*); true }
                _ => false,
            }
        }};
    }

    macro_rules! dispatch_hot_bits_cb {
        ($bits:expr, $cb:expr, $func:ident, ($($args:expr),* $(,)?)) => {{
            match ($bits, $cb) {
                (4, TrellisCodebook::Mul1E4m3) => $func::<4, CB_MUL1_E4M3>($($args),*, $cb),
                (4, TrellisCodebook::Pmul1x) => $func::<4, CB_PMUL1X>($($args),*, $cb),
                (4, TrellisCodebook::McgE4m3) => $func::<4, CB_MCG_E4M3>($($args),*, $cb),
                (4, TrellisCodebook::Mcg) => $func::<4, CB_MCG>($($args),*, $cb),
                (4, TrellisCodebook::Mul1F16Exact) => $func::<4, CB_MUL1_F16_EXACT>($($args),*, $cb),
                (4, TrellisCodebook::Mul1F16) => $func::<4, CB_MUL1_F16>($($args),*, $cb),
                (4, TrellisCodebook::Pmul1xF16) => $func::<4, CB_PMUL1X_F16>($($args),*, $cb),
                (3, TrellisCodebook::Mul1E4m3) => $func::<3, CB_MUL1_E4M3>($($args),*, $cb),
                (3, TrellisCodebook::Pmul1x) => $func::<3, CB_PMUL1X>($($args),*, $cb),
                (3, TrellisCodebook::McgE4m3) => $func::<3, CB_MCG_E4M3>($($args),*, $cb),
                (3, TrellisCodebook::Mcg) => $func::<3, CB_MCG>($($args),*, $cb),
                (3, TrellisCodebook::Mul1F16Exact) => $func::<3, CB_MUL1_F16_EXACT>($($args),*, $cb),
                (3, TrellisCodebook::Mul1F16) => $func::<3, CB_MUL1_F16>($($args),*, $cb),
                (2, TrellisCodebook::Mul1E4m3) => $func::<2, CB_MUL1_E4M3>($($args),*, $cb),
                (2, TrellisCodebook::Pmul1x) => $func::<2, CB_PMUL1X>($($args),*, $cb),
                (2, TrellisCodebook::McgE4m3) => $func::<2, CB_MCG_E4M3>($($args),*, $cb),
                (2, TrellisCodebook::Mcg) => $func::<2, CB_MCG>($($args),*, $cb),
                (2, TrellisCodebook::Mul1F16Exact) => $func::<2, CB_MUL1_F16_EXACT>($($args),*, $cb),
                (2, TrellisCodebook::Mul1F16) => $func::<2, CB_MUL1_F16>($($args),*, $cb),
                (6, TrellisCodebook::Mul1F16Exact) => $func::<6, CB_MUL1_F16_EXACT>($($args),*, $cb),
                (6, TrellisCodebook::Mul1E4m3) => $func::<6, CB_MUL1_E4M3>($($args),*, $cb),
                (6, TrellisCodebook::Mcg) => $func::<6, CB_MCG>($($args),*, $cb),
                (6, TrellisCodebook::Pmul1xF16) => $func::<6, CB_PMUL1X_F16>($($args),*, $cb),
                (1, _) => $func::<1, CB_DYN>($($args),*, $cb),
                (2, _) => $func::<2, CB_DYN>($($args),*, $cb),
                (3, _) => $func::<3, CB_DYN>($($args),*, $cb),
                (4, _) => $func::<4, CB_DYN>($($args),*, $cb),
                (5, _) => $func::<5, CB_DYN>($($args),*, $cb),
                (6, _) => $func::<6, CB_DYN>($($args),*, $cb),
                (8, _) => $func::<8, CB_DYN>($($args),*, $cb),
                _ => {}
            }
        }};
    }

    macro_rules! dispatch_batch_bits_cb {
        ($bits:expr, $cb:expr, $func:ident, ($($args:expr),* $(,)?)) => {{
            match ($bits, $cb) {
                (4, TrellisCodebook::Mul1E4m3) => $func::<4, CB_MUL1_E4M3>($($args),*, $cb),
                (4, TrellisCodebook::Pmul1x) => $func::<4, CB_PMUL1X>($($args),*, $cb),
                (4, TrellisCodebook::McgE4m3) => $func::<4, CB_MCG_E4M3>($($args),*, $cb),
                (4, TrellisCodebook::Mul1F16Exact) => $func::<4, CB_MUL1_F16_EXACT>($($args),*, $cb),
                (4, TrellisCodebook::Pmul1xF16) => $func::<4, CB_PMUL1X_F16>($($args),*, $cb),
                (3, TrellisCodebook::Mul1E4m3) => $func::<3, CB_MUL1_E4M3>($($args),*, $cb),
                (3, TrellisCodebook::Pmul1x) => $func::<3, CB_PMUL1X>($($args),*, $cb),
                (3, TrellisCodebook::McgE4m3) => $func::<3, CB_MCG_E4M3>($($args),*, $cb),
                (3, TrellisCodebook::Mul1F16Exact) => $func::<3, CB_MUL1_F16_EXACT>($($args),*, $cb),
                (2, TrellisCodebook::Mul1E4m3) => $func::<2, CB_MUL1_E4M3>($($args),*, $cb),
                (2, TrellisCodebook::Pmul1x) => $func::<2, CB_PMUL1X>($($args),*, $cb),
                (2, TrellisCodebook::McgE4m3) => $func::<2, CB_MCG_E4M3>($($args),*, $cb),
                (2, TrellisCodebook::Mul1F16Exact) => $func::<2, CB_MUL1_F16_EXACT>($($args),*, $cb),
                (6, TrellisCodebook::Mul1F16Exact) => $func::<6, CB_MUL1_F16_EXACT>($($args),*, $cb),
                (6, TrellisCodebook::Pmul1xF16) => $func::<6, CB_PMUL1X_F16>($($args),*, $cb),
                (1, _) => $func::<1, CB_DYN>($($args),*, $cb),
                (2, _) => $func::<2, CB_DYN>($($args),*, $cb),
                (3, _) => $func::<3, CB_DYN>($($args),*, $cb),
                (4, _) => $func::<4, CB_DYN>($($args),*, $cb),
                (5, _) => $func::<5, CB_DYN>($($args),*, $cb),
                (6, _) => $func::<6, CB_DYN>($($args),*, $cb),
                (8, _) => $func::<8, CB_DYN>($($args),*, $cb),
                _ => {}
            }
        }};
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees Cascade Lake AVX-512 support and x.len() is a positive multiple of 128.
    pub unsafe fn fwht128_inplace_avx512(x: &mut [f32]) {
        // SAFETY: Static 16-element index/sign arrays cover 64 bytes each.
        let (p1, p2, p4, p8, s1, s2, s4, s8) = unsafe {
            (
                _mm512_loadu_si512(FWHT_PERM_1.as_ptr() as *const __m512i),
                _mm512_loadu_si512(FWHT_PERM_2.as_ptr() as *const __m512i),
                _mm512_loadu_si512(FWHT_PERM_4.as_ptr() as *const __m512i),
                _mm512_loadu_si512(FWHT_PERM_8.as_ptr() as *const __m512i),
                _mm512_castsi512_ps(_mm512_loadu_si512(FWHT_SIGN_1.as_ptr() as *const __m512i)),
                _mm512_castsi512_ps(_mm512_loadu_si512(FWHT_SIGN_2.as_ptr() as *const __m512i)),
                _mm512_castsi512_ps(_mm512_loadu_si512(FWHT_SIGN_4.as_ptr() as *const __m512i)),
                _mm512_castsi512_ps(_mm512_loadu_si512(FWHT_SIGN_8.as_ptr() as *const __m512i)),
            )
        };
        let v_inv = _mm512_set1_ps(EXL3_FWHT128_INV_SQRT);
        let n_blocks = x.len() / EXL3_HADAMARD_DIM;
        let base_ptr = x.as_mut_ptr();
        for blk in 0..n_blocks {
            // SAFETY: blk < x.len() / 128 guarantees all 8 * 16 = 128 floats are in bounds.
            unsafe {
                let ptr = base_ptr.add(blk * EXL3_HADAMARD_DIM);
                let mut regs = [
                    _mm512_loadu_ps(ptr),
                    _mm512_loadu_ps(ptr.add(16)),
                    _mm512_loadu_ps(ptr.add(32)),
                    _mm512_loadu_ps(ptr.add(48)),
                    _mm512_loadu_ps(ptr.add(64)),
                    _mm512_loadu_ps(ptr.add(80)),
                    _mm512_loadu_ps(ptr.add(96)),
                    _mm512_loadu_ps(ptr.add(112)),
                ];
                for v in regs.iter_mut() {
                    let t1 = _mm512_permutexvar_ps(p1, *v);
                    *v = _mm512_add_ps(t1, _mm512_xor_ps(*v, s1));
                    let t2 = _mm512_permutexvar_ps(p2, *v);
                    *v = _mm512_add_ps(t2, _mm512_xor_ps(*v, s2));
                    let t4 = _mm512_permutexvar_ps(p4, *v);
                    *v = _mm512_add_ps(t4, _mm512_xor_ps(*v, s4));
                    let t8 = _mm512_permutexvar_ps(p8, *v);
                    *v = _mm512_add_ps(t8, _mm512_xor_ps(*v, s8));
                }
                for pair in [0usize, 2, 4, 6] {
                    let a = regs[pair];
                    let b = regs[pair + 1];
                    regs[pair] = _mm512_add_ps(a, b);
                    regs[pair + 1] = _mm512_sub_ps(a, b);
                }
                for pair in [0usize, 1, 4, 5] {
                    let a = regs[pair];
                    let b = regs[pair + 2];
                    regs[pair] = _mm512_add_ps(a, b);
                    regs[pair + 2] = _mm512_sub_ps(a, b);
                }
                for pair in [0usize, 1, 2, 3] {
                    let a = regs[pair];
                    let b = regs[pair + 4];
                    regs[pair] = _mm512_mul_ps(_mm512_add_ps(a, b), v_inv);
                    regs[pair + 4] = _mm512_mul_ps(_mm512_sub_ps(a, b), v_inv);
                }
                _mm512_storeu_ps(ptr, regs[0]);
                _mm512_storeu_ps(ptr.add(16), regs[1]);
                _mm512_storeu_ps(ptr.add(32), regs[2]);
                _mm512_storeu_ps(ptr.add(48), regs[3]);
                _mm512_storeu_ps(ptr.add(64), regs[4]);
                _mm512_storeu_ps(ptr.add(80), regs[5]);
                _mm512_storeu_ps(ptr.add(96), regs[6]);
                _mm512_storeu_ps(ptr.add(112), regs[7]);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, validated trellis/x/out shapes, and 1 <= x_batch.len() <= EXL3_CPU_MAX_BATCH.
    unsafe fn trellis_matmul_raw_spec<const BITS: u8, const CB: u8>(
        trellis: &[u8],
        k_tiles: usize,
        n_tiles: usize,
        x_batch: &[&[f32]],
        out_batch: &mut [&mut [f32]],
        dyn_cb: TrellisCodebook,
    ) {
        let tb = 32 * (BITS as usize);
        let m_batch = x_batch.len();
        // SAFETY: Caller guarantees Cascade Lake AVX-512 support and X_PERM_IDX has 16 i32 lanes.
        let v_xperm = unsafe { _mm512_loadu_si512(X_PERM_IDX.as_ptr() as *const __m512i) };
        for out in out_batch.iter_mut() {
            out.fill(0.0);
        }
        let base_ptr = trellis.as_ptr();
        for kt in 0..k_tiles {
            let k_off = kt * 16;
            if m_batch == 1 {
                // SAFETY: Caller validated x_batch[0].len() == k_tiles * 16, trellis.len() == k_tiles * n_tiles * tb, and out_batch[0].len() == n_tiles * 16.
                unsafe {
                    let vx = _mm512_permutexvar_ps(
                        v_xperm,
                        _mm512_loadu_ps(x_batch[0].as_ptr().add(k_off)),
                    );
                    let out_ptr = out_batch[0].as_mut_ptr();
                    for nt in 0..n_tiles {
                        let tile_ptr = base_ptr.add((kt * n_tiles + nt) * tb);
                        tile_add_16_m1::<BITS, CB>(tile_ptr, vx, out_ptr.add(nt * 16), dyn_cb);
                    }
                }
            } else {
                for nt in 0..n_tiles {
                    // SAFETY: Caller validated trellis.len() == k_tiles * n_tiles * tb and x_batch/out_batch lengths.
                    unsafe {
                        let tile_ptr = base_ptr.add((kt * n_tiles + nt) * tb);
                        tile_add_16_batch::<BITS, CB>(
                            tile_ptr,
                            x_batch,
                            k_off,
                            v_xperm,
                            out_batch,
                            nt * 16,
                            dyn_cb,
                        );
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, validated trellis/x/out shapes, and 1 <= x_batch.len() <= EXL3_CPU_MAX_BATCH.
    pub unsafe fn trellis_matmul_raw_avx512(
        trellis: &[u8],
        k_tiles: usize,
        n_tiles: usize,
        _tile_bytes: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_batch: &[&[f32]],
        out_batch: &mut [&mut [f32]],
    ) {
        // SAFETY: Caller validated AVX-512 support and all tensor shapes.
        unsafe {
            dispatch_batch_bits_cb!(
                bits,
                codebook,
                trellis_matmul_raw_spec,
                (trellis, k_tiles, n_tiles, x_batch, out_batch)
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, validated band_bytes shape (k_tiles * band_nt * 32 * BITS), band_nt <= 4, and 1 <= x_batch.len() <= EXL3_CPU_MAX_BATCH.
    unsafe fn trellis_band_matmul_swizzled_spec<const BITS: u8, const CB: u8>(
        band_bytes: &[u8],
        k_tiles: usize,
        band_nt: usize,
        x_batch: &[&[f32]],
        out_band_batch: &mut [&mut [f32]],
        dyn_cb: TrellisCodebook,
    ) {
        let tb = 32 * (BITS as usize);
        let m_batch = x_batch.len();
        // SAFETY: Caller guarantees Cascade Lake AVX-512 support and X_PERM_IDX has 16 i32 lanes.
        let v_xperm = unsafe { _mm512_loadu_si512(X_PERM_IDX.as_ptr() as *const __m512i) };
        for out in out_band_batch.iter_mut() {
            out.fill(0.0);
        }
        let base_ptr = band_bytes.as_ptr();
        for kt in 0..k_tiles {
            let k_off = kt * 16;
            if m_batch == 1 {
                // SAFETY: Caller validated x_batch[0].len() == k_tiles * 16, band_bytes.len() == k_tiles * band_nt * tb, and out_band_batch[0].len() == band_nt * 16.
                unsafe {
                    let vx = _mm512_permutexvar_ps(
                        v_xperm,
                        _mm512_loadu_ps(x_batch[0].as_ptr().add(k_off)),
                    );
                    let out_ptr = out_band_batch[0].as_mut_ptr();
                    for sub in 0..band_nt {
                        let tile_ptr = base_ptr.add((kt * band_nt + sub) * tb);
                        tile_add_16_m1::<BITS, CB>(tile_ptr, vx, out_ptr.add(sub * 16), dyn_cb);
                    }
                }
            } else {
                for sub in 0..band_nt {
                    // SAFETY: Caller validated band_bytes.len() == k_tiles * band_nt * tb and x_batch/out_band_batch lengths.
                    unsafe {
                        let tile_ptr = base_ptr.add((kt * band_nt + sub) * tb);
                        tile_add_16_batch::<BITS, CB>(
                            tile_ptr,
                            x_batch,
                            k_off,
                            v_xperm,
                            out_band_batch,
                            sub * 16,
                            dyn_cb,
                        );
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, validated band_bytes shape (k_tiles * band_nt * tile_bytes), and 1 <= x_batch.len() <= EXL3_CPU_MAX_BATCH.
    pub unsafe fn trellis_band_matmul_swizzled_avx512(
        band_bytes: &[u8],
        k_tiles: usize,
        band_nt: usize,
        _tile_bytes: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_batch: &[&[f32]],
        out_band_batch: &mut [&mut [f32]],
    ) {
        // SAFETY: Caller validated AVX-512 support and band_bytes / batch shapes.
        unsafe {
            dispatch_batch_bits_cb!(
                bits,
                codebook,
                trellis_band_matmul_swizzled_spec,
                (band_bytes, k_tiles, band_nt, x_batch, out_band_batch)
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support and validated Int8G64 matrix dimensions.
    pub unsafe fn int8_g64_matvec_avx512(
        qweight: &[i8],
        scales_f16: &[u16],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let groups = cols / INT8_G64_GROUP;
        let x_ptr = x.as_ptr();
        for r in 0..rows {
            let row_q = qweight.as_ptr();
            let row_q_off = r * cols;
            let scale_off = r * groups;
            let mut row_acc = 0.0f32;
            for g in 0..groups {
                let s = f16_bits_to_f32(scales_f16[scale_off + g]);
                let c_off = g * INT8_G64_GROUP;
                // SAFETY: r < rows and g < cols / 64 guarantee all 64 i8 weights and 64 f32 inputs are in bounds.
                let group_sum = unsafe {
                    let qp = row_q.add(row_q_off + c_off);
                    let xp = x_ptr.add(c_off);
                    let w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp as *const __m128i,
                    )));
                    let w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp.add(16) as *const __m128i,
                    )));
                    let w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp.add(32) as *const __m128i,
                    )));
                    let w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp.add(48) as *const __m128i,
                    )));
                    let p0 = _mm512_mul_ps(w0, _mm512_loadu_ps(xp));
                    let p1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(16)), p0);
                    let p2 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp.add(32)), p1);
                    let p3 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp.add(48)), p2);
                    _mm512_reduce_add_ps(p3)
                };
                row_acc += group_sum * s;
            }
            out[r] = row_acc;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support and validated Fp8E4m3Block128 dimensions.
    pub unsafe fn fp8_e4m3_block128_matvec_avx512(
        qweight: &[u8],
        scale_inv: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let scale_cols = cols.div_ceil(FP8_BLOCK128_DIM);
        let lut_ptr = E4M3_TO_F32.as_ptr() as *const i32;
        let q_base = qweight.as_ptr();
        let x_ptr = x.as_ptr();
        for r in 0..rows {
            let br = r / FP8_BLOCK128_DIM;
            let s_row = br * scale_cols;
            let row_off = r * cols;
            let mut row_acc = 0.0f32;
            for bc in 0..scale_cols {
                let s = scale_inv[s_row + bc];
                let c0 = bc * FP8_BLOCK128_DIM;
                let c1 = (c0 + FP8_BLOCK128_DIM).min(cols);
                let mut c = c0;
                let mut v_acc = _mm512_setzero_ps();
                while c + 16 <= c1 {
                    // SAFETY: c + 16 <= cols guarantees 16 u8 weights and 16 f32 inputs are in bounds; u8 idx < 256.
                    unsafe {
                        let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                            q_base.add(row_off + c) as *const __m128i,
                        ));
                        let w = _mm512_castsi512_ps(_mm512_i32gather_epi32::<4>(idx, lut_ptr));
                        let xv = _mm512_loadu_ps(x_ptr.add(c));
                        v_acc = _mm512_fmadd_ps(w, xv, v_acc);
                    }
                    c += 16;
                }
                let mut blk_sum = _mm512_reduce_add_ps(v_acc);
                while c < c1 {
                    blk_sum += E4M3_TO_F32[qweight[row_off + c] as usize] * x[c];
                    c += 1;
                }
                row_acc += blk_sum * s;
            }
            out[r] = row_acc;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support and validated Int8G64 matrix dimensions (weights_raw.len() == rows * cols, scales_f16_raw.len() == rows * (cols/64) * 2).
    pub unsafe fn int8_g64_matvec_bytes_f16_avx512(
        weights_raw: &[u8],
        scales_f16_raw: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let groups = cols / INT8_G64_GROUP;
        let x_ptr = x.as_ptr();
        let row_q = weights_raw.as_ptr();
        for r in 0..rows {
            let row_q_off = r * cols;
            let scale_off = r * groups;
            let mut row_acc = 0.0f32;
            for g in 0..groups {
                let sb = (scale_off + g) * 2;
                let s = f16_bits_to_f32(u16::from_le_bytes([
                    scales_f16_raw[sb],
                    scales_f16_raw[sb + 1],
                ]));
                let c_off = g * INT8_G64_GROUP;
                // SAFETY: r < rows and g < cols / 64 guarantee all 64 i8 weights and 64 f32 inputs are in bounds.
                let group_sum = unsafe {
                    let qp = row_q.add(row_q_off + c_off);
                    let xp = x_ptr.add(c_off);
                    let w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp as *const __m128i,
                    )));
                    let w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp.add(16) as *const __m128i,
                    )));
                    let w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp.add(32) as *const __m128i,
                    )));
                    let w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        qp.add(48) as *const __m128i,
                    )));
                    let p0 = _mm512_mul_ps(w0, _mm512_loadu_ps(xp));
                    let p1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(16)), p0);
                    let p2 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp.add(32)), p1);
                    let p3 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp.add(48)), p2);
                    _mm512_reduce_add_ps(p3)
                };
                row_acc += group_sum * s;
            }
            out[r] = row_acc;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512 support, unit_ptr covers k_tiles * 8 * 32 * BITS bytes, next_unit_ptr (if non-null) covers at least 64 * 32 * BITS bytes, acc_cols covers 256 writable f32s, x_rot_ptr covers k_tiles * 16 f32s, x_perm_blk covers 128 writable f32s, and out_ptr covers 128 writable f32s.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trellis_out_major_unit128_m1_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        k_tiles: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        x_is_prepermuted: bool,
        acc_cols: *mut f32,
        x_rot_ptr: *const f32,
        x_perm_blk: *mut f32,
        out_ptr: *mut f32,
        accumulate: bool,
        dyn_cb: TrellisCodebook,
    ) {
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        if !accumulate {
            let v_zero = _mm512_setzero_ps();
            for ct in 0..8 {
                // SAFETY: out_ptr covers 128 writable floats.
                unsafe {
                    _mm512_storeu_ps(out_ptr.add(ct * 16), v_zero);
                }
            }
        }
        if k_tiles > 0 {
            // SAFETY: k_tiles > 0 guarantees unit_ptr has at least row_bytes readable bytes.
            unsafe {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
        }
        let mut kt_blk = 0usize;
        while kt_blk < k_tiles {
            let n_rows = (k_tiles - kt_blk).min(8);
            // SAFETY: kt_blk + n_rows <= k_tiles guarantees blk_ptr, x_rot_ptr, and pf_base (when non-null) are in bounds.
            unsafe {
                let blk_ptr = unit_ptr.add(kt_blk * row_bytes);
                let x_src = x_rot_ptr.add(kt_blk * 16);
                let x_blk_ptr = if x_is_prepermuted {
                    x_src
                } else {
                    permute_x_tiles_for_spec::<BITS, CB>(x_src, x_perm_blk, n_rows);
                    x_perm_blk as *const f32
                };
                let pf_base = if kt_blk + 16 <= k_tiles {
                    blk_ptr.add(blk_bytes)
                } else if kt_blk + n_rows == k_tiles && !next_unit_ptr.is_null() {
                    next_unit_ptr
                } else {
                    core::ptr::null()
                };
                for ct in 0..8 {
                    let pf_col = prefetch_m1_ct::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    unit128_block_m1_add::<BITS, CB>(
                        blk_ptr,
                        pf_col,
                        n_rows,
                        ct,
                        acc_cols,
                        x_blk_ptr,
                        out_ptr.add(ct * 16),
                        dyn_cb,
                    );
                }
            }
            kt_blk += n_rows;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512 support, unit_bytes len == k_tiles * 8 * tile_bytes, next_unit_ptr (if non-null) covers at least 64 * tile_bytes, x_rot.len() == k_tiles * 16, out_128.len() == 128.
    pub unsafe fn trellis_out_major_unit128_matvec_with_hint_avx512(
        unit_bytes: &[u8],
        k_tiles: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_rot: &[f32],
        out_128: &mut [f32],
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        x_is_prepermuted: bool,
    ) {
        let mut x_perm_blk = core::mem::MaybeUninit::<AlignedBuf<EXL3_HADAMARD_DIM>>::uninit();
        let mut acc_cols = core::mem::MaybeUninit::<AlignedBuf<256>>::uninit();
        // SAFETY: Caller validated AVX-512 support, unit_bytes, next_unit_ptr, x_rot, and out_128 lengths; x_perm_blk and acc_cols are initialized before reads.
        unsafe {
            dispatch_hot_bits_cb!(
                bits,
                codebook,
                trellis_out_major_unit128_m1_spec,
                (
                    unit_bytes.as_ptr(),
                    k_tiles,
                    next_unit_ptr,
                    hint,
                    x_is_prepermuted,
                    acc_cols.as_mut_ptr() as *mut f32,
                    x_rot.as_ptr(),
                    x_perm_blk.as_mut_ptr() as *mut f32,
                    out_128.as_mut_ptr(),
                    false
                )
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, unit_bytes len == k_tiles * 8 * tile_bytes, x_rot.len() == k_tiles * 16, out_128.len() == 128.
    pub unsafe fn trellis_out_major_unit128_matvec_avx512(
        unit_bytes: &[u8],
        k_tiles: usize,
        _tile_bytes: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_rot: &[f32],
        out_128: &mut [f32],
    ) {
        // SAFETY: Caller validated AVX-512 support, unit_bytes, x_rot, and out_128 lengths.
        unsafe {
            trellis_out_major_unit128_matvec_with_hint_avx512(
                unit_bytes,
                k_tiles,
                bits,
                codebook,
                x_rot,
                out_128,
                core::ptr::null(),
                Exlr8PrefetchHint::T0Burst,
                false,
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512 support, unit_ptr covers k_tiles * 8 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, x_batch/out_batch have len >= 2 covering k_tiles * 16 and 128 f32s, and x_perm_blk covers 2 * 128 writable f32s.
    unsafe fn trellis_out_major_unit128_m2_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        k_tiles: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        x_batch: &[&[f32]],
        x_perm_blk: *mut f32,
        out_batch: &mut [&mut [f32]],
    ) {
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        let x_slices = x_batch.as_ptr();
        let out_slices = out_batch.as_mut_ptr();
        if k_tiles > 0 {
            // SAFETY: k_tiles > 0 guarantees unit_ptr has at least row_bytes readable bytes.
            unsafe {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
        }
        // SAFETY: Caller validated x_batch/out_batch len >= 2 and all slice bounds.
        unsafe {
            let x0_base = (*x_slices).as_ptr();
            let x1_base = (*x_slices.add(1)).as_ptr();
            let o0_base = (*out_slices).as_mut_ptr();
            let o1_base = (*out_slices.add(1)).as_mut_ptr();
            let mut kt_blk = 0usize;
            while kt_blk < k_tiles {
                let n_rows = (k_tiles - kt_blk).min(8);
                let x_off = kt_blk * 16;
                permute_x_tiles_for_spec::<BITS, CB>(x0_base.add(x_off), x_perm_blk, n_rows);
                permute_x_tiles_for_spec::<BITS, CB>(
                    x1_base.add(x_off),
                    x_perm_blk.add(EXL3_HADAMARD_DIM),
                    n_rows,
                );
                let blk_ptr = unit_ptr.add(kt_blk * row_bytes);
                let pf_base = if kt_blk + 16 <= k_tiles {
                    blk_ptr.add(blk_bytes)
                } else if kt_blk + n_rows == k_tiles && !next_unit_ptr.is_null() {
                    next_unit_ptr
                } else {
                    core::ptr::null()
                };
                for ct in 0..8 {
                    prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    let o_off = ct * 16;
                    unit128_block_m2_add::<BITS, CB>(
                        blk_ptr,
                        n_rows,
                        ct,
                        x_perm_blk,
                        o0_base.add(o_off),
                        o1_base.add(o_off),
                    );
                }
                kt_blk += n_rows;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512 support, unit_ptr covers k_tiles * 8 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, x_batch/out_batch have len >= 3 covering k_tiles * 16 and 128 f32s, and x_perm_blk covers 3 * 128 writable f32s.
    unsafe fn trellis_out_major_unit128_m3_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        k_tiles: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        x_batch: &[&[f32]],
        x_perm_blk: *mut f32,
        out_batch: &mut [&mut [f32]],
    ) {
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        let x_slices = x_batch.as_ptr();
        let out_slices = out_batch.as_mut_ptr();
        if k_tiles > 0 {
            // SAFETY: k_tiles > 0 guarantees unit_ptr has at least row_bytes readable bytes.
            unsafe {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
        }
        // SAFETY: Caller validated x_batch/out_batch len >= 3 and all slice bounds.
        unsafe {
            let x0_base = (*x_slices).as_ptr();
            let x1_base = (*x_slices.add(1)).as_ptr();
            let x2_base = (*x_slices.add(2)).as_ptr();
            let o0_base = (*out_slices).as_mut_ptr();
            let o1_base = (*out_slices.add(1)).as_mut_ptr();
            let o2_base = (*out_slices.add(2)).as_mut_ptr();
            let mut kt_blk = 0usize;
            while kt_blk < k_tiles {
                let n_rows = (k_tiles - kt_blk).min(8);
                let x_off = kt_blk * 16;
                permute_x_tiles_for_spec::<BITS, CB>(x0_base.add(x_off), x_perm_blk, n_rows);
                permute_x_tiles_for_spec::<BITS, CB>(
                    x1_base.add(x_off),
                    x_perm_blk.add(EXL3_HADAMARD_DIM),
                    n_rows,
                );
                permute_x_tiles_for_spec::<BITS, CB>(
                    x2_base.add(x_off),
                    x_perm_blk.add(2 * EXL3_HADAMARD_DIM),
                    n_rows,
                );
                let blk_ptr = unit_ptr.add(kt_blk * row_bytes);
                let pf_base = if kt_blk + 16 <= k_tiles {
                    blk_ptr.add(blk_bytes)
                } else if kt_blk + n_rows == k_tiles && !next_unit_ptr.is_null() {
                    next_unit_ptr
                } else {
                    core::ptr::null()
                };
                for ct in 0..8 {
                    prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    let o_off = ct * 16;
                    unit128_block_m3_add::<BITS, CB>(
                        blk_ptr,
                        n_rows,
                        ct,
                        x_perm_blk,
                        o0_base.add(o_off),
                        o1_base.add(o_off),
                        o2_base.add(o_off),
                    );
                }
                kt_blk += n_rows;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512 support, unit_ptr covers k_tiles * 8 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, w_blk has 8 * 256 writable f32s, x_perm_blk covers out_batch.len() * 128 writable f32s, and x_batch/out_batch are in bounds.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trellis_out_major_unit128_batch_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        k_tiles: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        w_blk: *mut f32,
        x_batch: &[&[f32]],
        x_perm_blk: *mut f32,
        out_batch: &mut [&mut [f32]],
        dyn_cb: TrellisCodebook,
    ) {
        let m_batch = x_batch.len().min(out_batch.len());
        let x_slices = x_batch.as_ptr();
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        if k_tiles > 0 {
            // SAFETY: k_tiles > 0 guarantees unit_ptr has at least row_bytes readable bytes.
            unsafe {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
        }
        let mut kt_blk = 0usize;
        while kt_blk < k_tiles {
            let n_rows = (k_tiles - kt_blk).min(8);
            // SAFETY: kt_blk + n_rows <= k_tiles guarantees blk_ptr, x_batch, x_perm_blk, and out_batch are in bounds.
            unsafe {
                let x_off = kt_blk * 16;
                for m in 0..m_batch {
                    permute_x_tiles_for_spec::<BITS, CB>(
                        (*x_slices.add(m)).as_ptr().add(x_off),
                        x_perm_blk.add(m * EXL3_HADAMARD_DIM),
                        n_rows,
                    );
                }
                let blk_ptr = unit_ptr.add(kt_blk * row_bytes);
                let pf_base = if kt_blk + 16 <= k_tiles {
                    blk_ptr.add(blk_bytes)
                } else if kt_blk + n_rows == k_tiles && !next_unit_ptr.is_null() {
                    next_unit_ptr
                } else {
                    core::ptr::null()
                };
                for ct in 0..8 {
                    prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    unit128_block_batch_add::<BITS, CB>(
                        blk_ptr,
                        n_rows,
                        ct,
                        w_blk,
                        x_perm_blk,
                        out_batch,
                        ct * 16,
                        dyn_cb,
                    );
                }
            }
            kt_blk += n_rows;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, unit_ptr covers k_tiles * 8 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, w_i16_blk has 4 * 256 writable i16s, x_i16_blk has out_batch.len() * 128 writable i16s, x_scales has 4 * EXL3_UNIT128_MAX_BATCH writable f32s, and x_batch/out_batch are in bounds.
    unsafe fn trellis_out_major_unit128_batch_i16_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        k_tiles: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        w_i16_blk: *mut i16,
        x_batch: &[&[f32]],
        x_i16_blk: *mut i16,
        x_scales: *mut f32,
        out_batch: &mut [&mut [f32]],
    ) {
        let m_batch = x_batch.len().min(out_batch.len());
        let x_slices = x_batch.as_ptr();
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        let sub_tiles = if BITS == 4 { 4usize } else { 2usize };
        if k_tiles > 0 {
            // SAFETY: k_tiles > 0 guarantees unit_ptr has at least row_bytes readable bytes.
            unsafe {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
        }
        let mut kt_blk = 0usize;
        while kt_blk < k_tiles {
            let n_rows = (k_tiles - kt_blk).min(8);
            // SAFETY: kt_blk + n_rows <= k_tiles guarantees blk_ptr, x_batch, x_i16_blk, x_scales, and out_batch are in bounds.
            unsafe {
                let mut sub0 = 0usize;
                let mut s_idx = 0usize;
                while sub0 < n_rows {
                    let n_sub = (n_rows - sub0).min(sub_tiles);
                    let x_off = (kt_blk + sub0) * 16;
                    for m in 0..m_batch {
                        let sc = quantize_x_subblk_i16::<BITS>(
                            (*x_slices.add(m)).as_ptr().add(x_off),
                            n_sub,
                            x_i16_blk.add(m * EXL3_HADAMARD_DIM + sub0 * 16),
                        );
                        *x_scales.add(s_idx * EXL3_UNIT128_MAX_BATCH + m) = sc;
                    }
                    sub0 += n_sub;
                    s_idx += 1;
                }
                let blk_ptr = unit_ptr.add(kt_blk * row_bytes);
                let pf_base = if kt_blk + 16 <= k_tiles {
                    blk_ptr.add(blk_bytes)
                } else if kt_blk + n_rows == k_tiles && !next_unit_ptr.is_null() {
                    next_unit_ptr
                } else {
                    core::ptr::null()
                };
                for ct in 0..8 {
                    prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    unit128_block_batch_i16_add::<BITS, CB>(
                        blk_ptr,
                        n_rows,
                        ct,
                        w_i16_blk,
                        x_i16_blk,
                        x_scales,
                        out_batch,
                        ct * 16,
                    );
                }
            }
            kt_blk += n_rows;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512 support, unit_bytes len == k_tiles * 8 * 32 * bits, next_unit_ptr (if non-null) covers at least 64 * 32 * bits bytes, 1 <= x_batch.len() <= EXL3_UNIT128_MAX_BATCH.
    pub unsafe fn trellis_out_major_unit128_batch_with_hint_avx512(
        unit_bytes: &[u8],
        k_tiles: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_batch: &[&[f32]],
        out_batch: &mut [&mut [f32]],
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        allow_i16: bool,
    ) {
        let m_batch = x_batch.len().min(out_batch.len());
        if m_batch == 0 {
            return;
        }
        for out in out_batch.iter_mut() {
            out.fill(0.0);
        }
        let base_ptr = unit_bytes.as_ptr();
        if m_batch == 2 {
            let mut x_perm_blk =
                core::mem::MaybeUninit::<AlignedBuf<{ 2 * EXL3_HADAMARD_DIM }>>::uninit();
            // SAFETY: Caller validated AVX-512 support, unit_bytes, next_unit_ptr, x_batch, and out_batch bounds for m_batch == 2.
            let handled = unsafe {
                dispatch_m23_bits_cb!(
                    bits,
                    codebook,
                    trellis_out_major_unit128_m2_spec,
                    (
                        base_ptr,
                        k_tiles,
                        next_unit_ptr,
                        hint,
                        x_batch,
                        x_perm_blk.as_mut_ptr() as *mut f32,
                        out_batch
                    )
                )
            };
            if handled {
                return;
            }
        } else if m_batch == 3 {
            let mut x_perm_blk =
                core::mem::MaybeUninit::<AlignedBuf<{ 3 * EXL3_HADAMARD_DIM }>>::uninit();
            // SAFETY: Caller validated AVX-512 support, unit_bytes, next_unit_ptr, x_batch, and out_batch bounds for m_batch == 3.
            let handled = unsafe {
                dispatch_m23_bits_cb!(
                    bits,
                    codebook,
                    trellis_out_major_unit128_m3_spec,
                    (
                        base_ptr,
                        k_tiles,
                        next_unit_ptr,
                        hint,
                        x_batch,
                        x_perm_blk.as_mut_ptr() as *mut f32,
                        out_batch
                    )
                )
            };
            if handled {
                return;
            }
        } else if allow_i16 && m_batch >= EXL3_I16_MIN_BATCH {
            let mut w_i16_blk = core::mem::MaybeUninit::<AlignedBufI16<{ 4 * 256 }>>::uninit();
            let mut x_i16_blk = core::mem::MaybeUninit::<
                AlignedBufI16<{ EXL3_UNIT128_MAX_BATCH * EXL3_HADAMARD_DIM }>,
            >::uninit();
            let mut x_scales =
                core::mem::MaybeUninit::<AlignedBuf<{ 4 * EXL3_UNIT128_MAX_BATCH }>>::uninit();
            // SAFETY: Caller validated AVX-512F/BW/VNNI support, unit_bytes, next_unit_ptr, x_batch, and out_batch bounds.
            let handled = unsafe {
                dispatch_i16_bits_cb!(
                    bits,
                    codebook,
                    trellis_out_major_unit128_batch_i16_spec,
                    (
                        base_ptr,
                        k_tiles,
                        next_unit_ptr,
                        hint,
                        w_i16_blk.as_mut_ptr() as *mut i16,
                        x_batch,
                        x_i16_blk.as_mut_ptr() as *mut i16,
                        x_scales.as_mut_ptr() as *mut f32,
                        out_batch
                    )
                )
            };
            if handled {
                return;
            }
        }
        let mut x_perm_blk = core::mem::MaybeUninit::<
            AlignedBuf<{ EXL3_UNIT128_MAX_BATCH * EXL3_HADAMARD_DIM }>,
        >::uninit();
        let mut w_blk = core::mem::MaybeUninit::<AlignedBuf<{ 8 * 256 }>>::uninit();
        // SAFETY: Caller validated AVX-512 support, m_batch <= EXL3_UNIT128_MAX_BATCH, and unit_bytes/next_unit_ptr/x_batch/out_batch lengths.
        unsafe {
            dispatch_batch_bits_cb!(
                bits,
                codebook,
                trellis_out_major_unit128_batch_spec,
                (
                    base_ptr,
                    k_tiles,
                    next_unit_ptr,
                    hint,
                    w_blk.as_mut_ptr() as *mut f32,
                    x_batch,
                    x_perm_blk.as_mut_ptr() as *mut f32,
                    out_batch
                )
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, unit_bytes len == k_tiles * 8 * 32 * bits, 1 <= x_batch.len() <= EXL3_UNIT128_MAX_BATCH.
    pub unsafe fn trellis_out_major_unit128_batch_avx512(
        unit_bytes: &[u8],
        k_tiles: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_batch: &[&[f32]],
        out_batch: &mut [&mut [f32]],
    ) {
        // SAFETY: Caller validated AVX-512 support, unit_bytes, x_batch, and out_batch lengths.
        unsafe {
            trellis_out_major_unit128_batch_with_hint_avx512(
                unit_bytes,
                k_tiles,
                bits,
                codebook,
                x_batch,
                out_batch,
                core::ptr::null(),
                Exlr8PrefetchHint::T0Burst,
                false,
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512 support, unit_ptr covers n_blocks * 64 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, n_rows == 8, acc_cols covers 256 writable f32s, x_rot_ptr and x_perm_ptr cover 128 f32s, and out_base covers n_blocks * 128 writable f32s.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trellis_in_major_unit128_m1_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        n_blocks: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        n_rows: usize,
        acc_cols: *mut f32,
        x_rot_ptr: *const f32,
        x_perm_ptr: *mut f32,
        out_base: *mut f32,
        accumulate: bool,
        dyn_cb: TrellisCodebook,
    ) {
        // SAFETY: x_rot_ptr and x_perm_ptr cover n_rows * 16 = 128 f32s.
        unsafe {
            permute_x_tiles_for_spec::<BITS, CB>(x_rot_ptr, x_perm_ptr, n_rows);
        }
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        if n_blocks > 0 {
            // SAFETY: n_blocks > 0 guarantees unit_ptr has at least row_bytes readable bytes.
            unsafe {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
        }
        let v_zero = _mm512_setzero_ps();
        for b in 0..n_blocks {
            // SAFETY: b < n_blocks guarantees out_base[b*128..+128] and 64 tiles at blk_ptr are in bounds; pf_base is validated when non-null.
            unsafe {
                let blk_ptr = unit_ptr.add(b * blk_bytes);
                let out_ptr = out_base.add(b * EXL3_HADAMARD_DIM);
                if !accumulate {
                    for ct in 0..8 {
                        _mm512_storeu_ps(out_ptr.add(ct * 16), v_zero);
                    }
                }
                let pf_base = if b + 1 < n_blocks {
                    blk_ptr.add(blk_bytes)
                } else {
                    next_unit_ptr
                };
                for ct in 0..8 {
                    let pf_col = prefetch_m1_ct::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    unit128_block_m1_add::<BITS, CB>(
                        blk_ptr,
                        pf_col,
                        n_rows,
                        ct,
                        acc_cols,
                        x_perm_ptr,
                        out_ptr.add(ct * 16),
                        dyn_cb,
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512 support, every unit has len == n_blocks * 64 * (32 * unit.bits), final_next_ptr (if non-null) covers at least 64 * 32 * last_unit.bits bytes, x_rot.len() == units.len() * 128, and out_z.len() == n_blocks * 128.
    pub unsafe fn trellis_in_major_unit128_matvec_with_hint_avx512(
        units: &[super::Exlr8UnitSlice<'_>],
        n_blocks: usize,
        x_rot: &[f32],
        out_z: &mut [f32],
        accumulate: bool,
        final_next_ptr: *const u8,
        hint: Exlr8PrefetchHint,
    ) {
        if units.is_empty() {
            if !accumulate {
                out_z.fill(0.0);
            }
            return;
        }
        let mut x_perm = core::mem::MaybeUninit::<AlignedBuf<EXL3_HADAMARD_DIM>>::uninit();
        let mut acc_cols = core::mem::MaybeUninit::<AlignedBuf<256>>::uninit();
        let x_ptr = x_rot.as_ptr();
        let out_base = out_z.as_mut_ptr();
        let n_rows = EXL3_HADAMARD_DIM >> 4;
        for (u, &unit) in units.iter().enumerate() {
            let acc_flag = accumulate || u > 0;
            let cur_blk_bytes = 64usize * 32usize * (unit.bits as usize);
            let next_ptr = if u + 1 < units.len() {
                if units[u + 1].bytes.len() >= cur_blk_bytes {
                    units[u + 1].bytes.as_ptr()
                } else {
                    core::ptr::null()
                }
            } else {
                final_next_ptr
            };
            // SAFETY: Caller validated AVX-512 support and every unit's byte len, x_rot, and out_z; next_ptr covers >= cur_blk_bytes when non-null.
            unsafe {
                dispatch_hot_bits_cb!(
                    unit.bits,
                    unit.codebook,
                    trellis_in_major_unit128_m1_spec,
                    (
                        unit.bytes.as_ptr(),
                        n_blocks,
                        next_ptr,
                        hint,
                        n_rows,
                        acc_cols.as_mut_ptr() as *mut f32,
                        x_ptr.add(u * EXL3_HADAMARD_DIM),
                        x_perm.as_mut_ptr() as *mut f32,
                        out_base,
                        acc_flag
                    )
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, every unit has len == n_blocks * 64 * (32 * unit.bits), x_rot.len() == units.len() * 128, and out_z.len() == n_blocks * 128.
    pub unsafe fn trellis_in_major_unit128_matvec_avx512(
        units: &[super::Exlr8UnitSlice<'_>],
        n_blocks: usize,
        x_rot: &[f32],
        out_z: &mut [f32],
        accumulate: bool,
    ) {
        // SAFETY: Caller validated AVX-512 support and unit/x_rot/out_z lengths.
        unsafe {
            trellis_in_major_unit128_matvec_with_hint_avx512(
                units,
                n_blocks,
                x_rot,
                out_z,
                accumulate,
                core::ptr::null(),
                Exlr8PrefetchHint::T0Burst,
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512 support, unit_ptr covers n_blocks * 64 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, x_batch/out_batch have len >= 2 covering 128 and n_blocks * 128 f32s, and x_perm_blk covers 2 * 128 writable f32s.
    unsafe fn trellis_in_major_unit128_m2_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        n_blocks: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        x_batch: &[&[f32]],
        x_perm_blk: *mut f32,
        out_batch: &mut [&mut [f32]],
    ) {
        let n_rows = EXL3_HADAMARD_DIM >> 4;
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        let x_slices = x_batch.as_ptr();
        let out_slices = out_batch.as_mut_ptr();
        // SAFETY: Caller validated x_batch/out_batch len >= 2 and all slice bounds.
        unsafe {
            permute_x_tiles_for_spec::<BITS, CB>((*x_slices).as_ptr(), x_perm_blk, n_rows);
            permute_x_tiles_for_spec::<BITS, CB>(
                (*x_slices.add(1)).as_ptr(),
                x_perm_blk.add(EXL3_HADAMARD_DIM),
                n_rows,
            );
            if n_blocks > 0 {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
            let o0_base = (*out_slices).as_mut_ptr();
            let o1_base = (*out_slices.add(1)).as_mut_ptr();
            for b in 0..n_blocks {
                let blk_ptr = unit_ptr.add(b * blk_bytes);
                let out_off_blk = b * EXL3_HADAMARD_DIM;
                let pf_base = if b + 1 < n_blocks {
                    blk_ptr.add(blk_bytes)
                } else {
                    next_unit_ptr
                };
                for ct in 0..8 {
                    prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    let o_off = out_off_blk + ct * 16;
                    unit128_block_m2_add::<BITS, CB>(
                        blk_ptr,
                        n_rows,
                        ct,
                        x_perm_blk,
                        o0_base.add(o_off),
                        o1_base.add(o_off),
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512 support, unit_ptr covers n_blocks * 64 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, x_batch/out_batch have len >= 3 covering 128 and n_blocks * 128 f32s, and x_perm_blk covers 3 * 128 writable f32s.
    unsafe fn trellis_in_major_unit128_m3_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        n_blocks: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        x_batch: &[&[f32]],
        x_perm_blk: *mut f32,
        out_batch: &mut [&mut [f32]],
    ) {
        let n_rows = EXL3_HADAMARD_DIM >> 4;
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        let x_slices = x_batch.as_ptr();
        let out_slices = out_batch.as_mut_ptr();
        // SAFETY: Caller validated x_batch/out_batch len >= 3 and all slice bounds.
        unsafe {
            permute_x_tiles_for_spec::<BITS, CB>((*x_slices).as_ptr(), x_perm_blk, n_rows);
            permute_x_tiles_for_spec::<BITS, CB>(
                (*x_slices.add(1)).as_ptr(),
                x_perm_blk.add(EXL3_HADAMARD_DIM),
                n_rows,
            );
            permute_x_tiles_for_spec::<BITS, CB>(
                (*x_slices.add(2)).as_ptr(),
                x_perm_blk.add(2 * EXL3_HADAMARD_DIM),
                n_rows,
            );
            if n_blocks > 0 {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
            let o0_base = (*out_slices).as_mut_ptr();
            let o1_base = (*out_slices.add(1)).as_mut_ptr();
            let o2_base = (*out_slices.add(2)).as_mut_ptr();
            for b in 0..n_blocks {
                let blk_ptr = unit_ptr.add(b * blk_bytes);
                let out_off_blk = b * EXL3_HADAMARD_DIM;
                let pf_base = if b + 1 < n_blocks {
                    blk_ptr.add(blk_bytes)
                } else {
                    next_unit_ptr
                };
                for ct in 0..8 {
                    prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    let o_off = out_off_blk + ct * 16;
                    unit128_block_m3_add::<BITS, CB>(
                        blk_ptr,
                        n_rows,
                        ct,
                        x_perm_blk,
                        o0_base.add(o_off),
                        o1_base.add(o_off),
                        o2_base.add(o_off),
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    // SAFETY: Caller guarantees AVX-512 support, unit_ptr covers n_blocks * 64 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, w_blk has 8 * 256 writable f32s, x_perm_blk covers out_batch.len() * 128 writable f32s, and x_batch/out_batch are in bounds.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trellis_in_major_unit128_batch_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        n_blocks: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        w_blk: *mut f32,
        x_batch: &[&[f32]],
        x_perm_blk: *mut f32,
        out_batch: &mut [&mut [f32]],
        dyn_cb: TrellisCodebook,
    ) {
        let m_batch = x_batch.len().min(out_batch.len());
        let x_slices = x_batch.as_ptr();
        let n_rows = EXL3_HADAMARD_DIM >> 4;
        // SAFETY: Caller validated x_batch and x_perm_blk bounds for m_batch tokens.
        unsafe {
            for m in 0..m_batch {
                permute_x_tiles_for_spec::<BITS, CB>(
                    (*x_slices.add(m)).as_ptr(),
                    x_perm_blk.add(m * EXL3_HADAMARD_DIM),
                    n_rows,
                );
            }
        }
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        if n_blocks > 0 {
            // SAFETY: n_blocks > 0 guarantees unit_ptr has at least row_bytes readable bytes.
            unsafe {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
        }
        for b in 0..n_blocks {
            let out_off_blk = b * EXL3_HADAMARD_DIM;
            // SAFETY: b < n_blocks guarantees blk_ptr has 64 * tb bytes and out_batch[m][out_off_blk..+128] is in bounds.
            unsafe {
                let blk_ptr = unit_ptr.add(b * blk_bytes);
                let pf_base = if b + 1 < n_blocks {
                    blk_ptr.add(blk_bytes)
                } else {
                    next_unit_ptr
                };
                for ct in 0..8 {
                    prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    unit128_block_batch_add::<BITS, CB>(
                        blk_ptr,
                        n_rows,
                        ct,
                        w_blk,
                        x_perm_blk,
                        out_batch,
                        out_off_blk + ct * 16,
                        dyn_cb,
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, unit_ptr covers n_blocks * 64 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, w_i16_blk has 4 * 256 writable i16s, x_i16_blk has out_batch.len() * 128 writable i16s, x_scales has 4 * EXL3_UNIT128_MAX_BATCH writable f32s, and x_batch/out_batch are in bounds.
    unsafe fn trellis_in_major_unit128_batch_i16_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        n_blocks: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        w_i16_blk: *mut i16,
        x_batch: &[&[f32]],
        x_i16_blk: *mut i16,
        x_scales: *mut f32,
        out_batch: &mut [&mut [f32]],
    ) {
        let m_batch = x_batch.len().min(out_batch.len());
        let x_slices = x_batch.as_ptr();
        let n_rows = EXL3_HADAMARD_DIM >> 4;
        let sub_tiles = if BITS == 4 { 4usize } else { 2usize };
        // SAFETY: Caller validated x_batch, x_i16_blk, and x_scales bounds for m_batch tokens.
        unsafe {
            let mut sub0 = 0usize;
            let mut s_idx = 0usize;
            while sub0 < n_rows {
                let n_sub = (n_rows - sub0).min(sub_tiles);
                for m in 0..m_batch {
                    let sc = quantize_x_subblk_i16::<BITS>(
                        (*x_slices.add(m)).as_ptr().add(sub0 * 16),
                        n_sub,
                        x_i16_blk.add(m * EXL3_HADAMARD_DIM + sub0 * 16),
                    );
                    *x_scales.add(s_idx * EXL3_UNIT128_MAX_BATCH + m) = sc;
                }
                sub0 += n_sub;
                s_idx += 1;
            }
        }
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        if n_blocks > 0 {
            // SAFETY: n_blocks > 0 guarantees unit_ptr has at least row_bytes readable bytes.
            unsafe {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
        }
        for b in 0..n_blocks {
            let out_off_blk = b * EXL3_HADAMARD_DIM;
            // SAFETY: b < n_blocks guarantees blk_ptr has 64 * tb bytes and out_batch[m][out_off_blk..+128] is in bounds.
            unsafe {
                let blk_ptr = unit_ptr.add(b * blk_bytes);
                let pf_base = if b + 1 < n_blocks {
                    blk_ptr.add(blk_bytes)
                } else {
                    next_unit_ptr
                };
                for ct in 0..8 {
                    prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, n_rows, hint);
                    unit128_block_batch_i16_add::<BITS, CB>(
                        blk_ptr,
                        n_rows,
                        ct,
                        w_i16_blk,
                        x_i16_blk,
                        x_scales,
                        out_batch,
                        out_off_blk + ct * 16,
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512 support, unit_bytes len == n_blocks * 64 * 32 * bits, next_unit_ptr (if non-null) covers at least 64 * 32 * bits bytes, 1 <= x_batch.len() <= EXL3_UNIT128_MAX_BATCH.
    pub unsafe fn trellis_in_major_unit128_batch_unit_with_hint_avx512(
        unit_bytes: &[u8],
        n_blocks: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_batch: &[&[f32]],
        out_batch: &mut [&mut [f32]],
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        allow_i16: bool,
    ) {
        let m_batch = x_batch.len().min(out_batch.len());
        if m_batch == 0 {
            return;
        }
        let base_ptr = unit_bytes.as_ptr();
        if m_batch == 2 {
            let mut x_perm_blk =
                core::mem::MaybeUninit::<AlignedBuf<{ 2 * EXL3_HADAMARD_DIM }>>::uninit();
            // SAFETY: Caller validated AVX-512 support, unit_bytes, next_unit_ptr, x_batch, and out_batch shapes for m_batch == 2.
            let handled = unsafe {
                dispatch_m23_bits_cb!(
                    bits,
                    codebook,
                    trellis_in_major_unit128_m2_spec,
                    (
                        base_ptr,
                        n_blocks,
                        next_unit_ptr,
                        hint,
                        x_batch,
                        x_perm_blk.as_mut_ptr() as *mut f32,
                        out_batch
                    )
                )
            };
            if handled {
                return;
            }
        } else if m_batch == 3 {
            let mut x_perm_blk =
                core::mem::MaybeUninit::<AlignedBuf<{ 3 * EXL3_HADAMARD_DIM }>>::uninit();
            // SAFETY: Caller validated AVX-512 support, unit_bytes, next_unit_ptr, x_batch, and out_batch shapes for m_batch == 3.
            let handled = unsafe {
                dispatch_m23_bits_cb!(
                    bits,
                    codebook,
                    trellis_in_major_unit128_m3_spec,
                    (
                        base_ptr,
                        n_blocks,
                        next_unit_ptr,
                        hint,
                        x_batch,
                        x_perm_blk.as_mut_ptr() as *mut f32,
                        out_batch
                    )
                )
            };
            if handled {
                return;
            }
        } else if allow_i16 && m_batch >= EXL3_I16_MIN_BATCH {
            let mut w_i16_blk = core::mem::MaybeUninit::<AlignedBufI16<{ 4 * 256 }>>::uninit();
            let mut x_i16_blk = core::mem::MaybeUninit::<
                AlignedBufI16<{ EXL3_UNIT128_MAX_BATCH * EXL3_HADAMARD_DIM }>,
            >::uninit();
            let mut x_scales =
                core::mem::MaybeUninit::<AlignedBuf<{ 4 * EXL3_UNIT128_MAX_BATCH }>>::uninit();
            // SAFETY: Caller validated AVX-512F/BW/VNNI support, unit_bytes, next_unit_ptr, x_batch, and out_batch shapes.
            let handled = unsafe {
                dispatch_i16_bits_cb!(
                    bits,
                    codebook,
                    trellis_in_major_unit128_batch_i16_spec,
                    (
                        base_ptr,
                        n_blocks,
                        next_unit_ptr,
                        hint,
                        w_i16_blk.as_mut_ptr() as *mut i16,
                        x_batch,
                        x_i16_blk.as_mut_ptr() as *mut i16,
                        x_scales.as_mut_ptr() as *mut f32,
                        out_batch
                    )
                )
            };
            if handled {
                return;
            }
        }
        let mut x_perm_blk = core::mem::MaybeUninit::<
            AlignedBuf<{ EXL3_UNIT128_MAX_BATCH * EXL3_HADAMARD_DIM }>,
        >::uninit();
        let mut w_blk = core::mem::MaybeUninit::<AlignedBuf<{ 8 * 256 }>>::uninit();
        // SAFETY: Caller validated AVX-512 support, m_batch <= EXL3_UNIT128_MAX_BATCH, and unit_bytes/next_unit_ptr/x_batch/out_batch shapes.
        unsafe {
            dispatch_batch_bits_cb!(
                bits,
                codebook,
                trellis_in_major_unit128_batch_spec,
                (
                    base_ptr,
                    n_blocks,
                    next_unit_ptr,
                    hint,
                    w_blk.as_mut_ptr() as *mut f32,
                    x_batch,
                    x_perm_blk.as_mut_ptr() as *mut f32,
                    out_batch
                )
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support, unit_bytes len == n_blocks * 64 * 32 * bits, 1 <= x_batch.len() <= EXL3_UNIT128_MAX_BATCH.
    pub unsafe fn trellis_in_major_unit128_batch_unit_avx512(
        unit_bytes: &[u8],
        n_blocks: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_batch: &[&[f32]],
        out_batch: &mut [&mut [f32]],
    ) {
        // SAFETY: Caller validated AVX-512 support, unit_bytes, x_batch, and out_batch shapes.
        unsafe {
            trellis_in_major_unit128_batch_unit_with_hint_avx512(
                unit_bytes,
                n_blocks,
                bits,
                codebook,
                x_batch,
                out_batch,
                core::ptr::null(),
                Exlr8PrefetchHint::T0Burst,
                false,
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, unit_ptr covers n_blocks * 64 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, w_i16_blk covers 4 * 256 writable i16s, x_sub_i16 covers n_blocks * 128 * m_panel i16s, x_sub_scales covers n_blocks * (if BITS == 4 { 2 } else { 4 }) * m_panel f32s, and out_base covers m_panel * 128 writable f32s.
    unsafe fn trellis_out_major_unit128_panel_i16_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        n_blocks: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        w_i16_blk: *mut i16,
        x_sub_i16: *const i16,
        x_sub_scales: *const f32,
        m_panel: usize,
        out_base: *mut f32,
    ) {
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        let sub_tiles = if BITS == 4 { 4usize } else { 2usize };
        let sub_dim = sub_tiles * 16;
        let subs_per_blk = if BITS == 4 { 2usize } else { 4usize };
        let sub_i16_stride = m_panel * sub_dim;
        // SAFETY: Caller validated unit_ptr, next_unit_ptr, w_i16_blk, x_sub_i16, x_sub_scales, and out_base bounds.
        unsafe {
            let v_zero = _mm512_setzero_ps();
            let total_vecs = m_panel * (EXL3_HADAMARD_DIM / 16);
            for v in 0..total_vecs {
                _mm512_storeu_ps(out_base.add(v * 16), v_zero);
            }
            if n_blocks > 0 {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
            for b in 0..n_blocks {
                let blk_ptr = unit_ptr.add(b * blk_bytes);
                let pf_base = if b + 1 < n_blocks {
                    blk_ptr.add(blk_bytes)
                } else {
                    next_unit_ptr
                };
                for ls in 0..subs_per_blk {
                    let s_global = b * subs_per_blk + ls;
                    let sub_row_base = blk_ptr.add(ls * sub_tiles * row_bytes);
                    let x_sub = x_sub_i16.add(s_global * sub_i16_stride);
                    let sc_sub = x_sub_scales.add(s_global * m_panel);
                    for ct in 0..8usize {
                        if ls == 0 {
                            prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, 8, hint);
                        }
                        let col_base = sub_row_base.add(ct * tb);
                        for j in 0..sub_tiles {
                            let tile_ptr = col_base.add(j * row_bytes);
                            if BITS == 4 {
                                decode_tile_k4_to_w_i16::<CB>(tile_ptr, w_i16_blk.add(j * 256));
                            } else if BITS == 2 {
                                decode_tile_k2_to_w_i16::<CB>(tile_ptr, w_i16_blk.add(j * 256));
                            } else {
                                decode_tile_k3_to_w_i16::<CB>(tile_ptr, w_i16_blk.add(j * 256));
                            }
                        }
                        if BITS == 4 {
                            gemm_k4_i16_panel_add(
                                w_i16_blk,
                                x_sub,
                                sc_sub,
                                m_panel,
                                out_base.add(ct * 16),
                                EXL3_HADAMARD_DIM,
                            );
                        } else {
                            gemm_k23_i16_panel_add(
                                w_i16_blk,
                                x_sub,
                                sc_sub,
                                m_panel,
                                out_base.add(ct * 16),
                                EXL3_HADAMARD_DIM,
                            );
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, unit_bytes len == n_blocks * 64 * 32 * bits, next_unit_ptr (if non-null) covers at least 64 * 32 * bits bytes, x_sub_i16 covers n_blocks * 128 * m_panel i16s, x_sub_scales covers n_blocks * (if bits == 4 { 2 } else { 4 }) * m_panel f32s, and out_base covers m_panel * 128 writable f32s.
    pub unsafe fn trellis_out_major_unit128_panel_i16_avx512(
        unit_bytes: &[u8],
        n_blocks: usize,
        bits: u8,
        codebook: TrellisCodebook,
        x_sub_i16: *const i16,
        x_sub_scales: *const f32,
        m_panel: usize,
        out_base: *mut f32,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
    ) -> bool {
        if m_panel == 0 {
            return true;
        }
        let mut w_i16_blk = core::mem::MaybeUninit::<AlignedBufI16<{ 4 * 256 }>>::uninit();
        // SAFETY: Caller validated AVX-512F/BW/VNNI support and all pointer/slice bounds.
        unsafe {
            dispatch_i16_bits_cb!(
                bits,
                codebook,
                trellis_out_major_unit128_panel_i16_spec,
                (
                    unit_bytes.as_ptr(),
                    n_blocks,
                    next_unit_ptr,
                    hint,
                    w_i16_blk.as_mut_ptr() as *mut i16,
                    x_sub_i16,
                    x_sub_scales,
                    m_panel,
                    out_base
                )
            )
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, unit_ptr covers n_blocks * 64 * 32 * BITS bytes, next_unit_ptr (if non-null) covers 64 * 32 * BITS bytes, w_i16_blk covers 4 * 256 writable i16s, down_i16 covers m_panel * 128 i16s, down_scales covers (if BITS == 4 { 2 } else { 4 }) * m_panel f32s, and out_base covers m_panel * out_stride writable f32s with out_stride >= n_blocks * 128.
    unsafe fn trellis_in_major_unit128_panel_i16_spec<const BITS: u8, const CB: u8>(
        unit_ptr: *const u8,
        n_blocks: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
        w_i16_blk: *mut i16,
        down_i16: *const i16,
        down_scales: *const f32,
        m_panel: usize,
        out_base: *mut f32,
        out_stride: usize,
    ) {
        let tb = 32 * (BITS as usize);
        let blk_bytes = 64 * tb;
        let row_bytes = 8 * tb;
        let sub_tiles = if BITS == 4 { 4usize } else { 2usize };
        let sub_dim = sub_tiles * 16;
        let subs_per_blk = if BITS == 4 { 2usize } else { 4usize };
        let sub_i16_stride = m_panel * sub_dim;
        // SAFETY: Caller validated unit_ptr, next_unit_ptr, w_i16_blk, down_i16, down_scales, and out_base/out_stride bounds.
        unsafe {
            if n_blocks > 0 {
                prefetch_warmup_mode(unit_ptr, row_bytes, hint);
            }
            for b in 0..n_blocks {
                let blk_ptr = unit_ptr.add(b * blk_bytes);
                let out_blk = out_base.add(b * EXL3_HADAMARD_DIM);
                let pf_base = if b + 1 < n_blocks {
                    blk_ptr.add(blk_bytes)
                } else {
                    next_unit_ptr
                };
                for ls in 0..subs_per_blk {
                    let sub_row_base = blk_ptr.add(ls * sub_tiles * row_bytes);
                    let x_sub = down_i16.add(ls * sub_i16_stride);
                    let sc_sub = down_scales.add(ls * m_panel);
                    for ct in 0..8usize {
                        if ls == 0 {
                            prefetch_ct_boundary::<BITS>(blk_ptr, pf_base, ct, 8, hint);
                        }
                        let col_base = sub_row_base.add(ct * tb);
                        for j in 0..sub_tiles {
                            let tile_ptr = col_base.add(j * row_bytes);
                            if BITS == 4 {
                                decode_tile_k4_to_w_i16::<CB>(tile_ptr, w_i16_blk.add(j * 256));
                            } else if BITS == 2 {
                                decode_tile_k2_to_w_i16::<CB>(tile_ptr, w_i16_blk.add(j * 256));
                            } else {
                                decode_tile_k3_to_w_i16::<CB>(tile_ptr, w_i16_blk.add(j * 256));
                            }
                        }
                        if BITS == 4 {
                            gemm_k4_i16_panel_add(
                                w_i16_blk,
                                x_sub,
                                sc_sub,
                                m_panel,
                                out_blk.add(ct * 16),
                                out_stride,
                            );
                        } else {
                            gemm_k23_i16_panel_add(
                                w_i16_blk,
                                x_sub,
                                sc_sub,
                                m_panel,
                                out_blk.add(ct * 16),
                                out_stride,
                            );
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    // SAFETY: Caller guarantees AVX-512F/BW/VNNI support, unit_bytes len == n_blocks * 64 * 32 * bits, next_unit_ptr (if non-null) covers at least 64 * 32 * bits bytes, down_i16 covers m_panel * 128 i16s, down_scales covers 4 * m_panel f32s, and out_base covers m_panel * out_stride writable f32s with out_stride >= n_blocks * 128.
    pub unsafe fn trellis_in_major_unit128_panel_i16_avx512(
        unit_bytes: &[u8],
        n_blocks: usize,
        bits: u8,
        codebook: TrellisCodebook,
        down_i16: *const i16,
        down_scales: *const f32,
        m_panel: usize,
        out_base: *mut f32,
        out_stride: usize,
        next_unit_ptr: *const u8,
        hint: Exlr8PrefetchHint,
    ) -> bool {
        if m_panel == 0 {
            return true;
        }
        let mut w_i16_blk = core::mem::MaybeUninit::<AlignedBufI16<{ 4 * 256 }>>::uninit();
        // SAFETY: Caller validated AVX-512F/BW/VNNI support and all pointer/slice bounds.
        unsafe {
            dispatch_i16_bits_cb!(
                bits,
                codebook,
                trellis_in_major_unit128_panel_i16_spec,
                (
                    unit_bytes.as_ptr(),
                    n_blocks,
                    next_unit_ptr,
                    hint,
                    w_i16_blk.as_mut_ptr() as *mut i16,
                    down_i16,
                    down_scales,
                    m_panel,
                    out_base,
                    out_stride
                )
            )
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512F support, x_rot.len() == out.len() == block_scales.len() * 128.
    pub unsafe fn scale_blocks128_avx512(x_rot: &[f32], block_scales: &[f32], out: &mut [f32]) {
        let xp = x_rot.as_ptr();
        let op = out.as_mut_ptr();
        // SAFETY: Caller validated x_rot and out lengths == block_scales.len() * 128.
        unsafe {
            for (b, &sc) in block_scales.iter().enumerate() {
                let v_sc = _mm512_set1_ps(sc);
                let base = b * EXL3_HADAMARD_DIM;
                for c in 0..8 {
                    let off = base + c * 16;
                    _mm512_storeu_ps(op.add(off), _mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), v_sc));
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512F/BW support, z.len() == out.len() == n_blocks * 128, sv_block_down is empty or len == n_blocks, and signs_out_raw_i8 is empty or len == z.len().
    pub unsafe fn apply_down_epilogue_avx512(
        z: &[f32],
        sv_block_down: &[f32],
        signs_out_raw_i8: &[u8],
        weight: f32,
        out: &mut [f32],
        accumulate: bool,
    ) {
        let n_blocks = z.len() / EXL3_HADAMARD_DIM;
        let zp = z.as_ptr();
        let op = out.as_mut_ptr();
        let has_signs = !signs_out_raw_i8.is_empty();
        let sp = signs_out_raw_i8.as_ptr();
        // SAFETY: Caller validated z, out, sv_block_down, and signs_out_raw_i8 lengths.
        unsafe {
            for b in 0..n_blocks {
                let sv = if sv_block_down.is_empty() {
                    weight
                } else {
                    sv_block_down[b] * weight
                };
                let v_sv = _mm512_set1_ps(sv);
                let base = b * EXL3_HADAMARD_DIM;
                if has_signs {
                    for c in 0..8 {
                        let off = base + c * 16;
                        let vz = _mm512_mul_ps(_mm512_loadu_ps(zp.add(off)), v_sv);
                        let vs = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            sp.add(off) as *const __m128i,
                        )));
                        let val = _mm512_mul_ps(vz, vs);
                        if accumulate {
                            _mm512_storeu_ps(
                                op.add(off),
                                _mm512_add_ps(_mm512_loadu_ps(op.add(off)), val),
                            );
                        } else {
                            _mm512_storeu_ps(op.add(off), val);
                        }
                    }
                } else {
                    for c in 0..8 {
                        let off = base + c * 16;
                        let val = _mm512_mul_ps(_mm512_loadu_ps(zp.add(off)), v_sv);
                        if accumulate {
                            _mm512_storeu_ps(
                                op.add(off),
                                _mm512_add_ps(_mm512_loadu_ps(op.add(off)), val),
                            );
                        } else {
                            _mm512_storeu_ps(op.add(off), val);
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512F/BW support, z.len() == n_blocks * 128, sv_block_down is empty or len == n_blocks, and signs_out_raw_i8 is empty or len == z.len().
    pub unsafe fn apply_down_epilogue_inplace_avx512(
        z: &mut [f32],
        sv_block_down: &[f32],
        signs_out_raw_i8: &[u8],
    ) {
        let n_blocks = z.len() / EXL3_HADAMARD_DIM;
        let zp = z.as_mut_ptr();
        let has_signs = !signs_out_raw_i8.is_empty();
        let sp = signs_out_raw_i8.as_ptr();
        // SAFETY: Caller validated z, sv_block_down, and signs_out_raw_i8 lengths.
        unsafe {
            for b in 0..n_blocks {
                let sv = if sv_block_down.is_empty() {
                    1.0f32
                } else {
                    sv_block_down[b]
                };
                let v_sv = _mm512_set1_ps(sv);
                let base = b * EXL3_HADAMARD_DIM;
                if has_signs {
                    for c in 0..8 {
                        let off = base + c * 16;
                        let vz = _mm512_mul_ps(_mm512_loadu_ps(zp.add(off)), v_sv);
                        let vs = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            sp.add(off) as *const __m128i,
                        )));
                        _mm512_storeu_ps(zp.add(off), _mm512_mul_ps(vz, vs));
                    }
                } else {
                    for c in 0..8 {
                        let off = base + c * 16;
                        _mm512_storeu_ps(zp.add(off), _mm512_mul_ps(_mm512_loadu_ps(zp.add(off)), v_sv));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma,f16c")]
    // SAFETY: Caller guarantees AVX-512 support and validated MxFp8 dimensions (cols % 32 == 0).
    pub unsafe fn mxfp8_matvec_avx512(
        qweight: &[u8],
        e8m0: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let groups = cols / MXFP8_GROUP_SIZE;
        let lut_ptr = E4M3_TO_F32.as_ptr() as *const i32;
        let q_base = qweight.as_ptr();
        let x_ptr = x.as_ptr();
        for r in 0..rows {
            let row_off = r * cols;
            let s_row = r * groups;
            let mut row_acc = 0.0f32;
            for g in 0..groups {
                let s = E8M0_TO_F32[e8m0[s_row + g] as usize];
                let c_off = g * MXFP8_GROUP_SIZE;
                // SAFETY: r < rows and g < cols / 32 guarantee 32 u8 weights and 32 f32 inputs are in bounds.
                let grp_sum = unsafe {
                    let qp = q_base.add(row_off + c_off);
                    let xp = x_ptr.add(c_off);
                    let i0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qp as *const __m128i));
                    let i1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qp.add(16) as *const __m128i));
                    let w0 = _mm512_castsi512_ps(_mm512_i32gather_epi32::<4>(i0, lut_ptr));
                    let w1 = _mm512_castsi512_ps(_mm512_i32gather_epi32::<4>(i1, lut_ptr));
                    let p0 = _mm512_mul_ps(w0, _mm512_loadu_ps(xp));
                    let p1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(16)), p0);
                    _mm512_reduce_add_ps(p1)
                };
                row_acc += grp_sum * s;
            }
            out[r] = row_acc;
        }
    }
}

pub fn fwht128_inplace(x: &mut [f32]) -> Result<(), String> {
    if x.is_empty() || x.len() % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "fwht128_inplace len {} must be positive multiple of {EXL3_HADAMARD_DIM}",
            x.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified Cascade Lake AVX-512 support and x.len() % 128 == 0 above.
        unsafe { avx512::fwht128_inplace_avx512(x) };
        return Ok(());
    }
    fwht128_inplace_scalar(x)
}

pub fn apply_suh_fwht128(x: &[f32], suh: &[f32], out: &mut [f32]) -> Result<(), String> {
    if x.len() != suh.len() || x.len() != out.len() {
        return Err(format!(
            "apply_suh_fwht128 len mismatch x={} suh={} out={}",
            x.len(),
            suh.len(),
            out.len()
        ));
    }
    for i in 0..x.len() {
        out[i] = x[i] * suh[i];
    }
    fwht128_inplace(out)
}

pub fn apply_fwht128_svh(z: &[f32], svh: &[f32], out: &mut [f32]) -> Result<(), String> {
    if z.len() != svh.len() || z.len() != out.len() {
        return Err(format!(
            "apply_fwht128_svh len mismatch z={} svh={} out={}",
            z.len(),
            svh.len(),
            out.len()
        ));
    }
    out.copy_from_slice(z);
    fwht128_inplace(out)?;
    for i in 0..out.len() {
        out[i] *= svh[i];
    }
    Ok(())
}

fn validate_batch_io(
    k: usize,
    n: usize,
    x_batch: &[&[f32]],
    out_batch: &[&mut [f32]],
) -> Result<(), String> {
    if x_batch.is_empty() {
        return Err("EXL3 matmul batch must be non-empty".to_string());
    }
    if x_batch.len() != out_batch.len() {
        return Err(format!(
            "EXL3 matmul batch len mismatch x={} out={}",
            x_batch.len(),
            out_batch.len()
        ));
    }
    for (i, (&x, out)) in x_batch.iter().zip(out_batch.iter()).enumerate() {
        if x.len() != k || out.len() != n {
            return Err(format!(
                "EXL3 matmul batch[{i}] shape mismatch x={} (exp {k}) out={} (exp {n})",
                x.len(),
                out.len()
            ));
        }
    }
    Ok(())
}

pub fn exl3_trellis_matmul_raw_scalar(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) = validate_trellis_matrix_shape(trellis.len(), k, n, bits)?;
    validate_batch_io(k, n, x_batch, out_batch)?;
    for out in out_batch.iter_mut() {
        out.fill(0.0);
    }
    let m_batch = x_batch.len();
    for kt in 0..k_tiles {
        let k_off = kt * EXL3_TILE_DIM;
        for nt in 0..n_tiles {
            let n_off = nt * EXL3_TILE_DIM;
            let tile_off = (kt * n_tiles + nt) * tile_bytes;
            let tile = &trellis[tile_off..tile_off + tile_bytes];
            if codebook.is_pair() {
                let half_bits = bits * 2;
                for p in 0..128 {
                    let w_state = read_trellis_pair_state_u20_unchecked_len(tile, half_bits, p);
                    let [w0, w1] = decode_pair_codebook_f32(codebook, w_state);
                    let pos0 = TENSOR_CORE_PERM[2 * p] as usize;
                    let pos1 = TENSOR_CORE_PERM[2 * p + 1] as usize;
                    let r0 = pos0 >> 4;
                    let c0 = pos0 & 15;
                    let r1 = pos1 >> 4;
                    let c1 = pos1 & 15;
                    for m in 0..m_batch {
                        out_batch[m][n_off + c0] += w0 * x_batch[m][k_off + r0];
                        out_batch[m][n_off + c1] += w1 * x_batch[m][k_off + r1];
                    }
                }
            } else {
                for idx in 0..256 {
                    let q = read_trellis_state_u16_unchecked_len(tile, bits, idx);
                    let w = decode_codebook_f32(codebook, q);
                    let pos = TENSOR_CORE_PERM[idx] as usize;
                    let r = pos >> 4;
                    let c = pos & 15;
                    for m in 0..m_batch {
                        out_batch[m][n_off + c] += w * x_batch[m][k_off + r];
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn exl3_trellis_matvec_raw_scalar(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    let xs = [x_rot];
    let mut outs = [out_z];
    exl3_trellis_matmul_raw_scalar(trellis, k, n, bits, codebook, &xs, &mut outs)
}

pub fn exl3_trellis_matmul_raw(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) = validate_trellis_matrix_shape(trellis.len(), k, n, bits)?;
    validate_batch_io(k, n, x_batch, out_batch)?;
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        let mut start = 0usize;
        while start < x_batch.len() {
            let end = (start + EXL3_CPU_MAX_BATCH).min(x_batch.len());
            // SAFETY: has_exl3_avx512 verified AVX-512 support; shapes and batch <= 4 validated above.
            unsafe {
                avx512::trellis_matmul_raw_avx512(
                    trellis,
                    k_tiles,
                    n_tiles,
                    tile_bytes,
                    bits,
                    codebook,
                    &x_batch[start..end],
                    &mut out_batch[start..end],
                );
            }
            start = end;
        }
        return Ok(());
    }
    let _ = (k_tiles, n_tiles, tile_bytes);
    exl3_trellis_matmul_raw_scalar(trellis, k, n, bits, codebook, x_batch, out_batch)
}

pub fn exl3_trellis_matvec_raw(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    let xs = [x_rot];
    let mut outs = [out_z];
    exl3_trellis_matmul_raw(trellis, k, n, bits, codebook, &xs, &mut outs)
}

fn eval_swizzled_band_scalar(
    band_bytes: &[u8],
    k_tiles: usize,
    band_nt: usize,
    tile_bytes: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_band_batch: &mut [&mut [f32]],
) {
    let m_batch = x_batch.len();
    for out in out_band_batch.iter_mut() {
        out.fill(0.0);
    }
    for kt in 0..k_tiles {
        let k_off = kt * EXL3_TILE_DIM;
        for sub in 0..band_nt {
            let n_off = sub * EXL3_TILE_DIM;
            let tile_off = (kt * band_nt + sub) * tile_bytes;
            let tile = &band_bytes[tile_off..tile_off + tile_bytes];
            if codebook.is_pair() {
                let half_bits = bits * 2;
                for p in 0..128 {
                    let w_state = read_trellis_pair_state_u20_unchecked_len(tile, half_bits, p);
                    let [w0, w1] = decode_pair_codebook_f32(codebook, w_state);
                    let pos0 = TENSOR_CORE_PERM[2 * p] as usize;
                    let pos1 = TENSOR_CORE_PERM[2 * p + 1] as usize;
                    let r0 = pos0 >> 4;
                    let c0 = pos0 & 15;
                    let r1 = pos1 >> 4;
                    let c1 = pos1 & 15;
                    for m in 0..m_batch {
                        out_band_batch[m][n_off + c0] += w0 * x_batch[m][k_off + r0];
                        out_band_batch[m][n_off + c1] += w1 * x_batch[m][k_off + r1];
                    }
                }
            } else {
                for idx in 0..256 {
                    let q = read_trellis_state_u16_unchecked_len(tile, bits, idx);
                    let w = decode_codebook_f32(codebook, q);
                    let pos = TENSOR_CORE_PERM[idx] as usize;
                    let r = pos >> 4;
                    let c = pos & 15;
                    for m in 0..m_batch {
                        out_band_batch[m][n_off + c] += w * x_batch[m][k_off + r];
                    }
                }
            }
        }
    }
}

pub fn exl3_trellis_matmul_swizzled_scalar(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(swizzled.len(), k, n, bits)?;
    validate_batch_io(k, n, x_batch, out_batch)?;
    let n_bands = swizzle_band_count(n_tiles);
    let m_batch = x_batch.len();
    let mut band_bufs = vec![vec![0.0f32; EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM]; m_batch];
    for band in 0..n_bands {
        let (band_bytes, band_nt) =
            swizzled_band_slice(swizzled, k_tiles, n_tiles, tile_bytes, band)?;
        let out_start = band * EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM;
        let out_len = band_nt * EXL3_TILE_DIM;
        {
            let mut slice_refs: Vec<&mut [f32]> = band_bufs
                .iter_mut()
                .map(|b| &mut b[..out_len])
                .collect();
            eval_swizzled_band_scalar(
                band_bytes,
                k_tiles,
                band_nt,
                tile_bytes,
                bits,
                codebook,
                x_batch,
                &mut slice_refs,
            );
        }
        for m in 0..m_batch {
            out_batch[m][out_start..out_start + out_len]
                .copy_from_slice(&band_bufs[m][..out_len]);
        }
    }
    Ok(())
}

pub fn exl3_trellis_matvec_swizzled_scalar(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(swizzled.len(), k, n, bits)?;
    if x_rot.len() != k || out_z.len() != n {
        return Err(format!(
            "exl3_trellis_matvec_swizzled_scalar shape mismatch x={} (exp {k}) out={} (exp {n})",
            x_rot.len(),
            out_z.len()
        ));
    }
    let n_bands = swizzle_band_count(n_tiles);
    let xs = [x_rot];
    let mut band_buf = [0.0f32; EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM];
    for band in 0..n_bands {
        let (band_bytes, band_nt) =
            swizzled_band_slice(swizzled, k_tiles, n_tiles, tile_bytes, band)?;
        let out_start = band * EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM;
        let out_len = band_nt * EXL3_TILE_DIM;
        let mut refs = [&mut band_buf[..out_len]];
        eval_swizzled_band_scalar(
            band_bytes,
            k_tiles,
            band_nt,
            tile_bytes,
            bits,
            codebook,
            &xs,
            &mut refs,
        );
        out_z[out_start..out_start + out_len].copy_from_slice(&band_buf[..out_len]);
    }
    Ok(())
}

pub fn exl3_trellis_matmul_swizzled(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(swizzled.len(), k, n, bits)?;
    validate_batch_io(k, n, x_batch, out_batch)?;
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        let n_bands = swizzle_band_count(n_tiles);
        let mut band_bufs = [[0.0f32; 64]; EXL3_CPU_MAX_BATCH];
        let mut start = 0usize;
        while start < x_batch.len() {
            let end = (start + EXL3_CPU_MAX_BATCH).min(x_batch.len());
            let chunk_m = end - start;
            for band in 0..n_bands {
                let (band_bytes, band_nt) =
                    swizzled_band_slice(swizzled, k_tiles, n_tiles, tile_bytes, band)?;
                let out_start = band * EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM;
                let out_len = band_nt * EXL3_TILE_DIM;
                let mut refs: Vec<&mut [f32]> = band_bufs[..chunk_m]
                    .iter_mut()
                    .map(|b| &mut b[..out_len])
                    .collect();
                // SAFETY: has_exl3_avx512 verified AVX-512 support; band_bytes and chunk_m <= 4 validated above.
                unsafe {
                    avx512::trellis_band_matmul_swizzled_avx512(
                        band_bytes,
                        k_tiles,
                        band_nt,
                        tile_bytes,
                        bits,
                        codebook,
                        &x_batch[start..end],
                        &mut refs,
                    );
                }
                for m in 0..chunk_m {
                    out_batch[start + m][out_start..out_start + out_len]
                        .copy_from_slice(&band_bufs[m][..out_len]);
                }
            }
            start = end;
        }
        return Ok(());
    }
    let _ = (k_tiles, n_tiles, tile_bytes);
    exl3_trellis_matmul_swizzled_scalar(swizzled, k, n, bits, codebook, x_batch, out_batch)
}

pub fn exl3_trellis_matvec_swizzled_bands_from_xrot(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    band_start: usize,
    band_end: usize,
    out_slice: &mut [f32],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(swizzled.len(), k, n, bits)?;
    let n_bands = swizzle_band_count(n_tiles);
    if band_start > band_end || band_end > n_bands {
        return Err(format!(
            "swizzled band range {band_start}..{band_end} out of bounds 0..{n_bands}"
        ));
    }
    if x_rot.len() != k {
        return Err(format!(
            "exl3_trellis_matvec_swizzled_bands x_rot len {} != k={k}",
            x_rot.len()
        ));
    }
    let col_start = band_start * EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM;
    let col_end = (band_end * EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM).min(n);
    let expected_out = col_end.saturating_sub(col_start);
    if out_slice.len() != expected_out {
        return Err(format!(
            "exl3_trellis_matvec_swizzled_bands out len {} != expected {expected_out}",
            out_slice.len()
        ));
    }
    let xs = [x_rot];
    let mut band_buf = [0.0f32; EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM];
    for band in band_start..band_end {
        let (band_bytes, band_nt) =
            swizzled_band_slice(swizzled, k_tiles, n_tiles, tile_bytes, band)?;
        let local_off = (band - band_start) * EXL3_SWIZZLE_TILES_PER_BAND * EXL3_TILE_DIM;
        let out_len = band_nt * EXL3_TILE_DIM;
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if has_exl3_avx512() {
            {
                let mut refs = [&mut band_buf[..out_len]];
                // SAFETY: has_exl3_avx512 verified AVX-512 support; band_bytes and x_rot lengths validated above.
                unsafe {
                    avx512::trellis_band_matmul_swizzled_avx512(
                        band_bytes,
                        k_tiles,
                        band_nt,
                        tile_bytes,
                        bits,
                        codebook,
                        &xs,
                        &mut refs,
                    );
                }
            }
            out_slice[local_off..local_off + out_len].copy_from_slice(&band_buf[..out_len]);
            continue;
        }
        {
            let mut refs = [&mut band_buf[..out_len]];
            eval_swizzled_band_scalar(
                band_bytes,
                k_tiles,
                band_nt,
                tile_bytes,
                bits,
                codebook,
                &xs,
                &mut refs,
            );
        }
        out_slice[local_off..local_off + out_len].copy_from_slice(&band_buf[..out_len]);
    }
    Ok(())
}

pub fn exl3_trellis_matvec_swizzled(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    let (_, n_tiles, _) = validate_trellis_matrix_shape(swizzled.len(), k, n, bits)?;
    let n_bands = swizzle_band_count(n_tiles);
    exl3_trellis_matvec_swizzled_bands_from_xrot(
        swizzled, k, n, bits, codebook, x_rot, 0, n_bands, out_z,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_trellis_matvec_raw_into(
    trellis: &[u8],
    suh: &[f32],
    svh: &[f32],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    x_rot_scratch: &mut [f32],
    z_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_trellis_matvec_raw_into requires k={k} and n={n} divisible by {EXL3_HADAMARD_DIM}"
        ));
    }
    if x_rot_scratch.len() < k || z_scratch.len() < n {
        return Err(format!(
            "exl3_trellis_matvec_raw_into scratch too small x_rot={} (need {k}) z={} (need {n})",
            x_rot_scratch.len(),
            z_scratch.len()
        ));
    }
    let xr = &mut x_rot_scratch[..k];
    let z = &mut z_scratch[..n];
    apply_suh_fwht128(x, suh, xr)?;
    exl3_trellis_matvec_raw(trellis, k, n, bits, codebook, xr, z)?;
    apply_fwht128_svh(z, svh, out)
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_trellis_matvec_swizzled_into(
    swizzled: &[u8],
    suh: &[f32],
    svh: &[f32],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    x_rot_scratch: &mut [f32],
    z_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_trellis_matvec_swizzled_into requires k={k} and n={n} divisible by {EXL3_HADAMARD_DIM}"
        ));
    }
    if x_rot_scratch.len() < k || z_scratch.len() < n {
        return Err(format!(
            "exl3_trellis_matvec_swizzled_into scratch too small x_rot={} (need {k}) z={} (need {n})",
            x_rot_scratch.len(),
            z_scratch.len()
        ));
    }
    let xr = &mut x_rot_scratch[..k];
    let z = &mut z_scratch[..n];
    apply_suh_fwht128(x, suh, xr)?;
    exl3_trellis_matvec_swizzled(swizzled, k, n, bits, codebook, xr, z)?;
    apply_fwht128_svh(z, svh, out)
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_fused_gate_up_silu_swizzled_into(
    gate_swizzled: &[u8],
    up_swizzled: &[u8],
    suh: &[f32],
    svh_gate: &[f32],
    svh_up: &[f32],
    k: usize,
    n: usize,
    gate_bits: u8,
    up_bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    x_rot_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if x.len() != k || suh.len() != k || x_rot_scratch.len() < k {
        return Err(format!(
            "exl3_fused_gate_up_silu_swizzled_into len mismatch x={} suh={} x_rot={} (k={k})",
            x.len(),
            suh.len(),
            x_rot_scratch.len()
        ));
    }
    let xr = &mut x_rot_scratch[..k];
    apply_suh_fwht128(x, suh, xr)?;
    exl3_fused_gate_up_silu_from_xrot_swizzled(
        gate_swizzled,
        up_swizzled,
        svh_gate,
        svh_up,
        k,
        n,
        gate_bits,
        up_bits,
        codebook,
        xr,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_fused_gate_up_silu_from_xrot_raw_into(
    gate_raw: &[u8],
    up_raw: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    k: usize,
    n: usize,
    gate_bits: u8,
    up_bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    gate_z_scratch: &mut [f32],
    up_z_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_fused_gate_up_silu_from_xrot_raw_into requires k={k}, n={n} divisible by {EXL3_HADAMARD_DIM}"
        ));
    }
    if x_rot.len() != k
        || svh_gate.len() != n
        || svh_up.len() != n
        || out.len() != n
        || gate_z_scratch.len() < n
        || up_z_scratch.len() < n
    {
        return Err(format!(
            "exl3_fused_gate_up_silu_from_xrot_raw_into slice mismatch k={k} n={n}"
        ));
    }
    let gz = &mut gate_z_scratch[..n];
    let uz = &mut up_z_scratch[..n];
    exl3_trellis_matvec_raw(gate_raw, k, n, gate_bits, codebook, x_rot, gz)?;
    exl3_trellis_matvec_raw(up_raw, k, n, up_bits, codebook, x_rot, uz)?;
    fwht128_inplace(gz)?;
    fwht128_inplace(uz)?;
    for i in 0..n {
        let g = gz[i] * svh_gate[i];
        let u = uz[i] * svh_up[i];
        out[i] = silu_f32(g) * u;
    }
    Ok(())
}

pub fn apply_signs_fwht128_into(
    x: &[f32],
    signs_i8: &[i8],
    out: &mut [f32],
) -> Result<(), String> {
    if x.len() != signs_i8.len() || x.len() != out.len() {
        return Err(format!(
            "apply_signs_fwht128_into len mismatch x={} signs={} out={}",
            x.len(),
            signs_i8.len(),
            out.len()
        ));
    }
    for i in 0..x.len() {
        out[i] = x[i] * (signs_i8[i] as f32);
    }
    fwht128_inplace(out)
}

pub fn apply_signs_bytes_fwht128_into(
    x: &[f32],
    signs_raw_i8: &[u8],
    out: &mut [f32],
) -> Result<(), String> {
    if x.len() != signs_raw_i8.len() || x.len() != out.len() {
        return Err(format!(
            "apply_signs_bytes_fwht128_into len mismatch x={} signs={} out={}",
            x.len(),
            signs_raw_i8.len(),
            out.len()
        ));
    }
    for i in 0..x.len() {
        out[i] = x[i] * (signs_raw_i8[i] as i8 as f32);
    }
    fwht128_inplace(out)
}

pub fn repack_unit128_to_row_major_tiles(
    unit_bytes: &[u8],
    k: usize,
    n: usize,
    bits: u8,
    layout: Exlr8UnitLayout,
) -> Result<Vec<u8>, String> {
    if k == 0 || n == 0 || k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "repack_unit128_to_row_major_tiles dims ({k}, {n}) must be multiples of {EXL3_HADAMARD_DIM}"
        ));
    }
    let tb = trellis_tile_bytes(bits)?;
    let k_tiles = k / EXL3_TILE_DIM;
    let n_tiles = n / EXL3_TILE_DIM;
    let total_bytes = k_tiles
        .checked_mul(n_tiles)
        .and_then(|v| v.checked_mul(tb))
        .ok_or_else(|| "repack_unit128 total_bytes overflow".to_string())?;
    if unit_bytes.len() != total_bytes {
        return Err(format!(
            "repack_unit128 byte len {} != expected {total_bytes} (k={k}, n={n}, bits={bits})",
            unit_bytes.len()
        ));
    }
    let mut dst = vec![0u8; total_bytes];
    match layout {
        Exlr8UnitLayout::OutMajor => {
            let n_units = n / EXL3_HADAMARD_DIM;
            let u_bytes = k_tiles * 8 * tb;
            for u in 0..n_units {
                let u_off = u * u_bytes;
                for kt in 0..k_tiles {
                    for c in 0..8 {
                        let src_off = u_off + (kt * 8 + c) * tb;
                        let dst_off = (kt * n_tiles + u * 8 + c) * tb;
                        dst[dst_off..dst_off + tb].copy_from_slice(&unit_bytes[src_off..src_off + tb]);
                    }
                }
            }
        }
        Exlr8UnitLayout::InMajor => {
            let k_units = k / EXL3_HADAMARD_DIM;
            let n_blocks = n / EXL3_HADAMARD_DIM;
            let u_bytes = n_blocks * 64 * tb;
            for u in 0..k_units {
                let u_off = u * u_bytes;
                for b in 0..n_blocks {
                    for r_tile in 0..8 {
                        for c_tile in 0..8 {
                            let src_off = u_off + (b * 64 + r_tile * 8 + c_tile) * tb;
                            let kt = u * 8 + r_tile;
                            let nt = b * 8 + c_tile;
                            let dst_off = (kt * n_tiles + nt) * tb;
                            dst[dst_off..dst_off + tb]
                                .copy_from_slice(&unit_bytes[src_off..src_off + tb]);
                        }
                    }
                }
            }
        }
    }
    Ok(dst)
}

pub fn scale_blocks128_into(
    x_rot: &[f32],
    block_scales: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if x_rot.is_empty()
        || x_rot.len() % EXL3_HADAMARD_DIM != 0
        || out.len() != x_rot.len()
    {
        return Err(format!(
            "scale_blocks128_into invalid len x_rot={} out={}",
            x_rot.len(),
            out.len()
        ));
    }
    let n_blocks = x_rot.len() / EXL3_HADAMARD_DIM;
    if block_scales.is_empty() {
        out.copy_from_slice(x_rot);
        return Ok(());
    }
    if block_scales.len() != n_blocks {
        return Err(format!(
            "scale_blocks128_into block_scales len {} != n_blocks {n_blocks}",
            block_scales.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512F support and x_rot/out/block_scales lengths were validated above.
        unsafe { avx512::scale_blocks128_avx512(x_rot, block_scales, out) };
        return Ok(());
    }
    for (b, &sc) in block_scales.iter().enumerate() {
        let base = b * EXL3_HADAMARD_DIM;
        for i in 0..EXL3_HADAMARD_DIM {
            out[base + i] = x_rot[base + i] * sc;
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
const fn hot_m1_perm_kind(bits: u8, cb: TrellisCodebook) -> u8 {
    match (bits, cb) {
        (
            4,
            TrellisCodebook::Mul1E4m3
            | TrellisCodebook::Pmul1x
            | TrellisCodebook::McgE4m3
            | TrellisCodebook::Mcg
            | TrellisCodebook::Mul1F16Exact
            | TrellisCodebook::Mul1F16
            | TrellisCodebook::Pmul1xF16,
        ) => 1,
        (
            2 | 3,
            TrellisCodebook::Mul1E4m3
            | TrellisCodebook::Pmul1x
            | TrellisCodebook::McgE4m3
            | TrellisCodebook::Mcg
            | TrellisCodebook::Mul1F16Exact
            | TrellisCodebook::Mul1F16,
        ) => 2,
        _ => 3,
    }
}

#[inline]
fn next_unit_ptr_checked(next: Option<Exlr8UnitSlice<'_>>, cur_bits: u8) -> *const u8 {
    let need = 64usize * 32usize * (cur_bits as usize);
    match next {
        Some(u) if u.bytes.len() >= need => u.bytes.as_ptr(),
        _ => core::ptr::null(),
    }
}

fn apply_down_epilogue_weighted_core(
    z: &[f32],
    sv_block_down: &[f32],
    signs_out_raw_i8: &[u8],
    weight: f32,
    out: &mut [f32],
    accumulate: bool,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512F/BW support and caller validated z/out/sv_block_down/signs_out lengths.
        unsafe {
            avx512::apply_down_epilogue_avx512(
                z,
                sv_block_down,
                signs_out_raw_i8,
                weight,
                out,
                accumulate,
            );
        }
        return;
    }
    let n_blocks_in = z.len() / EXL3_HADAMARD_DIM;
    for b in 0..n_blocks_in {
        let sv = if sv_block_down.is_empty() {
            weight
        } else {
            sv_block_down[b] * weight
        };
        let base = b * EXL3_HADAMARD_DIM;
        if signs_out_raw_i8.is_empty() {
            if accumulate {
                for i in 0..EXL3_HADAMARD_DIM {
                    out[base + i] += z[base + i] * sv;
                }
            } else {
                for i in 0..EXL3_HADAMARD_DIM {
                    out[base + i] = z[base + i] * sv;
                }
            }
        } else if accumulate {
            for i in 0..EXL3_HADAMARD_DIM {
                out[base + i] += (z[base + i] * sv) * (signs_out_raw_i8[base + i] as i8 as f32);
            }
        } else {
            for i in 0..EXL3_HADAMARD_DIM {
                out[base + i] = (z[base + i] * sv) * (signs_out_raw_i8[base + i] as i8 as f32);
            }
        }
    }
}

pub fn exl3_unit128_apply_down_epilogue_weighted_into(
    z: &mut [f32],
    sv_block_down: &[f32],
    signs_out_raw_i8: &[u8],
    weight: f32,
    out: &mut [f32],
    accumulate: bool,
) -> Result<(), String> {
    if z.is_empty() || z.len() % EXL3_HADAMARD_DIM != 0 || out.len() != z.len() {
        return Err(format!(
            "exl3_unit128_apply_down_epilogue_weighted_into invalid len z={} out={}",
            z.len(),
            out.len()
        ));
    }
    let n_blocks = z.len() / EXL3_HADAMARD_DIM;
    if !sv_block_down.is_empty() && sv_block_down.len() != n_blocks {
        return Err(format!(
            "exl3_unit128_apply_down_epilogue_weighted_into sv_block_down len {} != {n_blocks}",
            sv_block_down.len()
        ));
    }
    if !signs_out_raw_i8.is_empty() && signs_out_raw_i8.len() != z.len() {
        return Err(format!(
            "exl3_unit128_apply_down_epilogue_weighted_into signs_out len {} != {}",
            signs_out_raw_i8.len(),
            z.len()
        ));
    }
    fwht128_inplace(z)?;
    apply_down_epilogue_weighted_core(z, sv_block_down, signs_out_raw_i8, weight, out, accumulate);
    Ok(())
}

pub fn apply_expert_down_epilogue_inplace(
    down_z: &mut [f32],
    sv_block_down: &[f32],
    signs_out_raw_i8: &[u8],
) -> Result<(), String> {
    if down_z.is_empty() || down_z.len() % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "apply_expert_down_epilogue_inplace invalid len {}",
            down_z.len()
        ));
    }
    let n_blocks = down_z.len() / EXL3_HADAMARD_DIM;
    if !sv_block_down.is_empty() && sv_block_down.len() != n_blocks {
        return Err(format!(
            "apply_expert_down_epilogue_inplace sv_block_down len {} != {n_blocks}",
            sv_block_down.len()
        ));
    }
    if !signs_out_raw_i8.is_empty() && signs_out_raw_i8.len() != down_z.len() {
        return Err(format!(
            "apply_expert_down_epilogue_inplace signs_out len {} != {}",
            signs_out_raw_i8.len(),
            down_z.len()
        ));
    }
    fwht128_inplace(down_z)?;
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512F/BW support and down_z/sv_block_down/signs_out lengths were validated above.
        unsafe {
            avx512::apply_down_epilogue_inplace_avx512(down_z, sv_block_down, signs_out_raw_i8);
        }
        return Ok(());
    }
    for b in 0..n_blocks {
        let sv = if sv_block_down.is_empty() {
            1.0f32
        } else {
            sv_block_down[b]
        };
        let base = b * EXL3_HADAMARD_DIM;
        if signs_out_raw_i8.is_empty() {
            for i in 0..EXL3_HADAMARD_DIM {
                down_z[base + i] *= sv;
            }
        } else {
            for i in 0..EXL3_HADAMARD_DIM {
                down_z[base + i] =
                    (down_z[base + i] * sv) * (signs_out_raw_i8[base + i] as i8 as f32);
            }
        }
    }
    Ok(())
}

fn exl3_unit128_out_major_matvec_unit_with_hint_into(
    unit: Exlr8UnitSlice<'_>,
    k: usize,
    x_rot: &[f32],
    out_128: &mut [f32],
    next_unit_ptr: *const u8,
    hint: Exlr8PrefetchHint,
    x_is_prepermuted: bool,
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(unit.bytes.len(), k, EXL3_HADAMARD_DIM, unit.bits)?;
    if n_tiles != 8 || x_rot.len() != k || out_128.len() != EXL3_HADAMARD_DIM {
        return Err(format!(
            "exl3_unit128_out_major shape mismatch k={k} x_rot={} out_128={}",
            x_rot.len(),
            out_128.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support; unit.bytes, x_rot, out_128, and next_unit_ptr were validated by caller.
        unsafe {
            avx512::trellis_out_major_unit128_matvec_with_hint_avx512(
                unit.bytes,
                k_tiles,
                unit.bits,
                unit.codebook,
                x_rot,
                out_128,
                next_unit_ptr,
                hint,
                x_is_prepermuted,
            );
        }
        return Ok(());
    }
    let _ = (k_tiles, tile_bytes, next_unit_ptr, hint, x_is_prepermuted);
    exl3_trellis_matvec_raw_scalar(
        unit.bytes,
        k,
        EXL3_HADAMARD_DIM,
        unit.bits,
        unit.codebook,
        x_rot,
        out_128,
    )
}

#[allow(clippy::too_many_arguments)]
fn exl3_unit128_in_major_units_range_with_hint_into(
    units: &[Exlr8UnitSlice<'_>],
    u_start: usize,
    u_end: usize,
    n_out: usize,
    x_rot_range: &[f32],
    out_z: &mut [f32],
    accumulate: bool,
    final_next_ptr: *const u8,
    hint: Exlr8PrefetchHint,
) -> Result<(), String> {
    if u_start > u_end || u_end > units.len() {
        return Err(format!(
            "exl3_unit128_in_major_units_range_into invalid range {u_start}..{u_end} for units={}",
            units.len()
        ));
    }
    let count = u_end - u_start;
    let expected_x = count
        .checked_mul(EXL3_HADAMARD_DIM)
        .ok_or_else(|| "exl3_unit128_in_major_units_range_into x len overflow".to_string())?;
    if n_out == 0
        || n_out % EXL3_HADAMARD_DIM != 0
        || x_rot_range.len() != expected_x
        || out_z.len() != n_out
    {
        return Err(format!(
            "exl3_unit128_in_major_units_range_into shape mismatch n_out={n_out} x={} (exp {expected_x}) out={}",
            x_rot_range.len(),
            out_z.len()
        ));
    }
    if count == 0 {
        if !accumulate {
            out_z.fill(0.0);
        }
        return Ok(());
    }
    let slice = &units[u_start..u_end];
    let n_blocks = n_out / EXL3_HADAMARD_DIM;
    for (u, &unit) in slice.iter().enumerate() {
        let tb = trellis_tile_bytes(unit.bits)?;
        let expected_bytes = n_blocks
            .checked_mul(64)
            .and_then(|v| v.checked_mul(tb))
            .ok_or_else(|| "exl3_unit128_in_major_units bytes overflow".to_string())?;
        if unit.bytes.len() != expected_bytes {
            return Err(format!(
                "exl3_unit128_in_major_units unit {u} bytes {} != expected {expected_bytes}",
                unit.bytes.len()
            ));
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support; every unit len, x_rot_range, out_z, and final_next_ptr validated above.
        unsafe {
            avx512::trellis_in_major_unit128_matvec_with_hint_avx512(
                slice,
                n_blocks,
                x_rot_range,
                out_z,
                accumulate,
                final_next_ptr,
                hint,
            );
        }
        return Ok(());
    }
    if !accumulate {
        out_z.fill(0.0);
    }
    let _ = (final_next_ptr, hint);
    for (u, &unit) in slice.iter().enumerate() {
        let x_u = &x_rot_range[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM];
        exl3_unit128_in_major_matvec_unit_add_into(unit, n_out, x_u, out_z)?;
    }
    Ok(())
}

fn exl3_unit128_out_major_batch_unit_with_hint_into(
    unit: Exlr8UnitSlice<'_>,
    k: usize,
    x_rot_batch: &[&[f32]],
    out_128_batch: &mut [&mut [f32]],
    next_unit_ptr: *const u8,
    hint: Exlr8PrefetchHint,
    allow_i16: bool,
) -> Result<(), String> {
    let m_batch = x_rot_batch.len();
    if m_batch == 0 || m_batch > EXL3_UNIT128_MAX_BATCH || out_128_batch.len() != m_batch {
        return Err(format!(
            "exl3_unit128_out_major_batch invalid batch x={} out={} (max={EXL3_UNIT128_MAX_BATCH})",
            m_batch,
            out_128_batch.len()
        ));
    }
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(unit.bytes.len(), k, EXL3_HADAMARD_DIM, unit.bits)?;
    if n_tiles != 8 {
        return Err(format!("exl3_unit128_out_major_batch n_tiles={n_tiles} != 8"));
    }
    for m in 0..m_batch {
        if x_rot_batch[m].len() != k || out_128_batch[m].len() != EXL3_HADAMARD_DIM {
            return Err(format!(
                "exl3_unit128_out_major_batch[{m}] len mismatch x={} (exp {k}) out={} (exp {EXL3_HADAMARD_DIM})",
                x_rot_batch[m].len(),
                out_128_batch[m].len()
            ));
        }
    }
    if m_batch == 1 {
        return exl3_unit128_out_major_matvec_unit_with_hint_into(
            unit,
            k,
            x_rot_batch[0],
            out_128_batch[0],
            next_unit_ptr,
            hint,
            false,
        );
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support; unit.bytes, x_rot_batch, out_128_batch, and next_unit_ptr validated above.
        unsafe {
            avx512::trellis_out_major_unit128_batch_with_hint_avx512(
                unit.bytes,
                k_tiles,
                unit.bits,
                unit.codebook,
                x_rot_batch,
                out_128_batch,
                next_unit_ptr,
                hint,
                allow_i16,
            );
        }
        return Ok(());
    }
    let _ = (k_tiles, tile_bytes, next_unit_ptr, hint, allow_i16);
    for m in 0..m_batch {
        exl3_trellis_matvec_raw_scalar(
            unit.bytes,
            k,
            EXL3_HADAMARD_DIM,
            unit.bits,
            unit.codebook,
            x_rot_batch[m],
            out_128_batch[m],
        )?;
    }
    Ok(())
}

pub fn exl3_unit128_out_major_batch_unit_prefill_into(
    unit: Exlr8UnitSlice<'_>,
    k: usize,
    x_rot_batch: &[&[f32]],
    out_128_batch: &mut [&mut [f32]],
    hint: Exlr8PrefetchHint,
) -> Result<(), String> {
    exl3_unit128_out_major_batch_unit_with_hint_into(
        unit,
        k,
        x_rot_batch,
        out_128_batch,
        core::ptr::null(),
        hint,
        true,
    )
}

fn exl3_unit128_in_major_batch_unit_add_with_hint_into(
    unit: Exlr8UnitSlice<'_>,
    n_out: usize,
    x_unit_128_batch: &[&[f32]],
    out_z_batch: &mut [&mut [f32]],
    next_unit_ptr: *const u8,
    hint: Exlr8PrefetchHint,
    allow_i16: bool,
) -> Result<(), String> {
    let m_batch = x_unit_128_batch.len();
    if m_batch == 0 || m_batch > EXL3_UNIT128_MAX_BATCH || out_z_batch.len() != m_batch {
        return Err(format!(
            "exl3_unit128_in_major_batch invalid batch x={} out={} (max={EXL3_UNIT128_MAX_BATCH})",
            m_batch,
            out_z_batch.len()
        ));
    }
    if n_out == 0 || n_out % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_unit128_in_major_batch n_out={n_out} must be positive multiple of {EXL3_HADAMARD_DIM}"
        ));
    }
    let tb = trellis_tile_bytes(unit.bits)?;
    let n_blocks = n_out / EXL3_HADAMARD_DIM;
    let expected_bytes = n_blocks
        .checked_mul(64)
        .and_then(|v| v.checked_mul(tb))
        .ok_or_else(|| "exl3_unit128_in_major_batch bytes overflow".to_string())?;
    if unit.bytes.len() != expected_bytes {
        return Err(format!(
            "exl3_unit128_in_major_batch bytes {} != expected {expected_bytes}",
            unit.bytes.len()
        ));
    }
    for m in 0..m_batch {
        if x_unit_128_batch[m].len() != EXL3_HADAMARD_DIM || out_z_batch[m].len() != n_out {
            return Err(format!(
                "exl3_unit128_in_major_batch[{m}] len mismatch x={} out={}",
                x_unit_128_batch[m].len(),
                out_z_batch[m].len()
            ));
        }
    }
    if m_batch == 1 {
        return exl3_unit128_in_major_matvec_unit_add_into(
            unit,
            n_out,
            x_unit_128_batch[0],
            out_z_batch[0],
        );
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support; unit.bytes, x_unit_128_batch, out_z_batch, and next_unit_ptr validated above.
        unsafe {
            avx512::trellis_in_major_unit128_batch_unit_with_hint_avx512(
                unit.bytes,
                n_blocks,
                unit.bits,
                unit.codebook,
                x_unit_128_batch,
                out_z_batch,
                next_unit_ptr,
                hint,
                allow_i16,
            );
        }
        return Ok(());
    }
    let _ = (next_unit_ptr, hint, allow_i16);
    for m in 0..m_batch {
        exl3_unit128_in_major_matvec_unit_add_into(
            unit,
            n_out,
            x_unit_128_batch[m],
            out_z_batch[m],
        )?;
    }
    Ok(())
}

pub fn exl3_unit128_in_major_batch_unit_add_prefill_into(
    unit: Exlr8UnitSlice<'_>,
    n_out: usize,
    x_unit_128_batch: &[&[f32]],
    out_z_batch: &mut [&mut [f32]],
    hint: Exlr8PrefetchHint,
) -> Result<(), String> {
    exl3_unit128_in_major_batch_unit_add_with_hint_into(
        unit,
        n_out,
        x_unit_128_batch,
        out_z_batch,
        core::ptr::null(),
        hint,
        true,
    )
}

pub fn exl3_unit128_out_major_matvec_unit_into(
    unit: Exlr8UnitSlice<'_>,
    k: usize,
    x_rot: &[f32],
    out_128: &mut [f32],
) -> Result<(), String> {
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(unit.bytes.len(), k, EXL3_HADAMARD_DIM, unit.bits)?;
    if n_tiles != 8 || x_rot.len() != k || out_128.len() != EXL3_HADAMARD_DIM {
        return Err(format!(
            "exl3_unit128_out_major shape mismatch k={k} x_rot={} out_128={}",
            x_rot.len(),
            out_128.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support; unit.bytes, x_rot, and out_128 lengths validated above.
        unsafe {
            avx512::trellis_out_major_unit128_matvec_avx512(
                unit.bytes,
                k_tiles,
                tile_bytes,
                unit.bits,
                unit.codebook,
                x_rot,
                out_128,
            );
        }
        return Ok(());
    }
    let _ = (k_tiles, tile_bytes);
    exl3_trellis_matvec_raw_scalar(
        unit.bytes,
        k,
        EXL3_HADAMARD_DIM,
        unit.bits,
        unit.codebook,
        x_rot,
        out_128,
    )
}

pub fn exl3_unit128_in_major_matvec_unit_add_into(
    unit: Exlr8UnitSlice<'_>,
    n_out: usize,
    x_unit_128: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    if n_out == 0 || n_out % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_unit128_in_major n_out={n_out} must be positive multiple of {EXL3_HADAMARD_DIM}"
        ));
    }
    if x_unit_128.len() != EXL3_HADAMARD_DIM || out_z.len() != n_out {
        return Err(format!(
            "exl3_unit128_in_major len mismatch x={} out={}",
            x_unit_128.len(),
            out_z.len()
        ));
    }
    let tb = trellis_tile_bytes(unit.bits)?;
    let n_blocks = n_out / EXL3_HADAMARD_DIM;
    let block_bytes = 64usize
        .checked_mul(tb)
        .ok_or_else(|| "unit128 in_major block_bytes overflow".to_string())?;
    let expected_bytes = n_blocks
        .checked_mul(block_bytes)
        .ok_or_else(|| "unit128 in_major expected_bytes overflow".to_string())?;
    if unit.bytes.len() != expected_bytes {
        return Err(format!(
            "exl3_unit128_in_major bytes {} != expected {expected_bytes}",
            unit.bytes.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        let single = [unit];
        // SAFETY: has_exl3_avx512 verified AVX-512 support; unit.bytes, x_unit_128, and out_z lengths validated above.
        unsafe {
            avx512::trellis_in_major_unit128_matvec_avx512(
                &single,
                n_blocks,
                x_unit_128,
                out_z,
                true,
            );
        }
        return Ok(());
    }
    let mut blk_out = [0.0f32; EXL3_HADAMARD_DIM];
    for b in 0..n_blocks {
        let slice = &unit.bytes[b * block_bytes..(b + 1) * block_bytes];
        let sub_unit = Exlr8UnitSlice {
            bytes: slice,
            bits: unit.bits,
            codebook: unit.codebook,
        };
        exl3_unit128_out_major_matvec_unit_into(
            sub_unit,
            EXL3_HADAMARD_DIM,
            x_unit_128,
            &mut blk_out,
        )?;
        let dst = &mut out_z[b * EXL3_HADAMARD_DIM..(b + 1) * EXL3_HADAMARD_DIM];
        for i in 0..EXL3_HADAMARD_DIM {
            dst[i] += blk_out[i];
        }
    }
    Ok(())
}

pub fn exl3_unit128_in_major_matvec_units_add_into(
    units: &[Exlr8UnitSlice<'_>],
    n_out: usize,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    if n_out == 0 || n_out % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_unit128_in_major_units n_out={n_out} must be positive multiple of {EXL3_HADAMARD_DIM}"
        ));
    }
    let exp_k = units
        .len()
        .checked_mul(EXL3_HADAMARD_DIM)
        .ok_or_else(|| "exl3_unit128_in_major_units k overflow".to_string())?;
    if x_rot.len() != exp_k || out_z.len() != n_out {
        return Err(format!(
            "exl3_unit128_in_major_units len mismatch x={} (exp {exp_k}) out={} (exp {n_out})",
            x_rot.len(),
            out_z.len()
        ));
    }
    let n_blocks = n_out / EXL3_HADAMARD_DIM;
    for (u, &unit) in units.iter().enumerate() {
        let tb = trellis_tile_bytes(unit.bits)?;
        let expected_bytes = n_blocks
            .checked_mul(64)
            .and_then(|v| v.checked_mul(tb))
            .ok_or_else(|| "exl3_unit128_in_major_units bytes overflow".to_string())?;
        if unit.bytes.len() != expected_bytes {
            return Err(format!(
                "exl3_unit128_in_major_units unit {u} bytes {} != expected {expected_bytes}",
                unit.bytes.len()
            ));
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support; every unit len, x_rot, and out_z validated above.
        unsafe {
            avx512::trellis_in_major_unit128_matvec_avx512(units, n_blocks, x_rot, out_z, true);
        }
        return Ok(());
    }
    for (u, &unit) in units.iter().enumerate() {
        let x_u = &x_rot[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM];
        exl3_unit128_in_major_matvec_unit_add_into(unit, n_out, x_u, out_z)?;
    }
    Ok(())
}

pub fn exl3_unit128_out_major_units_range_into(
    units: &[Exlr8UnitSlice<'_>],
    u_start: usize,
    u_end: usize,
    k: usize,
    x_rot: &[f32],
    out_z_range: &mut [f32],
) -> Result<(), String> {
    if u_start > u_end || u_end > units.len() {
        return Err(format!(
            "exl3_unit128_out_major_units_range_into invalid range {u_start}..{u_end} for units={}",
            units.len()
        ));
    }
    let count = u_end - u_start;
    let expected_out = count
        .checked_mul(EXL3_HADAMARD_DIM)
        .ok_or_else(|| "exl3_unit128_out_major_units_range_into out len overflow".to_string())?;
    if k == 0
        || k % EXL3_HADAMARD_DIM != 0
        || x_rot.len() != k
        || out_z_range.len() != expected_out
    {
        return Err(format!(
            "exl3_unit128_out_major_units_range_into shape mismatch k={k} x={} out={} (exp {expected_out})",
            x_rot.len(),
            out_z_range.len()
        ));
    }
    for rel_u in 0..count {
        let dst = &mut out_z_range[rel_u * EXL3_HADAMARD_DIM..(rel_u + 1) * EXL3_HADAMARD_DIM];
        exl3_unit128_out_major_matvec_unit_into(units[u_start + rel_u], k, x_rot, dst)?;
    }
    Ok(())
}

pub fn exl3_unit128_in_major_units_range_into(
    units: &[Exlr8UnitSlice<'_>],
    u_start: usize,
    u_end: usize,
    n_out: usize,
    x_rot_range: &[f32],
    out_z: &mut [f32],
    accumulate: bool,
) -> Result<(), String> {
    if u_start > u_end || u_end > units.len() {
        return Err(format!(
            "exl3_unit128_in_major_units_range_into invalid range {u_start}..{u_end} for units={}",
            units.len()
        ));
    }
    let count = u_end - u_start;
    let expected_x = count
        .checked_mul(EXL3_HADAMARD_DIM)
        .ok_or_else(|| "exl3_unit128_in_major_units_range_into x len overflow".to_string())?;
    if n_out == 0
        || n_out % EXL3_HADAMARD_DIM != 0
        || x_rot_range.len() != expected_x
        || out_z.len() != n_out
    {
        return Err(format!(
            "exl3_unit128_in_major_units_range_into shape mismatch n_out={n_out} x={} (exp {expected_x}) out={}",
            x_rot_range.len(),
            out_z.len()
        ));
    }
    if !accumulate {
        out_z.fill(0.0);
    }
    if count == 0 {
        return Ok(());
    }
    exl3_unit128_in_major_matvec_units_add_into(&units[u_start..u_end], n_out, x_rot_range, out_z)
}

pub fn exl3_unit128_matvec_raw_into(
    layout: Exlr8UnitLayout,
    units: &[Exlr8UnitSlice<'_>],
    k: usize,
    n: usize,
    x_rot: &[f32],
    out_z: &mut [f32],
) -> Result<(), String> {
    if k == 0
        || n == 0
        || k % EXL3_HADAMARD_DIM != 0
        || n % EXL3_HADAMARD_DIM != 0
        || x_rot.len() != k
        || out_z.len() != n
    {
        return Err(format!(
            "exl3_unit128_matvec_raw_into invalid dims k={k} n={n} x={} out={}",
            x_rot.len(),
            out_z.len()
        ));
    }
    match layout {
        Exlr8UnitLayout::OutMajor => {
            let n_units = n / EXL3_HADAMARD_DIM;
            if units.len() != n_units {
                return Err(format!(
                    "exl3_unit128 OutMajor units {} != expected {n_units}",
                    units.len()
                ));
            }
            for (u, &unit) in units.iter().enumerate() {
                let dst = &mut out_z[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM];
                exl3_unit128_out_major_matvec_unit_into(unit, k, x_rot, dst)?;
            }
            Ok(())
        }
        Exlr8UnitLayout::InMajor => {
            let k_units = k / EXL3_HADAMARD_DIM;
            if units.len() != k_units {
                return Err(format!(
                    "exl3_unit128 InMajor units {} != expected {k_units}",
                    units.len()
                ));
            }
            out_z.fill(0.0);
            exl3_unit128_in_major_matvec_units_add_into(units, n, x_rot, out_z)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_unit128_fused_gate_up_silu_into(
    gate_units: &[Exlr8UnitSlice<'_>],
    up_units: &[Exlr8UnitSlice<'_>],
    x_signed_fwht: &[f32],
    su_block_gate: &[f32],
    su_block_up: &[f32],
    svh_gate: &[f32],
    svh_up: &[f32],
    k: usize,
    n: usize,
    x_rot_gate_scratch: &mut [f32],
    x_rot_up_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k == 0
        || n == 0
        || k % EXL3_HADAMARD_DIM != 0
        || n % EXL3_HADAMARD_DIM != 0
        || x_signed_fwht.len() != k
        || svh_gate.len() != n
        || svh_up.len() != n
        || x_rot_gate_scratch.len() < k
        || x_rot_up_scratch.len() < k
        || out.len() != n
    {
        return Err(format!(
            "exl3_unit128_fused_gate_up_silu_into shape mismatch k={k} n={n}"
        ));
    }
    let n_units = n / EXL3_HADAMARD_DIM;
    if gate_units.len() != n_units || up_units.len() != n_units {
        return Err(format!(
            "exl3_unit128_fused_gate_up_silu_into unit count gate={} up={} != {n_units}",
            gate_units.len(),
            up_units.len()
        ));
    }
    let xg = &mut x_rot_gate_scratch[..k];
    let xu = &mut x_rot_up_scratch[..k];
    scale_blocks128_into(x_signed_fwht, su_block_gate, xg)?;
    scale_blocks128_into(x_signed_fwht, su_block_up, xu)?;

    let mut g_blk = [0.0f32; EXL3_HADAMARD_DIM];
    let mut u_blk = [0.0f32; EXL3_HADAMARD_DIM];
    for u in 0..n_units {
        exl3_unit128_out_major_matvec_unit_into(gate_units[u], k, xg, &mut g_blk)?;
        exl3_unit128_out_major_matvec_unit_into(up_units[u], k, xu, &mut u_blk)?;
        fwht128_inplace(&mut g_blk)?;
        fwht128_inplace(&mut u_blk)?;
        let base = u * EXL3_HADAMARD_DIM;
        for i in 0..EXL3_HADAMARD_DIM {
            let g = g_blk[i] * svh_gate[base + i];
            let up = u_blk[i] * svh_up[base + i];
            out[base + i] = silu_f32(g) * up;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_unit128_fused_gate_up_silu_mixed_into(
    gate_units: &[Exlr8UnitSlice<'_>],
    up_units: &[Exlr8UnitSlice<'_>],
    x_signed_fwht: &[f32],
    gate_su_blocks: &[f32],
    gate_unit_su_idx: &[u8],
    up_su_blocks: &[f32],
    up_unit_su_idx: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    k: usize,
    n: usize,
    x_rot_gate_scratch: &mut [f32],
    x_rot_up_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k == 0
        || n == 0
        || k % EXL3_HADAMARD_DIM != 0
        || n % EXL3_HADAMARD_DIM != 0
        || x_signed_fwht.len() != k
        || svh_gate.len() != n
        || svh_up.len() != n
        || x_rot_gate_scratch.len() < k
        || x_rot_up_scratch.len() < k
        || out.len() != n
    {
        return Err(format!(
            "exl3_unit128_fused_gate_up_silu_mixed_into shape mismatch k={k} n={n}"
        ));
    }
    let n_units = n / EXL3_HADAMARD_DIM;
    let n_blocks_in = k / EXL3_HADAMARD_DIM;
    if gate_units.len() != n_units
        || up_units.len() != n_units
        || gate_unit_su_idx.len() != n_units
        || up_unit_su_idx.len() != n_units
    {
        return Err(format!(
            "exl3_unit128_fused_gate_up_silu_mixed_into unit len mismatch exp={n_units}"
        ));
    }
    let xg = &mut x_rot_gate_scratch[..k];
    let xu = &mut x_rot_up_scratch[..k];
    let mut cur_g: Option<u8> = None;
    let mut cur_u: Option<u8> = None;
    let mut g_blk = [0.0f32; EXL3_HADAMARD_DIM];
    let mut u_blk = [0.0f32; EXL3_HADAMARD_DIM];

    for u in 0..n_units {
        let gi = gate_unit_su_idx[u];
        if cur_g != Some(gi) {
            if gate_su_blocks.is_empty() {
                xg.copy_from_slice(x_signed_fwht);
            } else {
                let start = (gi as usize) * n_blocks_in;
                let end = start + n_blocks_in;
                if end > gate_su_blocks.len() {
                    return Err(format!(
                        "exl3_unit128 mixed gate su_block idx {gi} out of bounds {}",
                        gate_su_blocks.len()
                    ));
                }
                scale_blocks128_into(x_signed_fwht, &gate_su_blocks[start..end], xg)?;
            }
            cur_g = Some(gi);
        }
        let ui = up_unit_su_idx[u];
        if cur_u != Some(ui) {
            if up_su_blocks.is_empty() {
                xu.copy_from_slice(x_signed_fwht);
            } else {
                let start = (ui as usize) * n_blocks_in;
                let end = start + n_blocks_in;
                if end > up_su_blocks.len() {
                    return Err(format!(
                        "exl3_unit128 mixed up su_block idx {ui} out of bounds {}",
                        up_su_blocks.len()
                    ));
                }
                scale_blocks128_into(x_signed_fwht, &up_su_blocks[start..end], xu)?;
            }
            cur_u = Some(ui);
        }
        exl3_unit128_out_major_matvec_unit_into(gate_units[u], k, xg, &mut g_blk)?;
        exl3_unit128_out_major_matvec_unit_into(up_units[u], k, xu, &mut u_blk)?;
        fwht128_inplace(&mut g_blk)?;
        fwht128_inplace(&mut u_blk)?;
        let base = u * EXL3_HADAMARD_DIM;
        for i in 0..EXL3_HADAMARD_DIM {
            let g = g_blk[i] * svh_gate[base + i];
            let up = u_blk[i] * svh_up[base + i];
            out[base + i] = silu_f32(g) * up;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_unit128_down_proj_bytes_into(
    down_units: &[Exlr8UnitSlice<'_>],
    suh_down: &[f32],
    sv_block_down: &[f32],
    signs_out_raw_i8: &[u8],
    k: usize,
    n: usize,
    act: &[f32],
    act_rot_scratch: &mut [f32],
    z_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k == 0
        || n == 0
        || k % EXL3_HADAMARD_DIM != 0
        || n % EXL3_HADAMARD_DIM != 0
        || act.len() != k
        || suh_down.len() != k
        || act_rot_scratch.len() < k
        || z_scratch.len() < n
        || out.len() != n
    {
        return Err(format!(
            "exl3_unit128_down_proj_bytes_into shape mismatch k={k} n={n}"
        ));
    }
    let n_blocks = n / EXL3_HADAMARD_DIM;
    if !sv_block_down.is_empty() && sv_block_down.len() != n_blocks {
        return Err(format!(
            "exl3_unit128_down_proj_bytes_into sv_block_down len {} != {n_blocks}",
            sv_block_down.len()
        ));
    }
    if !signs_out_raw_i8.is_empty() && signs_out_raw_i8.len() != n {
        return Err(format!(
            "exl3_unit128_down_proj_bytes_into signs_out len {} != {n}",
            signs_out_raw_i8.len()
        ));
    }
    let ar = &mut act_rot_scratch[..k];
    let z = &mut z_scratch[..n];
    apply_suh_fwht128(act, suh_down, ar)?;
    exl3_unit128_matvec_raw_into(Exlr8UnitLayout::InMajor, down_units, k, n, ar, z)?;
    fwht128_inplace(z)?;
    for b in 0..n_blocks {
        let sv = if sv_block_down.is_empty() {
            1.0f32
        } else {
            sv_block_down[b]
        };
        let base = b * EXL3_HADAMARD_DIM;
        if signs_out_raw_i8.is_empty() {
            for i in 0..EXL3_HADAMARD_DIM {
                out[base + i] = z[base + i] * sv;
            }
        } else {
            for i in 0..EXL3_HADAMARD_DIM {
                out[base + i] = z[base + i] * sv * (signs_out_raw_i8[base + i] as i8 as f32);
            }
        }
    }
    Ok(())
}

pub fn exl3_unit128_out_major_batch_unit_into(
    unit: Exlr8UnitSlice<'_>,
    k: usize,
    x_rot_batch: &[&[f32]],
    out_128_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let m_batch = x_rot_batch.len();
    if m_batch == 0 || m_batch > EXL3_UNIT128_MAX_BATCH || out_128_batch.len() != m_batch {
        return Err(format!(
            "exl3_unit128_out_major_batch invalid batch x={} out={} (max={EXL3_UNIT128_MAX_BATCH})",
            m_batch,
            out_128_batch.len()
        ));
    }
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(unit.bytes.len(), k, EXL3_HADAMARD_DIM, unit.bits)?;
    if n_tiles != 8 {
        return Err(format!("exl3_unit128_out_major_batch n_tiles={n_tiles} != 8"));
    }
    for m in 0..m_batch {
        if x_rot_batch[m].len() != k || out_128_batch[m].len() != EXL3_HADAMARD_DIM {
            return Err(format!(
                "exl3_unit128_out_major_batch[{m}] len mismatch x={} (exp {k}) out={} (exp {EXL3_HADAMARD_DIM})",
                x_rot_batch[m].len(),
                out_128_batch[m].len()
            ));
        }
    }
    if m_batch == 1 {
        return exl3_unit128_out_major_matvec_unit_into(unit, k, x_rot_batch[0], out_128_batch[0]);
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support; unit.bytes, x_rot_batch, and out_128_batch lengths validated above.
        unsafe {
            avx512::trellis_out_major_unit128_batch_avx512(
                unit.bytes,
                k_tiles,
                unit.bits,
                unit.codebook,
                x_rot_batch,
                out_128_batch,
            );
        }
        return Ok(());
    }
    let _ = (k_tiles, tile_bytes);
    for m in 0..m_batch {
        exl3_trellis_matvec_raw_scalar(
            unit.bytes,
            k,
            EXL3_HADAMARD_DIM,
            unit.bits,
            unit.codebook,
            x_rot_batch[m],
            out_128_batch[m],
        )?;
    }
    Ok(())
}

pub fn exl3_unit128_in_major_batch_unit_add_into(
    unit: Exlr8UnitSlice<'_>,
    n_out: usize,
    x_unit_128_batch: &[&[f32]],
    out_z_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    let m_batch = x_unit_128_batch.len();
    if m_batch == 0 || m_batch > EXL3_UNIT128_MAX_BATCH || out_z_batch.len() != m_batch {
        return Err(format!(
            "exl3_unit128_in_major_batch invalid batch x={} out={} (max={EXL3_UNIT128_MAX_BATCH})",
            m_batch,
            out_z_batch.len()
        ));
    }
    if n_out == 0 || n_out % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_unit128_in_major_batch n_out={n_out} must be positive multiple of {EXL3_HADAMARD_DIM}"
        ));
    }
    let tb = trellis_tile_bytes(unit.bits)?;
    let n_blocks = n_out / EXL3_HADAMARD_DIM;
    let expected_bytes = n_blocks
        .checked_mul(64)
        .and_then(|v| v.checked_mul(tb))
        .ok_or_else(|| "exl3_unit128_in_major_batch bytes overflow".to_string())?;
    if unit.bytes.len() != expected_bytes {
        return Err(format!(
            "exl3_unit128_in_major_batch bytes {} != expected {expected_bytes}",
            unit.bytes.len()
        ));
    }
    for m in 0..m_batch {
        if x_unit_128_batch[m].len() != EXL3_HADAMARD_DIM || out_z_batch[m].len() != n_out {
            return Err(format!(
                "exl3_unit128_in_major_batch[{m}] len mismatch x={} out={}",
                x_unit_128_batch[m].len(),
                out_z_batch[m].len()
            ));
        }
    }
    if m_batch == 1 {
        return exl3_unit128_in_major_matvec_unit_add_into(
            unit,
            n_out,
            x_unit_128_batch[0],
            out_z_batch[0],
        );
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support; unit.bytes, x_unit_128_batch, and out_z_batch lengths validated above.
        unsafe {
            avx512::trellis_in_major_unit128_batch_unit_avx512(
                unit.bytes,
                n_blocks,
                unit.bits,
                unit.codebook,
                x_unit_128_batch,
                out_z_batch,
            );
        }
        return Ok(());
    }
    for m in 0..m_batch {
        exl3_unit128_in_major_matvec_unit_add_into(
            unit,
            n_out,
            x_unit_128_batch[m],
            out_z_batch[m],
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn exl3_unit128_expert_batch_unit_range_core_into(
    gate_units: &[Exlr8UnitSlice<'_>],
    up_units: &[Exlr8UnitSlice<'_>],
    down_units: &[Exlr8UnitSlice<'_>],
    u_start: usize,
    u_end: usize,
    x_signed_fwht_batch: &[&[f32]],
    gate_su_blocks: &[f32],
    gate_unit_su_idx: &[u8],
    up_su_blocks: &[f32],
    up_unit_su_idx: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    suh_down: &[f32],
    sv_block_down: &[f32],
    signs_out_raw_i8: &[u8],
    hidden_dim: usize,
    inter_dim: usize,
    scratch: &mut Unit128BatchScratch,
    out_batch: &mut [&mut [f32]],
    accumulate: bool,
    hint: Exlr8PrefetchHint,
    allow_i16: bool,
    apply_epilogue: bool,
) -> Result<(), String> {
    let m_batch = x_signed_fwht_batch.len();
    if m_batch == 0 || m_batch > EXL3_UNIT128_MAX_BATCH || out_batch.len() != m_batch {
        return Err(format!(
            "exl3_unit128_expert_batch_unit_range_into invalid batch m={m_batch} out={} (max={EXL3_UNIT128_MAX_BATCH})",
            out_batch.len()
        ));
    }
    if hidden_dim == 0
        || inter_dim == 0
        || hidden_dim % EXL3_HADAMARD_DIM != 0
        || inter_dim % EXL3_HADAMARD_DIM != 0
        || svh_gate.len() != inter_dim
        || svh_up.len() != inter_dim
        || suh_down.len() != inter_dim
    {
        return Err(format!(
            "exl3_unit128_expert_batch_unit_range_into shape mismatch hidden={hidden_dim} inter={inter_dim}"
        ));
    }
    let n_units = inter_dim / EXL3_HADAMARD_DIM;
    let n_blocks_in = hidden_dim / EXL3_HADAMARD_DIM;
    if gate_units.len() != n_units
        || up_units.len() != n_units
        || down_units.len() != n_units
        || gate_unit_su_idx.len() != n_units
        || up_unit_su_idx.len() != n_units
    {
        return Err(format!(
            "exl3_unit128_expert_batch_unit_range_into unit len mismatch exp={n_units}"
        ));
    }
    if u_start > u_end || u_end > n_units {
        return Err(format!(
            "exl3_unit128_expert_batch_unit_range_into invalid range {u_start}..{u_end} for n_units={n_units}"
        ));
    }
    if apply_epilogue && !sv_block_down.is_empty() && sv_block_down.len() != n_blocks_in {
        return Err(format!(
            "exl3_unit128_expert_batch_unit_range_into sv_block_down len {} != {n_blocks_in}",
            sv_block_down.len()
        ));
    }
    if apply_epilogue && !signs_out_raw_i8.is_empty() && signs_out_raw_i8.len() != hidden_dim {
        return Err(format!(
            "exl3_unit128_expert_batch_unit_range_into signs_out len {} != {hidden_dim}",
            signs_out_raw_i8.len()
        ));
    }
    for m in 0..m_batch {
        if x_signed_fwht_batch[m].len() != hidden_dim || out_batch[m].len() != hidden_dim {
            return Err(format!(
                "exl3_unit128_expert_batch_unit_range_into[{m}] io len mismatch x={} out={} (exp {hidden_dim})",
                x_signed_fwht_batch[m].len(),
                out_batch[m].len()
            ));
        }
    }
    let range_units = u_end - u_start;
    if range_units == 0 {
        if !accumulate {
            for out in out_batch.iter_mut() {
                out.fill(0.0);
            }
        }
        return Ok(());
    }
    let range_inter = range_units * EXL3_HADAMARD_DIM;
    let need_h = m_batch.saturating_mul(hidden_dim);
    let need_range_i = m_batch.saturating_mul(range_inter);
    if scratch.x_rot_gate.len() < need_h
        || scratch.x_rot_up.len() < need_h
        || scratch.act.len() < need_range_i
        || scratch.down_rot.len() < need_range_i
        || (apply_epilogue && scratch.down_z.len() < need_h)
    {
        return Err(format!(
            "exl3_unit128_expert_batch_unit_range_into scratch too small for m={m_batch} hidden={hidden_dim} range_inter={range_inter}"
        ));
    }

    let suh_range = &suh_down[u_start * EXL3_HADAMARD_DIM..u_end * EXL3_HADAMARD_DIM];

    if m_batch == 1 {
        let xg = &mut scratch.x_rot_gate[..hidden_dim];
        let xu = &mut scratch.x_rot_up[..hidden_dim];
        let use_preperm = has_exl3_avx512();
        let mut cur_g: Option<(u8, u8)> = None;
        let mut cur_u: Option<(u8, u8)> = None;
        let mut g_blk = [0.0f32; EXL3_HADAMARD_DIM];
        let mut u_blk = [0.0f32; EXL3_HADAMARD_DIM];
        for rel_u in 0..range_units {
            let u = u_start + rel_u;
            let gu = gate_units[u];
            let uu = up_units[u];
            let gi = gate_unit_su_idx[u];
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            let g_pk = if use_preperm {
                hot_m1_perm_kind(gu.bits, gu.codebook)
            } else {
                0
            };
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            let g_pk = 0u8;
            if cur_g != Some((gi, g_pk)) {
                let g_scales: &[f32] = if gate_su_blocks.is_empty() {
                    &[]
                } else {
                    let start = (gi as usize) * n_blocks_in;
                    let end = start + n_blocks_in;
                    if end > gate_su_blocks.len() {
                        return Err(format!(
                            "exl3_unit128_expert_batch_unit_range_into gate su_block idx {gi} out of bounds {}",
                            gate_su_blocks.len()
                        ));
                    }
                    &gate_su_blocks[start..end]
                };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_preperm {
                    // SAFETY: has_exl3_avx512 verified AVX-512F support and x/xg/g_scales lengths were validated above.
                    unsafe {
                        avx512::scale_and_permute_blocks128_avx512(
                            x_signed_fwht_batch[0],
                            g_scales,
                            xg,
                            g_pk,
                        );
                    }
                } else {
                    scale_blocks128_into(x_signed_fwht_batch[0], g_scales, xg)?;
                }
                #[cfg(not(all(target_arch = "x86_64", not(miri))))]
                scale_blocks128_into(x_signed_fwht_batch[0], g_scales, xg)?;
                cur_g = Some((gi, g_pk));
            }
            let ui = up_unit_su_idx[u];
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            let u_pk = if use_preperm {
                hot_m1_perm_kind(uu.bits, uu.codebook)
            } else {
                0
            };
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            let u_pk = 0u8;
            if cur_u != Some((ui, u_pk)) {
                let u_scales: &[f32] = if up_su_blocks.is_empty() {
                    &[]
                } else {
                    let start = (ui as usize) * n_blocks_in;
                    let end = start + n_blocks_in;
                    if end > up_su_blocks.len() {
                        return Err(format!(
                            "exl3_unit128_expert_batch_unit_range_into up su_block idx {ui} out of bounds {}",
                            up_su_blocks.len()
                        ));
                    }
                    &up_su_blocks[start..end]
                };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_preperm {
                    // SAFETY: has_exl3_avx512 verified AVX-512F support and x/xu/u_scales lengths were validated above.
                    unsafe {
                        avx512::scale_and_permute_blocks128_avx512(
                            x_signed_fwht_batch[0],
                            u_scales,
                            xu,
                            u_pk,
                        );
                    }
                } else {
                    scale_blocks128_into(x_signed_fwht_batch[0], u_scales, xu)?;
                }
                #[cfg(not(all(target_arch = "x86_64", not(miri))))]
                scale_blocks128_into(x_signed_fwht_batch[0], u_scales, xu)?;
                cur_u = Some((ui, u_pk));
            }
            let next_after_gate = next_unit_ptr_checked(Some(uu), gu.bits);
            let next_after_up = if rel_u + 1 < range_units {
                next_unit_ptr_checked(Some(gate_units[u + 1]), uu.bits)
            } else {
                next_unit_ptr_checked(Some(down_units[u_start]), uu.bits)
            };
            exl3_unit128_out_major_matvec_unit_with_hint_into(
                gu,
                hidden_dim,
                xg,
                &mut g_blk,
                next_after_gate,
                hint,
                use_preperm,
            )?;
            exl3_unit128_out_major_matvec_unit_with_hint_into(
                uu,
                hidden_dim,
                xu,
                &mut u_blk,
                next_after_up,
                hint,
                use_preperm,
            )?;
            fwht128_inplace(&mut g_blk)?;
            fwht128_inplace(&mut u_blk)?;
            let sv_base = u * EXL3_HADAMARD_DIM;
            let act_dst = &mut scratch.act[rel_u * EXL3_HADAMARD_DIM..(rel_u + 1) * EXL3_HADAMARD_DIM];
            for i in 0..EXL3_HADAMARD_DIM {
                let g = g_blk[i] * svh_gate[sv_base + i];
                let up = u_blk[i] * svh_up[sv_base + i];
                act_dst[i] = silu_f32(g) * up;
            }
        }
        apply_suh_fwht128(
            &scratch.act[..range_inter],
            suh_range,
            &mut scratch.down_rot[..range_inter],
        )?;
        if !apply_epilogue {
            return exl3_unit128_in_major_units_range_with_hint_into(
                down_units,
                u_start,
                u_end,
                hidden_dim,
                &scratch.down_rot[..range_inter],
                out_batch[0],
                accumulate,
                core::ptr::null(),
                hint,
            );
        }
        exl3_unit128_in_major_units_range_with_hint_into(
            down_units,
            u_start,
            u_end,
            hidden_dim,
            &scratch.down_rot[..range_inter],
            &mut scratch.down_z[..hidden_dim],
            false,
            core::ptr::null(),
            hint,
        )?;
        let z = &mut scratch.down_z[..hidden_dim];
        fwht128_inplace(z)?;
        apply_down_epilogue_weighted_core(
            z,
            sv_block_down,
            signs_out_raw_i8,
            1.0f32,
            out_batch[0],
            accumulate,
        );
        return Ok(());
    }

    let mut cur_g: Option<u8> = None;
    let mut cur_u: Option<u8> = None;
    let mut g_blks = [[0.0f32; EXL3_HADAMARD_DIM]; EXL3_UNIT128_MAX_BATCH];
    let mut u_blks = [[0.0f32; EXL3_HADAMARD_DIM]; EXL3_UNIT128_MAX_BATCH];

    for rel_u in 0..range_units {
        let u = u_start + rel_u;
        let gi = gate_unit_su_idx[u];
        if cur_g != Some(gi) {
            if gate_su_blocks.is_empty() {
                for m in 0..m_batch {
                    scratch.x_rot_gate[m * hidden_dim..(m + 1) * hidden_dim]
                        .copy_from_slice(x_signed_fwht_batch[m]);
                }
            } else {
                let start = (gi as usize) * n_blocks_in;
                let end = start + n_blocks_in;
                if end > gate_su_blocks.len() {
                    return Err(format!(
                        "exl3_unit128_expert_batch_unit_range_into gate su_block idx {gi} out of bounds {}",
                        gate_su_blocks.len()
                    ));
                }
                let blk = &gate_su_blocks[start..end];
                for m in 0..m_batch {
                    scale_blocks128_into(
                        x_signed_fwht_batch[m],
                        blk,
                        &mut scratch.x_rot_gate[m * hidden_dim..(m + 1) * hidden_dim],
                    )?;
                }
            }
            cur_g = Some(gi);
        }
        let ui = up_unit_su_idx[u];
        if cur_u != Some(ui) {
            if up_su_blocks.is_empty() {
                for m in 0..m_batch {
                    scratch.x_rot_up[m * hidden_dim..(m + 1) * hidden_dim]
                        .copy_from_slice(x_signed_fwht_batch[m]);
                }
            } else {
                let start = (ui as usize) * n_blocks_in;
                let end = start + n_blocks_in;
                if end > up_su_blocks.len() {
                    return Err(format!(
                        "exl3_unit128_expert_batch_unit_range_into up su_block idx {ui} out of bounds {}",
                        up_su_blocks.len()
                    ));
                }
                let blk = &up_su_blocks[start..end];
                for m in 0..m_batch {
                    scale_blocks128_into(
                        x_signed_fwht_batch[m],
                        blk,
                        &mut scratch.x_rot_up[m * hidden_dim..(m + 1) * hidden_dim],
                    )?;
                }
            }
            cur_u = Some(ui);
        }

        let mut xg_refs: [&[f32]; EXL3_UNIT128_MAX_BATCH] = [&[]; EXL3_UNIT128_MAX_BATCH];
        let mut xu_refs: [&[f32]; EXL3_UNIT128_MAX_BATCH] = [&[]; EXL3_UNIT128_MAX_BATCH];
        for m in 0..m_batch {
            xg_refs[m] = &scratch.x_rot_gate[m * hidden_dim..(m + 1) * hidden_dim];
            xu_refs[m] = &scratch.x_rot_up[m * hidden_dim..(m + 1) * hidden_dim];
        }
        let next_after_gate = next_unit_ptr_checked(Some(up_units[u]), gate_units[u].bits);
        let next_after_up = if rel_u + 1 < range_units {
            next_unit_ptr_checked(Some(gate_units[u + 1]), up_units[u].bits)
        } else {
            next_unit_ptr_checked(Some(down_units[u_start]), up_units[u].bits)
        };
        {
            let mut g_out_refs: [&mut [f32]; EXL3_UNIT128_MAX_BATCH] = Default::default();
            let mut rem: &mut [[f32; EXL3_HADAMARD_DIM]] = &mut g_blks[..m_batch];
            for m in 0..m_batch {
                let (head, tail) = rem.split_at_mut(1);
                g_out_refs[m] = &mut head[0][..];
                rem = tail;
            }
            exl3_unit128_out_major_batch_unit_with_hint_into(
                gate_units[u],
                hidden_dim,
                &xg_refs[..m_batch],
                &mut g_out_refs[..m_batch],
                next_after_gate,
                hint,
                allow_i16,
            )?;
        }
        {
            let mut u_out_refs: [&mut [f32]; EXL3_UNIT128_MAX_BATCH] = Default::default();
            let mut rem: &mut [[f32; EXL3_HADAMARD_DIM]] = &mut u_blks[..m_batch];
            for m in 0..m_batch {
                let (head, tail) = rem.split_at_mut(1);
                u_out_refs[m] = &mut head[0][..];
                rem = tail;
            }
            exl3_unit128_out_major_batch_unit_with_hint_into(
                up_units[u],
                hidden_dim,
                &xu_refs[..m_batch],
                &mut u_out_refs[..m_batch],
                next_after_up,
                hint,
                allow_i16,
            )?;
        }
        let sv_base = u * EXL3_HADAMARD_DIM;
        let rel_base = rel_u * EXL3_HADAMARD_DIM;
        for m in 0..m_batch {
            fwht128_inplace(&mut g_blks[m])?;
            fwht128_inplace(&mut u_blks[m])?;
            let act_m =
                &mut scratch.act[m * range_inter + rel_base..m * range_inter + rel_base + EXL3_HADAMARD_DIM];
            for i in 0..EXL3_HADAMARD_DIM {
                let g = g_blks[m][i] * svh_gate[sv_base + i];
                let up = u_blks[m][i] * svh_up[sv_base + i];
                act_m[i] = silu_f32(g) * up;
            }
        }
    }

    for m in 0..m_batch {
        apply_suh_fwht128(
            &scratch.act[m * range_inter..(m + 1) * range_inter],
            suh_range,
            &mut scratch.down_rot[m * range_inter..(m + 1) * range_inter],
        )?;
    }

    if !apply_epilogue {
        if !accumulate {
            for out in out_batch.iter_mut() {
                out.fill(0.0);
            }
        }
        let mut dr_u_refs: [&[f32]; EXL3_UNIT128_MAX_BATCH] = [&[]; EXL3_UNIT128_MAX_BATCH];
        for rel_u in 0..range_units {
            let u = u_start + rel_u;
            let u_off = rel_u * EXL3_HADAMARD_DIM;
            for m in 0..m_batch {
                dr_u_refs[m] = &scratch.down_rot
                    [m * range_inter + u_off..m * range_inter + u_off + EXL3_HADAMARD_DIM];
            }
            let next_after_down = if rel_u + 1 < range_units {
                next_unit_ptr_checked(Some(down_units[u + 1]), down_units[u].bits)
            } else {
                core::ptr::null()
            };
            exl3_unit128_in_major_batch_unit_add_with_hint_into(
                down_units[u],
                hidden_dim,
                &dr_u_refs[..m_batch],
                &mut out_batch[..m_batch],
                next_after_down,
                hint,
                allow_i16,
            )?;
        }
        return Ok(());
    }

    scratch.down_z[..need_h].fill(0.0);
    {
        let mut dz_refs: [&mut [f32]; EXL3_UNIT128_MAX_BATCH] = Default::default();
        let mut rem = &mut scratch.down_z[..need_h];
        for m in 0..m_batch {
            let (head, tail) = rem.split_at_mut(hidden_dim);
            dz_refs[m] = head;
            rem = tail;
        }
        let mut dr_u_refs: [&[f32]; EXL3_UNIT128_MAX_BATCH] = [&[]; EXL3_UNIT128_MAX_BATCH];
        for rel_u in 0..range_units {
            let u = u_start + rel_u;
            let u_off = rel_u * EXL3_HADAMARD_DIM;
            for m in 0..m_batch {
                dr_u_refs[m] = &scratch.down_rot
                    [m * range_inter + u_off..m * range_inter + u_off + EXL3_HADAMARD_DIM];
            }
            let next_after_down = if rel_u + 1 < range_units {
                next_unit_ptr_checked(Some(down_units[u + 1]), down_units[u].bits)
            } else {
                core::ptr::null()
            };
            exl3_unit128_in_major_batch_unit_add_with_hint_into(
                down_units[u],
                hidden_dim,
                &dr_u_refs[..m_batch],
                &mut dz_refs[..m_batch],
                next_after_down,
                hint,
                allow_i16,
            )?;
        }
    }

    for m in 0..m_batch {
        let z = &mut scratch.down_z[m * hidden_dim..(m + 1) * hidden_dim];
        fwht128_inplace(z)?;
        apply_down_epilogue_weighted_core(
            z,
            sv_block_down,
            signs_out_raw_i8,
            1.0f32,
            out_batch[m],
            accumulate,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_unit128_expert_batch_unit_range_raw_z_into(
    gate_units: &[Exlr8UnitSlice<'_>],
    up_units: &[Exlr8UnitSlice<'_>],
    down_units: &[Exlr8UnitSlice<'_>],
    u_start: usize,
    u_end: usize,
    x_signed_fwht_batch: &[&[f32]],
    gate_su_blocks: &[f32],
    gate_unit_su_idx: &[u8],
    up_su_blocks: &[f32],
    up_unit_su_idx: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    suh_down: &[f32],
    hidden_dim: usize,
    inter_dim: usize,
    scratch: &mut Unit128BatchScratch,
    out_z_batch: &mut [&mut [f32]],
    accumulate: bool,
    hint: Exlr8PrefetchHint,
) -> Result<(), String> {
    exl3_unit128_expert_batch_unit_range_core_into(
        gate_units,
        up_units,
        down_units,
        u_start,
        u_end,
        x_signed_fwht_batch,
        gate_su_blocks,
        gate_unit_su_idx,
        up_su_blocks,
        up_unit_su_idx,
        svh_gate,
        svh_up,
        suh_down,
        &[],
        &[],
        hidden_dim,
        inter_dim,
        scratch,
        out_z_batch,
        accumulate,
        hint,
        true,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_unit128_expert_batch_unit_range_with_hint_into(
    gate_units: &[Exlr8UnitSlice<'_>],
    up_units: &[Exlr8UnitSlice<'_>],
    down_units: &[Exlr8UnitSlice<'_>],
    u_start: usize,
    u_end: usize,
    x_signed_fwht_batch: &[&[f32]],
    gate_su_blocks: &[f32],
    gate_unit_su_idx: &[u8],
    up_su_blocks: &[f32],
    up_unit_su_idx: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    suh_down: &[f32],
    sv_block_down: &[f32],
    signs_out_raw_i8: &[u8],
    hidden_dim: usize,
    inter_dim: usize,
    scratch: &mut Unit128BatchScratch,
    out_batch: &mut [&mut [f32]],
    accumulate: bool,
    hint: Exlr8PrefetchHint,
) -> Result<(), String> {
    exl3_unit128_expert_batch_unit_range_core_into(
        gate_units,
        up_units,
        down_units,
        u_start,
        u_end,
        x_signed_fwht_batch,
        gate_su_blocks,
        gate_unit_su_idx,
        up_su_blocks,
        up_unit_su_idx,
        svh_gate,
        svh_up,
        suh_down,
        sv_block_down,
        signs_out_raw_i8,
        hidden_dim,
        inter_dim,
        scratch,
        out_batch,
        accumulate,
        hint,
        true,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_unit128_expert_batch_unit_range_into(
    gate_units: &[Exlr8UnitSlice<'_>],
    up_units: &[Exlr8UnitSlice<'_>],
    down_units: &[Exlr8UnitSlice<'_>],
    u_start: usize,
    u_end: usize,
    x_signed_fwht_batch: &[&[f32]],
    gate_su_blocks: &[f32],
    gate_unit_su_idx: &[u8],
    up_su_blocks: &[f32],
    up_unit_su_idx: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    suh_down: &[f32],
    sv_block_down: &[f32],
    signs_out_raw_i8: &[u8],
    hidden_dim: usize,
    inter_dim: usize,
    scratch: &mut Unit128BatchScratch,
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    exl3_unit128_expert_batch_unit_range_core_into(
        gate_units,
        up_units,
        down_units,
        u_start,
        u_end,
        x_signed_fwht_batch,
        gate_su_blocks,
        gate_unit_su_idx,
        up_su_blocks,
        up_unit_su_idx,
        svh_gate,
        svh_up,
        suh_down,
        sv_block_down,
        signs_out_raw_i8,
        hidden_dim,
        inter_dim,
        scratch,
        out_batch,
        false,
        Exlr8PrefetchHint::T0Burst,
        false,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_unit128_expert_batch_into(
    gate_units: &[Exlr8UnitSlice<'_>],
    up_units: &[Exlr8UnitSlice<'_>],
    down_units: &[Exlr8UnitSlice<'_>],
    x_signed_fwht_batch: &[&[f32]],
    gate_su_blocks: &[f32],
    gate_unit_su_idx: &[u8],
    up_su_blocks: &[f32],
    up_unit_su_idx: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    suh_down: &[f32],
    sv_block_down: &[f32],
    signs_out_raw_i8: &[u8],
    hidden_dim: usize,
    inter_dim: usize,
    scratch: &mut Unit128BatchScratch,
    out_batch: &mut [&mut [f32]],
) -> Result<(), String> {
    if inter_dim == 0 || inter_dim % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_unit128_expert_batch_into shape mismatch hidden={hidden_dim} inter={inter_dim}"
        ));
    }
    let n_units = inter_dim / EXL3_HADAMARD_DIM;
    exl3_unit128_expert_batch_unit_range_into(
        gate_units,
        up_units,
        down_units,
        0,
        n_units,
        x_signed_fwht_batch,
        gate_su_blocks,
        gate_unit_su_idx,
        up_su_blocks,
        up_unit_su_idx,
        svh_gate,
        svh_up,
        suh_down,
        sv_block_down,
        signs_out_raw_i8,
        hidden_dim,
        inter_dim,
        scratch,
        out_batch,
    )
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
const fn is_i16_eligible(bits: u8, codebook: TrellisCodebook) -> bool {
    matches!(
        (bits, codebook),
        (
            2 | 3 | 4,
            TrellisCodebook::Mul1E4m3 | TrellisCodebook::Pmul1x | TrellisCodebook::McgE4m3
        )
    )
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[allow(clippy::too_many_arguments)]
fn eval_out_major_unit_panel_f32_fallback(
    unit: Exlr8UnitSlice<'_>,
    host_x_signed_fwht: &[f32],
    panel_indices: &[usize],
    su_blocks: &[f32],
    hidden_dim: usize,
    x_rot_buf: &mut [f32],
    max_strip: usize,
    dst_blk: &mut [f32],
    next_unit_ptr: *const u8,
    hint: Exlr8PrefetchHint,
) -> Result<(), String> {
    let m_panel = panel_indices.len();
    let mut off = 0usize;
    while off < m_panel {
        let m_b = (m_panel - off).min(max_strip);
        for k in 0..m_b {
            let ti = panel_indices[off + k];
            let src = &host_x_signed_fwht[ti * hidden_dim..(ti + 1) * hidden_dim];
            let dst = &mut x_rot_buf[k * hidden_dim..(k + 1) * hidden_dim];
            if su_blocks.is_empty() {
                dst.copy_from_slice(src);
            } else {
                scale_blocks128_into(src, su_blocks, dst)?;
            }
        }
        let mut x_refs: [&[f32]; EXL3_UNIT128_MAX_BATCH] = [&[]; EXL3_UNIT128_MAX_BATCH];
        for k in 0..m_b {
            x_refs[k] = &x_rot_buf[k * hidden_dim..(k + 1) * hidden_dim];
        }
        let mut rem = &mut dst_blk[off * EXL3_HADAMARD_DIM..(off + m_b) * EXL3_HADAMARD_DIM];
        let mut out_refs: [&mut [f32]; EXL3_UNIT128_MAX_BATCH] = Default::default();
        for k in 0..m_b {
            let (head, tail) = rem.split_at_mut(EXL3_HADAMARD_DIM);
            out_refs[k] = head;
            rem = tail;
        }
        let next_ptr = if off + m_b == m_panel {
            next_unit_ptr
        } else {
            core::ptr::null()
        };
        exl3_unit128_out_major_batch_unit_with_hint_into(
            unit,
            hidden_dim,
            &x_refs[..m_b],
            &mut out_refs[..m_b],
            next_ptr,
            hint,
            false,
        )?;
        off += m_b;
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[allow(clippy::too_many_arguments)]
fn eval_in_major_unit_panel_f32_fallback(
    unit: Exlr8UnitSlice<'_>,
    down_rot_blk: &[f32],
    m_panel: usize,
    hidden_dim: usize,
    max_strip: usize,
    panel_dst: &mut [f32],
    next_unit_ptr: *const u8,
    hint: Exlr8PrefetchHint,
) -> Result<(), String> {
    let mut off = 0usize;
    while off < m_panel {
        let m_b = (m_panel - off).min(max_strip);
        let mut x_refs: [&[f32]; EXL3_UNIT128_MAX_BATCH] = [&[]; EXL3_UNIT128_MAX_BATCH];
        for k in 0..m_b {
            x_refs[k] =
                &down_rot_blk[(off + k) * EXL3_HADAMARD_DIM..(off + k + 1) * EXL3_HADAMARD_DIM];
        }
        let mut rem = &mut panel_dst[off * hidden_dim..(off + m_b) * hidden_dim];
        let mut out_refs: [&mut [f32]; EXL3_UNIT128_MAX_BATCH] = Default::default();
        for k in 0..m_b {
            let (head, tail) = rem.split_at_mut(hidden_dim);
            out_refs[k] = head;
            rem = tail;
        }
        let next_ptr = if off + m_b == m_panel {
            next_unit_ptr
        } else {
            core::ptr::null()
        };
        exl3_unit128_in_major_batch_unit_add_with_hint_into(
            unit,
            hidden_dim,
            &x_refs[..m_b],
            &mut out_refs[..m_b],
            next_ptr,
            hint,
            false,
        )?;
        off += m_b;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_unit128_expert_prefill_into(
    gate_units: &[Exlr8UnitSlice<'_>],
    up_units: &[Exlr8UnitSlice<'_>],
    down_units: &[Exlr8UnitSlice<'_>],
    host_x_signed_fwht: &[f32],
    token_indices: &[usize],
    gate_su_blocks: &[f32],
    gate_unit_su_idx: &[u8],
    up_su_blocks: &[f32],
    up_unit_su_idx: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    suh_down: &[f32],
    sv_block_down: &[f32],
    signs_out_raw_i8: &[u8],
    hidden_dim: usize,
    inter_dim: usize,
    batch_scratch: &mut Unit128BatchScratch,
    prefill_scratch: &mut Unit128PrefillScratch,
    dst_rows: &mut [f32],
    hint: Exlr8PrefetchHint,
) -> Result<(), String> {
    if hidden_dim == 0
        || inter_dim == 0
        || hidden_dim % EXL3_HADAMARD_DIM != 0
        || inter_dim % EXL3_HADAMARD_DIM != 0
        || svh_gate.len() != inter_dim
        || svh_up.len() != inter_dim
        || suh_down.len() != inter_dim
    {
        return Err(format!(
            "exl3_unit128_expert_prefill_into shape mismatch hidden={hidden_dim} inter={inter_dim}"
        ));
    }
    let n_units = inter_dim / EXL3_HADAMARD_DIM;
    let n_blocks_in = hidden_dim / EXL3_HADAMARD_DIM;
    if gate_units.len() != n_units
        || up_units.len() != n_units
        || down_units.len() != n_units
        || gate_unit_su_idx.len() != n_units
        || up_unit_su_idx.len() != n_units
    {
        return Err(format!(
            "exl3_unit128_expert_prefill_into unit len mismatch exp={n_units}"
        ));
    }
    if !sv_block_down.is_empty() && sv_block_down.len() != n_blocks_in {
        return Err(format!(
            "exl3_unit128_expert_prefill_into sv_block_down len {} != {n_blocks_in}",
            sv_block_down.len()
        ));
    }
    if !signs_out_raw_i8.is_empty() && signs_out_raw_i8.len() != hidden_dim {
        return Err(format!(
            "exl3_unit128_expert_prefill_into signs_out len {} != {hidden_dim}",
            signs_out_raw_i8.len()
        ));
    }
    let m_total = token_indices.len();
    let need_dst = m_total
        .checked_mul(hidden_dim)
        .ok_or_else(|| "exl3_unit128_expert_prefill_into dst len overflow".to_string())?;
    if dst_rows.len() < need_dst {
        return Err(format!(
            "exl3_unit128_expert_prefill_into dst_rows len {} < {need_dst}",
            dst_rows.len()
        ));
    }
    for (k, &ti) in token_indices.iter().enumerate() {
        let end = ti
            .checked_add(1)
            .and_then(|v| v.checked_mul(hidden_dim))
            .ok_or_else(|| format!("exl3_unit128_expert_prefill_into token_indices[{k}] overflow"))?;
        if end > host_x_signed_fwht.len() {
            return Err(format!(
                "exl3_unit128_expert_prefill_into token_indices[{k}]={ti} out of bounds for host_x len {}",
                host_x_signed_fwht.len()
            ));
        }
    }
    let p_cap = prefill_scratch.max_panel;
    let max_subblks_in = hidden_dim / 32;
    if p_cap < EXL3_UNIT128_MAX_BATCH
        || prefill_scratch.hidden_dim < hidden_dim
        || prefill_scratch.x_gate_i16.len() < p_cap.saturating_mul(hidden_dim)
        || prefill_scratch.x_up_i16.len() < p_cap.saturating_mul(hidden_dim)
        || prefill_scratch.x_gate_scales.len() < max_subblks_in.saturating_mul(p_cap)
        || prefill_scratch.x_up_scales.len() < max_subblks_in.saturating_mul(p_cap)
        || prefill_scratch.g_blk.len() < p_cap.saturating_mul(EXL3_HADAMARD_DIM)
        || prefill_scratch.u_blk.len() < p_cap.saturating_mul(EXL3_HADAMARD_DIM)
        || prefill_scratch.down_i16.len() < p_cap.saturating_mul(EXL3_HADAMARD_DIM)
        || prefill_scratch.down_scales.len() < 4usize.saturating_mul(p_cap)
    {
        return Err(format!(
            "exl3_unit128_expert_prefill_into prefill_scratch too small for hidden={hidden_dim} max_panel={p_cap}"
        ));
    }
    let max_b_scratch = (batch_scratch.x_rot_gate.len() / hidden_dim)
        .min(batch_scratch.x_rot_up.len() / hidden_dim)
        .min(batch_scratch.down_z.len() / hidden_dim)
        .min(batch_scratch.act.len() / inter_dim)
        .min(batch_scratch.down_rot.len() / inter_dim)
        .min(EXL3_UNIT128_MAX_BATCH);
    if max_b_scratch == 0 {
        return Err(format!(
            "exl3_unit128_expert_prefill_into batch_scratch too small for hidden={hidden_dim} inter={inter_dim}"
        ));
    }
    if m_total == 0 {
        return Ok(());
    }
    for u in 0..n_units {
        let gu = gate_units[u];
        let uu = up_units[u];
        let du = down_units[u];
        validate_trellis_matrix_shape(gu.bytes.len(), hidden_dim, EXL3_HADAMARD_DIM, gu.bits)?;
        validate_trellis_matrix_shape(uu.bytes.len(), hidden_dim, EXL3_HADAMARD_DIM, uu.bits)?;
        let d_tb = trellis_tile_bytes(du.bits)?;
        let d_exp = n_blocks_in
            .checked_mul(64)
            .and_then(|v| v.checked_mul(d_tb))
            .ok_or_else(|| "exl3_unit128_expert_prefill_into down bytes overflow".to_string())?;
        if du.bytes.len() != d_exp {
            return Err(format!(
                "exl3_unit128_expert_prefill_into down[{u}] bytes {} != expected {d_exp}",
                du.bytes.len()
            ));
        }
        if !gate_su_blocks.is_empty() {
            let end = (gate_unit_su_idx[u] as usize + 1) * n_blocks_in;
            if end > gate_su_blocks.len() {
                return Err(format!(
                    "exl3_unit128_expert_prefill_into gate su_block idx {} out of bounds {}",
                    gate_unit_su_idx[u],
                    gate_su_blocks.len()
                ));
            }
        }
        if !up_su_blocks.is_empty() {
            let end = (up_unit_su_idx[u] as usize + 1) * n_blocks_in;
            if end > up_su_blocks.len() {
                return Err(format!(
                    "exl3_unit128_expert_prefill_into up su_block idx {} out of bounds {}",
                    up_unit_su_idx[u],
                    up_su_blocks.len()
                ));
            }
        }
    }

    let mut panel_start = 0usize;
    while panel_start < m_total {
        let p_len = (m_total - panel_start).min(p_cap);
        let panel_indices = &token_indices[panel_start..panel_start + p_len];
        let panel_dst =
            &mut dst_rows[panel_start * hidden_dim..(panel_start + p_len) * hidden_dim];
        let use_avx512_panel = has_exl3_avx512() && p_len >= EXL3_I16_MIN_BATCH;
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if use_avx512_panel {
            panel_dst.fill(0.0);
            let mut cur_g_i16: Option<(u8, bool)> = None;
            let mut cur_u_i16: Option<(u8, bool)> = None;
            for u in 0..n_units {
                let gu = gate_units[u];
                let uu = up_units[u];
                let du = down_units[u];
                let next_after_gate = next_unit_ptr_checked(Some(uu), gu.bits);
                let next_after_up = next_unit_ptr_checked(Some(du), uu.bits);
                let next_after_down = if u + 1 < n_units {
                    next_unit_ptr_checked(Some(gate_units[u + 1]), du.bits)
                } else {
                    core::ptr::null()
                };
                let gi = gate_unit_su_idx[u];
                let g_scales: &[f32] = if gate_su_blocks.is_empty() {
                    &[]
                } else {
                    let start = (gi as usize) * n_blocks_in;
                    &gate_su_blocks[start..start + n_blocks_in]
                };
                if is_i16_eligible(gu.bits, gu.codebook) {
                    let g_k4 = gu.bits == 4;
                    if cur_g_i16 != Some((gi, g_k4)) {
                        // SAFETY: has_exl3_avx512 verified AVX-512 support; host_x, panel_indices, g_scales, and prefill_scratch buffers validated above.
                        unsafe {
                            avx512::scale_and_quantize_x_subblk_major_i16_avx512(
                                host_x_signed_fwht,
                                panel_indices,
                                g_scales,
                                hidden_dim,
                                g_k4,
                                prefill_scratch.x_gate_i16.as_mut_ptr(),
                                prefill_scratch.x_gate_scales.as_mut_ptr(),
                            );
                        }
                        cur_g_i16 = Some((gi, g_k4));
                    }
                    // SAFETY: has_exl3_avx512 verified AVX-512F/BW/VNNI support; gu.bytes, next_after_gate, x_gate_i16, x_gate_scales, and g_blk validated above.
                    let handled = unsafe {
                        avx512::trellis_out_major_unit128_panel_i16_avx512(
                            gu.bytes,
                            n_blocks_in,
                            gu.bits,
                            gu.codebook,
                            prefill_scratch.x_gate_i16.as_ptr(),
                            prefill_scratch.x_gate_scales.as_ptr(),
                            p_len,
                            prefill_scratch.g_blk.as_mut_ptr(),
                            next_after_gate,
                            hint,
                        )
                    };
                    if !handled {
                        eval_out_major_unit_panel_f32_fallback(
                            gu,
                            host_x_signed_fwht,
                            panel_indices,
                            g_scales,
                            hidden_dim,
                            &mut batch_scratch.x_rot_gate,
                            max_b_scratch,
                            &mut prefill_scratch.g_blk,
                            next_after_gate,
                            hint,
                        )?;
                    }
                } else {
                    eval_out_major_unit_panel_f32_fallback(
                        gu,
                        host_x_signed_fwht,
                        panel_indices,
                        g_scales,
                        hidden_dim,
                        &mut batch_scratch.x_rot_gate,
                        max_b_scratch,
                        &mut prefill_scratch.g_blk,
                        next_after_gate,
                        hint,
                    )?;
                }

                let ui = up_unit_su_idx[u];
                let u_scales: &[f32] = if up_su_blocks.is_empty() {
                    &[]
                } else {
                    let start = (ui as usize) * n_blocks_in;
                    &up_su_blocks[start..start + n_blocks_in]
                };
                if is_i16_eligible(uu.bits, uu.codebook) {
                    let u_k4 = uu.bits == 4;
                    if cur_u_i16 != Some((ui, u_k4)) {
                        // SAFETY: has_exl3_avx512 verified AVX-512 support; host_x, panel_indices, u_scales, and prefill_scratch buffers validated above.
                        unsafe {
                            avx512::scale_and_quantize_x_subblk_major_i16_avx512(
                                host_x_signed_fwht,
                                panel_indices,
                                u_scales,
                                hidden_dim,
                                u_k4,
                                prefill_scratch.x_up_i16.as_mut_ptr(),
                                prefill_scratch.x_up_scales.as_mut_ptr(),
                            );
                        }
                        cur_u_i16 = Some((ui, u_k4));
                    }
                    // SAFETY: has_exl3_avx512 verified AVX-512F/BW/VNNI support; uu.bytes, next_after_up, x_up_i16, x_up_scales, and u_blk validated above.
                    let handled = unsafe {
                        avx512::trellis_out_major_unit128_panel_i16_avx512(
                            uu.bytes,
                            n_blocks_in,
                            uu.bits,
                            uu.codebook,
                            prefill_scratch.x_up_i16.as_ptr(),
                            prefill_scratch.x_up_scales.as_ptr(),
                            p_len,
                            prefill_scratch.u_blk.as_mut_ptr(),
                            next_after_up,
                            hint,
                        )
                    };
                    if !handled {
                        eval_out_major_unit_panel_f32_fallback(
                            uu,
                            host_x_signed_fwht,
                            panel_indices,
                            u_scales,
                            hidden_dim,
                            &mut batch_scratch.x_rot_up,
                            max_b_scratch,
                            &mut prefill_scratch.u_blk,
                            next_after_up,
                            hint,
                        )?;
                    }
                } else {
                    eval_out_major_unit_panel_f32_fallback(
                        uu,
                        host_x_signed_fwht,
                        panel_indices,
                        u_scales,
                        hidden_dim,
                        &mut batch_scratch.x_rot_up,
                        max_b_scratch,
                        &mut prefill_scratch.u_blk,
                        next_after_up,
                        hint,
                    )?;
                }

                let u_off = u * EXL3_HADAMARD_DIM;
                let sv_g = &svh_gate[u_off..u_off + EXL3_HADAMARD_DIM];
                let sv_u = &svh_up[u_off..u_off + EXL3_HADAMARD_DIM];
                let su_d = &suh_down[u_off..u_off + EXL3_HADAMARD_DIM];
                for m in 0..p_len {
                    let g_row = &mut prefill_scratch.g_blk
                        [m * EXL3_HADAMARD_DIM..(m + 1) * EXL3_HADAMARD_DIM];
                    let u_row = &mut prefill_scratch.u_blk
                        [m * EXL3_HADAMARD_DIM..(m + 1) * EXL3_HADAMARD_DIM];
                    fwht128_inplace(g_row)?;
                    fwht128_inplace(u_row)?;
                    for i in 0..EXL3_HADAMARD_DIM {
                        let g = g_row[i] * sv_g[i];
                        let up = u_row[i] * sv_u[i];
                        g_row[i] = (silu_f32(g) * up) * su_d[i];
                    }
                    fwht128_inplace(g_row)?;
                }

                if is_i16_eligible(du.bits, du.codebook) {
                    let d_k4 = du.bits == 4;
                    // SAFETY: has_exl3_avx512 verified AVX-512 support; g_blk, down_i16, and down_scales validated above for p_len tokens.
                    unsafe {
                        avx512::quantize_down128_subblk_major_i16_avx512(
                            prefill_scratch.g_blk.as_ptr(),
                            p_len,
                            d_k4,
                            prefill_scratch.down_i16.as_mut_ptr(),
                            prefill_scratch.down_scales.as_mut_ptr(),
                        );
                    }
                    // SAFETY: has_exl3_avx512 verified AVX-512F/BW/VNNI support; du.bytes, next_after_down, down_i16, down_scales, and panel_dst validated above.
                    let handled = unsafe {
                        avx512::trellis_in_major_unit128_panel_i16_avx512(
                            du.bytes,
                            n_blocks_in,
                            du.bits,
                            du.codebook,
                            prefill_scratch.down_i16.as_ptr(),
                            prefill_scratch.down_scales.as_ptr(),
                            p_len,
                            panel_dst.as_mut_ptr(),
                            hidden_dim,
                            next_after_down,
                            hint,
                        )
                    };
                    if !handled {
                        eval_in_major_unit_panel_f32_fallback(
                            du,
                            &prefill_scratch.g_blk,
                            p_len,
                            hidden_dim,
                            max_b_scratch,
                            panel_dst,
                            next_after_down,
                            hint,
                        )?;
                    }
                } else {
                    eval_in_major_unit_panel_f32_fallback(
                        du,
                        &prefill_scratch.g_blk,
                        p_len,
                        hidden_dim,
                        max_b_scratch,
                        panel_dst,
                        next_after_down,
                        hint,
                    )?;
                }
            }
            for m in 0..p_len {
                apply_expert_down_epilogue_inplace(
                    &mut panel_dst[m * hidden_dim..(m + 1) * hidden_dim],
                    sv_block_down,
                    signs_out_raw_i8,
                )?;
            }
            panel_start += p_len;
            continue;
        }
        let _ = use_avx512_panel;

        let mut off = 0usize;
        while off < p_len {
            let m_b = (p_len - off).min(max_b_scratch);
            let mut x_refs: [&[f32]; EXL3_UNIT128_MAX_BATCH] = [&[]; EXL3_UNIT128_MAX_BATCH];
            for k in 0..m_b {
                let ti = panel_indices[off + k];
                x_refs[k] = &host_x_signed_fwht[ti * hidden_dim..(ti + 1) * hidden_dim];
            }
            let mut rem = &mut panel_dst[off * hidden_dim..(off + m_b) * hidden_dim];
            let mut out_refs: [&mut [f32]; EXL3_UNIT128_MAX_BATCH] = Default::default();
            for k in 0..m_b {
                let (head, tail) = rem.split_at_mut(hidden_dim);
                out_refs[k] = head;
                rem = tail;
            }
            exl3_unit128_expert_batch_unit_range_with_hint_into(
                gate_units,
                up_units,
                down_units,
                0,
                n_units,
                &x_refs[..m_b],
                gate_su_blocks,
                gate_unit_su_idx,
                up_su_blocks,
                up_unit_su_idx,
                svh_gate,
                svh_up,
                suh_down,
                sv_block_down,
                signs_out_raw_i8,
                hidden_dim,
                inter_dim,
                batch_scratch,
                &mut out_refs[..m_b],
                false,
                hint,
            )?;
            off += m_b;
        }
        panel_start += p_len;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_unit128_down_proj_into(
    down_units: &[Exlr8UnitSlice<'_>],
    suh_down: &[f32],
    sv_block_down: &[f32],
    signs_out: &[i8],
    k: usize,
    n: usize,
    act: &[f32],
    act_rot_scratch: &mut [f32],
    z_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k == 0
        || n == 0
        || k % EXL3_HADAMARD_DIM != 0
        || n % EXL3_HADAMARD_DIM != 0
        || act.len() != k
        || suh_down.len() != k
        || act_rot_scratch.len() < k
        || z_scratch.len() < n
        || out.len() != n
    {
        return Err(format!(
            "exl3_unit128_down_proj_into shape mismatch k={k} n={n}"
        ));
    }
    let n_blocks = n / EXL3_HADAMARD_DIM;
    if !sv_block_down.is_empty() && sv_block_down.len() != n_blocks {
        return Err(format!(
            "exl3_unit128_down_proj_into sv_block_down len {} != {n_blocks}",
            sv_block_down.len()
        ));
    }
    if !signs_out.is_empty() && signs_out.len() != n {
        return Err(format!(
            "exl3_unit128_down_proj_into signs_out len {} != {n}",
            signs_out.len()
        ));
    }
    let ar = &mut act_rot_scratch[..k];
    let z = &mut z_scratch[..n];
    apply_suh_fwht128(act, suh_down, ar)?;
    exl3_unit128_matvec_raw_into(Exlr8UnitLayout::InMajor, down_units, k, n, ar, z)?;
    fwht128_inplace(z)?;
    for b in 0..n_blocks {
        let sv = if sv_block_down.is_empty() {
            1.0f32
        } else {
            sv_block_down[b]
        };
        let base = b * EXL3_HADAMARD_DIM;
        if signs_out.is_empty() {
            for i in 0..EXL3_HADAMARD_DIM {
                out[base + i] = z[base + i] * sv;
            }
        } else {
            for i in 0..EXL3_HADAMARD_DIM {
                out[base + i] = z[base + i] * sv * (signs_out[base + i] as f32);
            }
        }
    }
    Ok(())
}

pub fn exl3_linear_forward_raw(
    trellis: &[u8],
    suh: &[f32],
    svh: &[f32],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_linear_forward_raw requires k={k} and n={n} divisible by {EXL3_HADAMARD_DIM}"
        ));
    }
    let mut x_rot = vec![0.0f32; k];
    let mut z = vec![0.0f32; n];
    apply_suh_fwht128(x, suh, &mut x_rot)?;
    exl3_trellis_matvec_raw(trellis, k, n, bits, codebook, &x_rot, &mut z)?;
    apply_fwht128_svh(&z, svh, out)
}

pub fn exl3_linear_forward_swizzled(
    swizzled: &[u8],
    suh: &[f32],
    svh: &[f32],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "exl3_linear_forward_swizzled requires k={k} and n={n} divisible by {EXL3_HADAMARD_DIM}"
        ));
    }
    let mut x_rot = vec![0.0f32; k];
    let mut z = vec![0.0f32; n];
    apply_suh_fwht128(x, suh, &mut x_rot)?;
    exl3_trellis_matvec_swizzled(swizzled, k, n, bits, codebook, &x_rot, &mut z)?;
    apply_fwht128_svh(&z, svh, out)
}

pub fn exl3_fused_gate_up_silu_from_xrot_swizzled(
    gate_swizzled: &[u8],
    up_swizzled: &[u8],
    svh_gate: &[f32],
    svh_up: &[f32],
    k: usize,
    n: usize,
    gate_bits: u8,
    up_bits: u8,
    codebook: TrellisCodebook,
    x_rot: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if k % EXL3_HADAMARD_DIM != 0 || n % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "fused gate+up requires k={k} and n={n} divisible by {EXL3_HADAMARD_DIM}"
        ));
    }
    let (k_tiles, n_tiles, gate_tb) =
        validate_trellis_matrix_shape(gate_swizzled.len(), k, n, gate_bits)?;
    let (_, _, up_tb) = validate_trellis_matrix_shape(up_swizzled.len(), k, n, up_bits)?;
    if x_rot.len() != k || svh_gate.len() != n || svh_up.len() != n || out.len() != n {
        return Err(format!(
            "fused gate+up slice mismatch x_rot={} svh_g={} svh_u={} out={} (k={k}, n={n})",
            x_rot.len(),
            svh_gate.len(),
            svh_up.len(),
            out.len()
        ));
    }
    let n_had_blocks = n / EXL3_HADAMARD_DIM;
    let xs = [x_rot];
    let mut g_blk = [0.0f32; EXL3_HADAMARD_DIM];
    let mut u_blk = [0.0f32; EXL3_HADAMARD_DIM];
    for hblk in 0..n_had_blocks {
        for half in 0..2 {
            let band = hblk * 2 + half;
            let dst_off = half * 64;
            let (g_bytes, g_nt) =
                swizzled_band_slice(gate_swizzled, k_tiles, n_tiles, gate_tb, band)?;
            let (u_bytes, u_nt) =
                swizzled_band_slice(up_swizzled, k_tiles, n_tiles, up_tb, band)?;
            if g_nt != EXL3_SWIZZLE_TILES_PER_BAND || u_nt != EXL3_SWIZZLE_TILES_PER_BAND {
                return Err(format!(
                    "fused gate+up band {band} partial tiles g_nt={g_nt} u_nt={u_nt}"
                ));
            }
            let g_slice = &mut g_blk[dst_off..dst_off + g_nt * 16];
            let u_slice = &mut u_blk[dst_off..dst_off + u_nt * 16];
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if has_exl3_avx512() {
                let mut g_refs = [g_slice];
                let mut u_refs = [u_slice];
                // SAFETY: has_exl3_avx512 verified AVX-512 support; band slices and x_rot validated above.
                unsafe {
                    avx512::trellis_band_matmul_swizzled_avx512(
                        g_bytes,
                        k_tiles,
                        g_nt,
                        gate_tb,
                        gate_bits,
                        codebook,
                        &xs,
                        &mut g_refs,
                    );
                    avx512::trellis_band_matmul_swizzled_avx512(
                        u_bytes,
                        k_tiles,
                        u_nt,
                        up_tb,
                        up_bits,
                        codebook,
                        &xs,
                        &mut u_refs,
                    );
                }
                continue;
            }
            let mut g_refs = [g_slice];
            let mut u_refs = [u_slice];
            eval_swizzled_band_scalar(
                g_bytes,
                k_tiles,
                g_nt,
                gate_tb,
                gate_bits,
                codebook,
                &xs,
                &mut g_refs,
            );
            eval_swizzled_band_scalar(
                u_bytes,
                k_tiles,
                u_nt,
                up_tb,
                up_bits,
                codebook,
                &xs,
                &mut u_refs,
            );
        }
        fwht128_inplace(&mut g_blk)?;
        fwht128_inplace(&mut u_blk)?;
        let out_off = hblk * EXL3_HADAMARD_DIM;
        for i in 0..EXL3_HADAMARD_DIM {
            let g = g_blk[i] * svh_gate[out_off + i];
            let u = u_blk[i] * svh_up[out_off + i];
            out[out_off + i] = silu_f32(g) * u;
        }
    }
    Ok(())
}

pub fn exl3_fused_gate_up_silu_swizzled(
    gate_swizzled: &[u8],
    up_swizzled: &[u8],
    suh: &[f32],
    svh_gate: &[f32],
    svh_up: &[f32],
    k: usize,
    n: usize,
    gate_bits: u8,
    up_bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if x.len() != k || suh.len() != k {
        return Err(format!(
            "exl3_fused_gate_up_silu_swizzled x={} suh={} != k={k}",
            x.len(),
            suh.len()
        ));
    }
    let mut x_rot = vec![0.0f32; k];
    apply_suh_fwht128(x, suh, &mut x_rot)?;
    exl3_fused_gate_up_silu_from_xrot_swizzled(
        gate_swizzled,
        up_swizzled,
        svh_gate,
        svh_up,
        k,
        n,
        gate_bits,
        up_bits,
        codebook,
        &x_rot,
        out,
    )
}

pub fn int8_g64_matvec_scalar(
    qweight: &[i8],
    scales_f16: &[u16],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % INT8_G64_GROUP != 0 {
        return Err(format!(
            "int8_g64_matvec invalid shape rows={rows} cols={cols} (group={INT8_G64_GROUP})"
        ));
    }
    let groups = cols / INT8_G64_GROUP;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "int8_g64 weight size overflow".to_string())?;
    let s_expected = rows
        .checked_mul(groups)
        .ok_or_else(|| "int8_g64 scales size overflow".to_string())?;
    if qweight.len() != w_expected
        || scales_f16.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "int8_g64_matvec len mismatch qweight={} scales={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            scales_f16.len(),
            x.len(),
            out.len()
        ));
    }
    for r in 0..rows {
        let mut row_acc = 0.0f32;
        let row_base = r * cols;
        let s_base = r * groups;
        for g in 0..groups {
            let s = f16_bits_to_f32(scales_f16[s_base + g]);
            let c_base = g * INT8_G64_GROUP;
            let mut g_acc = 0.0f32;
            for i in 0..INT8_G64_GROUP {
                g_acc += (qweight[row_base + c_base + i] as f32) * x[c_base + i];
            }
            row_acc += g_acc * s;
        }
        out[r] = row_acc;
    }
    Ok(())
}

pub fn int8_g64_matvec(
    qweight: &[i8],
    scales_f16: &[u16],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % INT8_G64_GROUP != 0 {
        return Err(format!(
            "int8_g64_matvec invalid shape rows={rows} cols={cols} (group={INT8_G64_GROUP})"
        ));
    }
    let groups = cols / INT8_G64_GROUP;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "int8_g64 weight size overflow".to_string())?;
    let s_expected = rows
        .checked_mul(groups)
        .ok_or_else(|| "int8_g64 scales size overflow".to_string())?;
    if qweight.len() != w_expected
        || scales_f16.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "int8_g64_matvec len mismatch qweight={} scales={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            scales_f16.len(),
            x.len(),
            out.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support and all slice lengths were validated above.
        unsafe { avx512::int8_g64_matvec_avx512(qweight, scales_f16, rows, cols, x, out) };
        return Ok(());
    }
    int8_g64_matvec_scalar(qweight, scales_f16, rows, cols, x, out)
}

pub fn fp8_e4m3_block128_matvec_scalar(
    qweight: &[u8],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Err(format!(
            "fp8_e4m3_block128_matvec invalid shape rows={rows} cols={cols}"
        ));
    }
    let scale_rows = rows.div_ceil(FP8_BLOCK128_DIM);
    let scale_cols = cols.div_ceil(FP8_BLOCK128_DIM);
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "fp8_e4m3 weight size overflow".to_string())?;
    let s_expected = scale_rows
        .checked_mul(scale_cols)
        .ok_or_else(|| "fp8_e4m3 scale_inv size overflow".to_string())?;
    if qweight.len() != w_expected
        || scale_inv.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "fp8_e4m3_block128_matvec len mismatch qweight={} scale_inv={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            scale_inv.len(),
            x.len(),
            out.len()
        ));
    }
    for r in 0..rows {
        let br = r / FP8_BLOCK128_DIM;
        let s_row = br * scale_cols;
        let row_off = r * cols;
        let mut row_acc = 0.0f32;
        for bc in 0..scale_cols {
            let s = scale_inv[s_row + bc];
            let c0 = bc * FP8_BLOCK128_DIM;
            let c1 = (c0 + FP8_BLOCK128_DIM).min(cols);
            let mut blk_acc = 0.0f32;
            for c in c0..c1 {
                blk_acc += E4M3_TO_F32[qweight[row_off + c] as usize] * x[c];
            }
            row_acc += blk_acc * s;
        }
        out[r] = row_acc;
    }
    Ok(())
}

pub fn fp8_e4m3_block128_matvec(
    qweight: &[u8],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Err(format!(
            "fp8_e4m3_block128_matvec invalid shape rows={rows} cols={cols}"
        ));
    }
    let scale_rows = rows.div_ceil(FP8_BLOCK128_DIM);
    let scale_cols = cols.div_ceil(FP8_BLOCK128_DIM);
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "fp8_e4m3 weight size overflow".to_string())?;
    let s_expected = scale_rows
        .checked_mul(scale_cols)
        .ok_or_else(|| "fp8_e4m3 scale_inv size overflow".to_string())?;
    if qweight.len() != w_expected
        || scale_inv.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "fp8_e4m3_block128_matvec len mismatch qweight={} scale_inv={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            scale_inv.len(),
            x.len(),
            out.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support and all slice lengths were validated above.
        unsafe { avx512::fp8_e4m3_block128_matvec_avx512(qweight, scale_inv, rows, cols, x, out) };
        return Ok(());
    }
    fp8_e4m3_block128_matvec_scalar(qweight, scale_inv, rows, cols, x, out)
}

pub fn mxfp8_matvec_scalar(
    qweight: &[u8],
    e8m0: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % MXFP8_GROUP_SIZE != 0 {
        return Err(format!(
            "mxfp8_matvec invalid shape rows={rows} cols={cols} (group={MXFP8_GROUP_SIZE})"
        ));
    }
    let groups = cols / MXFP8_GROUP_SIZE;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "mxfp8 weight size overflow".to_string())?;
    let s_expected = rows
        .checked_mul(groups)
        .ok_or_else(|| "mxfp8 e8m0 size overflow".to_string())?;
    if qweight.len() != w_expected
        || e8m0.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "mxfp8_matvec len mismatch qweight={} e8m0={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            e8m0.len(),
            x.len(),
            out.len()
        ));
    }
    for r in 0..rows {
        let row_off = r * cols;
        let s_row = r * groups;
        let mut row_acc = 0.0f32;
        for g in 0..groups {
            let s = E8M0_TO_F32[e8m0[s_row + g] as usize];
            let c_base = g * MXFP8_GROUP_SIZE;
            let mut g_acc = 0.0f32;
            for i in 0..MXFP8_GROUP_SIZE {
                g_acc += E4M3_TO_F32[qweight[row_off + c_base + i] as usize] * x[c_base + i];
            }
            row_acc += g_acc * s;
        }
        out[r] = row_acc;
    }
    Ok(())
}

pub fn mxfp8_matvec(
    qweight: &[u8],
    e8m0: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % MXFP8_GROUP_SIZE != 0 {
        return Err(format!(
            "mxfp8_matvec invalid shape rows={rows} cols={cols} (group={MXFP8_GROUP_SIZE})"
        ));
    }
    let groups = cols / MXFP8_GROUP_SIZE;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "mxfp8 weight size overflow".to_string())?;
    let s_expected = rows
        .checked_mul(groups)
        .ok_or_else(|| "mxfp8 e8m0 size overflow".to_string())?;
    if qweight.len() != w_expected
        || e8m0.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "mxfp8_matvec len mismatch qweight={} e8m0={} x={} out={} (rows={rows}, cols={cols})",
            qweight.len(),
            e8m0.len(),
            x.len(),
            out.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support and all slice lengths were validated above.
        unsafe { avx512::mxfp8_matvec_avx512(qweight, e8m0, rows, cols, x, out) };
        return Ok(());
    }
    mxfp8_matvec_scalar(qweight, e8m0, rows, cols, x, out)
}

pub fn int8_g64_matvec_bytes_scalar(
    weights_raw: &[u8],
    scales_raw: &[u8],
    scale_dtype: SafetensorsDtype,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % INT8_G64_GROUP != 0 {
        return Err(format!(
            "int8_g64_matvec_bytes invalid shape rows={rows} cols={cols}"
        ));
    }
    let groups = cols / INT8_G64_GROUP;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "int8_g64 weight size overflow".to_string())?;
    let s_elem = scale_dtype.elem_bytes();
    let s_expected = rows
        .checked_mul(groups)
        .and_then(|v| v.checked_mul(s_elem))
        .ok_or_else(|| "int8_g64 scales size overflow".to_string())?;
    if weights_raw.len() != w_expected
        || scales_raw.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "int8_g64_matvec_bytes len mismatch w={} s={} x={} out={} (rows={rows}, cols={cols})",
            weights_raw.len(),
            scales_raw.len(),
            x.len(),
            out.len()
        ));
    }
    let mut s_one = [0.0f32; 1];
    for r in 0..rows {
        let mut row_acc = 0.0f32;
        let row_base = r * cols;
        let s_base = r * groups;
        for g in 0..groups {
            let s = if scale_dtype == SafetensorsDtype::F16 {
                let off = (s_base + g) * 2;
                f16_bits_to_f32(u16::from_le_bytes([scales_raw[off], scales_raw[off + 1]]))
            } else {
                let off = (s_base + g) * s_elem;
                decode_safetensors_vec_f32(&scales_raw[off..off + s_elem], scale_dtype, &mut s_one)?;
                s_one[0]
            };
            let c_base = g * INT8_G64_GROUP;
            let mut g_acc = 0.0f32;
            for i in 0..INT8_G64_GROUP {
                g_acc += (weights_raw[row_base + c_base + i] as i8 as f32) * x[c_base + i];
            }
            row_acc += g_acc * s;
        }
        out[r] = row_acc;
    }
    Ok(())
}

pub fn int8_g64_matvec_bytes(
    weights_raw: &[u8],
    scales_raw: &[u8],
    scale_dtype: SafetensorsDtype,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols % INT8_G64_GROUP != 0 {
        return Err(format!(
            "int8_g64_matvec_bytes invalid shape rows={rows} cols={cols}"
        ));
    }
    let groups = cols / INT8_G64_GROUP;
    let w_expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "int8_g64 weight size overflow".to_string())?;
    let s_expected = rows
        .checked_mul(groups)
        .and_then(|v| v.checked_mul(scale_dtype.elem_bytes()))
        .ok_or_else(|| "int8_g64 scales size overflow".to_string())?;
    if weights_raw.len() != w_expected
        || scales_raw.len() != s_expected
        || x.len() != cols
        || out.len() != rows
    {
        return Err(format!(
            "int8_g64_matvec_bytes len mismatch w={} s={} x={} out={} (rows={rows}, cols={cols})",
            weights_raw.len(),
            scales_raw.len(),
            x.len(),
            out.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if scale_dtype == SafetensorsDtype::F16 && has_exl3_avx512() {
        // SAFETY: has_exl3_avx512 verified AVX-512 support and all slice lengths were validated above.
        unsafe {
            avx512::int8_g64_matvec_bytes_f16_avx512(
                weights_raw,
                scales_raw,
                rows,
                cols,
                x,
                out,
            );
        }
        return Ok(());
    }
    int8_g64_matvec_bytes_scalar(weights_raw, scales_raw, scale_dtype, rows, cols, x, out)
}

pub fn apply_lowrank_residual_bf16_into(
    x: &[f32],
    lowrank_a_bf16: &[u8],
    lowrank_b_bf16: &[u8],
    dim: usize,
    rank: usize,
    mid_scratch: &mut [f32],
    out_inout: &mut [f32],
) -> Result<(), String> {
    if dim == 0
        || rank == 0
        || x.len() != dim
        || out_inout.len() != dim
        || mid_scratch.len() < rank
    {
        return Err(format!(
            "lowrank_residual_into shape mismatch dim={dim} rank={rank} x={} out={} mid={}",
            x.len(),
            out_inout.len(),
            mid_scratch.len()
        ));
    }
    let ab_bytes = dim
        .checked_mul(rank)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "lowrank_residual byte size overflow".to_string())?;
    if lowrank_a_bf16.len() != ab_bytes || lowrank_b_bf16.len() != ab_bytes {
        return Err(format!(
            "lowrank_residual byte len a={} b={} != expected {ab_bytes}",
            lowrank_a_bf16.len(),
            lowrank_b_bf16.len()
        ));
    }
    let mid = &mut mid_scratch[..rank];
    mid.fill(0.0);
    for i in 0..dim {
        let xi = x[i];
        let row_off = i * rank * 2;
        for r in 0..rank {
            let off = row_off + r * 2;
            let a_val = f32::from_bits(
                (u16::from_le_bytes([lowrank_a_bf16[off], lowrank_a_bf16[off + 1]]) as u32) << 16,
            );
            mid[r] += xi * a_val;
        }
    }
    for r in 0..rank {
        let mr = mid[r];
        let row_off = r * dim * 2;
        for j in 0..dim {
            let off = row_off + j * 2;
            let b_val = f32::from_bits(
                (u16::from_le_bytes([lowrank_b_bf16[off], lowrank_b_bf16[off + 1]]) as u32) << 16,
            );
            out_inout[j] += mr * b_val;
        }
    }
    Ok(())
}

pub fn eval_matrix_view_cpu_into(
    view: &Glm53MatrixView<'_>,
    x: &[f32],
    x_rot_scratch: &mut [f32],
    z_scratch: &mut [f32],
    suh_scratch: &mut [f32],
    svh_or_scale_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    match *view {
        Glm53MatrixView::Trellis16x16 {
            trellis,
            suh,
            suh_dtype,
            svh,
            svh_dtype,
            codebook,
            bits,
            in_features,
            out_features,
            had_k,
            had_n,
            ..
        } => {
            if had_k != EXL3_HADAMARD_DIM || had_n != EXL3_HADAMARD_DIM {
                return Err(format!(
                    "unsupported EXL3 Hadamard dims had_k={had_k} had_n={had_n} (expected {EXL3_HADAMARD_DIM})"
                ));
            }
            if suh_scratch.len() < in_features || svh_or_scale_scratch.len() < out_features {
                return Err(format!(
                    "eval_matrix_view_cpu_into trellis scratch too small suh={} (need {in_features}) svh={} (need {out_features})",
                    suh_scratch.len(),
                    svh_or_scale_scratch.len()
                ));
            }
            let suh_f32 = &mut suh_scratch[..in_features];
            let svh_f32 = &mut svh_or_scale_scratch[..out_features];
            decode_safetensors_vec_f32(suh, suh_dtype, suh_f32)?;
            decode_safetensors_vec_f32(svh, svh_dtype, svh_f32)?;
            exl3_trellis_matvec_raw_into(
                trellis,
                suh_f32,
                svh_f32,
                in_features,
                out_features,
                bits,
                codebook,
                x,
                x_rot_scratch,
                z_scratch,
                out,
            )
        }
        Glm53MatrixView::Unit128Trellis {
            trellis,
            suh,
            suh_dtype,
            svh,
            svh_dtype,
            codebook,
            bits,
            layout,
            in_features,
            out_features,
            n_units,
            unit_bytes,
            ..
        } => {
            if suh_scratch.len() < in_features
                || svh_or_scale_scratch.len() < out_features
                || x_rot_scratch.len() < in_features
                || z_scratch.len() < out_features
                || x.len() != in_features
                || out.len() != out_features
            {
                return Err(format!(
                    "eval_matrix_view_cpu_into unit128 scratch too small in={in_features} out={out_features}"
                ));
            }
            let expected = n_units
                .checked_mul(unit_bytes)
                .ok_or_else(|| "unit128 trellis byte len overflow".to_string())?;
            if trellis.len() != expected {
                return Err(format!(
                    "eval_matrix_view_cpu_into unit128 len {} != {expected}",
                    trellis.len()
                ));
            }
            let suh_f32 = &mut suh_scratch[..in_features];
            let svh_f32 = &mut svh_or_scale_scratch[..out_features];
            let xr = &mut x_rot_scratch[..in_features];
            let z = &mut z_scratch[..out_features];
            decode_safetensors_vec_f32(suh, suh_dtype, suh_f32)?;
            decode_safetensors_vec_f32(svh, svh_dtype, svh_f32)?;
            apply_suh_fwht128(x, suh_f32, xr)?;
            match layout {
                Exlr8UnitLayout::OutMajor => {
                    for u in 0..n_units {
                        let slice = &trellis[u * unit_bytes..(u + 1) * unit_bytes];
                        let unit = Exlr8UnitSlice {
                            bytes: slice,
                            bits,
                            codebook,
                        };
                        let dst = &mut z[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM];
                        exl3_unit128_out_major_matvec_unit_into(unit, in_features, xr, dst)?;
                    }
                }
                Exlr8UnitLayout::InMajor => {
                    z.fill(0.0);
                    let empty = Exlr8UnitSlice {
                        bytes: &[],
                        bits,
                        codebook,
                    };
                    let mut chunk = [empty; 16];
                    let mut u0 = 0usize;
                    while u0 < n_units {
                        let cnt = (n_units - u0).min(16);
                        for i in 0..cnt {
                            let u = u0 + i;
                            chunk[i] = Exlr8UnitSlice {
                                bytes: &trellis[u * unit_bytes..(u + 1) * unit_bytes],
                                bits,
                                codebook,
                            };
                        }
                        let x_slice = &xr[u0 * EXL3_HADAMARD_DIM..(u0 + cnt) * EXL3_HADAMARD_DIM];
                        exl3_unit128_in_major_matvec_units_add_into(
                            &chunk[..cnt],
                            out_features,
                            x_slice,
                            z,
                        )?;
                        u0 += cnt;
                    }
                }
            }
            apply_fwht128_svh(z, svh_f32, out)
        }
        Glm53MatrixView::Int8G64 {
            weights,
            scales,
            scale_dtype,
            in_features,
            out_features,
            group_size,
            ..
        } => {
            if group_size != INT8_G64_GROUP {
                return Err(format!(
                    "unsupported Int8G64 group_size={group_size} (expected {INT8_G64_GROUP})"
                ));
            }
            int8_g64_matvec_bytes(weights, scales, scale_dtype, out_features, in_features, x, out)
        }
        Glm53MatrixView::Fp8E4m3Block128 {
            weights,
            scale_inv,
            scale_dtype,
            in_features,
            out_features,
            block_n,
            block_k,
            ..
        } => {
            if block_n != FP8_BLOCK128_DIM || block_k != FP8_BLOCK128_DIM {
                return Err(format!(
                    "unsupported Fp8 block dims ({block_n}, {block_k}) (expected {FP8_BLOCK128_DIM})"
                ));
            }
            let scale_rows = out_features.div_ceil(FP8_BLOCK128_DIM);
            let scale_cols = in_features.div_ceil(FP8_BLOCK128_DIM);
            let n_scales = scale_rows
                .checked_mul(scale_cols)
                .ok_or_else(|| "Fp8 scales count overflow".to_string())?;
            if svh_or_scale_scratch.len() < n_scales {
                return Err(format!(
                    "eval_matrix_view_cpu_into fp8 scale scratch {} < {n_scales}",
                    svh_or_scale_scratch.len()
                ));
            }
            let s_f32 = &mut svh_or_scale_scratch[..n_scales];
            decode_safetensors_vec_f32(scale_inv, scale_dtype, s_f32)?;
            fp8_e4m3_block128_matvec(weights, s_f32, out_features, in_features, x, out)
        }
        Glm53MatrixView::MxFp8 {
            weights,
            e8m0,
            in_features,
            out_features,
            group_size,
            ..
        } => {
            if group_size != MXFP8_GROUP_SIZE {
                return Err(format!(
                    "unsupported MxFp8 group_size={group_size} (expected {MXFP8_GROUP_SIZE})"
                ));
            }
            mxfp8_matvec(weights, e8m0, out_features, in_features, x, out)
        }
        Glm53MatrixView::Dense {
            data,
            dtype,
            in_features,
            out_features,
            ..
        } => {
            if x.len() != in_features || out.len() != out_features || x_rot_scratch.len() < in_features {
                return Err(format!(
                    "Dense view_into shape mismatch x={} out={} scratch={} (in={in_features}, out={out_features})",
                    x.len(),
                    out.len(),
                    x_rot_scratch.len()
                ));
            }
            let row_bytes = in_features
                .checked_mul(dtype.elem_bytes())
                .ok_or_else(|| "Dense view row_bytes overflow".to_string())?;
            let total_bytes = out_features
                .checked_mul(row_bytes)
                .ok_or_else(|| "Dense view total_bytes overflow".to_string())?;
            if data.len() != total_bytes {
                return Err(format!(
                    "Dense view byte len {} != expected {total_bytes}",
                    data.len()
                ));
            }
            let row_f32 = &mut x_rot_scratch[..in_features];
            for r in 0..out_features {
                let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
                decode_safetensors_vec_f32(row_slice, dtype, row_f32)?;
                let mut acc = 0.0f32;
                for c in 0..in_features {
                    acc += row_f32[c] * x[c];
                }
                out[r] = acc;
            }
            Ok(())
        }
    }
}

pub fn apply_lowrank_residual_bf16(
    x: &[f32],
    lowrank_a_bf16: &[u8],
    lowrank_b_bf16: &[u8],
    dim: usize,
    rank: usize,
    out_inout: &mut [f32],
) -> Result<(), String> {
    apply_lowrank_residual_bf16_scalar(x, lowrank_a_bf16, lowrank_b_bf16, dim, rank, out_inout)
}

pub fn eval_matrix_view_cpu(
    view: &Glm53MatrixView<'_>,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    match *view {
        Glm53MatrixView::Trellis16x16 {
            trellis,
            suh,
            suh_dtype,
            svh,
            svh_dtype,
            codebook,
            bits,
            in_features,
            out_features,
            had_k,
            had_n,
            ..
        } => {
            if had_k != EXL3_HADAMARD_DIM || had_n != EXL3_HADAMARD_DIM {
                return Err(format!(
                    "unsupported EXL3 Hadamard dims had_k={had_k} had_n={had_n} (expected {EXL3_HADAMARD_DIM})"
                ));
            }
            let mut suh_f32 = vec![0.0f32; in_features];
            let mut svh_f32 = vec![0.0f32; out_features];
            decode_safetensors_vec_f32(suh, suh_dtype, &mut suh_f32)?;
            decode_safetensors_vec_f32(svh, svh_dtype, &mut svh_f32)?;
            exl3_linear_forward_raw(
                trellis,
                &suh_f32,
                &svh_f32,
                in_features,
                out_features,
                bits,
                codebook,
                x,
                out,
            )
        }
        Glm53MatrixView::Unit128Trellis {
            in_features,
            out_features,
            ..
        } => {
            let mut x_rot = vec![0.0f32; in_features];
            let mut z = vec![0.0f32; out_features];
            let mut suh_f32 = vec![0.0f32; in_features];
            let mut svh_f32 = vec![0.0f32; out_features];
            eval_matrix_view_cpu_into(
                view,
                x,
                &mut x_rot,
                &mut z,
                &mut suh_f32,
                &mut svh_f32,
                out,
            )
        }
        Glm53MatrixView::Int8G64 {
            weights,
            scales,
            scale_dtype,
            in_features,
            out_features,
            group_size,
            ..
        } => {
            if group_size != INT8_G64_GROUP {
                return Err(format!(
                    "unsupported Int8G64 group_size={group_size} (expected {INT8_G64_GROUP})"
                ));
            }
            int8_g64_matvec_bytes(weights, scales, scale_dtype, out_features, in_features, x, out)
        }
        Glm53MatrixView::Fp8E4m3Block128 {
            weights,
            scale_inv,
            scale_dtype,
            in_features,
            out_features,
            block_n,
            block_k,
            ..
        } => {
            if block_n != FP8_BLOCK128_DIM || block_k != FP8_BLOCK128_DIM {
                return Err(format!(
                    "unsupported Fp8 block dims ({block_n}, {block_k}) (expected {FP8_BLOCK128_DIM})"
                ));
            }
            let scale_rows = out_features.div_ceil(FP8_BLOCK128_DIM);
            let scale_cols = in_features.div_ceil(FP8_BLOCK128_DIM);
            let mut s_f32 = vec![0.0f32; scale_rows * scale_cols];
            decode_safetensors_vec_f32(scale_inv, scale_dtype, &mut s_f32)?;
            fp8_e4m3_block128_matvec(weights, &s_f32, out_features, in_features, x, out)
        }
        Glm53MatrixView::MxFp8 {
            weights,
            e8m0,
            in_features,
            out_features,
            group_size,
            ..
        } => {
            if group_size != MXFP8_GROUP_SIZE {
                return Err(format!(
                    "unsupported MxFp8 group_size={group_size} (expected {MXFP8_GROUP_SIZE})"
                ));
            }
            mxfp8_matvec(weights, e8m0, out_features, in_features, x, out)
        }
        Glm53MatrixView::Dense {
            data,
            dtype,
            in_features,
            out_features,
            ..
        } => {
            if x.len() != in_features || out.len() != out_features {
                return Err(format!(
                    "Dense view shape mismatch x={} out={} (in={in_features}, out={out_features})",
                    x.len(),
                    out.len()
                ));
            }
            let row_bytes = in_features
                .checked_mul(dtype.elem_bytes())
                .ok_or_else(|| "Dense view row_bytes overflow".to_string())?;
            let total_bytes = out_features
                .checked_mul(row_bytes)
                .ok_or_else(|| "Dense view total_bytes overflow".to_string())?;
            if data.len() != total_bytes {
                return Err(format!(
                    "Dense view byte len {} != expected {total_bytes}",
                    data.len()
                ));
            }
            let mut row_f32 = vec![0.0f32; in_features];
            for r in 0..out_features {
                let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
                decode_safetensors_vec_f32(row_slice, dtype, &mut row_f32)?;
                let mut acc = 0.0f32;
                for c in 0..in_features {
                    acc += row_f32[c] * x[c];
                }
                out[r] = acc;
            }
            Ok(())
        }
    }
}

pub fn exl3_linear_forward_raw_scalar_reference(
    trellis: &[u8],
    suh: &[f32],
    svh: &[f32],
    k: usize,
    n: usize,
    bits: u8,
    codebook: TrellisCodebook,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let mut x_rot = vec![0.0f32; k];
    let mut z = vec![0.0f32; n];
    apply_suh_fwht128_scalar(x, suh, &mut x_rot)?;
    exl3_trellis_matvec_raw_scalar(trellis, k, n, bits, codebook, &x_rot, &mut z)?;
    apply_fwht128_svh_scalar(&z, svh, out)
}

#[cfg(miri)]
pub fn bench_unit128_cpu_gbps_with_hint(_iters: usize, _hint: Exlr8PrefetchHint) -> Unit128CpuBenchResult {
    Unit128CpuBenchResult::default()
}

#[cfg(not(miri))]
pub fn bench_unit128_cpu_gbps_with_hint(iters: usize, hint: Exlr8PrefetchHint) -> Unit128CpuBenchResult {
    const K_DIM: usize = 6144;
    const BITS: u8 = 4;
    const K_TILES: usize = K_DIM / EXL3_TILE_DIM;
    const TILE_BYTES: usize = 32 * (BITS as usize);
    const UNIT_BYTES: usize = K_TILES * 8 * TILE_BYTES;
    const MAX_M: usize = EXL3_UNIT128_MAX_BATCH;

    let n_iters = iters.max(1);
    let mut bytes = vec![0u8; UNIT_BYTES];
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    for chunk in bytes.chunks_exact_mut(8) {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        chunk.copy_from_slice(&rng.to_le_bytes());
    }
    let mut xs: Vec<Vec<f32>> = Vec::with_capacity(MAX_M);
    for m in 0..MAX_M {
        let mut xv = vec![0.0f32; K_DIM];
        for (i, slot) in xv.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((rng >> 40) as f32) * (1.0f32 / 16_777_216.0f32);
            *slot = (u - 0.5f32) * (1.0f32 + 0.01f32 * (m as f32)) + ((i & 7) as f32) * 1e-4;
        }
        xs.push(xv);
    }
    let unit = Exlr8UnitSlice {
        bytes: &bytes,
        bits: BITS,
        codebook: TrellisCodebook::Mul1E4m3,
    };
    let mut outs: Vec<Vec<f32>> = (0..MAX_M).map(|_| vec![0.0f32; EXL3_HADAMARD_DIM]).collect();

    let mut run_batch = |m: usize, reps: usize| -> f64 {
        let x_refs: Vec<&[f32]> = xs[..m].iter().map(Vec::as_slice).collect();
        let mut out_refs: Vec<&mut [f32]> = outs[..m].iter_mut().map(Vec::as_mut_slice).collect();
        for _ in 0..2 {
            let res = if m == 1 {
                exl3_unit128_out_major_matvec_unit_with_hint_into(
                    unit,
                    K_DIM,
                    x_refs[0],
                    out_refs[0],
                    core::ptr::null(),
                    hint,
                    false,
                )
            } else {
                exl3_unit128_out_major_batch_unit_prefill_into(
                    unit,
                    K_DIM,
                    &x_refs,
                    &mut out_refs,
                    hint,
                )
            };
            if res.is_err() {
                return 0.0;
            }
        }
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let res = if m == 1 {
                exl3_unit128_out_major_matvec_unit_with_hint_into(
                    unit,
                    K_DIM,
                    x_refs[0],
                    out_refs[0],
                    core::ptr::null(),
                    hint,
                    false,
                )
            } else {
                exl3_unit128_out_major_batch_unit_prefill_into(
                    unit,
                    K_DIM,
                    &x_refs,
                    &mut out_refs,
                    hint,
                )
            };
            if res.is_err() {
                return 0.0;
            }
            core::hint::black_box(&out_refs);
        }
        let secs = t0.elapsed().as_secs_f64();
        if secs > 0.0 {
            ((UNIT_BYTES as f64) * (reps as f64)) / secs / 1e9
        } else {
            0.0
        }
    };

    Unit128CpuBenchResult {
        m1_gb_s: run_batch(1, n_iters),
        m2_gb_s: run_batch(2, n_iters),
        m3_gb_s: run_batch(3, n_iters),
        m16_gb_s: run_batch(16, n_iters),
        m32_gb_s: run_batch(32, n_iters),
    }
}

pub fn bench_unit128_cpu_gbps_full(iters: usize) -> Unit128CpuBenchResult {
    bench_unit128_cpu_gbps_with_hint(iters, Exlr8PrefetchHint::T0Burst)
}

pub fn bench_unit128_cpu_gbps(iters: usize) -> (f64, f64, f64) {
    let r = bench_unit128_cpu_gbps_full(iters);
    (r.m1_gb_s, r.m3_gb_s, r.m16_gb_s)
}

#[cfg(miri)]
pub fn bench_unit128_prefill_gbps(
    _iters: usize,
    _m_tokens: usize,
    _hint: Exlr8PrefetchHint,
) -> f64 {
    0.0
}

#[cfg(not(miri))]
pub fn bench_unit128_prefill_gbps(
    iters: usize,
    m_tokens: usize,
    hint: Exlr8PrefetchHint,
) -> f64 {
    const K_DIM: usize = 6144;
    const INTER_DIM: usize = 2048;
    const N_UNITS: usize = INTER_DIM / EXL3_HADAMARD_DIM;
    const N_BLOCKS: usize = K_DIM / EXL3_HADAMARD_DIM;
    const BITS: u8 = 4;
    const UNIT_BYTES: usize = N_BLOCKS * 64 * 32 * (BITS as usize);

    let n_iters = iters.max(1);
    let m_tok = m_tokens.clamp(1, EXL3_PREFILL_DEFAULT_PANEL);
    let total_unit_bytes = 3 * N_UNITS * UNIT_BYTES;
    let mut weights = vec![0u8; total_unit_bytes];
    let mut rng: u64 = 0x517C_C1B7_2722_0A95;
    for chunk in weights.chunks_exact_mut(8) {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        chunk.copy_from_slice(&rng.to_le_bytes());
    }
    let mut gate_units = Vec::with_capacity(N_UNITS);
    let mut up_units = Vec::with_capacity(N_UNITS);
    let mut down_units = Vec::with_capacity(N_UNITS);
    for u in 0..N_UNITS {
        let gb = u * UNIT_BYTES;
        let ub = (N_UNITS + u) * UNIT_BYTES;
        let db = (2 * N_UNITS + u) * UNIT_BYTES;
        gate_units.push(Exlr8UnitSlice {
            bytes: &weights[gb..gb + UNIT_BYTES],
            bits: BITS,
            codebook: TrellisCodebook::Mul1E4m3,
        });
        up_units.push(Exlr8UnitSlice {
            bytes: &weights[ub..ub + UNIT_BYTES],
            bits: BITS,
            codebook: TrellisCodebook::Mul1E4m3,
        });
        down_units.push(Exlr8UnitSlice {
            bytes: &weights[db..db + UNIT_BYTES],
            bits: BITS,
            codebook: TrellisCodebook::Mul1E4m3,
        });
    }
    let mut host_x = vec![0.0f32; m_tok * K_DIM];
    for (i, slot) in host_x.iter_mut().enumerate() {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((rng >> 40) as f32) * (1.0f32 / 16_777_216.0f32);
        *slot = (u - 0.5f32) + ((i & 7) as f32) * 1e-4;
    }
    let token_indices: Vec<usize> = (0..m_tok).collect();
    let su_blocks = vec![1.0f32; N_BLOCKS];
    let su_idx = [0u8; N_UNITS];
    let svh_gate = vec![1.0f32; INTER_DIM];
    let svh_up = vec![1.0f32; INTER_DIM];
    let suh_down = vec![1.0f32; INTER_DIM];
    let sv_block_down = vec![1.0f32; N_BLOCKS];
    let signs_out = vec![1u8; K_DIM];
    let mut bscratch = Unit128BatchScratch::new(K_DIM, INTER_DIM, EXL3_UNIT128_MAX_BATCH);
    let mut pscratch = Unit128PrefillScratch::new(K_DIM, EXL3_PREFILL_DEFAULT_PANEL);
    let mut dst_rows = vec![0.0f32; m_tok * K_DIM];

    if exl3_unit128_expert_prefill_into(
        &gate_units,
        &up_units,
        &down_units,
        &host_x,
        &token_indices,
        &su_blocks,
        &su_idx,
        &su_blocks,
        &su_idx,
        &svh_gate,
        &svh_up,
        &suh_down,
        &sv_block_down,
        &signs_out,
        K_DIM,
        INTER_DIM,
        &mut bscratch,
        &mut pscratch,
        &mut dst_rows,
        hint,
    )
    .is_err()
    {
        return 0.0;
    }

    let t0 = std::time::Instant::now();
    for _ in 0..n_iters {
        if exl3_unit128_expert_prefill_into(
            &gate_units,
            &up_units,
            &down_units,
            &host_x,
            &token_indices,
            &su_blocks,
            &su_idx,
            &su_blocks,
            &su_idx,
            &svh_gate,
            &svh_up,
            &suh_down,
            &sv_block_down,
            &signs_out,
            K_DIM,
            INTER_DIM,
            &mut bscratch,
            &mut pscratch,
            &mut dst_rows,
            hint,
        )
        .is_err()
        {
            return 0.0;
        }
        core::hint::black_box(&dst_rows);
    }
    let secs = t0.elapsed().as_secs_f64();
    if secs > 0.0 {
        ((total_unit_bytes as f64) * (n_iters as f64)) / secs / 1e9
    } else {
        0.0
    }
}
