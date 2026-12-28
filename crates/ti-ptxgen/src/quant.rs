use crate::emit::PtxKernelBuilder;
use crate::isa::{CmpOp, PredGuard, PtxGenError, PtxOp, Reg32, Reg64, RegF32, ShflMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum QuantFormat {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Mxfp4,
    Iq2Xxs,
    Iq1M,
    Bf16,
}

impl QuantFormat {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
            Self::Q8_0 => "q8_0",
            Self::Mxfp4 => "mxfp4",
            Self::Iq2Xxs => "iq2_xxs",
            Self::Iq1M => "iq1_m",
            Self::Bf16 => "bf16",
        }
    }

    pub const fn block_elems(self) -> usize {
        match self {
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq2Xxs | Self::Iq1M => 256,
            Self::Q8_0 | Self::Mxfp4 => 32,
            Self::Bf16 => 1,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8_0 => 34,
            Self::Mxfp4 => 17,
            Self::Iq2Xxs => 66,
            Self::Iq1M => 56,
            Self::Bf16 => 2,
        }
    }

    pub const fn uses_q8_1_act(self) -> bool {
        !matches!(self, Self::Bf16)
    }
}

pub const LOP3_IMM_MUX_A_OR_B_BY_C: u8 = 0xD8;
pub const LOP3_IMM_A_OR_B_AND_C: u8 = 0xF8;
pub const LOP3_IMM_A_AND_B_OR_C: u8 = 0xEA;
pub const LOP3_IMM_A_AND_B_XOR_C: u8 = 0x6A;
pub const LOP3_IMM_A_XOR_C_AND_B: u8 = 0x48;

pub const fn lop3_b32(a: u32, b: u32, c: u32, imm8: u8) -> u32 {
    let mut out = 0u32;
    if (imm8 & 0x01) != 0 {
        out |= (!a) & (!b) & (!c);
    }
    if (imm8 & 0x02) != 0 {
        out |= (!a) & (!b) & c;
    }
    if (imm8 & 0x04) != 0 {
        out |= (!a) & b & (!c);
    }
    if (imm8 & 0x08) != 0 {
        out |= (!a) & b & c;
    }
    if (imm8 & 0x10) != 0 {
        out |= a & (!b) & (!c);
    }
    if (imm8 & 0x20) != 0 {
        out |= a & (!b) & c;
    }
    if (imm8 & 0x40) != 0 {
        out |= a & b & (!c);
    }
    if (imm8 & 0x80) != 0 {
        out |= a & b & c;
    }
    out
}

pub const fn prmt_b32(a: u32, b: u32, sel: u32) -> u32 {
    let mut out = 0u32;
    let mut i = 0u32;
    while i < 4 {
        let code = (sel >> (i * 4)) & 0x0f;
        let idx = code & 0x07;
        let byte = if idx < 4 {
            (a >> (idx * 8)) & 0xff
        } else {
            (b >> ((idx - 4) * 8)) & 0xff
        };
        let val = if (code & 0x08) != 0 {
            if (byte & 0x80) != 0 {
                0xff
            } else {
                0x00
            }
        } else {
            byte
        };
        out |= val << (i * 8);
        i += 1;
    }
    out
}

pub const fn mxfp4_nibbles4_to_i8x4_scalar(u4: u32) -> u32 {
    let m = u4 & 0x0707_0707;
    let t = m | (m >> 4);
    let sel = prmt_b32(t, 0, 0x0020);
    let pos = prmt_b32(0x0302_0100, 0x0c08_0604, sel);
    let neg = prmt_b32(0xfdfe_ff00, 0xf4f8_fafc, sel);
    let mask = ((u4 & 0x0808_0808) >> 3).wrapping_mul(0xff);
    (pos & !mask) | (neg & mask)
}

pub const fn mxfp4_nibbles4_to_i8x4_lop3(u4: u32) -> u32 {
    let m = u4 & 0x0707_0707;
    let t = lop3_b32(m, u4 >> 4, 0x7070_7070, LOP3_IMM_A_OR_B_AND_C);
    let sel = prmt_b32(t, 0, 0x0020);
    let pos = prmt_b32(0x0302_0100, 0x0c08_0604, sel);
    let neg = prmt_b32(0xfdfe_ff00, 0xf4f8_fafc, sel);
    let mask = ((u4 & 0x0808_0808) >> 3).wrapping_mul(0xff);
    lop3_b32(pos, neg, mask, LOP3_IMM_MUX_A_OR_B_BY_C)
}

pub const fn q4_k_nibbles_to_u8x4_scalar(packed: u32, high_nibble: bool) -> u32 {
    if high_nibble {
        (packed >> 4) & 0x0f0f_0f0f
    } else {
        packed & 0x0f0f_0f0f
    }
}

pub const fn q4_k_nibbles_to_u8x4_lop3(packed: u32, high_nibble: bool) -> u32 {
    let shifted = if high_nibble { packed >> 4 } else { packed };
    lop3_b32(shifted, 0x0f0f_0f0f, 0, LOP3_IMM_A_AND_B_OR_C)
}

pub const fn q5_k_combine_bit4_scalar(low_nib4: u32, hbit4: u32) -> u32 {
    (low_nib4 & 0x0f0f_0f0f) | (hbit4 & 0x1010_1010)
}

pub const fn q5_k_combine_bit4_lop3(low_nib4: u32, hbit4: u32) -> u32 {
    let lo = low_nib4 & 0x0f0f_0f0f;
    lop3_b32(lo, hbit4, 0x1010_1010, LOP3_IMM_A_OR_B_AND_C)
}

pub const fn q6_k_combine_6bit_scalar(low_nib4: u32, hi2_shifted: u32) -> u32 {
    (low_nib4 & 0x0f0f_0f0f) | (hi2_shifted & 0x3030_3030)
}

pub const fn q6_k_combine_6bit_lop3(low_nib4: u32, hi2_shifted: u32) -> u32 {
    let lo = low_nib4 & 0x0f0f_0f0f;
    lop3_b32(lo, hi2_shifted, 0x3030_3030, LOP3_IMM_A_OR_B_AND_C)
}

pub const fn q4_k_scale_min_scalar(ib: u32, sc0: u32, sc1: u32, sc2: u32) -> (u8, u8) {
    let ib = ib & 7;
    if ib < 4 {
        let sh = ib * 8;
        let sc = ((sc0 >> sh) & 63) as u8;
        let mn = ((sc1 >> sh) & 63) as u8;
        (sc, mn)
    } else {
        let sh = (ib - 4) * 8;
        let q8 = (sc2 >> sh) & 0xff;
        let q0 = (sc0 >> sh) & 0xff;
        let q4 = (sc1 >> sh) & 0xff;
        let sc = ((q8 & 0x0f) | ((q0 >> 6) << 4)) as u8;
        let mn = ((q8 >> 4) | ((q4 >> 6) << 4)) as u8;
        (sc, mn)
    }
}

pub const fn q4_k_scale_min_lop3(ib: u32, sc0: u32, sc1: u32, sc2: u32) -> (u8, u8) {
    let ib = ib & 7;
    if ib < 4 {
        let sh = ib * 8;
        let sc = lop3_b32(sc0 >> sh, 63, 0, LOP3_IMM_A_AND_B_OR_C) as u8;
        let mn = lop3_b32(sc1 >> sh, 63, 0, LOP3_IMM_A_AND_B_OR_C) as u8;
        (sc, mn)
    } else {
        let sh = (ib - 4) * 8;
        let q8 = sc2 >> sh;
        let q0 = (sc0 >> sh) >> 2;
        let q4 = (sc1 >> sh) >> 2;
        let sc = lop3_b32(q8 & 0x0f, q0, 0x30, LOP3_IMM_A_OR_B_AND_C) as u8;
        let mn = lop3_b32((q8 >> 4) & 0x0f, q4, 0x30, LOP3_IMM_A_OR_B_AND_C) as u8;
        (sc, mn)
    }
}

pub const fn iq2_xxs_apply_signs_scalar(mag4: u32, sign_mask_bytes: u32) -> u32 {
    let mut out = 0u32;
    let mut i = 0u32;
    while i < 4 {
        let sh = i * 8;
        let m = ((mag4 >> sh) & 0xff) as u8;
        let s = ((sign_mask_bytes >> sh) & 0x01) != 0;
        let v = if s { m.wrapping_neg() } else { m };
        out |= (v as u32) << sh;
        i += 1;
    }
    out
}

pub const fn iq2_xxs_apply_signs_lop3(mag4: u32, sign_mask_bytes: u32) -> u32 {
    let ones = sign_mask_bytes & 0x0101_0101;
    let full_mask = ones.wrapping_mul(0xff);
    let xored = lop3_b32(mag4, 0xffff_ffff, full_mask, LOP3_IMM_A_AND_B_XOR_C);
    let b0 = ((xored & 0x0000_00ff).wrapping_add(ones & 0x0000_00ff)) & 0x0000_00ff;
    let b1 = ((xored & 0x0000_ff00).wrapping_add(ones & 0x0000_ff00)) & 0x0000_ff00;
    let b2 = ((xored & 0x00ff_0000).wrapping_add(ones & 0x00ff_0000)) & 0x00ff_0000;
    let b3 = ((xored & 0xff00_0000).wrapping_add(ones & 0xff00_0000)) & 0xff00_0000;
    b0 | b1 | b2 | b3
}

pub fn emit_warp_reduce_sum_f32(
    b: &mut PtxKernelBuilder,
    val: RegF32,
) -> Result<RegF32, PtxGenError> {
    let tmp_r = b.alloc_b32();
    let shfl_r = b.alloc_b32();
    let shfl_f = b.alloc_f32();
    for off in [16u32, 8, 4, 2, 1] {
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
    Ok(val)
}

pub fn emit_warp_reduce_sum8_f32(
    b: &mut PtxKernelBuilder,
    val: RegF32,
) -> Result<RegF32, PtxGenError> {
    let tmp_r = b.alloc_b32();
    let shfl_r = b.alloc_b32();
    let shfl_f = b.alloc_f32();
    for off in [4u32, 2, 1] {
        b.emit(PtxOp::MovB32FromF32 {
            dst: tmp_r,
            src: val,
        })?;
        b.emit(PtxOp::ShflSyncB32 {
            dst: shfl_r,
            src: tmp_r,
            lane_or_offset: off,
            clamp: 0x181f,
            mode: ShflMode::Down,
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
    Ok(val)
}

pub fn emit_warp_reduce_max_f32(
    b: &mut PtxKernelBuilder,
    val: RegF32,
) -> Result<RegF32, PtxGenError> {
    let tmp_r = b.alloc_b32();
    let shfl_r = b.alloc_b32();
    let shfl_f = b.alloc_f32();
    for off in [16u32, 8, 4, 2, 1] {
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
        b.emit(PtxOp::MaxF32 {
            dst: val,
            a: val,
            b: shfl_f,
        })?;
    }
    Ok(val)
}

pub fn emit_rcp_nr1_f32(
    b: &mut PtxKernelBuilder,
    x: RegF32,
) -> Result<RegF32, PtxGenError> {
    let y = b.alloc_f32();
    let two = b.alloc_f32();
    let neg_x = b.alloc_f32();
    let err = b.alloc_f32();
    b.emit(PtxOp::RcpApproxFtzF32 { dst: y, src: x })?;
    b.emit(PtxOp::MovF32Imm {
        dst: two,
        imm_bits: 2.0f32.to_bits(),
    })?;
    b.emit(PtxOp::NegF32 { dst: neg_x, src: x })?;
    b.emit(PtxOp::FmaRnF32 {
        dst: err,
        a: neg_x,
        b: y,
        c: two,
    })?;
    b.emit(PtxOp::MulF32 {
        dst: y,
        a: y,
        b: err,
    })?;
    Ok(y)
}

pub fn emit_silu_f32(b: &mut PtxKernelBuilder, x: RegF32) -> Result<RegF32, PtxGenError> {
    let log2e = b.alloc_f32();
    let neg_x = b.alloc_f32();
    let scaled = b.alloc_f32();
    let exp_v = b.alloc_f32();
    let one = b.alloc_f32();
    let denom = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: log2e,
        imm_bits: 1.442695f32.to_bits(),
    })?;
    b.emit(PtxOp::NegF32 { dst: neg_x, src: x })?;
    b.emit(PtxOp::MulF32 {
        dst: scaled,
        a: neg_x,
        b: log2e,
    })?;
    b.emit(PtxOp::Ex2ApproxFtzF32 {
        dst: exp_v,
        src: scaled,
    })?;
    b.emit(PtxOp::MovF32Imm {
        dst: one,
        imm_bits: 1.0f32.to_bits(),
    })?;
    b.emit(PtxOp::AddF32 {
        dst: denom,
        a: one,
        b: exp_v,
    })?;
    let inv = emit_rcp_nr1_f32(b, denom)?;
    let out = b.alloc_f32();
    b.emit(PtxOp::MulF32 {
        dst: out,
        a: x,
        b: inv,
    })?;
    Ok(out)
}

pub fn emit_relu2_tanh_f32(
    b: &mut PtxKernelBuilder,
    u: RegF32,
    clamp: RegF32,
    inv_clamp: RegF32,
) -> Result<RegF32, PtxGenError> {
    let p_pos = b.alloc_pred();
    let zero = b.alloc_f32();
    let scaled = b.alloc_f32();
    let th = b.alloc_f32();
    let t = b.alloc_f32();
    let sq = b.alloc_f32();
    let out = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: zero,
        imm_bits: 0.0f32.to_bits(),
    })?;
    b.emit(PtxOp::SetpF32Imm {
        dst: p_pos,
        cmp: CmpOp::Gt,
        a: u,
        imm_bits: 0.0f32.to_bits(),
    })?;
    b.emit(PtxOp::MulF32 {
        dst: scaled,
        a: u,
        b: inv_clamp,
    })?;
    b.emit(PtxOp::TanhApproxF32 {
        dst: th,
        src: scaled,
    })?;
    b.emit(PtxOp::MulF32 {
        dst: t,
        a: clamp,
        b: th,
    })?;
    b.emit(PtxOp::MulF32 {
        dst: sq,
        a: t,
        b: t,
    })?;
    b.emit(PtxOp::SelpF32 {
        dst: out,
        a: sq,
        b: zero,
        pred: p_pos,
    })?;
    Ok(out)
}

pub fn emit_q4_k_scale_min(
    b: &mut PtxKernelBuilder,
    ib: Reg32,
    sc0: Reg32,
    sc1: Reg32,
    sc2: Reg32,
) -> Result<(Reg32, Reg32), PtxGenError> {
    let p_lo = b.alloc_pred();
    let ib_m4 = b.alloc_b32();
    let ib_sel = b.alloc_b32();
    let sh = b.alloc_b32();
    let s0 = b.alloc_b32();
    let s1 = b.alloc_b32();
    let s2 = b.alloc_b32();
    let sc_lo = b.alloc_b32();
    let mn_lo = b.alloc_b32();
    let q8_lo = b.alloc_b32();
    let q8_hi = b.alloc_b32();
    let q0_sh = b.alloc_b32();
    let q4_sh = b.alloc_b32();
    let c30 = b.alloc_b32();
    let sc_hi = b.alloc_b32();
    let mn_hi = b.alloc_b32();
    let sc = b.alloc_b32();
    let mn = b.alloc_b32();

    b.emit(PtxOp::SetpS32Imm {
        dst: p_lo,
        cmp: CmpOp::Lt,
        a: ib,
        imm: 4,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: ib_m4,
        a: ib,
        imm: -4,
    })?;
    b.emit(PtxOp::SelpB32 {
        dst: ib_sel,
        a: ib,
        b: ib_m4,
        pred: p_lo,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: sh,
        a: ib_sel,
        shift: 3,
    })?;
    b.emit(PtxOp::ShrU32 {
        dst: s0,
        a: sc0,
        shift: sh,
    })?;
    b.emit(PtxOp::ShrU32 {
        dst: s1,
        a: sc1,
        shift: sh,
    })?;
    b.emit(PtxOp::ShrU32 {
        dst: s2,
        a: sc2,
        shift: sh,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sc_lo,
        a: s0,
        imm: 63,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: mn_lo,
        a: s1,
        imm: 63,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: q8_lo,
        a: s2,
        imm: 0x0f,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: q8_hi,
        a: s2,
        shift: 4,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: q8_hi,
        a: q8_hi,
        imm: 0x0f,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: q0_sh,
        a: s0,
        shift: 2,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: q4_sh,
        a: s1,
        shift: 2,
    })?;
    b.emit(PtxOp::MovU32Imm { dst: c30, imm: 0x30 })?;
    b.emit(PtxOp::Lop3B32 {
        dst: sc_hi,
        a: q8_lo,
        b: q0_sh,
        c: c30,
        imm8: LOP3_IMM_A_OR_B_AND_C,
    })?;
    b.emit(PtxOp::Lop3B32 {
        dst: mn_hi,
        a: q8_hi,
        b: q4_sh,
        c: c30,
        imm8: LOP3_IMM_A_OR_B_AND_C,
    })?;
    b.emit(PtxOp::SelpB32 {
        dst: sc,
        a: sc_lo,
        b: sc_hi,
        pred: p_lo,
    })?;
    b.emit(PtxOp::SelpB32 {
        dst: mn,
        a: mn_lo,
        b: mn_hi,
        pred: p_lo,
    })?;
    Ok((sc, mn))
}

pub fn emit_mxfp4_nibbles4_to_i8x4(
    b: &mut PtxKernelBuilder,
    u4: Reg32,
) -> Result<Reg32, PtxGenError> {
    let m = b.alloc_b32();
    let m_shr = b.alloc_b32();
    let mask07 = b.alloc_b32();
    let t = b.alloc_b32();
    let zero = b.alloc_b32();
    let sel = b.alloc_b32();
    let pos_lo = b.alloc_b32();
    let pos_hi = b.alloc_b32();
    let neg_lo = b.alloc_b32();
    let neg_hi = b.alloc_b32();
    let pos = b.alloc_b32();
    let neg = b.alloc_b32();
    let sgn = b.alloc_b32();
    let mask = b.alloc_b32();
    let out = b.alloc_b32();

    b.emit(PtxOp::AndB32Imm {
        dst: m,
        a: u4,
        imm: 0x0707_0707,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: m_shr,
        a: u4,
        shift: 4,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: mask07,
        imm: 0x7070_7070,
    })?;
    b.emit(PtxOp::Lop3B32 {
        dst: t,
        a: m,
        b: m_shr,
        c: mask07,
        imm8: LOP3_IMM_A_OR_B_AND_C,
    })?;
    b.emit(PtxOp::MovU32Imm { dst: zero, imm: 0 })?;
    b.emit(PtxOp::PrmtB32Imm {
        dst: sel,
        a: t,
        b: zero,
        sel: 0x0020,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: pos_lo,
        imm: 0x0302_0100,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: pos_hi,
        imm: 0x0c08_0604,
    })?;
    b.emit(PtxOp::PrmtB32 {
        dst: pos,
        a: pos_lo,
        b: pos_hi,
        sel,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: neg_lo,
        imm: 0xfdfe_ff00,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: neg_hi,
        imm: 0xf4f8_fafc,
    })?;
    b.emit(PtxOp::PrmtB32 {
        dst: neg,
        a: neg_lo,
        b: neg_hi,
        sel,
    })?;
    b.emit(PtxOp::AndB32Imm {
        dst: sgn,
        a: u4,
        imm: 0x0808_0808,
    })?;
    b.emit(PtxOp::ShrU32Imm {
        dst: sgn,
        a: sgn,
        shift: 3,
    })?;
    b.emit(PtxOp::MulLoU32Imm {
        dst: mask,
        a: sgn,
        imm: 0xff,
    })?;
    b.emit(PtxOp::Lop3B32 {
        dst: out,
        a: pos,
        b: neg,
        c: mask,
        imm8: LOP3_IMM_MUX_A_OR_B_BY_C,
    })?;
    Ok(out)
}

pub fn emit_e8m0_to_fp32_half(
    b: &mut PtxKernelBuilder,
    e: Reg32,
) -> Result<RegF32, PtxGenError> {
    let p_sub = b.alloc_pred();
    let sub_base = b.alloc_b32();
    let sub_bits = b.alloc_b32();
    let e_m1 = b.alloc_b32();
    let norm_bits = b.alloc_b32();
    let bits = b.alloc_b32();
    let out = b.alloc_f32();

    let two = b.alloc_b32();
    b.emit(PtxOp::MovU32Imm { dst: two, imm: 2 })?;
    b.emit(PtxOp::SetpU32 {
        dst: p_sub,
        cmp: CmpOp::Lt,
        a: e,
        b: two,
    })?;
    b.emit(PtxOp::MovU32Imm {
        dst: sub_base,
        imm: 0x0020_0000,
    })?;
    b.emit(PtxOp::ShlB32 {
        dst: sub_bits,
        a: sub_base,
        shift: e,
    })?;
    b.emit(PtxOp::AddU32Imm {
        dst: e_m1,
        a: e,
        imm: -1,
    })?;
    b.emit(PtxOp::ShlB32Imm {
        dst: norm_bits,
        a: e_m1,
        shift: 23,
    })?;
    b.emit(PtxOp::SelpB32 {
        dst: bits,
        a: sub_bits,
        b: norm_bits,
        pred: p_sub,
    })?;
    b.emit(PtxOp::MovF32FromB32 {
        dst: out,
        src: bits,
    })?;
    Ok(out)
}

pub fn emit_q8_1_quantize_warp(
    b: &mut PtxKernelBuilder,
    val: RegF32,
    lane: Reg32,
    dst_block_ptr: Reg64,
) -> Result<(), PtxGenError> {
    let abs_v = b.alloc_f32();
    b.emit(PtxOp::AbsF32 {
        dst: abs_v,
        src: val,
    })?;
    let amax = emit_warp_reduce_max_f32(b, abs_v)?;
    let inv127 = b.alloc_f32();
    let f127 = b.alloc_f32();
    let zero_f = b.alloc_f32();
    let dq = b.alloc_f32();
    let p_nz = b.alloc_pred();
    b.emit(PtxOp::MovF32Imm {
        dst: inv127,
        imm_bits: (1.0f32 / 127.0f32).to_bits(),
    })?;
    b.emit(PtxOp::MovF32Imm {
        dst: f127,
        imm_bits: 127.0f32.to_bits(),
    })?;
    b.emit(PtxOp::MovF32Imm {
        dst: zero_f,
        imm_bits: 0.0f32.to_bits(),
    })?;
    b.emit(PtxOp::MulF32 {
        dst: dq,
        a: amax,
        b: inv127,
    })?;
    b.emit(PtxOp::SetpF32Imm {
        dst: p_nz,
        cmp: CmpOp::Gt,
        a: dq,
        imm_bits: 0.0f32.to_bits(),
    })?;
    let safe_amax = b.alloc_f32();
    let one_f = b.alloc_f32();
    b.emit(PtxOp::MovF32Imm {
        dst: one_f,
        imm_bits: 1.0f32.to_bits(),
    })?;
    b.emit(PtxOp::SelpF32 {
        dst: safe_amax,
        a: amax,
        b: one_f,
        pred: p_nz,
    })?;
    let inv_amax = emit_rcp_nr1_f32(b, safe_amax)?;
    let id_nz = b.alloc_f32();
    let id = b.alloc_f32();
    b.emit(PtxOp::MulF32 {
        dst: id_nz,
        a: f127,
        b: inv_amax,
    })?;
    b.emit(PtxOp::SelpF32 {
        dst: id,
        a: id_nz,
        b: zero_f,
        pred: p_nz,
    })?;
    let scaled = b.alloc_f32();
    let qi = b.alloc_b32();
    b.emit(PtxOp::MulF32 {
        dst: scaled,
        a: val,
        b: id,
    })?;
    b.emit(PtxOp::CvtS32RniFromF32 {
        dst: qi,
        src: scaled,
    })?;
    b.emit(PtxOp::MaxS32Imm {
        dst: qi,
        a: qi,
        imm: -127,
    })?;
    b.emit(PtxOp::MinS32Imm {
        dst: qi,
        a: qi,
        imm: 127,
    })?;
    let qf = b.alloc_f32();
    b.emit(PtxOp::CvtF32FromS32 { dst: qf, src: qi })?;
    let sum_q = emit_warp_reduce_sum_f32(b, qf)?;
    let ds_s = b.alloc_f32();
    b.emit(PtxOp::MulF32 {
        dst: ds_s,
        a: dq,
        b: sum_q,
    })?;
    let lane_off = b.alloc_b64();
    let qs_ptr = b.alloc_b64();
    b.emit(PtxOp::CvtU64FromU32 {
        dst: lane_off,
        src: lane,
    })?;
    b.emit(PtxOp::AddU64 {
        dst: qs_ptr,
        a: dst_block_ptr,
        b: lane_off,
    })?;
    b.emit(PtxOp::StGlobalS8 {
        addr: qs_ptr,
        offset: 8,
        val: qi,
    })?;
    let p_l0 = b.alloc_pred();
    b.emit(PtxOp::SetpS32Imm {
        dst: p_l0,
        cmp: CmpOp::Eq,
        a: lane,
        imm: 0,
    })?;
    b.emit_pred(
        PredGuard::if_true(p_l0),
        PtxOp::StGlobalV2F32 {
            addr: dst_block_ptr,
            offset: 0,
            v0: dq,
            v1: ds_s,
        },
    )?;
    Ok(())
}
